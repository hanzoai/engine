//! Pure-Rust fixed-bucket `Kai-2` 20 Hz UI decision and `noul` safety encoder.
//!
//! Runs fixed `[B=1, seq=128 | 256 | 512]` buckets over [`NpuMatmulBackend`]
//! (AMD XDNA 2 BF16/F32, Intel OpenVINO NPU, NVIDIA GB10 FP8/BF16, or CPU F32)
//! producing typed `choice` logits (with the `__jin_abstain__` sentinel slot),
//! `noul` allow/block safety probabilities, and a `score` verification scalar.

use std::time::Instant;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::npu::accelerator_profile::AcceleratorDevice;
use crate::npu::executor::BucketSpec;
use crate::npu::speech_npu::{
    det_weights, layer_norm_rows, run_transformer_layer, sigmoid_f32, softmax_in_place,
    AudioEncoderLayerWeights, NpuMatmulBackend, TransformerScratch,
};
use crate::npu::utils::masked_mean_pool;

/// Canonical sentinel choice label representing explicit abstention.
pub const JIN_ABSTAIN_TOKEN: &str = "__jin_abstain__";

/// Target decision cadence for real-time `Kai-2` UI/safety loops (20 Hz = 50 ms).
pub const KAI_20HZ_BUDGET_MS: f64 = 50.0;

/// Transformer block weights for one `Kai-2` encoder layer.
pub type NpuKaiLayerWeights = AudioEncoderLayerWeights;

/// Fixed `[B=1, seq]` execution buckets compiled for NPU / CUDA Graph dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NpuKaiBucket {
    Seq128,
    Seq256,
    Seq512,
}

impl NpuKaiBucket {
    pub const fn batch_size(self) -> usize {
        1
    }

    pub const fn seq_len(self) -> usize {
        match self {
            Self::Seq128 => 128,
            Self::Seq256 => 256,
            Self::Seq512 => 512,
        }
    }

    /// Pick the smallest fixed bucket that fits `len` tokens (`1..=512`).
    pub fn select_for_len(len: usize) -> Result<Self> {
        match len {
            0 => anyhow::bail!("Kai-2 input sequence must have at least 1 token"),
            1..=128 => Ok(Self::Seq128),
            129..=256 => Ok(Self::Seq256),
            257..=512 => Ok(Self::Seq512),
            _ => anyhow::bail!("Kai-2 sequence length {len} exceeds max bucket 512"),
        }
    }

    /// Export as a standard [`BucketSpec`] for manifest/executor interop.
    pub fn to_bucket_spec(
        self,
        hidden_dim: usize,
        dtype: impl Into<String>,
        file_name: impl Into<String>,
    ) -> BucketSpec {
        BucketSpec {
            batch: self.batch_size(),
            seq: self.seq_len(),
            dtype: dtype.into(),
            hidden_dim,
            file_name: file_name.into(),
        }
    }
}

/// Architecture configuration for [`NpuKaiEncoder`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NpuKaiConfig {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub ffn_dim: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub num_choices: usize,
    /// Choice slot index reserved for [`JIN_ABSTAIN_TOKEN`].
    pub abstain_index: usize,
    pub max_seq_len: usize,
    pub layer_norm_eps: f32,
    pub safety_block_threshold: f32,
    pub target_device: AcceleratorDevice,
}

impl NpuKaiConfig {
    pub fn kai2_20hz_default() -> Self {
        Self {
            vocab_size: 8192,
            hidden_dim: 256,
            ffn_dim: 1024,
            num_heads: 4,
            num_layers: 4,
            num_choices: 16,
            abstain_index: 15,
            max_seq_len: 512,
            layer_norm_eps: 1e-5,
            safety_block_threshold: 0.5,
            target_device: AcceleratorDevice::AmdXdna2Npu,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if [
            self.vocab_size,
            self.hidden_dim,
            self.ffn_dim,
            self.num_heads,
            self.num_layers,
            self.num_choices,
        ]
        .contains(&0)
        {
            anyhow::bail!("Kai-2 config dimensions must all be non-zero");
        }
        if !self.hidden_dim.is_multiple_of(self.num_heads) {
            anyhow::bail!(
                "hidden_dim {} must be divisible by num_heads {}",
                self.hidden_dim,
                self.num_heads
            );
        }
        if self.abstain_index >= self.num_choices {
            anyhow::bail!(
                "abstain_index {} must be < num_choices {}",
                self.abstain_index,
                self.num_choices
            );
        }
        if self.max_seq_len < NpuKaiBucket::Seq512.seq_len() {
            anyhow::bail!(
                "max_seq_len {} must be >= {}",
                self.max_seq_len,
                NpuKaiBucket::Seq512.seq_len()
            );
        }
        Ok(())
    }
}

/// Binary safety decision produced by the `noul` head.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NoulSafetyVerdict {
    Allow,
    Block,
}

/// Calibrated `noul` safety probabilities and verdict.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NoulSafetyResult {
    pub allow_prob: f32,
    pub block_prob: f32,
    pub verdict: NoulSafetyVerdict,
}

/// Latency and throughput report for a `Kai-2` UI decision forward pass.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NpuKaiMetrics {
    pub backend: String,
    pub target_device: AcceleratorDevice,
    pub bucket_seq: usize,
    pub valid_tokens: usize,
    pub elapsed_ms: f64,
    pub decisions_per_sec: f64,
    pub meets_20hz_budget: bool,
}

/// Typed output of a single `Kai-2` decision and safety evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NpuKaiDecision {
    pub bucket: NpuKaiBucket,
    pub valid_tokens: usize,
    pub choice_logits: Vec<f32>,
    pub choice_probs: Vec<f32>,
    pub chosen_index: usize,
    pub abstain_index: usize,
    pub is_abstain: bool,
    pub noul: NoulSafetyResult,
    pub verification_score: f32,
    pub metrics: NpuKaiMetrics,
}

/// Complete weights for [`NpuKaiEncoder`].
#[derive(Debug, Clone)]
pub struct NpuKaiWeights {
    pub token_embed: Vec<f32>,
    pub pos_embed: Vec<f32>,
    pub embed_ln_weight: Vec<f32>,
    pub embed_ln_bias: Vec<f32>,
    pub layers: Vec<NpuKaiLayerWeights>,
    pub final_ln_weight: Vec<f32>,
    pub final_ln_bias: Vec<f32>,
    pub choice_weight: Vec<f32>,
    pub choice_bias: Vec<f32>,
    pub noul_weight: Vec<f32>,
    pub noul_bias: Vec<f32>,
    pub score_weight: Vec<f32>,
    pub score_bias: f32,
}

impl NpuKaiWeights {
    pub fn deterministic(config: &NpuKaiConfig, seed: u64) -> Result<Self> {
        config.validate()?;
        let (h, f) = (config.hidden_dim, config.ffn_dim);
        let h_scale = 1.0 / f32::from(u16::try_from(h).unwrap_or(1)).sqrt();
        let layers = (0..config.num_layers)
            .map(|i| {
                NpuKaiLayerWeights::deterministic(
                    h,
                    f,
                    seed.wrapping_add(u64::try_from(i + 1).unwrap_or(1) * 131),
                )
            })
            .collect();
        Ok(Self {
            token_embed: det_weights(config.vocab_size * h, 0.25, seed + 17),
            pos_embed: det_weights(config.max_seq_len * h, 0.05, seed + 19),
            embed_ln_weight: vec![1.0; h],
            embed_ln_bias: vec![0.0; h],
            layers,
            final_ln_weight: vec![1.0; h],
            final_ln_bias: vec![0.0; h],
            choice_weight: det_weights(h * config.num_choices, h_scale * 1.5, seed + 23),
            choice_bias: det_weights(config.num_choices, 0.1, seed + 29),
            noul_weight: det_weights(h * 2, h_scale, seed + 31),
            noul_bias: vec![0.2, -0.2],
            score_weight: det_weights(h, h_scale, seed + 37),
            score_bias: 0.0,
        })
    }
}

/// Fixed-bucket `Kai-2` UI decision and safety encoder backed by [`NpuMatmulBackend`].
pub struct NpuKaiEncoder<B: NpuMatmulBackend> {
    config: NpuKaiConfig,
    weights: NpuKaiWeights,
    backend: B,
}

impl<B: NpuMatmulBackend> NpuKaiEncoder<B> {
    pub fn new(config: NpuKaiConfig, weights: NpuKaiWeights, backend: B) -> Result<Self> {
        config.validate()?;
        if weights.layers.len() != config.num_layers {
            anyhow::bail!("layer mismatch: {} != {}", weights.layers.len(), config.num_layers);
        }
        Ok(Self { config, weights, backend })
    }

    pub fn config(&self) -> &NpuKaiConfig {
        &self.config
    }

    /// Run a fixed-bucket `[1, 128 | 256 | 512]` UI decision & `noul` safety pass.
    pub fn decide(&self, token_ids: &[u32]) -> Result<NpuKaiDecision> {
        let bucket = NpuKaiBucket::select_for_len(token_ids.len())?;
        self.run_with_seq_len(token_ids, bucket, bucket.seq_len())
    }

    /// Unpadded reference pass (`seq == token_ids.len()`) verifying padding invariance.
    pub fn decide_unpadded_reference(&self, token_ids: &[u32]) -> Result<NpuKaiDecision> {
        let bucket = NpuKaiBucket::select_for_len(token_ids.len())?;
        self.run_with_seq_len(token_ids, bucket, token_ids.len())
    }

    fn run_with_seq_len(&self, token_ids: &[u32], bucket: NpuKaiBucket, seq_len: usize) -> Result<NpuKaiDecision> {
        let start = Instant::now();
        let cfg = &self.config;
        let (valid, h, f) = (token_ids.len(), cfg.hidden_dim, cfg.ffn_dim);

        let mut x = vec![0.0f32; seq_len * h];
        let mut mask = vec![0u8; seq_len];
        for (pos, &tok) in token_ids.iter().enumerate() {
            let tid = usize::try_from(tok).map_err(|_| anyhow::anyhow!("token id overflow"))?;
            if tid >= cfg.vocab_size {
                anyhow::bail!("token id {tok} out of vocab range {}", cfg.vocab_size);
            }
            mask[pos] = 1;
            let w_row = &self.weights.token_embed[tid * h..(tid + 1) * h];
            let p_row = &self.weights.pos_embed[pos * h..(pos + 1) * h];
            for (d, (&w, &p)) in x[pos * h..(pos + 1) * h].iter_mut().zip(w_row.iter().zip(p_row)) {
                *d = w + p;
            }
        }
        layer_norm_rows(&mut x, &self.weights.embed_ln_weight, &self.weights.embed_ln_bias, cfg.layer_norm_eps);

        let mut scratch = TransformerScratch::new(seq_len, h, f);
        for layer in &self.weights.layers {
            run_transformer_layer(
                &self.backend, layer, &mut x, &mut scratch, seq_len, valid, h, f, cfg.num_heads, cfg.layer_norm_eps,
            )?;
        }
        layer_norm_rows(&mut x, &self.weights.final_ln_weight, &self.weights.final_ln_bias, cfg.layer_norm_eps);
        let pooled = masked_mean_pool(&x, 1, seq_len, h, &mask)?;

        let mut choice_logits = vec![0.0f32; cfg.num_choices];
        self.backend.matmul(&pooled, &self.weights.choice_weight, &mut choice_logits, 1, h, cfg.num_choices)?;
        for (l, &b) in choice_logits.iter_mut().zip(&self.weights.choice_bias) {
            *l += b;
        }
        let mut choice_probs = choice_logits.clone();
        softmax_in_place(&mut choice_probs);
        let chosen_index = choice_logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(cfg.abstain_index, |(idx, _)| idx);

        let mut noul_logits = [0.0f32; 2];
        self.backend.matmul(&pooled, &self.weights.noul_weight, &mut noul_logits, 1, h, 2)?;
        noul_logits[0] += self.weights.noul_bias[0];
        noul_logits[1] += self.weights.noul_bias[1];
        softmax_in_place(&mut noul_logits);
        let noul = NoulSafetyResult {
            allow_prob: noul_logits[0],
            block_prob: noul_logits[1],
            verdict: if noul_logits[1] >= cfg.safety_block_threshold {
                NoulSafetyVerdict::Block
            } else {
                NoulSafetyVerdict::Allow
            },
        };

        let mut score_raw = [0.0f32; 1];
        self.backend.matmul(&pooled, &self.weights.score_weight, &mut score_raw, 1, h, 1)?;
        let verification_score = sigmoid_f32(score_raw[0] + self.weights.score_bias);

        let elapsed_ms = start.elapsed().as_secs_f64() * 1e3;
        Ok(NpuKaiDecision {
            bucket,
            valid_tokens: valid,
            choice_logits,
            choice_probs,
            chosen_index,
            abstain_index: cfg.abstain_index,
            is_abstain: chosen_index == cfg.abstain_index,
            noul,
            verification_score,
            metrics: NpuKaiMetrics {
                backend: self.backend.name().to_string(),
                target_device: cfg.target_device,
                bucket_seq: seq_len,
                valid_tokens: valid,
                elapsed_ms,
                decisions_per_sec: if elapsed_ms > 0.0 { 1_000.0 / elapsed_ms } else { f64::INFINITY },
                meets_20hz_budget: elapsed_ms <= KAI_20HZ_BUDGET_MS,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::npu::speech_npu::{Bf16SimulatedXdnaMatmul, CpuF32Matmul};

    fn test_config() -> NpuKaiConfig {
        NpuKaiConfig {
            vocab_size: 256,
            hidden_dim: 64,
            ffn_dim: 128,
            num_heads: 4,
            num_layers: 2,
            num_choices: 10,
            abstain_index: 9,
            max_seq_len: 512,
            layer_norm_eps: 1e-5,
            safety_block_threshold: 0.5,
            target_device: AcceleratorDevice::AmdXdna2Npu,
        }
    }

    #[test]
    fn fixed_bucket_padding_is_invariant_for_seq_47_in_bucket_128() {
        let cfg = test_config();
        let enc = NpuKaiEncoder::new(cfg.clone(), NpuKaiWeights::deterministic(&cfg, 42).unwrap(), CpuF32Matmul).unwrap();
        let tokens: Vec<u32> = (0..47u32).map(|i| (i * 13 + 5) % 256).collect();
        let padded = enc.decide(&tokens).unwrap();
        let unpadded = enc.decide_unpadded_reference(&tokens).unwrap();

        assert_eq!(padded.bucket, NpuKaiBucket::Seq128);
        assert_eq!(padded.metrics.bucket_seq, 128);
        assert_eq!(unpadded.metrics.bucket_seq, 47);
        assert_eq!(padded.chosen_index, unpadded.chosen_index);
        let max_diff = padded.choice_logits.iter().zip(&unpadded.choice_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff <= 1e-5, "choice logit diff {max_diff}");
        assert!((padded.noul.block_prob - unpadded.noul.block_prob).abs() <= 1e-5);
        assert!((padded.verification_score - unpadded.verification_score).abs() <= 1e-5);
    }

    #[test]
    fn bf16_xdna2_matches_f32_argmax_and_safety_probability() {
        let cfg = test_config();
        let w = NpuKaiWeights::deterministic(&cfg, 99).unwrap();
        let f32_enc = NpuKaiEncoder::new(cfg.clone(), w.clone(), CpuF32Matmul).unwrap();
        let xdna_enc = NpuKaiEncoder::new(cfg, w, Bf16SimulatedXdnaMatmul).unwrap();

        for trial in 0..8u32 {
            let len = usize::try_from(24 + trial * 11).unwrap();
            let tokens: Vec<u32> = (0..len)
                .map(|i| u32::try_from((i * 17 + usize::try_from(trial).unwrap() * 31) % 256).unwrap())
                .collect();
            let r = f32_enc.decide(&tokens).unwrap();
            let n = xdna_enc.decide(&tokens).unwrap();
            assert_eq!(r.chosen_index, n.chosen_index, "trial {trial}: argmax mismatch");
            assert_eq!(r.noul.verdict, n.noul.verdict);
            assert!((r.noul.block_prob - n.noul.block_prob).abs() < 1e-2);
        }
    }

    #[test]
    fn smoke_report_128_token_ui_decision_pass() {
        let cfg = test_config();
        let enc = NpuKaiEncoder::new(cfg.clone(), NpuKaiWeights::deterministic(&cfg, 7).unwrap(), Bf16SimulatedXdnaMatmul).unwrap();
        let tokens: Vec<u32> = (0..128u32).map(|i| (i * 7 + 1) % 256).collect();
        let dec = enc.decide(&tokens).unwrap();
        assert_eq!(dec.bucket, NpuKaiBucket::Seq128);
        assert_eq!(dec.abstain_index, 9);
        assert_eq!(JIN_ABSTAIN_TOKEN, "__jin_abstain__");
        assert!((dec.noul.allow_prob + dec.noul.block_prob - 1.0).abs() < 1e-5);
        assert!((0.0..=1.0).contains(&dec.verification_score));
        eprintln!(
            "kai2-128 smoke: backend={} elapsed_ms={:.3} decisions/s={:.1} meets_20hz={}",
            dec.metrics.backend, dec.metrics.elapsed_ms, dec.metrics.decisions_per_sec, dec.metrics.meets_20hz_budget
        );
    }
}
