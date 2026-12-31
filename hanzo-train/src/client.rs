//! The Tinker-shaped training client.
//!
//! Four primitives, mirroring Thinking Machines' Tinker:
//!   - [`create_lora_training_client`] — load a base model frozen, inject LoRA `Var`s
//!   - [`TrainingClient::forward_backward`] — forward with grad → masked next-token CE → backward
//!   - [`TrainingClient::optim_step`] — apply AdamW to the accumulated gradients
//!   - [`TrainingClient::sample`] — decode from the current (base+LoRA) weights
//!   - [`TrainingClient::save_weights_and_get_sampling_client`] — write a PEFT adapter the engine loads
//!
//! The training loop mirrors the engine's proven AnyMoE gate trainer
//! (`hanzo-engine/src/pipeline/amoe.rs`): build `AdamW`, forward, `cross_entropy`,
//! `loss.backward()`, `optimizer.step(&gradstore)`.

use std::path::{Path, PathBuf};

use hanzo_ml::{backprop::GradStore, DType, Device, Tensor, D};
use hanzo_nn::{AdamW, Optimizer, VarMap};
use rand::{rngs::StdRng, Rng, SeedableRng};
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;

use crate::loader::{load_base_model, BaseModel};
use crate::model::LoraModel;
use crate::provenance::{HardwareFingerprint, TrainingProvenanceReceipt};
use crate::safeguards::{
    detect_bos_collapse_detailed, BosCollapseReport, FirstTokenPred, DEFAULT_BOS_COLLAPSE_SHARE,
};
use crate::save::SaveProvenanceContext;
use crate::types::{
    AdamParams, Datum, ForwardBackwardOutput, LoraConfig, ModelInput, SamplingParams,
};

/// Held-out evaluation metrics computed from a single detached forward pass per
/// row — reuses the already-computed logits for CE, top-1 accuracy, exact match,
/// and first-token BOS collapse detection (zero extra forward passes).
#[derive(Clone, Debug, PartialEq)]
pub struct HeldOutEval {
    /// Mean next-token cross-entropy over all supervised held-out tokens.
    pub held_out_ce: f64,
    /// Token-level greedy top-1 accuracy over all supervised held-out tokens.
    pub held_out_top1: f64,
    /// Row-level greedy exact-match fraction across evaluated held-out rows.
    pub held_out_exact: f64,
    /// Number of held-out rows with at least one supervised token.
    pub rows_evaluated: usize,
    /// Total supervised held-out tokens evaluated.
    pub tokens_evaluated: usize,
    /// First-token collapse / BOS anomaly analysis from the first supervised
    /// position of each evaluated held-out row.
    pub bos_report: BosCollapseReport,
}

pub struct TrainingClient {
    model: LoraModel,
    varmap: VarMap,
    lora: LoraConfig,
    tokenizer: Tokenizer,
    eos_token_id: Option<u32>,
    bos_token_id: Option<u32>,
    base_model_sha256: String,
    dataset_sha256: Option<String>,
    batch_hasher: Sha256,
    batches_seen: usize,
    steps: usize,
    loss_curve: Vec<f32>,
    device: Device,
    dtype: DType,
    optimizer: Option<AdamW>,
    grads: Option<GradStore>,
}

/// Load `base_model` frozen and attach trainable LoRA adapters — Tinker's
/// `create_lora_training_client(base_model, LoraConfig)`. Resolves the base with
/// hanzo-train's standalone loader ([`load_base_model`]).
pub fn create_lora_training_client(
    base_model: &str,
    lora: LoraConfig,
    device: Device,
    dtype: DType,
) -> anyhow::Result<TrainingClient> {
    from_base(
        load_base_model(base_model, dtype, &device)?,
        lora,
        device,
        dtype,
    )
}

/// Attach trainable LoRA adapters to a base resolved by the *engine* — its config,
/// tokenizer, and frozen weights extracted from an already-loaded engine model
/// (`hanzo_engine::models::llama_train::base_weights_for_training`), rather than
/// hanzo-train's standalone loader. Same [`TrainingClient`], different base source:
/// LoRA fine-tuning runs against the engine's own loaded weights.
pub fn create_lora_training_client_from_engine(
    base: BaseModel,
    lora: LoraConfig,
    device: Device,
    dtype: DType,
) -> anyhow::Result<TrainingClient> {
    from_base(base, lora, device, dtype)
}

/// The single construction path shared by both constructors: freeze the base, inject the
/// LoRA `Var`s, and wrap it in a [`TrainingClient`]. The training logic lives only here.
fn from_base(
    base: BaseModel,
    lora: LoraConfig,
    device: Device,
    dtype: DType,
) -> anyhow::Result<TrainingClient> {
    anyhow::ensure!(
        crate::provenance::is_valid_sha256_hex(&base.base_model_sha256),
        "BaseModel must carry a valid measured 64-hex base_model_sha256 (fail-closed)"
    );
    let varmap = VarMap::new();
    let model = LoraModel::new(&base.config, &base.weights, &lora, &varmap)?;
    Ok(TrainingClient {
        model,
        varmap,
        lora,
        tokenizer: base.tokenizer,
        eos_token_id: base.eos_token_id,
        bos_token_id: base.bos_token_id,
        base_model_sha256: base.base_model_sha256,
        dataset_sha256: None,
        batch_hasher: Sha256::new(),
        batches_seen: 0,
        steps: 0,
        loss_curve: Vec::new(),
        device,
        dtype,
        optimizer: None,
        grads: None,
    })
}

impl TrainingClient {
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }
    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }
    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }
    pub fn device(&self) -> &Device {
        &self.device
    }
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn base_model_sha256(&self) -> &str {
        &self.base_model_sha256
    }
    pub fn set_dataset_sha256(&mut self, sha256: String) {
        self.dataset_sha256 = Some(sha256);
    }
    pub fn steps(&self) -> usize {
        self.steps
    }
    pub fn loss_curve(&self) -> &[f32] {
        &self.loss_curve
    }
    pub fn effective_dataset_sha256(&self) -> Option<String> {
        if let Some(ref ds) = self.dataset_sha256 {
            return Some(ds.clone());
        }
        if self.batches_seen > 0 {
            return Some(hex::encode(self.batch_hasher.clone().finalize()));
        }
        None
    }
    pub fn num_trainable_params(&self) -> usize {
        self.varmap
            .all_vars()
            .iter()
            .map(|v| v.as_tensor().elem_count())
            .sum()
    }

    /// BOS (if the model has one) + tokenized `text` — the prompt encoding
    /// used by `sample` callers everywhere.
    pub fn encode_prompt(&self, text: &str) -> anyhow::Result<Vec<u32>> {
        let mut ids = Vec::new();
        if let Some(b) = self.bos_token_id {
            ids.push(b);
        }
        ids.extend(
            self.tokenizer
                .encode(text, false)
                .map_err(anyhow::Error::msg)?
                .get_ids()
                .iter()
                .copied(),
        );
        Ok(ids)
    }

    /// Decode sampled token ids to text, skipping special tokens.
    pub fn decode(&self, tokens: &[u32]) -> anyhow::Result<String> {
        self.tokenizer
            .decode(tokens, true)
            .map_err(anyhow::Error::msg)
    }

    /// Forward the batch with gradient tracking, compute mask-weighted next-token
    /// cross-entropy, and backward. Gradients accumulate until [`Self::optim_step`].
    pub fn forward_backward(&mut self, data: &[Datum]) -> anyhow::Result<ForwardBackwardOutput> {
        if data.is_empty() {
            anyhow::bail!("forward_backward called with an empty batch");
        }

        let mut nll_sums: Vec<Tensor> = Vec::with_capacity(data.len());
        let mut total_weight = 0f32;

        for datum in data {
            datum.validate()?;
            let n = datum.model_input.len();
            let active_count = datum.weights.iter().filter(|&&w| w != 0.0).count();
            if active_count == 0 {
                continue;
            }

            let input = Tensor::from_slice(datum.model_input.to_ints(), (1, n), &self.device)?;
            let hs = self.model.forward_hidden(&input)?; // (1, n, hidden)
            let hidden = hs.dim(D::Minus1)?;
            let hs_2d = hs.reshape((n, hidden))?;

            if active_count == n {
                let targets =
                    Tensor::from_slice(datum.target_tokens.as_slice(), (n,), &self.device)?;
                let weights = Tensor::from_slice(datum.weights.as_slice(), (n,), &self.device)?;
                let logits = self.model.project_logits(&hs_2d)?;
                nll_sums.push(crate::loss::masked_nll_sum(&logits, &targets, &weights)?);
            } else {
                // Sparse projection: only compute `lm_head` + `log_softmax` on supervised
                // (non-zero weight) positions. Mathematically identical to projecting all
                // `n` positions and multiplying masked positions by 0, while avoiding
                // 60-90% of `(hidden x vocab)` forward/backward compute on SFT prompts.
                let mut active_idx = Vec::with_capacity(active_count);
                let mut active_targets = Vec::with_capacity(active_count);
                let mut active_weights = Vec::with_capacity(active_count);
                for (i, (&t, &w)) in datum
                    .target_tokens
                    .iter()
                    .zip(datum.weights.iter())
                    .enumerate()
                {
                    if w != 0.0 {
                        active_idx.push(i as u32);
                        active_targets.push(t);
                        active_weights.push(w);
                    }
                }
                let idx = Tensor::from_vec(active_idx, (active_count,), &self.device)?;
                let targets = Tensor::from_vec(active_targets, (active_count,), &self.device)?;
                let weights = Tensor::from_vec(active_weights, (active_count,), &self.device)?;
                let active_hs = hs_2d.index_select(&idx, 0)?;
                let logits = self.model.project_logits(&active_hs)?;
                nll_sums.push(crate::loss::masked_nll_sum(&logits, &targets, &weights)?);
            }
            total_weight += datum.trained_tokens();
        }

        if total_weight <= 0.0 || nll_sums.is_empty() {
            anyhow::bail!("batch has no supervised tokens (all loss weights are zero)");
        }

        let mut total_nll = nll_sums[0].clone();
        for t in &nll_sums[1..] {
            total_nll = (total_nll + t)?;
        }
        let loss = (total_nll * (1.0 / total_weight as f64))?;
        let loss_val = loss.to_dtype(DType::F32)?.to_scalar::<f32>()?;

        let grads = loss.backward()?;
        match self.grads.take() {
            None => self.grads = Some(grads),
            Some(mut acc) => {
                acc.extend(grads)?;
                self.grads = Some(acc);
            }
        }

        let mut out = ForwardBackwardOutput {
            loss: loss_val,
            num_tokens: total_weight as usize,
            ..Default::default()
        };
        out.metrics.insert("loss".into(), loss_val);
        self.loss_curve.push(loss_val);
        self.batches_seen += 1;
        for datum in data {
            self.batch_hasher
                .update((datum.model_input.len() as u64).to_be_bytes());
            for &tok in datum.model_input.to_ints() {
                self.batch_hasher.update(tok.to_be_bytes());
            }
            for &tgt in &datum.target_tokens {
                self.batch_hasher.update(tgt.to_be_bytes());
            }
        }
        Ok(out)
    }

    /// Apply AdamW to the accumulated gradients and clear them. The optimizer (and
    /// its momentum state) persists across calls; hyperparameters are refreshed each step.
    pub fn optim_step(&mut self, params: AdamParams) -> anyhow::Result<()> {
        let grads = self
            .grads
            .take()
            .ok_or_else(|| anyhow::anyhow!("optim_step called before forward_backward"))?;

        match &mut self.optimizer {
            None => {
                self.optimizer = Some(AdamW::new(self.varmap.all_vars(), params.to_hanzo())?);
            }
            Some(opt) => opt.set_params(params.to_hanzo()),
        }
        self.optimizer.as_mut().unwrap().step(&grads)?;
        self.steps += 1;
        Ok(())
    }

    /// Evaluate a held-out dataset without building an autograd graph.
    ///
    /// Computes mean masked CE, greedy token top-1 accuracy, row exact-match
    /// rate, and first-token BOS collapse diagnostics from the single forward
    /// pass logits (zero extra forward passes).
    pub fn eval_held_out(&self, data: &[Datum]) -> anyhow::Result<HeldOutEval> {
        anyhow::ensure!(
            !data.is_empty(),
            "eval_held_out called with an empty held-out dataset"
        );

        let mut total_nll = 0.0f64;
        let mut total_weight = 0.0f64;
        let mut total_top1_correct = 0usize;
        let mut total_tokens = 0usize;
        let mut exact_rows = 0usize;
        let mut rows_evaluated = 0usize;
        let mut first_preds: Vec<FirstTokenPred> = Vec::with_capacity(data.len());
        let mut first_targets: Vec<u32> = Vec::with_capacity(data.len());

        for datum in data {
            datum.validate()?;
            let n = datum.model_input.len();
            let active_count = datum.weights.iter().filter(|&&w| w != 0.0).count();
            if active_count == 0 {
                continue;
            }

            let mut active_idx = Vec::with_capacity(active_count);
            let mut active_targets = Vec::with_capacity(active_count);
            let mut active_weights = Vec::with_capacity(active_count);
            for (i, (&t, &w)) in datum
                .target_tokens
                .iter()
                .zip(datum.weights.iter())
                .enumerate()
            {
                if w != 0.0 {
                    active_idx.push(i as u32);
                    active_targets.push(t);
                    active_weights.push(w);
                }
            }

            let input = Tensor::from_slice(datum.model_input.to_ints(), (1, n), &self.device)?;
            let hs = self.model.forward_hidden_detached(&input)?;
            let hidden = hs.dim(D::Minus1)?;
            let hs_2d = hs.reshape((n, hidden))?;

            let logits = if active_count == n {
                self.model.project_logits(&hs_2d)?
            } else {
                let idx = Tensor::from_vec(active_idx, (active_count,), &self.device)?;
                let active_hs = hs_2d.index_select(&idx, 0)?;
                self.model.project_logits(&active_hs)?
            }
            .to_dtype(DType::F32)?;

            let targets_t =
                Tensor::from_slice(active_targets.as_slice(), (active_count,), &self.device)?;
            let weights_t =
                Tensor::from_slice(active_weights.as_slice(), (active_count,), &self.device)?;
            let nll_sum = crate::loss::masked_nll_sum(&logits, &targets_t, &weights_t)?
                .to_scalar::<f32>()? as f64;
            total_nll += nll_sum;
            total_weight += datum.trained_tokens() as f64;

            // Reuse the exact same logits tensor for greedy top-1, exact match,
            // and first-token BOS collapse detection (zero extra forward passes).
            let preds = logits.argmax(D::Minus1)?.to_vec1::<u32>()?;
            let mut row_exact = true;
            for (&pred, &tgt) in preds.iter().zip(active_targets.iter()) {
                if pred == tgt {
                    total_top1_correct += 1;
                } else {
                    row_exact = false;
                }
            }
            total_tokens += active_count;
            if row_exact {
                exact_rows += 1;
            }
            rows_evaluated += 1;

            let first_pred = preds[0];
            let raw_text = self
                .tokenizer
                .decode(&[first_pred], false)
                .unwrap_or_default();
            let clean_text = self
                .tokenizer
                .decode(&[first_pred], true)
                .unwrap_or_default();
            let is_special_token = Some(first_pred) == self.eos_token_id
                || Some(first_pred) == self.bos_token_id
                || (!raw_text.is_empty() && clean_text.trim().is_empty());
            first_preds.push(FirstTokenPred {
                token_id: first_pred,
                raw_text,
                is_special_token,
            });
            first_targets.push(active_targets[0]);
        }

        anyhow::ensure!(
            rows_evaluated > 0 && total_weight > 0.0 && total_tokens > 0,
            "held-out dataset has no supervised tokens (all loss weights are zero)"
        );

        let bos_report = detect_bos_collapse_detailed(
            &first_preds,
            Some(&first_targets),
            DEFAULT_BOS_COLLAPSE_SHARE,
        );

        Ok(HeldOutEval {
            held_out_ce: total_nll / total_weight,
            held_out_top1: total_top1_correct as f64 / total_tokens as f64,
            held_out_exact: exact_rows as f64 / rows_evaluated as f64,
            rows_evaluated,
            tokens_evaluated: total_tokens,
            bos_report,
        })
    }

    /// Decode up to `params.max_tokens` new tokens from the current weights using
    /// detached per-layer KV caching (prefill once, then 1 token per decode step).
    /// Returns only the newly generated tokens (Tinker's `sample`).
    pub fn sample(&self, input: &ModelInput, params: &SamplingParams) -> anyhow::Result<Vec<u32>> {
        if input.tokens.is_empty() || params.max_tokens == 0 {
            return Ok(Vec::new());
        }
        let mut generated = Vec::with_capacity(params.max_tokens);
        let mut rng = StdRng::seed_from_u64(params.seed);
        let mut cache = self.model.new_kv_cache();

        // Prefill the prompt once, populating the KV cache and projecting only the final token.
        let prompt_len = input.tokens.len();
        let prompt_ids = Tensor::from_slice(input.tokens.as_slice(), (1, prompt_len), &self.device)?;
        let mut logits = self
            .model
            .forward_last_logits_cached(&prompt_ids, 0, &mut cache)?;
        let mut pos = prompt_len;

        for step in 0..params.max_tokens {
            let last = logits.flatten_all()?.to_dtype(DType::F32)?;
            let next = pick_token(&last.to_vec1::<f32>()?, params, &mut rng);
            generated.push(next);
            if Some(next) == self.eos_token_id
                || params.stop_tokens.contains(&next)
                || step + 1 >= params.max_tokens
            {
                break;
            }
            let step_ids = Tensor::from_slice(&[next], (1, 1), &self.device)?;
            logits = self
                .model
                .forward_last_logits_cached(&step_ids, pos, &mut cache)?;
            pos += 1;
        }
        Ok(generated)
    }

    /// Write the LoRA adapter (`adapter_model.safetensors`, `adapter_config.json`) AND
    /// a verified canonical `provenance_receipt.json` (with optional ML-DSA-65 attestation).
    pub fn save_weights_with_receipt(
        &self,
        dir: impl AsRef<Path>,
        signing_seed: Option<&[u8; 32]>,
        chain_id: Option<u64>,
    ) -> anyhow::Result<(PathBuf, TrainingProvenanceReceipt)> {
        let dataset_sha = self.effective_dataset_sha256();
        let ctx = SaveProvenanceContext {
            base_model_sha256: &self.base_model_sha256,
            dataset_sha256: dataset_sha.as_deref(),
            steps: self.steps,
            loss_curve: &self.loss_curve,
            trainable_params: self.num_trainable_params(),
            hardware: HardwareFingerprint::detect(&self.device, self.dtype),
            signing_seed,
            chain_id,
        };
        crate::save::write_adapter_with_provenance(dir, self.model.adapters(), &self.lora, &ctx)
    }

    /// Write the LoRA adapter (safetensors + `adapter_config.json` + `provenance_receipt.json`)
    /// in PEFT layout so the engine's inference loader can pick it up. Returns the adapter directory.
    pub fn save_weights_and_get_sampling_client(
        &self,
        dir: impl AsRef<Path>,
    ) -> anyhow::Result<PathBuf> {
        let (path, _receipt) = self.save_weights_with_receipt(dir, None, None)?;
        Ok(path)
    }
}

/// Sample one token id from raw logits under `params`.
fn pick_token(logits: &[f32], params: &SamplingParams, rng: &mut StdRng) -> u32 {
    if params.temperature <= 0.0 {
        return argmax(logits);
    }

    // Strict total-order descending comparator: maps NaN -> -inf before total_cmp so
    // select_nth_unstable_by / sort_by never violate strict weak ordering on NaN logits.
    let cmp_desc = |a: &(usize, f32), b: &(usize, f32)| {
        let va = if a.1.is_nan() { f32::NEG_INFINITY } else { a.1 };
        let vb = if b.1.is_nan() { f32::NEG_INFINITY } else { b.1 };
        vb.total_cmp(&va).then_with(|| a.0.cmp(&b.0))
    };

    // temperature scale
    let inv_t = 1.0 / params.temperature as f32;
    let mut scaled: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, v * inv_t))
        .collect();

    // top-k filter: O(V) partial selection + O(k log k) sort instead of O(V log V) full vocab sort.
    if params.top_k > 0 && (params.top_k as usize) < scaled.len() {
        let k = params.top_k as usize;
        scaled.select_nth_unstable_by(k, cmp_desc);
        scaled.truncate(k);
        scaled.sort_by(cmp_desc);
    }

    // softmax over the (possibly filtered) candidates, giving NaN entries zero mass.
    let max = scaled.iter().fold(f32::NEG_INFINITY, |m, &(_, v)| {
        if v.is_nan() { m } else { m.max(v) }
    });
    if !max.is_finite() {
        return scaled.first().map(|&(i, _)| i as u32).unwrap_or(0);
    }
    let mut probs: Vec<(usize, f32)> = scaled
        .iter()
        .map(|&(i, v)| {
            let w = if v.is_nan() { 0.0 } else { (v - max).exp() };
            (i, w)
        })
        .collect();
    let sum: f32 = probs.iter().map(|&(_, p)| p).sum();
    if sum <= 0.0 || !sum.is_finite() {
        return probs.first().map(|&(i, _)| i as u32).unwrap_or(0);
    }
    for p in probs.iter_mut() {
        p.1 /= sum;
    }

    // top-p (nucleus) filter
    if params.top_p < 1.0 {
        probs.sort_by(cmp_desc);
        let mut cum = 0f32;
        let mut keep = probs.len();
        for (idx, &(_, p)) in probs.iter().enumerate() {
            cum += p;
            if cum >= params.top_p as f32 {
                keep = idx + 1;
                break;
            }
        }
        probs.truncate(keep);
        let renorm: f32 = probs.iter().map(|&(_, p)| p).sum();
        if renorm > 0.0 && renorm.is_finite() {
            for p in probs.iter_mut() {
                p.1 /= renorm;
            }
        }
    }

    // inverse-CDF sample
    let u: f32 = rng.random();
    let mut cum = 0f32;
    for &(i, p) in &probs {
        cum += p;
        if u <= cum {
            return i as u32;
        }
    }
    probs.last().map(|&(i, _)| i as u32).unwrap_or(0)
}

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
            if v > bv {
                (i, v)
            } else {
                (bi, bv)
            }
        })
        .0 as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pick_token_handles_nan_logits_with_top_k_and_top_p_without_panicking() {
        let logits = vec![
            f32::NAN,
            -2.0,
            f32::NAN,
            5.0,
            f32::NAN,
            4.5,
            f32::NAN,
            -1.0,
            f32::NAN,
        ];
        let finite_indices = [1u32, 3, 5, 7];

        // Case 1: both top-k and top-p enabled with multiple NaNs.
        let params_both = SamplingParams {
            temperature: 0.8,
            top_k: 3,
            top_p: 0.9,
            seed: 42,
            ..SamplingParams::default()
        };
        let mut rng = StdRng::seed_from_u64(params_both.seed);
        for _ in 0..64 {
            let tok = pick_token(&logits, &params_both, &mut rng);
            assert!(
                finite_indices.contains(&tok),
                "expected finite token from {finite_indices:?}, got {tok}"
            );
        }

        // Case 2: top-k larger than finite count (NaNs survive into softmax + top-p).
        let params_top_p = SamplingParams {
            temperature: 1.0,
            top_k: 6,
            top_p: 0.95,
            seed: 99,
            ..SamplingParams::default()
        };
        let mut rng2 = StdRng::seed_from_u64(params_top_p.seed);
        for _ in 0..64 {
            let tok = pick_token(&logits, &params_top_p, &mut rng2);
            assert!(
                finite_indices.contains(&tok),
                "expected finite token when NaNs enter softmax/top-p, got {tok}"
            );
        }

        // Case 3: all-NaN logits must not panic and must return an in-range token id.
        let all_nan = vec![f32::NAN; 5];
        let mut rng3 = StdRng::seed_from_u64(7);
        let tok = pick_token(&all_nan, &params_both, &mut rng3);
        assert!((tok as usize) < all_nan.len(), "out-of-range token {tok}");
    }
}
