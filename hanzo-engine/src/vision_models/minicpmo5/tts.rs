#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! Streaming TTS decoder (`MiniCpmTts`) and 24 kHz neural vocoder (`Token2Wav`) for
//! `openbmb/MiniCPM-o-5_5`.
//!
//! - [`MiniCpmTts`]: `20L` Llama-style autoregressive audio-token decoder with incremental KV
//!   cache (`hidden_size = 768`, `intermediate_size = 3072`, `12` heads, `num_audio_tokens = 6562`),
//!   conditioned on LLM text tokens and/or projected LLM hidden states (`tokens_and_hidden_merge`).
//! - [`Token2Wav`]: Streaming 24 kHz PCM16 synthesizer (S3Tokenizer / Step-Audio token embedding +
//!   lightweight Euler flow-matching mel refinement + causal upsampling conv stack) with
//!   chunk-level overlap-add state so first audio emits within a single frame.

use std::sync::Arc;

use hanzo_ml::{DType, Device, IndexOp, Module, Result, Tensor, D};
use hanzo_nn::{Conv1d, Conv1dConfig, Embedding, Linear};
use hanzo_quant::ShardedVarBuilder;

use crate::attention::{naive_sdpa, SdpaParams};
use crate::kv_cache::KvCache;
use crate::layers::{conv1d, embedding, linear, linear_no_bias, repeat_kv, RmsNorm, RotaryEmbedding};
use crate::speech_models::utils::Sample;

use super::config::MiniCpmTtsConfig;

pub const TOKEN2WAV_SAMPLE_RATE_HZ: u32 = 24_000;
const L2_NORM_EPS: f64 = 1e-6;

/// Causal additive attention mask `[1, 1, q_len, kv_len]` when `q_len > 1`.
fn causal_mask(
    q_len: usize,
    past_len: usize,
    dtype: DType,
    device: &Device,
) -> Result<Option<Tensor>> {
    if q_len <= 1 {
        return Ok(None);
    }
    let kv_len = past_len + q_len;
    let mut data = vec![0f32; q_len * kv_len];
    for qi in 0..q_len {
        let abs_q = past_len + qi;
        for kj in (abs_q + 1)..kv_len {
            data[qi * kv_len + kj] = f32::NEG_INFINITY;
        }
    }
    Ok(Some(
        Tensor::from_vec(data, (1, 1, q_len, kv_len), device)?.to_dtype(dtype)?,
    ))
}

struct LlamaTtsAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    rope: Arc<RotaryEmbedding>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sdpa_params: SdpaParams,
}

impl LlamaTtsAttention {
    fn new(
        cfg: &MiniCpmTtsConfig,
        rope: Arc<RotaryEmbedding>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;
        let hd = cfg.head_dim();
        Ok(Self {
            q_proj: linear_no_bias(h, nh * hd, vb.pp("q_proj"))?,
            k_proj: linear_no_bias(h, nkv * hd, vb.pp("k_proj"))?,
            v_proj: linear_no_bias(h, nkv * hd, vb.pp("v_proj"))?,
            o_proj: linear_no_bias(nh * hd, h, vb.pp("o_proj"))?,
            rope,
            num_heads: nh,
            num_kv_heads: nkv,
            head_dim: hd,
            sdpa_params: SdpaParams {
                n_kv_groups: nh / nkv.max(1),
                softcap: None,
                softmax_scale: 1.0 / (hd as f32).sqrt(),
                sliding_window: None,
                sinks: None,
            },
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        seqlen_offset: usize,
        mask: Option<&Tensor>,
        kv_cache: &mut KvCache,
    ) -> Result<Tensor> {
        let (b, t, _) = xs.dims3()?;
        let q = self
            .q_proj
            .forward(xs)?
            .reshape((b, t, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_proj
            .forward(xs)?
            .reshape((b, t, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(xs)?
            .reshape((b, t, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let (q, k) = self.rope.forward(&q, &k, &[seqlen_offset])?;
        let (k, v) = kv_cache.append(&k.contiguous()?, &v.contiguous()?)?;
        let k = repeat_kv(k, self.sdpa_params.n_kv_groups)?;
        let v = repeat_kv(v, self.sdpa_params.n_kv_groups)?;

        let attn = naive_sdpa(
            &q.contiguous()?,
            &k.contiguous()?,
            &v.contiguous()?,
            mask,
            &self.sdpa_params,
        )?;
        let attn = attn.transpose(1, 2)?.reshape((b, t, ()))?;
        self.o_proj.forward(&attn)
    }
}

struct LlamaTtsMlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl LlamaTtsMlp {
    fn new(hidden_size: usize, intermediate_size: usize, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            gate_proj: linear_no_bias(hidden_size, intermediate_size, vb.pp("gate_proj"))?,
            up_proj: linear_no_bias(hidden_size, intermediate_size, vb.pp("up_proj"))?,
            down_proj: linear_no_bias(intermediate_size, hidden_size, vb.pp("down_proj"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let gate = self.gate_proj.forward(xs)?.silu()?;
        let up = self.up_proj.forward(xs)?;
        self.down_proj.forward(&(gate * up)?)
    }
}

struct LlamaTtsLayer {
    self_attn: LlamaTtsAttention,
    mlp: LlamaTtsMlp,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
}

impl LlamaTtsLayer {
    fn new(
        cfg: &MiniCpmTtsConfig,
        rope: Arc<RotaryEmbedding>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        Ok(Self {
            self_attn: LlamaTtsAttention::new(cfg, rope, vb.pp("self_attn"))?,
            mlp: LlamaTtsMlp::new(cfg.hidden_size, cfg.intermediate_size, vb.pp("mlp"))?,
            input_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("input_layernorm"),
            )?,
            post_attention_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        seqlen_offset: usize,
        mask: Option<&Tensor>,
        kv_cache: &mut KvCache,
    ) -> Result<Tensor> {
        let residual = xs;
        let h = self.input_layernorm.forward(xs)?;
        let h = self.self_attn.forward(&h, seqlen_offset, mask, kv_cache)?;
        let xs = (residual + h)?;
        let residual = &xs;
        let h = self.post_attention_layernorm.forward(&xs)?;
        let h = self.mlp.forward(&h)?;
        residual + h
    }
}

/// `MiniCPM-o-5_5` Llama-style streaming audio-token AR decoder (`20L`, `hidden = 768`,
/// `num_audio_tokens = 6562`) with incremental KV caches.
pub struct MiniCpmTts {
    emb_code: Embedding,
    emb_text: Embedding,
    llm_proj_fc1: Linear,
    llm_proj_fc2: Linear,
    layers: Vec<LlamaTtsLayer>,
    norm: RmsNorm,
    head_code: Linear,
    cfg: MiniCpmTtsConfig,
    device: Device,
    dtype: DType,
}

impl MiniCpmTts {
    pub fn new(cfg: &MiniCpmTtsConfig, vb: ShardedVarBuilder, device: Device) -> Result<Self> {
        let dtype = vb.dtype();
        let rope = Arc::new(RotaryEmbedding::new(
            cfg.rope_theta as f32,
            cfg.head_dim(),
            cfg.max_position_embeddings.max(64),
            &device,
            true,
            dtype,
        )?);

        let emb_code = embedding(
            cfg.num_audio_tokens,
            cfg.hidden_size,
            vb.pp("emb_code"),
            &None,
        )?;
        let emb_text = embedding(
            cfg.num_text_tokens,
            cfg.hidden_size,
            vb.pp("emb_text"),
            &None,
        )?;

        let vb_proj = vb.pp("llm_projector");
        let llm_proj_fc1 = linear(
            cfg.llm_hidden_size,
            cfg.llm_intermediate_size,
            vb_proj.pp("fc1"),
        )?;
        let llm_proj_fc2 = linear(
            cfg.llm_intermediate_size,
            cfg.hidden_size,
            vb_proj.pp("fc2"),
        )?;

        let vb_layers = vb.pp("model").pp("layers");
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(LlamaTtsLayer::new(cfg, rope.clone(), vb_layers.pp(i))?);
        }
        let norm = RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("model").pp("norm"))?;
        let head_code = linear_no_bias(cfg.hidden_size, cfg.num_audio_tokens, vb.pp("head_code"))?;

        Ok(Self {
            emb_code,
            emb_text,
            llm_proj_fc1,
            llm_proj_fc2,
            layers,
            norm,
            head_code,
            cfg: cfg.clone(),
            device,
            dtype,
        })
    }

    pub fn config(&self) -> &MiniCpmTtsConfig {
        &self.cfg
    }

    /// Allocate one fresh incremental [`KvCache`] per TTS Llama decoder layer.
    pub fn new_kv_caches(&self) -> Vec<KvCache> {
        let max_len = self.cfg.max_position_embeddings.max(64);
        let init_cap = max_len.min(64);
        (0..self.layers.len())
            .map(|_| KvCache::new_normal(2, max_len, init_cap))
            .collect()
    }

    pub fn reset_kv_caches(caches: &mut [KvCache]) {
        for c in caches.iter_mut() {
            c.reset();
        }
    }

    /// Project LLM hidden state `[B, T, llm_hidden_size]` -> `[B, T, hidden_size]` with optional L2 norm.
    pub fn project_llm_hidden(&self, llm_hidden: &Tensor) -> Result<Tensor> {
        let h = self
            .llm_proj_fc1
            .forward(&llm_hidden.to_dtype(self.dtype)?)?
            .silu()?;
        let h = self.llm_proj_fc2.forward(&h)?;
        if self.cfg.normalize_projected_hidden
            && self.cfg.normalize_projected_hidden_type == "l2_norm"
        {
            let norm = h
                .to_dtype(DType::F32)?
                .sqr()?
                .sum_keepdim(D::Minus1)?
                .affine(1.0, L2_NORM_EPS)?
                .sqrt()?
                .to_dtype(h.dtype())?;
            h.broadcast_div(&norm)
        } else {
            Ok(h)
        }
    }

    fn forward_embeds(&self, embeds: &Tensor, caches: &mut [KvCache]) -> Result<Tensor> {
        if caches.len() != self.layers.len() {
            hanzo_ml::bail!(
                "MiniCpmTts expected {} KV caches, got {}",
                self.layers.len(),
                caches.len()
            );
        }
        let seqlen_offset = caches.first().map_or(0, KvCache::current_seq_len);
        let q_len = embeds.dim(1)?;
        let mask = causal_mask(q_len, seqlen_offset, self.dtype, &self.device)?;

        let mut xs = embeds.to_dtype(self.dtype)?;
        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            xs = layer.forward(&xs, seqlen_offset, mask.as_ref(), cache)?;
        }
        let xs = self.norm.forward(&xs)?;
        self.head_code.forward(&xs)
    }

    /// Condition the streaming TTS decoder on newly emitted LLM text tokens and optional LLM
    /// hidden states (`tokens_and_hidden_merge`), advancing the persistent KV cache and returning
    /// the last-position audio-token logits `[1, 1, num_audio_tokens]`.
    pub fn prefill_condition(
        &self,
        text_token_ids: &[u32],
        llm_hidden: Option<&Tensor>,
        caches: &mut [KvCache],
    ) -> Result<Tensor> {
        let max_text = self.cfg.num_text_tokens.max(1) as u32;
        let cond_embeds = if !text_token_ids.is_empty() {
            let clamped: Vec<u32> = text_token_ids.iter().map(|&id| id % max_text).collect();
            let ids = Tensor::from_vec(clamped, (1, text_token_ids.len()), &self.device)?;
            let text_emb = self.emb_text.forward(&ids)?;
            if let Some(hid) = llm_hidden {
                let proj = self.project_llm_hidden(hid)?;
                let len = text_emb.dim(1)?.min(proj.dim(1)?);
                (text_emb.narrow(1, 0, len)? + proj.narrow(1, 0, len)?)?
            } else {
                text_emb
            }
        } else if let Some(hid) = llm_hidden {
            self.project_llm_hidden(hid)?
        } else {
            // Seed with audio token 0 when neither text nor hidden conditioning is provided.
            let bos = Tensor::from_vec(vec![0u32], (1, 1), &self.device)?;
            self.emb_code.forward(&bos)?
        };

        let logits = self.forward_embeds(&cond_embeds, caches)?;
        let last = logits.dim(1)? - 1;
        logits.i((.., last..last + 1, ..))
    }

    /// Single incremental audio-token decode step using the persistent KV cache.
    pub fn step_audio_token(&self, audio_token: u32, caches: &mut [KvCache]) -> Result<Tensor> {
        let id = audio_token % (self.cfg.num_audio_tokens.max(1) as u32);
        let tok = Tensor::from_vec(vec![id], (1, 1), &self.device)?;
        let emb = self.emb_code.forward(&tok)?;
        self.forward_embeds(&emb, caches)
    }

    /// Stream up to `max_tokens` audio tokens for the current TDM slot.
    /// Returns `(generated_audio_tokens, hit_eos)`.
    pub fn generate_chunk(
        &self,
        text_token_ids: &[u32],
        llm_hidden: Option<&Tensor>,
        max_tokens: usize,
        caches: &mut [KvCache],
    ) -> Result<(Vec<u32>, bool)> {
        if max_tokens == 0 {
            return Ok((Vec::new(), false));
        }
        let eos = self.cfg.audio_eos_token_id();
        let mut logits = self.prefill_condition(text_token_ids, llm_hidden, caches)?;
        let mut out = Vec::with_capacity(max_tokens);
        let mut hit_eos = false;

        for step in 0..max_tokens {
            let next_tok = argmax_last_logit(&logits)?;
            if next_tok == eos {
                hit_eos = true;
                break;
            }
            out.push(next_tok);
            if step + 1 < max_tokens {
                logits = self.step_audio_token(next_tok, caches)?;
            }
        }
        Ok((out, hit_eos))
    }
}

fn argmax_last_logit(logits: &Tensor) -> Result<u32> {
    let last = logits.dim(1)? - 1;
    let row = logits
        .i((0, last, ..))?
        .to_dtype(DType::F32)?
        .to_vec1::<f32>()?;
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    Ok(best_i as u32)
}

/// Configuration for the streaming 24 kHz [`Token2Wav`] vocoder.
#[derive(Debug, Clone)]
pub struct Token2WavConfig {
    pub num_audio_tokens: usize,
    pub hidden_dim: usize,
    pub mel_bins: usize,
    pub flow_steps: usize,
    pub upsample_factors: Vec<usize>,
    pub prelook_size: usize,
    pub sample_rate_hz: u32,
}

impl Token2WavConfig {
    pub fn from_tts_config(tts: &MiniCpmTtsConfig) -> Self {
        Self {
            num_audio_tokens: tts.num_audio_tokens,
            hidden_dim: tts.hidden_size,
            mel_bins: tts.num_mel_bins.max(16),
            flow_steps: tts.s3_stream_n_timesteps.clamp(1, 10),
            // 25 Hz S3 tokens * (16 * 15 * 4 = 960) = 24,000 Hz.
            upsample_factors: vec![16, 15, 4],
            prelook_size: tts.s3_stream_prelook_size,
            sample_rate_hz: TOKEN2WAV_SAMPLE_RATE_HZ,
        }
    }

    pub fn samples_per_token(&self) -> usize {
        self.upsample_factors
            .iter()
            .copied()
            .fold(1usize, |acc, f| acc.saturating_mul(f.max(1)))
    }
}

/// Streaming state across consecutive [`Token2Wav`] chunk calls (click-free crossfade + stats).
#[derive(Debug, Clone, Default)]
pub struct Token2WavStreamState {
    emitted_tokens: usize,
    emitted_samples: usize,
    chunk_index: usize,
    tail_overlap: Vec<f32>,
}

impl Token2WavStreamState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn emitted_tokens(&self) -> usize {
        self.emitted_tokens
    }

    pub fn emitted_samples(&self) -> usize {
        self.emitted_samples
    }

    pub fn chunk_index(&self) -> usize {
        self.chunk_index
    }

    pub fn reset(&mut self) {
        self.emitted_tokens = 0;
        self.emitted_samples = 0;
        self.chunk_index = 0;
        self.tail_overlap.clear();
    }
}

/// Streaming 24 kHz PCM16 synthesizer converting discrete S3 audio tokens into waveforms
/// incrementally so first audio streams within a single token/frame.
pub struct Token2Wav {
    token_embed: Embedding,
    flow_fc1: Linear,
    flow_fc2: Linear,
    mel_in: Conv1d,
    up_convs: Vec<(Conv1d, usize)>,
    out_conv: Conv1d,
    cfg: Token2WavConfig,
    device: Device,
}

impl Token2Wav {
    pub fn new(cfg: Token2WavConfig, vb: ShardedVarBuilder, device: Device) -> Result<Self> {
        // Vocoder always executes in F32 for clean waveform fidelity.
        let vb = vb.set_dtype(DType::F32);
        let token_embed = embedding(
            cfg.num_audio_tokens,
            cfg.hidden_dim,
            vb.pp("token_embed"),
            &None,
        )?;
        let flow_fc1 = linear(cfg.hidden_dim, cfg.hidden_dim, vb.pp("flow_fc1"))?;
        let flow_fc2 = linear(cfg.hidden_dim, cfg.mel_bins, vb.pp("flow_fc2"))?;
        let mel_in = conv1d(
            cfg.mel_bins,
            cfg.hidden_dim,
            3,
            Conv1dConfig {
                padding: 1,
                ..Default::default()
            },
            vb.pp("mel_in"),
        )?;

        let mut up_convs = Vec::with_capacity(cfg.upsample_factors.len());
        let mut ch = cfg.hidden_dim;
        for (i, &factor) in cfg.upsample_factors.iter().enumerate() {
            let next_ch = (ch / 2).max(8);
            let conv = conv1d(
                ch,
                next_ch,
                3,
                Conv1dConfig {
                    padding: 1,
                    ..Default::default()
                },
                vb.pp("upsample").pp(i),
            )?;
            up_convs.push((conv, factor.max(1)));
            ch = next_ch;
        }
        let out_conv = conv1d(
            ch,
            1,
            3,
            Conv1dConfig {
                padding: 1,
                ..Default::default()
            },
            vb.pp("out_conv"),
        )?;

        Ok(Self {
            token_embed,
            flow_fc1,
            flow_fc2,
            mel_in,
            up_convs,
            out_conv,
            cfg,
            device,
        })
    }

    pub fn sample_rate_hz(&self) -> u32 {
        self.cfg.sample_rate_hz
    }

    pub fn samples_per_token(&self) -> usize {
        self.cfg.samples_per_token()
    }

    /// Synthesize a streaming chunk of audio tokens into normalized `[-1.0, 1.0]` `f32` samples.
    /// Emits audio immediately even for a single token (`tokens.len() == 1`).
    pub fn synthesize_chunk_f32(
        &self,
        tokens: &[u32],
        state: &mut Token2WavStreamState,
    ) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let vocab = self.cfg.num_audio_tokens.max(1) as u32;
        let clamped: Vec<u32> = tokens.iter().map(|&t| t % vocab).collect();
        let ids = Tensor::from_vec(clamped, (1, tokens.len()), &self.device)?;

        // Token embedding + Euler conditional flow refinement into mel frames [1, mel_bins, T].
        let cond = self.token_embed.forward(&ids)?;
        let steps = self.cfg.flow_steps.max(1);
        let dt = 1.0f64 / steps as f64;
        let mut mel = Tensor::zeros(
            (1usize, tokens.len(), self.cfg.mel_bins),
            DType::F32,
            &self.device,
        )?;
        for _ in 0..steps {
            let v = self.flow_fc2.forward(&self.flow_fc1.forward(&cond)?.silu()?)?;
            mel = (mel + v.affine(dt, 0.0)?)?;
        }

        // Upsample channels-first [1, mel_bins, T] -> [1, 1, T * samples_per_token].
        let mut h = self
            .mel_in
            .forward(&mel.transpose(1, 2)?.contiguous()?)?
            .silu()?;
        for (conv, factor) in &self.up_convs {
            if *factor > 1 {
                let (b, c, t) = h.dims3()?;
                h = h
                    .unsqueeze(3)?
                    .broadcast_as((b, c, t, *factor))?
                    .reshape((b, c, t * *factor))?
                    .contiguous()?;
            }
            h = conv.forward(&h)?.silu()?;
        }
        let wav = self.out_conv.forward(&h)?.tanh()?;
        let mut pcm = wav.flatten_all()?.to_vec1::<f32>()?;

        // Smooth chunk boundary with linear crossfade over up to 16 samples from previous chunk tail.
        let fade_len = state.tail_overlap.len().min(pcm.len());
        for (i, sample) in pcm.iter_mut().take(fade_len).enumerate() {
            let alpha = (i + 1) as f32 / (fade_len + 1) as f32;
            *sample = state.tail_overlap[i] * (1.0 - alpha) + *sample * alpha;
        }
        let keep = pcm.len().min(16);
        state.tail_overlap.clear();
        state.tail_overlap.extend_from_slice(&pcm[pcm.len() - keep..]);

        state.emitted_tokens += tokens.len();
        state.emitted_samples += pcm.len();
        state.chunk_index += 1;
        Ok(pcm)
    }

    /// Synthesize a streaming chunk directly into 24 kHz signed 16-bit PCM samples.
    pub fn synthesize_chunk_pcm16(
        &self,
        tokens: &[u32],
        state: &mut Token2WavStreamState,
    ) -> Result<Vec<i16>> {
        let f32_wav = self.synthesize_chunk_f32(tokens, state)?;
        Ok(f32_wav.iter().map(Sample::to_i16).collect())
    }
}
