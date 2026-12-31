#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! 1.0 s Time-Division Multiplexing (TDM) full-duplex session for `openbmb/MiniCPM-o-5_5`.
//!
//! Implements the `duplex_slot_protocol` loop:
//! ```text
//! [audio_unit(1.0 s @ 16 kHz)] -> [optional vision_unit] -> [listen | speak(text + tts -> 24 kHz PCM16)]
//! ```
//! with:
//! - Qwen3.5-MoE 3:1 hybrid backbone (`LayerType::LinearAttention` GDN recurrent conv/matrix state
//!   + `LayerType::FullAttention` GQA with partial RoPE and incremental [`KvCache`]) derived
//!   directly from [`MiniCpmO5Config::to_qwen3_5_moe_text_config`],
//! - Streaming [`MiniCpmAudioFrontend`] (80-bin Whisper log-mel + `audio_pool_step = 5` pooling),
//! - Streaming [`MiniCpmTts`] (incremental KV cache) + [`Token2Wav`] (first-frame 24 kHz PCM16),
//! - Instant barge-in cancellation (`barge_in()`) preserving conversation context while aborting
//!   in-flight speech synthesis, and full session `reset()`.

use std::sync::Arc;

use hanzo_ml::{DType, Device, IndexOp, Module, Result, Tensor};
use hanzo_nn::{Embedding, Linear};
use hanzo_quant::ShardedVarBuilder;

use crate::attention::{naive_sdpa, SdpaParams};
use crate::kv_cache::KvCache;
use crate::layers::{embedding, linear_no_bias, repeat_kv, RmsNorm, RotaryEmbedding};
use crate::ops::{
    moe_router_topk, MoeRouterScoreFunction, MoeRouterSelectedWeight, MoeRouterTopKConfig,
};
use crate::vision_models::qwen3_5_moe::config::{LayerType, TextConfig as Qwen3_5TextConfig};

use super::apm::MiniCpmAudioFrontend;
use super::config::{DuplexSlotProtocol, MiniCpmO5Config};
use super::tts::{MiniCpmTts, Token2Wav, Token2WavConfig, Token2WavStreamState};

/// Per-layer recurrent state for Qwen3.5 `LinearAttention` (GDN) layers.
#[derive(Clone)]
struct LinearRecurrentState {
    conv_buf: Tensor, // [1, d_conv, kernel - 1]
    ssm_state: Tensor, // [1, n_v_heads, k_dim, v_dim]
}

impl LinearRecurrentState {
    fn zeros(
        conv_dim: usize,
        conv_kernel: usize,
        n_v_heads: usize,
        k_dim: usize,
        v_dim: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let history = conv_kernel.saturating_sub(1).max(1);
        Ok(Self {
            conv_buf: Tensor::zeros((1, conv_dim, history), dtype, device)?,
            ssm_state: Tensor::zeros((1, n_v_heads, k_dim, v_dim), DType::F32, device)?,
        })
    }
}

/// Pure-Rust incremental Qwen3.5 GDN linear-attention block with rolling causal conv + gated delta state.
struct HybridLinearAttn {
    in_proj: Linear,
    gate_proj: Linear,
    conv_weight: Tensor, // [conv_dim, 1, kernel]
    o_proj: Linear,
    conv_dim: usize,
    conv_kernel: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    k_dim: usize,
    v_dim: usize,
}

impl HybridLinearAttn {
    fn new(cfg: &Qwen3_5TextConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let conv_dim = cfg.linear_conv_dim();
        let value_dim = cfg.linear_value_dim();
        let in_proj = linear_no_bias(cfg.hidden_size, conv_dim, vb.pp("in_proj_qkv"))?;
        let gate_proj = linear_no_bias(cfg.hidden_size, cfg.linear_num_value_heads * 2, vb.pp("in_proj_ba"))?;
        let conv_weight = vb.get((conv_dim, 1, cfg.linear_conv_kernel_dim), "conv1d.weight")?;
        let o_proj = linear_no_bias(value_dim, cfg.hidden_size, vb.pp("out_proj"))?;
        Ok(Self {
            in_proj,
            gate_proj,
            conv_weight,
            o_proj,
            conv_dim,
            conv_kernel: cfg.linear_conv_kernel_dim,
            n_k_heads: cfg.linear_num_key_heads,
            n_v_heads: cfg.linear_num_value_heads,
            k_dim: cfg.linear_key_head_dim,
            v_dim: cfg.linear_value_head_dim,
        })
    }

    fn new_state(&self, dtype: DType, device: &Device) -> Result<LinearRecurrentState> {
        LinearRecurrentState::zeros(
            self.conv_dim,
            self.conv_kernel,
            self.n_v_heads,
            self.k_dim,
            self.v_dim,
            dtype,
            device,
        )
    }

    /// Incremental token-by-token Gated DeltaNet recurrence over `[1, T, hidden_size]`.
    fn forward(&self, xs: &Tensor, state: &mut LinearRecurrentState) -> Result<Tensor> {
        let (b, t, _) = xs.dims3()?;
        debug_assert_eq!(b, 1, "duplex session runs single-stream batch=1");
        let dtype = xs.dtype();
        let device = xs.device();

        // Depthwise causal conv1d using rolling history buffer.
        let qkv_raw = self.in_proj.forward(xs)?.transpose(1, 2)?.contiguous()?; // [1, conv_dim, T]
        let combined = Tensor::cat(&[&state.conv_buf, &qkv_raw], 2)?;
        let hist = self.conv_kernel.saturating_sub(1).max(1);
        let total_len = combined.dim(2)?;
        state.conv_buf = combined.narrow(2, total_len - hist, hist)?.contiguous()?;

        let conv_out = combined
            .conv1d(&self.conv_weight, 0, 1, 1, self.conv_dim)?
            .narrow(2, 0, t)?
            .silu()?
            .transpose(1, 2)?
            .contiguous()?; // [1, T, conv_dim]

        let key_dim = self.n_k_heads * self.k_dim;
        let val_dim = self.n_v_heads * self.v_dim;
        let q_all = conv_out.narrow(2, 0, key_dim)?.to_dtype(DType::F32)?;
        let k_all = conv_out.narrow(2, key_dim, key_dim)?.to_dtype(DType::F32)?;
        let v_all = conv_out.narrow(2, 2 * key_dim, val_dim)?.to_dtype(DType::F32)?;

        let ba = self.gate_proj.forward(xs)?.to_dtype(DType::F32)?; // [1, T, 2*n_v_heads]
        let beta_all = hanzo_nn::ops::sigmoid(&ba.narrow(2, 0, self.n_v_heads)?)?;
        let decay_all = hanzo_nn::ops::sigmoid(&ba.narrow(2, self.n_v_heads, self.n_v_heads)?)?;

        let repeat_groups = (self.n_v_heads / self.n_k_heads.max(1)).max(1);
        let mut s = state.ssm_state.clone(); // [1, n_v_heads, k_dim, v_dim]
        let mut outputs = Vec::with_capacity(t);

        for step in 0..t {
            let mut q = q_all
                .narrow(1, step, 1)?
                .reshape((1, self.n_k_heads, 1, self.k_dim))?;
            let mut k = k_all
                .narrow(1, step, 1)?
                .reshape((1, self.n_k_heads, 1, self.k_dim))?;
            if repeat_groups > 1 {
                q = q
                    .unsqueeze(2)?
                    .broadcast_as((1, self.n_k_heads, repeat_groups, 1, self.k_dim))?
                    .reshape((1, self.n_v_heads, 1, self.k_dim))?
                    .contiguous()?;
                k = k
                    .unsqueeze(2)?
                    .broadcast_as((1, self.n_k_heads, repeat_groups, 1, self.k_dim))?
                    .reshape((1, self.n_v_heads, 1, self.k_dim))?
                    .contiguous()?;
            }
            // L2-normalize k for bounded recurrent energy.
            let k_norm = k
                .sqr()?
                .sum_keepdim(3)?
                .affine(1.0, 1e-6)?
                .sqrt()?;
            k = k.broadcast_div(&k_norm)?;

            let v = v_all
                .narrow(1, step, 1)?
                .reshape((1, self.n_v_heads, 1, self.v_dim))?;
            let beta = beta_all
                .narrow(1, step, 1)?
                .reshape((1, self.n_v_heads, 1, 1))?;
            let decay = decay_all
                .narrow(1, step, 1)?
                .reshape((1, self.n_v_heads, 1, 1))?;

            // Gated delta rule: S <- decay * S + beta * k^T (v - k S)
            let decayed = s.broadcast_mul(&decay)?;
            let pred = k.matmul(&decayed)?; // [1, n_v_heads, 1, v_dim]
            let delta = (v - pred)?.broadcast_mul(&beta)?;
            s = (decayed + k.transpose(2, 3)?.matmul(&delta)?)?;

            let y = q.matmul(&s)?.reshape((1, 1, val_dim))?;
            outputs.push(y);
        }

        state.ssm_state = s;
        let out = Tensor::cat(&outputs, 1)?.to_dtype(dtype)?.to_device(device)?;
        self.o_proj.forward(&out)
    }
}

/// Qwen3.5 full-attention block: GQA + partial RoPE (`partial_rotary_factor = 0.25`) +
/// optional sigmoid output gate (`attn_output_gate = true`) + incremental [`KvCache`].
struct HybridFullAttn {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    rope: Arc<RotaryEmbedding>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rot_dim: usize,
    attn_output_gate: bool,
    sdpa_params: SdpaParams,
}

impl HybridFullAttn {
    fn new(
        cfg: &Qwen3_5TextConfig,
        attn_output_gate: bool,
        rope: Arc<RotaryEmbedding>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let q_out = if attn_output_gate { nh * hd * 2 } else { nh * hd };
        Ok(Self {
            q_proj: linear_no_bias(h, q_out, vb.pp("q_proj"))?,
            k_proj: linear_no_bias(h, nkv * hd, vb.pp("k_proj"))?,
            v_proj: linear_no_bias(h, nkv * hd, vb.pp("v_proj"))?,
            o_proj: linear_no_bias(nh * hd, h, vb.pp("o_proj"))?,
            rope,
            num_heads: nh,
            num_kv_heads: nkv,
            head_dim: hd,
            rot_dim: cfg.rot_dim().min(hd),
            attn_output_gate,
            sdpa_params: SdpaParams {
                n_kv_groups: nh / nkv.max(1),
                softcap: None,
                softmax_scale: 1.0 / (hd as f32).sqrt(),
                sliding_window: None,
                sinks: None,
            },
        })
    }

    fn apply_partial_rope(
        &self,
        q: &Tensor,
        k: &Tensor,
        seqlen_offset: usize,
    ) -> Result<(Tensor, Tensor)> {
        if self.rot_dim == 0 {
            return Ok((q.clone(), k.clone()));
        }
        if self.rot_dim >= self.head_dim {
            return self.rope.forward(q, k, &[seqlen_offset]);
        }
        let q_rot = q.narrow(3, 0, self.rot_dim)?.contiguous()?;
        let q_pass = q.narrow(3, self.rot_dim, self.head_dim - self.rot_dim)?;
        let k_rot = k.narrow(3, 0, self.rot_dim)?.contiguous()?;
        let k_pass = k.narrow(3, self.rot_dim, self.head_dim - self.rot_dim)?;
        let (q_rot, k_rot) = self.rope.forward(&q_rot, &k_rot, &[seqlen_offset])?;
        Ok((
            Tensor::cat(&[&q_rot, &q_pass], 3)?,
            Tensor::cat(&[&k_rot, &k_pass], 3)?,
        ))
    }

    fn forward(
        &self,
        xs: &Tensor,
        seqlen_offset: usize,
        mask: Option<&Tensor>,
        kv_cache: &mut KvCache,
    ) -> Result<Tensor> {
        let (b, t, _) = xs.dims3()?;
        let (q_raw, out_gate) = if self.attn_output_gate {
            let qg = self
                .q_proj
                .forward(xs)?
                .reshape((b, t, self.num_heads, self.head_dim * 2))?;
            let q = qg.narrow(3, 0, self.head_dim)?.transpose(1, 2)?.contiguous()?;
            let g = hanzo_nn::ops::sigmoid(
                &qg.narrow(3, self.head_dim, self.head_dim)?
                    .reshape((b, t, self.num_heads * self.head_dim))?,
            )?;
            (q, Some(g))
        } else {
            let q = self
                .q_proj
                .forward(xs)?
                .reshape((b, t, self.num_heads, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()?;
            (q, None)
        };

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

        let (q, k) = self.apply_partial_rope(&q_raw, &k, seqlen_offset)?;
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
        let mut attn = attn.transpose(1, 2)?.reshape((b, t, ()))?;
        if let Some(g) = out_gate {
            attn = attn.broadcast_mul(&g)?;
        }
        self.o_proj.forward(&attn)
    }
}

struct SwiGluMlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl SwiGluMlp {
    fn new(hidden: usize, inter: usize, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            gate_proj: linear_no_bias(hidden, inter, vb.pp("gate_proj"))?,
            up_proj: linear_no_bias(hidden, inter, vb.pp("up_proj"))?,
            down_proj: linear_no_bias(inter, hidden, vb.pp("down_proj"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let g = self.gate_proj.forward(xs)?.silu()?;
        let u = self.up_proj.forward(xs)?;
        self.down_proj.forward(&(g * u)?)
    }
}

struct SparseMoeMlp {
    gate: Linear,
    experts: Vec<SwiGluMlp>,
    shared_expert: SwiGluMlp,
    shared_expert_gate: Linear,
    top_k: usize,
}

impl SparseMoeMlp {
    fn new(cfg: &Qwen3_5TextConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let gate = linear_no_bias(cfg.hidden_size, cfg.num_experts, vb.pp("gate"))?;
        let vb_e = vb.pp("experts");
        let experts = (0..cfg.num_experts)
            .map(|i| SwiGluMlp::new(cfg.hidden_size, cfg.moe_intermediate_size, vb_e.pp(i)))
            .collect::<Result<Vec<_>>>()?;
        let shared_expert = SwiGluMlp::new(
            cfg.hidden_size,
            cfg.shared_expert_intermediate_size,
            vb.pp("shared_expert"),
        )?;
        let shared_expert_gate = linear_no_bias(cfg.hidden_size, 1, vb.pp("shared_expert_gate"))?;
        Ok(Self {
            gate,
            experts,
            shared_expert,
            shared_expert_gate,
            top_k: cfg.num_experts_per_tok.min(cfg.num_experts).max(1),
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, t, d) = xs.dims3()?;
        let flat = xs.reshape(((), d))?;
        let logits = self.gate.forward(&flat)?;
        let topk = moe_router_topk(
            &logits,
            MoeRouterTopKConfig {
                top_k: self.top_k,
                score_function: MoeRouterScoreFunction::Softmax,
                selected_weight: MoeRouterSelectedWeight::Score,
                renormalize: true,
                norm_min: 0.0,
                output_scale: 1.0,
                logit_clip: None,
            },
            None,
            None,
        )?;

        let weights = topk.values.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        let ids = topk.indices.to_vec2::<u32>()?;
        let mut rows = vec![Vec::<u32>::new(); self.experts.len()];
        let mut wts = vec![Vec::<f32>::new(); self.experts.len()];
        for (row, (rw, ix)) in weights.iter().zip(ids.iter()).enumerate() {
            for (&w, &e) in rw.iter().zip(ix.iter()) {
                rows[e as usize].push(row as u32);
                wts[e as usize].push(w);
            }
        }

        let mut ys = flat.zeros_like()?;
        for (e, expert) in self.experts.iter().enumerate() {
            if rows[e].is_empty() {
                continue;
            }
            let idx = Tensor::new(rows[e].as_slice(), xs.device())?;
            let sel = flat.index_select(&idx, 0)?;
            let out = expert.forward(&sel)?;
            let w = Tensor::new(wts[e].as_slice(), xs.device())?
                .reshape(((), 1))?
                .to_dtype(xs.dtype())?;
            ys = ys.index_add(&idx, &out.broadcast_mul(&w)?, 0)?;
        }
        let routed = ys.reshape((b, t, d))?;
        let shared = self.shared_expert.forward(xs)?;
        let gate = hanzo_nn::ops::sigmoid(&self.shared_expert_gate.forward(xs)?)?;
        routed + shared.broadcast_mul(&gate)?
    }
}

enum HybridAttnImpl {
    Linear(HybridLinearAttn),
    Full(HybridFullAttn),
}

enum HybridMlpImpl {
    Dense(SwiGluMlp),
    Moe(SparseMoeMlp),
}

struct HybridDuplexLayer {
    attn: HybridAttnImpl,
    mlp: HybridMlpImpl,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
}

enum LayerState {
    Linear(LinearRecurrentState),
    Full(KvCache),
}

/// Incremental hybrid cache holding both per-layer GDN recurrent states and FullAttention KV caches.
struct BackboneCache {
    layers: Vec<LayerState>,
    seq_len: usize,
}

/// Self-contained Qwen3.5-MoE 3:1 hybrid backbone for incremental TDM duplex execution.
struct MiniCpmO5Backbone {
    embed_tokens: Embedding,
    layers: Vec<HybridDuplexLayer>,
    norm: RmsNorm,
    lm_head: Linear,
    text_cfg: Qwen3_5TextConfig,
    device: Device,
    dtype: DType,
}

impl MiniCpmO5Backbone {
    fn new(cfg: &MiniCpmO5Config, vb: ShardedVarBuilder, device: Device) -> Result<Self> {
        let dtype = vb.dtype();
        let text_cfg = cfg.to_qwen3_5_moe_text_config();
        let layer_types = cfg.resolved_layer_types();
        let rot_dim = text_cfg.rot_dim().max(2).min(text_cfg.head_dim);
        let rope = Arc::new(RotaryEmbedding::new(
            text_cfg.rope_theta() as f32,
            rot_dim,
            text_cfg.max_position_embeddings.min(4096).max(64),
            &device,
            true,
            dtype,
        )?);

        let vb_model = vb.pp("llm").pp("model");
        let embed_tokens = embedding(
            text_cfg.vocab_size,
            text_cfg.hidden_size,
            vb_model.pp("embed_tokens"),
            &None,
        )?;

        let vb_l = vb_model.pp("layers");
        let mut layers = Vec::with_capacity(text_cfg.num_hidden_layers);
        for (i, &lt) in layer_types.iter().enumerate() {
            let lvb = vb_l.pp(i);
            let attn = match lt {
                LayerType::LinearAttention => {
                    HybridAttnImpl::Linear(HybridLinearAttn::new(&text_cfg, lvb.pp("linear_attn"))?)
                }
                LayerType::FullAttention => HybridAttnImpl::Full(HybridFullAttn::new(
                    &text_cfg,
                    cfg.attn_output_gate,
                    rope.clone(),
                    lvb.pp("self_attn"),
                )?),
            };
            let mlp = if text_cfg.num_experts > 1 && !text_cfg.mlp_only_layers.contains(&i) {
                HybridMlpImpl::Moe(SparseMoeMlp::new(&text_cfg, lvb.pp("mlp"))?)
            } else {
                let inter = text_cfg
                    .intermediate_size
                    .unwrap_or(text_cfg.shared_expert_intermediate_size);
                HybridMlpImpl::Dense(SwiGluMlp::new(text_cfg.hidden_size, inter, lvb.pp("mlp"))?)
            };
            layers.push(HybridDuplexLayer {
                attn,
                mlp,
                input_layernorm: RmsNorm::new(
                    text_cfg.hidden_size,
                    text_cfg.rms_norm_eps,
                    lvb.pp("input_layernorm"),
                )?,
                post_attention_layernorm: RmsNorm::new(
                    text_cfg.hidden_size,
                    text_cfg.rms_norm_eps,
                    lvb.pp("post_attention_layernorm"),
                )?,
            });
        }

        let norm = RmsNorm::new(
            text_cfg.hidden_size,
            text_cfg.rms_norm_eps,
            vb_model.pp("norm"),
        )?;
        let lm_head = linear_no_bias(
            text_cfg.hidden_size,
            text_cfg.vocab_size,
            vb.pp("llm").pp("lm_head"),
        )?;

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            text_cfg,
            device,
            dtype,
        })
    }

    fn new_cache(&self) -> Result<BackboneCache> {
        let max_len = self.text_cfg.max_position_embeddings.min(4096).max(64);
        let init_cap = max_len.min(64);
        let mut states = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            match &layer.attn {
                HybridAttnImpl::Linear(lin) => {
                    states.push(LayerState::Linear(lin.new_state(self.dtype, &self.device)?));
                }
                HybridAttnImpl::Full(_) => {
                    states.push(LayerState::Full(KvCache::new_normal(2, max_len, init_cap)));
                }
            }
        }
        Ok(BackboneCache {
            layers: states,
            seq_len: 0,
        })
    }

    fn embed_tokens(&self, ids: &[u32]) -> Result<Tensor> {
        let t = Tensor::from_vec(ids.to_vec(), (1, ids.len()), &self.device)?;
        self.embed_tokens.forward(&t)
    }

    /// Incremental forward over pre-embedded tokens `[1, T, hidden]`, updating both GDN recurrent
    /// states and FullAttention KV caches. Returns `(post_norm_hidden, logits)`.
    fn forward_embeds(&self, embeds: &Tensor, cache: &mut BackboneCache) -> Result<(Tensor, Tensor)> {
        let q_len = embeds.dim(1)?;
        let past_len = cache.seq_len;
        let mask = if q_len > 1 {
            let kv_len = past_len + q_len;
            let mut data = vec![0f32; q_len * kv_len];
            for qi in 0..q_len {
                let abs_q = past_len + qi;
                for kj in (abs_q + 1)..kv_len {
                    data[qi * kv_len + kj] = f32::NEG_INFINITY;
                }
            }
            Some(Tensor::from_vec(data, (1, 1, q_len, kv_len), &self.device)?.to_dtype(self.dtype)?)
        } else {
            None
        };

        let mut xs = embeds.to_dtype(self.dtype)?;
        for (layer, state) in self.layers.iter().zip(cache.layers.iter_mut()) {
            let residual = xs.clone();
            let h = layer.input_layernorm.forward(&xs)?;
            let attn_out = match (&layer.attn, state) {
                (HybridAttnImpl::Linear(lin), LayerState::Linear(st)) => lin.forward(&h, st)?,
                (HybridAttnImpl::Full(full), LayerState::Full(kv)) => {
                    full.forward(&h, past_len, mask.as_ref(), kv)?
                }
                _ => hanzo_ml::bail!("BackboneCache layer kind mismatch"),
            };
            xs = (residual + attn_out)?;
            let residual = xs.clone();
            let h = layer.post_attention_layernorm.forward(&xs)?;
            let mlp_out = match &layer.mlp {
                HybridMlpImpl::Dense(m) => m.forward(&h)?,
                HybridMlpImpl::Moe(m) => m.forward(&h)?,
            };
            xs = (residual + mlp_out)?;
        }

        cache.seq_len += q_len;
        let hidden = self.norm.forward(&xs)?;
        let logits = self.lm_head.forward(&hidden)?;
        Ok((hidden, logits))
    }
}

/// Session state in the 1.0 s TDM full-duplex state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DuplexSessionState {
    Listening,
    Speaking,
}

/// Per-slot control decision emitted by `MiniCPM-o-5_5` at each 1.0 s TDM boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DuplexSlotDecision {
    Listen,
    Speak,
}

/// Inputs for a single 1.0 s TDM duplex slot.
pub struct DuplexSlotInput<'a> {
    /// 16 kHz mono audio samples for this unit (normally `16,000` samples = 1.0 s).
    pub pcm_16k: &'a [f32],
    /// Optional projected vision unit embeddings `[1, n_vis, hidden_size]` interleaved into this slot.
    pub vision_embeds: Option<&'a Tensor>,
    /// Explicit caller barge-in cancellation signal.
    pub force_barge_in: bool,
}

/// Output emitted by [`MiniCpmO5DuplexSession::step_unit`] for one 1.0 s TDM slot.
#[derive(Debug, Clone)]
pub struct DuplexSlotOutput {
    pub slot_index: usize,
    pub decision: DuplexSlotDecision,
    pub pooled_audio_tokens: usize,
    pub vision_tokens: usize,
    pub text_token_ids: Vec<u32>,
    pub audio_token_ids: Vec<u32>,
    pub pcm_24k_i16: Vec<i16>,
    pub barge_in_triggered: bool,
    pub kv_seq_len: usize,
}

/// Self-contained 1.0 s TDM full-duplex session for `openbmb/MiniCPM-o-5_5`.
pub struct MiniCpmO5DuplexSession {
    cfg: MiniCpmO5Config,
    protocol: DuplexSlotProtocol,
    audio_frontend: MiniCpmAudioFrontend,
    backbone: MiniCpmO5Backbone,
    backbone_cache: BackboneCache,
    tts: MiniCpmTts,
    tts_caches: Vec<KvCache>,
    vocoder: Token2Wav,
    vocoder_state: Token2WavStreamState,
    state: DuplexSessionState,
    slot_index: usize,
    barge_in_count: usize,
    barge_in_rms_threshold: f32,
    auto_barge_in: bool,
}

impl MiniCpmO5DuplexSession {
    pub fn new(cfg: MiniCpmO5Config, vb: ShardedVarBuilder, device: Device) -> Result<Self> {
        let tok2wav_cfg = Token2WavConfig::from_tts_config(&cfg.tts_config);
        Self::new_with_vocoder_config(cfg, tok2wav_cfg, vb, device)
    }

    pub fn new_with_vocoder_config(
        cfg: MiniCpmO5Config,
        tok2wav_cfg: Token2WavConfig,
        vb: ShardedVarBuilder,
        device: Device,
    ) -> Result<Self> {
        let protocol = cfg.duplex_protocol();
        let audio_frontend = MiniCpmAudioFrontend::new(
            &cfg.audio_config,
            cfg.audio_pool_step,
            cfg.audio_chunk_length,
            cfg.hidden_size,
            vb.pp("apm"),
            vb.pp("audio_projection_layer"),
            device.clone(),
        )?;
        let backbone = MiniCpmO5Backbone::new(&cfg, vb.clone(), device.clone())?;
        let backbone_cache = backbone.new_cache()?;
        let tts = MiniCpmTts::new(&cfg.tts_config, vb.pp("tts"), device.clone())?;
        let tts_caches = tts.new_kv_caches();
        let vocoder = Token2Wav::new(tok2wav_cfg, vb.pp("token2wav"), device)?;

        Ok(Self {
            cfg,
            protocol,
            audio_frontend,
            backbone,
            backbone_cache,
            tts,
            tts_caches,
            vocoder,
            vocoder_state: Token2WavStreamState::new(),
            state: DuplexSessionState::Listening,
            slot_index: 0,
            barge_in_count: 0,
            barge_in_rms_threshold: 0.05,
            auto_barge_in: false,
        })
    }

    pub fn set_auto_barge_in(&mut self, enabled: bool, rms_threshold: f32) {
        self.auto_barge_in = enabled;
        self.barge_in_rms_threshold = rms_threshold.max(0.0);
    }

    pub fn config(&self) -> &MiniCpmO5Config {
        &self.cfg
    }

    pub fn protocol(&self) -> &DuplexSlotProtocol {
        &self.protocol
    }

    pub fn state(&self) -> DuplexSessionState {
        self.state
    }

    pub fn slot_index(&self) -> usize {
        self.slot_index
    }

    pub fn barge_in_count(&self) -> usize {
        self.barge_in_count
    }

    pub fn kv_seq_len(&self) -> usize {
        self.backbone_cache.seq_len
    }

    pub fn tts_kv_seq_len(&self) -> usize {
        self.tts_caches.first().map_or(0, KvCache::current_seq_len)
    }

    /// Instant barge-in cancellation: aborts active speech synthesis, clears TTS KV cache and
    /// vocoder overlap state, and transitions immediately to [`DuplexSessionState::Listening`]
    /// while preserving the main omni conversation KV + GDN recurrent cache.
    pub fn barge_in(&mut self) {
        MiniCpmTts::reset_kv_caches(&mut self.tts_caches);
        self.vocoder_state.reset();
        self.state = DuplexSessionState::Listening;
        self.barge_in_count += 1;
    }

    /// Full session reset: clears audio chunker, backbone KV & GDN states, TTS KV cache,
    /// vocoder state, and counters.
    pub fn reset(&mut self) -> Result<()> {
        self.audio_frontend.reset();
        self.backbone_cache = self.backbone.new_cache()?;
        MiniCpmTts::reset_kv_caches(&mut self.tts_caches);
        self.vocoder_state.reset();
        self.state = DuplexSessionState::Listening;
        self.slot_index = 0;
        self.barge_in_count = 0;
        Ok(())
    }

    /// Execute one 1.0 s TDM duplex slot:
    /// `[audio_unit(1s)] -> [optional vision_unit] -> [listen | speak(text + tts -> 24 kHz PCM16)]`.
    pub fn step_unit(&mut self, input: DuplexSlotInput<'_>) -> Result<DuplexSlotOutput> {
        let mut barge_in_triggered = false;
        let energy_barge_in = self.auto_barge_in
            && self.state == DuplexSessionState::Speaking
            && rms_energy(input.pcm_16k) >= self.barge_in_rms_threshold;

        if input.force_barge_in || energy_barge_in {
            self.barge_in();
            barge_in_triggered = true;
        }

        // 1. Encode 1.0 s 16 kHz audio -> 80-bin Whisper log-mel -> pooled audio embeddings.
        let audio_embeds = self.audio_frontend.encode_pcm_unit(input.pcm_16k)?;
        let pooled_audio_tokens = audio_embeds.dim(1)?;

        // 2. Interleave optional vision_unit + slot boundary token into TDM slot sequence.
        let slot_delim = self.backbone.embed_tokens(&[self.cfg.bos_token_id])?;
        let (slot_embeds, vision_tokens) = if let Some(vis) = input.vision_embeds {
            let v_toks = vis.dim(1)?;
            let vis = vis.to_dtype(audio_embeds.dtype())?;
            (Tensor::cat(&[&audio_embeds, &vis, &slot_delim], 1)?, v_toks)
        } else {
            (Tensor::cat(&[&audio_embeds, &slot_delim], 1)?, 0)
        };

        // 3. Advance incremental Qwen3.5-MoE hybrid backbone over this TDM slot.
        let (slot_hidden, slot_logits) = self
            .backbone
            .forward_embeds(&slot_embeds, &mut self.backbone_cache)?;

        // 4. Decide `Listen` vs `Speak` from control token logits at the final slot position.
        let decision = if barge_in_triggered {
            DuplexSlotDecision::Listen
        } else {
            self.decide_listen_or_speak(&slot_logits)?
        };

        let (text_token_ids, audio_token_ids, pcm_24k_i16) = match decision {
            DuplexSlotDecision::Listen => {
                self.state = DuplexSessionState::Listening;
                (Vec::new(), Vec::new(), Vec::new())
            }
            DuplexSlotDecision::Speak => {
                self.state = DuplexSessionState::Speaking;
                let max_text = self.protocol.streaming_text_chunk_max.max(1);
                let mut text_ids = Vec::with_capacity(max_text);
                let mut last_hidden = slot_hidden.i((.., slot_hidden.dim(1)? - 1.., ..))?;
                let mut cur_logits = slot_logits;

                for _ in 0..max_text {
                    let tok = argmax_last_vocab(&cur_logits)?;
                    if tok == self.protocol.text_eos_token_id || tok == self.cfg.eos_token_id {
                        break;
                    }
                    text_ids.push(tok);
                    let tok_emb = self.backbone.embed_tokens(&[tok])?;
                    let (hid, logits) = self
                        .backbone
                        .forward_embeds(&tok_emb, &mut self.backbone_cache)?;
                    last_hidden = hid;
                    cur_logits = logits;
                }

                // Stream audio tokens from Llama TTS decoder and synthesize 24 kHz PCM16 immediately.
                let chunk_tokens = self.protocol.s3_stream_chunk_size.max(1);
                let (audio_ids, hit_eos) = self.tts.generate_chunk(
                    &text_ids,
                    Some(&last_hidden),
                    chunk_tokens,
                    &mut self.tts_caches,
                )?;
                let pcm = self
                    .vocoder
                    .synthesize_chunk_pcm16(&audio_ids, &mut self.vocoder_state)?;
                if hit_eos {
                    self.state = DuplexSessionState::Listening;
                }
                (text_ids, audio_ids, pcm)
            }
        };

        let slot_index = self.slot_index;
        self.slot_index += 1;
        Ok(DuplexSlotOutput {
            slot_index,
            decision,
            pooled_audio_tokens,
            vision_tokens,
            text_token_ids,
            audio_token_ids,
            pcm_24k_i16,
            barge_in_triggered,
            kv_seq_len: self.backbone_cache.seq_len,
        })
    }

    /// Push arbitrary streaming `f32` 16 kHz audio; runs [`Self::step_unit`] for every completed 1.0 s unit.
    pub fn push_pcm_f32(
        &mut self,
        samples_16k: &[f32],
        vision_embeds: Option<&Tensor>,
    ) -> Result<Vec<DuplexSlotOutput>> {
        let units = self.audio_frontend.chunker_mut().push_f32(samples_16k);
        let mut outs = Vec::with_capacity(units.len());
        for (i, unit) in units.iter().enumerate() {
            let vis = if i == 0 { vision_embeds } else { None };
            outs.push(self.step_unit(DuplexSlotInput {
                pcm_16k: unit,
                vision_embeds: vis,
                force_barge_in: false,
            })?);
        }
        Ok(outs)
    }

    /// Push arbitrary streaming signed 16-bit 16 kHz PCM; runs [`Self::step_unit`] per completed 1.0 s unit.
    pub fn push_pcm_i16(
        &mut self,
        pcm_16k: &[i16],
        vision_embeds: Option<&Tensor>,
    ) -> Result<Vec<DuplexSlotOutput>> {
        let units = self.audio_frontend.chunker_mut().push_pcm16(pcm_16k);
        let mut outs = Vec::with_capacity(units.len());
        for (i, unit) in units.iter().enumerate() {
            let vis = if i == 0 { vision_embeds } else { None };
            outs.push(self.step_unit(DuplexSlotInput {
                pcm_16k: unit,
                vision_embeds: vis,
                force_barge_in: false,
            })?);
        }
        Ok(outs)
    }

    fn decide_listen_or_speak(&self, logits: &Tensor) -> Result<DuplexSlotDecision> {
        let last = logits.dim(1)? - 1;
        let row = logits
            .i((0, last, ..))?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        let listen_idx = (self.protocol.listen_token_id as usize).min(row.len().saturating_sub(1));
        let speak_idx = (self.protocol.speak_token_id as usize).min(row.len().saturating_sub(1));
        if row[speak_idx] > row[listen_idx] {
            Ok(DuplexSlotDecision::Speak)
        } else {
            Ok(DuplexSlotDecision::Listen)
        }
    }
}

fn argmax_last_vocab(logits: &Tensor) -> Result<u32> {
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

fn rms_energy(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}
