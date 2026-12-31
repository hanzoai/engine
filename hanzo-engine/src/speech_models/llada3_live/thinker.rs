//! `Llada3BailingMoe3Thinker`: BailingMoE3 hybrid text/audio backbone for `LLaDA3.0-Live`.
//!
//! Architecture (`llada_thinker_config.json`):
//! - `layer_group_size = 4`: **3:1 hybrid attention** — 3 KDA (Kimi Delta Attention) gated
//!   linear-attention recurrent layers + 1 MLA (Multi-Head Latent Attention) compressed-KV
//!   full-attention layer per group (`24L` = `18` KDA + `6` MLA).
//! - **Feed-forward**: first `first_k_dense_replace` (`1`) dense SwiGLU layer(s), followed by
//!   `noaux_tc` group-routed Top-`8`/`128` sparse MoE + `1` always-active shared expert.
//! - **Streaming cache** ([`ThinkerStreamCache`]):
//!   - KDA layers store strictly `O(1)` recurrent matrix `S: [B, H, D, D]` + rolling causal
//!     depthwise conv buffers `[B, H*D, K-1]`.
//!   - MLA layers store ONLY compressed KV latents `c_kv: [B, S, kv_lora_rank]` + shared rotary
//!     key `k_pe: [B, 1, S, qk_rope_head_dim]` (~7x smaller than uncompressed KV caches).

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::sync::Arc;

use hanzo_ml::{DType, Device, IndexOp, Module, Result, Tensor, D};
use hanzo_nn::{Conv1d, Conv1dConfig, Embedding};
use hanzo_quant::{linear_no_bias, QuantMethod, ShardedVarBuilder};

use crate::layers::{conv1d_no_bias, embedding, RmsNorm, RotaryEmbedding};

use super::config::Llada3BailingMoe3Config;

/// Numerically stable `softplus(x) = max(x, 0) + ln(1 + exp(-|x|))`.
fn stable_softplus(x: &Tensor) -> Result<Tensor> {
    let pos = x.clamp(0.0, f64::INFINITY)?;
    let neg_abs = x.abs()?.neg()?;
    let log_term = neg_abs.exp()?.affine(1.0, 1.0)?.log()?;
    pos + log_term
}

/// L2-normalize along the last dimension with `eps` floor for delta-rule stability.
fn l2_normalize_last_dim(x: &Tensor, eps: f64) -> Result<Tensor> {
    let norm = x
        .sqr()?
        .sum_keepdim(D::Minus1)?
        .affine(1.0, eps)?
        .sqrt()?;
    x.broadcast_div(&norm)
}

/// Constant-memory recurrent + rolling-convolution state for one KDA layer.
#[derive(Debug, Clone)]
pub struct KdaLayerState {
    /// Rolling depthwise causal conv state `[B, H*D, K-1]` for Q, K, V.
    pub q_conv: Option<Tensor>,
    pub k_conv: Option<Tensor>,
    pub v_conv: Option<Tensor>,
    /// Delta-rule associative memory matrix `[B, H, D, D]` in F32 for numerical stability.
    pub recurrent: Option<Tensor>,
}

impl KdaLayerState {
    pub fn empty() -> Self {
        Self {
            q_conv: None,
            k_conv: None,
            v_conv: None,
            recurrent: None,
        }
    }

    pub fn reset(&mut self) {
        self.q_conv = None;
        self.k_conv = None;
        self.v_conv = None;
        self.recurrent = None;
    }
}

/// Compressed-KV streaming cache for one MLA full-attention layer.
#[derive(Debug, Clone)]
pub struct MlaLayerCache {
    /// Compressed KV latent `[B, S, kv_lora_rank]`.
    pub c_kv: Option<Tensor>,
    /// Shared rotary key `[B, 1, S, qk_rope_head_dim]`.
    pub k_pe: Option<Tensor>,
}

impl MlaLayerCache {
    pub fn empty() -> Self {
        Self {
            c_kv: None,
            k_pe: None,
        }
    }

    pub fn seq_len(&self) -> usize {
        self.c_kv
            .as_ref()
            .and_then(|t| t.dim(1).ok())
            .unwrap_or(0)
    }

    pub fn reset(&mut self) {
        self.c_kv = None;
        self.k_pe = None;
    }

    fn append(&mut self, new_c_kv: &Tensor, new_k_pe: &Tensor) -> Result<(Tensor, Tensor)> {
        let c_kv = match self.c_kv.take() {
            Some(prev) => Tensor::cat(&[&prev, new_c_kv], 1)?,
            None => new_c_kv.clone(),
        };
        let k_pe = match self.k_pe.take() {
            Some(prev) => Tensor::cat(&[&prev, new_k_pe], 2)?,
            None => new_k_pe.clone(),
        };
        self.c_kv = Some(c_kv.clone());
        self.k_pe = Some(k_pe.clone());
        Ok((c_kv, k_pe))
    }
}

/// Per-layer streaming cache slot matching the 3:1 KDA/MLA schedule.
#[derive(Debug, Clone)]
pub enum ThinkerLayerCache {
    Kda(KdaLayerState),
    Mla(MlaLayerCache),
}

impl ThinkerLayerCache {
    pub fn reset(&mut self) {
        match self {
            Self::Kda(s) => s.reset(),
            Self::Mla(c) => c.reset(),
        }
    }
}

/// Full incremental streaming state across all layers of [`Llada3BailingMoe3Thinker`].
#[derive(Debug, Clone)]
pub struct ThinkerStreamCache {
    pub layers: Vec<ThinkerLayerCache>,
    pub seen_tokens: usize,
}

impl ThinkerStreamCache {
    pub fn new(cfg: &Llada3BailingMoe3Config) -> Self {
        let layers = (0..cfg.num_hidden_layers)
            .map(|i| {
                if cfg.is_mla_layer(i) {
                    ThinkerLayerCache::Mla(MlaLayerCache::empty())
                } else {
                    ThinkerLayerCache::Kda(KdaLayerState::empty())
                }
            })
            .collect();
        Self {
            layers,
            seen_tokens: 0,
        }
    }

    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.reset();
        }
        self.seen_tokens = 0;
    }

    pub fn mla_cached_len(&self) -> usize {
        self.layers
            .iter()
            .find_map(|l| match l {
                ThinkerLayerCache::Mla(c) => Some(c.seq_len()),
                ThinkerLayerCache::Kda(_) => None,
            })
            .unwrap_or(0)
    }
}

/// Causal depthwise 1D short convolution with rolling `[B, D, K-1]` state.
fn causal_short_conv(
    conv: &Conv1d,
    xs_btd: &Tensor,
    kernel_size: usize,
    state: &mut Option<Tensor>,
) -> Result<Tensor> {
    let (b, t, d) = xs_btd.dims3()?;
    let x = xs_btd.transpose(1, 2)?.contiguous()?; // [B, D, T]
    if kernel_size <= 1 {
        return conv.forward(&x)?.transpose(1, 2)?.contiguous();
    }
    let pad_len = kernel_size - 1;
    let prefix = match state.take() {
        Some(prev) => prev,
        None => Tensor::zeros((b, d, pad_len), x.dtype(), x.device())?,
    };
    let padded = Tensor::cat(&[&prefix, &x], 2)?; // [B, D, K-1+T]
    let next_state = padded.narrow(2, t, pad_len)?.contiguous()?;
    *state = Some(next_state);
    conv.forward(&padded)?.transpose(1, 2)?.contiguous()
}

/// KDA (Kimi Delta Attention) gated linear-attention recurrent layer with per-channel decay.
struct KdaLinearAttention {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    f_proj: Arc<dyn QuantMethod>,
    b_proj: Arc<dyn QuantMethod>,
    g_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    q_conv: Conv1d,
    k_conv: Conv1d,
    v_conv: Conv1d,
    o_norm: RmsNorm,
    num_heads: usize,
    head_dim: usize,
    short_conv_kernel: usize,
    kda_lower_bound: f64,
    linear_silu: bool,
}

impl KdaLinearAttention {
    fn new(cfg: &Llada3BailingMoe3Config, vb: ShardedVarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let num_heads = cfg.num_attention_heads;
        let head_dim = cfg.head_dim;
        let inner = num_heads * head_dim;
        let k = cfg.short_conv_kernel_size.max(1);

        let q_proj = linear_no_bias(h, inner, &None, vb.pp("q_proj"))?;
        let k_proj = linear_no_bias(h, inner, &None, vb.pp("k_proj"))?;
        let v_proj = linear_no_bias(h, inner, &None, vb.pp("v_proj"))?;
        let f_proj = linear_no_bias(h, inner, &None, vb.pp("f_proj"))?;
        let b_proj = linear_no_bias(h, num_heads, &None, vb.pp("b_proj"))?;
        let g_proj = linear_no_bias(h, inner, &None, vb.pp("g_proj"))?;
        let o_proj = linear_no_bias(inner, h, &None, vb.pp("o_proj"))?;

        let conv_cfg = Conv1dConfig {
            padding: 0,
            stride: 1,
            dilation: 1,
            groups: inner,
            cudnn_fwd_algo: None,
        };
        let q_conv = conv1d_no_bias(inner, inner, k, conv_cfg, vb.pp("q_conv1d"))?;
        let k_conv = conv1d_no_bias(inner, inner, k, conv_cfg, vb.pp("k_conv1d"))?;
        let v_conv = conv1d_no_bias(inner, inner, k, conv_cfg, vb.pp("v_conv1d"))?;
        let o_norm = RmsNorm::new(head_dim, cfg.rms_norm_eps, vb.pp("o_norm"))?;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            f_proj,
            b_proj,
            g_proj,
            o_proj,
            q_conv,
            k_conv,
            v_conv,
            o_norm,
            num_heads,
            head_dim,
            short_conv_kernel: k,
            kda_lower_bound: cfg.kda_lower_bound,
            linear_silu: cfg.linear_silu,
        })
    }

    fn forward(&self, xs: &Tensor, state: &mut KdaLayerState) -> Result<Tensor> {
        let (b, t, _) = xs.dims3()?;
        let orig_dtype = xs.dtype();
        let h = self.num_heads;
        let d = self.head_dim;

        let mut q = causal_short_conv(
            &self.q_conv,
            &self.q_proj.forward(xs)?,
            self.short_conv_kernel,
            &mut state.q_conv,
        )?;
        let mut k = causal_short_conv(
            &self.k_conv,
            &self.k_proj.forward(xs)?,
            self.short_conv_kernel,
            &mut state.k_conv,
        )?;
        let mut v = causal_short_conv(
            &self.v_conv,
            &self.v_proj.forward(xs)?,
            self.short_conv_kernel,
            &mut state.v_conv,
        )?;
        if self.linear_silu {
            q = q.silu()?;
            k = k.silu()?;
            v = v.silu()?;
        }

        let q = l2_normalize_last_dim(&q.reshape((b, t, h, d))?.to_dtype(DType::F32)?, 1e-6)?;
        let k = l2_normalize_last_dim(&k.reshape((b, t, h, d))?.to_dtype(DType::F32)?, 1e-6)?;
        let v = v.reshape((b, t, h, d))?.to_dtype(DType::F32)?;

        // Safe bounded channel-wise log-decay in [kda_lower_bound, 0.0] -> alpha in (0, 1].
        let f_raw = self
            .f_proj
            .forward(xs)?
            .reshape((b, t, h, d))?
            .to_dtype(DType::F32)?;
        let log_decay = stable_softplus(&f_raw)?
            .neg()?
            .clamp(self.kda_lower_bound, 0.0)?;
        let alpha = log_decay.exp()?;

        let beta = hanzo_nn::ops::sigmoid(
            &self
                .b_proj
                .forward(xs)?
                .reshape((b, t, h, 1))?
                .to_dtype(DType::F32)?,
        )?;

        let mut mem = match state.recurrent.take() {
            Some(prev) => prev,
            None => Tensor::zeros((b, h, d, d), DType::F32, xs.device())?,
        };

        let mut step_outs = Vec::with_capacity(t);
        for step in 0..t {
            let q_t = q.i((.., step, .., ..))?; // [B, H, D]
            let k_t = k.i((.., step, .., ..))?; // [B, H, D]
            let v_t = v.i((.., step, .., ..))?; // [B, H, D]
            let a_t = alpha.i((.., step, .., ..))?.unsqueeze(3)?; // [B, H, D, 1]
            let b_t = beta.i((.., step, .., ..))?; // [B, H, 1]

            // Diagonal per-channel key decay + delta-rule rank-1 update.
            mem = mem.broadcast_mul(&a_t)?;
            let k_col = k_t.unsqueeze(3)?; // [B, H, D, 1]
            let v_pred = mem.broadcast_mul(&k_col)?.sum(2)?; // [B, H, D]
            let delta = (v_t - v_pred)?.broadcast_mul(&b_t)?; // [B, H, D]
            let update = k_col.broadcast_mul(&delta.unsqueeze(2)?)?; // [B, H, D, D]
            mem = (mem + update)?;

            let y_t = mem.broadcast_mul(&q_t.unsqueeze(3)?)?.sum(2)?; // [B, H, D]
            step_outs.push(y_t.unsqueeze(1)?);
        }
        state.recurrent = Some(mem);

        let y = Tensor::cat(&step_outs, 1)?.to_dtype(orig_dtype)?; // [B, T, H, D]
        let y_norm = self.o_norm.forward(&y)?;
        let gate = self.g_proj.forward(xs)?.reshape((b, t, h, d))?.silu()?;
        let gated = (y_norm * gate)?.reshape((b, t, h * d))?;
        self.o_proj.forward(&gated)
    }

    fn isq_layers(&mut self) -> Vec<&mut Arc<dyn QuantMethod>> {
        vec![
            &mut self.q_proj,
            &mut self.k_proj,
            &mut self.v_proj,
            &mut self.f_proj,
            &mut self.b_proj,
            &mut self.g_proj,
            &mut self.o_proj,
        ]
    }
}

/// Compressed-KV Multi-Head Latent Attention (MLA) layer (`q_lora_rank=256`, `kv_lora_rank=512`).
struct MlaAttention {
    q_a_proj: Option<Arc<dyn QuantMethod>>,
    q_a_layernorm: Option<RmsNorm>,
    q_b_proj: Arc<dyn QuantMethod>,
    kv_a_proj_with_mqa: Arc<dyn QuantMethod>,
    kv_a_layernorm: RmsNorm,
    kv_b_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    rope: Arc<RotaryEmbedding>,
    num_heads: usize,
    kv_lora_rank: usize,
    qk_nope_head_dim: usize,
    qk_rope_head_dim: usize,
    qk_head_dim: usize,
    v_head_dim: usize,
    scale: f64,
}

impl MlaAttention {
    fn new(
        cfg: &Llada3BailingMoe3Config,
        rope: Arc<RotaryEmbedding>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        let qk_head_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;

        let (q_a_proj, q_a_layernorm, q_b_proj) = match cfg.q_lora_rank {
            Some(r) if r > 0 => (
                Some(linear_no_bias(h, r, &None, vb.pp("q_a_proj"))?),
                Some(RmsNorm::new(r, cfg.rms_norm_eps, vb.pp("q_a_layernorm"))?),
                linear_no_bias(r, nh * qk_head_dim, &None, vb.pp("q_b_proj"))?,
            ),
            _ => (
                None,
                None,
                linear_no_bias(h, nh * qk_head_dim, &None, vb.pp("q_proj"))?,
            ),
        };

        let kv_a_proj_with_mqa = linear_no_bias(
            h,
            cfg.kv_lora_rank + cfg.qk_rope_head_dim,
            &None,
            vb.pp("kv_a_proj_with_mqa"),
        )?;
        let kv_a_layernorm =
            RmsNorm::new(cfg.kv_lora_rank, cfg.rms_norm_eps, vb.pp("kv_a_layernorm"))?;
        let kv_b_proj = linear_no_bias(
            cfg.kv_lora_rank,
            nh * (cfg.qk_nope_head_dim + cfg.v_head_dim),
            &None,
            vb.pp("kv_b_proj"),
        )?;
        let o_proj = linear_no_bias(nh * cfg.v_head_dim, h, &None, vb.pp("o_proj"))?;

        Ok(Self {
            q_a_proj,
            q_a_layernorm,
            q_b_proj,
            kv_a_proj_with_mqa,
            kv_a_layernorm,
            kv_b_proj,
            o_proj,
            rope,
            num_heads: nh,
            kv_lora_rank: cfg.kv_lora_rank,
            qk_nope_head_dim: cfg.qk_nope_head_dim,
            qk_rope_head_dim: cfg.qk_rope_head_dim,
            qk_head_dim,
            v_head_dim: cfg.v_head_dim,
            scale: 1.0 / (qk_head_dim as f64).sqrt(),
        })
    }

    fn forward(&self, xs: &Tensor, cache: &mut MlaLayerCache) -> Result<Tensor> {
        let (b, t, _) = xs.dims3()?;
        let orig_dtype = xs.dtype();
        let past_len = cache.seq_len();

        let q_proj = match (&self.q_a_proj, &self.q_a_layernorm) {
            (Some(a), Some(norm)) => self.q_b_proj.forward(&norm.forward(&a.forward(xs)?)?)?,
            _ => self.q_b_proj.forward(xs)?,
        };
        let q = q_proj
            .reshape((b, t, self.num_heads, self.qk_head_dim))?
            .transpose(1, 2)?
            .contiguous()?; // [B, H, T, qk_head_dim]
        let q_nope = q.narrow(3, 0, self.qk_nope_head_dim)?;
        let q_pe = q
            .narrow(3, self.qk_nope_head_dim, self.qk_rope_head_dim)?
            .contiguous()?;

        let kv_a = self.kv_a_proj_with_mqa.forward(xs)?;
        let c_kv_raw = kv_a.narrow(2, 0, self.kv_lora_rank)?;
        let k_pe_raw = kv_a
            .narrow(2, self.kv_lora_rank, self.qk_rope_head_dim)?
            .reshape((b, t, 1, self.qk_rope_head_dim))?
            .transpose(1, 2)?
            .contiguous()?; // [B, 1, T, rope_dim]
        let c_kv = self.kv_a_layernorm.forward(&c_kv_raw)?;

        let (q_pe, k_pe) = self.rope.forward(&q_pe, &k_pe_raw, &[past_len])?;
        let (all_c_kv, all_k_pe) = cache.append(&c_kv, &k_pe)?;
        let s_total = all_c_kv.dim(1)?;

        let kv_expanded = self
            .kv_b_proj
            .forward(&all_c_kv)?
            .reshape((
                b,
                s_total,
                self.num_heads,
                self.qk_nope_head_dim + self.v_head_dim,
            ))?
            .transpose(1, 2)?
            .contiguous()?;
        let k_nope = kv_expanded.narrow(3, 0, self.qk_nope_head_dim)?;
        let v = kv_expanded
            .narrow(3, self.qk_nope_head_dim, self.v_head_dim)?
            .to_dtype(DType::F32)?
            .contiguous()?;

        let k_pe_exp = all_k_pe
            .broadcast_as((b, self.num_heads, s_total, self.qk_rope_head_dim))?
            .contiguous()?;
        let q_full = Tensor::cat(&[&q_nope, &q_pe], 3)?
            .to_dtype(DType::F32)?
            .contiguous()?;
        let k_full = Tensor::cat(&[&k_nope, &k_pe_exp], 3)?
            .to_dtype(DType::F32)?
            .contiguous()?;

        // Explicit scaled dot-product attention supports asymmetric qk_head_dim != v_head_dim
        // cleanly across CPU, Metal, CUDA, ROCm, and Vulkan without padding overhead.
        let mut scores = (q_full.matmul(&k_full.transpose(2, 3)?)? * self.scale)?;
        if t > 1 {
            let mut mask = vec![0f32; t * s_total];
            for i in 0..t {
                let query_pos = past_len + i;
                for j in (query_pos + 1)..s_total {
                    mask[i * s_total + j] = f32::NEG_INFINITY;
                }
            }
            let mask = Tensor::from_vec(mask, (1, 1, t, s_total), xs.device())?;
            scores = scores.broadcast_add(&mask)?;
        }
        let probs = hanzo_nn::ops::softmax_last_dim(&scores)?;
        let attn = probs
            .matmul(&v)?
            .to_dtype(orig_dtype)?
            .transpose(1, 2)?
            .reshape((b, t, self.num_heads * self.v_head_dim))?;
        self.o_proj.forward(&attn)
    }

    fn isq_layers(&mut self) -> Vec<&mut Arc<dyn QuantMethod>> {
        let mut out = Vec::with_capacity(5);
        if let Some(ref mut a) = self.q_a_proj {
            out.push(a);
        }
        out.push(&mut self.q_b_proj);
        out.push(&mut self.kv_a_proj_with_mqa);
        out.push(&mut self.kv_b_proj);
        out.push(&mut self.o_proj);
        out
    }
}

struct SwiGluMlp {
    gate_proj: Arc<dyn QuantMethod>,
    up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
}

impl SwiGluMlp {
    fn new(hidden_size: usize, intermediate_size: usize, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            gate_proj: linear_no_bias(hidden_size, intermediate_size, &None, vb.pp("gate_proj"))?,
            up_proj: linear_no_bias(hidden_size, intermediate_size, &None, vb.pp("up_proj"))?,
            down_proj: linear_no_bias(intermediate_size, hidden_size, &None, vb.pp("down_proj"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let gate = self.gate_proj.forward(xs)?.silu()?;
        let up = self.up_proj.forward(xs)?;
        self.down_proj.forward(&(gate * up)?)
    }

    fn isq_layers(&mut self) -> Vec<&mut Arc<dyn QuantMethod>> {
        vec![&mut self.gate_proj, &mut self.up_proj, &mut self.down_proj]
    }
}

/// Top-K routed sparse MoE + always-active shared expert (`noaux_tc` group routing + sigmoid).
struct BailingMoe3Ffn {
    gate: Arc<dyn QuantMethod>,
    e_score_correction_bias: Option<Vec<f32>>,
    experts: Vec<SwiGluMlp>,
    shared_experts: Option<SwiGluMlp>,
    num_experts: usize,
    top_k: usize,
    n_group: usize,
    topk_group: usize,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
    use_sigmoid: bool,
}

impl BailingMoe3Ffn {
    fn new(cfg: &Llada3BailingMoe3Config, vb: ShardedVarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let gate = linear_no_bias(h, cfg.num_experts, &None, vb.pp("gate"))?;
        let e_score_correction_bias = if cfg.moe_router_enable_expert_bias {
            vb.pp("gate")
                .get(cfg.num_experts, "e_score_correction_bias")
                .ok()
                .and_then(|t| t.to_dtype(DType::F32).ok())
                .and_then(|t| t.to_vec1::<f32>().ok())
        } else {
            None
        };

        let vb_e = vb.pp("experts");
        let mut experts = Vec::with_capacity(cfg.num_experts);
        for i in 0..cfg.num_experts {
            experts.push(SwiGluMlp::new(h, cfg.moe_intermediate_size, vb_e.pp(i))?);
        }

        let shared_experts = if cfg.num_shared_experts > 0
            && cfg.moe_shared_expert_intermediate_size > 0
        {
            Some(SwiGluMlp::new(
                h,
                cfg.moe_shared_expert_intermediate_size * cfg.num_shared_experts,
                vb.pp("shared_experts"),
            )?)
        } else {
            None
        };

        Ok(Self {
            gate,
            e_score_correction_bias,
            experts,
            shared_experts,
            num_experts: cfg.num_experts,
            top_k: cfg.num_experts_per_tok.min(cfg.num_experts).max(1),
            n_group: cfg.n_group,
            topk_group: cfg.topk_group,
            norm_topk_prob: cfg.norm_topk_prob,
            routed_scaling_factor: cfg.routed_scaling_factor as f32,
            use_sigmoid: cfg.scoring_func.eq_ignore_ascii_case("sigmoid"),
        })
    }

    /// Select `(expert_idx, normalized_weight)` pairs for one token using `noaux_tc` routing.
    fn route_token(&self, raw_scores: &[f32]) -> Vec<(usize, f32)> {
        let mut biased: Vec<f32> = match &self.e_score_correction_bias {
            Some(bias) => raw_scores
                .iter()
                .zip(bias)
                .map(|(s, b)| s + b)
                .collect(),
            None => raw_scores.to_vec(),
        };

        // Group-limited candidate mask when n_group evenly divides num_experts.
        if self.n_group > 1
            && self.topk_group > 0
            && self.topk_group < self.n_group
            && self.num_experts.is_multiple_of(self.n_group)
        {
            let group_size = self.num_experts / self.n_group;
            let mut group_scores: Vec<(usize, f32)> = (0..self.n_group)
                .map(|g| {
                    let slice = &biased[g * group_size..(g + 1) * group_size];
                    let mut top2 = slice.to_vec();
                    top2.sort_by(|a, b| b.total_cmp(a));
                    let sum2: f32 = top2.into_iter().take(2).sum();
                    (g, sum2)
                })
                .collect();
            group_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
            let mut allowed = vec![false; self.n_group];
            for &(g, _) in group_scores.iter().take(self.topk_group) {
                allowed[g] = true;
            }
            for (g, &keep) in allowed.iter().enumerate() {
                if !keep {
                    for x in &mut biased[g * group_size..(g + 1) * group_size] {
                        *x = f32::NEG_INFINITY;
                    }
                }
            }
        }

        let mut indices: Vec<usize> = (0..self.num_experts).collect();
        indices.sort_by(|&a, &b| biased[b].total_cmp(&biased[a]));
        indices.truncate(self.top_k);

        let mut weights: Vec<f32> = indices.iter().map(|&idx| raw_scores[idx]).collect();
        if self.norm_topk_prob {
            let sum: f32 = weights.iter().sum::<f32>().max(1e-20);
            for w in &mut weights {
                *w /= sum;
            }
        }
        for w in &mut weights {
            *w *= self.routed_scaling_factor;
        }
        indices.into_iter().zip(weights).collect()
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, t, h) = xs.dims3()?;
        let orig_dtype = xs.dtype();
        let flat = xs.reshape((b * t, h))?;

        let router_logits = self.gate.forward(&flat)?.to_dtype(DType::F32)?;
        let router_scores = if self.use_sigmoid {
            hanzo_nn::ops::sigmoid(&router_logits)?
        } else {
            hanzo_nn::ops::softmax_last_dim(&router_logits)?
        };
        let score_rows: Vec<Vec<f32>> = router_scores.to_vec2()?;

        let mut token_outputs = Vec::with_capacity(b * t);
        for (tok_idx, row) in score_rows.iter().enumerate() {
            let tok_x = flat.narrow(0, tok_idx, 1)?;
            let selected = self.route_token(row);
            let mut acc = Tensor::zeros((1, h), DType::F32, xs.device())?;
            for (expert_idx, weight) in selected {
                let e_out = self.experts[expert_idx]
                    .forward(&tok_x)?
                    .to_dtype(DType::F32)?;
                acc = (acc + (e_out * weight as f64)?)?;
            }
            token_outputs.push(acc);
        }
        let mut out = Tensor::cat(&token_outputs, 0)?
            .to_dtype(orig_dtype)?
            .reshape((b, t, h))?;
        if let Some(ref shared) = self.shared_experts {
            out = (out + shared.forward(xs)?)?;
        }
        Ok(out)
    }

    fn isq_layers(&mut self) -> Vec<&mut Arc<dyn QuantMethod>> {
        let mut out = vec![&mut self.gate];
        for e in &mut self.experts {
            out.extend(e.isq_layers());
        }
        if let Some(ref mut shared) = self.shared_experts {
            out.extend(shared.isq_layers());
        }
        out
    }
}

enum ThinkerAttn {
    Kda(KdaLinearAttention),
    Mla(MlaAttention),
}

enum ThinkerFfn {
    Dense(SwiGluMlp),
    Moe(BailingMoe3Ffn),
}

struct ThinkerLayer {
    input_layernorm: RmsNorm,
    attn: ThinkerAttn,
    post_attention_layernorm: RmsNorm,
    ffn: ThinkerFfn,
}

impl ThinkerLayer {
    fn new(
        layer_idx: usize,
        cfg: &Llada3BailingMoe3Config,
        rope: Arc<RotaryEmbedding>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let input_layernorm =
            RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))?;
        let attn = if cfg.is_mla_layer(layer_idx) {
            ThinkerAttn::Mla(MlaAttention::new(cfg, rope, vb.pp("self_attn"))?)
        } else {
            ThinkerAttn::Kda(KdaLinearAttention::new(cfg, vb.pp("linear_attn"))?)
        };
        let post_attention_layernorm = RmsNorm::new(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb.pp("post_attention_layernorm"),
        )?;
        let ffn = if cfg.is_moe_layer(layer_idx) {
            ThinkerFfn::Moe(BailingMoe3Ffn::new(cfg, vb.pp("mlp"))?)
        } else {
            ThinkerFfn::Dense(SwiGluMlp::new(
                cfg.hidden_size,
                cfg.intermediate_size,
                vb.pp("mlp"),
            )?)
        };
        Ok(Self {
            input_layernorm,
            attn,
            post_attention_layernorm,
            ffn,
        })
    }

    fn forward(&self, xs: &Tensor, cache: &mut ThinkerLayerCache) -> Result<Tensor> {
        let residual = xs;
        let normed = self.input_layernorm.forward(xs)?;
        let attn_out = match (&self.attn, cache) {
            (ThinkerAttn::Kda(kda), ThinkerLayerCache::Kda(state)) => kda.forward(&normed, state)?,
            (ThinkerAttn::Mla(mla), ThinkerLayerCache::Mla(kv)) => mla.forward(&normed, kv)?,
            _ => hanzo_ml::bail!("ThinkerLayerCache variant mismatch with layer attention type"),
        };
        let xs = (residual + attn_out)?;
        let residual = &xs;
        let normed = self.post_attention_layernorm.forward(&xs)?;
        let ffn_out = match &self.ffn {
            ThinkerFfn::Dense(mlp) => mlp.forward(&normed)?,
            ThinkerFfn::Moe(moe) => moe.forward(&normed)?,
        };
        residual + ffn_out
    }

    fn isq_layers(&mut self) -> Vec<&mut Arc<dyn QuantMethod>> {
        let mut out = match &mut self.attn {
            ThinkerAttn::Kda(k) => k.isq_layers(),
            ThinkerAttn::Mla(m) => m.isq_layers(),
        };
        match &mut self.ffn {
            ThinkerFfn::Dense(mlp) => out.extend(mlp.isq_layers()),
            ThinkerFfn::Moe(moe) => out.extend(moe.isq_layers()),
        }
        out
    }
}

/// Complete `LLaDA3.0-Live` BailingMoE3 Thinker backbone (`3:1` KDA + MLA + MoE + LM head).
pub struct Llada3BailingMoe3Thinker {
    embed_tokens: Embedding,
    layers: Vec<ThinkerLayer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    cfg: Llada3BailingMoe3Config,
    device: Device,
    dtype: DType,
}

impl Llada3BailingMoe3Thinker {
    pub fn new(cfg: &Llada3BailingMoe3Config, vb: ShardedVarBuilder) -> Result<Self> {
        let device = vb.device().clone();
        let dtype = vb.dtype();
        let rope_dim = cfg.qk_rope_head_dim.max(2);
        let rope = Arc::new(RotaryEmbedding::new(
            cfg.rope_theta as f32,
            rope_dim,
            cfg.max_position_embeddings.min(65_536).max(2048),
            &device,
            !cfg.rope_interleave,
            dtype,
        )?);

        let vb_model = vb.pp("model");
        let embed_tokens = embedding(
            cfg.vocab_size,
            cfg.hidden_size,
            vb_model.pp("embed_tokens"),
            &None,
        )?;
        let vb_layers = vb_model.pp("layers");
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(ThinkerLayer::new(i, cfg, rope.clone(), vb_layers.pp(i))?);
        }
        let norm = RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb_model.pp("norm"))?;
        let lm_head = linear_no_bias(cfg.hidden_size, cfg.vocab_size, &None, vb.pp("lm_head"))?;

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            cfg: cfg.clone(),
            device,
            dtype,
        })
    }

    pub fn config(&self) -> &Llada3BailingMoe3Config {
        &self.cfg
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn new_cache(&self) -> ThinkerStreamCache {
        ThinkerStreamCache::new(&self.cfg)
    }

    pub fn embed_tokens(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.embed_tokens.forward(input_ids)
    }

    /// Run one incremental forward pass on pre-computed input embeddings `[B, T, hidden_size]`,
    /// updating per-layer KDA recurrent states and MLA compressed-KV caches in place.
    ///
    /// When `only_last_logits` is true, returns `(last_hidden [B, 1, H], last_logits [B, 1, V])`.
    pub fn forward_embeds(
        &self,
        inputs_embeds: &Tensor,
        cache: &mut ThinkerStreamCache,
        only_last_logits: bool,
    ) -> Result<(Tensor, Tensor)> {
        if cache.layers.len() != self.layers.len() {
            hanzo_ml::bail!(
                "ThinkerStreamCache layer count ({}) != model layers ({})",
                cache.layers.len(),
                self.layers.len()
            );
        }
        let (_, t, _) = inputs_embeds.dims3()?;
        let mut xs = inputs_embeds.to_dtype(self.dtype)?;
        for (layer, layer_cache) in self.layers.iter().zip(cache.layers.iter_mut()) {
            xs = layer.forward(&xs, layer_cache)?;
        }
        cache.seen_tokens += t;

        let hidden = self.norm.forward(&xs)?;
        let tail = if only_last_logits && t > 1 {
            hidden.narrow(1, t - 1, 1)?
        } else {
            hidden
        };
        let logits = self.lm_head.forward(&tail)?;
        Ok((tail, logits))
    }

    /// Convenience incremental forward pass for token IDs `[B, T]`.
    pub fn forward_ids(
        &self,
        input_ids: &Tensor,
        cache: &mut ThinkerStreamCache,
        only_last_logits: bool,
    ) -> Result<(Tensor, Tensor)> {
        let embeds = self.embed_tokens(input_ids)?;
        self.forward_embeds(&embeds, cache, only_last_logits)
    }

    pub fn isq_layers(&mut self) -> Vec<&mut Arc<dyn QuantMethod>> {
        let mut out = vec![&mut self.lm_head];
        for layer in &mut self.layers {
            out.extend(layer.isq_layers());
        }
        out
    }
}
