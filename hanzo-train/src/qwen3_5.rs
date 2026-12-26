//! Differentiable pure-Rust LoRA + STE QAT decoder forward for the **Qwen3.5** hybrid family
//! (`Qwen3_5ForConditionalGeneration` / `qwen3_5_text` — Zen 6 Nano `0.8B/2B/4B/9B`, Zen 5, Zen 6).
//!
//! Architecture faithfully matches `hanzo-engine`'s `quantized_qwen3_5_moe.rs`:
//! - Centered RMSNorm `(1.0 + w)` on `input_layernorm`, `post_attention_layernorm`, `norm`,
//!   `q_norm`, and `k_norm` (while `linear_attn.norm` is unshifted and gated by `silu(z)`).
//! - Hybrid layer schedule:
//!   - `linear_attention` (Gated DeltaNet): `in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`,
//!     differentiable causal depthwise `conv1d` (`kernel = 4`) + SiLU, L2-normalized Q/K,
//!     exact HF grouped-head repeat-interleave (`num_k_heads -> num_v_heads`, zero weight
//!     permutation!), differentiable gated delta rule recurrence, gated RMSNorm, and `out_proj`.
//!   - `full_attention`: doubled `q_proj` (`q` + sigmoid output gate when `attn_output_gate`),
//!     `q_norm`/`k_norm`, partial RoPE (`rotary_dim = head_dim * partial_rotary_factor`),
//!     GQA, causal attention, output gate `attn_out * sigmoid(gate)`, and `o_proj`.
//! - Dense SwiGLU MLP (`gate_proj`, `up_proj`, `down_proj`).
//! - Supports `forward_base()` (LoRA OFF, QAT OFF) for **zero-extra-VRAM self-teacher**
//!   BF16 -> STE `PTQ1_0` / `AFQ2` / `Int4` QAT recovery!

use std::collections::BTreeMap;

use hanzo_ml::{DType, Device, IndexOp, Module, Result, Tensor, D};
use hanzo_nn::{rotary_emb, Embedding, Init, Linear, RmsNorm, VarMap};

use crate::config::ModelConfig;
use crate::lora::{LoraDelta, LoraLinear};
use crate::model::Weights;
use crate::qat::QatConfig;
use crate::suffix::{Block, Stack};
use crate::types::LoraConfig;

const L2_NORM_EPS: f64 = 1e-6;

fn sigmoid(x: &Tensor) -> Result<Tensor> {
    let f = if x.dtype() != DType::F32 {
        x.to_dtype(DType::F32)?
    } else {
        x.clone()
    };
    let s = (f.neg()?.exp()? + 1.0)?.recip()?;
    if s.dtype() != x.dtype() {
        s.to_dtype(x.dtype())
    } else {
        Ok(s)
    }
}

fn l2_norm_last_dim(x: &Tensor) -> Result<Tensor> {
    let f = x.to_dtype(DType::F32)?;
    let denom = (f.sqr()?.sum_keepdim(D::Minus1)? + L2_NORM_EPS)?.sqrt()?;
    f.broadcast_div(&denom)
}

/// Differentiable centered RMSNorm: uses `(1.0 + weight)` in `F32` -> `model_dtype`.
fn centered_rmsnorm(w: Tensor, eps: f64, dtype: DType) -> Result<RmsNorm> {
    let shifted = (w.to_dtype(DType::F32)? + 1.0)?.to_dtype(dtype)?;
    Ok(RmsNorm::new(shifted, eps))
}

/// Grouped-query attention key/value expansion: `(b, n_kv, l, hd) -> (b, n_kv*n_rep, l, hd)`.
fn repeat_kv(x: Tensor, n_rep: usize) -> Result<Tensor> {
    if n_rep == 1 {
        return Ok(x);
    }
    let (b, n_kv, l, hd) = x.dims4()?;
    x.unsqueeze(2)?
        .expand((b, n_kv, n_rep, l, hd))?
        .reshape((b, n_kv * n_rep, l, hd))
}

/// Repeat-interleave key/query heads from `num_k_heads` to `num_v_heads` in HF grouped order:
/// `(b, l, kh, dk) -> (b, l, kh * rep, dk)`.
fn repeat_interleave_gdn(x: &Tensor, rep: usize) -> Result<Tensor> {
    if rep == 1 {
        return Ok(x.clone());
    }
    let (b, l, kh, dk) = x.dims4()?;
    x.unsqueeze(3)?
        .expand((b, l, kh, rep, dk))?
        .reshape((b, l, kh * rep, dk))
}

/// Differentiable causal depthwise 1D convolution over `(b, l, c)` with `conv_w` of shape `(c, 1, k)`
/// (or `(c, k)`), followed by SiLU. Zero non-differentiable custom ops so exact gradients flow to `x`.
fn causal_depthwise_conv1d_silu(x: &Tensor, conv_w: &Tensor, kernel: usize) -> Result<Tensor> {
    let (b, l, c) = x.dims3()?;
    let x_f32 = x.to_dtype(DType::F32)?;
    let w_f32 = if conv_w.rank() == 3 {
        conv_w.squeeze(1)?.to_dtype(DType::F32)?
    } else {
        conv_w.to_dtype(DType::F32)?
    }; // (c, kernel)

    let pad = if kernel > 1 {
        let zeros = Tensor::zeros((b, kernel - 1, c), DType::F32, x.device())?;
        Tensor::cat(&[&zeros, &x_f32], 1)?
    } else {
        x_f32
    };

    let mut acc: Option<Tensor> = None;
    for tap in 0..kernel {
        let slice = pad.narrow(1, tap, l)?; // (b, l, c)
        let w_tap = w_f32.narrow(1, tap, 1)?.reshape((1, 1, c))?;
        let term = slice.broadcast_mul(&w_tap)?;
        acc = Some(match acc {
            None => term,
            Some(prev) => (prev + term)?,
        });
    }
    let conv_out = acc.unwrap();
    hanzo_nn::ops::silu(&conv_out)
}

/// Differentiable gated delta rule recurrence matching `hanzo_engine::models::gdn::recurrence_portable`.
/// Inputs: `q, k`: `(b, l, vh, dk)`, `v`: `(b, l, vh, dv)`, `g, beta`: `(b, l, vh)`.
/// Returns: `(b, l, vh, dv)` in `F32`.
fn gdn_recurrence_diff(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
) -> Result<Tensor> {
    let (b, l, vh, dk) = q.dims4()?;
    let dv = v.dim(D::Minus1)?;
    let scale = 1.0 / (dk as f64).sqrt();

    let q = (q.transpose(1, 2)?.contiguous()?.to_dtype(DType::F32)? * scale)?; // (b, vh, l, dk)
    let k = k.transpose(1, 2)?.contiguous()?.to_dtype(DType::F32)?;
    let v = v.transpose(1, 2)?.contiguous()?.to_dtype(DType::F32)?;
    let g = g.transpose(1, 2)?.contiguous()?.to_dtype(DType::F32)?; // (b, vh, l)
    let beta = beta.transpose(1, 2)?.contiguous()?.to_dtype(DType::F32)?;

    let mut s = Tensor::zeros((b, vh, dk, dv), DType::F32, q.device())?;
    let mut outputs = Vec::with_capacity(l);

    for i in 0..l {
        let q_t = q.i((.., .., i, ..))?; // (b, vh, dk)
        let k_t = k.i((.., .., i, ..))?; // (b, vh, dk)
        let v_t = v.i((.., .., i, ..))?; // (b, vh, dv)
        let g_t = g.i((.., .., i))?; // (b, vh)
        let beta_t = beta.i((.., .., i))?; // (b, vh)

        let decay = g_t.exp()?.unsqueeze(D::Minus1)?.unsqueeze(D::Minus1)?;
        s = s.broadcast_mul(&decay)?;

        let k_exp = k_t.unsqueeze(D::Minus1)?; // (b, vh, dk, 1)
        let kv_mem = s.broadcast_mul(&k_exp)?.sum(2)?; // (b, vh, dv)

        let beta_exp = beta_t.unsqueeze(D::Minus1)?;
        let delta = (v_t - kv_mem)?.broadcast_mul(&beta_exp)?;

        let outer = k_exp.broadcast_mul(&delta.unsqueeze(2)?)?;
        s = (s + outer)?;

        let q_exp = q_t.unsqueeze(D::Minus1)?;
        let y_t = s.broadcast_mul(&q_exp)?.sum(2)?;
        outputs.push(y_t);
    }

    let out = Tensor::stack(&outputs, 2)?; // (b, vh, l, dv)
    out.transpose(1, 2)?.contiguous()
}

/// Apply partial RoPE to the first `rot_dim` channels of `x` (`(b, heads, l, head_dim)`).
fn apply_partial_rope(x: &Tensor, cos: &Tensor, sin: &Tensor, rot_dim: usize) -> Result<Tensor> {
    let head_dim = x.dim(D::Minus1)?;
    if rot_dim >= head_dim {
        return rotary_emb::rope_slow(x, cos, sin);
    }
    let x_rot = x.narrow(D::Minus1, 0, rot_dim)?.contiguous()?;
    let x_pass = x.narrow(D::Minus1, rot_dim, head_dim - rot_dim)?;
    let roped = rotary_emb::rope_slow(&x_rot, cos, sin)?;
    Tensor::cat(&[&roped, &x_pass], D::Minus1)
}

#[derive(Clone)]
struct Qwen35FullAttention {
    q_proj: LoraLinear,
    k_proj: LoraLinear,
    v_proj: LoraLinear,
    o_proj: LoraLinear,
    q_norm: Option<RmsNorm>,
    k_norm: Option<RmsNorm>,
    num_heads: usize,
    num_kv_heads: usize,
    num_kv_groups: usize,
    head_dim: usize,
    rot_dim: usize,
    attn_output_gate: bool,
}

impl Qwen35FullAttention {
    fn forward(
        &self,
        xs: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Tensor>,
        base_only: bool,
    ) -> Result<Tensor> {
        let (b, l, _) = xs.dims3()?;
        let (q_raw, k_raw, v_raw) = if base_only {
            (
                self.q_proj.forward_base(xs)?,
                self.k_proj.forward_base(xs)?,
                self.v_proj.forward_base(xs)?,
            )
        } else {
            (
                self.q_proj.forward(xs)?,
                self.k_proj.forward(xs)?,
                self.v_proj.forward(xs)?,
            )
        };

        let (q_heads, gate) = if self.attn_output_gate {
            let qg = q_raw.reshape((b, l, self.num_heads, self.head_dim * 2))?;
            let q = qg.narrow(D::Minus1, 0, self.head_dim)?;
            let g = qg
                .narrow(D::Minus1, self.head_dim, self.head_dim)?
                .reshape((b, l, self.num_heads * self.head_dim))?;
            (q, Some(g))
        } else {
            (q_raw.reshape((b, l, self.num_heads, self.head_dim))?, None)
        };

        let mut q = q_heads;
        let mut k = k_raw.reshape((b, l, self.num_kv_heads, self.head_dim))?;
        if let Some(qn) = &self.q_norm {
            q = qn.forward_diff(&q)?;
        }
        if let Some(kn) = &self.k_norm {
            k = kn.forward_diff(&k)?;
        }

        let q = q.transpose(1, 2)?.contiguous()?;
        let k = k.transpose(1, 2)?.contiguous()?;
        let v = v_raw
            .reshape((b, l, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = apply_partial_rope(&q, cos, sin, self.rot_dim)?;
        let k = apply_partial_rope(&k, cos, sin, self.rot_dim)?;

        let k = repeat_kv(k, self.num_kv_groups)?.contiguous()?;
        let v = repeat_kv(v, self.num_kv_groups)?.contiguous()?;

        let scale = 1.0f64 / (self.head_dim as f64).sqrt();
        let scores = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
        let scores = match mask {
            Some(m) => scores.broadcast_add(m)?,
            None => scores,
        };
        let probs = if scores.dtype() != DType::F32 {
            hanzo_nn::ops::softmax(&scores.to_dtype(DType::F32)?, D::Minus1)?.to_dtype(v.dtype())?
        } else {
            hanzo_nn::ops::softmax(&scores, D::Minus1)?
        };
        let mut out = probs
            .matmul(&v)?
            .transpose(1, 2)?
            .reshape((b, l, self.num_heads * self.head_dim))?;

        if let Some(g) = gate {
            let sig = sigmoid(&g)?;
            out = out.broadcast_mul(&sig)?;
        }

        if base_only {
            self.o_proj.forward_base(&out)
        } else {
            self.o_proj.forward(&out)
        }
    }
}

#[derive(Clone)]
struct Qwen35GatedDeltaNet {
    in_proj_qkv: LoraLinear,
    in_proj_z: LoraLinear,
    in_proj_b: LoraLinear,
    in_proj_a: LoraLinear,
    out_proj: LoraLinear,
    conv1d_weight: Tensor,
    neg_exp_a_log: Tensor, // (num_v_heads,) f32 = -exp(A_log)
    dt_bias: Tensor,       // (num_v_heads,) f32
    norm: RmsNorm,         // unshifted linear_attn.norm (head_v_dim,) f32
    num_k_heads: usize,
    num_v_heads: usize,
    head_k_dim: usize,
    head_v_dim: usize,
    key_dim: usize,
    value_dim: usize,
    conv_kernel: usize,
}

impl Qwen35GatedDeltaNet {
    fn forward(&self, xs: &Tensor, base_only: bool) -> Result<Tensor> {
        let (b, l, _) = xs.dims3()?;
        let x_dtype = xs.dtype();
        let (qkv, z, b_raw, a_raw) = if base_only {
            (
                self.in_proj_qkv.forward_base(xs)?,
                self.in_proj_z.forward_base(xs)?,
                self.in_proj_b.forward_base(xs)?,
                self.in_proj_a.forward_base(xs)?,
            )
        } else {
            (
                self.in_proj_qkv.forward(xs)?,
                self.in_proj_z.forward(xs)?,
                self.in_proj_b.forward(xs)?,
                self.in_proj_a.forward(xs)?,
            )
        };

        let conv_out = causal_depthwise_conv1d_silu(&qkv, &self.conv1d_weight, self.conv_kernel)?;
        let q = conv_out
            .narrow(D::Minus1, 0, self.key_dim)?
            .reshape((b, l, self.num_k_heads, self.head_k_dim))?;
        let k = conv_out
            .narrow(D::Minus1, self.key_dim, self.key_dim)?
            .reshape((b, l, self.num_k_heads, self.head_k_dim))?;
        let v = conv_out
            .narrow(D::Minus1, 2 * self.key_dim, self.value_dim)?
            .reshape((b, l, self.num_v_heads, self.head_v_dim))?;

        let q = l2_norm_last_dim(&q)?;
        let k = l2_norm_last_dim(&k)?;
        let rep = self.num_v_heads / self.num_k_heads;
        let q = repeat_interleave_gdn(&q, rep)?;
        let k = repeat_interleave_gdn(&k, rep)?;

        // beta = sigmoid(b_raw), g = -exp(A_log) * softplus(a_raw + dt_bias)
        let beta = sigmoid(&b_raw.to_dtype(DType::F32)?)?;
        let dt_bias = self.dt_bias.reshape((1, 1, self.num_v_heads))?;
        let xa = a_raw.to_dtype(DType::F32)?.broadcast_add(&dt_bias)?;
        // Numerically stable differentiable softplus(x) = max(x, 0) + log(1 + exp(-|x|))
        let zero = xa.zeros_like()?;
        let relu = xa.maximum(&zero)?;
        let sp = (relu + (xa.abs()?.neg()?.exp()? + 1.0)?.log()?)?;
        let neg_exp_a = self.neg_exp_a_log.reshape((1, 1, self.num_v_heads))?;
        let g = sp.broadcast_mul(&neg_exp_a)?;

        let y = gdn_recurrence_diff(&q, &k, &v, &g, &beta)?; // (b, l, vh, dv) f32
        let y_norm = self.norm.forward_diff(&y)?;
        let z_f32 = z
            .to_dtype(DType::F32)?
            .reshape((b, l, self.num_v_heads, self.head_v_dim))?;
        let z_gate = hanzo_nn::ops::silu(&z_f32)?;
        let gated = (y_norm * z_gate)?
            .reshape((b, l, self.value_dim))?
            .to_dtype(x_dtype)?;

        if base_only {
            self.out_proj.forward_base(&gated)
        } else {
            self.out_proj.forward(&gated)
        }
    }
}

#[derive(Clone)]
enum Qwen35Mixer {
    Full(Qwen35FullAttention),
    Linear(Qwen35GatedDeltaNet),
}

#[derive(Clone)]
struct Qwen35Mlp {
    gate_proj: LoraLinear,
    up_proj: LoraLinear,
    down_proj: LoraLinear,
}

impl Qwen35Mlp {
    fn forward(&self, xs: &Tensor, base_only: bool) -> Result<Tensor> {
        if base_only {
            let gate = hanzo_nn::ops::silu(&self.gate_proj.forward_base(xs)?)?;
            let up = self.up_proj.forward_base(xs)?;
            self.down_proj.forward_base(&(gate * up)?)
        } else {
            let gate = hanzo_nn::ops::silu(&self.gate_proj.forward(xs)?)?;
            let up = self.up_proj.forward(xs)?;
            self.down_proj.forward(&(gate * up)?)
        }
    }
}

#[derive(Clone)]
struct Qwen35Moe {
    gate: Linear,
    experts_gate_up: Tensor,
    experts_down: Tensor,
    shared_expert: Qwen35Mlp,
    shared_expert_gate: Linear,
    top_k: usize,
    moe_intermediate_size: usize,
    norm_topk_prob: bool,
}

impl Qwen35Moe {
    fn forward(&self, xs: &Tensor, base_only: bool) -> Result<Tensor> {
        let (b, l, h) = xs.dims3()?;
        let dtype = xs.dtype();
        let dev = xs.device();
        let n = b * l;

        // Shared expert branch (differentiable through LoRA + input `xs`).
        let sh_out = self.shared_expert.forward(xs, base_only)?;
        let sh_gate = sigmoid(&self.shared_expert_gate.forward(xs)?)?.to_dtype(dtype)?;
        let sh_gated = sh_out.broadcast_mul(&sh_gate)?;

        // Routed expert branch (frozen expert weights, differentiable wrt `xs` & routing probs).
        let xs_2d = xs.reshape((n, h))?;
        let logits = self.gate.forward(&xs_2d)?.to_dtype(DType::F32)?;
        let probs = hanzo_nn::ops::softmax(&logits, D::Minus1)?; // (n, E)
        let probs_vec = probs.detach().to_vec2::<f32>()?;
        let k = self.top_k;

        let mut idx_flat: Vec<u32> = Vec::with_capacity(n * k);
        let mut by_expert: BTreeMap<usize, (Vec<u32>, Vec<u32>)> = BTreeMap::new();
        for (tok, row) in probs_vec.iter().enumerate() {
            let mut ranked: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (slot, &(exp_id, _)) in ranked.iter().take(k).enumerate() {
                idx_flat.push(exp_id as u32);
                let entry = by_expert.entry(exp_id).or_default();
                entry.0.push(tok as u32);
                entry.1.push((tok * k + slot) as u32);
            }
        }

        let idx_tensor = Tensor::from_vec(idx_flat, (n, k), dev)?;
        let mut top_w = probs.gather(&idx_tensor, 1)?; // (n, k) F32
        if self.norm_topk_prob {
            let denom = (top_w.sum_keepdim(1)? + 1e-9)?;
            top_w = top_w.broadcast_div(&denom)?;
        }
        let top_w_flat = top_w.reshape((n * k,))?;

        let ff = self.moe_intermediate_size;
        let mut routed_acc = Tensor::zeros((n, h), dtype, dev)?;
        for (exp_id, (toks, slots)) in by_expert {
            let m = toks.len();
            let tok_ids = Tensor::from_vec(toks, (m,), dev)?;
            let slot_ids = Tensor::from_vec(slots, (m,), dev)?;

            let x_e = xs_2d.index_select(&tok_ids, 0)?; // (m, h)
            let w_gu = self.experts_gate_up.i(exp_id)?; // (2*ff, h)
            let w_dn = self.experts_down.i(exp_id)?; // (h, ff)

            let gu = x_e.matmul(&w_gu.t()?)?; // (m, 2*ff)
            let g = gu.narrow(1, 0, ff)?;
            let u = gu.narrow(1, ff, ff)?;
            let act = (hanzo_nn::ops::silu(&g)? * u)?; // (m, ff)
            let y_e = act.matmul(&w_dn.t()?)?; // (m, h)

            let w_e = top_w_flat
                .index_select(&slot_ids, 0)?
                .reshape((m, 1))?
                .to_dtype(dtype)?;
            let y_e = y_e.broadcast_mul(&w_e)?;
            routed_acc = routed_acc.index_add(&tok_ids, &y_e, 0)?;
        }

        let routed_3d = routed_acc.reshape((b, l, h))?;
        sh_gated + routed_3d
    }
}

#[derive(Clone)]
enum Qwen35FeedForward {
    Dense(Qwen35Mlp),
    Moe(Qwen35Moe),
}

impl Qwen35FeedForward {
    fn forward(&self, xs: &Tensor, base_only: bool) -> Result<Tensor> {
        match self {
            Self::Dense(mlp) => mlp.forward(xs, base_only),
            Self::Moe(moe) => moe.forward(xs, base_only),
        }
    }
}

#[derive(Clone)]
pub(crate) struct Qwen35Layer {
    mixer: Qwen35Mixer,
    mlp: Qwen35FeedForward,
    input_ln: RmsNorm,
    post_ln: RmsNorm,
}

impl Qwen35Layer {
    fn forward(
        &self,
        xs: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Tensor>,
        base_only: bool,
    ) -> Result<Tensor> {
        let residual = xs;
        let hs = self.input_ln.forward_diff(xs)?;
        let hs = match &self.mixer {
            Qwen35Mixer::Full(attn) => attn.forward(&hs, cos, sin, mask, base_only)?,
            Qwen35Mixer::Linear(gdn) => gdn.forward(&hs, base_only)?,
        };
        let xs = (residual + hs)?;
        let residual = &xs;
        let hs = self.post_ln.forward_diff(&xs)?;
        let hs = self.mlp.forward(&hs, base_only)?;
        residual + hs
    }
}

impl Block for Qwen35Layer {
    fn run(
        &self,
        xs: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Tensor>,
        base_only: bool,
    ) -> Result<Tensor> {
        self.forward(xs, cos, sin, mask, base_only)
    }

    fn projections(&mut self) -> Vec<&mut LoraLinear> {
        let mut out = match &mut self.mixer {
            Qwen35Mixer::Full(m) => vec![&mut m.q_proj, &mut m.k_proj, &mut m.v_proj, &mut m.o_proj],
            Qwen35Mixer::Linear(m) => vec![
                &mut m.in_proj_qkv,
                &mut m.in_proj_z,
                &mut m.in_proj_b,
                &mut m.in_proj_a,
                &mut m.out_proj,
            ],
        };
        let mlp = match &mut self.mlp {
            Qwen35FeedForward::Dense(m) => m,
            Qwen35FeedForward::Moe(m) => &mut m.shared_expert,
        };
        out.extend([&mut mlp.gate_proj, &mut mlp.up_proj, &mut mlp.down_proj]);
        out
    }

    fn stacks(&mut self) -> Vec<&mut Tensor> {
        match &mut self.mlp {
            Qwen35FeedForward::Dense(_) => Vec::new(),
            Qwen35FeedForward::Moe(m) => vec![&mut m.experts_gate_up, &mut m.experts_down],
        }
    }
}

/// Trainable pure-Rust LoRA + STE QAT decoder for Qwen3.5 (`zen6-nano-*`, `zen5`, `zen6`).
pub struct Qwen35LoraModel {
    embed: Embedding,
    layers: Vec<Qwen35Layer>,
    norm: RmsNorm,
    lm_head: Linear,
    cos: Tensor,
    sin: Tensor,
    device: Device,
    dtype: DType,
    min_layer: usize,
    adapters: Vec<LoraDelta>,
}

fn rope_tables_partial(
    cfg: &ModelConfig,
    dtype: DType,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let dim = cfg.rotary_dim();
    // Cap precomputed table to 8192 positions for training to avoid allocating 262K tables on CPU/GPU.
    let max_seq = cfg.max_position_embeddings.min(8192);
    let theta = cfg.effective_rope_theta();
    let inv_freq: Vec<f32> = (0..dim)
        .step_by(2)
        .map(|i| 1f32 / (theta.powf(i as f64 / dim as f64)) as f32)
        .collect();
    let inv_len = inv_freq.len();
    let inv_freq = Tensor::from_vec(inv_freq, (1, inv_len), device)?;
    let t = Tensor::arange(0u32, max_seq as u32, device)?
        .to_dtype(DType::F32)?
        .reshape((max_seq, 1))?;
    let freqs = t.matmul(&inv_freq)?;
    Ok((freqs.cos()?.to_dtype(dtype)?, freqs.sin()?.to_dtype(dtype)?))
}

#[allow(clippy::too_many_arguments)]
fn make_linear_q35(
    weights: &Weights,
    varmap: &VarMap,
    lora: &LoraConfig,
    layer_idx: usize,
    prefix: &str,
    leaf: &str,
    in_dim: usize,
    out_dim: usize,
    adapters: &mut Vec<LoraDelta>,
) -> Result<LoraLinear> {
    let weight = weights.get(&format!("{prefix}.weight"))?;
    let bias = weights.get_opt(&format!("{prefix}.bias"))?;
    let base_frob = if lora.qat.max_rel_frob.is_some() {
        (weight
            .detach()
            .to_dtype(DType::F32)?
            .sqr()?
            .sum_all()?
            .to_scalar::<f32>()? as f64)
            .sqrt()
    } else {
        0.0
    };
    let base = Linear::new(weight, bias);

    if !lora.adapts_layer(layer_idx, leaf) || lora.rank == 0 {
        let frozen_qat = if lora.qat.adapted_only {
            QatConfig::default()
        } else {
            lora.qat
        };
        return Ok(LoraLinear::frozen_qat(base, frozen_qat));
    }

    let a = varmap.get(
        (lora.rank, in_dim),
        &format!("{prefix}.lora_A.weight"),
        Init::Randn {
            mean: 0.0,
            stdev: 1.0 / lora.rank as f64,
        },
        DType::F32,
        weights.device(),
    )?;
    let b = varmap.get(
        (out_dim, lora.rank),
        &format!("{prefix}.lora_B.weight"),
        Init::Const(0.0),
        DType::F32,
        weights.device(),
    )?;
    let delta = LoraDelta {
        name: prefix.to_string(),
        a,
        b,
        scale: lora.scale(),
        base_frob,
    };
    adapters.push(delta.clone());
    Ok(LoraLinear::with_delta_qat(base, delta, lora.qat))
}

impl Qwen35LoraModel {
    pub fn new(
        cfg: &ModelConfig,
        weights: &Weights,
        lora: &LoraConfig,
        varmap: &VarMap,
    ) -> Result<Self> {
        let device = weights.device().clone();
        let dtype = weights.dtype();
        let mut adapters = Vec::new();

        // Detect multimodal `model.language_model.` vs text-only `model.` tensor prefix.
        let root_prefix = if weights.contains("model.language_model.embed_tokens.weight") {
            "model.language_model"
        } else {
            "model"
        };

        let embed_w = weights.get(&format!("{root_prefix}.embed_tokens.weight"))?;
        let embed = Embedding::new(embed_w.clone(), cfg.hidden_size);
        let (cos, sin) = rope_tables_partial(cfg, dtype, &device)?;

        let hd = cfg.head_dim();
        let n_heads = cfg.num_attention_heads;
        let n_kv = cfg.num_kv_heads();
        let rot_dim = cfg.rotary_dim();
        let kh = cfg.linear_num_key_heads.unwrap_or(n_heads);
        let vh = cfg.linear_num_value_heads.unwrap_or(kh);
        let dk = cfg.linear_key_head_dim.unwrap_or(hd);
        let dv = cfg.linear_value_head_dim.unwrap_or(dk);
        let key_dim = kh * dk;
        let value_dim = vh * dv;
        let conv_kernel = cfg.linear_conv_kernel_dim.unwrap_or(4);

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("{root_prefix}.layers.{i}");
            let mixer = if cfg.is_linear_attention_layer(i) {
                let la = format!("{p}.linear_attn");
                let a_log = weights.get(&format!("{la}.A_log"))?.to_dtype(DType::F32)?;
                let neg_exp_a_log = a_log.exp()?.neg()?;
                let dt_bias = weights.get(&format!("{la}.dt_bias"))?.to_dtype(DType::F32)?;
                let conv1d_weight = weights
                    .get(&format!("{la}.conv1d.weight"))?
                    .to_dtype(DType::F32)?;
                // linear_attn.norm is unshifted (no +1.0) in Qwen3.5!
                let norm_w = weights
                    .get(&format!("{la}.norm.weight"))?
                    .to_dtype(DType::F32)?;
                let gdn = Qwen35GatedDeltaNet {
                    in_proj_qkv: make_linear_q35(
                        weights,
                        varmap,
                        lora,
                        i,
                        &format!("{la}.in_proj_qkv"),
                        "in_proj_qkv",
                        cfg.hidden_size,
                        2 * key_dim + value_dim,
                        &mut adapters,
                    )?,
                    in_proj_z: make_linear_q35(
                        weights,
                        varmap,
                        lora,
                        i,
                        &format!("{la}.in_proj_z"),
                        "in_proj_z",
                        cfg.hidden_size,
                        value_dim,
                        &mut adapters,
                    )?,
                    in_proj_b: make_linear_q35(
                        weights,
                        varmap,
                        lora,
                        i,
                        &format!("{la}.in_proj_b"),
                        "in_proj_b",
                        cfg.hidden_size,
                        vh,
                        &mut adapters,
                    )?,
                    in_proj_a: make_linear_q35(
                        weights,
                        varmap,
                        lora,
                        i,
                        &format!("{la}.in_proj_a"),
                        "in_proj_a",
                        cfg.hidden_size,
                        vh,
                        &mut adapters,
                    )?,
                    out_proj: make_linear_q35(
                        weights,
                        varmap,
                        lora,
                        i,
                        &format!("{la}.out_proj"),
                        "out_proj",
                        value_dim,
                        cfg.hidden_size,
                        &mut adapters,
                    )?,
                    conv1d_weight,
                    neg_exp_a_log,
                    dt_bias,
                    norm: RmsNorm::new(norm_w, cfg.rms_norm_eps),
                    num_k_heads: kh,
                    num_v_heads: vh,
                    head_k_dim: dk,
                    head_v_dim: dv,
                    key_dim,
                    value_dim,
                    conv_kernel,
                };
                Qwen35Mixer::Linear(gdn)
            } else {
                let sa = format!("{p}.self_attn");
                let q_out = if cfg.attn_output_gate {
                    2 * n_heads * hd
                } else {
                    n_heads * hd
                };
                let q_norm = weights
                    .get_opt(&format!("{sa}.q_norm.weight"))?
                    .map(|w| centered_rmsnorm(w, cfg.rms_norm_eps, dtype))
                    .transpose()?;
                let k_norm = weights
                    .get_opt(&format!("{sa}.k_norm.weight"))?
                    .map(|w| centered_rmsnorm(w, cfg.rms_norm_eps, dtype))
                    .transpose()?;
                let attn = Qwen35FullAttention {
                    q_proj: make_linear_q35(
                        weights,
                        varmap,
                        lora,
                        i,
                        &format!("{sa}.q_proj"),
                        "q_proj",
                        cfg.hidden_size,
                        q_out,
                        &mut adapters,
                    )?,
                    k_proj: make_linear_q35(
                        weights,
                        varmap,
                        lora,
                        i,
                        &format!("{sa}.k_proj"),
                        "k_proj",
                        cfg.hidden_size,
                        n_kv * hd,
                        &mut adapters,
                    )?,
                    v_proj: make_linear_q35(
                        weights,
                        varmap,
                        lora,
                        i,
                        &format!("{sa}.v_proj"),
                        "v_proj",
                        cfg.hidden_size,
                        n_kv * hd,
                        &mut adapters,
                    )?,
                    o_proj: make_linear_q35(
                        weights,
                        varmap,
                        lora,
                        i,
                        &format!("{sa}.o_proj"),
                        "o_proj",
                        n_heads * hd,
                        cfg.hidden_size,
                        &mut adapters,
                    )?,
                    q_norm,
                    k_norm,
                    num_heads: n_heads,
                    num_kv_heads: n_kv,
                    num_kv_groups: cfg.num_kv_groups(),
                    head_dim: hd,
                    rot_dim,
                    attn_output_gate: cfg.attn_output_gate,
                };
                Qwen35Mixer::Full(attn)
            };

            let mlp = if cfg.is_moe() {
                let num_experts = cfg.num_experts.unwrap_or(0);
                let top_k = cfg.num_experts_per_tok.unwrap_or(8);
                let ff = cfg.moe_intermediate_size.unwrap_or(cfg.intermediate_size);
                let sh_ff = cfg.effective_shared_expert_intermediate_size();
                let h = cfg.hidden_size;

                let gate = Linear::new(weights.get(&format!("{p}.mlp.gate.weight"))?, None);
                let shared_expert_gate = Linear::new(
                    weights.get(&format!("{p}.mlp.shared_expert_gate.weight"))?,
                    None,
                );

                let raw_gu = weights.get(&format!("{p}.mlp.experts.gate_up_proj"))?;
                let raw_dn = weights.get(&format!("{p}.mlp.experts.down_proj"))?;
                let (e_gu, gu1, gu2) = raw_gu.dims3()?;
                let (e_dn, dn1, dn2) = raw_dn.dims3()?;
                if e_gu != num_experts || e_dn != num_experts {
                    hanzo_ml::bail!(
                        "{p}.mlp.experts: expected {num_experts} experts, got gate_up={:?}, down={:?}",
                        raw_gu.dims(),
                        raw_dn.dims()
                    );
                }
                let experts_gate_up = if gu1 == 2 * ff && gu2 == h {
                    raw_gu
                } else if gu1 == h && gu2 == 2 * ff {
                    raw_gu.transpose(1, 2)?.contiguous()?
                } else {
                    hanzo_ml::bail!(
                        "{p}.mlp.experts.gate_up_proj: unexpected shape {:?}, expected [{num_experts}, {}, {h}] or [{num_experts}, {h}, {}]",
                        raw_gu.dims(),
                        2 * ff,
                        2 * ff
                    );
                };
                let experts_down = if dn1 == h && dn2 == ff {
                    raw_dn
                } else if dn1 == ff && dn2 == h {
                    raw_dn.transpose(1, 2)?.contiguous()?
                } else {
                    hanzo_ml::bail!(
                        "{p}.mlp.experts.down_proj: unexpected shape {:?}, expected [{num_experts}, {h}, {ff}] or [{num_experts}, {ff}, {h}]",
                        raw_dn.dims()
                    );
                };

                let shared_expert = Qwen35Mlp {
                    gate_proj: make_linear_q35(
                        weights,
                        varmap,
                        lora,
                        i,
                        &format!("{p}.mlp.shared_expert.gate_proj"),
                        "gate_proj",
                        h,
                        sh_ff,
                        &mut adapters,
                    )?,
                    up_proj: make_linear_q35(
                        weights,
                        varmap,
                        lora,
                        i,
                        &format!("{p}.mlp.shared_expert.up_proj"),
                        "up_proj",
                        h,
                        sh_ff,
                        &mut adapters,
                    )?,
                    down_proj: make_linear_q35(
                        weights,
                        varmap,
                        lora,
                        i,
                        &format!("{p}.mlp.shared_expert.down_proj"),
                        "down_proj",
                        sh_ff,
                        h,
                        &mut adapters,
                    )?,
                };
                Qwen35FeedForward::Moe(Qwen35Moe {
                    gate,
                    experts_gate_up,
                    experts_down,
                    shared_expert,
                    shared_expert_gate,
                    top_k,
                    moe_intermediate_size: ff,
                    norm_topk_prob: cfg.norm_topk_prob.unwrap_or(true),
                })
            } else {
                Qwen35FeedForward::Dense(Qwen35Mlp {
                    gate_proj: make_linear_q35(
                        weights,
                        varmap,
                        lora,
                        i,
                        &format!("{p}.mlp.gate_proj"),
                        "gate_proj",
                        cfg.hidden_size,
                        cfg.intermediate_size,
                        &mut adapters,
                    )?,
                    up_proj: make_linear_q35(
                        weights,
                        varmap,
                        lora,
                        i,
                        &format!("{p}.mlp.up_proj"),
                        "up_proj",
                        cfg.hidden_size,
                        cfg.intermediate_size,
                        &mut adapters,
                    )?,
                    down_proj: make_linear_q35(
                        weights,
                        varmap,
                        lora,
                        i,
                        &format!("{p}.mlp.down_proj"),
                        "down_proj",
                        cfg.intermediate_size,
                        cfg.hidden_size,
                        &mut adapters,
                    )?,
                })
            };
            let input_ln = centered_rmsnorm(
                weights.get(&format!("{p}.input_layernorm.weight"))?,
                cfg.rms_norm_eps,
                dtype,
            )?;
            let post_ln = centered_rmsnorm(
                weights.get(&format!("{p}.post_attention_layernorm.weight"))?,
                cfg.rms_norm_eps,
                dtype,
            )?;
            layers.push(Qwen35Layer {
                mixer,
                mlp,
                input_ln,
                post_ln,
            });
        }

        let norm = centered_rmsnorm(
            weights.get(&format!("{root_prefix}.norm.weight"))?,
            cfg.rms_norm_eps,
            dtype,
        )?;
        let lm_head_w = if weights.contains("lm_head.weight") {
            weights.get("lm_head.weight")?
        } else if weights.contains(&format!("{root_prefix}.lm_head.weight")) {
            weights.get(&format!("{root_prefix}.lm_head.weight"))?
        } else {
            embed_w
        };
        let lm_head = Linear::new(lm_head_w, None);

        Ok(Self {
            embed,
            layers,
            norm,
            lm_head,
            cos,
            sin,
            device,
            dtype,
            min_layer: lora.min_layer.unwrap_or(0),
            adapters,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn adapters(&self) -> &[LoraDelta] {
        &self.adapters
    }

    /// The layers split at the first trained one.
    pub(crate) fn stack(&self) -> Result<Stack<'_, Qwen35Layer>> {
        self.whole()?;
        Ok(Stack {
            embed: &self.embed,
            layers: &self.layers,
            first: self.min_layer,
            norm: &self.norm,
            head: &self.lm_head,
            cos: &self.cos,
            sin: &self.sin,
            device: &self.device,
        })
    }

    /// Frees the frozen layers; only the parts taken from [`Self::stack`] run afterwards.
    pub fn drop_frozen_layers(&mut self) {
        self.layers.clear();
    }

    fn whole(&self) -> Result<()> {
        if self.layers.is_empty() {
            hanzo_ml::bail!("the layers of this model were freed");
        }
        Ok(())
    }

    fn causal_mask(&self, l: usize) -> Result<Option<Tensor>> {
        if l <= 1 {
            return Ok(None);
        }
        let mut m = vec![0f32; l * l];
        for i in 0..l {
            for j in (i + 1)..l {
                m[i * l + j] = f32::NEG_INFINITY;
            }
        }
        let mask = Tensor::from_vec(m, (l, l), &self.device)?
            .reshape((1, 1, l, l))?
            .to_dtype(self.dtype)?;
        Ok(Some(mask))
    }

    fn hidden(&self, input_ids: &Tensor, base_only: bool) -> Result<Tensor> {
        self.whole()?;
        let (_b, l) = input_ids.dims2()?;
        let cos = self.cos.narrow(0, 0, l)?;
        let sin = self.sin.narrow(0, 0, l)?;
        let mask = self.causal_mask(l)?;
        let mut xs = self.embed.forward(input_ids)?;
        for (idx, layer) in self.layers.iter().enumerate() {
            if !base_only && self.min_layer > 0 && idx == self.min_layer {
                xs = xs.detach();
            }
            xs = layer.forward(
                &xs,
                &cos,
                &sin,
                mask.as_ref(),
                base_only || idx < self.min_layer,
            )?;
        }
        self.norm.forward_diff(&xs)
    }

    pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let hs = self.hidden(input_ids, false)?;
        self.lm_head.forward(&hs)
    }

    pub fn forward_base(&self, input_ids: &Tensor) -> Result<Tensor> {
        let hs = self.hidden(input_ids, true)?;
        Ok(self.lm_head.forward(&hs)?.detach())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::HashMap;
    use std::fs;

    use hanzo_ml::{DType, Device, Tensor};

    use crate::client::create_lora_training_client_from_engine;
    use crate::config::{ModelConfig, RopeParameters};
    use crate::device::{TrainDType, TrainDevice};
    use crate::distill::{run_logit_kl_with_clients, DistillConfig, DistillMode};
    use crate::loader::BaseModel;
    use crate::model::Weights;
    use crate::qat::{QatConfig, QatMode};
    use crate::types::LoraConfig;

    #[test]
    fn qwen3_5_hybrid_gdn_and_full_attn_ste_ternary_qat_recovers_kl() {
        let dev = Device::Cpu;
        let dtype = DType::F32;
        let cfg = ModelConfig {
            model_type: Some("qwen3_5".into()),
            vocab_size: 32,
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: Some(8),
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            max_position_embeddings: 64,
            tie_word_embeddings: true,
            layer_types: vec!["linear_attention".into(), "full_attention".into()],
            full_attention_interval: Some(2),
            attn_output_gate: true,
            partial_rotary_factor: Some(0.5),
            rope_parameters: Some(RopeParameters {
                rope_theta: Some(1_000_000.0),
                partial_rotary_factor: Some(0.5),
            }),
            linear_conv_kernel_dim: Some(4),
            linear_key_head_dim: Some(8),
            linear_num_key_heads: Some(2),
            linear_num_value_heads: Some(4),
            linear_value_head_dim: Some(8),
            num_experts: None,
            num_experts_per_tok: None,
            moe_intermediate_size: None,
            shared_expert_intermediate_size: None,
            norm_topk_prob: None,
        };

        let mut m: HashMap<String, Tensor> = HashMap::new();
        let root = "model.language_model";
        m.insert(
            format!("{root}.embed_tokens.weight"),
            Tensor::randn(0f32, 0.5f32, (32, 32), &dev).unwrap(),
        );
        m.insert(
            format!("{root}.norm.weight"),
            Tensor::zeros((32,), dtype, &dev).unwrap(),
        );

        let put = |map: &mut HashMap<String, Tensor>, name: String, out: usize, inp: usize| {
            map.insert(
                name,
                Tensor::randn(0f32, 0.15f32, (out, inp), &dev).unwrap(),
            );
        };

        // Layer 0: GDN linear_attention (kh=2, vh=4, dk=8, dv=8 => key_dim=16, val_dim=32)
        let l0 = format!("{root}.layers.0");
        m.insert(
            format!("{l0}.input_layernorm.weight"),
            Tensor::zeros((32,), dtype, &dev).unwrap(),
        );
        m.insert(
            format!("{l0}.post_attention_layernorm.weight"),
            Tensor::zeros((32,), dtype, &dev).unwrap(),
        );
        put(&mut m, format!("{l0}.linear_attn.in_proj_qkv.weight"), 64, 32);
        put(&mut m, format!("{l0}.linear_attn.in_proj_z.weight"), 32, 32);
        put(&mut m, format!("{l0}.linear_attn.in_proj_b.weight"), 4, 32);
        put(&mut m, format!("{l0}.linear_attn.in_proj_a.weight"), 4, 32);
        put(&mut m, format!("{l0}.linear_attn.out_proj.weight"), 32, 32);
        m.insert(
            format!("{l0}.linear_attn.conv1d.weight"),
            Tensor::randn(0f32, 0.1f32, (64, 1, 4), &dev).unwrap(),
        );
        m.insert(
            format!("{l0}.linear_attn.A_log"),
            Tensor::zeros((4,), dtype, &dev).unwrap(),
        );
        m.insert(
            format!("{l0}.linear_attn.dt_bias"),
            Tensor::zeros((4,), dtype, &dev).unwrap(),
        );
        m.insert(
            format!("{l0}.linear_attn.norm.weight"),
            Tensor::ones((8,), dtype, &dev).unwrap(),
        );
        put(&mut m, format!("{l0}.mlp.gate_proj.weight"), 64, 32);
        put(&mut m, format!("{l0}.mlp.up_proj.weight"), 64, 32);
        put(&mut m, format!("{l0}.mlp.down_proj.weight"), 32, 64);

        // Layer 1: Gated full_attention (n_heads=4, n_kv=2, hd=8 => q_out=64, kv_out=16)
        let l1 = format!("{root}.layers.1");
        m.insert(
            format!("{l1}.input_layernorm.weight"),
            Tensor::zeros((32,), dtype, &dev).unwrap(),
        );
        m.insert(
            format!("{l1}.post_attention_layernorm.weight"),
            Tensor::zeros((32,), dtype, &dev).unwrap(),
        );
        put(&mut m, format!("{l1}.self_attn.q_proj.weight"), 64, 32);
        put(&mut m, format!("{l1}.self_attn.k_proj.weight"), 16, 32);
        put(&mut m, format!("{l1}.self_attn.v_proj.weight"), 16, 32);
        put(&mut m, format!("{l1}.self_attn.o_proj.weight"), 32, 32);
        m.insert(
            format!("{l1}.self_attn.q_norm.weight"),
            Tensor::zeros((8,), dtype, &dev).unwrap(),
        );
        m.insert(
            format!("{l1}.self_attn.k_norm.weight"),
            Tensor::zeros((8,), dtype, &dev).unwrap(),
        );
        put(&mut m, format!("{l1}.mlp.gate_proj.weight"), 64, 32);
        put(&mut m, format!("{l1}.mlp.up_proj.weight"), 64, 32);
        put(&mut m, format!("{l1}.mlp.down_proj.weight"), 32, 64);

        let tok_json = r#"{
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
            "decoder": null,
            "model": {"type": "WordLevel", "vocab": {"<unk>":0,"<bos>":1,"<eos>":2,"a":3,"b":4,"c":5,"d":6,"e":7}, "unk_token": "<unk>"}
        }"#;
        let base = BaseModel {
            config: cfg,
            tokenizer: tok_json.parse().unwrap(),
            weights: Weights::new(m, dtype, dev.clone()),
            bos_token_id: Some(1),
            eos_token_id: Some(2),
        };
        // FFN-only Ternary PTQ1_0 QAT (exact Zen 6 Nano FFN-ternary + Q8_0-protected recipe!)
        let lora = LoraConfig {
            rank: 8,
            alpha: 16.0,
            target_modules: vec!["gate_proj".into(), "up_proj".into(), "down_proj".into()],
            qat: QatConfig {
                mode: QatMode::TernaryPtq1,
                group_size: 32,
                max_rel_frob: Some(0.30),
                adapted_only: true,
            },
            min_layer: None,
        };
        let student =
            create_lora_training_client_from_engine(base, lora.clone(), dev, dtype).unwrap();
        // 3 FFN projections × 2 layers = 6 modules × 2 factors = 12 LoRA vars.
        assert_eq!(student.num_trainable_params(), 2 * (8 * 32 + 64 * 8 + 8 * 32 + 64 * 8 + 8 * 64 + 32 * 8));

        let dir = tempfile::tempdir().unwrap();
        let ds_path = dir.path().join("qat_q35.jsonl");
        fs::write(
            &ds_path,
            "{\"prompt\": \"a b\", \"completion\": \"c d e\"}\n\
             {\"prompt\": \"a c\", \"completion\": \"d e b\"}\n",
        )
        .unwrap();

        let dcfg = DistillConfig {
            teacher: "in-memory".into(),
            student: "in-memory".into(),
            prompts: ds_path.clone(),
            mode: DistillMode::LogitKl,
            max_tokens: 16,
            temperature: 0.0,
            kl_beta: 1.0,
            ce_weight: 0.0,
            kl_temperature: 1.5,
            lora,
            lr: 2e-2,
            steps: 25,
            batch_size: 2,
            out: dir.path().join("out"),
            round_group: None,
            held: None,
            score_every: 0,
            export_delta: Some(dir.path().join("out/delta_f32.safetensors")),
            seed: 13,
            sample_prompt: None,
            device: TrainDevice::Cpu,
            dtype: TrainDType::F32,
        };
        let report = run_logit_kl_with_clients(student, None, &ds_path, &dcfg).unwrap();
        let init = report.sft.initial_loss.unwrap();
        assert!(
            init > 1e-4,
            "FFN ternary quantization on Qwen3.5 should induce non-zero initial KL, got {init}"
        );
        assert!(
            report.sft.final_loss < init * 0.5,
            "Qwen3.5 pure-Rust STE ternary QAT should recover KL divergence vs FP32 teacher: init={init}, final={}",
            report.sft.final_loss
        );
        assert!(dir.path().join("out/delta_f32.safetensors").exists());
    }

    /// A two-layer mixture-of-experts model with random weights: one linear, one full attention.
    pub(crate) fn moe_base() -> BaseModel {
        let dev = Device::Cpu;
        let dtype = DType::F32;
        let cfg = ModelConfig {
            model_type: Some("qwen3_5_moe".into()),
            vocab_size: 32,
            hidden_size: 32,
            intermediate_size: 0,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: Some(8),
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            max_position_embeddings: 64,
            tie_word_embeddings: false,
            layer_types: vec!["linear_attention".into(), "full_attention".into()],
            full_attention_interval: Some(2),
            attn_output_gate: true,
            partial_rotary_factor: Some(0.5),
            rope_parameters: Some(RopeParameters {
                rope_theta: Some(1_000_000.0),
                partial_rotary_factor: Some(0.5),
            }),
            linear_conv_kernel_dim: Some(4),
            linear_key_head_dim: Some(8),
            linear_num_key_heads: Some(2),
            linear_num_value_heads: Some(4),
            linear_value_head_dim: Some(8),
            num_experts: Some(4),
            num_experts_per_tok: Some(2),
            moe_intermediate_size: Some(16),
            shared_expert_intermediate_size: Some(16),
            norm_topk_prob: Some(true),
        };

        let mut m: HashMap<String, Tensor> = HashMap::new();
        let root = "model.language_model";
        m.insert(
            format!("{root}.embed_tokens.weight"),
            Tensor::randn(0f32, 0.5f32, (32, 32), &dev).unwrap(),
        );
        m.insert(
            "lm_head.weight".into(),
            Tensor::randn(0f32, 0.5f32, (32, 32), &dev).unwrap(),
        );
        m.insert(
            format!("{root}.norm.weight"),
            Tensor::zeros((32,), dtype, &dev).unwrap(),
        );

        let put = |map: &mut HashMap<String, Tensor>, name: String, out: usize, inp: usize| {
            map.insert(
                name,
                Tensor::randn(0f32, 0.15f32, (out, inp), &dev).unwrap(),
            );
        };

        // Layer 0: GDN linear_attention + MoE
        let l0 = format!("{root}.layers.0");
        m.insert(
            format!("{l0}.input_layernorm.weight"),
            Tensor::zeros((32,), dtype, &dev).unwrap(),
        );
        m.insert(
            format!("{l0}.post_attention_layernorm.weight"),
            Tensor::zeros((32,), dtype, &dev).unwrap(),
        );
        put(&mut m, format!("{l0}.linear_attn.in_proj_qkv.weight"), 64, 32);
        put(&mut m, format!("{l0}.linear_attn.in_proj_z.weight"), 32, 32);
        put(&mut m, format!("{l0}.linear_attn.in_proj_b.weight"), 4, 32);
        put(&mut m, format!("{l0}.linear_attn.in_proj_a.weight"), 4, 32);
        put(&mut m, format!("{l0}.linear_attn.out_proj.weight"), 32, 32);
        m.insert(
            format!("{l0}.linear_attn.conv1d.weight"),
            Tensor::randn(0f32, 0.1f32, (64, 1, 4), &dev).unwrap(),
        );
        m.insert(
            format!("{l0}.linear_attn.A_log"),
            Tensor::zeros((4,), dtype, &dev).unwrap(),
        );
        m.insert(
            format!("{l0}.linear_attn.dt_bias"),
            Tensor::zeros((4,), dtype, &dev).unwrap(),
        );
        m.insert(
            format!("{l0}.linear_attn.norm.weight"),
            Tensor::ones((8,), dtype, &dev).unwrap(),
        );

        // Layer 1: Gated full_attention + MoE
        let l1 = format!("{root}.layers.1");
        m.insert(
            format!("{l1}.input_layernorm.weight"),
            Tensor::zeros((32,), dtype, &dev).unwrap(),
        );
        m.insert(
            format!("{l1}.post_attention_layernorm.weight"),
            Tensor::zeros((32,), dtype, &dev).unwrap(),
        );
        put(&mut m, format!("{l1}.self_attn.q_proj.weight"), 64, 32);
        put(&mut m, format!("{l1}.self_attn.k_proj.weight"), 16, 32);
        put(&mut m, format!("{l1}.self_attn.v_proj.weight"), 16, 32);
        put(&mut m, format!("{l1}.self_attn.o_proj.weight"), 32, 32);
        m.insert(
            format!("{l1}.self_attn.q_norm.weight"),
            Tensor::zeros((8,), dtype, &dev).unwrap(),
        );
        m.insert(
            format!("{l1}.self_attn.k_norm.weight"),
            Tensor::zeros((8,), dtype, &dev).unwrap(),
        );

        // Populate MoE tensors for both layers (Layer 0 canonical layout, Layer 1 transposed layout)
        for (idx, lp) in [&l0, &l1].iter().enumerate() {
            put(&mut m, format!("{lp}.mlp.gate.weight"), 4, 32);
            put(&mut m, format!("{lp}.mlp.shared_expert_gate.weight"), 1, 32);
            if idx == 0 {
                m.insert(
                    format!("{lp}.mlp.experts.gate_up_proj"),
                    Tensor::randn(0f32, 0.1f32, (4, 32, 32), &dev).unwrap(),
                );
                m.insert(
                    format!("{lp}.mlp.experts.down_proj"),
                    Tensor::randn(0f32, 0.1f32, (4, 32, 16), &dev).unwrap(),
                );
            } else {
                // Transposed [E, H, 2*ff] / [E, ff, H] layout
                m.insert(
                    format!("{lp}.mlp.experts.gate_up_proj"),
                    Tensor::randn(0f32, 0.1f32, (4, 32, 32), &dev).unwrap(),
                );
                m.insert(
                    format!("{lp}.mlp.experts.down_proj"),
                    Tensor::randn(0f32, 0.1f32, (4, 16, 32), &dev).unwrap(),
                );
            }
            put(&mut m, format!("{lp}.mlp.shared_expert.gate_proj.weight"), 16, 32);
            put(&mut m, format!("{lp}.mlp.shared_expert.up_proj.weight"), 16, 32);
            put(&mut m, format!("{lp}.mlp.shared_expert.down_proj.weight"), 32, 16);
        }

        let tok_json = r#"{
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
            "decoder": null,
            "model": {"type": "WordLevel", "vocab": {"<unk>":0,"<bos>":1,"<eos>":2,"a":3,"b":4,"c":5,"d":6,"e":7}, "unk_token": "<unk>"}
        }"#;
        BaseModel {
            config: cfg,
            tokenizer: tok_json.parse().unwrap(),
            weights: Weights::new(m, dtype, dev.clone()),
            bos_token_id: Some(1),
            eos_token_id: Some(2),
        }
    }

    #[test]
    fn qwen3_5_moe_shared_expert_and_attn_lora_distills_cleanly() {
        let base = moe_base();
        let dev = Device::Cpu;
        let dtype = DType::F32;
        let lora = LoraConfig {
            rank: 4,
            alpha: 8.0,
            target_modules: vec![
                "q_proj".into(),
                "o_proj".into(),
                "out_proj".into(),
                "gate_proj".into(),
                "up_proj".into(),
                "down_proj".into(),
            ],
            qat: QatConfig::default(),
            min_layer: None,
        };
        let student =
            create_lora_training_client_from_engine(base, lora.clone(), dev, dtype).unwrap();
        // L0: out_proj + 3 shared_expert = 4 modules; L1: q_proj + o_proj + 3 shared_expert = 5 modules.
        assert_eq!(student.num_trainable_params(),
            (4 * 32 + 32 * 4) // L0 out_proj
            + (4 * 32 + 64 * 4) + (4 * 32 + 32 * 4) // L1 q_proj + o_proj
            + 2 * ((4 * 32 + 16 * 4) + (4 * 32 + 16 * 4) + (4 * 16 + 32 * 4)) // 2x shared_expert
        );

        let dir = tempfile::tempdir().unwrap();
        let ds_path = dir.path().join("moe_q35.jsonl");
        fs::write(
            &ds_path,
            "{\"prompt\": \"a b\", \"completion\": \"c d e\"}\n\
             {\"prompt\": \"a c\", \"completion\": \"d e b\"}\n",
        )
        .unwrap();

        let delta_path = dir.path().join("out/moe_delta_f32.safetensors");
        let dcfg = DistillConfig {
            teacher: "in-memory".into(),
            student: "in-memory".into(),
            prompts: ds_path.clone(),
            mode: DistillMode::LogitKl,
            max_tokens: 16,
            temperature: 0.0,
            kl_beta: 0.2,
            ce_weight: 1.0,
            kl_temperature: 1.0,
            lora,
            lr: 3e-2,
            steps: 20,
            batch_size: 2,
            out: dir.path().join("out"),
            round_group: None,
            held: None,
            score_every: 0,
            export_delta: Some(delta_path.clone()),
            seed: 7,
            sample_prompt: None,
            device: TrainDevice::Cpu,
            dtype: TrainDType::F32,
        };
        let report = run_logit_kl_with_clients(student, None, &ds_path, &dcfg).unwrap();
        let init = report.sft.initial_loss.unwrap();
        assert!(
            report.sft.final_loss < init * 0.5,
            "Qwen3.5 MoE CE+KL LoRA should converge cleanly: init={init}, final={}",
            report.sft.final_loss
        );
        assert!(delta_path.exists());
        let exported = hanzo_ml::safetensors::load(&delta_path, &Device::Cpu).unwrap();
        assert!(
            exported.contains_key("model.language_model.layers.0.mlp.shared_expert.gate_proj.weight"),
            "exported delta must carry shared_expert key compatible with hanzo-packager fuse-delta"
        );
        assert!(
            exported.contains_key("model.language_model.layers.0.linear_attn.out_proj.weight"),
            "exported delta must carry linear_attn.out_proj key"
        );

        // Verify min_layer=Some(1) freezes Layer 0 and only adapts Layer 1.
        let mut lora_top = LoraConfig {
            rank: 4,
            alpha: 8.0,
            target_modules: vec![
                "q_proj".into(),
                "o_proj".into(),
                "out_proj".into(),
                "gate_proj".into(),
                "up_proj".into(),
                "down_proj".into(),
            ],
            qat: QatConfig::default(),
            min_layer: Some(1),
        };
        assert!(!lora_top.adapts_layer(0, "out_proj"));
        assert!(lora_top.adapts_layer(1, "q_proj"));
        lora_top.min_layer = Some(0);
        assert!(lora_top.adapts_layer(0, "out_proj"));
    }
}
