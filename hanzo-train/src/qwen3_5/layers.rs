//! Qwen3.5 decoder layer blocks: gated full attention (with partial 1D/3D M-RoPE),
//! Gated DeltaNet linear attention, dense SwiGLU MLP, and sparse+shared MoE.

use std::collections::BTreeMap;

use hanzo_ml::{DType, IndexOp, Module, Result, Tensor, D};
use hanzo_nn::{Linear, RmsNorm};

use crate::lora::LoraLinear;
use crate::suffix::Block;
use crate::vision_train::apply_partial_rope_3d;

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
pub(super) fn centered_rmsnorm(w: Tensor, eps: f64, dtype: DType) -> Result<RmsNorm> {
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

#[derive(Clone)]
pub(super) struct Qwen35FullAttention {
    pub(super) q_proj: LoraLinear,
    pub(super) k_proj: LoraLinear,
    pub(super) v_proj: LoraLinear,
    pub(super) o_proj: LoraLinear,
    pub(super) q_norm: Option<RmsNorm>,
    pub(super) k_norm: Option<RmsNorm>,
    pub(super) num_heads: usize,
    pub(super) num_kv_heads: usize,
    pub(super) num_kv_groups: usize,
    pub(super) head_dim: usize,
    pub(super) rot_dim: usize,
    pub(super) attn_output_gate: bool,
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

        let q = apply_partial_rope_3d(&q, cos, sin, self.rot_dim)?;
        let k = apply_partial_rope_3d(&k, cos, sin, self.rot_dim)?;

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
pub(super) struct Qwen35GatedDeltaNet {
    pub(super) in_proj_qkv: LoraLinear,
    pub(super) in_proj_z: LoraLinear,
    pub(super) in_proj_b: LoraLinear,
    pub(super) in_proj_a: LoraLinear,
    pub(super) out_proj: LoraLinear,
    pub(super) conv1d_weight: Tensor,
    pub(super) neg_exp_a_log: Tensor, // (num_v_heads,) f32 = -exp(A_log)
    pub(super) dt_bias: Tensor,       // (num_v_heads,) f32
    pub(super) norm: RmsNorm,         // unshifted linear_attn.norm (head_v_dim,) f32
    pub(super) num_k_heads: usize,
    pub(super) num_v_heads: usize,
    pub(super) head_k_dim: usize,
    pub(super) head_v_dim: usize,
    pub(super) key_dim: usize,
    pub(super) value_dim: usize,
    pub(super) conv_kernel: usize,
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
        let q = conv_out.narrow(D::Minus1, 0, self.key_dim)?.reshape((
            b,
            l,
            self.num_k_heads,
            self.head_k_dim,
        ))?;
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

        let y = crate::gdn::recurrence(&q, &k, &v, &g, &beta)?; // (b, l, vh, dv) f32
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
pub(super) enum Qwen35Mixer {
    Full(Qwen35FullAttention),
    Linear(Qwen35GatedDeltaNet),
}

#[derive(Clone)]
pub(super) struct Qwen35Mlp {
    pub(super) gate_proj: LoraLinear,
    pub(super) up_proj: LoraLinear,
    pub(super) down_proj: LoraLinear,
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
pub(super) struct Qwen35Moe {
    pub(super) gate: Linear,
    pub(super) experts_gate_up: Tensor,
    pub(super) experts_down: Tensor,
    pub(super) shared_expert: Qwen35Mlp,
    pub(super) shared_expert_gate: Linear,
    pub(super) top_k: usize,
    pub(super) moe_intermediate_size: usize,
    pub(super) norm_topk_prob: bool,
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
pub(super) enum Qwen35FeedForward {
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
    pub(super) mixer: Qwen35Mixer,
    pub(super) mlp: Qwen35FeedForward,
    pub(super) input_ln: RmsNorm,
    pub(super) post_ln: RmsNorm,
}

impl Qwen35Layer {
    pub(super) fn forward(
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
            Qwen35Mixer::Full(m) => {
                vec![&mut m.q_proj, &mut m.k_proj, &mut m.v_proj, &mut m.o_proj]
            }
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
