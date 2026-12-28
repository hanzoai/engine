//! Fused `RMSNorm (+ residual) -> NVFP4 activation quantization -> shared pre-quantized GEMM`
//! dispatch for Zen 6 / Zen 7 dense attention (`Q/K/V`), GDN (`in_proj_qkv`/`z`/`a`/`b`), and
//! MLP (`gate`/`up`) projections.
//!
//! On Blackwell (`sm_120a`/`sm_121a`), skips the intermediate BF16/FP16 RMSNorm HBM round-trip
//! and shares one NVFP4 activation quantization across sibling projections that share a norm and
//! identical calibrated `input_scale`. Fails closed (`Ok(None)`) whenever any guard is unmet.

use hanzo_ml::{DType, Result, Tensor};
use hanzo_quant::{
    quantize_activations_nvfp4_with_global, rms_norm_quantize_nvfp4,
    rms_norm_quantize_nvfp4_with_norm, swiglu_quantize_nvfp4, PreQuantizedNvfp4Input, QuantMethod,
};

use crate::layers::{GemmaRmsNorm, QRmsNorm, RmsNorm};

const NVFP4_K_GRANULE: usize = 64;

/// Effective RMSNorm weight and epsilon for fused `RMSNorm (+ residual) -> NVFP4` quantization.
///
/// `weight` MUST already hold the effective multiplicative scale (`w` for standard/pre-folded
/// norms, or `1.0 + w_raw` for Gemma norms), matching [`rms_norm_quantize_nvfp4`]'s exact
/// `RN_dtype((x / rms(x)) * weight)` formula.
#[derive(Clone, Copy)]
pub(crate) struct NormSpec<'a> {
    pub(crate) weight: &'a Tensor,
    pub(crate) eps: f32,
}

impl<'a> NormSpec<'a> {
    /// Extract the pre-folded effective weight from [`GemmaRmsNorm`] (`1.0 + w` when loaded with
    /// `add_unit_offset = true`, or raw `w` for pre-folded MLX checkpoints).
    pub(crate) fn from_gemma(norm: &'a GemmaRmsNorm) -> Self {
        Self {
            weight: norm.weight(),
            eps: norm.eps() as f32,
        }
    }

    pub(crate) fn from_qrms(norm: &'a QRmsNorm) -> Self {
        Self {
            weight: norm.weight(),
            eps: norm.eps() as f32,
        }
    }

    #[allow(dead_code)]
    pub(crate) fn from_rms(norm: &'a RmsNorm) -> Self {
        Self {
            weight: norm.weight(),
            eps: norm.eps() as f32,
        }
    }
}

/// Return the shared positive finite `input_scale` iff every projection in `projs` is a
/// compatible dense NVFP4 layer with bit-identical `input_scale` for `(act_dtype, k)`.
pub(crate) fn shared_nvfp4_input_scale(
    projs: &[&dyn QuantMethod],
    act_dtype: DType,
    k: usize,
    require_native: bool,
) -> Option<f32> {
    if projs.is_empty()
        || !matches!(act_dtype, DType::BF16 | DType::F16)
        || k == 0
        || k % NVFP4_K_GRANULE != 0
    {
        return None;
    }
    let scale = projs[0].nvfp4_input_scale()?;
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let bits = scale.to_bits();
    for proj in projs {
        if proj.nvfp4_input_scale()?.to_bits() != bits {
            return None;
        }
        let ok = if require_native {
            proj.supports_nvfp4_prequant(act_dtype, k)
        } else {
            proj.can_nvfp4_prequant(act_dtype, k)
        };
        if !ok {
            return None;
        }
    }
    Some(scale)
}

fn flatten_last_dim(x: &Tensor) -> Result<Option<(usize, usize, Vec<usize>)>> {
    let dims = x.dims();
    if dims.len() < 2 {
        return Ok(None);
    }
    let k = *dims.last().unwrap();
    let leading = dims[..dims.len() - 1].to_vec();
    let m: usize = leading.iter().product();
    if m == 0 || k == 0 {
        return Ok(None);
    }
    Ok(Some((m, k, leading)))
}

fn reshape_with_leading(t: Tensor, leading: &[usize]) -> Result<Tensor> {
    let n = t.dim(1)?;
    let mut out_dims = Vec::with_capacity(leading.len() + 1);
    out_dims.extend_from_slice(leading);
    out_dims.push(n);
    t.reshape(out_dims)
}

fn run_prequant_projs(
    pre: &PreQuantizedNvfp4Input,
    projs: &[&dyn QuantMethod],
    leading: &[usize],
) -> Result<Vec<Tensor>> {
    let mut outs = Vec::with_capacity(projs.len());
    for proj in projs {
        let y = proj.forward_prequantized(pre)?;
        outs.push(reshape_with_leading(y, leading)?);
    }
    Ok(outs)
}

fn validate_fused_rms_norm_inputs(
    x: &Tensor,
    residual: Option<&Tensor>,
    norm: NormSpec<'_>,
    projs: &[&dyn QuantMethod],
    require_native: bool,
) -> Result<Option<(usize, usize, Vec<usize>, f32)>> {
    if x.track_op() || residual.is_some_and(Tensor::track_op) {
        return Ok(None);
    }
    let Some((m, k, leading)) = flatten_last_dim(x)? else {
        return Ok(None);
    };
    let dtype = x.dtype();
    let Some(scale) = shared_nvfp4_input_scale(projs, dtype, k, require_native) else {
        return Ok(None);
    };
    if !norm.eps.is_finite()
        || norm.eps < 0.0
        || norm.weight.dims() != [k]
        || norm.weight.dtype() != dtype
        || !norm.weight.device().same_device(x.device())
    {
        return Ok(None);
    }
    if let Some(res) = residual {
        if res.dims() != x.dims() || res.dtype() != dtype || !res.device().same_device(x.device()) {
            return Ok(None);
        }
    }
    Ok(Some((m, k, leading, scale)))
}

pub(crate) fn try_fused_rms_norm_project_with_policy(
    x: &Tensor,
    residual: Option<&Tensor>,
    norm: NormSpec<'_>,
    projs: &[&dyn QuantMethod],
    require_native: bool,
) -> Result<Option<(Option<Tensor>, Vec<Tensor>)>> {
    let Some((m, k, leading, scale)) =
        validate_fused_rms_norm_inputs(x, residual, norm, projs, require_native)?
    else {
        return Ok(None);
    };
    let x_2d = x.contiguous()?.reshape((m, k))?;
    let res_2d = match residual {
        Some(res) => Some(res.contiguous()?.reshape((m, k))?),
        None => None,
    };
    let pre = rms_norm_quantize_nvfp4(&x_2d, res_2d.as_ref(), norm.weight, norm.eps, scale)?;
    let outs = run_prequant_projs(&pre, projs, &leading)?;
    let residual_out = match pre.into_residual_out() {
        Some(r) => Some(r.reshape(x.dims())?),
        None => None,
    };
    Ok(Some((residual_out, outs)))
}

pub(crate) fn try_fused_rms_norm_project_with_norm_and_policy(
    x: &Tensor,
    residual: Option<&Tensor>,
    norm: NormSpec<'_>,
    projs: &[&dyn QuantMethod],
    require_native: bool,
) -> Result<Option<(Option<Tensor>, Tensor, Vec<Tensor>)>> {
    let Some((m, k, leading, scale)) =
        validate_fused_rms_norm_inputs(x, residual, norm, projs, require_native)?
    else {
        return Ok(None);
    };
    let x_2d = x.contiguous()?.reshape((m, k))?;
    let res_2d = match residual {
        Some(res) => Some(res.contiguous()?.reshape((m, k))?),
        None => None,
    };
    let (res_out_2d, normed_2d, pre) =
        rms_norm_quantize_nvfp4_with_norm(&x_2d, res_2d.as_ref(), norm.weight, norm.eps, scale)?;
    let outs = run_prequant_projs(&pre, projs, &leading)?;
    let residual_out = match res_out_2d {
        Some(r) => Some(r.reshape(x.dims())?),
        None => None,
    };
    let normed = normed_2d.reshape(x.dims())?;
    Ok(Some((residual_out, normed, outs)))
}

pub(crate) fn try_shared_nvfp4_project_with_policy(
    x: &Tensor,
    projs: &[&dyn QuantMethod],
    require_native: bool,
) -> Result<Option<Vec<Tensor>>> {
    if projs.len() < 2 || x.track_op() {
        return Ok(None);
    }
    let Some((m, k, leading)) = flatten_last_dim(x)? else {
        return Ok(None);
    };
    let Some(scale) = shared_nvfp4_input_scale(projs, x.dtype(), k, require_native) else {
        return Ok(None);
    };
    let x_2d = x.contiguous()?.reshape((m, k))?;
    let pre =
        quantize_activations_nvfp4_with_global(&x_2d, scale, projs[0].nvfp4_activation_global())?;
    Ok(Some(run_prequant_projs(&pre, projs, &leading)?))
}

/// Fused `RMSNorm (+ optional residual) -> NVFP4 -> N sibling projections` on SM12x.
///
/// Works for both single merged projections (eliminates the BF16 RMSNorm HBM round-trip) and
/// sibling projections sharing identical `input_scale`. When `residual` is `Some`, `x` should be
/// an owned temporary (e.g. `attn_out`) as the CUDA kernel updates `x += residual` in place.
#[allow(dead_code)]
pub(crate) fn try_fused_rms_norm_project(
    x: &Tensor,
    residual: Option<&Tensor>,
    norm: NormSpec<'_>,
    projs: &[&dyn QuantMethod],
) -> Result<Option<(Option<Tensor>, Vec<Tensor>)>> {
    try_fused_rms_norm_project_with_policy(x, residual, norm, projs, true)
}

pub(crate) fn try_fused_rms_norm_qkv_with_policy(
    x: &Tensor,
    norm: NormSpec<'_>,
    q: &dyn QuantMethod,
    k: &dyn QuantMethod,
    v: &dyn QuantMethod,
    require_native: bool,
) -> Result<Option<(Tensor, Tensor, Tensor)>> {
    let Some((_, mut outs)) =
        try_fused_rms_norm_project_with_policy(x, None, norm, &[q, k, v], require_native)?
    else {
        return Ok(None);
    };
    let v_out = outs.pop().unwrap();
    let k_out = outs.pop().unwrap();
    let q_out = outs.pop().unwrap();
    Ok(Some((q_out, k_out, v_out)))
}

pub(crate) fn try_fused_rms_norm_qkv(
    x: &Tensor,
    norm: NormSpec<'_>,
    q: &dyn QuantMethod,
    k: &dyn QuantMethod,
    v: &dyn QuantMethod,
) -> Result<Option<(Tensor, Tensor, Tensor)>> {
    try_fused_rms_norm_qkv_with_policy(x, norm, q, k, v, true)
}

pub(crate) fn try_fused_rms_norm_pair_with_policy(
    x: &Tensor,
    residual: Option<&Tensor>,
    norm: NormSpec<'_>,
    a: &dyn QuantMethod,
    b: &dyn QuantMethod,
    require_native: bool,
) -> Result<Option<(Option<Tensor>, Tensor, Tensor)>> {
    let Some((res_out, mut outs)) =
        try_fused_rms_norm_project_with_policy(x, residual, norm, &[a, b], require_native)?
    else {
        return Ok(None);
    };
    let b_out = outs.pop().unwrap();
    let a_out = outs.pop().unwrap();
    Ok(Some((res_out, a_out, b_out)))
}

pub(crate) fn try_fused_rms_norm_pair(
    x: &Tensor,
    residual: Option<&Tensor>,
    norm: NormSpec<'_>,
    a: &dyn QuantMethod,
    b: &dyn QuantMethod,
) -> Result<Option<(Option<Tensor>, Tensor, Tensor)>> {
    try_fused_rms_norm_pair_with_policy(x, residual, norm, a, b, true)
}

pub(crate) fn try_fused_rms_norm_pair_with_norm_and_policy(
    x: &Tensor,
    residual: Option<&Tensor>,
    norm: NormSpec<'_>,
    a: &dyn QuantMethod,
    b: &dyn QuantMethod,
    require_native: bool,
) -> Result<Option<(Option<Tensor>, Tensor, Tensor, Tensor)>> {
    let Some((res_out, normed, mut outs)) = try_fused_rms_norm_project_with_norm_and_policy(
        x,
        residual,
        norm,
        &[a, b],
        require_native,
    )?
    else {
        return Ok(None);
    };
    let b_out = outs.pop().unwrap();
    let a_out = outs.pop().unwrap();
    Ok(Some((res_out, normed, a_out, b_out)))
}

/// Fused `RMSNorm (+ residual) -> (normed, NVFP4) -> (a_out, b_out)` on SM12x.
///
/// Produces BOTH the exact `RN_dtype` `normed` activation (for MoE router + routed experts) AND
/// two pre-quantized NVFP4 projections (e.g. `shared_gate_proj`, `shared_up_proj`) in ONE fused
/// RMSNorm launch + 2 pre-quantized GEMMs.
#[allow(dead_code)]
pub(crate) fn try_fused_rms_norm_pair_with_norm(
    x: &Tensor,
    residual: Option<&Tensor>,
    norm: NormSpec<'_>,
    a: &dyn QuantMethod,
    b: &dyn QuantMethod,
) -> Result<Option<(Option<Tensor>, Tensor, Tensor, Tensor)>> {
    try_fused_rms_norm_pair_with_norm_and_policy(x, residual, norm, a, b, true)
}

pub(crate) fn try_fused_rms_norm_single_with_policy(
    x: &Tensor,
    residual: Option<&Tensor>,
    norm: NormSpec<'_>,
    proj: &dyn QuantMethod,
    require_native: bool,
) -> Result<Option<(Option<Tensor>, Tensor)>> {
    let Some((res_out, mut outs)) =
        try_fused_rms_norm_project_with_policy(x, residual, norm, &[proj], require_native)?
    else {
        return Ok(None);
    };
    let out = outs.pop().unwrap();
    Ok(Some((res_out, out)))
}

/// Fused `RMSNorm (+ optional residual) -> NVFP4 -> single projection` on SM12x.
///
/// Used for single-matrix NVFP4 projections such as the final `norm -> lm_head` or MTP
/// `enorm -> fc_embedding`, eliminating the intermediate BF16/FP16 RMSNorm HBM round-trip.
/// Fails closed (`Ok(None)`) whenever `proj` is BF16/GGUF/AFQ/Trellis/uncalibrated/non-SM12x.
pub(crate) fn try_fused_rms_norm_single(
    x: &Tensor,
    residual: Option<&Tensor>,
    norm: NormSpec<'_>,
    proj: &dyn QuantMethod,
) -> Result<Option<(Option<Tensor>, Tensor)>> {
    try_fused_rms_norm_single_with_policy(x, residual, norm, proj, true)
}

pub(crate) fn try_fused_rms_norm_single_with_norm_and_policy(
    x: &Tensor,
    residual: Option<&Tensor>,
    norm: NormSpec<'_>,
    proj: &dyn QuantMethod,
    require_native: bool,
) -> Result<Option<(Option<Tensor>, Tensor, Tensor)>> {
    let Some((res_out, normed, mut outs)) = try_fused_rms_norm_project_with_norm_and_policy(
        x,
        residual,
        norm,
        &[proj],
        require_native,
    )?
    else {
        return Ok(None);
    };
    let out = outs.pop().unwrap();
    Ok(Some((res_out, normed, out)))
}

/// Fused `RMSNorm (+ optional residual) -> (normed, NVFP4) -> single projection` on SM12x.
///
/// Produces both the exact `RN_dtype` `normed` activation (e.g. for MTP `last_spec` capture)
/// and the pre-quantized NVFP4 projection output in ONE fused kernel launch.
pub(crate) fn try_fused_rms_norm_single_with_norm(
    x: &Tensor,
    residual: Option<&Tensor>,
    norm: NormSpec<'_>,
    proj: &dyn QuantMethod,
) -> Result<Option<(Option<Tensor>, Tensor, Tensor)>> {
    try_fused_rms_norm_single_with_norm_and_policy(x, residual, norm, proj, true)
}

pub(crate) fn try_fused_rms_norm_quad(
    x: &Tensor,
    norm: NormSpec<'_>,
    p0: &dyn QuantMethod,
    p1: &dyn QuantMethod,
    p2: &dyn QuantMethod,
    p3: &dyn QuantMethod,
) -> Result<Option<(Tensor, Tensor, Tensor, Tensor)>> {
    let Some((_, mut outs)) =
        try_fused_rms_norm_project_with_policy(x, None, norm, &[p0, p1, p2, p3], true)?
    else {
        return Ok(None);
    };
    let o3 = outs.pop().unwrap();
    let o2 = outs.pop().unwrap();
    let o1 = outs.pop().unwrap();
    let o0 = outs.pop().unwrap();
    Ok(Some((o0, o1, o2, o3)))
}

/// Share one NVFP4 activation quantization across `Q/K/V` when input is already normalized.
pub(crate) fn try_shared_nvfp4_qkv(
    x: &Tensor,
    q: &dyn QuantMethod,
    k: &dyn QuantMethod,
    v: &dyn QuantMethod,
) -> Result<Option<(Tensor, Tensor, Tensor)>> {
    let Some(mut outs) = try_shared_nvfp4_project_with_policy(x, &[q, k, v], true)? else {
        return Ok(None);
    };
    let v_out = outs.pop().unwrap();
    let k_out = outs.pop().unwrap();
    let q_out = outs.pop().unwrap();
    Ok(Some((q_out, k_out, v_out)))
}

/// Share one NVFP4 activation quantization across two sibling projections (`gate`/`up`,
/// GDN `in_proj_qkv`/`in_proj_z`, QSA indexer `q`/`k`) with explicit native-kernel policy.
pub(crate) fn try_shared_nvfp4_pair_with_policy(
    x: &Tensor,
    a: &dyn QuantMethod,
    b: &dyn QuantMethod,
    require_native: bool,
) -> Result<Option<(Tensor, Tensor)>> {
    let Some(mut outs) = try_shared_nvfp4_project_with_policy(x, &[a, b], require_native)? else {
        return Ok(None);
    };
    let b_out = outs.pop().unwrap();
    let a_out = outs.pop().unwrap();
    Ok(Some((a_out, b_out)))
}

/// Share one NVFP4 activation quantization across two sibling projections (`gate`/`up`,
/// GDN `in_proj_qkv`/`in_proj_z`, QSA indexer `q`/`k`).
pub(crate) fn try_shared_nvfp4_pair(
    x: &Tensor,
    a: &dyn QuantMethod,
    b: &dyn QuantMethod,
) -> Result<Option<(Tensor, Tensor)>> {
    try_shared_nvfp4_pair_with_policy(x, a, b, true)
}

/// Share one NVFP4 activation quantization across four GDN projections (`qkv`/`z`/`b`/`a`).
pub(crate) fn try_shared_nvfp4_quad(
    x: &Tensor,
    p0: &dyn QuantMethod,
    p1: &dyn QuantMethod,
    p2: &dyn QuantMethod,
    p3: &dyn QuantMethod,
) -> Result<Option<(Tensor, Tensor, Tensor, Tensor)>> {
    let Some(mut outs) = try_shared_nvfp4_project_with_policy(x, &[p0, p1, p2, p3], true)? else {
        return Ok(None);
    };
    let o3 = outs.pop().unwrap();
    let o2 = outs.pop().unwrap();
    let o1 = outs.pop().unwrap();
    let o0 = outs.pop().unwrap();
    Ok(Some((o0, o1, o2, o3)))
}

fn flatten_2d_preserving_row_stride(t: &Tensor, m: usize, k: usize) -> Result<Tensor> {
    if t.rank() == 2 {
        return Ok(t.clone());
    }
    if t.is_contiguous() {
        return t.reshape((m, k));
    }
    if t.rank() == 3 && t.dim(0)? == 1 {
        return t.squeeze(0);
    }
    t.contiguous()?.reshape((m, k))
}

pub(crate) fn try_fused_swiglu_nvfp4_down_with_policy(
    gate: &Tensor,
    up: &Tensor,
    down_proj: &dyn QuantMethod,
    require_native: bool,
) -> Result<Option<Tensor>> {
    if gate.track_op() || up.track_op() {
        return Ok(None);
    }
    if gate.dims() != up.dims()
        || gate.dtype() != up.dtype()
        || !gate.device().same_device(up.device())
    {
        return Ok(None);
    }
    let Some((m, k, leading)) = flatten_last_dim(gate)? else {
        return Ok(None);
    };
    let Some(scale) = shared_nvfp4_input_scale(&[down_proj], gate.dtype(), k, require_native)
    else {
        return Ok(None);
    };
    let gate_2d = flatten_2d_preserving_row_stride(gate, m, k)?;
    let up_2d = flatten_2d_preserving_row_stride(up, m, k)?;
    let pre = swiglu_quantize_nvfp4(&gate_2d, &up_2d, scale, down_proj.nvfp4_activation_global())?;
    let y = down_proj.forward_prequantized(&pre)?;
    Ok(Some(reshape_with_leading(y, &leading)?))
}

/// Fused `SwiGLU (RN_dtype(silu_f32(gate) * up_f32)) -> NVFP4 activation quantization -> down_proj`
/// on Blackwell SM12x. Eliminates all 8 `swiglu_rounded` elementwise kernels and the intermediate
/// BF16/FP16 HBM round-trip before `down_proj`. Fails closed (`Ok(None)`) on non-SM12x,
/// non-NVFP4, uncalibrated, autograd, or unaligned (`K % 64 != 0`) inputs.
pub(crate) fn try_fused_swiglu_nvfp4_down(
    gate: &Tensor,
    up: &Tensor,
    down_proj: &dyn QuantMethod,
) -> Result<Option<Tensor>> {
    try_fused_swiglu_nvfp4_down_with_policy(gate, up, down_proj, true)
}

#[cfg(test)]
#[path = "zen6_nvfp4_fused_tests.rs"]
mod tests;
