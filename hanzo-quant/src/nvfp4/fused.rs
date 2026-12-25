//! Fused `RMSNorm (+ optional in-place residual add) -> NVFP4 activation quantization`
//! and pre-quantized NVFP4 input sharing (`PreQuantizedNvfp4Input` / `matmul_prequantized`).
//!
//! Eliminates BF16/FP16 HBM round-trips between `RMSNorm` and NVFP4 quantization on Blackwell
//! (`sm_120a` / `sm_121a`) and lets sibling projections (`Q/K/V`, `gate/up`) share a single
//! pre-quantized activation buffer without re-quantizing.

use float8::F8E4M3;
use half::{bf16, f16};
use hanzo_ml::{DType, Device, Result, Tensor};

use super::ops::{nvfp4_dequantize, NVFP4_BLOCK_SIZE};
use crate::quantize::{e2m1_encode, nvfp4_block};

/// Row tile height of the Blackwell block-scaled MMA scale layout.
pub const SCALE_ROW_TILE: usize = 128;
/// Column tile width (in 16-element blocks) of the Blackwell block-scaled MMA scale layout.
pub const SCALE_COL_TILE: usize = 4;
const CUTLASS_K_GRANULE: usize = 64;
const CUTLASS_N_GRANULE: usize = 32;

/// Swizzled FP8 E4M3 scale buffer size in bytes for `[rows, k]` (`k % 16 == 0`).
pub fn swizzled_scale_bytes(rows: usize, k: usize) -> Result<usize> {
    if rows == 0 || k == 0 || k % NVFP4_BLOCK_SIZE != 0 {
        hanzo_ml::bail!(
            "NVFP4 swizzled scale size requires rows > 0 and K > 0 divisible by {NVFP4_BLOCK_SIZE}, got ({rows}, {k})"
        );
    }
    let cols = k / NVFP4_BLOCK_SIZE;
    let padded_cols = cols.div_ceil(SCALE_COL_TILE) * SCALE_COL_TILE;
    let padded_rows = rows.div_ceil(SCALE_ROW_TILE) * SCALE_ROW_TILE;
    padded_rows
        .checked_mul(padded_cols)
        .ok_or_else(|| hanzo_ml::Error::Msg("NVFP4 swizzled scale size overflow".to_string()))
}

/// Byte index of scale `(row, col)` inside the Blackwell block-scaled MMA swizzled layout.
#[inline]
pub fn swizzled_scale_offset(row: usize, col: usize, padded_cols: usize) -> usize {
    (((row / SCALE_ROW_TILE) * (padded_cols / SCALE_COL_TILE) + col / SCALE_COL_TILE) * 32
        + row % 32)
        * 16
        + (row % SCALE_ROW_TILE) / 32 * SCALE_COL_TILE
        + col % SCALE_COL_TILE
}

/// Swizzle linear `[rows, k/16]` E4M3 scale bytes into the Blackwell MMA layout, zeroing padding.
pub fn swizzle_scales_host(linear: &[u8], rows: usize, k: usize) -> Result<Vec<u8>> {
    let bytes = swizzled_scale_bytes(rows, k)?;
    let cols = k / NVFP4_BLOCK_SIZE;
    if linear.len() != rows * cols {
        hanzo_ml::bail!(
            "swizzle_scales_host: expected {} bytes, got {}",
            rows * cols,
            linear.len()
        );
    }
    let padded_cols = cols.div_ceil(SCALE_COL_TILE) * SCALE_COL_TILE;
    let mut out = vec![0u8; bytes];
    for row in 0..rows {
        for col in 0..cols {
            out[swizzled_scale_offset(row, col, padded_cols)] = linear[row * cols + col];
        }
    }
    Ok(out)
}

/// Unswizzle Blackwell MMA scale bytes back into linear `[rows, k/16]` order.
pub fn unswizzle_scales_host(swizzled: &[u8], rows: usize, k: usize) -> Result<Vec<u8>> {
    let required = swizzled_scale_bytes(rows, k)?;
    if swizzled.len() < required {
        hanzo_ml::bail!(
            "unswizzle_scales_host: expected >= {required} bytes, got {}",
            swizzled.len()
        );
    }
    let cols = k / NVFP4_BLOCK_SIZE;
    let padded_cols = cols.div_ceil(SCALE_COL_TILE) * SCALE_COL_TILE;
    let mut linear = Vec::with_capacity(rows * cols);
    for row in 0..rows {
        for col in 0..cols {
            linear.push(swizzled[swizzled_scale_offset(row, col, padded_cols)]);
        }
    }
    Ok(linear)
}

/// Pre-quantized NVFP4 activations produced by [`rms_norm_quantize_nvfp4`] and shared across
/// sibling projections (`Q/K/V`, `gate/up`) via [`matmul_prequantized`].
#[derive(Debug, Clone)]
pub struct PreQuantizedNvfp4Input {
    packed: Tensor,
    scale_swizzled: Tensor,
    activation_global: Tensor,
    residual_out: Option<Tensor>,
    m: usize,
    k: usize,
    input_scale: f32,
    dtype: DType,
}

impl PreQuantizedNvfp4Input {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_parts(
        packed: Tensor,
        scale_swizzled: Tensor,
        activation_global: Tensor,
        residual_out: Option<Tensor>,
        m: usize,
        k: usize,
        input_scale: f32,
        dtype: DType,
    ) -> Self {
        Self {
            packed,
            scale_swizzled,
            activation_global,
            residual_out,
            m,
            k,
            input_scale,
            dtype,
        }
    }

    pub fn packed(&self) -> &Tensor {
        &self.packed
    }
    pub fn scale_swizzled(&self) -> &Tensor {
        &self.scale_swizzled
    }
    pub fn activation_global(&self) -> &Tensor {
        &self.activation_global
    }
    pub fn residual_out(&self) -> Option<&Tensor> {
        self.residual_out.as_ref()
    }
    pub fn into_residual_out(self) -> Option<Tensor> {
        self.residual_out
    }
    pub fn m(&self) -> usize {
        self.m
    }
    pub fn k(&self) -> usize {
        self.k
    }
    pub fn input_scale(&self) -> f32 {
        self.input_scale
    }
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn device(&self) -> &Device {
        self.packed.device()
    }

    /// Unswizzle `scale_swizzled` into linear `[M, K/16]` `F8E4M3` block scales.
    pub fn unswizzled_scales(&self) -> Result<Tensor> {
        let swizzled_bytes = self
            .scale_swizzled
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<u8>()?;
        let linear = unswizzle_scales_host(&swizzled_bytes, self.m, self.k)?;
        let f8: Vec<F8E4M3> = linear.into_iter().map(F8E4M3::from_bits).collect();
        Tensor::from_vec(f8, (self.m, self.k / NVFP4_BLOCK_SIZE), &Device::Cpu)?
            .to_device(self.device())
    }
}

#[inline]
fn round_to_dtype(v: f32, dtype: DType) -> f32 {
    match dtype {
        DType::BF16 => bf16::from_f32(v).to_f32(),
        DType::F16 => f16::from_f32(v).to_f32(),
        _ => v,
    }
}

fn validate_rms_norm_quant_args(
    x: &Tensor,
    residual: Option<&Tensor>,
    weight: &Tensor,
    eps: f32,
    input_scale: f32,
) -> Result<(usize, usize, DType)> {
    let (m, k) = x.dims2()?;
    if m == 0 || k == 0 || k % NVFP4_BLOCK_SIZE != 0 {
        hanzo_ml::bail!(
            "rms_norm_quantize_nvfp4 requires M > 0 and K > 0 divisible by {NVFP4_BLOCK_SIZE}, got ({m}, {k})"
        );
    }
    let dtype = x.dtype();
    if !matches!(dtype, DType::BF16 | DType::F16) {
        hanzo_ml::bail!("rms_norm_quantize_nvfp4 supports BF16/F16, got {dtype:?}");
    }
    if !eps.is_finite() || eps < 0.0 {
        hanzo_ml::bail!("rms_norm_quantize_nvfp4 requires finite eps >= 0, got {eps}");
    }
    if !input_scale.is_finite() || input_scale <= 0.0 {
        hanzo_ml::bail!(
            "rms_norm_quantize_nvfp4 requires finite input_scale > 0, got {input_scale}"
        );
    }
    if weight.dims() != [k] || weight.dtype() != dtype || !weight.device().same_device(x.device()) {
        hanzo_ml::bail!(
            "rms_norm_quantize_nvfp4 weight mismatch: expected {dtype:?} [{k}], got {:?} {:?}",
            weight.dtype(),
            weight.dims()
        );
    }
    if let Some(res) = residual {
        if res.dims() != [m, k] || res.dtype() != dtype || !res.device().same_device(x.device()) {
            hanzo_ml::bail!(
                "rms_norm_quantize_nvfp4 residual mismatch: expected {dtype:?} [{m}, {k}], got {:?} {:?}",
                res.dtype(),
                res.dims()
            );
        }
        if !x.is_contiguous() {
            hanzo_ml::bail!("rms_norm_quantize_nvfp4: in-place residual add requires contiguous x");
        }
    }
    Ok((m, k, dtype))
}

/// Fused `RMSNorm (+ optional in-place residual add x += residual) -> NVFP4 activation quantization`.
///
/// On Blackwell (`sm_120a` / `sm_121a`) CUDA devices, dispatches to
/// `hanzo_nvfp4_rms_norm_quant_sm12{0,1}a` with zero host syncs and zero BF16/FP16 HBM round-trips.
/// On CPU (or non-SM12x devices), executes an exact reference producing bit-identical packed E2M1
/// bytes and swizzled E4M3 scales.
pub fn rms_norm_quantize_nvfp4(
    x: &Tensor,
    residual: Option<&Tensor>,
    weight: &Tensor,
    eps: f32,
    input_scale: f32,
) -> Result<PreQuantizedNvfp4Input> {
    let (m, k, dtype) = validate_rms_norm_quant_args(x, residual, weight, eps, input_scale)?;

    #[cfg(all(feature = "cuda", has_nvfp4_cutlass_kernels))]
    if let Device::Cuda(dev) = x.device() {
        if super::cutlass::device_supported(dev) {
            return super::cutlass::rms_norm_quantize_cuda(x, residual, weight, eps, input_scale);
        }
    }

    let (_, pre) = rms_norm_quantize_nvfp4_cpu_inner(
        x,
        residual,
        weight,
        m,
        k,
        dtype,
        eps,
        input_scale,
        false,
    )?;
    Ok(pre)
}

/// Fused `RMSNorm (+ optional in-place residual add x += residual) -> (norm_out, NVFP4 prequant)`.
///
/// Emits BOTH the exact `RN_dtype` normalized BF16/FP16 activation `normed` AND the swizzled
/// [`PreQuantizedNvfp4Input`] in a single register pass, returning `(res_out, normed, prequant)`.
/// Used by MoE blocks where the router/routed experts consume `normed` while the shared expert
/// consumes `prequant` without re-reading or re-quantizing activations.
pub fn rms_norm_quantize_nvfp4_with_norm(
    x: &Tensor,
    residual: Option<&Tensor>,
    weight: &Tensor,
    eps: f32,
    input_scale: f32,
) -> Result<(Option<Tensor>, Tensor, PreQuantizedNvfp4Input)> {
    let (m, k, dtype) = validate_rms_norm_quant_args(x, residual, weight, eps, input_scale)?;

    #[cfg(all(feature = "cuda", has_nvfp4_cutlass_kernels))]
    if let Device::Cuda(dev) = x.device() {
        if super::cutlass::device_supported(dev) {
            return super::cutlass::rms_norm_quantize_with_norm_cuda(
                x,
                residual,
                weight,
                eps,
                input_scale,
            );
        }
    }

    let (normed, pre) = rms_norm_quantize_nvfp4_cpu_inner(
        x,
        residual,
        weight,
        m,
        k,
        dtype,
        eps,
        input_scale,
        true,
    )?;
    let res_out = pre.residual_out().cloned();
    Ok((
        res_out,
        normed.expect("rms_norm_quantize_nvfp4_with_norm must produce normed tensor"),
        pre,
    ))
}

#[allow(clippy::too_many_arguments)]
fn rms_norm_quantize_nvfp4_cpu_inner(
    x: &Tensor,
    residual: Option<&Tensor>,
    weight: &Tensor,
    m: usize,
    k: usize,
    dtype: DType,
    eps: f32,
    input_scale: f32,
    write_norm: bool,
) -> Result<(Option<Tensor>, PreQuantizedNvfp4Input)> {
    let dev = x.device().clone();
    let to_f32_vec = |t: &Tensor| -> Result<Vec<f32>> {
        t.to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()
    };
    let x_f32 = to_f32_vec(x)?;
    let res_f32 = residual.map(to_f32_vec).transpose()?;
    let w_f32 = to_f32_vec(weight)?;

    let cols = k / NVFP4_BLOCK_SIZE;
    let padded_cols = cols.div_ceil(SCALE_COL_TILE) * SCALE_COL_TILE;
    let scale_bytes = swizzled_scale_bytes(m, k)?;
    let gs = 1.0f32 / input_scale;
    let inv_k = 1.0f32 / (k as f32);

    let mut packed = vec![0u8; m * k / 2];
    let mut scale_swizzled = vec![0u8; scale_bytes];
    let mut updated_x_f32 = res_f32.as_ref().map(|_| vec![0.0f32; m * k]);
    let mut norm_out_f32 = write_norm.then(|| vec![0.0f32; m * k]);
    let mut row_buf = vec![0.0f32; k];

    for row in 0..m {
        let row_off = row * k;
        let mut sum_sq = 0.0f32;
        if let (Some(res), Some(upd)) = (res_f32.as_deref(), updated_x_f32.as_deref_mut()) {
            for j in 0..k {
                let sum_q = round_to_dtype(x_f32[row_off + j] + res[row_off + j], dtype);
                upd[row_off + j] = sum_q;
                row_buf[j] = sum_q;
                sum_sq += sum_q * sum_q;
            }
        } else {
            for j in 0..k {
                let v = x_f32[row_off + j];
                row_buf[j] = v;
                sum_sq += v * v;
            }
        }

        let inv_rms = 1.0f32 / (sum_sq * inv_k + eps).sqrt();
        for col in 0..cols {
            let base = col * NVFP4_BLOCK_SIZE;
            let mut normed = [0.0f32; NVFP4_BLOCK_SIZE];
            let mut amax = 0.0f32;
            for j in 0..NVFP4_BLOCK_SIZE {
                let y_q = round_to_dtype((row_buf[base + j] * inv_rms) * w_f32[base + j], dtype);
                if let Some(out) = norm_out_f32.as_deref_mut() {
                    out[row_off + base + j] = y_q;
                }
                normed[j] = y_q;
                amax = amax.max(y_q.abs());
            }
            let (sf8, out) = nvfp4_block(amax, gs);
            scale_swizzled[swizzled_scale_offset(row, col, padded_cols)] = sf8;
            let p_off = (row * cols + col) * (NVFP4_BLOCK_SIZE / 2);
            for j in 0..(NVFP4_BLOCK_SIZE / 2) {
                packed[p_off + j] =
                    e2m1_encode(normed[j * 2] * out) | (e2m1_encode(normed[j * 2 + 1] * out) << 4);
            }
        }
    }

    let residual_out = match updated_x_f32 {
        Some(vals) => Some(
            Tensor::from_vec(vals, (m, k), &Device::Cpu)?
                .to_dtype(dtype)?
                .to_device(&dev)?,
        ),
        None => None,
    };
    let norm_out = match norm_out_f32 {
        Some(vals) => Some(
            Tensor::from_vec(vals, (m, k), &Device::Cpu)?
                .to_dtype(dtype)?
                .to_device(&dev)?,
        ),
        None => None,
    };

    Ok((
        norm_out,
        PreQuantizedNvfp4Input::from_parts(
            Tensor::from_vec(packed, (m, k / 2), &Device::Cpu)?.to_device(&dev)?,
            Tensor::from_vec(scale_swizzled, scale_bytes, &Device::Cpu)?.to_device(&dev)?,
            Tensor::from_vec(vec![input_scale], 1, &Device::Cpu)?.to_device(&dev)?,
            residual_out,
            m,
            k,
            input_scale,
            dtype,
        ),
    ))
}

/// Fused `SwiGLU (RN_dtype(silu_f32(gate) * up_f32)) -> NVFP4 activation quantization`.
///
/// On Blackwell (`sm_120a` / `sm_121a`) CUDA devices, dispatches to
/// `hanzo_nvfp4_swiglu_quant_sm12{0,1}a` with zero host syncs and zero BF16/FP16 HBM round-trips,
/// supporting both contiguous `[M, K]` tensors and zero-copy views into merged `[M, 2*K]` gate_up
/// outputs via explicit row strides. On CPU (or non-SM12x devices), executes an exact reference
/// producing bit-identical packed E2M1 bytes and swizzled E4M3 scales.
pub fn swiglu_quantize_nvfp4(
    gate: &Tensor,
    up: &Tensor,
    input_scale: f32,
    activation_global_hint: Option<&Tensor>,
) -> Result<PreQuantizedNvfp4Input> {
    let (m, k, dtype) = validate_swiglu_quant_args(gate, up, input_scale)?;

    #[cfg(all(feature = "cuda", has_nvfp4_cutlass_kernels))]
    if let Device::Cuda(dev) = gate.device() {
        if super::cutlass::device_supported(dev) {
            return super::cutlass::swiglu_quantize_cuda(
                gate,
                up,
                input_scale,
                activation_global_hint,
            );
        }
    }

    swiglu_quantize_nvfp4_cpu(gate, up, m, k, dtype, input_scale, activation_global_hint)
}

fn validate_swiglu_quant_args(
    gate: &Tensor,
    up: &Tensor,
    input_scale: f32,
) -> Result<(usize, usize, DType)> {
    let (m, k) = gate.dims2()?;
    if m == 0 || k == 0 || k % NVFP4_BLOCK_SIZE != 0 {
        hanzo_ml::bail!(
            "swiglu_quantize_nvfp4 requires M > 0 and K > 0 divisible by {NVFP4_BLOCK_SIZE}, got ({m}, {k})"
        );
    }
    let dtype = gate.dtype();
    if !matches!(dtype, DType::BF16 | DType::F16) {
        hanzo_ml::bail!("swiglu_quantize_nvfp4 supports BF16/F16, got {dtype:?}");
    }
    if up.dims() != [m, k] || up.dtype() != dtype || !up.device().same_device(gate.device()) {
        hanzo_ml::bail!(
            "swiglu_quantize_nvfp4 up mismatch: expected {dtype:?} [{m}, {k}], got {:?} {:?}",
            up.dtype(),
            up.dims()
        );
    }
    if !input_scale.is_finite() || input_scale <= 0.0 {
        hanzo_ml::bail!("swiglu_quantize_nvfp4 requires finite input_scale > 0, got {input_scale}");
    }
    Ok((m, k, dtype))
}

#[inline]
fn swiglu_rounded_scalar(g: f32, u: f32, dtype: DType) -> f32 {
    let silu_g = g / ((-g).exp() + 1.0f32);
    round_to_dtype(silu_g * u, dtype)
}

fn swiglu_quantize_nvfp4_cpu(
    gate: &Tensor,
    up: &Tensor,
    m: usize,
    k: usize,
    dtype: DType,
    input_scale: f32,
    activation_global_hint: Option<&Tensor>,
) -> Result<PreQuantizedNvfp4Input> {
    let dev = gate.device().clone();
    let to_f32_vec = |t: &Tensor| -> Result<Vec<f32>> {
        t.to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()
    };
    let g_f32 = to_f32_vec(gate)?;
    let u_f32 = to_f32_vec(up)?;

    let cols = k / NVFP4_BLOCK_SIZE;
    let padded_cols = cols.div_ceil(SCALE_COL_TILE) * SCALE_COL_TILE;
    let scale_bytes = swizzled_scale_bytes(m, k)?;
    let gs = 1.0f32 / input_scale;

    let mut packed = vec![0u8; m * k / 2];
    let mut scale_swizzled = vec![0u8; scale_bytes];

    for row in 0..m {
        let row_off = row * k;
        for col in 0..cols {
            let base = row_off + col * NVFP4_BLOCK_SIZE;
            let mut vals = [0.0f32; NVFP4_BLOCK_SIZE];
            let mut amax = 0.0f32;
            for j in 0..NVFP4_BLOCK_SIZE {
                let y_q = swiglu_rounded_scalar(g_f32[base + j], u_f32[base + j], dtype);
                vals[j] = y_q;
                amax = amax.max(y_q.abs());
            }
            let (sf8, out) = nvfp4_block(amax, gs);
            scale_swizzled[swizzled_scale_offset(row, col, padded_cols)] = sf8;
            let p_off = (row * cols + col) * (NVFP4_BLOCK_SIZE / 2);
            for j in 0..(NVFP4_BLOCK_SIZE / 2) {
                packed[p_off + j] =
                    e2m1_encode(vals[j * 2] * out) | (e2m1_encode(vals[j * 2 + 1] * out) << 4);
            }
        }
    }

    let activation_global = match activation_global_hint {
        Some(t)
            if t.device().same_device(&dev) && t.dtype() == DType::F32 && t.elem_count() == 1 =>
        {
            t.clone()
        }
        _ => Tensor::from_vec(vec![input_scale], 1, &Device::Cpu)?.to_device(&dev)?,
    };

    Ok(PreQuantizedNvfp4Input::from_parts(
        Tensor::from_vec(packed, (m, k / 2), &Device::Cpu)?.to_device(&dev)?,
        Tensor::from_vec(scale_swizzled, scale_bytes, &Device::Cpu)?.to_device(&dev)?,
        activation_global,
        None,
        m,
        k,
        input_scale,
        dtype,
    ))
}

/// Standalone NVFP4 activation quantization into a swizzled [`PreQuantizedNvfp4Input`] for
/// already-normalized activations shared across sibling projections (e.g. Zen 7 Hyper-Connections
/// `u -> Q/K/V`, GDN `in_proj_qkv`/`in_proj_z`, shared expert `gate`/`up`).
pub fn quantize_activations_nvfp4(x: &Tensor, input_scale: f32) -> Result<PreQuantizedNvfp4Input> {
    quantize_activations_nvfp4_with_global(x, input_scale, None)
}

/// [`quantize_activations_nvfp4`] reusing a pre-uploaded `[1]` F32 `activation_global` device
/// tensor when supplied (avoids HtoD copy during CUDA-graph capture).
pub fn quantize_activations_nvfp4_with_global(
    x: &Tensor,
    input_scale: f32,
    activation_global_hint: Option<&Tensor>,
) -> Result<PreQuantizedNvfp4Input> {
    let (m, k) = x.dims2()?;
    if m == 0 || k == 0 || k % NVFP4_BLOCK_SIZE != 0 {
        hanzo_ml::bail!(
            "quantize_activations_nvfp4 requires M > 0 and K > 0 divisible by {NVFP4_BLOCK_SIZE}, got ({m}, {k})"
        );
    }
    let dtype = x.dtype();
    if !matches!(dtype, DType::BF16 | DType::F16) {
        hanzo_ml::bail!("quantize_activations_nvfp4 supports BF16/F16, got {dtype:?}");
    }
    if !input_scale.is_finite() || input_scale <= 0.0 {
        hanzo_ml::bail!(
            "quantize_activations_nvfp4 requires finite input_scale > 0, got {input_scale}"
        );
    }

    #[cfg(all(feature = "cuda", has_nvfp4_cutlass_kernels))]
    if let Device::Cuda(dev) = x.device() {
        if super::cutlass::device_supported(dev) {
            return super::cutlass::quantize_activations_cuda(
                x,
                input_scale,
                activation_global_hint,
            );
        }
    }

    let dev = x.device().clone();
    let (codes, scales_lin) = crate::quantize::nvfp4(x, 1.0 / input_scale)?;
    let scale_bits: Vec<u8> = scales_lin
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<F8E4M3>()?
        .into_iter()
        .map(|v| v.to_bits())
        .collect();
    let swizzled = swizzle_scales_host(&scale_bits, m, k)?;
    let scale_bytes = swizzled.len();
    let activation_global = match activation_global_hint {
        Some(t) if t.device().same_device(&dev) && t.dtype() == DType::F32 => t.clone(),
        _ => Tensor::from_vec(vec![input_scale], 1, &Device::Cpu)?.to_device(&dev)?,
    };

    Ok(PreQuantizedNvfp4Input::from_parts(
        codes.to_device(&dev)?,
        Tensor::from_vec(swizzled, scale_bytes, &Device::Cpu)?.to_device(&dev)?,
        activation_global,
        None,
        m,
        k,
        input_scale,
        dtype,
    ))
}

/// NVFP4 GEMM consuming a [`PreQuantizedNvfp4Input`] directly without re-quantizing activations.
///
/// On Blackwell (`sm_120a` / `sm_121a`) CUDA devices, dispatches to
/// `hanzo_nvfp4_gemm_prequant_sm12{0,1}a`. On CPU (or non-SM12x devices), executes an exact
/// reference following `RN_dtype((FP32_acc * weight_global) * input.input_scale) + bias`.
pub fn matmul_prequantized(
    input: &PreQuantizedNvfp4Input,
    weight: &Tensor,
    weight_scale: &Tensor,
    weight_global: f32,
    bias: Option<&Tensor>,
) -> Result<Tensor> {
    let (n, half_k) = weight.dims2()?;
    if weight.dtype() != DType::U8 || half_k != input.k / 2 {
        hanzo_ml::bail!(
            "matmul_prequantized weight mismatch: expected U8 [N, {}], got {:?} {:?}",
            input.k / 2,
            weight.dtype(),
            weight.dims()
        );
    }
    if n == 0 || n % CUTLASS_N_GRANULE != 0 || input.k % CUTLASS_K_GRANULE != 0 {
        hanzo_ml::bail!(
            "matmul_prequantized requires N % {CUTLASS_N_GRANULE} == 0 and K % {CUTLASS_K_GRANULE} == 0, got N={n}, K={}",
            input.k
        );
    }
    let scale_dims = [n, input.k / NVFP4_BLOCK_SIZE];
    if weight_scale.dims() != scale_dims || weight_scale.dtype() != DType::F8E4M3 {
        hanzo_ml::bail!(
            "matmul_prequantized weight_scale mismatch: expected F8E4M3 {scale_dims:?}, got {:?} {:?}",
            weight_scale.dtype(),
            weight_scale.dims()
        );
    }
    if !weight_global.is_finite() {
        hanzo_ml::bail!("matmul_prequantized requires finite weight_global, got {weight_global}");
    }
    if !weight.device().same_device(input.device())
        || !weight_scale.device().same_device(input.device())
    {
        hanzo_ml::bail!("matmul_prequantized: input, weight, and weight_scale must share a device");
    }
    if let Some(b) = bias {
        if b.dims() != [n] || b.dtype() != input.dtype || !b.device().same_device(input.device()) {
            hanzo_ml::bail!(
                "matmul_prequantized bias mismatch: expected {:?} [{n}], got {:?} {:?}",
                input.dtype,
                b.dtype(),
                b.dims()
            );
        }
    }

    #[cfg(all(feature = "cuda", has_nvfp4_cutlass_kernels))]
    if let Device::Cuda(dev) = input.device() {
        if super::cutlass::device_supported(dev) {
            let weights = super::cutlass::Weights::new(
                weight_scale,
                weight_global,
                input.input_scale,
                n,
                input.k,
                input.dtype,
            )?;
            let out = super::cutlass::matmul_prequantized(input, weight, &weights)?;
            return match bias {
                Some(b) => out.broadcast_add(b),
                None => Ok(out),
            };
        }
    }

    matmul_prequantized_cpu(input, weight, weight_scale, weight_global, bias)
}

fn matmul_prequantized_cpu(
    input: &PreQuantizedNvfp4Input,
    weight: &Tensor,
    weight_scale: &Tensor,
    weight_global: f32,
    bias: Option<&Tensor>,
) -> Result<Tensor> {
    let dev = input.device().clone();
    let a_scales = input.unswizzled_scales()?;
    let a_f32 =
        nvfp4_dequantize(&input.packed, &a_scales, None, DType::F32)?.to_device(&Device::Cpu)?;
    let w_f32 =
        nvfp4_dequantize(weight, weight_scale, None, DType::F32)?.to_device(&Device::Cpu)?;
    let acc = a_f32.matmul(&w_f32.t()?)?;
    let (m, n) = acc.dims2()?;
    let scaled: Vec<f32> = acc
        .flatten_all()?
        .to_vec1::<f32>()?
        .into_iter()
        .map(|v| round_to_dtype((v * weight_global) * input.input_scale, input.dtype))
        .collect();
    let out = Tensor::from_vec(scaled, (m, n), &Device::Cpu)?
        .to_dtype(input.dtype)?
        .to_device(&dev)?;
    match bias {
        Some(b) => out.broadcast_add(b),
        None => Ok(out),
    }
}

#[cfg(test)]
#[path = "fused_tests.rs"]
mod tests;
