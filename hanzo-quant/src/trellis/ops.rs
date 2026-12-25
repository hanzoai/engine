//! Quantize, dequantize, and fused matmul operations for Hadamard-rotated trellis
//! quantization (`oQh v2`), supporting CPU reference and Apple Silicon Metal GPU dispatch.

use std::borrow::Cow;

use hanzo_ml::{bail, DType, Device, Result, Tensor, D};
use rayon::prelude::*;

use crate::trellis::codebook::{
    codebook_for_bits, dequantize_row16, viterbi_quantize_row16, TrellisBits, CODEBOOK_SIZE,
    TILE_DIM,
};
use crate::trellis::TrellisConfig;

const MAX_DEVICE_FWHT_BLOCK: usize = 8192;

/// Packed Hadamard-rotated trellis weight representation on device (CPU / Metal / CUDA).
#[derive(Debug, Clone)]
pub struct TrellisQuantizedTensor {
    /// Packed 16x16 trellis tiles as `U8` of shape `[tiles_n, tiles_k, tile_bytes]`.
    pub tiles: Tensor,
    /// Per-output-row scale vector as `F32` of shape `[n_out]`.
    pub row_scales: Tensor,
    /// Deterministic 256-entry Gaussian/D2 codebook as `F32` of shape `[256]`.
    pub codebook: Tensor,
    /// Optional per-input-channel Rademacher sign vector `±1` as `F32` of shape `[k_in]`.
    pub signs: Option<Tensor>,
    /// Output feature dimension `N`.
    pub n_out: usize,
    /// Input feature dimension `K`.
    pub k_in: usize,
    /// Trellis bit-rate plan.
    pub bits: TrellisBits,
    /// Orthogonal Hadamard block size (`0` disables input/weight rotation).
    pub hadamard_block: usize,
    /// Host mirror of packed tiles for fast CPU / prefill dequantization without repeated syncs.
    tiles_host: Vec<u8>,
    /// Host mirror of per-row scales.
    row_scales_host: Vec<f32>,
}

impl TrellisQuantizedTensor {
    pub fn from_parts(
        tiles: Tensor,
        row_scales: Tensor,
        signs: Option<Tensor>,
        n_out: usize,
        k_in: usize,
        bits: TrellisBits,
        hadamard_block: usize,
    ) -> Result<Self> {
        let dev = tiles.device().clone();
        let tiles_n = n_out.div_ceil(TILE_DIM);
        let tiles_k = k_in.div_ceil(TILE_DIM);
        let expected_bytes = tiles_n * tiles_k * bits.tile_bytes();
        if tiles.dtype() != DType::U8 || tiles.elem_count() != expected_bytes {
            bail!(
                "TrellisQuantizedTensor tiles mismatch: got dtype={:?} elems={}, expected U8 elems={expected_bytes}",
                tiles.dtype(),
                tiles.elem_count()
            );
        }
        let row_scales_f32 = row_scales.to_dtype(DType::F32)?.contiguous()?;
        if row_scales_f32.elem_count() != n_out {
            bail!(
                "TrellisQuantizedTensor row_scales len {} != n_out {n_out}",
                row_scales_f32.elem_count()
            );
        }
        if hadamard_block > 0 {
            validate_hadamard_block(k_in, hadamard_block)?;
            let Some(ref s) = signs else {
                bail!("TrellisQuantizedTensor requires signs when hadamard_block={hadamard_block}");
            };
            if s.elem_count() != k_in {
                bail!(
                    "TrellisQuantizedTensor signs len {} != k_in {k_in}",
                    s.elem_count()
                );
            }
        }
        let tiles_host = tiles.flatten_all()?.to_vec1::<u8>()?;
        let row_scales_host = row_scales_f32.flatten_all()?.to_vec1::<f32>()?;
        let cb = codebook_for_bits(bits);
        let codebook = Tensor::from_slice(cb, (CODEBOOK_SIZE,), &Device::Cpu)?.to_device(&dev)?;
        let signs = signs
            .map(|s| s.flatten_all()?.to_dtype(DType::F32)?.to_device(&dev))
            .transpose()?;
        let tiles_shaped = tiles
            .contiguous()?
            .reshape((tiles_n, tiles_k, bits.tile_bytes()))?;
        let row_scales_dev = row_scales_f32.reshape((n_out,))?.to_device(&dev)?;
        Ok(Self {
            tiles: tiles_shaped,
            row_scales: row_scales_dev,
            codebook,
            signs,
            n_out,
            k_in,
            bits,
            hadamard_block,
            tiles_host,
            row_scales_host,
        })
    }

    pub fn device(&self) -> &Device {
        self.tiles.device()
    }

    pub fn tiles_n(&self) -> usize {
        self.n_out.div_ceil(TILE_DIM)
    }

    pub fn tiles_k(&self) -> usize {
        self.k_in.div_ceil(TILE_DIM)
    }

    /// Effective bits per weight including per-row FP32 scale overhead (and signs if stored).
    pub fn effective_bpw(&self) -> f64 {
        let total_weights = (self.n_out * self.k_in).max(1) as f64;
        let payload_bits = (self.tiles_host.len() * 8) as f64;
        let scale_bits = (self.n_out * 32) as f64;
        (payload_bits + scale_bits) / total_weights
    }
}

fn validate_hadamard_block(k_in: usize, block: usize) -> Result<()> {
    if block == 0 || !block.is_power_of_two() {
        bail!("Hadamard block size must be a power of two, got {block}");
    }
    if k_in == 0 || !k_in.is_multiple_of(block) {
        bail!("Hadamard rotation requires K ({k_in}) divisible by hadamard_block ({block})");
    }
    Ok(())
}

/// Deterministic Rademacher sign vector `±1.0f32` seeded by `seed`.
pub fn deterministic_hadamard_signs(k_in: usize, seed: u64, dev: &Device) -> Result<Tensor> {
    let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut signs_vec = Vec::with_capacity(k_in);
    for _ in 0..k_in {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        signs_vec.push(if (state >> 63) == 0 { 1.0f32 } else { -1.0f32 });
    }
    Tensor::from_vec(signs_vec, (k_in,), &Device::Cpu)?.to_device(dev)
}

fn cpu_fwht_blocks(data: &mut [f32], width: usize, block: usize, signs: &[f32], inverse: bool) {
    let scale = 1.0f32 / (block as f32).sqrt();
    for row in data.chunks_exact_mut(width) {
        if !inverse {
            for (v, &sv) in row.iter_mut().zip(signs.iter()) {
                *v *= sv;
            }
        }
        for blk in row.chunks_exact_mut(block) {
            let mut stride = 1usize;
            while stride < block {
                let step = stride * 2;
                let mut base = 0usize;
                while base < block {
                    for j in 0..stride {
                        let a = blk[base + j];
                        let b = blk[base + j + stride];
                        blk[base + j] = a + b;
                        blk[base + j + stride] = a - b;
                    }
                    base += step;
                }
                stride = step;
            }
            for v in blk.iter_mut() {
                *v *= scale;
            }
        }
        if inverse {
            for (v, &sv) in row.iter_mut().zip(signs.iter()) {
                *v *= sv;
            }
        }
    }
}

/// Apply device-accelerated normalized block-Hadamard rotation (`trellis_fwht` on Metal
/// for block sizes `{16, 32, 64, 128, 256}`, falling back to `hadamard_fwht` / CPU).
pub fn apply_hadamard_rotation(
    x: &Tensor,
    signs: &Tensor,
    block: usize,
    inverse: bool,
) -> Result<Tensor> {
    let last_dim = x.dim(D::Minus1)?;
    validate_hadamard_block(last_dim, block)?;
    #[cfg(feature = "cuda")]
    if matches!(x.device(), Device::Cuda(_))
        && crate::trellis::cuda_ops::supports_cuda_fwht_block(block)
        && matches!(x.dtype(), DType::F32 | DType::F16 | DType::BF16)
    {
        return crate::trellis::cuda_ops::fwht_cuda(x, Some(signs), block, inverse);
    }
    #[cfg(feature = "metal")]
    if x.device().is_metal()
        && crate::trellis::metal_ops::is_metal_fwht_supported(block)
        && matches!(x.dtype(), DType::F32 | DType::F16 | DType::BF16)
    {
        return crate::trellis::metal_ops::trellis_fwht_metal(x, Some(signs), block, inverse);
    }
    if (2..=MAX_DEVICE_FWHT_BLOCK).contains(&block) {
        let xin = match x.dtype() {
            DType::F32 | DType::F16 | DType::BF16 => Cow::Borrowed(x),
            _ => Cow::Owned(x.to_dtype(DType::F32)?),
        };
        let signs_dev = if signs.device().same_device(xin.device()) {
            Cow::Borrowed(signs)
        } else {
            Cow::Owned(signs.to_device(xin.device())?)
        };
        let out = hanzo_ml::quantized::hadamard_fwht(
            xin.as_ref(),
            Some(signs_dev.as_ref()),
            block,
            inverse,
        )?;
        return if out.dtype() != x.dtype() {
            out.to_dtype(x.dtype())
        } else {
            Ok(out)
        };
    }

    let orig_shape = x.shape().clone();
    let orig_dtype = x.dtype();
    let mut data = x.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let signs_vec = signs
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    cpu_fwht_blocks(&mut data, last_dim, block, &signs_vec, inverse);
    let out = Tensor::from_vec(data, orig_shape, x.device())?;
    if out.dtype() != orig_dtype {
        out.to_dtype(orig_dtype)
    } else {
        Ok(out)
    }
}

/// Quantize a 2D weight matrix `[N, K]` using optional Hadamard rotation, per-row scaling,
/// and exact 8-state Viterbi trellis coding over 16x16 tiles.
pub fn trellis_quantize(weight: &Tensor, config: &TrellisConfig) -> Result<TrellisQuantizedTensor> {
    let (n_out, k_in) = weight.dims2()?;
    let dev = weight.device().clone();
    let w_f32 = weight.to_dtype(DType::F32)?.contiguous()?;

    let (w_rot, signs) = if config.hadamard_block > 0 {
        validate_hadamard_block(k_in, config.hadamard_block)?;
        let s = deterministic_hadamard_signs(k_in, config.hadamard_seed, &dev)?;
        let r = apply_hadamard_rotation(&w_f32, &s, config.hadamard_block, false)?;
        (r, Some(s))
    } else {
        (w_f32, None)
    };

    let w_host = w_rot.flatten_all()?.to_vec1::<f32>()?;
    let codebook = codebook_for_bits(config.bits);
    let tiles_n = n_out.div_ceil(TILE_DIM);
    let tiles_k = k_in.div_ceil(TILE_DIM);
    let row_bytes = config.bits.row_bytes();
    let tile_bytes = config.bits.tile_bytes();

    // Quantize each output row independently in parallel via rayon.
    let per_row: Vec<(f32, Vec<u8>)> = (0..n_out)
        .into_par_iter()
        .map(|row_idx| {
            let row = &w_host[row_idx * k_in..(row_idx + 1) * k_in];
            let mut row_packed = vec![0u8; tiles_k * row_bytes];

            let mut scale = if config.row_scale {
                let sum_sq: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
                (sum_sq / (k_in.max(1) as f64)).sqrt() as f32
            } else {
                1.0f32
            };

            if config.row_scale && scale < 1e-12 {
                return (0.0f32, row_packed);
            }

            let encode_with_scale = |sc: f32, packed_dst: &mut [u8]| -> (f64, f64) {
                let inv_sc = 1.0f32 / sc;
                let mut dot_wu = 0.0f64;
                let mut dot_uu = 0.0f64;
                for tk in 0..tiles_k {
                    let k_base = tk * TILE_DIM;
                    let mut block = [0.0f32; TILE_DIM];
                    let valid = (k_in - k_base).min(TILE_DIM);
                    for c in 0..valid {
                        block[c] = row[k_base + c] * inv_sc;
                    }
                    let recon = viterbi_quantize_row16(
                        &block,
                        config.bits,
                        codebook,
                        &mut packed_dst[tk * row_bytes..(tk + 1) * row_bytes],
                    );
                    for c in 0..valid {
                        let wv = row[k_base + c] as f64;
                        let uv = recon[c] as f64;
                        dot_wu += wv * uv;
                        dot_uu += uv * uv;
                    }
                }
                (dot_wu, dot_uu)
            };

            let (dot_wu, dot_uu) = encode_with_scale(scale, &mut row_packed);
            if config.row_scale && dot_uu > 1e-12 {
                let opt_scale = (dot_wu / dot_uu) as f32;
                if opt_scale.is_finite() && opt_scale > 1e-12 {
                    if ((opt_scale - scale).abs() / scale) > 0.01 {
                        scale = opt_scale;
                        let (dot_wu2, dot_uu2) = encode_with_scale(scale, &mut row_packed);
                        if dot_uu2 > 1e-12 {
                            let refined = (dot_wu2 / dot_uu2) as f32;
                            if refined.is_finite() && refined > 1e-12 {
                                scale = refined;
                            }
                        }
                    } else {
                        scale = opt_scale;
                    }
                }
            }

            (scale, row_packed)
        })
        .collect();

    // Scatter per-row packed segments into [tiles_n, tiles_k, tile_bytes] 16x16 tile layout.
    let mut tiles_host = vec![0u8; tiles_n * tiles_k * tile_bytes];
    let mut row_scales_host = Vec::with_capacity(n_out);
    for (row_idx, (scale, row_packed)) in per_row.into_iter().enumerate() {
        row_scales_host.push(scale);
        let tn = row_idx / TILE_DIM;
        let r = row_idx % TILE_DIM;
        for tk in 0..tiles_k {
            let dst_off = (tn * tiles_k + tk) * tile_bytes + r * row_bytes;
            let src_off = tk * row_bytes;
            tiles_host[dst_off..dst_off + row_bytes]
                .copy_from_slice(&row_packed[src_off..src_off + row_bytes]);
        }
    }

    let tiles_dev = Tensor::from_slice(&tiles_host, (tiles_n, tiles_k, tile_bytes), &Device::Cpu)?
        .to_device(&dev)?;
    let row_scales_dev =
        Tensor::from_slice(&row_scales_host, (n_out,), &Device::Cpu)?.to_device(&dev)?;
    let codebook_dev =
        Tensor::from_slice(codebook, (CODEBOOK_SIZE,), &Device::Cpu)?.to_device(&dev)?;

    Ok(TrellisQuantizedTensor {
        tiles: tiles_dev,
        row_scales: row_scales_dev,
        codebook: codebook_dev,
        signs,
        n_out,
        k_in,
        bits: config.bits,
        hadamard_block: config.hadamard_block,
        tiles_host,
        row_scales_host,
    })
}

/// Dequantize trellis tiles in the rotated domain (`W_rot_hat [N, K]`, F32 on `qt.device()`).
pub fn trellis_dequantize_rotated(qt: &TrellisQuantizedTensor) -> Result<Tensor> {
    let codebook = codebook_for_bits(qt.bits);
    let tiles_k = qt.tiles_k();
    let row_bytes = qt.bits.row_bytes();
    let tile_bytes = qt.bits.tile_bytes();

    let mut out = vec![0.0f32; qt.n_out * qt.k_in];
    out.par_chunks_exact_mut(qt.k_in)
        .enumerate()
        .for_each(|(row_idx, dst_row)| {
            let scale = qt.row_scales_host[row_idx];
            if scale == 0.0 {
                return;
            }
            let tn = row_idx / TILE_DIM;
            let r = row_idx % TILE_DIM;
            for tk in 0..tiles_k {
                let off = (tn * tiles_k + tk) * tile_bytes + r * row_bytes;
                let vals = dequantize_row16(
                    qt.bits,
                    &qt.tiles_host[off..off + row_bytes],
                    codebook,
                    scale,
                );
                let k_base = tk * TILE_DIM;
                let valid = (qt.k_in - k_base).min(TILE_DIM);
                dst_row[k_base..k_base + valid].copy_from_slice(&vals[..valid]);
            }
        });

    Tensor::from_vec(out, (qt.n_out, qt.k_in), &Device::Cpu)?.to_device(qt.device())
}

/// Dequantize a `TrellisQuantizedTensor` back into the original (unrotated) weight space `[N, K]`.
pub fn trellis_dequantize(qt: &TrellisQuantizedTensor, out_dtype: DType) -> Result<Tensor> {
    let w_rot_hat = trellis_dequantize_rotated(qt)?;
    let w = if let Some(ref signs) = qt.signs {
        apply_hadamard_rotation(&w_rot_hat, signs, qt.hadamard_block, true)?
    } else {
        w_rot_hat
    };
    if w.dtype() != out_dtype {
        w.to_dtype(out_dtype)
    } else {
        Ok(w)
    }
}

/// Fused CPU decode matvec (`M <= 4`) without materializing the dense `[N, K]` matrix.
fn trellis_decode_mv_cpu(x_2d: &Tensor, qt: &TrellisQuantizedTensor) -> Result<Tensor> {
    let (m_rows, k_in) = x_2d.dims2()?;
    let orig_dtype = x_2d.dtype();
    let x_f32 = x_2d
        .to_dtype(DType::F32)?
        .contiguous()?
        .flatten_all()?
        .to_vec1::<f32>()?;

    let codebook = codebook_for_bits(qt.bits);
    let tiles_k = qt.tiles_k();
    let row_bytes = qt.bits.row_bytes();
    let tile_bytes = qt.bits.tile_bytes();

    let mut y_f32 = vec![0.0f32; m_rows * qt.n_out];
    for m in 0..m_rows {
        let x_row = &x_f32[m * k_in..(m + 1) * k_in];
        let y_row = &mut y_f32[m * qt.n_out..(m + 1) * qt.n_out];
        y_row.par_iter_mut().enumerate().for_each(|(n, out_slot)| {
            let scale = qt.row_scales_host[n];
            if scale == 0.0 {
                *out_slot = 0.0;
                return;
            }
            let tn = n / TILE_DIM;
            let r = n % TILE_DIM;
            let mut acc = 0.0f32;
            for tk in 0..tiles_k {
                let off = (tn * tiles_k + tk) * tile_bytes + r * row_bytes;
                let vals =
                    dequantize_row16(qt.bits, &qt.tiles_host[off..off + row_bytes], codebook, 1.0);
                let k_base = tk * TILE_DIM;
                let valid = (k_in - k_base).min(TILE_DIM);
                for c in 0..valid {
                    acc += vals[c] * x_row[k_base + c];
                }
            }
            *out_slot = acc * scale;
        });
    }

    let out = Tensor::from_vec(y_f32, (m_rows, qt.n_out), &Device::Cpu)?;
    if orig_dtype != DType::F32 {
        out.to_dtype(orig_dtype)
    } else {
        Ok(out)
    }
}

/// Fused Hadamard-rotated trellis matmul `y = (x H) @ W_rot_hat^T`:
/// - Applies single-launch Metal `trellis_fwht` (or device `hadamard_fwht`) on activations `x`.
/// - Dispatches fused Metal decode matvec kernel for `M <= 4` on Apple Silicon Metal.
/// - Dispatches zero-materialization Metal tiled prefill GEMM for `M > 4` on Apple Silicon Metal.
/// - Dispatches fused CPU decode matvec for `M <= 4` on CPU.
/// - Falls back to rotated dequant + dense matmul on unsupported devices/dtypes.
pub fn trellis_matmul(x: &Tensor, qt: &TrellisQuantizedTensor) -> Result<Tensor> {
    let orig_dtype = x.dtype();
    let k_in = x.dim(D::Minus1)?;
    if k_in != qt.k_in {
        bail!(
            "trellis_matmul K mismatch: x has {k_in}, weight expects {}",
            qt.k_in
        );
    }

    let mut out_dims = x.dims().to_vec();
    *out_dims.last_mut().unwrap() = qt.n_out;
    let m_rows = x.elem_count() / k_in;
    if m_rows == 0 {
        return Tensor::zeros(out_dims, orig_dtype, x.device());
    }

    let x_2d = x.reshape((m_rows, k_in))?.contiguous()?;
    let x_rot = if let Some(ref signs) = qt.signs {
        apply_hadamard_rotation(&x_2d, signs, qt.hadamard_block, false)?
    } else {
        x_2d
    };

    let y_2d = match x_rot.device() {
        #[cfg(feature = "cuda")]
        Device::Cuda(_)
            if m_rows <= crate::trellis::cuda_ops::CUDA_DECODE_MAX_M
                && matches!(x_rot.dtype(), DType::F32 | DType::F16 | DType::BF16) =>
        {
            crate::trellis::cuda_ops::trellis_decode_mv_cuda(&x_rot, qt)?
        }
        #[cfg(feature = "cuda")]
        Device::Cuda(_) if matches!(x_rot.dtype(), DType::F32 | DType::F16 | DType::BF16) => {
            crate::trellis::cuda_ops::trellis_prefill_mm_cuda(&x_rot, qt)?
        }
        #[cfg(feature = "metal")]
        Device::Metal(_)
            if m_rows <= crate::trellis::metal_ops::METAL_DECODE_MAX_M
                && matches!(x_rot.dtype(), DType::F32 | DType::F16 | DType::BF16) =>
        {
            crate::trellis::metal_ops::trellis_decode_mv_metal(&x_rot, qt)?
        }
        #[cfg(feature = "metal")]
        Device::Metal(_) if matches!(x_rot.dtype(), DType::F32 | DType::F16 | DType::BF16) => {
            crate::trellis::metal_ops::trellis_prefill_mm_metal(&x_rot, qt)?
        }
        Device::Cpu if m_rows <= 4 => trellis_decode_mv_cpu(&x_rot, qt)?,
        _ => {
            // Prefill (M > 4) or generic device fallback: dequantize in rotated domain + GEMM.
            let w_rot_hat = trellis_dequantize_rotated(qt)?;
            let mm_dtype = if x_rot.device().is_cpu() {
                DType::F32
            } else if matches!(orig_dtype, DType::F16 | DType::BF16 | DType::F32) {
                orig_dtype
            } else {
                DType::F32
            };
            let x_mm = if x_rot.dtype() == mm_dtype {
                x_rot
            } else {
                x_rot.to_dtype(mm_dtype)?
            };
            let w_mm = if w_rot_hat.dtype() == mm_dtype {
                w_rot_hat
            } else {
                w_rot_hat.to_dtype(mm_dtype)?
            };
            let prod = x_mm.matmul(&w_mm.t()?)?;
            if prod.dtype() != orig_dtype {
                prod.to_dtype(orig_dtype)?
            } else {
                prod
            }
        }
    };

    y_2d.reshape(out_dims)
}
