//! Portable CPU fallback backend for AFQ quantize, dequantize, and matmul.

use hanzo_ml::{DType, Result, Tensor, D};

/// Simple scalar (reference) quantiser: per-`group_size` affine.
pub(crate) fn afq_quantize_op(
    w: &Tensor,
    group_size: usize,
    bits: usize,
) -> Result<(Tensor, Tensor, Tensor)> {
    if bits == 40 {
        hanzo_ml::bail!("mxfp4 quantization is only supported on Metal backend");
    }
    let device = w.device().clone();
    let levels = ((1u32 << bits) - 1) as f32;

    let w_vec = w.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
    let inner = w.dim(D::Minus1)?;
    let outer = w_vec.len() / inner;

    let packed_row = inner * bits / 32;
    let groups_per_row = inner / group_size;

    let mut q_codes = vec![0u32; outer * packed_row];
    let mut scales = vec![0f32; outer * groups_per_row];
    let mut biases = vec![0f32; outer * groups_per_row];

    for row in 0..outer {
        for g in 0..groups_per_row {
            let base = row * inner + g * group_size;
            let slice = &w_vec[base..base + group_size];
            let (min_v, max_v) = slice
                .iter()
                .fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
            let scale = if (max_v - min_v).abs() < 1e-12 {
                1.0
            } else {
                (max_v - min_v) / levels
            };
            let bias = min_v;
            scales[row * groups_per_row + g] = scale;
            biases[row * groups_per_row + g] = bias;

            for i in 0..group_size {
                let j = g * group_size + i;
                let bit_off = j * bits;
                let word_id = bit_off / 32;
                let shift = bit_off % 32;

                let q_mask = (1u32 << bits) - 1;
                let q_val = ((w_vec[base + i] - bias) / scale)
                    .round()
                    .clamp(0.0, levels) as u32
                    & q_mask;

                let row_base = row * packed_row;
                q_codes[row_base + word_id] |= q_val << shift;
                if shift + bits > 32 {
                    q_codes[row_base + word_id + 1] |= q_val >> (32 - shift);
                }
            }
        }
    }

    let w_q = Tensor::from_vec(
        q_codes,
        {
            let mut d = w.dims().to_vec();
            *d.last_mut().unwrap() = packed_row;
            d
        },
        &device,
    )?
    .to_dtype(DType::U32)?;
    let sc = Tensor::from_vec(
        scales,
        {
            let mut d = w.dims().to_vec();
            *d.last_mut().unwrap() = groups_per_row;
            d
        },
        &device,
    )?
    .to_dtype(w.dtype())?;
    let bs = Tensor::from_vec(
        biases,
        {
            let mut d = w.dims().to_vec();
            *d.last_mut().unwrap() = groups_per_row;
            d
        },
        &device,
    )?
    .to_dtype(w.dtype())?;
    Ok((w_q, sc, bs))
}

/// Scalar de-quantiser (inverse of `afq_quantize_op`).
pub(crate) fn afq_dequantize_op(
    w_q: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    group_size: usize,
    bits: usize,
) -> Result<Tensor> {
    if bits == 40 {
        hanzo_ml::bail!("mxfp4 dequantization is only supported on Metal backend");
    }
    let device = w_q.device().clone();
    let codes = w_q.flatten_all()?.to_vec1::<u32>()?;
    let sc = scales
        .flatten_all()?
        .to_dtype(DType::F32)?
        .to_vec1::<f32>()?;
    let bs = biases
        .flatten_all()?
        .to_dtype(DType::F32)?
        .to_vec1::<f32>()?;

    let packed_row = w_q.dim(D::Minus1)?;
    let outer = codes.len() / packed_row;
    let inner = packed_row * 32 / bits;
    let groups_per_row = inner / group_size;

    let mut out = vec![0f32; outer * inner];
    for row in 0..outer {
        for g in 0..groups_per_row {
            let scale = sc[row * groups_per_row + g];
            let bias = bs[row * groups_per_row + g];
            for i in 0..group_size {
                let j = g * group_size + i;
                let bit_off = j * bits;
                let word_id = bit_off / 32;
                let shift = bit_off % 32;

                let row_base = row * packed_row;
                let mask = (1u32 << bits) - 1;
                let mut q = (codes[row_base + word_id] >> shift) & mask;
                if shift + bits > 32 {
                    q |= (codes[row_base + word_id + 1] << (32 - shift)) & mask;
                }

                out[row * inner + j] = bias + q as f32 * scale;
            }
        }
    }

    Tensor::from_vec(
        out,
        {
            let mut d = w_q.dims().to_vec();
            *d.last_mut().unwrap() = inner;
            d
        },
        &device,
    )?
    .to_dtype(scales.dtype())
}

/// Reference matmul after full de-quantisation. Handles 2-D and indexed MoE tensors.
#[allow(clippy::too_many_arguments)]
pub(crate) fn afq_mm_op(
    x: &Tensor,
    w: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    _lhs_indices: Option<&Tensor>,
    rhs_indices: Option<&Tensor>,
    group_size: usize,
    bits: usize,
    transpose: bool,
) -> Result<Tensor> {
    if bits == 40 {
        hanzo_ml::bail!("mxfp4 matmul is only supported on Metal backend");
    }
    let w_f32 = afq_dequantize_op(w, scales, biases, group_size, bits)?.to_dtype(x.dtype())?;
    if let Some(ids) = rhs_indices {
        let flat_ids = ids.flatten_all()?.to_dtype(DType::U32)?;
        let mut sel_shape = ids.dims().to_vec();
        let (rows, cols) = (w_f32.dim(D::Minus2)?, w_f32.dim(D::Minus1)?);
        sel_shape.push(rows);
        sel_shape.push(cols);
        let w_sel = w_f32.index_select(&flat_ids, 0)?.reshape(sel_shape)?;
        return if transpose {
            x.broadcast_matmul(&w_sel.transpose(D::Minus1, D::Minus2)?)
        } else {
            x.broadcast_matmul(&w_sel)
        };
    }
    if transpose {
        x.broadcast_matmul(&w_f32.t()?)
    } else {
        x.broadcast_matmul(&w_f32)
    }
}
