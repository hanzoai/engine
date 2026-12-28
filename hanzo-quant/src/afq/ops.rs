#![allow(unused)]

use std::borrow::Cow;

use hanzo_ml::{backend::BackendStorage, DType, Result, Shape, Storage, Tensor, D};

#[cfg(feature = "metal")]
use hanzo_ml::MetalStorage;

#[cfg(feature = "cuda")]
use super::cuda_ops;
use super::{cpu_ops, AfqBits, AfqGroupSize};

#[cfg(feature = "metal")]
pub use super::metal_hc_ops::{
    metal_hc_combine, metal_hc_fused_decode_afq, metal_hc_gated_mean, metal_hc_silu_div,
    metal_hc_split_silu_div, metal_hc_stream_norm,
};
#[cfg(feature = "metal")]
pub use super::metal_moe_ops::{
    afq_gather_qmm_rhs_sorted, afq_gather_qmm_rhs_sorted_gate_up, afq_moe_down_weighted_decode,
    afq_moe_gate_up_silu_decode, metal_arg_sort_u32_1d, metal_moe_softmax_topk_renorm,
    metal_moe_weighted_reduce_add_shared, metal_moe_weighted_reduce_flat,
};

/// Zero-allocation borrow when `t` is already contiguous; otherwise copies once.
pub(super) fn ensure_contig<'a>(t: &'a Tensor) -> Result<Cow<'a, Tensor>> {
    if t.is_contiguous() {
        Ok(Cow::Borrowed(t))
    } else {
        Ok(Cow::Owned(t.contiguous()?))
    }
}

/// Zero-allocation borrow when `t` already has the target dtype and is contiguous.
/// Note: `Tensor::to_dtype` produces a fresh contiguous tensor, avoiding a trailing `.contiguous()`.
pub(super) fn ensure_contig_dtype<'a>(t: &'a Tensor, dtype: DType) -> Result<Cow<'a, Tensor>> {
    if t.dtype() == dtype {
        ensure_contig(t)
    } else {
        Ok(Cow::Owned(t.to_dtype(dtype)?))
    }
}

/// Returns `(w_q, scales, biases)`.
pub(crate) fn afq_quantize_op(
    w: &Tensor,
    group_size: AfqGroupSize,
    bits: AfqBits,
) -> Result<(Tensor, Tensor, Tensor)> {
    let group_size = group_size as usize;
    let bits = bits as usize;

    if w.rank() < 2 {
        hanzo_ml::bail!("AFQ quantize expects weight matrix of at least rank 2");
    }
    if w.dim(D::Minus1)? % group_size != 0 {
        hanzo_ml::bail!(
            "Last dim of weight matrix ({:?}) must be divisible by group size {group_size}.",
            w.dims()
        );
    }

    #[cfg(feature = "metal")]
    if w.device().is_metal() {
        let w_s = w.storage_and_layout().0;
        let Storage::Metal(w_s) = &*w_s else {
            hanzo_ml::bail!("expected metal")
        };
        let device = w_s.device();

        let encoder = device.command_encoder()?;
        encoder.set_label("afq-quantize");

        let mut wq_shape = w.dims().to_vec();
        *wq_shape.last_mut().unwrap() = w.dim(D::Minus1)? * bits / 32;
        let mut s_shape = w.dims().to_vec();
        *s_shape.last_mut().unwrap() = w.dim(D::Minus1)? / group_size;

        let output =
            device.new_buffer(wq_shape.iter().product(), DType::U32, "afq-quantize-output")?;
        let scales =
            device.new_buffer(s_shape.iter().product(), w.dtype(), "afq-quantize-scales")?;
        let biases =
            device.new_buffer(s_shape.iter().product(), w.dtype(), "afq-quantize-biases")?;

        crate::metal_kernels::call_affine_quantize(
            device.device(),
            &encoder,
            &crate::metal_kernels::Kernels::new(),
            w.dtype(),
            w_s.buffer(),
            w.layout().start_offset() * w_s.dtype().size_in_bytes(),
            w.dims(),
            w.stride(),
            &output,
            &wq_shape,
            &scales,
            &biases,
            false,
            group_size,
            bits,
        )
        .map_err(hanzo_ml::Error::wrap)?;

        let output = Tensor::from((
            Storage::Metal(MetalStorage::new(
                output,
                device.clone(),
                wq_shape.iter().product(),
                DType::U32,
            )),
            Shape::from(wq_shape),
        ));
        let scales = Tensor::from((
            Storage::Metal(MetalStorage::new(
                scales,
                device.clone(),
                s_shape.iter().product(),
                w.dtype(),
            )),
            Shape::from(s_shape.clone()),
        ));
        let biases = Tensor::from((
            Storage::Metal(MetalStorage::new(
                biases,
                device.clone(),
                s_shape.iter().product(),
                w.dtype(),
            )),
            Shape::from(s_shape),
        ));

        return Ok((output, scales, biases));
    }
    #[cfg(feature = "cuda")]
    if w.device().is_cuda() {
        return cuda_ops::afq_quantize_op(w, group_size, bits);
    }

    cpu_ops::afq_quantize_op(w, group_size, bits)
}

pub fn afq_dequantize_op(
    w_q: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    group_size: AfqGroupSize,
    bits: AfqBits,
) -> Result<Tensor> {
    let group_size = group_size as usize;
    let bits = bits as usize;

    if w_q.rank() < 2 || scales.rank() < 2 || biases.rank() < 2 {
        hanzo_ml::bail!("AFQ dequantize expects all matrices of at least rank 2");
    }

    #[cfg(feature = "metal")]
    if w_q.device().is_metal() {
        let wq_s = w_q.storage_and_layout().0;
        let Storage::Metal(wq_s) = &*wq_s else {
            hanzo_ml::bail!("expected metal")
        };
        let s_s = scales.storage_and_layout().0;
        let Storage::Metal(s_s) = &*s_s else {
            hanzo_ml::bail!("expected metal")
        };
        let b_s = biases.storage_and_layout().0;
        let Storage::Metal(b_s) = &*b_s else {
            hanzo_ml::bail!("expected metal")
        };

        let device = wq_s.device();
        let encoder = device.command_encoder()?;
        encoder.set_label("afq-dequantize");

        let out_size = w_q.dim(D::Minus1)? * 32 / bits;
        let mut w_shape = w_q.dims().to_vec();
        *w_shape.last_mut().unwrap() = out_size;

        if out_size != scales.dim(D::Minus1)? * group_size
            || out_size != biases.dim(D::Minus1)? * group_size
        {
            hanzo_ml::bail!(
                "Scales and biases do not match the matrix given dequantization parameters."
            );
        }

        let output = device.new_buffer(
            w_shape.iter().product(),
            scales.dtype(),
            "afq-dequantize-output",
        )?;

        assert_eq!(w_q.layout().start_offset(), 0);
        assert_eq!(scales.layout().start_offset(), 0);
        assert_eq!(biases.layout().start_offset(), 0);
        crate::metal_kernels::call_affine_quantize(
            device.device(),
            &encoder,
            &crate::metal_kernels::Kernels::new(),
            scales.dtype(),
            wq_s.buffer(),
            w_q.layout().start_offset() * wq_s.dtype().size_in_bytes(),
            w_q.dims(),
            w_q.stride(),
            &output,
            &w_shape,
            s_s.buffer(),
            b_s.buffer(),
            true,
            group_size,
            bits,
        )
        .map_err(hanzo_ml::Error::wrap)?;

        let output = Tensor::from((
            Storage::Metal(MetalStorage::new(
                output,
                device.clone(),
                w_shape.iter().product(),
                scales.dtype(),
            )),
            Shape::from(w_shape),
        ));

        return Ok(output);
    }
    #[cfg(feature = "cuda")]
    if w_q.device().is_cuda() {
        return cuda_ops::afq_dequantize_op(w_q, scales, biases, group_size, bits);
    }

    cpu_ops::afq_dequantize_op(w_q, scales, biases, group_size, bits)
}

fn make_dummy_indices(x: &Tensor) -> Result<Tensor> {
    let x_batches = x
        .dims()
        .iter()
        .take(x.rank() - 2)
        .copied()
        .collect::<Vec<_>>();
    let count: usize = x_batches.iter().product();
    if count == 1 && x.device().is_metal() {
        static ZERO_U32: std::sync::OnceLock<Tensor> = std::sync::OnceLock::new();
        let z = ZERO_U32
            .get_or_init(|| Tensor::zeros((1,), DType::U32, x.device()).expect("metal zero u32"));
        if z.device().same_device(x.device()) {
            return z.reshape(x_batches);
        }
    }
    Tensor::arange(0u32, count as u32, x.device())?.reshape(x_batches)
}

/// The indices `lhs_indices` and `rhs_indices` contain flat indices along the batch dimensions
/// (all but the last two dimensions) of `x` and `w` respectively.
#[allow(clippy::too_many_arguments)]
pub(crate) fn afq_mm_op(
    x: &Tensor,
    w: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    lhs_indices: Option<&Tensor>,
    rhs_indices: Option<&Tensor>,
    group_size: AfqGroupSize,
    bits: AfqBits,
    transpose: bool,
) -> Result<Tensor> {
    let group_size = group_size as usize;
    let bits = bits as usize;

    let w_outer_dims = {
        if w.dtype() != DType::U32 {
            hanzo_ml::bail!("AFQ weight matrix must be u32");
        }
        if scales.dims() != biases.dims() {
            hanzo_ml::bail!("Scales and biases should have the same shapes");
        }
        if w.dim(D::Minus1)? * 32 / bits != scales.dim(D::Minus1)? * group_size {
            hanzo_ml::bail!("Last dims of w and scales must be compatible.");
        }

        let x_inner_dims = x.dim(D::Minus1)?;
        let w_inner_dims = if transpose {
            w.dim(D::Minus1)? * 32 / bits
        } else {
            w.dim(D::Minus2)?
        };
        let w_outer_dims = if transpose {
            w.dim(D::Minus2)?
        } else {
            w.dim(D::Minus1)? * 32 / bits
        };

        if w_inner_dims != x_inner_dims {
            hanzo_ml::bail!(
                "w inner dims ({:?}) must match x inner dims ({:?}). transpose={transpose}",
                w.dims(),
                x.dims()
            );
        }

        w_outer_dims
    };

    #[cfg(feature = "metal")]
    if x.device().is_metal() {
        let w_s = w.storage_and_layout().0;
        let Storage::Metal(w_s) = &*w_s else {
            hanzo_ml::bail!("expected metal")
        };
        let s_s = scales.storage_and_layout().0;
        let Storage::Metal(s_s) = &*s_s else {
            hanzo_ml::bail!("expected metal")
        };
        let b_s = biases.storage_and_layout().0;
        let Storage::Metal(b_s) = &*b_s else {
            hanzo_ml::bail!("expected metal")
        };

        let device = w_s.device();

        assert_eq!(w.layout().start_offset(), 0);
        assert_eq!(scales.layout().start_offset(), 0);
        assert_eq!(biases.layout().start_offset(), 0);

        let (output, out_shape) = if lhs_indices.is_some() || rhs_indices.is_some() {
            let x_s = x.storage_and_layout().0;
            let Storage::Metal(x_s) = &*x_s else {
                hanzo_ml::bail!("expected metal")
            };
            let mut lhs_indices = match lhs_indices {
                Some(li) => Cow::Borrowed(li),
                None => Cow::Owned(make_dummy_indices(x)?),
            };
            let mut rhs_indices = match rhs_indices {
                Some(ri) => Cow::Borrowed(ri),
                None => Cow::Owned(make_dummy_indices(w)?),
            };
            assert_eq!(lhs_indices.layout().start_offset(), 0);
            assert_eq!(rhs_indices.layout().start_offset(), 0);
            if lhs_indices.dtype() != DType::U32 || rhs_indices.dtype() != DType::U32 {
                hanzo_ml::bail!("lhs and rhs indices must be u32.")
            }
            if lhs_indices.shape() != rhs_indices.shape() {
                let shape = lhs_indices
                    .shape()
                    .broadcast_shape_binary_op(rhs_indices.shape(), "afq-qmm")?;
                if lhs_indices.shape() != &shape {
                    lhs_indices = Cow::Owned(lhs_indices.broadcast_as(shape.clone())?);
                }
                if rhs_indices.shape() != &shape {
                    rhs_indices = Cow::Owned(rhs_indices.broadcast_as(shape)?);
                }
            }

            let li_s = lhs_indices.storage_and_layout().0;
            let Storage::Metal(li_s) = &*li_s else {
                hanzo_ml::bail!("expected metal")
            };
            let ri_s = rhs_indices.storage_and_layout().0;
            let Storage::Metal(ri_s) = &*ri_s else {
                hanzo_ml::bail!("expected metal")
            };

            let mut out_shape = lhs_indices.dims().to_vec();
            out_shape.push(x.dim(D::Minus2)?);
            out_shape.push(w_outer_dims);

            let encoder = device.command_encoder()?;
            encoder.set_label("afq-qmm");

            let output =
                device.new_buffer(out_shape.iter().product(), scales.dtype(), "afq-qmm-output")?;

            crate::metal_kernels::call_afq_qmm(
                device.device(),
                &encoder,
                &crate::metal_kernels::Kernels::new(),
                scales.dtype(),
                x_s.buffer(),
                x.layout().start_offset() * x.dtype().size_in_bytes(),
                x.dims(),
                x.stride(),
                w_s.buffer(),
                w.dims(),
                w.stride(),
                s_s.buffer(),
                scales.stride(),
                b_s.buffer(),
                biases.stride(),
                &output,
                &out_shape,
                Some((li_s.buffer(), ri_s.buffer())),
                Some(lhs_indices.dims()),
                Some((lhs_indices.stride(), rhs_indices.stride())),
                transpose,
                bits,
                group_size,
            )
            .map_err(hanzo_ml::Error::wrap)?;

            (output, out_shape)
        } else {
            // Non-batched / split-K Metal AFQ kernels require row-contiguous x;
            // `ensure_contig` is a zero-copy borrow when x is already contiguous.
            let x_c = if x.rank() == 2 {
                ensure_contig(x)?
            } else {
                Cow::Borrowed(x)
            };
            let x_s = x_c.storage_and_layout().0;
            let Storage::Metal(x_s) = &*x_s else {
                hanzo_ml::bail!("expected metal")
            };
            let mut out_shape = x_c.dims().to_vec();
            *out_shape.last_mut().unwrap() = w_outer_dims;

            // Split-K (rank-2 prefill only): for M <= 8 decode, `call_afq_qmm` dispatches
            // directly to `affine_qmv_fast` / `qmv_quad`, avoiding a 32x32 GEMM + sum(0) pass.
            if transpose && x_c.rank() == 2 && x_c.dim(0)? > 8 {
                let m_outer = x_c.dim(0)?;
                let n_out = w_outer_dims;
                let k_in = x_c.dim(1)?;
                const BM: usize = 32;
                const BN: usize = 32;
                const TARGET_TGS: usize = 512;
                let n_tiles = n_out.div_ceil(BN);
                let m_tiles = m_outer.div_ceil(BM);
                let current_tgs = n_tiles * m_tiles;
                let mut split_k = (TARGET_TGS / current_tgs.max(1)).max(1);
                if k_in == 0 || group_size == 0 {
                    split_k = 1;
                } else {
                    split_k = split_k.min(k_in / group_size);
                    while split_k > 1 && k_in % (split_k * group_size) != 0 {
                        split_k -= 1;
                    }
                }
                if split_k >= 2 {
                    let intermediate_elems = split_k * m_outer * n_out;
                    let intermediate = device.new_buffer(
                        intermediate_elems,
                        scales.dtype(),
                        "afq-qmm-splitk-intermediate",
                    )?;
                    let encoder = device.command_encoder()?;
                    encoder.set_label("afq-qmm-splitk");
                    crate::metal_kernels::call_afq_qmm_splitk(
                        device.device(),
                        &encoder,
                        &crate::metal_kernels::Kernels::new(),
                        scales.dtype(),
                        x_s.buffer(),
                        x_c.layout().start_offset() * x_c.dtype().size_in_bytes(),
                        w_s.buffer(),
                        s_s.buffer(),
                        b_s.buffer(),
                        &intermediate,
                        m_outer,
                        n_out,
                        k_in,
                        split_k,
                        bits,
                        group_size,
                    )
                    .map_err(hanzo_ml::Error::wrap)?;
                    drop(encoder);

                    let intermediate_tensor = Tensor::from((
                        Storage::Metal(MetalStorage::new(
                            intermediate,
                            device.clone(),
                            intermediate_elems,
                            scales.dtype(),
                        )),
                        Shape::from(vec![split_k, m_outer, n_out]),
                    ));
                    return intermediate_tensor.sum(0);
                }
            }

            let encoder = device.command_encoder()?;
            encoder.set_label("afq-qmm");

            let output =
                device.new_buffer(out_shape.iter().product(), scales.dtype(), "afq-qmm-output")?;

            crate::metal_kernels::call_afq_qmm(
                device.device(),
                &encoder,
                &crate::metal_kernels::Kernels::new(),
                scales.dtype(),
                x_s.buffer(),
                x_c.layout().start_offset() * x_c.dtype().size_in_bytes(),
                x_c.dims(),
                x_c.stride(),
                w_s.buffer(),
                w.dims(),
                w.stride(),
                s_s.buffer(),
                scales.stride(),
                b_s.buffer(),
                biases.stride(),
                &output,
                &out_shape,
                None,
                None,
                None,
                transpose,
                bits,
                group_size,
            )
            .map_err(hanzo_ml::Error::wrap)?;

            (output, out_shape)
        };

        let output = Tensor::from((
            Storage::Metal(MetalStorage::new(
                output,
                device.clone(),
                out_shape.iter().product(),
                scales.dtype(),
            )),
            Shape::from(out_shape),
        ));

        return Ok(output);
    }
    #[cfg(feature = "cuda")]
    if x.device().is_cuda() {
        return cuda_ops::afq_mm_op(
            x,
            w,
            scales,
            biases,
            lhs_indices,
            rhs_indices,
            group_size,
            bits,
            transpose,
        );
    }

    cpu_ops::afq_mm_op(
        x,
        w,
        scales,
        biases,
        lhs_indices,
        rhs_indices,
        group_size,
        bits,
        transpose,
    )
}
