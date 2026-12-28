//! CUDA backend for AFQ quantize, dequantize, and fused matmul.

use half::{bf16, f16};
use hanzo_ml::{
    cuda::cudarc::driver::DevicePtr, CudaStorage, DType, Result, Shape, Storage, Tensor, D,
};

use super::cpu_ops;
use crate::afq::ffi;

/// CUDA-accelerated AFQ quantization.
pub(crate) fn afq_quantize_op(
    w: &Tensor,
    group_size: usize,
    bits: usize,
) -> Result<(Tensor, Tensor, Tensor)> {
    if bits == 40 {
        hanzo_ml::bail!("mxfp4 quantization is not supported on CUDA backend");
    }
    if bits == 3 || bits == 6 {
        return cpu_ops::afq_quantize_op(w, group_size, bits);
    }

    let dev = crate::utils::get_cuda_device(w)?;
    let (rows, cols) = (
        w.dims().iter().take(w.rank() - 1).product::<usize>(),
        w.dim(D::Minus1)?,
    );
    let packed_cols = cols * bits / 32;
    let groups_per_row = cols / group_size;

    let w_q_shape: Vec<usize> = {
        let mut s = w.dims().to_vec();
        *s.last_mut().unwrap() = packed_cols;
        s
    };
    let s_shape: Vec<usize> = {
        let mut s = w.dims().to_vec();
        *s.last_mut().unwrap() = groups_per_row;
        s
    };

    macro_rules! launch_quant {
        ($ty:ty, $suffix:ident) => {{
            let w_q_buf = unsafe { dev.alloc::<u32>(rows * packed_cols)? };
            let scales_buf = unsafe { dev.alloc::<$ty>(rows * groups_per_row)? };
            let biases_buf = unsafe { dev.alloc::<$ty>(rows * groups_per_row)? };

            let (w_s, _) = w.storage_and_layout();
            let Storage::Cuda(w_s) = &*w_s else {
                hanzo_ml::bail!("Expected CUDA storage");
            };
            let (w_ptr, _w_guard) =
                crate::utils::slice_ptr(w_s.as_cuda_slice::<$ty>()?, w.layout().start_offset());
            let (wq_ptr, wq_guard) = w_q_buf.device_ptr(w_q_buf.stream());
            let (s_ptr, s_guard) = scales_buf.device_ptr(scales_buf.stream());
            let (b_ptr, b_guard) = biases_buf.device_ptr(biases_buf.stream());

            macro_rules! call_q {
                ($b:literal, $gs:literal) => {
                    paste::paste! {
                        ffi::[<afq_quantize_ $b bit_gs $gs _ $suffix>](
                            w_ptr as *const $ty,
                            wq_ptr as *mut u32,
                            s_ptr as *mut $ty,
                            b_ptr as *mut $ty,
                            rows as i32,
                            cols as i32,
                        )
                    }
                };
            }

            unsafe {
                match (bits, group_size) {
                    (2, 32) => call_q!(2, 32),
                    (2, 64) => call_q!(2, 64),
                    (2, 128) => call_q!(2, 128),
                    (4, 32) => call_q!(4, 32),
                    (4, 64) => call_q!(4, 64),
                    (4, 128) => call_q!(4, 128),
                    (8, 32) => call_q!(8, 32),
                    (8, 64) => call_q!(8, 64),
                    (8, 128) => call_q!(8, 128),
                    _ => hanzo_ml::bail!(
                        "Unsupported bits/group_size combination: {bits}/{group_size}"
                    ),
                }
            }
            drop(wq_guard);
            drop(s_guard);
            drop(b_guard);

            let w_q = Tensor::from((
                Storage::Cuda(CudaStorage::wrap_cuda_slice(w_q_buf, dev.clone())),
                Shape::from(w_q_shape),
            ));
            let scales = Tensor::from((
                Storage::Cuda(CudaStorage::wrap_cuda_slice(scales_buf, dev.clone())),
                Shape::from(s_shape.clone()),
            ));
            let biases = Tensor::from((
                Storage::Cuda(CudaStorage::wrap_cuda_slice(biases_buf, dev.clone())),
                Shape::from(s_shape),
            ));
            Ok((w_q, scales, biases))
        }};
    }

    match w.dtype() {
        DType::F16 => launch_quant!(f16, f16),
        DType::F32 => launch_quant!(f32, f32),
        DType::BF16 => launch_quant!(bf16, bf16),
        other => hanzo_ml::bail!("Unsupported dtype for AFQ CUDA quantization: {other:?}"),
    }
}

/// CUDA-accelerated AFQ dequantization.
pub(crate) fn afq_dequantize_op(
    w_q: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    group_size: usize,
    bits: usize,
) -> Result<Tensor> {
    if bits == 40 {
        hanzo_ml::bail!("mxfp4 dequantization is not supported on CUDA backend");
    }

    let dev = crate::utils::get_cuda_device(w_q)?;
    let rows = w_q.dims().iter().take(w_q.rank() - 1).product::<usize>();
    let groups_per_row = scales.dim(D::Minus1)?;
    let cols = groups_per_row * group_size;

    let out_shape: Vec<usize> = {
        let mut s = w_q.dims().to_vec();
        *s.last_mut().unwrap() = cols;
        s
    };

    let (wq_s, _) = w_q.storage_and_layout();
    let Storage::Cuda(wq_s) = &*wq_s else {
        hanzo_ml::bail!("Expected CUDA storage");
    };
    let (s_s, _) = scales.storage_and_layout();
    let Storage::Cuda(s_s) = &*s_s else {
        hanzo_ml::bail!("Expected CUDA storage");
    };
    let (b_s, _) = biases.storage_and_layout();
    let Storage::Cuda(b_s) = &*b_s else {
        hanzo_ml::bail!("Expected CUDA storage");
    };

    let (wq_ptr, _wq_guard) =
        crate::utils::slice_ptr(wq_s.as_cuda_slice::<u32>()?, w_q.layout().start_offset());

    macro_rules! launch_dequant {
        ($ty:ty, $suffix:ident) => {{
            let output_buf = unsafe { dev.alloc::<$ty>(rows * cols)? };
            let (s_ptr, _s_guard) = crate::utils::slice_ptr(
                s_s.as_cuda_slice::<$ty>()?,
                scales.layout().start_offset(),
            );
            let (b_ptr, _b_guard) = crate::utils::slice_ptr(
                b_s.as_cuda_slice::<$ty>()?,
                biases.layout().start_offset(),
            );
            let (out_ptr, out_guard) = output_buf.device_ptr(output_buf.stream());

            macro_rules! call_dq {
                ($b:literal, $gs:literal, $wty:ty) => {
                    paste::paste! {
                        ffi::[<afq_dequantize_ $b bit_gs $gs _ $suffix>](
                            wq_ptr as *const $wty,
                            s_ptr as *const $ty,
                            b_ptr as *const $ty,
                            out_ptr as *mut $ty,
                            rows as i32,
                            cols as i32,
                        )
                    }
                };
            }

            unsafe {
                match (bits, group_size) {
                    (2, 32) => call_dq!(2, 32, u32),
                    (2, 64) => call_dq!(2, 64, u32),
                    (2, 128) => call_dq!(2, 128, u32),
                    (3, 32) => call_dq!(3, 32, u8),
                    (3, 64) => call_dq!(3, 64, u8),
                    (3, 128) => call_dq!(3, 128, u8),
                    (4, 32) => call_dq!(4, 32, u32),
                    (4, 64) => call_dq!(4, 64, u32),
                    (4, 128) => call_dq!(4, 128, u32),
                    (6, 32) => call_dq!(6, 32, u8),
                    (6, 64) => call_dq!(6, 64, u8),
                    (6, 128) => call_dq!(6, 128, u8),
                    (8, 32) => call_dq!(8, 32, u32),
                    (8, 64) => call_dq!(8, 64, u32),
                    (8, 128) => call_dq!(8, 128, u32),
                    _ => hanzo_ml::bail!(
                        "Unsupported bits/group_size combination: {bits}/{group_size}"
                    ),
                }
            }
            drop(out_guard);

            Ok(Tensor::from((
                Storage::Cuda(CudaStorage::wrap_cuda_slice(output_buf, dev.clone())),
                Shape::from(out_shape),
            )))
        }};
    }

    match scales.dtype() {
        DType::F16 => launch_dequant!(f16, f16),
        DType::F32 => launch_dequant!(f32, f32),
        DType::BF16 => launch_dequant!(bf16, bf16),
        other => hanzo_ml::bail!("Unsupported dtype for AFQ CUDA dequantization: {other:?}"),
    }
}

/// CUDA-accelerated AFQ fused matmul.
#[allow(clippy::too_many_arguments)]
pub(crate) fn afq_mm_op(
    x: &Tensor,
    w: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    lhs_indices: Option<&Tensor>,
    rhs_indices: Option<&Tensor>,
    group_size: usize,
    bits: usize,
    transpose: bool,
) -> Result<Tensor> {
    if bits == 40 {
        hanzo_ml::bail!("mxfp4 matmul is not supported on CUDA backend");
    }

    if lhs_indices.is_some() || rhs_indices.is_some() {
        let w_dequant =
            afq_dequantize_op(w, scales, biases, group_size, bits)?.to_dtype(x.dtype())?;
        if let Some(ids) = rhs_indices {
            let flat_ids = ids.flatten_all()?.to_dtype(DType::U32)?;
            let mut sel_shape = ids.dims().to_vec();
            let (rows, cols) = (w_dequant.dim(D::Minus2)?, w_dequant.dim(D::Minus1)?);
            sel_shape.push(rows);
            sel_shape.push(cols);
            let w_sel = w_dequant.index_select(&flat_ids, 0)?.reshape(sel_shape)?;
            return if transpose {
                x.broadcast_matmul(&w_sel.transpose(D::Minus1, D::Minus2)?)
            } else {
                x.broadcast_matmul(&w_sel)
            };
        }
        return if transpose {
            x.broadcast_matmul(&w_dequant.t()?)
        } else {
            x.broadcast_matmul(&w_dequant)
        };
    }

    if !transpose {
        let w_dequant =
            afq_dequantize_op(w, scales, biases, group_size, bits)?.to_dtype(x.dtype())?;
        return x.broadcast_matmul(&w_dequant);
    }

    let dev = crate::utils::get_cuda_device(x)?;
    let x_rank = x.rank();
    let (m, k) = (
        x.dims().iter().take(x_rank - 1).product::<usize>(),
        x.dim(D::Minus1)?,
    );
    let n = w.dim(D::Minus2)?;
    let actual_k = scales.dim(D::Minus1)? * group_size;

    if k != actual_k {
        hanzo_ml::bail!(
            "x inner dim ({k}) does not match w inner dim ({actual_k}) for transposed matmul"
        );
    }

    let out_shape: Vec<usize> = {
        let mut s = x.dims().to_vec();
        *s.last_mut().unwrap() = n;
        s
    };

    let (x_s, _) = x.storage_and_layout();
    let Storage::Cuda(x_s) = &*x_s else {
        hanzo_ml::bail!("Expected CUDA storage");
    };
    let (w_s, _) = w.storage_and_layout();
    let Storage::Cuda(w_s) = &*w_s else {
        hanzo_ml::bail!("Expected CUDA storage");
    };
    let (s_s, _) = scales.storage_and_layout();
    let Storage::Cuda(s_s) = &*s_s else {
        hanzo_ml::bail!("Expected CUDA storage");
    };
    let (b_s, _) = biases.storage_and_layout();
    let Storage::Cuda(b_s) = &*b_s else {
        hanzo_ml::bail!("Expected CUDA storage");
    };

    let (wq_ptr, _wq_guard) =
        crate::utils::slice_ptr(w_s.as_cuda_slice::<u32>()?, w.layout().start_offset());

    const QMM_MIN_M: usize = 32;
    let use_qmm = m >= QMM_MIN_M;

    macro_rules! launch_afq_gemm {
        ($ty:ty, $suffix:ident) => {{
            let output_buf = unsafe { dev.alloc::<$ty>(m * n)? };
            let (x_ptr, _x_guard) =
                crate::utils::slice_ptr(x_s.as_cuda_slice::<$ty>()?, x.layout().start_offset());
            let (s_ptr, _s_guard) = crate::utils::slice_ptr(
                s_s.as_cuda_slice::<$ty>()?,
                scales.layout().start_offset(),
            );
            let (b_ptr, _b_guard) = crate::utils::slice_ptr(
                b_s.as_cuda_slice::<$ty>()?,
                biases.layout().start_offset(),
            );
            let (out_ptr, out_guard) = output_buf.device_ptr(output_buf.stream());

            macro_rules! call_pow2 {
                ($b:literal, $gs:literal) => {
                    paste::paste! {
                        if use_qmm {
                            ffi::[<afq_qmm_ $b bit_gs $gs _ $suffix>](
                                x_ptr as *const $ty,
                                wq_ptr as *const u32,
                                s_ptr as *const $ty,
                                b_ptr as *const $ty,
                                out_ptr as *mut $ty,
                                m as i32,
                                n as i32,
                                k as i32,
                            )
                        } else {
                            ffi::[<afq_qmv_ $b bit_gs $gs _ $suffix>](
                                x_ptr as *const $ty,
                                wq_ptr as *const u32,
                                s_ptr as *const $ty,
                                b_ptr as *const $ty,
                                out_ptr as *mut $ty,
                                m as i32,
                                n as i32,
                                k as i32,
                            )
                        }
                    }
                };
            }

            macro_rules! call_nonpow2 {
                ($b:literal, $gs:literal) => {
                    paste::paste! {
                        ffi::[<afq_qmv_ $b bit_gs $gs _ $suffix>](
                            x_ptr as *const $ty,
                            wq_ptr as *const u8,
                            s_ptr as *const $ty,
                            b_ptr as *const $ty,
                            out_ptr as *mut $ty,
                            m as i32,
                            n as i32,
                            k as i32,
                        )
                    }
                };
            }

            unsafe {
                match (bits, group_size) {
                    (2, 32) => call_pow2!(2, 32),
                    (2, 64) => call_pow2!(2, 64),
                    (2, 128) => call_pow2!(2, 128),
                    (3, 32) => call_nonpow2!(3, 32),
                    (3, 64) => call_nonpow2!(3, 64),
                    (3, 128) => call_nonpow2!(3, 128),
                    (4, 32) => call_pow2!(4, 32),
                    (4, 64) => call_pow2!(4, 64),
                    (4, 128) => call_pow2!(4, 128),
                    (6, 32) => call_nonpow2!(6, 32),
                    (6, 64) => call_nonpow2!(6, 64),
                    (6, 128) => call_nonpow2!(6, 128),
                    (8, 32) => call_pow2!(8, 32),
                    (8, 64) => call_pow2!(8, 64),
                    (8, 128) => call_pow2!(8, 128),
                    _ => hanzo_ml::bail!(
                        "Unsupported bits/group_size combination: {bits}/{group_size}"
                    ),
                }
            }
            drop(out_guard);

            Ok(Tensor::from((
                Storage::Cuda(CudaStorage::wrap_cuda_slice(output_buf, dev.clone())),
                Shape::from(out_shape),
            )))
        }};
    }

    match x.dtype() {
        DType::F16 => launch_afq_gemm!(f16, f16),
        DType::F32 => launch_afq_gemm!(f32, f32),
        DType::BF16 => launch_afq_gemm!(bf16, bf16),
        other => hanzo_ml::bail!("Unsupported dtype for AFQ CUDA matmul: {other:?}"),
    }
}
