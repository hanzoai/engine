//! Native CUDA dispatch for `oQh v2` Hadamard-Trellis FWHT and warp-cooperative
//! 16x16 tile decode matvec (`M <= 8`, `B3`/`B3_5`/`B4`/`B6`, `F32`/`F16`/`BF16`).

use std::ffi::c_void;

use half::{bf16, f16};
use hanzo_ml::{
    bail, cuda::cudarc::driver::sys::CUstream, CudaDevice, CudaStorage, DType, Device, Result,
    Shape, Storage, Tensor, D,
};

use crate::trellis::ops::TrellisQuantizedTensor;
use crate::utils::slice_ptr;

/// Maximum batch size `M` dispatched to the fused CUDA decode matvec kernel.
/// Larger batches (`M > 8`, prefill) fall back to rotated dequant + CUDA GEMM.
pub const CUDA_DECODE_MAX_M: usize = 8;

/// Returns true if `block_size` is handled directly by `hanzo_trellis_fwht`.
#[inline]
pub const fn supports_cuda_fwht_block(block_size: usize) -> bool {
    matches!(block_size, 16 | 32 | 64 | 128 | 256)
}

extern "C" {
    fn hanzo_trellis_fwht(
        x: *const c_void,
        signs: *const f32,
        out: *mut c_void,
        m: i32,
        k: i32,
        block_size: i32,
        dtype_code: i32,
        stream: CUstream,
    );

    fn hanzo_trellis_decode_mv(
        x: *const c_void,
        packed: *const u8,
        row_scales: *const f32,
        codebook: *const f32,
        out: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        bits_mode: i32,
        dtype_code: i32,
        stream: CUstream,
    );
}

#[inline]
fn dtype_code(dtype: DType) -> Result<i32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        DType::BF16 => Ok(2),
        other => bail!("trellis CUDA kernel unsupported dtype {other:?}"),
    }
}

#[inline]
fn cuda_device(t: &Tensor) -> Result<CudaDevice> {
    match t.device() {
        Device::Cuda(dev) => Ok(dev.clone()),
        other => bail!("trellis CUDA op expected CUDA tensor, got {other:?}"),
    }
}

#[inline]
fn wrap_cuda<T: hanzo_ml::cuda::CudaDType + hanzo_ml::WithDType>(
    slice: hanzo_ml::cuda::cudarc::driver::CudaSlice<T>,
    dev: &CudaDevice,
    shape: impl Into<Shape>,
) -> Tensor {
    Tensor::from((
        Storage::Cuda(CudaStorage::wrap_cuda_slice(slice, dev.clone())),
        shape.into(),
    ))
}

/// Execute CUDA-graph-safe normalized block-Hadamard rotation on a CUDA tensor `[..., K]`.
///
/// - Forward (`inverse == false`): multiplies by optional `signs` before the FWHT butterfly.
/// - Inverse (`inverse == true`): applies the pure FWHT butterfly and multiplies by `signs` after.
pub fn fwht_cuda(
    x: &Tensor,
    signs: Option<&Tensor>,
    block_size: usize,
    inverse: bool,
) -> Result<Tensor> {
    if !supports_cuda_fwht_block(block_size) {
        bail!(
            "fwht_cuda unsupported block_size {block_size}; expected one of 16, 32, 64, 128, 256"
        );
    }
    let dtype = x.dtype();
    let dcode = dtype_code(dtype)?;
    let k = x.dim(D::Minus1)?;
    if k == 0 || !k.is_multiple_of(block_size) {
        bail!("fwht_cuda requires K ({k}) divisible by block_size ({block_size})");
    }
    let total_elems = x.elem_count();
    let m = total_elems / k;
    if m == 0 {
        return Ok(x.clone());
    }

    let dev = cuda_device(x)?;
    let orig_shape = x.shape().clone();
    let x_c = x.contiguous()?;

    let signs_c = match signs {
        Some(s) => {
            if s.elem_count() != k {
                bail!("fwht_cuda signs len {} != K ({k})", s.elem_count());
            }
            let s_f32 = if s.dtype() == DType::F32 {
                s.clone()
            } else {
                s.to_dtype(DType::F32)?
            };
            let s_dev = if s_f32.device().same_device(x_c.device()) {
                s_f32
            } else {
                s_f32.to_device(x_c.device())?
            };
            Some(s_dev.contiguous()?)
        }
        None => None,
    };

    let m_i32 = i32::try_from(m).map_err(|_| hanzo_ml::Error::Msg(format!("m overflow: {m}")))?;
    let k_i32 = i32::try_from(k).map_err(|_| hanzo_ml::Error::Msg(format!("k overflow: {k}")))?;
    let b_i32 = block_size as i32;

    macro_rules! launch_fwht {
        ($ty:ty) => {{
            let out_slice = dev.alloc_zeros::<$ty>(total_elems)?;
            {
                let (x_st, x_l) = x_c.storage_and_layout();
                let Storage::Cuda(x_cs) = &*x_st else {
                    bail!("fwht_cuda expected CUDA storage for input");
                };
                let (x_ptr, _x_guard) = slice_ptr(x_cs.as_cuda_slice::<$ty>()?, x_l.start_offset());
                let (out_ptr, _out_guard) = slice_ptr(&out_slice, 0);

                let signs_sl = match signs_c.as_ref() {
                    Some(s) if !inverse => Some(s.storage_and_layout()),
                    _ => None,
                };
                let (signs_ptr, _s_guard) = match signs_sl.as_ref() {
                    Some((s_st, s_l)) => {
                        let Storage::Cuda(s_cs) = &**s_st else {
                            bail!("fwht_cuda expected CUDA storage for signs");
                        };
                        let (ptr, guard) =
                            slice_ptr(s_cs.as_cuda_slice::<f32>()?, s_l.start_offset());
                        (ptr as *const f32, Some(guard))
                    }
                    None => (std::ptr::null(), None),
                };

                unsafe {
                    hanzo_trellis_fwht(
                        x_ptr as *const c_void,
                        signs_ptr,
                        out_ptr as *mut c_void,
                        m_i32,
                        k_i32,
                        b_i32,
                        dcode,
                        dev.cuda_stream().cu_stream(),
                    );
                }
            }
            wrap_cuda(out_slice, &dev, orig_shape)
        }};
    }

    let out = match dtype {
        DType::F32 => launch_fwht!(f32),
        DType::F16 => launch_fwht!(f16),
        DType::BF16 => launch_fwht!(bf16),
        other => bail!("fwht_cuda unsupported dtype {other:?}"),
    };

    if inverse {
        if let Some(s) = signs_c {
            let s_cast = if s.dtype() == dtype {
                s
            } else {
                s.to_dtype(dtype)?
            };
            return out.broadcast_mul(&s_cast);
        }
    }
    Ok(out)
}

/// Execute fused CUDA warp-cooperative 16x16 trellis tile decode matvec on
/// already-rotated `x_2d [M, K]` (`F32 | F16 | BF16`).
pub fn trellis_decode_mv_cuda(x_2d: &Tensor, qt: &TrellisQuantizedTensor) -> Result<Tensor> {
    let dtype = x_2d.dtype();
    let dcode = dtype_code(dtype)?;
    let (m_rows, k_in) = x_2d.dims2()?;
    if k_in != qt.k_in {
        bail!(
            "trellis_decode_mv_cuda K mismatch: x has {k_in}, weight expects {}",
            qt.k_in
        );
    }
    let n_out = qt.n_out;
    if m_rows == 0 || n_out == 0 {
        return Tensor::zeros((m_rows, n_out), dtype, x_2d.device());
    }

    let dev = cuda_device(x_2d)?;
    let x_c = x_2d.contiguous()?;
    let tiles_c = qt.tiles.contiguous()?;
    let scales_c = qt.row_scales.contiguous()?;
    let cb_c = qt.codebook.contiguous()?;

    let m_i32 =
        i32::try_from(m_rows).map_err(|_| hanzo_ml::Error::Msg(format!("m overflow: {m_rows}")))?;
    let n_i32 =
        i32::try_from(n_out).map_err(|_| hanzo_ml::Error::Msg(format!("n overflow: {n_out}")))?;
    let k_i32 =
        i32::try_from(k_in).map_err(|_| hanzo_ml::Error::Msg(format!("k overflow: {k_in}")))?;
    let bits_mode = qt.bits.mode_id() as i32;

    macro_rules! launch_mv {
        ($ty:ty) => {{
            let out_slice = dev.alloc_zeros::<$ty>(m_rows * n_out)?;
            {
                let (x_st, x_l) = x_c.storage_and_layout();
                let (t_st, t_l) = tiles_c.storage_and_layout();
                let (s_st, s_l) = scales_c.storage_and_layout();
                let (c_st, c_l) = cb_c.storage_and_layout();

                let (
                    Storage::Cuda(x_cs),
                    Storage::Cuda(t_cs),
                    Storage::Cuda(s_cs),
                    Storage::Cuda(c_cs),
                ) = (&*x_st, &*t_st, &*s_st, &*c_st)
                else {
                    bail!("trellis_decode_mv_cuda expected CUDA storages");
                };

                let (x_ptr, _x_guard) = slice_ptr(x_cs.as_cuda_slice::<$ty>()?, x_l.start_offset());
                let (t_ptr, _t_guard) = slice_ptr(t_cs.as_cuda_slice::<u8>()?, t_l.start_offset());
                let (s_ptr, _s_guard) = slice_ptr(s_cs.as_cuda_slice::<f32>()?, s_l.start_offset());
                let (c_ptr, _c_guard) = slice_ptr(c_cs.as_cuda_slice::<f32>()?, c_l.start_offset());
                let (out_ptr, _out_guard) = slice_ptr(&out_slice, 0);

                unsafe {
                    hanzo_trellis_decode_mv(
                        x_ptr as *const c_void,
                        t_ptr as *const u8,
                        s_ptr as *const f32,
                        c_ptr as *const f32,
                        out_ptr as *mut c_void,
                        m_i32,
                        n_i32,
                        k_i32,
                        bits_mode,
                        dcode,
                        dev.cuda_stream().cu_stream(),
                    );
                }
            }
            Ok(wrap_cuda(out_slice, &dev, (m_rows, n_out)))
        }};
    }

    match dtype {
        DType::F32 => launch_mv!(f32),
        DType::F16 => launch_mv!(f16),
        DType::BF16 => launch_mv!(bf16),
        other => bail!("trellis_decode_mv_cuda unsupported dtype {other:?}"),
    }
}
