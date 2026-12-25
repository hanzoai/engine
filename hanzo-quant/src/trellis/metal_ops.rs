//! Apple Silicon Metal dispatch for Hadamard-rotated trellis (`oQh v2`):
//! - Single-launch Fast Walsh-Hadamard Transform (`trellis_fwht_{f32,f16,bf16}`)
//! - Fused decode matvec (`M <= 4`, `trellis_decode_mv_{f32,f16,bf16}`)
//! - Zero-materialization tiled prefill GEMM (`M >= 1`, `trellis_prefill_mm_{f32,f16,bf16}`)

use std::borrow::Cow;

use hanzo_metal_kernels::metal::{Buffer, ComputeCommandEncoder, Device};
use hanzo_ml::{
    backend::BackendStorage, bail, DType, MetalStorage, Result, Shape, Storage, Tensor, D,
};
use objc2_metal::MTLSize;

use crate::metal_kernels::{
    utils::{EncoderParam, EncoderProvider},
    Kernels, MetalKernelError,
};
use crate::trellis::ops::TrellisQuantizedTensor;

/// Maximum batch size `M` dispatched to the fused Metal decode matvec kernel.
/// Larger batches (`M > 4`, prefill) dispatch to the zero-materialization tiled
/// prefill kernel `trellis_prefill_mm_metal`.
pub const METAL_DECODE_MAX_M: usize = 4;

/// Returns `true` if `block_size` is supported by the single-launch Metal FWHT kernel.
#[inline]
pub const fn is_metal_fwht_supported(block_size: usize) -> bool {
    matches!(block_size, 16 | 32 | 64 | 128 | 256)
}

/// Low-level Metal encoder dispatch for `trellis_fwht_{f32,f16,bf16}`.
#[allow(clippy::too_many_arguments)]
pub fn call_trellis_fwht(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    dtype: DType,
    x: (&Buffer, usize),
    signs: Option<(&Buffer, usize)>,
    y: &Buffer,
    m_rows: usize,
    k_in: usize,
    block_size: usize,
    inverse: bool,
) -> std::result::Result<(), MetalKernelError> {
    if m_rows == 0 || k_in == 0 {
        return Ok(());
    }
    let name = match dtype {
        DType::F32 => "trellis_fwht_f32",
        DType::F16 => "trellis_fwht_f16",
        DType::BF16 => "trellis_fwht_bf16",
        other => {
            return Err(MetalKernelError::DTypeMismatch {
                expected: vec![DType::F32, DType::F16, DType::BF16],
                got: other,
            })
        }
    };
    let pipeline = kernels.load_pipeline(device, name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_input_buffer(0, Some(x.0), x.1);
    let (signs_buf, signs_off, has_signs) = match signs {
        Some((b, off)) => (b, off, 1u32),
        None => (x.0, 0usize, 0u32),
    };
    encoder.set_input_buffer(1, Some(signs_buf), signs_off);
    encoder.set_output_buffer(2, Some(y), 0);

    let scale = 1.0f32 / (block_size as f32).sqrt();
    <u32 as EncoderParam>::set_param(encoder, 3, m_rows as u32);
    <u32 as EncoderParam>::set_param(encoder, 4, k_in as u32);
    <u32 as EncoderParam>::set_param(encoder, 5, block_size as u32);
    <f32 as EncoderParam>::set_param(encoder, 6, scale);
    <u32 as EncoderParam>::set_param(encoder, 7, has_signs);
    <u32 as EncoderParam>::set_param(encoder, 8, u32::from(inverse));

    let group = MTLSize {
        width: block_size,
        height: 1,
        depth: 1,
    };
    let grid = MTLSize {
        width: m_rows,
        height: k_in / block_size,
        depth: 1,
    };
    encoder.dispatch_thread_groups(grid, group);
    Ok(())
}

/// Low-level Metal encoder dispatch for `trellis_prefill_mm_{f32,f16,bf16}`.
#[allow(clippy::too_many_arguments)]
pub fn call_trellis_prefill_mm(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    dtype: DType,
    x: (&Buffer, usize),
    packed_tiles: (&Buffer, usize),
    row_scales: (&Buffer, usize),
    codebook: (&Buffer, usize),
    y: &Buffer,
    m_rows: usize,
    n_out: usize,
    k_in: usize,
    tiles_k: usize,
    mode_id: u32,
) -> std::result::Result<(), MetalKernelError> {
    if m_rows == 0 || n_out == 0 || k_in == 0 {
        return Ok(());
    }
    let name = match dtype {
        DType::F32 => "trellis_prefill_mm_f32",
        DType::F16 => "trellis_prefill_mm_f16",
        DType::BF16 => "trellis_prefill_mm_bf16",
        other => {
            return Err(MetalKernelError::DTypeMismatch {
                expected: vec![DType::F32, DType::F16, DType::BF16],
                got: other,
            })
        }
    };
    let pipeline = kernels.load_pipeline(device, name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_input_buffer(0, Some(x.0), x.1);
    encoder.set_input_buffer(1, Some(packed_tiles.0), packed_tiles.1);
    encoder.set_input_buffer(2, Some(row_scales.0), row_scales.1);
    encoder.set_input_buffer(3, Some(codebook.0), codebook.1);
    encoder.set_output_buffer(4, Some(y), 0);
    <u32 as EncoderParam>::set_param(encoder, 5, m_rows as u32);
    <u32 as EncoderParam>::set_param(encoder, 6, n_out as u32);
    <u32 as EncoderParam>::set_param(encoder, 7, k_in as u32);
    <u32 as EncoderParam>::set_param(encoder, 8, tiles_k as u32);
    <u32 as EncoderParam>::set_param(encoder, 9, mode_id);

    // 4 simdgroups (128 threads) per threadgroup; each threadgroup computes a [16 x 32] output tile.
    let group = MTLSize {
        width: 32,
        height: 4,
        depth: 1,
    };
    let grid = MTLSize {
        width: n_out.div_ceil(32),
        height: m_rows.div_ceil(16),
        depth: 1,
    };
    encoder.dispatch_thread_groups(grid, group);
    Ok(())
}

/// Execute single-launch Metal Fast Walsh-Hadamard Transform on `x` (`F32 | F16 | BF16`)
/// with optional per-channel Rademacher `signs` (`F32 [K]`) fused into the same kernel.
pub fn trellis_fwht_metal(
    x: &Tensor,
    signs: Option<&Tensor>,
    block_size: usize,
    inverse: bool,
) -> Result<Tensor> {
    let dtype = x.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
        bail!("trellis_fwht_metal unsupported dtype {dtype:?}");
    }
    if !is_metal_fwht_supported(block_size) {
        bail!(
            "trellis_fwht_metal unsupported block_size {block_size} (supported: 16, 32, 64, 128, 256)"
        );
    }
    let orig_shape = x.shape().clone();
    let k_in = x.dim(D::Minus1)?;
    if k_in == 0 || !k_in.is_multiple_of(block_size) {
        bail!("trellis_fwht_metal requires K ({k_in}) divisible by block_size ({block_size})");
    }
    let total_elems = x.elem_count();
    let m_rows = total_elems / k_in;
    if m_rows == 0 {
        return Ok(x.clone());
    }

    let x_c = x.reshape((m_rows, k_in))?.contiguous()?;
    let signs_c: Option<Cow<'_, Tensor>> = match signs {
        Some(s) => {
            if s.elem_count() != k_in {
                bail!(
                    "trellis_fwht_metal signs len {} != K {k_in}",
                    s.elem_count()
                );
            }
            let same_dev = s.device().same_device(x_c.device());
            if same_dev && s.dtype() == DType::F32 && s.is_contiguous() {
                Some(Cow::Borrowed(s))
            } else {
                let mut t = s.flatten_all()?;
                if t.dtype() != DType::F32 {
                    t = t.to_dtype(DType::F32)?;
                }
                if !same_dev {
                    t = t.to_device(x_c.device())?;
                }
                Some(Cow::Owned(t.contiguous()?))
            }
        }
        None => None,
    };

    let (x_st, x_l) = x_c.storage_and_layout();
    let Storage::Metal(x_ms) = &*x_st else {
        bail!("trellis_fwht_metal expected Metal storage for x");
    };
    let dev = x_ms.device().clone();
    let out_buf = dev.new_buffer(total_elems, dtype, "trellis-fwht-out")?;
    let encoder = dev.command_encoder()?;
    encoder.set_label("trellis-fwht");

    if let Some(ref sc) = signs_c {
        let (s_st, s_l) = sc.storage_and_layout();
        let Storage::Metal(s_ms) = &*s_st else {
            bail!("trellis_fwht_metal expected Metal storage for signs");
        };
        call_trellis_fwht(
            dev.device(),
            &encoder,
            &Kernels::new(),
            dtype,
            (x_ms.buffer(), x_l.start_offset() * dtype.size_in_bytes()),
            Some((
                s_ms.buffer(),
                s_l.start_offset() * std::mem::size_of::<f32>(),
            )),
            &out_buf,
            m_rows,
            k_in,
            block_size,
            inverse,
        )
        .map_err(hanzo_ml::Error::wrap)?;
    } else {
        call_trellis_fwht(
            dev.device(),
            &encoder,
            &Kernels::new(),
            dtype,
            (x_ms.buffer(), x_l.start_offset() * dtype.size_in_bytes()),
            None,
            &out_buf,
            m_rows,
            k_in,
            block_size,
            inverse,
        )
        .map_err(hanzo_ml::Error::wrap)?;
    }

    drop(encoder);
    drop(x_st);

    Ok(Tensor::from((
        Storage::Metal(MetalStorage::new(out_buf, dev, total_elems, dtype)),
        orig_shape,
    )))
}

/// Execute fused Metal decode matvec on already-rotated `x_2d [M, K]` (`F32 | F16 | BF16`).
pub fn trellis_decode_mv_metal(x_2d: &Tensor, qt: &TrellisQuantizedTensor) -> Result<Tensor> {
    let dtype = x_2d.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
        bail!("trellis_decode_mv_metal unsupported dtype {dtype:?}");
    }
    let (m_rows, k_in) = x_2d.dims2()?;
    if k_in != qt.k_in {
        bail!(
            "trellis_decode_mv_metal K mismatch: x has {k_in}, weight expects {}",
            qt.k_in
        );
    }
    let n_out = qt.n_out;
    let tiles_k = qt.tiles_k();
    let mode_id = qt.bits.mode_id();

    let x_c = x_2d.contiguous()?;
    let (x_st, x_l) = x_c.storage_and_layout();
    let (t_st, t_l) = qt.tiles.storage_and_layout();
    let (s_st, s_l) = qt.row_scales.storage_and_layout();
    let (c_st, c_l) = qt.codebook.storage_and_layout();

    let (Storage::Metal(x_ms), Storage::Metal(t_ms), Storage::Metal(s_ms), Storage::Metal(c_ms)) =
        (&*x_st, &*t_st, &*s_st, &*c_st)
    else {
        bail!("trellis_decode_mv_metal expected Metal storages");
    };

    let dev = x_ms.device().clone();
    let out_elems = m_rows * n_out;
    let out_buf = dev.new_buffer(out_elems, dtype, "trellis-decode-mv-out")?;
    let encoder = dev.command_encoder()?;
    encoder.set_label("trellis-decode-mv");

    crate::metal_kernels::call_trellis_decode_mv(
        dev.device(),
        &encoder,
        &Kernels::new(),
        dtype,
        (x_ms.buffer(), x_l.start_offset() * dtype.size_in_bytes()),
        (t_ms.buffer(), t_l.start_offset()),
        (
            s_ms.buffer(),
            s_l.start_offset() * std::mem::size_of::<f32>(),
        ),
        (
            c_ms.buffer(),
            c_l.start_offset() * std::mem::size_of::<f32>(),
        ),
        &out_buf,
        m_rows,
        n_out,
        k_in,
        tiles_k,
        mode_id,
    )
    .map_err(hanzo_ml::Error::wrap)?;

    drop(encoder);
    drop((x_st, t_st, s_st, c_st));

    Ok(Tensor::from((
        Storage::Metal(MetalStorage::new(out_buf, dev, out_elems, dtype)),
        Shape::from((m_rows, n_out)),
    )))
}

/// Execute zero-materialization Metal tiled prefill GEMM on already-rotated `x_2d [M, K]`
/// (`F32 | F16 | BF16`) for arbitrary `M >= 1` without materializing `[N, K]` in memory.
pub fn trellis_prefill_mm_metal(x_2d: &Tensor, qt: &TrellisQuantizedTensor) -> Result<Tensor> {
    let dtype = x_2d.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
        bail!("trellis_prefill_mm_metal unsupported dtype {dtype:?}");
    }
    let (m_rows, k_in) = x_2d.dims2()?;
    if k_in != qt.k_in {
        bail!(
            "trellis_prefill_mm_metal K mismatch: x has {k_in}, weight expects {}",
            qt.k_in
        );
    }
    let n_out = qt.n_out;
    let tiles_k = qt.tiles_k();
    let mode_id = qt.bits.mode_id();

    let x_c = x_2d.contiguous()?;
    let (x_st, x_l) = x_c.storage_and_layout();
    let (t_st, t_l) = qt.tiles.storage_and_layout();
    let (s_st, s_l) = qt.row_scales.storage_and_layout();
    let (c_st, c_l) = qt.codebook.storage_and_layout();

    let (Storage::Metal(x_ms), Storage::Metal(t_ms), Storage::Metal(s_ms), Storage::Metal(c_ms)) =
        (&*x_st, &*t_st, &*s_st, &*c_st)
    else {
        bail!("trellis_prefill_mm_metal expected Metal storages");
    };

    let dev = x_ms.device().clone();
    let out_elems = m_rows * n_out;
    let out_buf = dev.new_buffer(out_elems, dtype, "trellis-prefill-mm-out")?;
    let encoder = dev.command_encoder()?;
    encoder.set_label("trellis-prefill-mm");

    call_trellis_prefill_mm(
        dev.device(),
        &encoder,
        &Kernels::new(),
        dtype,
        (x_ms.buffer(), x_l.start_offset() * dtype.size_in_bytes()),
        (t_ms.buffer(), t_l.start_offset()),
        (
            s_ms.buffer(),
            s_l.start_offset() * std::mem::size_of::<f32>(),
        ),
        (
            c_ms.buffer(),
            c_l.start_offset() * std::mem::size_of::<f32>(),
        ),
        &out_buf,
        m_rows,
        n_out,
        k_in,
        tiles_k,
        mode_id,
    )
    .map_err(hanzo_ml::Error::wrap)?;

    drop(encoder);
    drop((x_st, t_st, s_st, c_st));

    Ok(Tensor::from((
        Storage::Metal(MetalStorage::new(out_buf, dev, out_elems, dtype)),
        Shape::from((m_rows, n_out)),
    )))
}
