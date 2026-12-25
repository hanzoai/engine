//! Apple Silicon Metal dispatch for Hadamard-rotated trellis (`oQh v2`):
//! - Single-launch Fast Walsh-Hadamard Transform (`trellis_fwht_{f32,f16,bf16}`)
//! - Fused decode matvec (`M <= 4`, `trellis_decode_mv_{f32,f16,bf16}`)
//! - Zero-materialization tiled prefill GEMM (`M >= 1`, `trellis_prefill_mm_{f32,f16,bf16}`)
//! - Zero-host-sync indexed-expert MoE decode matvec (`trellis_moe_decode_mv_{f32,f16,bf16}`)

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
use crate::trellis::codebook::{TrellisBits, TILE_DIM};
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

fn kernel_for_dtype(
    dtype: DType,
    names: [&'static str; 3],
) -> std::result::Result<&'static str, MetalKernelError> {
    match dtype {
        DType::F32 => Ok(names[0]),
        DType::F16 => Ok(names[1]),
        DType::BF16 => Ok(names[2]),
        got => Err(MetalKernelError::DTypeMismatch {
            expected: vec![DType::F32, DType::F16, DType::BF16],
            got,
        }),
    }
}

fn mtl2(width: usize, height: usize) -> MTLSize {
    MTLSize {
        width,
        height,
        depth: 1,
    }
}

fn set_u32_params(encoder: &ComputeCommandEncoder, start: usize, vals: &[u32]) {
    for (i, &val) in vals.iter().enumerate() {
        <u32 as EncoderParam>::set_param(encoder, start + i, val);
    }
}

fn as_contig(t: &Tensor) -> Result<Cow<'_, Tensor>> {
    if t.is_contiguous() {
        Ok(Cow::Borrowed(t))
    } else {
        Ok(Cow::Owned(t.contiguous()?))
    }
}

fn as_contig_f32(t: &Tensor) -> Result<Cow<'_, Tensor>> {
    if t.dtype() == DType::F32 && t.is_contiguous() {
        Ok(Cow::Borrowed(t))
    } else {
        Ok(Cow::Owned(t.to_dtype(DType::F32)?.contiguous()?))
    }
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
    let name = kernel_for_dtype(
        dtype,
        ["trellis_fwht_f32", "trellis_fwht_f16", "trellis_fwht_bf16"],
    )?;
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

    encoder.dispatch_thread_groups(mtl2(m_rows, k_in / block_size), mtl2(block_size, 1));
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
    let name = kernel_for_dtype(
        dtype,
        [
            "trellis_prefill_mm_f32",
            "trellis_prefill_mm_f16",
            "trellis_prefill_mm_bf16",
        ],
    )?;
    let pipeline = kernels.load_pipeline(device, name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_input_buffer(0, Some(x.0), x.1);
    encoder.set_input_buffer(1, Some(packed_tiles.0), packed_tiles.1);
    encoder.set_input_buffer(2, Some(row_scales.0), row_scales.1);
    encoder.set_input_buffer(3, Some(codebook.0), codebook.1);
    encoder.set_output_buffer(4, Some(y), 0);
    set_u32_params(
        encoder,
        5,
        &[
            m_rows as u32,
            n_out as u32,
            k_in as u32,
            tiles_k as u32,
            mode_id,
        ],
    );
    // 4 simdgroups (128 threads) per threadgroup; each computes a [16 x 32] output tile.
    encoder.dispatch_thread_groups(mtl2(n_out.div_ceil(32), m_rows.div_ceil(16)), mtl2(32, 4));
    Ok(())
}

/// Low-level Metal encoder dispatch for `trellis_moe_decode_mv_{f32,f16,bf16}`.
#[allow(clippy::too_many_arguments)]
pub fn call_trellis_moe_decode_mv(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    dtype: DType,
    x: (&Buffer, usize),
    packed_tiles: (&Buffer, usize),
    row_scales: (&Buffer, usize),
    codebook: (&Buffer, usize),
    expert_ids: (&Buffer, usize),
    y: &Buffer,
    total_slots: usize,
    topk: usize,
    num_experts: usize,
    n_out: usize,
    k_in: usize,
    tiles_n: usize,
    tiles_k: usize,
    mode_id: u32,
    input_per_slot: bool,
    codebook_len: usize,
) -> std::result::Result<(), MetalKernelError> {
    if total_slots == 0 || n_out == 0 || k_in == 0 {
        return Ok(());
    }
    let name = kernel_for_dtype(
        dtype,
        [
            "trellis_moe_decode_mv_f32",
            "trellis_moe_decode_mv_f16",
            "trellis_moe_decode_mv_bf16",
        ],
    )?;
    let pipeline = kernels.load_pipeline(device, name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_input_buffer(0, Some(x.0), x.1);
    encoder.set_input_buffer(1, Some(packed_tiles.0), packed_tiles.1);
    encoder.set_input_buffer(2, Some(row_scales.0), row_scales.1);
    encoder.set_input_buffer(3, Some(codebook.0), codebook.1);
    encoder.set_input_buffer(4, Some(expert_ids.0), expert_ids.1);
    encoder.set_output_buffer(5, Some(y), 0);
    let params = [
        total_slots as u32,
        topk as u32,
        num_experts as u32,
        n_out as u32,
        k_in as u32,
        tiles_n as u32,
        tiles_k as u32,
        mode_id,
        u32::from(input_per_slot),
        codebook_len as u32,
    ];
    set_u32_params(encoder, 6, &params);
    // 4 simdgroups (128 threads) per threadgroup; each covers 16 output rows (1 N-tile).
    encoder.dispatch_thread_groups(mtl2(tiles_n, total_slots), mtl2(32, 4));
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

    let signs_guard = signs_c.as_ref().map(|sc| sc.storage_and_layout());
    let signs_arg = match signs_guard.as_ref() {
        Some((s_st, s_l)) => {
            let Storage::Metal(s_ms) = &**s_st else {
                bail!("trellis_fwht_metal expected Metal storage for signs");
            };
            Some((
                s_ms.buffer(),
                s_l.start_offset() * std::mem::size_of::<f32>(),
            ))
        }
        None => None,
    };
    call_trellis_fwht(
        dev.device(),
        &encoder,
        &Kernels::new(),
        dtype,
        (x_ms.buffer(), x_l.start_offset() * dtype.size_in_bytes()),
        signs_arg,
        &out_buf,
        m_rows,
        k_in,
        block_size,
        inverse,
    )
    .map_err(hanzo_ml::Error::wrap)?;

    drop(encoder);
    drop((x_st, signs_guard));

    Ok(Tensor::from((
        Storage::Metal(MetalStorage::new(out_buf, dev, total_elems, dtype)),
        orig_shape,
    )))
}

fn dispatch_single_trellis(
    x_2d: &Tensor,
    qt: &TrellisQuantizedTensor,
    prefill: bool,
) -> Result<Tensor> {
    let op = if prefill {
        "trellis_prefill_mm_metal"
    } else {
        "trellis_decode_mv_metal"
    };
    let dtype = x_2d.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
        bail!("{op} unsupported dtype {dtype:?}");
    }
    let (m_rows, k_in) = x_2d.dims2()?;
    if k_in != qt.k_in {
        bail!("{op} K mismatch: x has {k_in}, weight expects {}", qt.k_in);
    }
    let (n_out, tiles_k, mode_id) = (qt.n_out, qt.tiles_k(), qt.bits.mode_id());

    let x_c = x_2d.contiguous()?;
    let (x_st, x_l) = x_c.storage_and_layout();
    let (t_st, t_l) = qt.tiles.storage_and_layout();
    let (s_st, s_l) = qt.row_scales.storage_and_layout();
    let (c_st, c_l) = qt.codebook.storage_and_layout();

    let (Storage::Metal(x_ms), Storage::Metal(t_ms), Storage::Metal(s_ms), Storage::Metal(c_ms)) =
        (&*x_st, &*t_st, &*s_st, &*c_st)
    else {
        bail!("{op} expected Metal storages");
    };

    let dev = x_ms.device().clone();
    let out_elems = m_rows * n_out;
    let label = if prefill {
        "trellis-prefill-mm"
    } else {
        "trellis-decode-mv"
    };
    let out_buf = dev.new_buffer(out_elems, dtype, label)?;
    let encoder = dev.command_encoder()?;
    encoder.set_label(label);

    let x_arg = (x_ms.buffer(), x_l.start_offset() * dtype.size_in_bytes());
    let t_arg = (t_ms.buffer(), t_l.start_offset());
    let s_arg = (
        s_ms.buffer(),
        s_l.start_offset() * std::mem::size_of::<f32>(),
    );
    let c_arg = (
        c_ms.buffer(),
        c_l.start_offset() * std::mem::size_of::<f32>(),
    );
    let res = if prefill {
        call_trellis_prefill_mm(
            dev.device(),
            &encoder,
            &Kernels::new(),
            dtype,
            x_arg,
            t_arg,
            s_arg,
            c_arg,
            &out_buf,
            m_rows,
            n_out,
            k_in,
            tiles_k,
            mode_id,
        )
    } else {
        crate::metal_kernels::call_trellis_decode_mv(
            dev.device(),
            &encoder,
            &Kernels::new(),
            dtype,
            x_arg,
            t_arg,
            s_arg,
            c_arg,
            &out_buf,
            m_rows,
            n_out,
            k_in,
            tiles_k,
            mode_id,
        )
    };
    res.map_err(hanzo_ml::Error::wrap)?;

    drop(encoder);
    drop((x_st, t_st, s_st, c_st));

    Ok(Tensor::from((
        Storage::Metal(MetalStorage::new(out_buf, dev, out_elems, dtype)),
        Shape::from((m_rows, n_out)),
    )))
}

/// Execute fused Metal decode matvec on already-rotated `x_2d [M, K]` (`F32 | F16 | BF16`).
pub fn trellis_decode_mv_metal(x_2d: &Tensor, qt: &TrellisQuantizedTensor) -> Result<Tensor> {
    dispatch_single_trellis(x_2d, qt, false)
}

/// Execute zero-materialization Metal tiled prefill GEMM on already-rotated `x_2d [M, K]`
/// (`F32 | F16 | BF16`) for arbitrary `M >= 1` without materializing `[N, K]` in memory.
pub fn trellis_prefill_mm_metal(x_2d: &Tensor, qt: &TrellisQuantizedTensor) -> Result<Tensor> {
    dispatch_single_trellis(x_2d, qt, true)
}

/// Zero-host-sync indexed-expert MoE decode matvec on Apple Silicon Metal.
/// Reads `expert_ids` directly on GPU (`[T * topk]`, `U32`/`I32`/`I64`) and executes all
/// `T * topk` expert projections in a single Metal dispatch returning `[T * topk, N]`.
#[allow(clippy::too_many_arguments)]
pub fn trellis_moe_decode_mv_metal(
    x_rot: &Tensor,
    packed: &Tensor,
    row_scales: &Tensor,
    codebook: &Tensor,
    expert_ids: &Tensor,
    t_tokens: usize,
    topk: usize,
    n_out: usize,
    k_in: usize,
    bits: TrellisBits,
    input_per_slot: bool,
) -> Result<Tensor> {
    let dtype = x_rot.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
        bail!("trellis_moe_decode_mv_metal unsupported dtype {dtype:?}");
    }
    let total_slots = t_tokens * topk;
    if total_slots == 0 || n_out == 0 || k_in == 0 {
        return Tensor::zeros((total_slots, n_out), dtype, x_rot.device());
    }
    let expected_x_rows = if input_per_slot {
        total_slots
    } else {
        t_tokens
    };
    let (x_rows, x_k) = x_rot.dims2()?;
    if x_rows != expected_x_rows || x_k != k_in {
        bail!("trellis_moe_decode_mv_metal x_rot ({x_rows}, {x_k}) != ({expected_x_rows}, {k_in})");
    }

    let tiles_n = n_out.div_ceil(TILE_DIM);
    let tiles_k = k_in.div_ceil(TILE_DIM);
    let expert_bytes = tiles_n * tiles_k * bits.tile_bytes();
    if packed.dtype() != DType::U8 || packed.rank() < 2 {
        bail!(
            "trellis_moe_decode_mv_metal packed must be U8 rank >= 2, got {:?} {:?}",
            packed.dtype(),
            packed.dims()
        );
    }
    let num_experts = packed.dim(0)?;
    if num_experts == 0 || packed.elem_count() != num_experts * expert_bytes {
        bail!(
            "trellis_moe_decode_mv_metal packed elems {} != E({num_experts}) * {expert_bytes}",
            packed.elem_count()
        );
    }
    let (rs_e, rs_n) = row_scales.dims2()?;
    if rs_e != num_experts || rs_n != n_out {
        bail!(
            "trellis_moe_decode_mv_metal row_scales ({rs_e}, {rs_n}) != ({num_experts}, {n_out})"
        );
    }
    let codebook_len = codebook.elem_count();
    if codebook_len < bits.codebook_levels() {
        bail!(
            "trellis_moe_decode_mv_metal codebook len {codebook_len} < {}",
            bits.codebook_levels()
        );
    }
    if expert_ids.elem_count() != total_slots {
        bail!(
            "trellis_moe_decode_mv_metal expert_ids len {} != {total_slots}",
            expert_ids.elem_count()
        );
    }

    let ids_c: Cow<'_, Tensor> = match expert_ids.dtype() {
        DType::U32 | DType::I32 => as_contig(expert_ids)?,
        DType::I64 => Cow::Owned(
            expert_ids
                .flatten_all()?
                .to_dtype(DType::U32)?
                .contiguous()?,
        ),
        other => {
            bail!("trellis_moe_decode_mv_metal expert_ids dtype {other:?} must be U32/I32/I64")
        }
    };
    let (x_c, packed_c) = (as_contig(x_rot)?, as_contig(packed)?);
    let (scales_c, cb_c) = (as_contig_f32(row_scales)?, as_contig_f32(codebook)?);

    let (x_st, x_l) = x_c.storage_and_layout();
    let (p_st, p_l) = packed_c.storage_and_layout();
    let (s_st, s_l) = scales_c.storage_and_layout();
    let (c_st, c_l) = cb_c.storage_and_layout();
    let (id_st, id_l) = ids_c.storage_and_layout();
    let (
        Storage::Metal(x_ms),
        Storage::Metal(p_ms),
        Storage::Metal(s_ms),
        Storage::Metal(c_ms),
        Storage::Metal(id_ms),
    ) = (&*x_st, &*p_st, &*s_st, &*c_st, &*id_st)
    else {
        bail!("trellis_moe_decode_mv_metal expected Metal storages for all tensors");
    };
    let dev = x_ms.device().clone();
    let out_elems = total_slots * n_out;
    let out_buf = dev.new_buffer(out_elems, dtype, "trellis-moe-decode-mv-out")?;
    let encoder = dev.command_encoder()?;
    encoder.set_label("trellis-moe-decode-mv");
    let f32_sz = std::mem::size_of::<f32>();
    let u32_sz = std::mem::size_of::<u32>();
    call_trellis_moe_decode_mv(
        dev.device(),
        &encoder,
        &Kernels::new(),
        dtype,
        (x_ms.buffer(), x_l.start_offset() * dtype.size_in_bytes()),
        (p_ms.buffer(), p_l.start_offset()),
        (s_ms.buffer(), s_l.start_offset() * f32_sz),
        (c_ms.buffer(), c_l.start_offset() * f32_sz),
        (id_ms.buffer(), id_l.start_offset() * u32_sz),
        &out_buf,
        total_slots,
        topk,
        num_experts,
        n_out,
        k_in,
        tiles_n,
        tiles_k,
        bits.mode_id(),
        input_per_slot,
        codebook_len,
    )
    .map_err(hanzo_ml::Error::wrap)?;
    drop(encoder);
    drop((x_st, p_st, s_st, c_st, id_st));
    Ok(Tensor::from((
        Storage::Metal(MetalStorage::new(out_buf, dev, out_elems, dtype)),
        Shape::from((total_slots, n_out)),
    )))
}
