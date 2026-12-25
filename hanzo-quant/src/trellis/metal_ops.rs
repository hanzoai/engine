//! Apple Silicon Metal dispatch for fused trellis decode matvec (`M <= 4`).

use hanzo_ml::{
    backend::BackendStorage, bail, DType, MetalStorage, Result, Shape, Storage, Tensor,
};

use crate::trellis::ops::TrellisQuantizedTensor;

/// Maximum batch size `M` dispatched to the fused Metal decode matvec kernel.
/// Larger batches (`M > 4`, prefill) fall back to exact rotated dequant + Metal GEMM.
pub const METAL_DECODE_MAX_M: usize = 4;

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
        &crate::metal_kernels::Kernels::new(),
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
