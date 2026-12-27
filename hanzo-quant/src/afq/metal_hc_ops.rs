//! Fused Metal Hyper-Connection operations for AFQ quantized models.

use std::borrow::Cow;

use hanzo_ml::{backend::BackendStorage, DType, MetalStorage, Result, Shape, Storage, Tensor};

use super::ops::{ensure_contig, ensure_contig_dtype};

/// Fused Hyper-Connection per-stream RMSNorm on Metal:
/// `x: [b, s, n, h]`, `weight: [n, h] F32` -> `[b, s, n, h]`.
pub fn metal_hc_stream_norm(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    let (b, s, n, h) = x.dims4()?;
    let num_tokens = b * s;
    let x = ensure_contig(x)?;
    let weight = ensure_contig(weight)?;
    let dtype = x.dtype();
    let (x_st, x_lo) = x.storage_and_layout();
    let Storage::Metal(x_s) = &*x_st else {
        hanzo_ml::bail!("expected metal");
    };
    let (w_st, w_lo) = weight.storage_and_layout();
    let Storage::Metal(w_s) = &*w_st else {
        hanzo_ml::bail!("expected metal");
    };
    let device = x_s.device();
    let out_elems = x.elem_count();
    let output = device.new_buffer(out_elems, dtype, "hc-stream-norm")?;
    let encoder = device.command_encoder()?;
    encoder.set_label("hc-stream-norm");
    crate::metal_kernels::call_hc_stream_norm(
        device.device(),
        &encoder,
        &crate::metal_kernels::Kernels::new(),
        dtype,
        x_s.buffer(),
        x_lo.start_offset() * dtype.size_in_bytes(),
        w_s.buffer(),
        w_lo.start_offset() * DType::F32.size_in_bytes(),
        &output,
        num_tokens,
        n,
        h,
        eps,
    )
    .map_err(hanzo_ml::Error::wrap)?;
    Ok(Tensor::from((
        Storage::Metal(MetalStorage::new(output, device.clone(), out_elems, dtype)),
        Shape::from(vec![b, s, n, h]),
    )))
}

/// Fused split + `silu(r / n)` + `2*sigmoid(inj / n)` for merged HC `down_inject`.
pub fn metal_hc_split_silu_div(
    di: &Tensor,
    rank: usize,
    n_streams: usize,
) -> Result<(Tensor, Tensor)> {
    let (b, s, total) = di.dims3()?;
    if total != rank + n_streams {
        hanzo_ml::bail!("metal_hc_split_silu_div: dim2 {total} != {rank} + {n_streams}");
    }
    let num_tokens = b * s;
    let di = ensure_contig(di)?;
    let dtype = di.dtype();
    let (d_st, d_lo) = di.storage_and_layout();
    let Storage::Metal(d_s) = &*d_st else {
        hanzo_ml::bail!("expected metal");
    };
    let device = d_s.device();
    let r_elems = num_tokens * rank;
    let i_elems = num_tokens * n_streams;
    let r_buf = device.new_buffer(r_elems, dtype, "hc-r-act")?;
    let i_buf = device.new_buffer(i_elems, DType::F32, "hc-inj-gate")?;
    let encoder = device.command_encoder()?;
    encoder.set_label("hc-split-silu-div");
    crate::metal_kernels::call_hc_split_silu_div(
        device.device(),
        &encoder,
        &crate::metal_kernels::Kernels::new(),
        dtype,
        d_s.buffer(),
        d_lo.start_offset() * dtype.size_in_bytes(),
        &r_buf,
        &i_buf,
        num_tokens,
        rank,
        n_streams,
    )
    .map_err(hanzo_ml::Error::wrap)?;
    let r_act = Tensor::from((
        Storage::Metal(MetalStorage::new(r_buf, device.clone(), r_elems, dtype)),
        Shape::from(vec![b, s, rank]),
    ));
    let inj_gate = Tensor::from((
        Storage::Metal(MetalStorage::new(
            i_buf,
            device.clone(),
            i_elems,
            DType::F32,
        )),
        Shape::from(vec![b, s, n_streams]),
    ));
    Ok((r_act, inj_gate))
}

/// Fused `silu(r / n)` on Metal (preserves shape and dtype).
pub fn metal_hc_silu_div(r: &Tensor, n_streams: usize) -> Result<Tensor> {
    let r = ensure_contig(r)?;
    let dtype = r.dtype();
    let n_elems = r.elem_count();
    let (r_st, r_lo) = r.storage_and_layout();
    let Storage::Metal(r_s) = &*r_st else {
        hanzo_ml::bail!("expected metal");
    };
    let device = r_s.device();
    let out = device.new_buffer(n_elems, dtype, "hc-silu-div")?;
    let encoder = device.command_encoder()?;
    encoder.set_label("hc-silu-div");
    crate::metal_kernels::call_hc_silu_div(
        device.device(),
        &encoder,
        &crate::metal_kernels::Kernels::new(),
        dtype,
        r_s.buffer(),
        r_lo.start_offset() * dtype.size_in_bytes(),
        &out,
        n_elems,
        1.0f32 / (n_streams as f32),
    )
    .map_err(hanzo_ml::Error::wrap)?;
    Ok(Tensor::from((
        Storage::Metal(MetalStorage::new(out, device.clone(), n_elems, dtype)),
        r.shape().clone(),
    )))
}

/// Fused Hyper-Connection gated mean on Metal: `xn, g: [b, s, n, h]` -> `u: [b, s, h]`.
pub fn metal_hc_gated_mean(xn: &Tensor, g: &Tensor) -> Result<Tensor> {
    let (b, s, n, h) = xn.dims4()?;
    let num_tokens = b * s;
    let dtype = xn.dtype();
    let xn = ensure_contig(xn)?;
    let g = ensure_contig_dtype(g, dtype)?;
    let (x_st, x_lo) = xn.storage_and_layout();
    let Storage::Metal(x_s) = &*x_st else {
        hanzo_ml::bail!("expected metal");
    };
    let (g_st, g_lo) = g.storage_and_layout();
    let Storage::Metal(g_s) = &*g_st else {
        hanzo_ml::bail!("expected metal");
    };
    let device = x_s.device();
    let out_elems = num_tokens * h;
    let out = device.new_buffer(out_elems, dtype, "hc-gated-mean")?;
    let encoder = device.command_encoder()?;
    encoder.set_label("hc-gated-mean");
    crate::metal_kernels::call_hc_gated_mean(
        device.device(),
        &encoder,
        &crate::metal_kernels::Kernels::new(),
        dtype,
        x_s.buffer(),
        x_lo.start_offset() * dtype.size_in_bytes(),
        g_s.buffer(),
        g_lo.start_offset() * dtype.size_in_bytes(),
        &out,
        num_tokens,
        n,
        h,
    )
    .map_err(hanzo_ml::Error::wrap)?;
    Ok(Tensor::from((
        Storage::Metal(MetalStorage::new(out, device.clone(), out_elems, dtype)),
        Shape::from(vec![b, s, h]),
    )))
}

/// Fused Hyper-Connection combine on Metal.
pub fn metal_hc_combine(
    x: &Tensor,
    y: &Tensor,
    gate_or_inj: &Tensor,
    precomputed: bool,
) -> Result<Tensor> {
    let (b, s, n, h) = x.dims4()?;
    let num_tokens = b * s;
    let dtype = x.dtype();
    let x = ensure_contig(x)?;
    let y = ensure_contig_dtype(y, dtype)?;
    let gate = ensure_contig_dtype(gate_or_inj, DType::F32)?;
    let (x_st, x_lo) = x.storage_and_layout();
    let Storage::Metal(x_s) = &*x_st else {
        hanzo_ml::bail!("expected metal");
    };
    let (y_st, y_lo) = y.storage_and_layout();
    let Storage::Metal(y_s) = &*y_st else {
        hanzo_ml::bail!("expected metal");
    };
    let (g_st, g_lo) = gate.storage_and_layout();
    let Storage::Metal(g_s) = &*g_st else {
        hanzo_ml::bail!("expected metal");
    };
    let device = x_s.device();
    let out_elems = x.elem_count();
    let out = device.new_buffer(out_elems, dtype, "hc-combine")?;
    let encoder = device.command_encoder()?;
    encoder.set_label("hc-combine");
    crate::metal_kernels::call_hc_combine(
        device.device(),
        &encoder,
        &crate::metal_kernels::Kernels::new(),
        dtype,
        x_s.buffer(),
        x_lo.start_offset() * dtype.size_in_bytes(),
        y_s.buffer(),
        y_lo.start_offset() * dtype.size_in_bytes(),
        g_s.buffer(),
        g_lo.start_offset() * DType::F32.size_in_bytes(),
        &out,
        num_tokens,
        n,
        h,
        precomputed,
    )
    .map_err(hanzo_ml::Error::wrap)?;
    Ok(Tensor::from((
        Storage::Metal(MetalStorage::new(out, device.clone(), out_elems, dtype)),
        Shape::from(vec![b, s, n, h]),
    )))
}

/// 2-launch fused Metal Hyper-Connection decode for AFQ-quantized `down` and `up` weights.
#[allow(clippy::too_many_arguments)]
pub fn metal_hc_fused_decode_afq(
    x: &Tensor,
    norm_weight: &Tensor,
    eps: f32,
    down: &crate::AfqInner<'_>,
    up: &crate::AfqInner<'_>,
    has_inj: bool,
    pending: Option<(&Tensor, &Tensor)>,
) -> Result<Option<(Tensor, Option<Tensor>, Option<Tensor>)>> {
    let (b, s, n, h) = x.dims4()?;
    let num_tokens = b * s;
    if n != 4 || num_tokens == 0 || num_tokens > 16 || h == 0 || h > 4096 {
        return Ok(None);
    }
    if down.bias.is_some() || up.bias.is_some() {
        return Ok(None);
    }
    let d_bits = down.bits as usize;
    let d_gs = down.group_size as usize;
    let u_bits = up.bits as usize;
    let u_gs = up.group_size as usize;
    if !matches!(d_bits, 3 | 4 | 6 | 8)
        || !matches!(d_gs, 32 | 64)
        || !matches!(u_bits, 3 | 4 | 6 | 8)
        || !matches!(u_gs, 32 | 64)
    {
        return Ok(None);
    }
    let dtype = down.scales.dtype();
    if up.scales.dtype() != dtype || !matches!(dtype, DType::BF16 | DType::F16 | DType::F32) {
        return Ok(None);
    }
    let down_rows = down.w_q.dim(0)?;
    let rank = if has_inj {
        match down_rows.checked_sub(4) {
            Some(r) => r,
            None => return Ok(None),
        }
    } else {
        down_rows
    };
    let u_pf = match u_bits {
        3 | 4 => 8,
        6 | 8 => 4,
        _ => return Ok(None),
    };
    let u_ch = 2 * u_pf;
    if rank == 0
        || !rank.is_multiple_of(32)
        || !rank.is_multiple_of(u_gs)
        || !rank.is_multiple_of(u_ch)
        || !h.is_multiple_of(d_gs)
    {
        return Ok(None);
    }
    let nc = rank / u_ch;
    if nc == 0 || !256usize.is_multiple_of(nc) {
        return Ok(None);
    }
    let smem_u2 = rank * dtype.size_in_bytes() + 128 * (nc + 1) * std::mem::size_of::<f32>();
    if smem_u2 > 30 * 1024 {
        return Ok(None);
    }

    let x_in = ensure_contig_dtype(x, dtype)?;
    let w_in = ensure_contig_dtype(norm_weight, DType::F32)?;
    let prev_tensors: Option<(Cow<'_, Tensor>, Cow<'_, Tensor>)> = if let Some((py, pg)) = pending {
        Some((
            ensure_contig_dtype(py, dtype)?,
            ensure_contig_dtype(pg, DType::F32)?,
        ))
    } else {
        None
    };

    let (x_st, x_lo) = x_in.storage_and_layout();
    let Storage::Metal(x_s) = &*x_st else {
        return Ok(None);
    };
    let (w_st, w_lo) = w_in.storage_and_layout();
    let Storage::Metal(w_s) = &*w_st else {
        return Ok(None);
    };
    let (dw_st, _) = down.w_q.storage_and_layout();
    let Storage::Metal(dw_s) = &*dw_st else {
        return Ok(None);
    };
    let (ds_st, _) = down.scales.storage_and_layout();
    let Storage::Metal(ds_s) = &*ds_st else {
        return Ok(None);
    };
    let (db_st, _) = down.biases.storage_and_layout();
    let Storage::Metal(db_s) = &*db_st else {
        return Ok(None);
    };
    let (uw_st, _) = up.w_q.storage_and_layout();
    let Storage::Metal(uw_s) = &*uw_st else {
        return Ok(None);
    };
    let (us_st, _) = up.scales.storage_and_layout();
    let Storage::Metal(us_s) = &*us_st else {
        return Ok(None);
    };
    let (ub_st, _) = up.biases.storage_and_layout();
    let Storage::Metal(ub_s) = &*ub_st else {
        return Ok(None);
    };

    let device = x_s.device();
    let xn_buf = device.new_buffer(num_tokens * 4 * h, dtype, "hc-ndn-xn")?;
    let parts_buf = device.new_buffer(num_tokens * 4 * (rank + 4), DType::F32, "hc-ndn-parts")?;
    let mixed_buf = device.new_buffer(num_tokens * h, dtype, "hc-u2-mixed")?;
    let inj_elems = if has_inj { num_tokens * 4 } else { 4 };
    let inj_buf = device.new_buffer(inj_elems, DType::F32, "hc-u2-inj")?;
    let x_out_buf = if prev_tensors.is_some() {
        Some(device.new_buffer(num_tokens * 4 * h, dtype, "hc-ndn-xout")?)
    } else {
        None
    };

    let kernels = crate::metal_kernels::Kernels::new();
    {
        let encoder = device.command_encoder()?;
        encoder.set_label("hc-ndn-afq");
        if let (Some((py_t, pg_t)), Some(x_out)) = (&prev_tensors, &x_out_buf) {
            let (py_st, py_lo) = py_t.storage_and_layout();
            let Storage::Metal(py_s) = &*py_st else {
                return Ok(None);
            };
            let (pg_st, pg_lo) = pg_t.storage_and_layout();
            let Storage::Metal(pg_s) = &*pg_st else {
                return Ok(None);
            };
            crate::metal_kernels::call_hc_ndn_afq(
                device.device(),
                &encoder,
                &kernels,
                dtype,
                d_gs,
                d_bits,
                x_s.buffer(),
                x_lo.start_offset() * dtype.size_in_bytes(),
                w_s.buffer(),
                w_lo.start_offset() * DType::F32.size_in_bytes(),
                dw_s.buffer(),
                ds_s.buffer(),
                db_s.buffer(),
                &xn_buf,
                &parts_buf,
                Some((
                    py_s.buffer(),
                    py_lo.start_offset() * dtype.size_in_bytes(),
                    pg_s.buffer(),
                    pg_lo.start_offset() * DType::F32.size_in_bytes(),
                    x_out,
                )),
                num_tokens,
                h,
                rank,
                has_inj,
                eps,
            )
            .map_err(hanzo_ml::Error::wrap)?;
        } else {
            crate::metal_kernels::call_hc_ndn_afq(
                device.device(),
                &encoder,
                &kernels,
                dtype,
                d_gs,
                d_bits,
                x_s.buffer(),
                x_lo.start_offset() * dtype.size_in_bytes(),
                w_s.buffer(),
                w_lo.start_offset() * DType::F32.size_in_bytes(),
                dw_s.buffer(),
                ds_s.buffer(),
                db_s.buffer(),
                &xn_buf,
                &parts_buf,
                None,
                num_tokens,
                h,
                rank,
                has_inj,
                eps,
            )
            .map_err(hanzo_ml::Error::wrap)?;
        }
    }
    {
        let encoder = device.command_encoder()?;
        encoder.set_label("hc-u2-afq");
        crate::metal_kernels::call_hc_u2_afq(
            device.device(),
            &encoder,
            &kernels,
            dtype,
            u_gs,
            u_bits,
            &parts_buf,
            &xn_buf,
            uw_s.buffer(),
            us_s.buffer(),
            ub_s.buffer(),
            &mixed_buf,
            &inj_buf,
            num_tokens,
            h,
            rank,
            has_inj,
        )
        .map_err(hanzo_ml::Error::wrap)?;
    }

    let mut mixed = Tensor::from((
        Storage::Metal(MetalStorage::new(
            mixed_buf,
            device.clone(),
            num_tokens * h,
            dtype,
        )),
        Shape::from(vec![b, s, h]),
    ));
    if mixed.dtype() != x.dtype() {
        mixed = mixed.to_dtype(x.dtype())?;
    }
    let inj = if has_inj {
        Some(Tensor::from((
            Storage::Metal(MetalStorage::new(
                inj_buf,
                device.clone(),
                num_tokens * 4,
                DType::F32,
            )),
            Shape::from(vec![b, s, 4]),
        )))
    } else {
        None
    };
    let updated_x = match x_out_buf {
        Some(buf) => {
            let mut tx = Tensor::from((
                Storage::Metal(MetalStorage::new(
                    buf,
                    device.clone(),
                    num_tokens * 4 * h,
                    dtype,
                )),
                Shape::from(vec![b, s, 4, h]),
            ));
            if tx.dtype() != x.dtype() {
                tx = tx.to_dtype(x.dtype())?;
            }
            Some(tx)
        }
        None => None,
    };
    Ok(Some((mixed, inj, updated_x)))
}
