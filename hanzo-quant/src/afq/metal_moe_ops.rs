//! Fused Metal MoE operations for AFQ quantized models.
//!
//! Uses zero-allocation `Cow<'_, Tensor>` guards to avoid redundant `.contiguous()`,
//! `.flatten_all()`, and `.to_dtype()` tensor allocations on aligned Metal inputs.

use hanzo_ml::{backend::BackendStorage, DType, MetalStorage, Result, Shape, Storage, Tensor, D};

use super::ops::{ensure_contig, ensure_contig_dtype};
use super::{AfqBits, AfqGroupSize};

/// Stable wrapper around hanzo-ml's `call_mlx_arg_sort` for u32 keys.
pub fn metal_arg_sort_u32_1d(keys: &Tensor) -> Result<Tensor> {
    use std::sync::OnceLock;
    static KERNELS: OnceLock<hanzo_metal_kernels::Kernels> = OnceLock::new();

    if keys.rank() != 1 {
        hanzo_ml::bail!(
            "metal_arg_sort_u32_1d expects rank 1; got {:?}",
            keys.dims()
        );
    }
    if keys.dtype() != DType::U32 {
        hanzo_ml::bail!("metal_arg_sort_u32_1d expects u32; got {:?}", keys.dtype());
    }
    if !keys.is_contiguous() {
        hanzo_ml::bail!("metal_arg_sort_u32_1d expects contiguous input");
    }

    let n = keys.dim(0)?;
    if n > 4096 {
        let host_keys = keys.to_vec1::<u32>()?;
        let max_k = host_keys.iter().copied().max().unwrap_or(0) as usize;
        let perm: Vec<u32> = if max_k < 4096 {
            let mut counts = vec![0usize; max_k + 1];
            for &k in &host_keys {
                counts[k as usize] += 1;
            }
            let mut offsets = vec![0usize; max_k + 1];
            let mut acc = 0usize;
            for i in 0..=max_k {
                offsets[i] = acc;
                acc += counts[i];
            }
            let mut p = vec![0u32; n];
            for (idx, &k) in host_keys.iter().enumerate() {
                let slot = offsets[k as usize];
                p[slot] = idx as u32;
                offsets[k as usize] = slot + 1;
            }
            p
        } else {
            let mut p: Vec<u32> = (0..n as u32).collect();
            p.sort_unstable_by_key(|&i| host_keys[i as usize]);
            p
        };
        return Tensor::from_vec(perm, (n,), keys.device());
    }
    let storage = keys.storage_and_layout().0;
    let Storage::Metal(s) = &*storage else {
        hanzo_ml::bail!("expected metal storage");
    };
    let device = s.device();
    let dst = device.new_buffer(n, DType::U32, "argsort-perm")?;

    let cmk_device: &hanzo_metal_kernels::metal::Device = device.device();
    let kernels = KERNELS.get_or_init(hanzo_metal_kernels::Kernels::new);
    let encoder = device.command_encoder()?;
    encoder.set_label("mlx-argsort");
    let src_offset = keys.layout().start_offset() * DType::U32.size_in_bytes();
    let src = hanzo_metal_kernels::BufferOffset {
        buffer: s.buffer(),
        offset_in_bytes: src_offset,
    };
    hanzo_metal_kernels::call_mlx_arg_sort(
        cmk_device,
        &encoder,
        kernels,
        hanzo_metal_kernels::DType::U32,
        1,
        n,
        src,
        &dst,
    )
    .map_err(hanzo_ml::Error::wrap)?;

    Ok(Tensor::from((
        Storage::Metal(MetalStorage::new(dst, device.clone(), n, DType::U32)),
        Shape::from(vec![n]),
    )))
}

/// Fused topk-weighted reduce: collapses `[num_tokens * topk, hidden]`
/// per-assignment outputs into `[num_tokens, hidden]` by topk-weighted sum.
pub fn metal_moe_weighted_reduce_flat(
    inputs: &Tensor,
    topk_weights: &Tensor,
    num_tokens: usize,
    topk: usize,
) -> Result<Tensor> {
    if inputs.rank() != 2 {
        hanzo_ml::bail!(
            "metal_moe_weighted_reduce_flat: inputs must be rank 2 [M,H], got {:?}",
            inputs.dims()
        );
    }
    let total_assignments = inputs.dim(0)?;
    let hidden = inputs.dim(1)?;
    if total_assignments != num_tokens * topk {
        hanzo_ml::bail!(
            "metal_moe_weighted_reduce_flat: input rows {total_assignments} != num_tokens {num_tokens} * topk {topk}"
        );
    }
    if topk_weights.elem_count() != total_assignments {
        hanzo_ml::bail!(
            "metal_moe_weighted_reduce_flat: topk_weights must have {total_assignments} elements, got {}",
            topk_weights.elem_count()
        );
    }
    if !matches!(inputs.dtype(), DType::F32 | DType::F16 | DType::BF16) {
        hanzo_ml::bail!(
            "metal_moe_weighted_reduce_flat: unsupported input dtype {:?}",
            inputs.dtype()
        );
    }

    let inputs = ensure_contig(inputs)?;
    let topk_weights = ensure_contig_dtype(topk_weights, DType::F32)?;
    let (in_storage, in_layout) = inputs.storage_and_layout();
    let Storage::Metal(in_s) = &*in_storage else {
        hanzo_ml::bail!("metal_moe_weighted_reduce_flat: inputs must live on Metal");
    };
    let (tw_storage, tw_layout) = topk_weights.storage_and_layout();
    let Storage::Metal(tw_s) = &*tw_storage else {
        hanzo_ml::bail!("metal_moe_weighted_reduce_flat: topk_weights must live on Metal");
    };

    let device = in_s.device();
    let out_elems = num_tokens * hidden;
    let dtype = inputs.dtype();
    let output = device.new_buffer(out_elems, dtype, "moe-weighted-reduce")?;

    let encoder = device.command_encoder()?;
    encoder.set_label("moe-weighted-reduce");
    crate::metal_kernels::call_moe_weighted_reduce_flat(
        device.device(),
        &encoder,
        &crate::metal_kernels::Kernels::new(),
        dtype,
        in_s.buffer(),
        in_layout.start_offset() * dtype.size_in_bytes(),
        tw_s.buffer(),
        tw_layout.start_offset() * DType::F32.size_in_bytes(),
        &output,
        num_tokens,
        hidden,
        topk,
    )
    .map_err(hanzo_ml::Error::wrap)?;

    Ok(Tensor::from((
        Storage::Metal(MetalStorage::new(output, device.clone(), out_elems, dtype)),
        Shape::from(vec![num_tokens, hidden]),
    )))
}

/// Fused MoE softmax + top-k + optional renorm on Metal (1 threadgroup per token).
/// Returns `(indices: U32 [T, topk], weights: F32 [T, topk])`.
pub fn metal_moe_softmax_topk_renorm(
    logits: &Tensor,
    topk: usize,
    renorm: bool,
) -> Result<(Tensor, Tensor)> {
    let (num_tokens, num_experts) = logits.dims2()?;
    if num_experts > 512 || topk > 16 || topk > num_experts {
        hanzo_ml::bail!(
            "metal_moe_softmax_topk_renorm: unsupported num_experts={num_experts}, topk={topk}"
        );
    }
    let logits = ensure_contig(logits)?;
    let dtype = logits.dtype();
    let (l_storage, l_layout) = logits.storage_and_layout();
    let Storage::Metal(l_s) = &*l_storage else {
        hanzo_ml::bail!("metal_moe_softmax_topk_renorm: logits must live on Metal");
    };
    let device = l_s.device();
    let out_elems = num_tokens * topk;
    let out_indices = device.new_buffer(out_elems, DType::U32, "moe-topk-indices")?;
    let out_weights = device.new_buffer(out_elems, DType::F32, "moe-topk-weights")?;

    let encoder = device.command_encoder()?;
    encoder.set_label("moe-softmax-topk");
    crate::metal_kernels::call_moe_softmax_topk_renorm(
        device.device(),
        &encoder,
        &crate::metal_kernels::Kernels::new(),
        dtype,
        l_s.buffer(),
        l_layout.start_offset() * dtype.size_in_bytes(),
        &out_indices,
        &out_weights,
        num_tokens,
        num_experts,
        topk,
        renorm,
    )
    .map_err(hanzo_ml::Error::wrap)?;

    let indices = Tensor::from((
        Storage::Metal(MetalStorage::new(
            out_indices,
            device.clone(),
            out_elems,
            DType::U32,
        )),
        Shape::from(vec![num_tokens, topk]),
    ));
    let weights = Tensor::from((
        Storage::Metal(MetalStorage::new(
            out_weights,
            device.clone(),
            out_elems,
            DType::F32,
        )),
        Shape::from(vec![num_tokens, topk]),
    ));
    Ok((indices, weights))
}

/// Fused MoE weighted reduce + sigmoid-gated shared expert add on Metal.
pub fn metal_moe_weighted_reduce_add_shared(
    routed: &Tensor,
    topk_weights: &Tensor,
    shared: &Tensor,
    shared_gate: &Tensor,
    num_tokens: usize,
    topk: usize,
) -> Result<Tensor> {
    let hidden = routed.dim(1)?;
    let dtype = routed.dtype();
    let routed = ensure_contig(routed)?;
    let topk_weights = ensure_contig_dtype(topk_weights, DType::F32)?;
    let shared = ensure_contig_dtype(shared, dtype)?;
    let shared_gate = ensure_contig_dtype(shared_gate, dtype)?;

    let (r_st, r_lo) = routed.storage_and_layout();
    let Storage::Metal(r_s) = &*r_st else {
        hanzo_ml::bail!("expected metal");
    };
    let (w_st, w_lo) = topk_weights.storage_and_layout();
    let Storage::Metal(w_s) = &*w_st else {
        hanzo_ml::bail!("expected metal");
    };
    let (sh_st, sh_lo) = shared.storage_and_layout();
    let Storage::Metal(sh_s) = &*sh_st else {
        hanzo_ml::bail!("expected metal");
    };
    let (sg_st, sg_lo) = shared_gate.storage_and_layout();
    let Storage::Metal(sg_s) = &*sg_st else {
        hanzo_ml::bail!("expected metal");
    };

    let device = r_s.device();
    let out_elems = num_tokens * hidden;
    let output = device.new_buffer(out_elems, dtype, "moe-reduce-add-shared")?;
    let encoder = device.command_encoder()?;
    encoder.set_label("moe-reduce-add-shared");
    crate::metal_kernels::call_moe_weighted_reduce_add_shared(
        device.device(),
        &encoder,
        &crate::metal_kernels::Kernels::new(),
        dtype,
        r_s.buffer(),
        r_lo.start_offset() * dtype.size_in_bytes(),
        w_s.buffer(),
        w_lo.start_offset() * DType::F32.size_in_bytes(),
        sh_s.buffer(),
        sh_lo.start_offset() * dtype.size_in_bytes(),
        sg_s.buffer(),
        sg_lo.start_offset() * dtype.size_in_bytes(),
        &output,
        num_tokens,
        hidden,
        topk,
    )
    .map_err(hanzo_ml::Error::wrap)?;

    Ok(Tensor::from((
        Storage::Metal(MetalStorage::new(output, device.clone(), out_elems, dtype)),
        Shape::from(vec![num_tokens, hidden]),
    )))
}

/// Fused AFQ MoE decode `silu(gate(x, e)) * up(x, e)` in a single Metal pass.
#[allow(clippy::too_many_arguments)]
pub fn afq_moe_gate_up_silu_decode(
    x: &Tensor,
    w_gate: &Tensor,
    s_gate: &Tensor,
    b_gate: &Tensor,
    w_up: &Tensor,
    s_up: &Tensor,
    b_up: &Tensor,
    expert_ids: Option<&Tensor>,
    group_size: AfqGroupSize,
    bits: AfqBits,
) -> Result<Tensor> {
    let (num_tokens, in_vec_size) = x.dims2()?;
    let out_vec_size = w_gate.dim(D::Minus2)?;
    let dtype = s_gate.dtype();
    let x = ensure_contig_dtype(x, dtype)?;
    let topk = match expert_ids {
        Some(ids) => ids.dim(1)?,
        None => 1,
    };
    let ids_owned = match expert_ids {
        Some(ids) => Some(ensure_contig_dtype(ids, DType::U32)?),
        None => None,
    };

    let (x_st, x_lo) = x.storage_and_layout();
    let Storage::Metal(x_s) = &*x_st else {
        hanzo_ml::bail!("expected metal");
    };
    let (wg_st, _) = w_gate.storage_and_layout();
    let Storage::Metal(wg_s) = &*wg_st else {
        hanzo_ml::bail!("expected metal");
    };
    let (sg_st, _) = s_gate.storage_and_layout();
    let Storage::Metal(sg_s) = &*sg_st else {
        hanzo_ml::bail!("expected metal");
    };
    let (bg_st, _) = b_gate.storage_and_layout();
    let Storage::Metal(bg_s) = &*bg_st else {
        hanzo_ml::bail!("expected metal");
    };
    let (wu_st, _) = w_up.storage_and_layout();
    let Storage::Metal(wu_s) = &*wu_st else {
        hanzo_ml::bail!("expected metal");
    };
    let (su_st, _) = s_up.storage_and_layout();
    let Storage::Metal(su_s) = &*su_st else {
        hanzo_ml::bail!("expected metal");
    };
    let (bu_st, _) = b_up.storage_and_layout();
    let Storage::Metal(bu_s) = &*bu_st else {
        hanzo_ml::bail!("expected metal");
    };

    let device = x_s.device();
    let out_elems = num_tokens * topk * out_vec_size;
    let out = device.new_buffer(out_elems, dtype, "moe-qmv-gate-up-silu")?;
    let encoder = device.command_encoder()?;
    encoder.set_label("moe-qmv-gate-up-silu");

    if let Some(ref ids) = ids_owned {
        let (id_st, id_lo) = ids.storage_and_layout();
        let Storage::Metal(id_s) = &*id_st else {
            hanzo_ml::bail!("expected metal");
        };
        crate::metal_kernels::call_moe_qmv_fast_gate_up_silu(
            device.device(),
            &encoder,
            &crate::metal_kernels::Kernels::new(),
            dtype,
            group_size as usize,
            bits as usize,
            wg_s.buffer(),
            sg_s.buffer(),
            bg_s.buffer(),
            wu_s.buffer(),
            su_s.buffer(),
            bu_s.buffer(),
            x_s.buffer(),
            x_lo.start_offset() * dtype.size_in_bytes(),
            Some((
                id_s.buffer(),
                id_lo.start_offset() * DType::U32.size_in_bytes(),
            )),
            &out,
            num_tokens,
            in_vec_size,
            out_vec_size,
            topk,
        )
        .map_err(hanzo_ml::Error::wrap)?;
        Ok(Tensor::from((
            Storage::Metal(MetalStorage::new(out, device.clone(), out_elems, dtype)),
            Shape::from(vec![num_tokens, topk, out_vec_size]),
        )))
    } else {
        crate::metal_kernels::call_moe_qmv_fast_gate_up_silu(
            device.device(),
            &encoder,
            &crate::metal_kernels::Kernels::new(),
            dtype,
            group_size as usize,
            bits as usize,
            wg_s.buffer(),
            sg_s.buffer(),
            bg_s.buffer(),
            wu_s.buffer(),
            su_s.buffer(),
            bu_s.buffer(),
            x_s.buffer(),
            x_lo.start_offset() * dtype.size_in_bytes(),
            None,
            &out,
            num_tokens,
            in_vec_size,
            out_vec_size,
            1,
        )
        .map_err(hanzo_ml::Error::wrap)?;
        Ok(Tensor::from((
            Storage::Metal(MetalStorage::new(out, device.clone(), out_elems, dtype)),
            Shape::from(vec![num_tokens, out_vec_size]),
        )))
    }
}

/// Fused AFQ MoE decode down projection + weighted reduce (+ optional shared expert).
#[allow(clippy::too_many_arguments)]
pub fn afq_moe_down_weighted_decode(
    act: &Tensor,
    w_down: &Tensor,
    s_down: &Tensor,
    b_down: &Tensor,
    expert_ids: &Tensor,
    topk_weights: &Tensor,
    shared: Option<(&Tensor, &Tensor, &Tensor, &Tensor, &Tensor)>,
    group_size: AfqGroupSize,
    bits: AfqBits,
) -> Result<Tensor> {
    let (num_tokens, topk, in_vec_size) = act.dims3()?;
    let out_vec_size = w_down.dim(1)?;
    let dtype = s_down.dtype();
    let act = ensure_contig_dtype(act, dtype)?;
    let ids = ensure_contig_dtype(expert_ids, DType::U32)?;
    let weights = ensure_contig_dtype(topk_weights, DType::F32)?;

    let (a_st, a_lo) = act.storage_and_layout();
    let Storage::Metal(a_s) = &*a_st else {
        hanzo_ml::bail!("expected metal");
    };
    let (wd_st, _) = w_down.storage_and_layout();
    let Storage::Metal(wd_s) = &*wd_st else {
        hanzo_ml::bail!("expected metal");
    };
    let (sd_st, _) = s_down.storage_and_layout();
    let Storage::Metal(sd_s) = &*sd_st else {
        hanzo_ml::bail!("expected metal");
    };
    let (bd_st, _) = b_down.storage_and_layout();
    let Storage::Metal(bd_s) = &*bd_st else {
        hanzo_ml::bail!("expected metal");
    };
    let (id_st, id_lo) = ids.storage_and_layout();
    let Storage::Metal(id_s) = &*id_st else {
        hanzo_ml::bail!("expected metal");
    };
    let (tw_st, tw_lo) = weights.storage_and_layout();
    let Storage::Metal(tw_s) = &*tw_st else {
        hanzo_ml::bail!("expected metal");
    };

    let device = a_s.device();
    let out_elems = num_tokens * out_vec_size;
    let out = device.new_buffer(out_elems, dtype, "moe-qmv-down-weighted")?;
    let encoder = device.command_encoder()?;
    encoder.set_label("moe-qmv-down-weighted");

    if let Some((sw, ss, sb, sact, sgate)) = shared {
        let sact = ensure_contig_dtype(sact, dtype)?;
        let sgate = ensure_contig_dtype(sgate, dtype)?;
        let (sw_st, _) = sw.storage_and_layout();
        let Storage::Metal(sw_s) = &*sw_st else {
            hanzo_ml::bail!("expected metal");
        };
        let (ss_st, _) = ss.storage_and_layout();
        let Storage::Metal(ss_s) = &*ss_st else {
            hanzo_ml::bail!("expected metal");
        };
        let (sb_st, _) = sb.storage_and_layout();
        let Storage::Metal(sb_s) = &*sb_st else {
            hanzo_ml::bail!("expected metal");
        };
        let (sa_st, sa_lo) = sact.storage_and_layout();
        let Storage::Metal(sa_s) = &*sa_st else {
            hanzo_ml::bail!("expected metal");
        };
        let (sg_st, sg_lo) = sgate.storage_and_layout();
        let Storage::Metal(sg_s) = &*sg_st else {
            hanzo_ml::bail!("expected metal");
        };
        crate::metal_kernels::call_moe_qmv_fast_down_weighted(
            device.device(),
            &encoder,
            &crate::metal_kernels::Kernels::new(),
            dtype,
            group_size as usize,
            bits as usize,
            wd_s.buffer(),
            sd_s.buffer(),
            bd_s.buffer(),
            a_s.buffer(),
            a_lo.start_offset() * dtype.size_in_bytes(),
            id_s.buffer(),
            id_lo.start_offset() * DType::U32.size_in_bytes(),
            tw_s.buffer(),
            tw_lo.start_offset() * DType::F32.size_in_bytes(),
            Some((
                sw_s.buffer(),
                ss_s.buffer(),
                sb_s.buffer(),
                sa_s.buffer(),
                sa_lo.start_offset() * dtype.size_in_bytes(),
                sg_s.buffer(),
                sg_lo.start_offset() * dtype.size_in_bytes(),
            )),
            &out,
            num_tokens,
            in_vec_size,
            out_vec_size,
            topk,
        )
        .map_err(hanzo_ml::Error::wrap)?;
    } else {
        crate::metal_kernels::call_moe_qmv_fast_down_weighted(
            device.device(),
            &encoder,
            &crate::metal_kernels::Kernels::new(),
            dtype,
            group_size as usize,
            bits as usize,
            wd_s.buffer(),
            sd_s.buffer(),
            bd_s.buffer(),
            a_s.buffer(),
            a_lo.start_offset() * dtype.size_in_bytes(),
            id_s.buffer(),
            id_lo.start_offset() * DType::U32.size_in_bytes(),
            tw_s.buffer(),
            tw_lo.start_offset() * DType::F32.size_in_bytes(),
            None,
            &out,
            num_tokens,
            in_vec_size,
            out_vec_size,
            topk,
        )
        .map_err(hanzo_ml::Error::wrap)?;
    }

    Ok(Tensor::from((
        Storage::Metal(MetalStorage::new(out, device.clone(), out_elems, dtype)),
        Shape::from(vec![num_tokens, out_vec_size]),
    )))
}

/// Sorted-MoE tiled grouped GEMM via `affine_gather_qmm_rhs`.
#[allow(clippy::too_many_arguments)]
pub fn afq_gather_qmm_rhs_sorted(
    x_sorted: &Tensor,
    w: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    sorted_expert_ids: &Tensor,
    group_size: AfqGroupSize,
    bits: AfqBits,
) -> Result<Tensor> {
    let group_size = group_size as usize;
    let bits = bits as usize;

    if w.dtype() != DType::U32 {
        hanzo_ml::bail!("AFQ weight matrix must be u32");
    }
    if scales.dims() != biases.dims() {
        hanzo_ml::bail!("Scales and biases must share shape");
    }
    if x_sorted.rank() != 2 {
        hanzo_ml::bail!(
            "afq_gather_qmm_rhs_sorted expects x_sorted rank 2 [M,K]; got {:?}",
            x_sorted.dims()
        );
    }
    if w.rank() != 3 {
        hanzo_ml::bail!(
            "afq_gather_qmm_rhs_sorted expects w rank 3 [E,N,K] (transpose=true); got {:?}",
            w.dims()
        );
    }
    if sorted_expert_ids.dtype() != DType::U32 || sorted_expert_ids.rank() != 1 {
        hanzo_ml::bail!(
            "sorted_expert_ids must be u32 rank-1; got dtype={:?} rank={}",
            sorted_expert_ids.dtype(),
            sorted_expert_ids.rank()
        );
    }

    let m = x_sorted.dim(0)?;
    let k = x_sorted.dim(1)?;
    let n = w.dim(1)?;
    let k_w = w.dim(2)? * 32 / bits;
    if k != k_w {
        hanzo_ml::bail!("x_sorted K ({k}) must match w K ({k_w})");
    }
    if sorted_expert_ids.dim(0)? != m {
        hanzo_ml::bail!(
            "sorted_expert_ids len ({}) must match M ({m})",
            sorted_expert_ids.dim(0)?
        );
    }
    assert_eq!(x_sorted.layout().start_offset(), 0);
    assert_eq!(w.layout().start_offset(), 0);
    assert_eq!(scales.layout().start_offset(), 0);
    assert_eq!(biases.layout().start_offset(), 0);
    assert_eq!(sorted_expert_ids.layout().start_offset(), 0);

    let x_sorted = ensure_contig(x_sorted)?;
    let x_s = x_sorted.storage_and_layout().0;
    let Storage::Metal(x_s) = &*x_s else {
        hanzo_ml::bail!("expected metal x_sorted")
    };
    let w_s = w.storage_and_layout().0;
    let Storage::Metal(w_s) = &*w_s else {
        hanzo_ml::bail!("expected metal w")
    };
    let s_s = scales.storage_and_layout().0;
    let Storage::Metal(s_s) = &*s_s else {
        hanzo_ml::bail!("expected metal scales")
    };
    let b_s = biases.storage_and_layout().0;
    let Storage::Metal(b_s) = &*b_s else {
        hanzo_ml::bail!("expected metal biases")
    };
    let i_s = sorted_expert_ids.storage_and_layout().0;
    let Storage::Metal(i_s) = &*i_s else {
        hanzo_ml::bail!("expected metal sorted_expert_ids")
    };

    let device = w_s.device();
    let out_shape = vec![m, n];
    let output = device.new_buffer(out_shape.iter().product(), scales.dtype(), "afq-gather-rhs")?;
    let encoder = device.command_encoder()?;
    encoder.set_label("afq-gather-rhs");

    crate::metal_kernels::call_afq_gather_qmm_rhs(
        device.device(),
        &encoder,
        &crate::metal_kernels::Kernels::new(),
        scales.dtype(),
        x_s.buffer(),
        x_sorted.layout().start_offset() * x_sorted.dtype().size_in_bytes(),
        w_s.buffer(),
        s_s.buffer(),
        b_s.buffer(),
        i_s.buffer(),
        &output,
        m,
        n,
        k,
        bits,
        group_size,
    )
    .map_err(hanzo_ml::Error::wrap)?;

    Ok(Tensor::from((
        Storage::Metal(MetalStorage::new(
            output,
            device.clone(),
            out_shape.iter().product(),
            scales.dtype(),
        )),
        Shape::from(out_shape),
    )))
}

/// Fused gate+up sorted-MoE kernel: computes `y = activation(gate(x)) * up(x)`.
#[allow(clippy::too_many_arguments)]
pub fn afq_gather_qmm_rhs_sorted_gate_up(
    x_sorted: &Tensor,
    w_gate: &Tensor,
    scales_gate: &Tensor,
    biases_gate: &Tensor,
    w_up: &Tensor,
    scales_up: &Tensor,
    biases_up: &Tensor,
    sorted_expert_ids: &Tensor,
    group_size: AfqGroupSize,
    bits: AfqBits,
    act_idx: usize,
) -> Result<Tensor> {
    let group_size = group_size as usize;
    let bits = bits as usize;

    if x_sorted.rank() != 2 {
        hanzo_ml::bail!("expects x_sorted rank 2 [M,K]; got {:?}", x_sorted.dims());
    }
    for (name, w) in [("w_gate", w_gate), ("w_up", w_up)] {
        if w.dtype() != DType::U32 {
            hanzo_ml::bail!("{name} must be u32");
        }
        if w.rank() != 3 {
            hanzo_ml::bail!("{name} expects rank 3 [E,N,K]; got {:?}", w.dims());
        }
    }
    if scales_gate.dims() != biases_gate.dims() || scales_up.dims() != biases_up.dims() {
        hanzo_ml::bail!("Scales/biases shape mismatch");
    }
    if w_gate.dims() != w_up.dims() || scales_gate.dims() != scales_up.dims() {
        hanzo_ml::bail!("Gate and up weight shapes must match");
    }
    if sorted_expert_ids.dtype() != DType::U32 || sorted_expert_ids.rank() != 1 {
        hanzo_ml::bail!("sorted_expert_ids must be u32 rank-1");
    }

    let m = x_sorted.dim(0)?;
    let k = x_sorted.dim(1)?;
    let n = w_gate.dim(1)?;
    let k_w = w_gate.dim(2)? * 32 / bits;
    if k != k_w {
        hanzo_ml::bail!("x K ({k}) must match w K ({k_w})");
    }
    if sorted_expert_ids.dim(0)? != m {
        hanzo_ml::bail!("sorted_expert_ids len must be M");
    }
    for t in [
        x_sorted,
        w_gate,
        scales_gate,
        biases_gate,
        w_up,
        scales_up,
        biases_up,
        sorted_expert_ids,
    ] {
        assert_eq!(t.layout().start_offset(), 0);
    }

    let extract = |t: &Tensor, lbl: &str| -> Result<_> {
        let s = t.storage_and_layout().0;
        let Storage::Metal(s) = &*s else {
            hanzo_ml::bail!("expected metal {lbl}")
        };
        Ok(s.clone())
    };
    let x_sorted = ensure_contig(x_sorted)?;
    let x_s = extract(x_sorted.as_ref(), "x_sorted")?;
    let wg_s = extract(w_gate, "w_gate")?;
    let sg_s = extract(scales_gate, "scales_gate")?;
    let bg_s = extract(biases_gate, "biases_gate")?;
    let wu_s = extract(w_up, "w_up")?;
    let su_s = extract(scales_up, "scales_up")?;
    let bu_s = extract(biases_up, "biases_up")?;
    let i_s = extract(sorted_expert_ids, "sorted_expert_ids")?;

    let device = wg_s.device();
    let out_shape = vec![m, n];
    let output = device.new_buffer(
        out_shape.iter().product(),
        scales_gate.dtype(),
        "afq-gather-rhs-gate-up",
    )?;
    let encoder = device.command_encoder()?;
    encoder.set_label("afq-gather-rhs-gate-up");

    crate::metal_kernels::call_afq_gather_qmm_rhs_gate_up(
        device.device(),
        &encoder,
        &crate::metal_kernels::Kernels::new(),
        scales_gate.dtype(),
        x_s.buffer(),
        x_sorted.layout().start_offset() * x_sorted.dtype().size_in_bytes(),
        wg_s.buffer(),
        sg_s.buffer(),
        bg_s.buffer(),
        wu_s.buffer(),
        su_s.buffer(),
        bu_s.buffer(),
        i_s.buffer(),
        &output,
        m,
        n,
        k,
        bits,
        group_size,
        act_idx,
    )
    .map_err(hanzo_ml::Error::wrap)?;

    Ok(Tensor::from((
        Storage::Metal(MetalStorage::new(
            output,
            device.clone(),
            out_shape.iter().product(),
            scales_gate.dtype(),
        )),
        Shape::from(out_shape),
    )))
}
