use hanzo_ml::{DType, Result, Tensor, D};
use rayon::prelude::*;

use super::*;

/// NeoX rotate-half RoPE over the leading `2·cos.dim(-1)` dims of each head of `x`
/// `[B, H, S, D]`, the rest passing through.
pub(super) fn rope(x: &Tensor, (cos, sin): &(Tensor, Tensor)) -> Result<Tensor> {
    let d = x.dim(D::Minus1)?;
    let r = 2 * cos.dim(D::Minus1)?;
    let head = hanzo_nn::rotary_emb::rope(&x.narrow(D::Minus1, 0, r)?.contiguous()?, cos, sin)?;
    Tensor::cat(&[&head, &x.narrow(D::Minus1, r, d - r)?], D::Minus1)
}

/// `Σ_h ReLU(q_h·kc_j)/√dim` of queries `q` `[rows, heads, dim]` against compressed keys `kc`
/// `[G, dim]`, as `[rows, G]` f32 on their device. Products of bf16 values are exact in f32, so
/// this is the served kernel's arithmetic up to the order of its sums.
///
/// For decode and small batches (`rows <= 16 || rows * G < 65_536`), dispatches the fused
/// single-launch DSL kernel `try_qsa_index_score` (`grid = (G, rows, 1)`). For prefill chunks
/// (`rows > 16 && rows * G >= 65_536`), where `try_qsa_index_score` would launch up to 16.8M
/// scalar 64-thread CTAs per layer (398.5M CTAs across 16K prefill), routes directly to dense
/// F32 GEMM (`q_2d @ kc^T -> relu -> sum(heads) / sqrt(dim)`) with zero transpose copies.
pub(super) fn scores(q: &Tensor, kc: &Tensor) -> Result<Tensor> {
    let (rows, heads, dim) = q.dims3()?;
    let g = kc.dim(0)?;
    let use_fused_scalar_dsl = rows <= 16 || rows.saturating_mul(g) < 65_536;
    if use_fused_scalar_dsl {
        if q.dtype() == kc.dtype() {
            if let Some(s) = hanzo_ml::dflash2_qsa::try_qsa_index_score(q, kc)? {
                return Ok(s);
            }
        } else if matches!(q.dtype(), DType::F32 | DType::F16 | DType::BF16)
            && matches!(kc.dtype(), DType::F32 | DType::F16 | DType::BF16)
        {
            let q32 = if q.dtype() == DType::F32 {
                q.clone()
            } else {
                q.to_dtype(DType::F32)?
            };
            let kc32 = if kc.dtype() == DType::F32 {
                kc.clone()
            } else {
                kc.to_dtype(DType::F32)?
            };
            if let Some(s) = hanzo_ml::dflash2_qsa::try_qsa_index_score(&q32, &kc32)? {
                return Ok(s);
            }
        }
    }
    scores_gemm_f32(q, kc, rows, heads, dim, g)
}

/// Dense F32 GEMM QSA index scorer: `[rows * heads, dim] @ [dim, G] -> relu -> sum(heads) / √dim`.
pub(super) fn scores_gemm_f32(
    q: &Tensor,
    kc: &Tensor,
    rows: usize,
    heads: usize,
    dim: usize,
    g: usize,
) -> Result<Tensor> {
    let q_f32 = q
        .to_dtype(DType::F32)?
        .reshape((rows * heads, dim))?
        .contiguous()?;
    let kc_f32 = kc.to_dtype(DType::F32)?.contiguous()?;
    let s = q_f32
        .matmul(&kc_f32.t()?)?
        .relu()?
        .reshape((rows, heads, g))?
        .sum(1)?;
    s / (dim as f64).sqrt()
}

/// GPU-only top-`cfg.blocks` group IDs `[sparse_n, cfg.blocks]` (u32, ascending, padded with
/// `u32::MAX`) for consecutive query positions `pos_start..pos_start + sparse_n`, with ZERO
/// GPU->CPU synchronization. Returns `Ok(None)` if the GPU top-k kernel is unavailable.
pub(super) fn select_top_groups_gpu(
    iq: &Tensor,
    kc: &Tensor,
    pos_start: usize,
    sparse_n: usize,
    cfg: &Config,
) -> Result<Option<Tensor>> {
    if iq.device().is_cpu() || sparse_n == 0 {
        return Ok(None);
    }
    let groups = kc.dim(0)?;
    let visible = |p: usize| cfg.visible(p).min(groups);
    let max_span = visible(pos_start + sparse_n - 1).max(1);
    let per = (SCORE_BYTES / (4 * (2 * cfg.heads + 1) * max_span)).max(1);
    let iq = iq.contiguous()?;
    let mut chunks = Vec::with_capacity(sparse_n.div_ceil(per));
    let mut offset = 0usize;
    while offset < sparse_n {
        let len = (sparse_n - offset).min(per);
        let cols = visible(pos_start + offset + len - 1);
        if cols == 0 {
            return Ok(None);
        }
        let s_gpu = scores(&iq.narrow(0, offset, len)?, &kc.narrow(0, 0, cols)?)?;
        let mut meta = Vec::with_capacity(len * 3);
        for r in 0..len {
            meta.push(visible(pos_start + offset + r) as u32);
            meta.push(0u32);
            meta.push(0u32);
        }
        let meta_t = Tensor::from_vec(meta, (len * 3,), iq.device())?;
        let Some(top_ids) =
            hanzo_ml::dflash2_qsa::try_qsa_topk_expand(&s_gpu, &meta_t, cfg.blocks, 1, cfg.blocks)?
        else {
            return Ok(None);
        };
        chunks.push(top_ids);
        offset += len;
    }
    if chunks.len() == 1 {
        Ok(Some(chunks.pop().unwrap()))
    } else {
        Ok(Some(Tensor::cat(&chunks, 0)?))
    }
}

/// Dense causal prefix attention over `[a .. a + dense_n)` where every query position satisfies
/// `p < cfg.width()` (so QSA keeps 100% of causal keys `0..=p`). Runs on ALL GPUs (`Metal`,
/// `CUDA`, `ROCm`, `Vulkan`) without CPU `select()` or CPU union/mask construction.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_dense_prefix_gpu(
    q_seq: &Tensor,
    main: &Pair<'_>,
    a: usize,
    dense_n: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Result<Option<Tensor>> {
    if dense_n <= 1 || q_seq.device().is_cpu() {
        return Ok(None);
    }
    let kv_len = a + dense_n;
    let dense_kv = match main {
        Pair::Eager(k_cache, v_cache) => Some((
            k_cache.narrow(2, 0, kv_len)?.contiguous()?,
            v_cache.narrow(2, 0, kv_len)?.contiguous()?,
        )),
        Pair::Paged { .. } => {
            let tokens_gpu = Tensor::arange(0u32, kv_len as u32, q_seq.device())?;
            if let (Some(k_rows), Some(v_rows)) = (
                main.try_rows_by_tokens(&tokens_gpu, true)?,
                main.try_rows_by_tokens(&tokens_gpu, false)?,
            ) {
                Some((
                    k_rows.unsqueeze(0)?.contiguous()?,
                    v_rows.unsqueeze(0)?.contiguous()?,
                ))
            } else {
                let toks: Vec<u32> = (0..kv_len as u32).collect();
                let at = main.at(&toks)?;
                Some((
                    main.keys(&at)?.unsqueeze(0)?.contiguous()?,
                    main.values(&at)?.unsqueeze(0)?.contiguous()?,
                ))
            }
        }
    };
    let Some((k_dense, v_dense)) = dense_kv else {
        return Ok(None);
    };
    let q_dense = q_seq.narrow(1, 0, dense_n)?.unsqueeze(0)?.contiguous()?;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    #[cfg(feature = "metal")]
    if q_seq.device().is_metal()
        && matches!(q_seq.dtype(), DType::BF16 | DType::F16)
        && matches!(head_dim, 32 | 64 | 72 | 80 | 96 | 128 | 256)
    {
        let y_dense = hanzo_nn::ops::sdpa(&q_dense, &k_dense, &v_dense, None, true, scale, 1.0)?
            .squeeze(0)?;
        crate::models::zen7_telemetry::record_qsa_dense_prefix_gpu(dense_n);
        return Ok(Some(y_dense));
    }

    if !q_seq.device().is_metal() {
        let fa_cfg = hanzo_ml::flash_attn::FlashAttnConfig::causal(scale);
        if let Some(y_dense) =
            hanzo_ml::flash_attn::try_flash_attn_contiguous(&q_dense, &k_dense, &v_dense, fa_cfg)?
        {
            crate::models::zen7_telemetry::record_qsa_dense_prefix_gpu(dense_n);
            return Ok(Some(y_dense.squeeze(0)?));
        }
        #[cfg(feature = "cuda")]
        if q_seq.device().is_cuda()
            && a == 0
            && crate::using_flash_attn()
            && matches!(q_seq.dtype(), DType::F16 | DType::BF16)
            && head_dim <= 256
            && head_dim % 8 == 0
        {
            let q_fa = q_dense.transpose(1, 2)?.contiguous()?;
            let k_fa = k_dense.transpose(1, 2)?.contiguous()?;
            let v_fa = v_dense.transpose(1, 2)?.contiguous()?;
            let sdpa_params = crate::attention::SdpaParams {
                n_kv_groups: heads / kv_heads,
                softcap: None,
                softmax_scale: scale,
                sliding_window: None,
                sinks: None,
            };
            let flash = crate::pipeline::text_models_inputs_processor::FlashParams::empty(true);
            let y_dense =
                crate::attention::flash_attn(&q_fa, &k_fa, &v_fa, Some(&flash), &sdpa_params)?
                    .transpose(1, 2)?
                    .squeeze(0)?;
            crate::models::zen7_telemetry::record_qsa_dense_prefix_gpu(dense_n);
            return Ok(Some(y_dense));
        }
    }

    // Portable GPU fallback (ROCm / Vulkan / Metal F32): standard tiled SDPA with causal mask.
    let mut mask_vals = vec![f32::NEG_INFINITY; dense_n * kv_len];
    for qi in 0..dense_n {
        let limit = (a + qi + 1).min(kv_len);
        mask_vals[qi * kv_len..qi * kv_len + limit].fill(0.0);
    }
    let mask = Tensor::from_vec(mask_vals, (1, 1, dense_n, kv_len), q_seq.device())?
        .to_dtype(q_seq.dtype())?;
    let sdpa_params = crate::attention::SdpaParams {
        n_kv_groups: heads / kv_heads,
        softcap: None,
        softmax_scale: scale,
        sliding_window: None,
        sinks: None,
    };
    let y_dense = crate::attention::Sdpa
        .run_attention_noflash(
            &q_dense,
            &k_dense,
            &v_dense,
            Some(&mask),
            &sdpa_params,
            true,
        )?
        .squeeze(0)?;
    crate::models::zen7_telemetry::record_qsa_dense_prefix_gpu(dense_n);
    Ok(Some(y_dense))
}

/// Fused zero-sync GPU QSA sparse prefill over `[dense_n..n)` (or `[0..n)` when `a >= cfg.width()`).
///
/// - On Metal (`BF16`/`F16`, `head_dim == 256`), uses the SIMD-group shared-SRAM kernels for both
///   `Pair::Eager` and `Pair::Paged` (`Key`/`Value` or `Hnd`, including fused `F8E4M3` dequant).
/// - On Vulkan (Intel Xe2 / AMD / NVIDIA), CUDA, ROCm, and Metal fallback (`F32` / other head dims),
///   dispatches the canonical cross-backend DSL `hanzo_ml::dflash2_qsa::try_qsa_sparse_prefill`.
pub(super) fn try_sparse_prefill_gpu(
    q_sparse: &Tensor,
    iq_sparse: &Tensor,
    kc: &Tensor,
    main: &Pair<'_>,
    pos_start: usize,
    cfg: &Config,
) -> Result<Option<Tensor>> {
    let sparse_n = q_sparse.dim(1)?;
    if sparse_n == 0 || q_sparse.device().is_cpu() {
        return Ok(None);
    }
    let Some(top_groups) = select_top_groups_gpu(iq_sparse, kc, pos_start, sparse_n, cfg)? else {
        return Ok(None);
    };

    #[cfg(feature = "metal")]
    if q_sparse.device().is_metal() {
        match main {
            Pair::Eager(k_cache, v_cache) => {
                if let Some(y) = crate::metal::qsa::try_qsa_sparse_prefill_eager_metal(
                    q_sparse,
                    k_cache,
                    v_cache,
                    &top_groups,
                    cfg.ratio,
                    pos_start,
                )? {
                    crate::models::zen7_telemetry::record_qsa_sparse_prefill_metal(sparse_n);
                    return Ok(Some(y));
                }
            }
            Pair::Paged {
                k,
                v,
                k_scale,
                v_scale,
                layout,
                table,
                table_gpu,
                size,
                ..
            } => {
                let (k_layout, v_layout, kv_heads, x_vec) = match layout {
                    (Layout::Key, Layout::Value) => {
                        let (_, kvh, _, _, xv) = k.dims5()?;
                        (0u32, 1u32, kvh, xv)
                    }
                    (Layout::Hnd, Layout::Hnd) => {
                        let (_, kvh, _, _) = k.dims4()?;
                        (2u32, 2u32, kvh, 1usize)
                    }
                    _ => return Ok(None),
                };
                let owned_bt;
                let bt_gpu = match table_gpu {
                    Some(t) if t.device().same_device(q_sparse.device()) => t,
                    Some(t) => {
                        owned_bt = t.to_device(q_sparse.device())?;
                        &owned_bt
                    }
                    None => {
                        owned_bt = Tensor::from_slice(table, table.len(), q_sparse.device())?;
                        &owned_bt
                    }
                };
                if let Some(y) = crate::metal::qsa::try_qsa_sparse_prefill_paged_metal(
                    q_sparse,
                    k,
                    v,
                    *k_scale,
                    *v_scale,
                    &top_groups,
                    bt_gpu,
                    k_layout,
                    v_layout,
                    kv_heads,
                    *size,
                    x_vec,
                    cfg.ratio,
                    pos_start,
                )? {
                    crate::models::zen7_telemetry::record_qsa_sparse_prefill_metal(sparse_n);
                    return Ok(Some(y));
                }
            }
        }
    }

    // Cross-backend GPU DSL fallback (Vulkan Intel Xe2/AMD, CUDA, Metal F32 / non-256 head_dim).
    let out = match main {
        Pair::Eager(k_cache, v_cache) => {
            let (_, kv_heads, kv_stride, _) = k_cache.dims4()?;
            hanzo_ml::dflash2_qsa::try_qsa_sparse_prefill(
                q_sparse,
                k_cache,
                v_cache,
                &top_groups,
                None,
                kv_heads,
                kv_stride,
                cfg.ratio,
                pos_start,
                0,
                1,
                1,
            )?
        }
        Pair::Paged {
            k,
            v,
            layout,
            table,
            table_gpu,
            size,
            ..
        } => {
            let (kv_layout, kv_heads, x_vec) = match layout {
                (Layout::Key, Layout::Value) => {
                    let (_, kvh, _, _, xv) = k.dims5()?;
                    (1u32, kvh, xv)
                }
                (Layout::Hnd, Layout::Hnd) => {
                    let (_, kvh, _, _) = k.dims4()?;
                    (2u32, kvh, 1usize)
                }
                _ => return Ok(None),
            };
            let owned_bt;
            let bt_gpu = match table_gpu {
                Some(t) if t.device().same_device(q_sparse.device()) => t,
                Some(t) => {
                    owned_bt = t.to_device(q_sparse.device())?;
                    &owned_bt
                }
                None => {
                    owned_bt = Tensor::from_slice(table, table.len(), q_sparse.device())?;
                    &owned_bt
                }
            };
            hanzo_ml::dflash2_qsa::try_qsa_sparse_prefill(
                q_sparse,
                k,
                v,
                &top_groups,
                Some(bt_gpu),
                kv_heads,
                0,
                cfg.ratio,
                pos_start,
                kv_layout,
                *size,
                x_vec,
            )?
        }
    };
    if out.is_some() {
        crate::models::zen7_telemetry::record_qsa_sparse_prefill_dsl(sparse_n);
    }
    Ok(out)
}

/// Fused zero-sync ROCm/HIP QSA prefill & DFlash verify over `[pos_start..pos_start + n)`.
/// Supports both `Pair::Eager` and `Pair::Paged` (Standard 5D-K/4D-V and HND) in BF16/F16.
/// Splits any `pos < cfg.width()` prefix into direct causal dense HIP attention (`top_groups=None`,
/// zero score/topk work, zero N×N matrix) and runs GPU radix top-k + fused HIP sparse attention
/// on the `pos >= cfg.width()` tail with zero GPU->CPU syncs.
#[cfg(feature = "rocm")]
pub(super) fn try_sparse_prefill_rocm(
    q_seq: &Tensor,
    iq_seq: &Tensor,
    kc: &Tensor,
    main: &Pair<'_>,
    pos_start: usize,
    cfg: &Config,
) -> Result<Option<Tensor>> {
    let n = q_seq.dim(1)?;
    if n == 0 || !q_seq.device().is_rocm() {
        return Ok(None);
    }

    let dispatch = |q_part: &Tensor,
                    top_groups: Option<&Tensor>,
                    p_start: usize|
     -> Result<Option<Tensor>> {
        match main {
            Pair::Eager(k_cache, v_cache) => crate::rocm::qsa::try_qsa_sparse_prefill_eager_rocm(
                q_part, k_cache, v_cache, top_groups, cfg.ratio, p_start,
            ),
            Pair::Paged {
                k,
                v,
                k_scale,
                v_scale,
                layout,
                table,
                table_gpu,
                size,
                ..
            } => {
                let is_hnd = match layout {
                    (Layout::Key, Layout::Value) => false,
                    (Layout::Hnd, Layout::Hnd) => true,
                    _ => return Ok(None),
                };
                let owned_bt;
                let bt_gpu = match table_gpu {
                    Some(t) if t.device().same_device(q_part.device()) => t,
                    Some(t) => {
                        owned_bt = t.to_device(q_part.device())?;
                        &owned_bt
                    }
                    None => {
                        owned_bt = Tensor::from_slice(table, table.len(), q_part.device())?;
                        &owned_bt
                    }
                };
                crate::rocm::qsa::try_qsa_sparse_prefill_paged_rocm(
                    q_part, k, v, *k_scale, *v_scale, bt_gpu, *size, is_hnd, top_groups, cfg.ratio,
                    p_start,
                )
            }
        }
    };

    let dense_n = if pos_start < cfg.width() {
        (cfg.width() - pos_start).min(n)
    } else {
        0
    };

    let y_dense = if dense_n > 0 {
        let q_dense = q_seq.narrow(1, 0, dense_n)?;
        let Some(y) = dispatch(&q_dense, None, pos_start)? else {
            return Ok(None);
        };
        if dense_n == n {
            return Ok(Some(y));
        }
        Some(y)
    } else {
        None
    };

    let sparse_n = n - dense_n;
    let q_sparse = if dense_n > 0 {
        q_seq.narrow(1, dense_n, sparse_n)?
    } else {
        q_seq.clone()
    };
    let iq_sparse = if dense_n > 0 {
        iq_seq.narrow(0, dense_n, sparse_n)?
    } else {
        iq_seq.clone()
    };
    let Some(top_groups) =
        select_top_groups_gpu(&iq_sparse, kc, pos_start + dense_n, sparse_n, cfg)?
    else {
        return Ok(None);
    };
    let Some(y_sparse) = dispatch(&q_sparse, Some(&top_groups), pos_start + dense_n)? else {
        return Ok(None);
    };
    if dense_n > 0 {
        crate::models::zen7_telemetry::record_qsa_dense_prefix_gpu(dense_n);
    }
    crate::models::zen7_telemetry::record_qsa_sparse_prefill_rocm(sparse_n);
    match y_dense {
        Some(yd) => Ok(Some(Tensor::cat(&[&yd, &y_sparse], 1)?)),
        None => Ok(Some(y_sparse)),
    }
}

/// Fused zero-sync CUDA QSA sparse prefill/verify over `[dense_n..n)` (or `[0..n)` when
/// `a >= cfg.width()`), supporting eager KV and paged KV (Standard BF16/F16, Standard `F8E4M3`
/// with scales, and FlashInfer HND BF16/F16).
#[cfg(feature = "cuda")]
pub(super) fn try_sparse_prefill_cuda(
    q_sparse: &Tensor,
    iq_sparse: &Tensor,
    kc: &Tensor,
    main: &Pair<'_>,
    pos_start: usize,
    cfg: &Config,
) -> Result<Option<Tensor>> {
    if !crate::cuda::qsa::qsa_cuda_prefill_enabled() {
        return Ok(None);
    }
    let sparse_n = q_sparse.dim(1)?;
    if sparse_n == 0 || !q_sparse.device().is_cuda() {
        return Ok(None);
    }
    let Some(top_groups) = select_top_groups_gpu(iq_sparse, kc, pos_start, sparse_n, cfg)? else {
        return Ok(None);
    };
    let out = match main {
        Pair::Eager(k_cache, v_cache) => crate::cuda::qsa::try_qsa_sparse_prefill_eager_cuda(
            q_sparse,
            k_cache,
            v_cache,
            &top_groups,
            cfg.ratio,
            pos_start,
        )?,
        Pair::Paged {
            k,
            v,
            k_scale,
            v_scale,
            layout,
            table,
            table_gpu,
            size,
            ..
        } => {
            let paged_layout = match layout {
                (Layout::Key, Layout::Value) => {
                    let (_, _, _, _, x_vec) = k.dims5()?;
                    if k.dtype() == DType::F8E4M3 {
                        crate::cuda::qsa::QsaCudaPagedLayout::StandardFp8 { x_vec }
                    } else {
                        crate::cuda::qsa::QsaCudaPagedLayout::Standard { x_vec }
                    }
                }
                (Layout::Hnd, Layout::Hnd) => crate::cuda::qsa::QsaCudaPagedLayout::Hnd,
                _ => return Ok(None),
            };
            let owned_bt;
            let bt_gpu = match table_gpu {
                Some(t) if t.device().same_device(q_sparse.device()) => t,
                Some(t) => {
                    owned_bt = t.to_device(q_sparse.device())?;
                    &owned_bt
                }
                None => {
                    owned_bt = Tensor::from_slice(table, table.len(), q_sparse.device())?;
                    &owned_bt
                }
            };
            crate::cuda::qsa::try_qsa_sparse_prefill_paged_cuda(
                q_sparse,
                k,
                v,
                &top_groups,
                bt_gpu,
                paged_layout,
                *size,
                *k_scale,
                *v_scale,
                cfg.ratio,
                pos_start,
            )?
        }
    };
    if out.is_some() {
        crate::models::zen7_telemetry::record_qsa_sparse_prefill_cuda(sparse_n);
    }
    Ok(out)
}

/// Tokens each query attends, ascending: the tokens of its best `blocks` visible groups, then its
/// open tail group.
///
/// `q` `[S, heads, dim]` holds queries at positions `pos`; `kc` `[G, dim]` holds the sequence's
/// `G = len / ratio` compressed keys. A query at `p` sees group `j < min((p+1)/ratio, G)` and
/// scores it by [`scores`]. The groups are ranked as the served kernel ranks them ([`top`]) and
/// expanded with the tail. Only queries that must drop a group are scored, as many at a time as
/// keep their scores within [`SCORE_BYTES`].
pub(crate) fn select(
    q: &Tensor,
    kc: &Tensor,
    pos: &[usize],
    cfg: &Config,
) -> Result<Vec<Vec<u32>>> {
    let (rows, heads, dim) = q.dims3()?;
    let groups = kc.dim(0)?;
    if (heads, dim) != (cfg.heads, cfg.dim) || kc.dims() != [groups, cfg.dim] {
        hanzo_ml::bail!(
            "QSA query {:?} or keys {:?} disagree with {cfg:?}",
            q.dims(),
            kc.dims()
        );
    }
    if pos.len() != rows {
        hanzo_ml::bail!("{} positions for {rows} queries", pos.len());
    }
    let q = q.contiguous()?;
    let visible = |p: usize| cfg.visible(p).min(groups);
    let expand = |kept: Vec<usize>, p: usize| -> Vec<u32> {
        let tail = cfg.visible(p) * cfg.ratio..=p;
        kept.into_iter()
            .flat_map(|j| j * cfg.ratio..(j + 1) * cfg.ratio)
            .chain(tail)
            .map(|t| t as u32)
            .collect()
    };
    let mut out: Vec<Vec<u32>> = pos
        .iter()
        .map(|&p| {
            if visible(p) <= cfg.blocks {
                expand((0..visible(p)).collect(), p)
            } else {
                Vec::new()
            }
        })
        .collect();
    let ranked: Vec<usize> = (0..rows)
        .filter(|&i| visible(pos[i]) > cfg.blocks)
        .collect();
    let Some(span) = ranked.iter().map(|&i| visible(pos[i])).max() else {
        return Ok(out);
    };
    let per = (SCORE_BYTES / (4 * (2 * heads + 1) * span)).max(1);
    for chunk in ranked.chunks(per) {
        let cols = chunk.iter().map(|&i| visible(pos[i])).max().unwrap_or(0);
        let ids: Vec<u32> = chunk.iter().map(|&i| i as u32).collect();
        let ids = Tensor::from_vec(ids, chunk.len(), q.device())?;
        let s_gpu = scores(&q.index_select(&ids, 0)?, &kc.narrow(0, 0, cols)?)?;
        if !q.device().is_cpu() {
            // Canonical DSL GPU radix top-k: handles arbitrary `blocks` (e.g. Zen7 `blocks=512`)
            // and varying per-row causal `visible(pos[i])`, returning ascending group IDs.
            let mut meta = Vec::with_capacity(chunk.len() * 3);
            for &i in chunk {
                meta.push(visible(pos[i]) as u32);
                meta.push(0u32);
                meta.push(0u32);
            }
            let meta_t = Tensor::from_vec(meta, (chunk.len() * 3,), q.device())?;
            if let Some(top_ids) = hanzo_ml::dflash2_qsa::try_qsa_topk_expand(
                &s_gpu, &meta_t, cfg.blocks, 1, cfg.blocks,
            )? {
                crate::models::zen7_telemetry::record_qsa_gpu_to_cpu_sync();
                let top_rows = top_ids.to_vec2::<u32>()?;
                for (&i, top_row) in chunk.iter().zip(top_rows) {
                    let kept: Vec<usize> = top_row
                        .into_iter()
                        .take_while(|&idx| idx != u32::MAX)
                        .map(|idx| idx as usize)
                        .collect();
                    out[i] = expand(kept, pos[i]);
                }
                continue;
            }
        }
        if !q.device().is_cpu() {
            crate::models::zen7_telemetry::record_qsa_gpu_to_cpu_sync();
        }
        let s = s_gpu.to_vec2::<f32>()?;
        let rows: Vec<Vec<u32>> = chunk
            .par_iter()
            .zip(s.par_iter())
            .map(|(&i, row)| expand(top(&row[..visible(pos[i])], cfg.blocks), pos[i]))
            .collect();
        for (&i, row) in chunk.iter().zip(rows) {
            out[i] = row;
        }
    }
    Ok(out)
}

/// Indices of the `k` best scores, ascending, as the served DET top-k picks them: value
/// descending, ties to the lower index, -0 tying +0; every index when there are at most `k`.
pub(super) fn top(score: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..score.len()).collect();
    if k < idx.len() {
        let key = |i: usize| if score[i] == 0.0 { 0.0 } else { score[i] };
        idx.select_nth_unstable_by(k - 1, |&a, &b| key(b).total_cmp(&key(a)).then(a.cmp(&b)));
        idx.truncate(k);
        idx.sort_unstable();
    }
    idx
}
