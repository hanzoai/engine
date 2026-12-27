use hanzo_ml::{DType, Device, Result, Tensor};

use crate::attention::AttentionMask;
use crate::models::quantized_qwen3_5_moe::GatedFullAttention;
use crate::pipeline::KvCache;

use super::*;

/// One QSA attention layer on `u` `[B, S, hidden]`: `attn`'s projections and output around
/// attention restricted to `indexer`'s selections, as `attn.forward` returns it.
#[allow(dead_code)]
pub(crate) fn forward(
    attn: &GatedFullAttention,
    indexer: &Indexer,
    u: &Tensor,
    mask: &AttentionMask,
    cos_sin: &(Tensor, Tensor),
    batch: &Batch,
    store: Store<'_>,
) -> Result<Tensor> {
    forward_with_deltas(attn, indexer, u, mask, cos_sin, batch, store, 0, &[])
}

/// [`forward`] with optional per-batch-row [`hanzo_quant::CompressedDeltaBundle`] residuals on
/// `self_attn.{q_proj, k_proj, v_proj, o_proj}` (zero overhead when inactive).
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_with_deltas(
    attn: &GatedFullAttention,
    indexer: &Indexer,
    u: &Tensor,
    mask: &AttentionMask,
    cos_sin: &(Tensor, Tensor),
    batch: &Batch,
    store: Store<'_>,
    layer_idx: usize,
    deltas: &[crate::models::zen7_adapters::RowDeltaStack],
) -> Result<Tensor> {
    let (b_sz, seq, _) = u.dims3()?;
    if !indexer.cfg.compatible_with(&batch.cfg) || batch.spans.len() != b_sz {
        hanzo_ml::bail!("QSA: a forward of {b_sz} rows read with another batch");
    }
    let cfg = batch.cfg;
    let (q, k, v, gate) = attn.project_with_deltas(u, cos_sin, layer_idx, deltas)?;
    let (main_paged, index_paged, meta) = match store.paged {
        Some((main, index, meta)) => (Some(main), Some(index), Some(meta)),
        None => (None, None, None),
    };

    // Fast graph-capture-safe single-token decode path (B==1 dense/group-closing/sparse,
    // and B>1 unified batched dense/sparse/mixed with arbitrary per-sequence group-closing phases):
    // reads every per-step parameter from fixed-address device buffers with zero host syncs,
    // zero `Tensor::from_vec`, and fixed tensor shapes.
    if let Some(gs) = batch.graph_state.as_ref() {
        crate::models::zen7_telemetry::record_qsa_decode_graph_step();
        let (Some(main), Some(index), Some(meta)) = (main_paged, index_paged, meta) else {
            hanzo_ml::bail!("QSA graph decode requires paged KV and index caches");
        };
        if gs.batch_size > 1 {
            let cap_groups_opt = gs.sparse_out_width;
            let (iq_opt, raw) = if cap_groups_opt.is_some() {
                let (iq, raw) = indexer.project(u, cos_sin)?;
                (Some(iq), raw)
            } else {
                (None, indexer.k.forward(u)?)
            };
            let raw = raw.to_dtype(k.dtype())?;
            let close_mask = gs.batch_close_mask.as_ref().ok_or_else(|| {
                hanzo_ml::Error::msg("QSA batched graph decode: missing close_mask")
            })?;
            let keys = if cfg.ratio > 1 {
                let prior_tokens = gs.batch_prior_tokens.as_ref().ok_or_else(|| {
                    hanzo_ml::Error::msg("QSA batched graph decode: missing prior_tokens")
                })?;
                let is_hnd = match Layout::of(&index.0, &index.1)? {
                    (Layout::Key, Layout::Value) => false,
                    (Layout::Hnd, Layout::Hnd) => true,
                    other => {
                        hanzo_ml::bail!(
                            "QSA batched graph decode does not support packed U32 index layout {other:?}; fall back to eager decode"
                        );
                    }
                };
                #[cfg(feature = "rocm")]
                let prior = if index.1.device().is_rocm() {
                    crate::rocm::qsa::qsa_gather_batched_index_values_rocm(
                        &index.1,
                        indexer.kv_scales().1,
                        &gs.table_gpu,
                        prior_tokens,
                        close_mask,
                        cfg.dim,
                        gs.block_size,
                        gs.table_stride,
                        is_hnd,
                        raw.dtype(),
                    )?
                } else {
                    crate::cuda::qsa::qsa_gather_batched_index_values_cuda(
                        &index.1,
                        indexer.kv_scales().1,
                        &gs.table_gpu,
                        prior_tokens,
                        close_mask,
                        cfg.dim,
                        gs.block_size,
                        gs.table_stride,
                        is_hnd,
                        raw.dtype(),
                    )?
                };
                #[cfg(not(feature = "rocm"))]
                let prior = crate::cuda::qsa::qsa_gather_batched_index_values_cuda(
                    &index.1,
                    indexer.kv_scales().1,
                    &gs.table_gpu,
                    prior_tokens,
                    close_mask,
                    cfg.dim,
                    gs.block_size,
                    gs.table_stride,
                    is_hnd,
                    raw.dtype(),
                )?;
                Tensor::cat(&[&prior, &raw], 1)?.reshape((b_sz * cfg.ratio, cfg.dim))?
            } else {
                raw.reshape((b_sz, cfg.dim))?
            };
            let group_cos_sin = match &gs.group_cos_sin {
                Some((cos, sin))
                    if cos.device().same_device(raw.device()) && cos.dtype() == raw.dtype() =>
                {
                    (cos.clone(), sin.clone())
                }
                _ => {
                    let gpos = gs.batch_group_start_pos.as_ref().ok_or_else(|| {
                        hanzo_ml::Error::msg("QSA batched graph decode: missing group_start_pos")
                    })?;
                    let p = gpos.reshape((1, 1, b_sz))?;
                    let planes = Tensor::cat(&[&p, &p, &p], 0)?;
                    attn.rotary_cos_sin(&planes, raw.dtype())?
                }
            };
            let compressed = indexer.compress(&keys, &group_cos_sin)?.unsqueeze(1)?;
            let mask_col = close_mask
                .reshape((b_sz, 1, 1))?
                .to_dtype(compressed.dtype())?;
            let closed = compressed.broadcast_mul(&mask_col)?;
            let write_dtype = match index.0.dtype() {
                DType::F8E4M3 | DType::U32 => raw.dtype(),
                other => other,
            };
            let idx_rows = |t: &Tensor| t.reshape((b_sz, 1, cfg.dim))?.to_dtype(write_dtype);
            indexer.write_paged(&idx_rows(&closed)?, &idx_rows(&raw)?, index, meta)?;
            let Some(cap_groups) = cap_groups_opt else {
                let y = attn.attend(&q, &k, &v, mask, store.kv, Some((main.clone(), meta)))?;
                return attn.output_with_deltas(&y, &gate, u.dtype(), layer_idx, deltas);
            };
            if attn.stateless() {
                hanzo_ml::bail!(
                    "training attends densely: the context must fit the indexer budget"
                );
            }
            let (_heads, kv_heads, head_dim) = attn.heads();
            let kv_rows = |t: &Tensor| t.transpose(1, 2)?.reshape((b_sz, kv_heads, head_dim));
            attn.write_paged(&kv_rows(&k)?, &kv_rows(&v)?, main, meta)?;
            #[cfg(feature = "cuda")]
            {
                let iq = iq_opt.as_ref().ok_or_else(|| {
                    hanzo_ml::Error::msg("QSA batched sparse graph decode: missing indexer queries")
                })?;
                let row_meta = gs.step_words.narrow(0, 0, b_sz * 3)?;
                let ctx_lens = gs.step_words.narrow(0, b_sz * 3, b_sz)?;
                let y_out = try_run_batched_sparse_decode_cuda(
                    &q,
                    iq,
                    main,
                    attn.kv_scales(),
                    index,
                    indexer.kv_scales(),
                    &gs.table_gpu,
                    &row_meta,
                    &ctx_lens,
                    gs.block_size,
                    gs.table_stride,
                    cap_groups,
                    &cfg,
                )?
                .ok_or_else(|| {
                    hanzo_ml::Error::msg(
                        "QSA batched sparse graph decode: CUDA sparse decode kernel unavailable",
                    )
                })?;
                return attn.output_with_deltas(&y_out, &gate, u.dtype(), layer_idx, deltas);
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (cap_groups, iq_opt);
                hanzo_ml::bail!("QSA batched sparse graph decode requires the cuda feature");
            }
        }
        let is_sparse = gs.sparse_out_width.is_some();
        let (iq_opt, raw) = if is_sparse {
            let (iq, raw) = indexer.project(u, cos_sin)?;
            (Some(iq), raw)
        } else {
            (None, indexer.k.forward(u)?)
        };
        let raw = raw.to_dtype(k.dtype())?;
        let index_pair = batch.pair(
            0,
            store.index,
            Some(index),
            indexer.kv_scales(),
            Some(raw.dtype()),
        )?;
        let closed = if gs.closes_group {
            let raw_2d = raw.get(0)?;
            let keys = if cfg.ratio > 1 {
                let prior_tokens = gs.step_words.narrow(0, 3, cfg.ratio - 1)?;
                let prior = index_pair
                    .try_rows_by_tokens(&prior_tokens, false)?
                    .ok_or_else(|| {
                        hanzo_ml::Error::msg(
                            "QSA graph decode: paged index prior gather unavailable",
                        )
                    })?
                    .squeeze(0)?;
                Tensor::cat(&[&prior, &raw_2d], 0)?
            } else {
                raw_2d
            };
            let group_cos_sin = match &gs.group_cos_sin {
                Some((cos, sin))
                    if cos.device().same_device(raw.device()) && cos.dtype() == raw.dtype() =>
                {
                    (cos.clone(), sin.clone())
                }
                _ => {
                    let p = gs.step_words.narrow(0, 3, 1)?.reshape((1, 1, 1))?;
                    let planes = Tensor::cat(&[&p, &p, &p], 0)?;
                    attn.rotary_cos_sin(&planes, raw.dtype())?
                }
            };
            indexer.compress(&keys, &group_cos_sin)?.unsqueeze(0)?
        } else {
            Tensor::zeros((1, 1, cfg.dim), raw.dtype(), raw.device())?
        };
        let write_dtype = match index.0.dtype() {
            DType::F8E4M3 | DType::U32 => raw.dtype(),
            other => other,
        };
        let idx_rows = |t: &Tensor| t.reshape((1, 1, cfg.dim))?.to_dtype(write_dtype);
        indexer.write_paged(&idx_rows(&closed)?, &idx_rows(&raw)?, index, meta)?;

        let Some(out_width) = gs.sparse_out_width else {
            let y = attn.attend(&q, &k, &v, mask, store.kv, Some((main.clone(), meta)))?;
            return attn.output_with_deltas(&y, &gate, u.dtype(), layer_idx, deltas);
        };

        if attn.stateless() {
            hanzo_ml::bail!("training attends densely: the context must fit the indexer budget");
        }
        let (heads, kv_heads, head_dim) = attn.heads();
        let kv_rows = |t: &Tensor| t.transpose(1, 2)?.reshape((1, kv_heads, head_dim));
        attn.write_paged(&kv_rows(&k)?, &kv_rows(&v)?, main, meta)?;

        let ends_gpu = gs
            .ends_gpu
            .as_ref()
            .ok_or_else(|| hanzo_ml::Error::msg("QSA graph decode: missing sparse ends buffer"))?;
        let kc = index_pair
            .try_rows_by_tokens(ends_gpu, true)?
            .ok_or_else(|| {
                hanzo_ml::Error::msg("QSA graph decode: paged index kc gather unavailable")
            })?
            .squeeze(0)?;
        let iq = iq_opt
            .as_ref()
            .ok_or_else(|| hanzo_ml::Error::msg("QSA graph decode: missing indexer queries"))?;
        let tokens_gpu = batch
            .selection(layer_idx, || {
                let iq1 = iq.get(0)?;
                let s_gpu = scores(&iq1, &kc)?;
                let meta_t = gs.step_words.narrow(0, 0, 3)?;
                hanzo_ml::dflash2_qsa::try_qsa_topk_expand(
                    &s_gpu, &meta_t, cfg.blocks, cfg.ratio, out_width,
                )
            })?
            .ok_or_else(|| hanzo_ml::Error::msg("QSA graph decode: topk_expand DSL unavailable"))?;
        let tokens_1d = tokens_gpu.squeeze(0)?;
        let main_pair = batch.pair(0, store.kv, Some(main), attn.kv_scales(), Some(q.dtype()))?;
        let k_sel = main_pair
            .try_rows_by_tokens(&tokens_1d, true)?
            .ok_or_else(|| hanzo_ml::Error::msg("QSA graph decode: paged K gather unavailable"))?;
        let v_sel = main_pair
            .try_rows_by_tokens(&tokens_1d, false)?
            .ok_or_else(|| hanzo_ml::Error::msg("QSA graph decode: paged V gather unavailable"))?;
        let q_seq = q.get(0)?;
        let y = attend_single_sparse(&q_seq, &k_sel, &v_sel, heads, kv_heads, head_dim)?;
        let y_out = y.transpose(0, 1)?.reshape((1, 1, heads * head_dim))?;
        return attn.output_with_deltas(&y_out, &gate, u.dtype(), layer_idx, deltas);
    }

    // When `batch.ends.is_none()` (context <= indexer_budget), QSA takes the dense attention arm
    // and never reads `iq`; skip `indexer.q` projection, q_norm, and RoPE (10 layers/token).
    let (iq_opt, raw) = if batch.ends.is_some() {
        let (iq, raw) = indexer.project(u, cos_sin)?;
        (Some(iq), raw)
    } else {
        (None, indexer.k.forward(u)?)
    };
    // Raw keys in the attention dtype, as the index cache holds them: an open group's head read
    // back from the cache and the keys that close it then pool at one precision whatever the
    // projection returned (a quantized prefill GEMM and the decode matvec differ in dtype).
    let raw = raw.to_dtype(k.dtype())?;

    // The index rows of every sequence's chunk, written before anything reads them.
    let mut closed = Vec::with_capacity(b_sz);
    for (b, &(a, n)) in batch.spans.iter().enumerate() {
        let p = a % cfg.ratio;
        let prior = if p == 0 || p + n < cfg.ratio {
            None
        } else {
            let index = batch.pair(
                b,
                store.index,
                index_paged,
                indexer.kv_scales(),
                Some(raw.dtype()),
            )?;
            let tokens: Vec<u32> = (a - p..a).map(|t| t as u32).collect();
            Some(index.values(&index.at(&tokens)?)?.squeeze(0)?)
        };
        let raw = raw.get(b)?.narrow(0, 0, n)?;
        closed.push(indexer.closed(attn, &raw, prior.as_ref(), a, seq)?);
    }
    let closed = Tensor::stack(&closed, 0)?;
    match (index_paged, meta) {
        (Some(index), Some(meta)) => {
            // `reshape_and_cache` accepts f16/bf16/f32 inputs and quantizes to F8E4M3 inside the
            // kernel using the indexer's own scales; only cast when the cache is unquantized.
            let write_dtype = match index.0.dtype() {
                DType::F8E4M3 | DType::U32 => raw.dtype(),
                other => other,
            };
            let rows = |t: &Tensor| t.reshape((b_sz * seq, 1, cfg.dim))?.to_dtype(write_dtype);
            indexer.write_paged(&rows(&closed)?, &rows(&raw)?, index, meta)?
        }
        _ if attn.stateless() => {}
        _ => {
            store
                .index
                .append(&closed.unsqueeze(1)?, &raw.unsqueeze(1)?)?;
        }
    }

    let Some(ends) = batch.ends.as_ref() else {
        let paged = main_paged.zip(meta).map(|(c, m)| (c.clone(), m));
        let y = attn.attend(&q, &k, &v, mask, store.kv, paged)?;
        return attn.output_with_deltas(&y, &gate, u.dtype(), layer_idx, deltas);
    };

    if attn.stateless() {
        hanzo_ml::bail!("training attends densely: the context must fit the indexer budget");
    }
    let (heads, kv_heads, head_dim) = attn.heads();
    match (main_paged, meta) {
        (Some(main), Some(meta)) => {
            // `[B, heads, S, dim]` as the slot mapping's `[B·S, heads, dim]` rows.
            let rows = |t: &Tensor| t.transpose(1, 2)?.reshape((b_sz * seq, kv_heads, head_dim));
            attn.write_paged(&rows(&k)?, &rows(&v)?, main, meta)?
        }
        _ => {
            store.kv.append(&k, &v)?;
        }
    }
    // Single-launch batched GPU QSA sparse+dense decode for eager `B > 1, seq == 1` on CUDA
    // with paged KV caches (eliminates serial per-sequence host loop even outside CUDA graphs).
    #[cfg(feature = "cuda")]
    if b_sz > 1
        && seq == 1
        && q.device().is_cuda()
        && crate::cuda::qsa::qsa_cuda_batched_decode_enabled()
    {
        if let (
            Some(main),
            Some(index),
            Some(iq),
            Some((table_gpu, table_stride)),
            Some(step_words),
            Some((_, block_size)),
        ) = (
            main_paged,
            index_paged,
            iq_opt.as_ref(),
            batch.packed_table_gpu.as_ref(),
            batch.batched_sparse_step_words.as_ref(),
            batch.tables.as_ref(),
        ) {
            let cap_groups = batch
                .spans
                .iter()
                .map(|&(a, _)| cfg.visible(a))
                .max()
                .unwrap_or(0);
            let row_meta = step_words.narrow(0, 0, b_sz * 3)?;
            let ctx_lens = step_words.narrow(0, b_sz * 3, b_sz)?;
            if let Some(y_out) = try_run_batched_sparse_decode_cuda(
                &q,
                iq,
                main,
                attn.kv_scales(),
                index,
                indexer.kv_scales(),
                table_gpu,
                &row_meta,
                &ctx_lens,
                *block_size,
                *table_stride,
                cap_groups,
                &cfg,
            )? {
                return attn.output_with_deltas(&y_out, &gate, u.dtype(), layer_idx, deltas);
            }
        }
    }
    let mut ys = Vec::with_capacity(b_sz);
    for (b, &(a, n)) in batch.spans.iter().enumerate() {
        let kc = if (a + n) / cfg.ratio == 0 {
            Tensor::zeros((0, cfg.dim), raw.dtype(), raw.device())?
        } else {
            let index = batch.pair(
                b,
                store.index,
                index_paged,
                indexer.kv_scales(),
                Some(raw.dtype()),
            )?;
            index.keys(&ends[b].to_device(q.device())?)?.squeeze(0)?
        };
        let iq = iq_opt
            .as_ref()
            .ok_or_else(|| hanzo_ml::Error::msg("QSA: missing indexer queries"))?;
        let main = batch.pair(b, store.kv, main_paged, attn.kv_scales(), Some(q.dtype()))?;
        let q_seq = q.get(b)?.narrow(1, 0, n)?;
        // Zero-sync single-token GPU sparse decode: score -> radix top-k+expand -> paged/eager
        // KV gather -> fused unmasked attention without ANY GPU->CPU synchronization.
        let mut gpu_decoded = None;
        if n == 1 && !q.device().is_cpu() {
            let visible_g = cfg.visible(a).min(kc.dim(0)?);
            if visible_g > cfg.blocks {
                let tail_start = cfg.visible(a) * cfg.ratio;
                let tail_len = (a + 1).saturating_sub(tail_start);
                let out_width = cfg.blocks * cfg.ratio + tail_len;
                if let Some(tokens_gpu) = batch.selection(layer_idx, || {
                    let iq1 = iq.get(b)?.narrow(0, 0, 1)?;
                    let s_gpu = scores(&iq1, &kc.narrow(0, 0, visible_g)?)?;
                    let meta_t = Tensor::from_vec(
                        vec![visible_g as u32, tail_start as u32, tail_len as u32],
                        (3,),
                        q.device(),
                    )?;
                    hanzo_ml::dflash2_qsa::try_qsa_topk_expand(
                        &s_gpu, &meta_t, cfg.blocks, cfg.ratio, out_width,
                    )
                })? {
                    let selection = tokens_gpu.squeeze(0)?;
                    let global = batch.shared_rows(layer_idx, &selection)?;
                    let tokens_1d = if global.is_some() {
                        let end = u32::try_from(a + 1)
                            .map_err(|_| hanzo_ml::Error::msg("QSA position overflow"))?;
                        Tensor::arange(end.saturating_sub(128), end, q.device())?
                    } else {
                        selection
                    };
                    if let (Some(k_sel), Some(v_sel)) = (
                        main.try_rows_by_tokens(&tokens_1d, true)?,
                        main.try_rows_by_tokens(&tokens_1d, false)?,
                    ) {
                        // One softmax over pass-zero sparse rows and this pass's
                        // causal suffix. Overlapping positions have different KV.
                        // Preserve the legacy allocation layout for rollback.
                        let (k_sel, v_sel) = if let Some((gk, gv)) = global {
                            (
                                Tensor::cat(&[&gk, &k_sel], 1)?,
                                Tensor::cat(&[&gv, &v_sel], 1)?,
                            )
                        } else {
                            batch.remember_global(layer_idx, &main, &k_sel, &v_sel)?;
                            (k_sel, v_sel)
                        };
                        gpu_decoded = Some(attend_single_sparse(
                            &q_seq, &k_sel, &v_sel, heads, kv_heads, head_dim,
                        )?);
                    }
                }
            }
        }
        if batch.reusing() && cfg.visible(a) > cfg.blocks && gpu_decoded.is_none() {
            hanzo_ml::bail!("loop QSA reuse requires device gather");
        }
        #[cfg(feature = "rocm")]
        let gpu_decoded = match gpu_decoded {
            Some(y) => Some(y),
            None if n > 1 && q.device().is_rocm() => {
                let iq_seq = iq.get(b)?.narrow(0, 0, n)?;
                try_sparse_prefill_rocm(&q_seq, &iq_seq, &kc, &main, a, &cfg)?
            }
            None => None,
        };
        let y = match gpu_decoded {
            Some(y) => y,
            None => {
                // Queries at positions `p < cfg.width()` see at most `cfg.blocks` groups, so
                // their QSA selection is 100% standard causal dense attention (`0..=p`). Split
                // that dense prefix off on ALL GPUs instead of running CPU `select()` + union/mask.
                let dense_prefix_out: Option<(usize, Tensor)> = if n > 1
                    && a < cfg.width()
                    && !q.device().is_cpu()
                {
                    #[cfg(feature = "cuda")]
                    let cuda_disabled =
                        q.device().is_cuda() && !crate::cuda::qsa::qsa_cuda_prefill_enabled();
                    #[cfg(not(feature = "cuda"))]
                    let cuda_disabled = false;
                    if cuda_disabled {
                        None
                    } else {
                        let dense_n = (cfg.width() - a).min(n);
                        try_dense_prefix_gpu(&q_seq, &main, a, dense_n, heads, kv_heads, head_dim)?
                            .map(|y| (dense_n, y))
                    }
                } else {
                    None
                };
                match dense_prefix_out {
                    Some((dense_n, y_dense)) if dense_n == n => y_dense,
                    Some((dense_n, y_dense)) => {
                        let sparse_n = n - dense_n;
                        let q_sparse = q_seq.narrow(1, dense_n, sparse_n)?;
                        let iq_sparse = iq.get(b)?.narrow(0, dense_n, sparse_n)?;
                        let mut gpu_sparse: Option<Tensor> = None;
                        #[cfg(feature = "cuda")]
                        if gpu_sparse.is_none() {
                            gpu_sparse = try_sparse_prefill_cuda(
                                &q_sparse,
                                &iq_sparse,
                                &kc,
                                &main,
                                a + dense_n,
                                &cfg,
                            )?;
                        }
                        if gpu_sparse.is_none() {
                            gpu_sparse = try_sparse_prefill_gpu(
                                &q_sparse,
                                &iq_sparse,
                                &kc,
                                &main,
                                a + dense_n,
                                &cfg,
                            )?;
                        }
                        let y_sparse = match gpu_sparse {
                            Some(y) => y,
                            None => {
                                crate::models::zen7_telemetry::record_qsa_sparse_prefill_cpu_fallback(sparse_n);
                                let pos: Vec<usize> = (a + dense_n..a + n).collect();
                                let sel = select(&iq_sparse, &kc, &pos, &cfg)?;
                                sparse(&q_sparse, &sel, &main, kv_heads)?
                            }
                        };
                        Tensor::cat(&[&y_dense, &y_sparse], 1)?
                    }
                    None => {
                        let iq_seq = iq.get(b)?.narrow(0, 0, n)?;
                        let mut gpu_sparse: Option<Tensor> = None;
                        #[cfg(feature = "cuda")]
                        if gpu_sparse.is_none() && n > 1 {
                            gpu_sparse =
                                try_sparse_prefill_cuda(&q_seq, &iq_seq, &kc, &main, a, &cfg)?;
                        }
                        if gpu_sparse.is_none() && n > 1 {
                            gpu_sparse =
                                try_sparse_prefill_gpu(&q_seq, &iq_seq, &kc, &main, a, &cfg)?;
                        }
                        match gpu_sparse {
                            Some(y) => y,
                            None => {
                                if n > 1 {
                                    crate::models::zen7_telemetry::record_qsa_sparse_prefill_cpu_fallback(n);
                                } else {
                                    crate::models::zen7_telemetry::record_qsa_decode_eager_step();
                                }
                                let pos: Vec<usize> = (a..a + n).collect();
                                let sel = select(&iq_seq, &kc, &pos, &cfg)?;
                                sparse(&q_seq, &sel, &main, kv_heads)?
                            }
                        }
                    }
                }
            }
        };
        let y = Tensor::cat(
            &[
                &y,
                &Tensor::zeros((heads, seq - n, head_dim), y.dtype(), y.device())?,
            ],
            1,
        )?;
        ys.push(y.transpose(0, 1)?.reshape((seq, heads * head_dim))?);
    }
    attn.output_with_deltas(&Tensor::stack(&ys, 0)?, &gate, u.dtype(), layer_idx, deltas)
}

/// Unlimited QSA Sliding Window eager forward on `u` `[B, S, hidden]`: streams arbitrarily long
/// sequences through strictly O(1) bounded `(kv, index)` caches partitioned into
/// `(Sink [0..S), QSA Landmarks [S..S+L), Recent Window [S+L..cap))`, using exact cache-space
/// partial-RoPE inverse shifts upon eviction and bounded logical positions `< cap`.
#[allow(dead_code)]
pub(crate) fn forward_sliding(
    attn: &GatedFullAttention,
    indexer: &Indexer,
    u: &Tensor,
    kv: &mut KvCache,
    index: &mut KvCache,
    sliding: &mut crate::kv_cache::QsaSlidingLayerState,
) -> Result<Tensor> {
    forward_sliding_with_deltas(attn, indexer, u, kv, index, sliding, 0, &[], None)
}

/// [`forward_sliding`] with Zen 8 Kai-Gated Eviction-to-TTT-MLP Fast-Weight Absorption & Readout.
#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_sliding_with_ttt(
    attn: &GatedFullAttention,
    indexer: &Indexer,
    u: &Tensor,
    kv: &mut KvCache,
    index: &mut KvCache,
    sliding: &mut crate::kv_cache::QsaSlidingLayerState,
    ttt_weights: &crate::kv_cache::Zen8TttLayerWeights,
    ttt_state: &mut crate::kv_cache::Zen8TttLayerState,
) -> Result<Tensor> {
    forward_sliding_with_deltas(
        attn,
        indexer,
        u,
        kv,
        index,
        sliding,
        0,
        &[],
        Some((ttt_weights, ttt_state)),
    )
}

/// Ensures an eager [`KvCache::Normal`] can hold up to `cap` tokens in O(1) bounded memory
/// without triggering `SingleCache::append` growth past `max_seq_len` (e.g., when `cap` is not a
/// multiple of `NormalCache::CACHE_GROW_SIZE`, such as Zen 7's default `5184`).
fn ensure_sliding_cache_capacity(cache: &mut KvCache, cap: usize) {
    if let KvCache::Normal { k, v } = cache {
        let grow = crate::kv_cache::NormalCache::CACHE_GROW_SIZE;
        let padded_max = cap.max(1).next_multiple_of(grow);
        for single in [k, v] {
            if single.all_data.is_none() {
                single.capacity_seq_len = cap.max(1);
                single.max_seq_len = single.max_seq_len.max(cap.max(1));
            } else {
                single.max_seq_len = single.max_seq_len.max(padded_max);
            }
        }
    }
}

/// [`forward_sliding`] with optional per-batch-row [`hanzo_quant::CompressedDeltaBundle`]
/// residuals on `self_attn.{q_proj, k_proj, v_proj, o_proj}` and optional Zen 8 Kai-Gated
/// Eviction-to-TTT-MLP fast-weight absorption + query-conditioned readout.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_sliding_with_deltas(
    attn: &GatedFullAttention,
    indexer: &Indexer,
    u: &Tensor,
    kv: &mut KvCache,
    index: &mut KvCache,
    sliding: &mut crate::kv_cache::QsaSlidingLayerState,
    layer_idx: usize,
    deltas: &[crate::models::zen7_adapters::RowDeltaStack],
    mut zen8_ttt: Option<(
        &crate::kv_cache::Zen8TttLayerWeights,
        &mut crate::kv_cache::Zen8TttLayerState,
    )>,
) -> Result<Tensor> {
    let (b_sz, seq, hidden) = u.dims3()?;
    if seq == 0 {
        return Tensor::zeros((b_sz, 0, hidden), u.dtype(), u.device());
    }
    if attn.stateless() {
        hanzo_ml::bail!("QSA sliding window requires stateful inference caches");
    }
    let cfg = match crate::policy::active_qsa_top_k() {
        Some(k) => indexer.cfg.with_top_k_override(k),
        None => indexer.cfg,
    };
    if sliding.zones.ratio != cfg.ratio {
        hanzo_ml::bail!(
            "QSA sliding window ratio {} does not match indexer ratio {}",
            sliding.zones.ratio,
            cfg.ratio
        );
    }

    ensure_sliding_cache_capacity(kv, sliding.zones.capacity);
    ensure_sliding_cache_capacity(index, sliding.zones.capacity);

    let (heads, kv_heads, head_dim) = attn.heads();
    let mut consumed = 0usize;
    let mut chunk_outputs: Vec<Tensor> = Vec::new();

    while consumed < seq {
        let cur_len = kv.current_seq_len();
        let max_sub = sliding.max_sub_chunk(cur_len);
        let sub_n = (seq - consumed).min(max_sub);
        let u_sub = u.narrow(1, consumed, sub_n)?;

        // 1. Compact Zone 2 (promote landmarks + exact partial-RoPE R(-delta)) before appending.
        let evict_report = sliding.evict_if_needed_with_report(kv, index, sub_n, attn.rotary())?;
        if evict_report.delta > 0 {
            if let Some((ttt_w, ttt_st)) = zen8_ttt.as_mut() {
                ttt_st.on_zone2_eviction(ttt_w, &evict_report, sliding.zones.ratio)?;
            }
        }

        // 2. Compute strictly bounded logical RoPE positions [a .. a + sub_n) <= cap.
        let a = kv.current_seq_len();
        if let Some((_, ttt_st)) = zen8_ttt.as_mut() {
            ttt_st.append_zone2_hidden(&u_sub, a, sliding.zones.window_start())?;
        }
        let logical_pos =
            crate::kv_cache::bounded_logical_positions(a, sub_n, sliding.zones.capacity)?;
        let pos_vec: Vec<u32> = (0..b_sz)
            .flat_map(|_| logical_pos.iter().copied())
            .collect();
        let pos_1d = Tensor::from_vec(pos_vec, (b_sz, sub_n), u.device())?;
        let planes = Tensor::stack(&[&pos_1d, &pos_1d, &pos_1d], 0)?;
        let sub_cos_sin = attn.rotary_cos_sin(&planes, u.dtype())?;

        // 3. Project main Q/K/V/gate and QSA indexer (iq, raw_k).
        let (q, k, v, gate) = attn.project_with_deltas(&u_sub, &sub_cos_sin, layer_idx, deltas)?;
        let need_sparse = a + sub_n > cfg.width();
        let need_iq = need_sparse || sliding.zones.landmarks > 0;
        let (iq_opt, raw) = if need_iq {
            let (iq, raw) = indexer.project(&u_sub, &sub_cos_sin)?;
            (Some(iq), raw)
        } else {
            (None, indexer.k.forward(&u_sub)?)
        };
        let raw = raw.to_dtype(k.dtype())?;

        // 4. Close QSA compressed groups and append to the bounded eager index cache.
        let mut closed_rows = Vec::with_capacity(b_sz);
        let p = a % cfg.ratio;
        for b in 0..b_sz {
            let prior = if p == 0 || p + sub_n < cfg.ratio {
                None
            } else {
                let idx_pair = Pair::eager(index, b)?;
                let tokens: Vec<u32> = (a - p..a).map(|t| t as u32).collect();
                Some(idx_pair.values(&idx_pair.at(&tokens)?)?.squeeze(0)?)
            };
            let raw_b = raw.get(b)?;
            closed_rows.push(indexer.closed(attn, &raw_b, prior.as_ref(), a, sub_n)?);
        }
        let closed = Tensor::stack(&closed_rows, 0)?;
        index.append(&closed.unsqueeze(1)?, &raw.unsqueeze(1)?)?;

        // Record original global start indices for any groups closed in this sub-chunk.
        let num_closed = (p + sub_n) / cfg.ratio;
        if num_closed > 0 {
            let first_logical_group = (a - p) / cfg.ratio;
            let first_global_start = sliding.global_tokens_seen.saturating_sub(p as u64);
            for j in 0..num_closed {
                sliding.record_closed_group(
                    first_logical_group + j,
                    first_global_start + (j * cfg.ratio) as u64,
                );
            }
        }

        // 5. Append main K/V to the bounded eager KV cache.
        let (k_all, v_all) = kv.append(&k, &v)?;

        // 6. Gather compressed keys `kc` once when needed for landmark scoring or sparse attention.
        let total_groups = (a + sub_n) / cfg.ratio;
        let mut kcs: Vec<Tensor> = Vec::new();
        if total_groups > 0 && (need_sparse || sliding.zones.landmarks > 0) {
            let end_tokens: Vec<u32> = (1..=total_groups)
                .map(|j| (j * cfg.ratio - 1) as u32)
                .collect();
            let at_ends = At::new(&end_tokens, None, u.device())?;
            kcs.reserve(b_sz);
            for b in 0..b_sz {
                let idx_pair = Pair::eager(index, b)?;
                kcs.push(idx_pair.keys(&at_ends)?.squeeze(0)?);
            }
        }

        // Update Zone 1 landmark priorities using QSA's own compressed-key indexer scores.
        if sliding.zones.landmarks > 0 && total_groups > 0 {
            let iq = iq_opt
                .as_ref()
                .ok_or_else(|| hanzo_ml::Error::msg("QSA sliding: missing indexer queries"))?;
            let mut batch_group_scores = vec![0.0f32; total_groups];
            for (b, kc_b) in kcs.iter().enumerate() {
                let s_t = scores(&iq.get(b)?, kc_b)?;
                let s_flat = s_t
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let mut seq_max = vec![0.0f32; total_groups];
                for qi in 0..sub_n {
                    let vis = cfg.visible(a + qi).min(total_groups);
                    let row = &s_flat[qi * total_groups..qi * total_groups + vis];
                    for (g, &val) in row.iter().enumerate() {
                        if val > seq_max[g] {
                            seq_max[g] = val;
                        }
                    }
                }
                for (dst, src) in batch_group_scores.iter_mut().zip(seq_max.iter()) {
                    *dst += *src / b_sz as f32;
                }
            }
            sliding.update_group_scores(&batch_group_scores);
        }

        // 7. Attend over the bounded cache (dense when `a + sub_n <= cfg.width()`, sparse past it).
        let y_sub = if !need_sparse {
            #[cfg(feature = "metal")]
            let out = if q.device().is_metal() && sub_n == 1 {
                let scale = 1.0f32 / (head_dim as f32).sqrt();
                hanzo_nn::ops::sdpa(
                    &q.contiguous()?,
                    &k_all.contiguous()?,
                    &v_all.contiguous()?,
                    None,
                    false,
                    scale,
                    1.0,
                )?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((b_sz, sub_n, heads * head_dim))?
            } else {
                attend(&q, &k_all, &v_all)?
                    .transpose(1, 2)?
                    .contiguous()?
                    .reshape((b_sz, sub_n, heads * head_dim))?
            };
            #[cfg(not(feature = "metal"))]
            let out = attend(&q, &k_all, &v_all)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((b_sz, sub_n, heads * head_dim))?;
            out
        } else {
            let iq = iq_opt
                .as_ref()
                .ok_or_else(|| hanzo_ml::Error::msg("QSA sliding: missing indexer queries"))?;
            let mut ys = Vec::with_capacity(b_sz);
            for b in 0..b_sz {
                let kc_b = if total_groups == 0 {
                    Tensor::zeros((0, cfg.dim), raw.dtype(), raw.device())?
                } else {
                    kcs[b].clone()
                };
                let main = Pair::eager(kv, b)?;
                let q_seq = q.get(b)?;
                let iq_seq = iq.get(b)?;
                let mut gpu_decoded = None;
                if sub_n == 1 && !q.device().is_cpu() {
                    let visible_g = cfg.visible(a).min(kc_b.dim(0)?);
                    if visible_g > cfg.blocks {
                        let tail_start = cfg.visible(a) * cfg.ratio;
                        let tail_len = (a + 1).saturating_sub(tail_start);
                        let out_width = cfg.blocks * cfg.ratio + tail_len;
                        let s_gpu = scores(&iq_seq, &kc_b.narrow(0, 0, visible_g)?)?;
                        let meta_t = Tensor::from_vec(
                            vec![visible_g as u32, tail_start as u32, tail_len as u32],
                            (3,),
                            q.device(),
                        )?;
                        if let Some(tokens_gpu) = hanzo_ml::dflash2_qsa::try_qsa_topk_expand(
                            &s_gpu, &meta_t, cfg.blocks, cfg.ratio, out_width,
                        )? {
                            let tokens_1d = tokens_gpu.squeeze(0)?;
                            if let (Some(k_sel), Some(v_sel)) = (
                                main.try_rows_by_tokens(&tokens_1d, true)?,
                                main.try_rows_by_tokens(&tokens_1d, false)?,
                            ) {
                                gpu_decoded = Some(attend_single_sparse(
                                    &q_seq, &k_sel, &v_sel, heads, kv_heads, head_dim,
                                )?);
                            }
                        }
                    }
                }
                let y_b = match gpu_decoded {
                    Some(y) => y,
                    None => {
                        let pos: Vec<usize> = (a..a + sub_n).collect();
                        let sel = select(&iq_seq, &kc_b, &pos, &cfg)?;
                        sparse(&q_seq, &sel, &main, kv_heads)?
                    }
                };
                ys.push(y_b.transpose(0, 1)?.reshape((sub_n, heads * head_dim))?);
            }
            Tensor::stack(&ys, 0)?
        };

        // 8. Output gate + projection, optional Zen 8 query-conditioned TTT-MLP residual readout,
        // and advance unbounded global position counter.
        let mut y_out = attn.output_with_deltas(&y_sub, &gate, u.dtype(), layer_idx, deltas)?;
        if let Some((ttt_w, ttt_st)) = zen8_ttt.as_ref() {
            let (delta_ttt, _mean_gate) = ttt_st.readout(ttt_w, &u_sub)?;
            y_out = y_out.add(&delta_ttt)?;
        }
        chunk_outputs.push(y_out);
        sliding.global_tokens_seen = sliding.global_tokens_seen.saturating_add(sub_n as u64);
        consumed += sub_n;
    }

    if chunk_outputs.len() == 1 {
        Ok(chunk_outputs.pop().unwrap())
    } else {
        Tensor::cat(&chunk_outputs, 1)
    }
}
