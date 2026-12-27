use hanzo_ml::{DType, Device, Result, Tensor};

use crate::pipeline::text_models_inputs_processor::{
    PagedAttentionInputMetadata, QsaDecodeGraphMetadata,
};
use crate::pipeline::KvCache;

use super::*;

/// Fixed-address device state bound into a single-token CUDA/ROCm decode graph
/// (both `B == 1` dense/sparse and `B > 1` batched dense).
pub(super) struct GraphDecodeState {
    pub(super) closes_group: bool,
    pub(super) sparse_out_width: Option<usize>,
    pub(super) batch_size: usize,
    pub(super) table_stride: usize,
    pub(super) block_size: usize,
    pub(super) table_gpu: Tensor,
    pub(super) step_words: Tensor,
    pub(super) ends_gpu: Option<Tensor>,
    pub(super) group_cos_sin: Option<(Tensor, Tensor)>,
    pub(super) batch_prior_tokens: Option<Tensor>,
    pub(super) batch_group_start_pos: Option<Tensor>,
    pub(super) batch_close_mask: Option<Tensor>,
}

// A shallow handle to the first pass's KV. For independent selection,
// later passes recompute their indices and gather from these same tensors.
#[derive(Clone)]
enum GlobalBank {
    Selected(Tensor, Tensor),
    Eager(Tensor, Tensor),
    Paged(
        (Tensor, Tensor),
        Option<Tensor>,
        Option<Tensor>,
        Option<DType>,
    ),
}

/// One forward's sequences, as every QSA layer reads them.
pub(crate) struct Batch {
    global_rows: Option<std::sync::Mutex<std::collections::BTreeMap<usize, GlobalBank>>>,
    // A Batch lives for exactly one forward. The physical layer repeats on
    // extra passes, while cache indices differ. Never share across requests.
    selections: Option<std::sync::Mutex<std::collections::BTreeMap<usize, Tensor>>>,
    pub(super) cfg: Config,
    /// Each sequence's first position in this forward and its real tokens; the rest of its row is
    /// right padding.
    pub(super) spans: Vec<(usize, usize)>,
    /// Paged: each sequence's block table, and the block size.
    pub(super) tables: Option<(Vec<Vec<u32>>, usize)>,
    /// Device-resident copy of each sequence's block table (uploaded once per forward for all
    /// QSA layers when running on GPU), used by single-launch `try_qsa_gather_paged_kv`.
    pub(super) tables_gpu: Option<Vec<Tensor>>,
    /// Packed flat `[B * table_stride]` device block table and `table_stride` for single-launch
    /// batched CUDA QSA sparse decode across all layers.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(super) packed_table_gpu: Option<(Tensor, usize)>,
    /// Pre-uploaded `[4 * B]` sparse decode control words (`row_meta` + `ctx_lens`) shared across
    /// all QSA layers in eager batched CUDA sparse decode.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(super) batched_sparse_step_words: Option<Tensor>,
    /// Where each sequence's group-end tokens sit, for reading its compressed keys; present when
    /// some query of the forward sees more than `blocks` groups.
    pub(super) ends: Option<Vec<At>>,
    /// Fixed-address device control state when running inside a captured CUDA/ROCm decode graph.
    pub(super) graph_state: Option<GraphDecodeState>,
}

impl Batch {
    pub(crate) fn configure_loop(&mut self, reuse: bool, share: bool) -> Result<()> {
        if share {
            if self.graph_state.is_some() {
                hanzo_ml::bail!("shared loop rows currently require eager decode");
            }
            self.global_rows = Some(Default::default());
        }
        if reuse {
            self.selections = Some(Default::default());
        }
        Ok(())
    }

    pub(super) fn remember_global(
        &self,
        layer: usize,
        main: &Pair<'_>,
        k: &Tensor,
        v: &Tensor,
    ) -> Result<()> {
        if let Some(rows) = &self.global_rows {
            let bank = if self.selections.is_some() {
                GlobalBank::Selected(k.clone(), v.clone())
            } else {
                match main {
                    Pair::Eager(k, v) => GlobalBank::Eager(k.clone(), v.clone()),
                    Pair::Paged {
                        k,
                        v,
                        k_scale,
                        v_scale,
                        target_dtype,
                        ..
                    } => GlobalBank::Paged(
                        ((*k).clone(), (*v).clone()),
                        k_scale.cloned(),
                        v_scale.cloned(),
                        *target_dtype,
                    ),
                }
            };
            rows.lock()
                .map_err(|_| hanzo_ml::Error::msg("QSA KV map poisoned"))?
                .insert(layer, bank);
        }
        Ok(())
    }

    pub(super) fn shared_rows(
        &self,
        layer: usize,
        tokens: &Tensor,
    ) -> Result<Option<(Tensor, Tensor)>> {
        let Some(rows) = &self.global_rows else {
            return Ok(None);
        };
        let bank = rows
            .lock()
            .map_err(|_| hanzo_ml::Error::msg("QSA KV map poisoned"))?
            .get(&layer)
            .cloned();
        let pair = match &bank {
            None => return Ok(None),
            Some(GlobalBank::Selected(k, v)) => return Ok(Some((k.clone(), v.clone()))),
            Some(GlobalBank::Eager(k, v)) => Pair::Eager(k.clone(), v.clone()),
            Some(GlobalBank::Paged(kv, ks, vs, dtype)) => {
                let (tables, size) = self
                    .tables
                    .as_ref()
                    .ok_or_else(|| hanzo_ml::Error::msg("QSA missing global block table"))?;
                Pair::paged_with_scales(
                    kv,
                    (ks.as_ref(), vs.as_ref()),
                    *dtype,
                    &tables[0],
                    self.tables_gpu.as_ref().and_then(|v| v.first()),
                    *size,
                )?
            }
        };
        Ok(Some((
            pair.try_rows_by_tokens(tokens, true)?
                .ok_or_else(|| hanzo_ml::Error::msg("global K gather failed"))?,
            pair.try_rows_by_tokens(tokens, false)?
                .ok_or_else(|| hanzo_ml::Error::msg("global V gather failed"))?,
        )))
    }

    pub(super) fn selection(
        &self,
        layer: usize,
        compute: impl FnOnce() -> Result<Option<Tensor>>,
    ) -> Result<Option<Tensor>> {
        let Some(map) = &self.selections else {
            return compute();
        };
        let mut map = map
            .lock()
            .map_err(|_| hanzo_ml::Error::msg("QSA selection cache poisoned"))?;
        if let Some(tokens) = map.get(&layer) {
            return Ok(Some(tokens.clone()));
        }
        let tokens = compute()?
            .ok_or_else(|| hanzo_ml::Error::msg("recurrent QSA selection unavailable"))?;
        map.insert(layer, tokens.clone());
        Ok(Some(tokens))
    }

    pub(super) fn reusing(&self) -> bool {
        self.selections.is_some() || self.global_rows.is_some()
    }

    /// Returns `true` when QSA handles attention directly via its sparse/dense-prefix path and
    /// therefore never reads the caller's `[seq, past + seq]` causal attention mask.
    pub(crate) fn is_sparse(&self) -> bool {
        self.ends.is_some()
    }
    /// `offsets[b]` is sequence `b`'s first position; `seq` the row length. With `paged` the real
    /// tokens are the slots its mapping does not pad and the tables are its block tables, else
    /// every row is real.
    pub(crate) fn new(
        cfg: Config,
        offsets: &[usize],
        seq: usize,
        paged: Option<&PagedAttentionInputMetadata>,
        dev: &Device,
    ) -> Result<Self> {
        let b_sz = offsets.len();
        let pick = |map: &std::collections::HashMap<hanzo_ml::DeviceLocation, Tensor>| {
            map.get(&dev.location())
                .or_else(|| map.values().next())
                .cloned()
        };
        let (lens, tables) = match paged {
            None => (vec![seq; b_sz], None),
            Some(meta) => {
                // Prefer host-resident slot lengths and block tables plumbed by the inputs
                // processor so `B >= 1` decode and verify steps execute ZERO GPU->CPU stalls.
                let has_row0_cpu = b_sz == 1
                    && meta
                        .full_block_tables_row0_cpu
                        .as_ref()
                        .or(meta.block_tables_row0_cpu.as_ref())
                        .is_some_and(|r| !r.is_empty());
                let lens = if let Some(host_lens) =
                    meta.slot_real_lens_cpu.as_ref().filter(|l| l.len() == b_sz)
                {
                    host_lens.clone()
                } else if seq == 1
                    && meta
                        .decode_tokens_cpu
                        .as_ref()
                        .is_some_and(|toks| toks.len() == b_sz)
                {
                    vec![1; b_sz]
                } else if b_sz == 1 && seq == 1 && has_row0_cpu {
                    vec![1]
                } else {
                    let slots_t = pick(&meta.slot_mappings)
                        .ok_or_else(|| hanzo_ml::Error::msg("QSA: no slot mapping"))?
                        .to_device(&Device::Cpu)?
                        .flatten_all()?;
                    let slots: Vec<i64> = match slots_t.dtype() {
                        DType::I64 => slots_t.to_vec1::<i64>()?,
                        DType::I32 => slots_t
                            .to_vec1::<i32>()?
                            .into_iter()
                            .map(i64::from)
                            .collect(),
                        DType::U32 => slots_t
                            .to_vec1::<u32>()?
                            .into_iter()
                            .map(|v| i64::from(v as i32))
                            .collect(),
                        other => hanzo_ml::bail!("QSA: unexpected slot_mapping dtype {other:?}"),
                    };
                    if slots.len() != b_sz * seq {
                        hanzo_ml::bail!("QSA: {} slots for {b_sz} rows of {seq}", slots.len());
                    }
                    slots
                        .chunks_exact(seq)
                        .map(|row| row.iter().filter(|&&s| s >= 0).count())
                        .collect()
                };
                let tables: Option<(Vec<Vec<u32>>, usize)> = match meta.block_size {
                    Some(size) => {
                        let tables_cpu = meta
                            .full_block_tables_cpu
                            .as_ref()
                            .or(meta.block_tables_cpu.as_ref())
                            .filter(|ts| ts.len() == b_sz && ts.iter().all(|r| !r.is_empty()));
                        let row0_cpu = if b_sz == 1 {
                            meta.full_block_tables_row0_cpu
                                .as_ref()
                                .or(meta.block_tables_row0_cpu.as_ref())
                                .filter(|r| !r.is_empty())
                        } else {
                            None
                        };
                        if let Some(ts) = tables_cpu {
                            Some((ts.as_ref().clone(), size))
                        } else if let Some(row0) = row0_cpu {
                            Some((vec![row0.iter().map(|&x| x as u32).collect()], size))
                        } else if let Some(tables) = meta
                            .full_block_tables
                            .as_ref()
                            .or(meta.block_tables.as_ref())
                            .and_then(pick)
                        {
                            let tables = tables.to_device(&Device::Cpu)?.to_vec2::<u32>()?;
                            // A decode forward repeats each sequence's table once per query row.
                            let per = (tables.len() / b_sz.max(1)).max(1);
                            Some((tables.into_iter().step_by(per).collect(), size))
                        } else if let (Some(indptr), Some(indices)) = (
                            meta.full_paged_kv_indptr
                                .as_ref()
                                .or(meta.paged_kv_indptr.as_ref())
                                .and_then(pick),
                            meta.full_paged_kv_indices
                                .as_ref()
                                .or(meta.paged_kv_indices.as_ref())
                                .and_then(pick),
                        ) {
                            // FlashInfer CUDA decode omits dense `block_tables` (`use_standard_metadata=false`)
                            // and supplies CSR `paged_kv_indptr` + `paged_kv_indices` instead.
                            let indptr_t = indptr.to_device(&Device::Cpu)?;
                            let indptr: Vec<i32> = match indptr_t.dtype() {
                                DType::I32 => indptr_t.to_vec1::<i32>()?,
                                DType::U32 => indptr_t
                                    .to_vec1::<u32>()?
                                    .into_iter()
                                    .map(|v| v as i32)
                                    .collect(),
                                other => hanzo_ml::bail!("QSA: unexpected indptr dtype {other:?}"),
                            };
                            let indices_t = indices.to_device(&Device::Cpu)?;
                            let indices: Vec<i32> = match indices_t.dtype() {
                                DType::I32 => indices_t.to_vec1::<i32>()?,
                                DType::U32 => indices_t
                                    .to_vec1::<u32>()?
                                    .into_iter()
                                    .map(|v| v as i32)
                                    .collect(),
                                other => hanzo_ml::bail!("QSA: unexpected indices dtype {other:?}"),
                            };
                            let rows = indptr.len().saturating_sub(1);
                            if rows < b_sz {
                                hanzo_ml::bail!(
                                    "QSA: paged_kv_indptr has {rows} rows for {b_sz} sequences"
                                );
                            }
                            let per = (rows / b_sz.max(1)).max(1);
                            let mut out = Vec::with_capacity(b_sz);
                            for b in 0..b_sz {
                                let r = b * per;
                                let start = indptr[r].max(0) as usize;
                                let end = indptr[r + 1].max(start as i32) as usize;
                                if end > indices.len() {
                                    hanzo_ml::bail!(
                                        "QSA: paged_kv_indptr slice {start}..{end} exceeds indices len {}",
                                        indices.len()
                                    );
                                }
                                out.push(indices[start..end].iter().map(|&x| x as u32).collect());
                            }
                            Some((out, size))
                        } else {
                            None
                        }
                    }
                    None => None,
                };
                (lens, tables)
            }
        };
        let spans: Vec<(usize, usize)> = offsets.iter().copied().zip(lens).collect();
        // A query at `p` drops a group once it sees more than `blocks`: from `p = width` on.
        let sparse = spans.iter().any(|&(a, n)| a + n > cfg.width());
        let needs_prior = spans.iter().any(|&(a, n)| {
            let p = a % cfg.ratio;
            p != 0 && p + n >= cfg.ratio
        });
        let ends = if sparse {
            let ends = spans
                .iter()
                .enumerate()
                .map(|(b, &(a, n))| {
                    let ends: Vec<u32> = (1..=(a + n) / cfg.ratio)
                        .map(|j| (j * cfg.ratio - 1) as u32)
                        .collect();
                    match (paged, &tables) {
                        (None, _) => At::new(&ends, None, dev),
                        (Some(_), Some((t, size))) => At::new(&ends, Some((&t[b], *size)), dev),
                        (Some(_), None) => {
                            hanzo_ml::bail!("QSA: a paged forward without block tables")
                        }
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            Some(ends)
        } else {
            None
        };
        // Only materialize GPU block-table views when QSA will actually gather paged rows
        // (sparse attention or group-closing prior-key read). Dense non-closing decode never
        // touches `tables_gpu`, saving `B` HtoD uploads per step; when standard GPU `block_tables`
        // are already resident, slice zero-copy 1D views instead of re-uploading from host.
        let mut packed_table_gpu: Option<(Tensor, usize)> = None;
        let tables_gpu = if !dev.is_cpu() && (sparse || needs_prior) {
            let existing_gpu_bt = paged
                .and_then(|meta| {
                    meta.full_block_tables
                        .as_ref()
                        .or(meta.block_tables.as_ref())
                        .and_then(pick)
                })
                .filter(|t| {
                    t.device().same_device(dev)
                        && t.dtype() == DType::U32
                        && t.rank() == 2
                        && t.dim(0).unwrap_or(0) >= b_sz
                });
            if let Some(bt_gpu) = existing_gpu_bt {
                let rows = bt_gpu.dim(0)?;
                let stride = bt_gpu.dim(1)?;
                let per = (rows / b_sz.max(1)).max(1);
                if per == 1 && rows == b_sz && stride > 0 {
                    packed_table_gpu =
                        Some((bt_gpu.contiguous()?.reshape((b_sz * stride,))?, stride));
                }
                let mut views = Vec::with_capacity(b_sz);
                for b in 0..b_sz {
                    views.push(bt_gpu.narrow(0, b * per, 1)?.squeeze(0)?);
                }
                Some(views)
            } else {
                match &tables {
                    Some((ts, _)) if !ts.is_empty() => {
                        // Pack all B block tables into one HtoD upload and slice zero-copy rows.
                        let max_len = ts.iter().map(Vec::len).max().unwrap_or(0);
                        if max_len == 0 {
                            None
                        } else if ts.len() == 1 {
                            Some(vec![Tensor::from_slice(&ts[0], ts[0].len(), dev)?])
                        } else {
                            let mut packed = vec![0u32; ts.len() * max_len];
                            for (b, row) in ts.iter().enumerate() {
                                packed[b * max_len..b * max_len + row.len()].copy_from_slice(row);
                            }
                            let packed_t = Tensor::from_vec(packed, (ts.len(), max_len), dev)?;
                            packed_table_gpu =
                                Some((packed_t.reshape((ts.len() * max_len,))?, max_len));
                            let mut views = Vec::with_capacity(ts.len());
                            for (b, row) in ts.iter().enumerate() {
                                views.push(packed_t.narrow(0, b, 1)?.squeeze(0)?.narrow(
                                    0,
                                    0,
                                    row.len(),
                                )?);
                            }
                            Some(views)
                        }
                    }
                    _ => None,
                }
            }
        } else {
            None
        };
        let batched_sparse_step_words = if sparse
            && b_sz > 1
            && seq == 1
            && dev.is_cuda()
            && packed_table_gpu.is_some()
            && spans.iter().all(|&(_, n)| n == 1)
        {
            let words = decode_graph_batched_sparse_step_words(cfg, offsets);
            Some(Tensor::from_vec(words, (b_sz * 4,), dev)?)
        } else {
            None
        };
        Ok(Self {
            cfg,
            spans,
            tables,
            tables_gpu,
            packed_table_gpu,
            batched_sparse_step_words,
            ends,
            global_rows: None,
            selections: None,
            graph_state: None,
        })
    }

    /// Single-token dense non-closing decode batch for a captured CUDA/ROCm decode graph when no
    /// [`QsaDecodeGraphMetadata`] is attached.
    pub(crate) fn decode_single_graph(cfg: Config, offset: usize) -> Self {
        Self {
            cfg,
            spans: vec![(offset, 1)],
            tables: None,
            tables_gpu: None,
            packed_table_gpu: None,
            batched_sparse_step_words: None,
            ends: None,
            global_rows: None,
            selections: None,
            graph_state: None,
        }
    }

    /// Single-token decode batch bound to fixed-address CUDA/ROCm decode-graph buffers,
    /// supporting dense, group-closing, and long-context sparse QSA steps with zero host syncs.
    pub(crate) fn decode_single_graph_with_meta(
        cfg: Config,
        offset: usize,
        meta: &QsaDecodeGraphMetadata,
        block_size: usize,
        dev: &Device,
        group_cos_sin: Option<(Tensor, Tensor)>,
    ) -> Result<Self> {
        let pick = |map: &std::collections::HashMap<hanzo_ml::DeviceLocation, Tensor>| {
            map.get(&dev.location())
                .or_else(|| map.values().next())
                .cloned()
        };
        let table_gpu = pick(&meta.block_table)
            .ok_or_else(|| hanzo_ml::Error::msg("QSA graph decode: missing device block table"))?;
        let step_words = pick(&meta.step_words)
            .ok_or_else(|| hanzo_ml::Error::msg("QSA graph decode: missing step_words buffer"))?;
        let ends_gpu = match &meta.ends {
            Some(map) => Some(pick(map).ok_or_else(|| {
                hanzo_ml::Error::msg("QSA graph decode: missing sparse ends buffer")
            })?),
            None => None,
        };
        Ok(Self {
            cfg,
            spans: vec![(offset, 1)],
            tables: None,
            tables_gpu: None,
            packed_table_gpu: None,
            batched_sparse_step_words: None,
            ends: None,
            global_rows: None,
            selections: None,
            graph_state: Some(GraphDecodeState {
                closes_group: meta.closes_group,
                sparse_out_width: meta.sparse_out_width,
                batch_size: 1,
                table_stride: meta.block_table_stride,
                block_size,
                table_gpu,
                step_words,
                ends_gpu,
                group_cos_sin,
                batch_prior_tokens: None,
                batch_group_start_pos: None,
                batch_close_mask: None,
            }),
        })
    }

    /// Batched (`B > 1`) single-token decode batch bound to fixed-address CUDA decode-graph
    /// buffers, supporting both dense batches (`sparse_out_width = None`) and long-context
    /// sparse/mixed batches (`sparse_out_width = Some(cap_groups)`) with arbitrary per-sequence
    /// group-closing phases in ONE captured graph per `(B, bucket)`.
    pub(crate) fn decode_batched_graph_with_meta(
        cfg: Config,
        offsets: &[usize],
        meta: &QsaDecodeGraphMetadata,
        block_size: usize,
        dev: &Device,
        group_cos_sin: Option<(Tensor, Tensor)>,
    ) -> Result<Self> {
        let b_sz = offsets.len();
        if meta.batch_size != b_sz {
            hanzo_ml::bail!(
                "QSA batched graph decode mismatch: meta batch={} vs offsets={b_sz}",
                meta.batch_size
            );
        }
        let pick = |map: &std::collections::HashMap<hanzo_ml::DeviceLocation, Tensor>| {
            map.get(&dev.location())
                .or_else(|| map.values().next())
                .cloned()
        };
        let table_gpu = pick(&meta.block_table).ok_or_else(|| {
            hanzo_ml::Error::msg("QSA batched graph decode: missing device block table")
        })?;
        let batch_prior_tokens =
            meta.batch_prior_tokens
                .as_ref()
                .and_then(pick)
                .ok_or_else(|| {
                    hanzo_ml::Error::msg("QSA batched graph decode: missing batch_prior_tokens")
                })?;
        let batch_group_start_pos = meta
            .batch_group_start_pos
            .as_ref()
            .and_then(pick)
            .ok_or_else(|| {
                hanzo_ml::Error::msg("QSA batched graph decode: missing batch_group_start_pos")
            })?;
        let batch_close_mask = meta
            .batch_close_mask
            .as_ref()
            .and_then(pick)
            .ok_or_else(|| {
                hanzo_ml::Error::msg("QSA batched graph decode: missing batch_close_mask")
            })?;
        let step_words = if meta.sparse_out_width.is_some() {
            pick(&meta.step_words).ok_or_else(|| {
                hanzo_ml::Error::msg("QSA batched sparse graph decode: missing step_words buffer")
            })?
        } else {
            batch_group_start_pos.clone()
        };
        Ok(Self {
            cfg,
            spans: offsets.iter().map(|&o| (o, 1)).collect(),
            tables: None,
            tables_gpu: None,
            packed_table_gpu: None,
            batched_sparse_step_words: None,
            ends: None,
            global_rows: None,
            selections: None,
            graph_state: Some(GraphDecodeState {
                closes_group: true,
                sparse_out_width: meta.sparse_out_width,
                batch_size: b_sz,
                table_stride: meta.block_table_stride,
                block_size,
                table_gpu,
                step_words,
                ends_gpu: None,
                group_cos_sin,
                batch_prior_tokens: Some(batch_prior_tokens),
                batch_group_start_pos: Some(batch_group_start_pos),
                batch_close_mask: Some(batch_close_mask),
            }),
        })
    }

    /// Sequence `b`'s pair of a cache entry: paged when the forward is, else from `eager`.
    pub(super) fn pair<'a>(
        &'a self,
        b: usize,
        eager: &KvCache,
        paged: Option<&'a (Tensor, Tensor)>,
        scales: (Option<&'a Tensor>, Option<&'a Tensor>),
        target_dtype: Option<DType>,
    ) -> Result<Pair<'a>> {
        if let (Some(cache), Some(gs)) = (paged, &self.graph_state) {
            return Pair::paged_with_scales(
                cache,
                scales,
                target_dtype,
                &[],
                Some(&gs.table_gpu),
                gs.block_size,
            );
        }
        match (paged, &self.tables) {
            (Some(cache), Some((tables, size))) => Pair::paged_with_scales(
                cache,
                scales,
                target_dtype,
                &tables[b],
                self.tables_gpu.as_ref().and_then(|v| v.get(b)),
                *size,
            ),
            (None, _) => Pair::eager(eager, b),
            (Some(_), None) => hanzo_ml::bail!("QSA: a paged cache without block tables"),
        }
    }
}

/// A layer's paged K/V entry, its paged index entry, and the forward's metadata.
pub(crate) type Paged<'a> = (
    &'a (Tensor, Tensor),
    &'a (Tensor, Tensor),
    &'a PagedAttentionInputMetadata,
);

/// One attention layer's caches in a forward.
pub(crate) struct Store<'a> {
    /// The eager K/V, which the paged path leaves alone.
    pub kv: &'a mut KvCache,
    /// The eager index.
    pub index: &'a mut KvCache,
    pub paged: Option<Paged<'a>>,
}

/// Zero-sync single-launch batched paged QSA sparse+dense decode on CUDA:
/// 1. `qsa_batched_paged_index_score_cuda`: fused paged index scoring directly from `index.0`
///    (zero intermediate `kc` gather buffer; skips dense sequences `visible_g <= cfg.blocks`).
/// 2. `try_qsa_topk_expand`: deterministic on-GPU radix top-`cfg.blocks` group selection `[B, blocks]`.
/// 3. `try_qsa_sparse_decode_batched_cuda`: fused paged sparse+dense GQA decode attention `[B, 1, H*D]`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(super) fn try_run_batched_sparse_decode_cuda(
    q: &Tensor,
    iq: &Tensor,
    main: &(Tensor, Tensor),
    main_scales: (Option<&Tensor>, Option<&Tensor>),
    index: &(Tensor, Tensor),
    index_scales: (Option<&Tensor>, Option<&Tensor>),
    table_gpu: &Tensor,
    row_meta: &Tensor,
    ctx_lens: &Tensor,
    block_size: usize,
    table_stride: usize,
    cap_groups: usize,
    cfg: &Config,
) -> Result<Option<Tensor>> {
    if !q.device().is_cuda() || cap_groups == 0 || block_size == 0 || table_stride == 0 {
        return Ok(None);
    }
    let b_sz = q.dim(0)?;
    let (idx_is_hnd, idx_x_vec) = match Layout::of(&index.0, &index.1)? {
        (Layout::Key, Layout::Value) => {
            let (_, _, _, _, x_vec) = index.0.dims5()?;
            (false, x_vec)
        }
        (Layout::Hnd, Layout::Hnd) => (true, 1usize),
        _ => return Ok(None),
    };
    let main_paged_layout = match Layout::of(&main.0, &main.1)? {
        (Layout::Key, Layout::Value) => {
            let (_, _, _, _, x_vec) = main.0.dims5()?;
            if main.0.dtype() == DType::F8E4M3 {
                crate::cuda::qsa::QsaCudaPagedLayout::StandardFp8 { x_vec }
            } else {
                crate::cuda::qsa::QsaCudaPagedLayout::Standard { x_vec }
            }
        }
        (Layout::Hnd, Layout::Hnd) => crate::cuda::qsa::QsaCudaPagedLayout::Hnd,
        _ => return Ok(None),
    };
    let iq_3d = iq.reshape((b_sz, cfg.heads, cfg.dim))?;
    let scores_gpu = crate::cuda::qsa::qsa_batched_paged_index_score_cuda(
        &iq_3d,
        &index.0,
        index_scales.0,
        table_gpu,
        ctx_lens,
        cap_groups,
        cfg.ratio,
        cfg.blocks,
        block_size,
        table_stride,
        idx_x_vec,
        idx_is_hnd,
    )?;
    let Some(top_groups) = hanzo_ml::dflash2_qsa::try_qsa_topk_expand(
        &scores_gpu,
        row_meta,
        cfg.blocks,
        1,
        cfg.blocks,
    )?
    else {
        return Ok(None);
    };
    crate::cuda::qsa::try_qsa_sparse_decode_batched_cuda(
        q,
        &main.0,
        &main.1,
        &top_groups,
        table_gpu,
        ctx_lens,
        main_paged_layout,
        block_size,
        table_stride,
        main_scales.0,
        main_scales.1,
        cfg.ratio,
    )
}

#[cfg(test)]
mod loop_tests {
    use super::*;
    #[test]
    fn first_selection_and_rows_are_scoped_to_forward_and_layer() -> Result<()> {
        let cfg = Config::new(1, 8, 2, 4)?;
        let mut batch = Batch::decode_single_graph(cfg, 32);
        batch.configure_loop(true, true)?;
        let t = Tensor::new(&[7u32], &Device::Cpu)?;
        batch.selection(15, || Ok(Some(t.clone())))?;
        let cached = batch.selection(15, || panic!("duplicate score"))?.unwrap();
        assert_eq!(cached.to_vec1::<u32>()?, vec![7]);
        assert!(batch.shared_rows(15, &t)?.is_none());
        batch.remember_global(15, &Pair::Eager(t.clone(), t.clone()), &t, &t)?;
        assert!(batch.shared_rows(19, &t)?.is_none());
        assert!(batch.shared_rows(15, &t)?.is_some());
        let mut next = Batch::decode_single_graph(cfg, 33);
        next.configure_loop(true, true)?;
        assert!(next.shared_rows(15, &t)?.is_none());
        assert!(next.selection(15, || Ok(None)).is_err());
        Ok(())
    }

    #[test]
    fn independent_selection_gathers_first_pass_rows() -> Result<()> {
        let mut b = Batch::decode_single_graph(Config::new(1, 8, 2, 4)?, 32);
        b.configure_loop(false, true)?;
        let t = Tensor::new(&[3f32, 5., 7.], &Device::Cpu)?.reshape((1, 1, 3, 1))?;
        let main = Pair::Eager(t.clone(), t.clone());
        b.remember_global(15, &main, &t, &t)?;
        for (index, expected) in [(2u32, 7f32), (0, 3.)] {
            let ids = Tensor::new(&[index], &Device::Cpu)?;
            let (k, _) = b.shared_rows(15, &ids)?.unwrap();
            assert_eq!(k.flatten_all()?.to_vec1::<f32>()?, vec![expected]);
        }
        Ok(())
    }
}
