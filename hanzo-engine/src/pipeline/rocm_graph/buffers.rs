//! Stable device-resident metadata buffers backing captured ROCm HIP decode
//! graphs. Kernels captured inside the graph read these fixed allocations;
//! [`RocmDecodeGraphMetadataBuffers::copy_from`] and
//! [`RocmDecodeGraphMetadataBuffers::copy_from_with_recurrent`] refresh their
//! contents in place via [`Var::set`] before each `hipGraphLaunch`.

use std::collections::HashMap;

use hanzo_ml::{DType, Device, DeviceLocation, Tensor, Var};

use crate::models::qsa;
use crate::pipeline::text_models_inputs_processor::{
    PagedAttentionInputMetadata, QsaDecodeGraphMetadata,
};

type RocmGraphVarMap = HashMap<DeviceLocation, Var>;

struct QsaDecodeGraphBuffers {
    cfg: qsa::Config,
    mode: qsa::DecodeGraphMode,
    batch_size: usize,
    table_stride: usize,
    step_words: Option<RocmGraphVarMap>,
    ends: Option<HashMap<DeviceLocation, Tensor>>,
    batch_prior_tokens: Option<RocmGraphVarMap>,
    batch_group_start_pos: Option<RocmGraphVarMap>,
    batch_close_mask: Option<RocmGraphVarMap>,
}

/// Stable device buffers backing a captured decode graph. The graph's kernels
/// were captured reading these exact allocations; [`Self::copy_from`] refreshes
/// their contents in place between replays. Mirrors `CudaDecodeGraphMetadataBuffers`.
pub(crate) struct RocmDecodeGraphMetadataBuffers {
    slot_mappings: RocmGraphVarMap,
    block_tables: Option<RocmGraphVarMap>,
    context_lens: Option<RocmGraphVarMap>,
    /// Full-attention block tables / context lens. Models without a sliding
    /// window (e.g. Qwen3) take the `use_full` decode path in
    /// `paged_attention::layers::paged_attention`, where the paged-attn kernel
    /// reads `full_context_lens` / `full_block_tables` instead of the windowed
    /// ones. These MUST be refreshed every token exactly like their non-full
    /// counterparts — otherwise the captured kernel attends a FROZEN context
    /// span (the warmup length) and decode degenerates. Mirrors CUDA.
    full_block_tables: Option<RocmGraphVarMap>,
    full_context_lens: Option<RocmGraphVarMap>,
    rope_positions: RocmGraphVarMap,
    recurrent_state_indices: Option<RocmGraphVarMap>,
    qsa: Option<QsaDecodeGraphBuffers>,
    /// Last-seen block-table contents; block tables only change when the paging
    /// layout shifts, so we skip the copy otherwise (mirrors CUDA's signature).
    block_table_signature: Option<Vec<u64>>,
    full_block_table_signature: Option<Vec<u64>>,
}

impl RocmDecodeGraphMetadataBuffers {
    /// Allocates the stable buffers from the warmup metadata and returns a rebound
    /// [`PagedAttentionInputMetadata`] whose tensors point at those buffers, so the
    /// captured forward reads the stable allocations. Mirrors
    /// `CudaDecodeGraphMetadataBuffers::new`.
    #[allow(dead_code)]
    pub(crate) fn new(
        metadata: &PagedAttentionInputMetadata,
        seqlen_offsets: &[usize],
        block_size: usize,
    ) -> hanzo_ml::Result<(Self, PagedAttentionInputMetadata)> {
        Self::new_with_qsa_and_recurrent(metadata, seqlen_offsets, block_size, None, None)
    }

    #[allow(dead_code)]
    pub(crate) fn new_with_qsa(
        metadata: &PagedAttentionInputMetadata,
        seqlen_offsets: &[usize],
        block_size: usize,
        qsa_cfg: Option<qsa::Config>,
    ) -> hanzo_ml::Result<(Self, PagedAttentionInputMetadata)> {
        Self::new_with_qsa_and_recurrent(metadata, seqlen_offsets, block_size, qsa_cfg, None)
    }

    pub(crate) fn new_with_qsa_and_recurrent(
        metadata: &PagedAttentionInputMetadata,
        seqlen_offsets: &[usize],
        block_size: usize,
        qsa_cfg: Option<qsa::Config>,
        recurrent_state_indices: Option<&Tensor>,
    ) -> hanzo_ml::Result<(Self, PagedAttentionInputMetadata)> {
        let slot_mappings = var_map_from_tensor_map(&metadata.slot_mappings)?;
        let rope_positions = rope_positions_var_map(&metadata.slot_mappings, seqlen_offsets)?;
        let recurrent_state_indices = match recurrent_state_indices {
            Some(idx) => Some(recurrent_indices_var_map(&metadata.slot_mappings, idx)?),
            None => None,
        };
        let block_tables = option_var_map_from_tensor_map(metadata.block_tables.as_ref())?;
        let full_block_tables =
            option_var_map_from_tensor_map(metadata.full_block_tables.as_ref())?;
        let qsa = match (qsa_cfg, seqlen_offsets) {
            (Some(cfg), &[offset]) => {
                let table_blocks = qsa_table_blocks_from_metadata(metadata);
                let mode = qsa::DecodeGraphMode::for_step(cfg, offset, table_blocks, block_size);
                let step_words = qsa_step_words_var_map(&metadata.slot_mappings, cfg, offset)?;
                let ends = mode
                    .cap_groups()
                    .map(|cap_groups| qsa_ends_tensor_map(&metadata.slot_mappings, cfg, cap_groups))
                    .transpose()?;
                Some(QsaDecodeGraphBuffers {
                    cfg,
                    mode,
                    batch_size: 1,
                    table_stride: table_blocks,
                    step_words: Some(step_words),
                    ends,
                    batch_prior_tokens: None,
                    batch_group_start_pos: None,
                    batch_close_mask: None,
                })
            }
            (Some(cfg), offsets)
                if offsets.len() > 1 && offsets.iter().all(|&o| o + 1 <= cfg.width()) =>
            {
                let b_sz = offsets.len();
                let table_stride = qsa_table_blocks_from_metadata(metadata);
                let (batch_prior_tokens, batch_group_start_pos, batch_close_mask) =
                    qsa_batched_dense_var_maps(&metadata.slot_mappings, cfg, offsets)?;
                Some(QsaDecodeGraphBuffers {
                    cfg,
                    mode: qsa::DecodeGraphMode::DenseBatched,
                    batch_size: b_sz,
                    table_stride,
                    step_words: None,
                    ends: None,
                    batch_prior_tokens: Some(batch_prior_tokens),
                    batch_group_start_pos: Some(batch_group_start_pos),
                    batch_close_mask: Some(batch_close_mask),
                })
            }
            _ => None,
        };
        let buffers = Self {
            slot_mappings,
            block_tables,
            context_lens: option_var_map_from_tensor_map(metadata.context_lens.as_ref())?,
            full_block_tables,
            full_context_lens: option_var_map_from_tensor_map(metadata.full_context_lens.as_ref())?,
            rope_positions,
            recurrent_state_indices,
            qsa,
            block_table_signature: metadata.block_table_signature.clone(),
            full_block_table_signature: metadata.full_block_table_signature.clone(),
        };
        let metadata = buffers.metadata_from(metadata, block_size)?;
        Ok((buffers, metadata))
    }

    /// Refreshes the stable buffers in place with the contents for the current
    /// token before replaying. Mirrors `CudaDecodeGraphMetadataBuffers::copy_from`.
    #[allow(dead_code)]
    pub(crate) fn copy_from(
        &mut self,
        metadata: &PagedAttentionInputMetadata,
        seqlen_offsets: &[usize],
    ) -> hanzo_ml::Result<()> {
        self.copy_from_with_recurrent(metadata, seqlen_offsets, None)
    }

    pub(crate) fn copy_from_with_recurrent(
        &mut self,
        metadata: &PagedAttentionInputMetadata,
        seqlen_offsets: &[usize],
        recurrent_state_indices: Option<&Tensor>,
    ) -> hanzo_ml::Result<()> {
        let block_tables_changed =
            signature_changed(&self.block_table_signature, &metadata.block_table_signature);
        let full_block_tables_changed = signature_changed(
            &self.full_block_table_signature,
            &metadata.full_block_table_signature,
        );

        // slot_mappings and (full_)context_lens advance every token (new KV slot
        // + the device-resident running context length), so always refresh them.
        // Models without a sliding window (Qwen3) read full_context_lens in the
        // paged-attn kernel via the `use_full` path, so it MUST advance too —
        // freezing it pins attention to the warmup span and decode degenerates.
        copy_var_map(
            &self.slot_mappings,
            &metadata.slot_mappings,
            "slot_mappings",
        )?;
        copy_option_var_map(
            &self.context_lens,
            metadata.context_lens.as_ref(),
            "context_lens",
        )?;
        copy_option_var_map(
            &self.full_context_lens,
            metadata.full_context_lens.as_ref(),
            "full_context_lens",
        )?;
        // block_tables only change when the paging layout shifts (new block
        // allocated); skip the copy otherwise. The bucketed key guarantees the
        // shape is unchanged within a graph.
        if block_tables_changed {
            copy_option_var_map(
                &self.block_tables,
                metadata.block_tables.as_ref(),
                "block_tables",
            )?;
            self.block_table_signature = metadata.block_table_signature.clone();
        }
        if full_block_tables_changed {
            copy_option_var_map(
                &self.full_block_tables,
                metadata.full_block_tables.as_ref(),
                "full_block_tables",
            )?;
            self.full_block_table_signature = metadata.full_block_table_signature.clone();
        }
        // RoPE position advances by one per token; recompute on device in place.
        copy_rope_positions(&self.rope_positions, seqlen_offsets)?;
        match (&self.recurrent_state_indices, recurrent_state_indices) {
            (Some(dst), Some(src)) => copy_recurrent_indices(dst, src)?,
            (None, None) => {}
            _ => hanzo_ml::bail!(
                "recurrent_state_indices changed optional state during ROCm graph replay"
            ),
        }
        if let Some(qsa) = &self.qsa {
            match (qsa.mode, seqlen_offsets) {
                (qsa::DecodeGraphMode::DenseBatched, offsets)
                    if offsets.len() == qsa.batch_size =>
                {
                    if let (Some(pt), Some(gp), Some(cm)) = (
                        qsa.batch_prior_tokens.as_ref(),
                        qsa.batch_group_start_pos.as_ref(),
                        qsa.batch_close_mask.as_ref(),
                    ) {
                        copy_qsa_batched_dense_controls(pt, gp, cm, qsa.cfg, offsets)?;
                    }
                }
                (_, &[offset]) => {
                    if let Some(sw) = qsa.step_words.as_ref() {
                        if qsa.mode.closes_group() || qsa.mode.sparse_out_width(qsa.cfg).is_some() {
                            copy_qsa_step_words(sw, qsa.cfg, offset)?;
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Builds a [`PagedAttentionInputMetadata`] whose rebindable tensors alias the
    /// stable buffers (so the captured forward and every replay read the same
    /// allocations), copying through the scalar / passthrough fields verbatim.
    /// Mirrors `CudaDecodeGraphMetadataBuffers::metadata_from` for the ROCm subset.
    fn metadata_from(
        &self,
        metadata: &PagedAttentionInputMetadata,
        block_size: usize,
    ) -> hanzo_ml::Result<PagedAttentionInputMetadata> {
        let qsa_decode_graph = match &self.qsa {
            Some(qsa) => {
                let block_table = if let Some(bt) = self
                    .full_block_tables
                    .as_ref()
                    .or(self.block_tables.as_ref())
                {
                    flatten_1d_tensor_map_from_var_map(bt)?
                } else {
                    HashMap::new()
                };
                Some(QsaDecodeGraphMetadata {
                    closes_group: qsa.mode.closes_group(),
                    sparse_out_width: qsa.mode.sparse_out_width(qsa.cfg),
                    batch_size: qsa.batch_size,
                    block_table_stride: qsa.table_stride,
                    block_table,
                    step_words: qsa
                        .step_words
                        .as_ref()
                        .map(tensor_map_from_var_map)
                        .unwrap_or_default(),
                    ends: qsa.ends.clone(),
                    batch_prior_tokens: qsa
                        .batch_prior_tokens
                        .as_ref()
                        .map(tensor_map_from_var_map),
                    batch_group_start_pos: qsa
                        .batch_group_start_pos
                        .as_ref()
                        .map(tensor_map_from_var_map),
                    batch_close_mask: qsa.batch_close_mask.as_ref().map(tensor_map_from_var_map),
                })
            }
            None => None,
        };
        Ok(PagedAttentionInputMetadata {
            block_tables: option_tensor_map_from_var_map(&self.block_tables),
            context_lens: option_tensor_map_from_var_map(&self.context_lens),
            block_size: metadata.block_size,
            paged_context_lens_cpu: metadata.paged_context_lens_cpu.clone(),
            full_paged_context_lens_cpu: metadata.full_paged_context_lens_cpu.clone(),
            slot_mappings: tensor_map_from_var_map(&self.slot_mappings),
            max_context_len: bucket_context_len_from_vars(&self.block_tables, block_size),
            // Alias the STABLE full buffers (refreshed in copy_from) so the
            // captured `use_full` paged-attn reads the advancing context span,
            // not a frozen warmup clone. full_max_context_len is the bucketed
            // capacity (position-invariant), matching CUDA.
            full_block_tables: option_tensor_map_from_var_map(&self.full_block_tables),
            full_context_lens: option_tensor_map_from_var_map(&self.full_context_lens),
            full_max_context_len: bucket_context_len_from_vars(&self.full_block_tables, block_size),
            is_first_prompt_chunk: metadata.is_first_prompt_chunk,
            disable_cuda_graphs: metadata.disable_cuda_graphs,
            paged_kv_indptr: metadata.paged_kv_indptr.clone(),
            paged_kv_indices: metadata.paged_kv_indices.clone(),
            paged_kv_last_page_len: metadata.paged_kv_last_page_len.clone(),
            full_paged_kv_indptr: metadata.full_paged_kv_indptr.clone(),
            full_paged_kv_indices: metadata.full_paged_kv_indices.clone(),
            full_paged_kv_last_page_len: metadata.full_paged_kv_last_page_len.clone(),
            paged_kv_q_indptr: metadata.paged_kv_q_indptr.clone(),
            paged_kv_qo_tile_indices: metadata.paged_kv_qo_tile_indices.clone(),
            paged_kv_request_indices: metadata.paged_kv_request_indices.clone(),
            paged_kv_tile_indices: metadata.paged_kv_tile_indices.clone(),
            paged_kv_o_indptr: metadata.paged_kv_o_indptr.clone(),
            paged_kv_chunk_size: metadata.paged_kv_chunk_size.clone(),
            paged_kv_block_valid_mask: metadata.paged_kv_block_valid_mask.clone(),
            block_table_signature: self.block_table_signature.clone(),
            full_paged_kv_q_indptr: metadata.full_paged_kv_q_indptr.clone(),
            full_paged_kv_qo_tile_indices: metadata.full_paged_kv_qo_tile_indices.clone(),
            full_paged_kv_request_indices: metadata.full_paged_kv_request_indices.clone(),
            full_paged_kv_tile_indices: metadata.full_paged_kv_tile_indices.clone(),
            full_paged_kv_o_indptr: metadata.full_paged_kv_o_indptr.clone(),
            full_paged_kv_chunk_size: metadata.full_paged_kv_chunk_size.clone(),
            full_paged_kv_block_valid_mask: metadata.full_paged_kv_block_valid_mask.clone(),
            full_block_table_signature: self.full_block_table_signature.clone(),
            rope_positions: Some(tensor_map_from_var_map(&self.rope_positions)),
            num_cached_tokens: metadata.num_cached_tokens.clone(),
            query_lens: metadata.query_lens.clone(),
            cu_seqlens_q: metadata.cu_seqlens_q.clone(),
            cu_seqlens_kv: metadata.cu_seqlens_kv.clone(),
            block_tables_row0_cpu: metadata.block_tables_row0_cpu.clone(),
            full_block_tables_row0_cpu: metadata.full_block_tables_row0_cpu.clone(),
            slot_real_lens_cpu: metadata.slot_real_lens_cpu.clone(),
            block_tables_cpu: metadata.block_tables_cpu.clone(),
            full_block_tables_cpu: metadata.full_block_tables_cpu.clone(),
            decode_tokens_cpu: metadata.decode_tokens_cpu.clone(),
            recurrent_state_indices: option_tensor_map_from_var_map(&self.recurrent_state_indices),
            qsa_decode_graph,
        })
    }
}

pub(super) fn qsa_table_blocks_from_metadata(metadata: &PagedAttentionInputMetadata) -> usize {
    metadata
        .full_block_tables
        .as_ref()
        .or(metadata.block_tables.as_ref())
        .and_then(|map| map.values().next())
        .and_then(|tensor| tensor.dims().last().copied())
        .unwrap_or(0)
}

fn bucket_context_len_from_vars(map: &Option<RocmGraphVarMap>, block_size: usize) -> Option<usize> {
    map.as_ref()
        .and_then(|map| map.values().next())
        .and_then(|var| var.as_detached_tensor().dims().last().copied())
        .map(|blocks| blocks * block_size)
}

fn signature_changed(previous: &Option<Vec<u64>>, current: &Option<Vec<u64>>) -> bool {
    match (previous, current) {
        (Some(previous), Some(current)) => previous != current,
        _ => true,
    }
}

fn var_map_from_tensor_map(
    map: &HashMap<DeviceLocation, Tensor>,
) -> hanzo_ml::Result<RocmGraphVarMap> {
    map.iter()
        .map(|(location, tensor)| Ok((*location, Var::from_tensor(tensor)?)))
        .collect()
}

fn option_var_map_from_tensor_map(
    map: Option<&HashMap<DeviceLocation, Tensor>>,
) -> hanzo_ml::Result<Option<RocmGraphVarMap>> {
    map.map(var_map_from_tensor_map).transpose()
}

fn tensor_map_from_var_map(map: &RocmGraphVarMap) -> HashMap<DeviceLocation, Tensor> {
    map.iter()
        .map(|(location, var)| (*location, var.as_detached_tensor()))
        .collect()
}

fn option_tensor_map_from_var_map(
    map: &Option<RocmGraphVarMap>,
) -> Option<HashMap<DeviceLocation, Tensor>> {
    map.as_ref().map(tensor_map_from_var_map)
}

fn copy_var_map(
    dst: &RocmGraphVarMap,
    src: &HashMap<DeviceLocation, Tensor>,
    name: &str,
) -> hanzo_ml::Result<()> {
    if dst.len() != src.len() {
        hanzo_ml::bail!("{name} device count changed during ROCm graph replay");
    }
    for (location, dst) in dst {
        let src = src
            .get(location)
            .ok_or_else(|| hanzo_ml::Error::msg(format!("{name} missing {location:?}")))?;
        dst.set(src)?;
    }
    Ok(())
}

fn copy_option_var_map(
    dst: &Option<RocmGraphVarMap>,
    src: Option<&HashMap<DeviceLocation, Tensor>>,
    name: &str,
) -> hanzo_ml::Result<()> {
    match (dst, src) {
        (Some(dst), Some(src)) => copy_var_map(dst, src, name),
        (None, None) => Ok(()),
        _ => hanzo_ml::bail!("{name} changed optional state during ROCm graph replay"),
    }
}

fn rope_positions_tensor(seqlen_offsets: &[usize], device: &Device) -> hanzo_ml::Result<Tensor> {
    let mut positions = Vec::with_capacity(seqlen_offsets.len());
    for offset in seqlen_offsets {
        positions.push(u32::try_from(*offset).map_err(hanzo_ml::Error::wrap)?);
    }
    Tensor::from_vec(positions, (seqlen_offsets.len(),), device)
}

fn rope_positions_var_map(
    slot_mappings: &HashMap<DeviceLocation, Tensor>,
    seqlen_offsets: &[usize],
) -> hanzo_ml::Result<RocmGraphVarMap> {
    slot_mappings
        .iter()
        .map(|(location, tensor)| {
            let positions = rope_positions_tensor(seqlen_offsets, tensor.device())?;
            Ok((*location, Var::from_tensor(&positions)?))
        })
        .collect()
}

fn copy_rope_positions(dst: &RocmGraphVarMap, seqlen_offsets: &[usize]) -> hanzo_ml::Result<()> {
    for dst in dst.values() {
        let positions = rope_positions_tensor(seqlen_offsets, dst.device())?;
        dst.set(&positions)?;
    }
    Ok(())
}

fn recurrent_indices_var_map(
    slot_mappings: &HashMap<DeviceLocation, Tensor>,
    indices: &Tensor,
) -> hanzo_ml::Result<RocmGraphVarMap> {
    let indices = if indices.dtype() == DType::U32 {
        indices.contiguous()?
    } else {
        indices.to_dtype(DType::U32)?.contiguous()?
    };
    slot_mappings
        .iter()
        .map(|(location, tensor)| {
            let t = if indices.device().same_device(tensor.device()) {
                indices.clone()
            } else {
                indices.to_device(tensor.device())?
            };
            Ok((*location, Var::from_tensor(&t)?))
        })
        .collect()
}

fn copy_recurrent_indices(dst: &RocmGraphVarMap, indices: &Tensor) -> hanzo_ml::Result<()> {
    let indices = if indices.dtype() == DType::U32 {
        indices.contiguous()?
    } else {
        indices.to_dtype(DType::U32)?.contiguous()?
    };
    for var in dst.values() {
        let t = if indices.device().same_device(var.device()) {
            indices.clone()
        } else {
            indices.to_device(var.device())?
        };
        var.set(&t)?;
    }
    Ok(())
}

fn qsa_batched_dense_var_maps(
    slot_mappings: &HashMap<DeviceLocation, Tensor>,
    cfg: qsa::Config,
    offsets: &[usize],
) -> hanzo_ml::Result<(RocmGraphVarMap, RocmGraphVarMap, RocmGraphVarMap)> {
    let b_sz = offsets.len();
    let num_prior = (cfg.ratio() - 1).max(1);
    let (prior_tokens, group_start_pos, close_mask) =
        qsa::decode_graph_batched_dense_controls(cfg, offsets);
    let mut pt_map = HashMap::with_capacity(slot_mappings.len());
    let mut gp_map = HashMap::with_capacity(slot_mappings.len());
    let mut cm_map = HashMap::with_capacity(slot_mappings.len());
    for (location, tensor) in slot_mappings {
        let dev = tensor.device();
        let pt = Tensor::from_vec(prior_tokens.clone(), (b_sz, num_prior), dev)?;
        let gp = Tensor::from_vec(group_start_pos.clone(), (b_sz,), dev)?;
        let cm = Tensor::from_vec(close_mask.clone(), (b_sz,), dev)?;
        pt_map.insert(*location, Var::from_tensor(&pt)?);
        gp_map.insert(*location, Var::from_tensor(&gp)?);
        cm_map.insert(*location, Var::from_tensor(&cm)?);
    }
    Ok((pt_map, gp_map, cm_map))
}

fn copy_qsa_batched_dense_controls(
    pt_dst: &RocmGraphVarMap,
    gp_dst: &RocmGraphVarMap,
    cm_dst: &RocmGraphVarMap,
    cfg: qsa::Config,
    offsets: &[usize],
) -> hanzo_ml::Result<()> {
    let b_sz = offsets.len();
    let num_prior = (cfg.ratio() - 1).max(1);
    let (prior_tokens, group_start_pos, close_mask) =
        qsa::decode_graph_batched_dense_controls(cfg, offsets);
    for var in pt_dst.values() {
        let t = Tensor::from_vec(prior_tokens.clone(), (b_sz, num_prior), var.device())?;
        var.set(&t)?;
    }
    for var in gp_dst.values() {
        let t = Tensor::from_vec(group_start_pos.clone(), (b_sz,), var.device())?;
        var.set(&t)?;
    }
    for var in cm_dst.values() {
        let t = Tensor::from_vec(close_mask.clone(), (b_sz,), var.device())?;
        var.set(&t)?;
    }
    Ok(())
}

fn qsa_step_words_tensor(
    cfg: qsa::Config,
    offset: usize,
    device: &Device,
) -> hanzo_ml::Result<Tensor> {
    let words = qsa::decode_graph_step_words(cfg, offset);
    let len = words.len();
    Tensor::from_vec(words, (len,), device)
}

fn qsa_step_words_var_map(
    slot_mappings: &HashMap<DeviceLocation, Tensor>,
    cfg: qsa::Config,
    offset: usize,
) -> hanzo_ml::Result<RocmGraphVarMap> {
    slot_mappings
        .iter()
        .map(|(location, tensor)| {
            let words = qsa_step_words_tensor(cfg, offset, tensor.device())?;
            Ok((*location, Var::from_tensor(&words)?))
        })
        .collect()
}

fn copy_qsa_step_words(
    dst: &RocmGraphVarMap,
    cfg: qsa::Config,
    offset: usize,
) -> hanzo_ml::Result<()> {
    for dst in dst.values() {
        let words = qsa_step_words_tensor(cfg, offset, dst.device())?;
        dst.set(&words)?;
    }
    Ok(())
}

fn qsa_ends_tensor_map(
    slot_mappings: &HashMap<DeviceLocation, Tensor>,
    cfg: qsa::Config,
    cap_groups: usize,
) -> hanzo_ml::Result<HashMap<DeviceLocation, Tensor>> {
    let ends = qsa::decode_graph_group_ends(cfg, cap_groups);
    let len = ends.len();
    slot_mappings
        .iter()
        .map(|(location, tensor)| {
            Ok((
                *location,
                Tensor::from_vec(ends.clone(), (len,), tensor.device())?,
            ))
        })
        .collect()
}

fn flatten_1d_tensor_map_from_var_map(
    map: &RocmGraphVarMap,
) -> hanzo_ml::Result<HashMap<DeviceLocation, Tensor>> {
    map.iter()
        .map(|(location, var)| {
            let t = var.as_detached_tensor();
            let len = t.elem_count();
            Ok((*location, t.reshape((len,))?))
        })
        .collect()
}
