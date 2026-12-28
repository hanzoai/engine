//! Metal decode-graph: the Metal-backend analog of [`crate::pipeline::cuda_graph`].
//!
//! # Why this is structured like the CUDA decode-graph but does *not* replay a graph
//!
//! On CUDA the decode fast-path captures the per-token forward into a `cudaGraph`
//! (via stream capture) and replays it with `cuGraphLaunch`, collapsing all the
//! per-kernel launch overhead into a single graph launch. Metal has **no 1:1
//! equivalent** of capture/replay for an arbitrary, already-encoded sequence of
//! compute dispatches:
//!
//! * An `MTLIndirectCommandBuffer` (ICB) *can* be replayed with
//!   `executeCommandsInBuffer`, but only for commands explicitly encoded into the
//!   ICB through `MTLIndirectComputeCommand`. In this codebase every kernel — the
//!   hanzo-ml matmul/softmax/RoPE/norm ops and the `hanzo-metal-kernels` paged-attn
//!   kernels — dispatches into the shared auto-committing compute encoder
//!   (`hanzo_metal_kernels::metal::Commands`), *not* into an ICB. Re-targeting all
//!   of them to an ICB would be an engine-wide rewrite of hanzo-ml + the kernel crate
//!   + paged-attn, and ICBs additionally cannot express the per-dispatch
//!   `setThreadgroupMemoryLength` that paged-attn v1/v2 require. ICB is therefore
//!   the wrong tool for a decode-graph *port*.
//! * A retained `MTLCommandBuffer` cannot be replayed either: once committed it is
//!   consumed, and Metal exposes no "re-commit" of a finished command buffer.
//!
//! What *does* port cleanly — and is the load-bearing half of the CUDA design — is
//! the **invariance machinery** paired with native single-command-buffer batching:
//! the per-token forward is made position- and length-invariant so that the work
//! encoded for token N is byte-for-byte the same dispatch sequence as token N-1,
//! differing only in the *contents* of a fixed set of device buffers (slot mappings,
//! context lengths, block tables, RoPE positions). On Metal we reuse that invariance
//! machinery and wrap the forward pass in [`run_in_metal_graph_batch`]
//! (`MetalDevice::with_graph_batch` / RAII [`hanzo_ml::MetalGraphBatchGuard`]),
//! coalescing all ~450 dispatches of a decode step into a single `MTLCommandBuffer`
//! (4096-dispatch budget via `METAL_GRAPH_MAX_COMPUTE_PER_BUFFER`) instead of
//! splitting every 50 dispatches.
//!
//! Concretely this module provides the Metal counterparts of the CUDA types:
//!
//! * [`MetalDecodeGraphKey`]   ~ `CudaDecodeGraphKey`
//! * [`MetalDecodeGraphMetadataBuffers`] ~ `CudaDecodeGraphMetadataBuffers`
//! * [`metal_decode_graphs_enabled`] (gated on `METAL_GRAPHS`)
//!
//! The pipeline gates in `normal.rs`, `gguf.rs`, and `multimodal.rs` mirror the
//! CUDA gates behind `#[cfg(feature = "metal")]`: `metal_decode_graphs_enabled()` +
//! model eligibility + `q_len == 1` + paged metadata present + `is_metal()`. The
//! CUDA and ROCm paths are untouched.

use std::collections::HashMap;

use hanzo_ml::{DType, Device, DeviceLocation, Tensor, Var};

use crate::pipeline::text_models_inputs_processor::PagedAttentionInputMetadata;

/// Cache capacity for compiled/warmed decode-graph entries, mirroring
/// `CUDA_DECODE_GRAPH_CACHE_CAPACITY` so the bucketed-key LRU behaves identically.
pub(crate) const METAL_DECODE_GRAPH_CACHE_CAPACITY: usize = 32;

/// Identity key for a warmed Metal decode step.
///
/// Two decode steps that produce the same key encode an identical command stream
/// (same shapes, dtypes, device placement, and bucketed `max_context_len`), so a
/// cached entry's stable metadata buffers can be reused by updating their contents
/// in place. This mirrors [`crate::pipeline::cuda_graph::CudaDecodeGraphKey`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MetalDecodeGraphKey {
    device: DeviceLocation,
    input_shape: Vec<usize>,
    input_dtype: DType,
    max_context_len: Option<usize>,
    full_max_context_len: Option<usize>,
    recurrent_slot: Option<usize>,
    recurrent_pool_gen: u64,
    overlay_rev: u32,
    passes: usize,
    personalization_sig: u64,
    personalization_gen: u64,
    pub(crate) kv_generation: u64,
    tensors: Vec<MetalGraphTensorKey>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct MetalGraphTensorKey {
    name: &'static str,
    location: DeviceLocation,
    shape: Vec<usize>,
    dtype: DType,
}

type MetalGraphVarMap = HashMap<DeviceLocation, Var>;

/// Stable per-step device buffers, updated in place between decode steps.
///
/// Each field is a map from device location to a [`Var`] whose backing Metal buffer
/// is allocated once and then overwritten via [`Var::set`] (an in-place
/// `copy_strided_src` into the same buffer — the buffer identity is preserved). The
/// paged-attention kernels read context lengths / block tables / slot mappings from
/// these device buffers, so the encoded launch geometry stays fixed (sized for the
/// bucketed `max_context_len`) while the actual attention math follows the live
/// device contents.
///
/// This is a field-for-field mirror of
/// [`crate::pipeline::cuda_graph::CudaDecodeGraphMetadataBuffers`]; keeping the shape
/// identical means the inputs-processor padding (`cuda_graph_block_table_len`, the
/// bucketing in `text_models_inputs_processor`) applies unchanged on Metal.
pub(crate) struct MetalDecodeGraphMetadataBuffers {
    slot_mappings: MetalGraphVarMap,
    block_tables: Option<MetalGraphVarMap>,
    context_lens: Option<MetalGraphVarMap>,
    full_block_tables: Option<MetalGraphVarMap>,
    full_context_lens: Option<MetalGraphVarMap>,
    paged_kv_indptr: Option<MetalGraphVarMap>,
    paged_kv_indices: Option<MetalGraphVarMap>,
    paged_kv_last_page_len: Option<MetalGraphVarMap>,
    full_paged_kv_indptr: Option<MetalGraphVarMap>,
    full_paged_kv_indices: Option<MetalGraphVarMap>,
    full_paged_kv_last_page_len: Option<MetalGraphVarMap>,
    paged_kv_request_indices: Option<MetalGraphVarMap>,
    paged_kv_tile_indices: Option<MetalGraphVarMap>,
    paged_kv_o_indptr: Option<MetalGraphVarMap>,
    paged_kv_chunk_size: Option<MetalGraphVarMap>,
    paged_kv_block_valid_mask: Option<MetalGraphVarMap>,
    full_paged_kv_request_indices: Option<MetalGraphVarMap>,
    full_paged_kv_tile_indices: Option<MetalGraphVarMap>,
    full_paged_kv_o_indptr: Option<MetalGraphVarMap>,
    full_paged_kv_chunk_size: Option<MetalGraphVarMap>,
    full_paged_kv_block_valid_mask: Option<MetalGraphVarMap>,
    rope_positions: MetalGraphVarMap,
    recurrent_state_indices: Option<MetalGraphVarMap>,
    block_table_signature: Option<Vec<u64>>,
    full_block_table_signature: Option<Vec<u64>>,
}

impl MetalDecodeGraphKey {
    pub(crate) fn new(
        input_ids: &Tensor,
        metadata: &PagedAttentionInputMetadata,
        block_size: usize,
    ) -> hanzo_ml::Result<Self> {
        let mut tensors = Vec::new();
        push_graph_tensor_keys("slot_mappings", Some(&metadata.slot_mappings), &mut tensors);
        push_graph_tensor_keys("block_tables", metadata.block_tables.as_ref(), &mut tensors);
        push_graph_tensor_keys("context_lens", metadata.context_lens.as_ref(), &mut tensors);
        push_graph_tensor_keys(
            "full_block_tables",
            metadata.full_block_tables.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "full_context_lens",
            metadata.full_context_lens.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "paged_kv_indptr",
            metadata.paged_kv_indptr.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "paged_kv_indices",
            metadata.paged_kv_indices.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "paged_kv_last_page_len",
            metadata.paged_kv_last_page_len.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "full_paged_kv_indptr",
            metadata.full_paged_kv_indptr.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "full_paged_kv_indices",
            metadata.full_paged_kv_indices.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "full_paged_kv_last_page_len",
            metadata.full_paged_kv_last_page_len.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "paged_kv_request_indices",
            metadata.paged_kv_request_indices.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "paged_kv_tile_indices",
            metadata.paged_kv_tile_indices.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "paged_kv_o_indptr",
            metadata.paged_kv_o_indptr.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "paged_kv_chunk_size",
            metadata.paged_kv_chunk_size.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "paged_kv_block_valid_mask",
            metadata.paged_kv_block_valid_mask.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "full_paged_kv_request_indices",
            metadata.full_paged_kv_request_indices.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "full_paged_kv_tile_indices",
            metadata.full_paged_kv_tile_indices.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "full_paged_kv_o_indptr",
            metadata.full_paged_kv_o_indptr.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "full_paged_kv_chunk_size",
            metadata.full_paged_kv_chunk_size.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "full_paged_kv_block_valid_mask",
            metadata.full_paged_kv_block_valid_mask.as_ref(),
            &mut tensors,
        );
        tensors.sort_by(|a, b| {
            a.name.cmp(b.name).then_with(|| {
                device_location_sort_key(&a.location).cmp(&device_location_sort_key(&b.location))
            })
        });

        Ok(Self {
            device: input_ids.device().location(),
            input_shape: input_ids.dims().to_vec(),
            input_dtype: input_ids.dtype(),
            max_context_len: bucket_context_len(metadata.block_tables.as_ref(), block_size),
            full_max_context_len: bucket_context_len(
                metadata.full_block_tables.as_ref(),
                block_size,
            ),
            recurrent_slot: None,
            recurrent_pool_gen: 0,
            overlay_rev: 0,
            passes: 1,
            personalization_sig: 0,
            personalization_gen: 0,
            kv_generation: crate::paged_attention::KV_GENERATION
                .load(std::sync::atomic::Ordering::Acquire),
            tensors,
        })
    }

    pub(crate) fn with_recurrent_slot(mut self, recurrent_slot: Option<usize>) -> Self {
        self.recurrent_slot = recurrent_slot;
        self
    }

    pub(crate) fn with_recurrent_pool_gen(mut self, recurrent_pool_gen: u64) -> Self {
        self.recurrent_pool_gen = recurrent_pool_gen;
        self
    }

    pub(crate) fn recurrent_pool_gen(&self) -> u64 {
        self.recurrent_pool_gen
    }

    pub(crate) fn with_overlay_rev(mut self, overlay_rev: u32) -> Self {
        self.overlay_rev = overlay_rev;
        self
    }

    pub(crate) fn with_passes(mut self, passes: usize) -> Self {
        self.passes = passes;
        self
    }

    pub(crate) fn with_personalization(
        mut self,
        personalization_sig: u64,
        personalization_gen: u64,
    ) -> Self {
        self.personalization_sig = personalization_sig;
        self.personalization_gen = personalization_gen;
        self
    }

    pub(crate) fn personalization_gen(&self) -> u64 {
        self.personalization_gen
    }
}

impl MetalDecodeGraphMetadataBuffers {
    pub(crate) fn new(
        metadata: &PagedAttentionInputMetadata,
        seqlen_offsets: &[usize],
        block_size: usize,
    ) -> hanzo_ml::Result<(Self, PagedAttentionInputMetadata)> {
        Self::new_with_recurrent(metadata, seqlen_offsets, block_size, None)
    }

    pub(crate) fn new_with_recurrent(
        metadata: &PagedAttentionInputMetadata,
        seqlen_offsets: &[usize],
        block_size: usize,
        recurrent_state_indices: Option<&Tensor>,
    ) -> hanzo_ml::Result<(Self, PagedAttentionInputMetadata)> {
        let slot_mappings = var_map_from_tensor_map(&metadata.slot_mappings)?;
        let rope_positions = rope_positions_var_map(&metadata.slot_mappings, seqlen_offsets)?;
        let recurrent_state_indices = match recurrent_state_indices {
            Some(idx) => Some(recurrent_indices_var_map(&metadata.slot_mappings, idx)?),
            None => None,
        };
        let buffers = Self {
            slot_mappings,
            block_tables: option_var_map_from_tensor_map(metadata.block_tables.as_ref())?,
            context_lens: option_var_map_from_tensor_map(metadata.context_lens.as_ref())?,
            full_block_tables: option_var_map_from_tensor_map(metadata.full_block_tables.as_ref())?,
            full_context_lens: option_var_map_from_tensor_map(metadata.full_context_lens.as_ref())?,
            paged_kv_indptr: option_var_map_from_tensor_map(metadata.paged_kv_indptr.as_ref())?,
            paged_kv_indices: option_var_map_from_tensor_map(metadata.paged_kv_indices.as_ref())?,
            paged_kv_last_page_len: option_var_map_from_tensor_map(
                metadata.paged_kv_last_page_len.as_ref(),
            )?,
            full_paged_kv_indptr: option_var_map_from_tensor_map(
                metadata.full_paged_kv_indptr.as_ref(),
            )?,
            full_paged_kv_indices: option_var_map_from_tensor_map(
                metadata.full_paged_kv_indices.as_ref(),
            )?,
            full_paged_kv_last_page_len: option_var_map_from_tensor_map(
                metadata.full_paged_kv_last_page_len.as_ref(),
            )?,
            paged_kv_request_indices: option_var_map_from_tensor_map(
                metadata.paged_kv_request_indices.as_ref(),
            )?,
            paged_kv_tile_indices: option_var_map_from_tensor_map(
                metadata.paged_kv_tile_indices.as_ref(),
            )?,
            paged_kv_o_indptr: option_var_map_from_tensor_map(metadata.paged_kv_o_indptr.as_ref())?,
            paged_kv_chunk_size: option_var_map_from_tensor_map(
                metadata.paged_kv_chunk_size.as_ref(),
            )?,
            paged_kv_block_valid_mask: option_var_map_from_tensor_map(
                metadata.paged_kv_block_valid_mask.as_ref(),
            )?,
            full_paged_kv_request_indices: option_var_map_from_tensor_map(
                metadata.full_paged_kv_request_indices.as_ref(),
            )?,
            full_paged_kv_tile_indices: option_var_map_from_tensor_map(
                metadata.full_paged_kv_tile_indices.as_ref(),
            )?,
            full_paged_kv_o_indptr: option_var_map_from_tensor_map(
                metadata.full_paged_kv_o_indptr.as_ref(),
            )?,
            full_paged_kv_chunk_size: option_var_map_from_tensor_map(
                metadata.full_paged_kv_chunk_size.as_ref(),
            )?,
            full_paged_kv_block_valid_mask: option_var_map_from_tensor_map(
                metadata.full_paged_kv_block_valid_mask.as_ref(),
            )?,
            rope_positions,
            recurrent_state_indices,
            block_table_signature: metadata.block_table_signature.clone(),
            full_block_table_signature: metadata.full_block_table_signature.clone(),
        };
        let metadata = buffers.metadata_from(metadata, block_size);
        Ok((buffers, metadata))
    }

    /// Update the stable device buffers in place for a new decode step.
    ///
    /// Mirrors `CudaDecodeGraphMetadataBuffers::copy_from`: only the buffers whose
    /// contents change every step (slot mappings, context lengths, last-page lengths,
    /// RoPE positions) are written unconditionally; the block-table-derived buffers
    /// are only re-uploaded when the block-table signature changes (which on Metal
    /// also matters because `Var::set` issues a blit/copy that would otherwise serialize
    /// the encoder).
    #[allow(dead_code)]
    pub(crate) fn copy_from(
        &mut self,
        metadata: &PagedAttentionInputMetadata,
        seqlen_offsets: &[usize],
    ) -> hanzo_ml::Result<()> {
        self.copy_from_with_recurrent(metadata, seqlen_offsets, None)
    }

    /// Update the stable device buffers (including optional batched recurrent state indices)
    /// in place for a new decode step.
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
        copy_option_var_map(
            &self.paged_kv_last_page_len,
            metadata.paged_kv_last_page_len.as_ref(),
            "paged_kv_last_page_len",
        )?;
        copy_option_var_map(
            &self.full_paged_kv_last_page_len,
            metadata.full_paged_kv_last_page_len.as_ref(),
            "full_paged_kv_last_page_len",
        )?;
        if block_tables_changed {
            copy_option_var_map(
                &self.block_tables,
                metadata.block_tables.as_ref(),
                "block_tables",
            )?;
            copy_option_var_map(
                &self.paged_kv_indptr,
                metadata.paged_kv_indptr.as_ref(),
                "paged_kv_indptr",
            )?;
            copy_option_var_map(
                &self.paged_kv_indices,
                metadata.paged_kv_indices.as_ref(),
                "paged_kv_indices",
            )?;
            copy_option_var_map(
                &self.paged_kv_request_indices,
                metadata.paged_kv_request_indices.as_ref(),
                "paged_kv_request_indices",
            )?;
            copy_option_var_map(
                &self.paged_kv_tile_indices,
                metadata.paged_kv_tile_indices.as_ref(),
                "paged_kv_tile_indices",
            )?;
            copy_option_var_map(
                &self.paged_kv_o_indptr,
                metadata.paged_kv_o_indptr.as_ref(),
                "paged_kv_o_indptr",
            )?;
            copy_option_var_map(
                &self.paged_kv_chunk_size,
                metadata.paged_kv_chunk_size.as_ref(),
                "paged_kv_chunk_size",
            )?;
            copy_option_var_map(
                &self.paged_kv_block_valid_mask,
                metadata.paged_kv_block_valid_mask.as_ref(),
                "paged_kv_block_valid_mask",
            )?;
            self.block_table_signature = metadata.block_table_signature.clone();
        }
        if full_block_tables_changed {
            copy_option_var_map(
                &self.full_block_tables,
                metadata.full_block_tables.as_ref(),
                "full_block_tables",
            )?;
            copy_option_var_map(
                &self.full_paged_kv_indptr,
                metadata.full_paged_kv_indptr.as_ref(),
                "full_paged_kv_indptr",
            )?;
            copy_option_var_map(
                &self.full_paged_kv_indices,
                metadata.full_paged_kv_indices.as_ref(),
                "full_paged_kv_indices",
            )?;
            copy_option_var_map(
                &self.full_paged_kv_request_indices,
                metadata.full_paged_kv_request_indices.as_ref(),
                "full_paged_kv_request_indices",
            )?;
            copy_option_var_map(
                &self.full_paged_kv_tile_indices,
                metadata.full_paged_kv_tile_indices.as_ref(),
                "full_paged_kv_tile_indices",
            )?;
            copy_option_var_map(
                &self.full_paged_kv_o_indptr,
                metadata.full_paged_kv_o_indptr.as_ref(),
                "full_paged_kv_o_indptr",
            )?;
            copy_option_var_map(
                &self.full_paged_kv_chunk_size,
                metadata.full_paged_kv_chunk_size.as_ref(),
                "full_paged_kv_chunk_size",
            )?;
            copy_option_var_map(
                &self.full_paged_kv_block_valid_mask,
                metadata.full_paged_kv_block_valid_mask.as_ref(),
                "full_paged_kv_block_valid_mask",
            )?;
            self.full_block_table_signature = metadata.full_block_table_signature.clone();
        }
        copy_rope_positions(&self.rope_positions, seqlen_offsets)?;
        match (&self.recurrent_state_indices, recurrent_state_indices) {
            (Some(dst_rec), Some(src_rec)) => copy_recurrent_indices(dst_rec, src_rec)?,
            (None, None) => {}
            _ => hanzo_ml::bail!(
                "recurrent_state_indices changed optional state during Metal decode-graph replay"
            ),
        }
        Ok(())
    }

    /// Refresh both the stable Metal device buffers (in place via `Var::set`) and the CPU-side
    /// mirror fields on `rebound`.
    ///
    /// Unlike CUDA/ROCm graph launch, Metal decode-graph replay re-runs Rust `forward()` with
    /// `&entry.metadata`, so host-side fields (`decode_tokens_cpu`, `paged_context_lens_cpu`,
    /// `full_paged_context_lens_cpu`, `block_tables*_cpu`, `slot_real_lens_cpu`) must also
    /// reflect the live step to prevent stale-token / stale-context-length reads.
    pub(crate) fn refresh_for_step(
        &mut self,
        rebound: &mut PagedAttentionInputMetadata,
        live: &PagedAttentionInputMetadata,
        seqlen_offsets: &[usize],
        recurrent_state_indices: Option<&Tensor>,
    ) -> hanzo_ml::Result<()> {
        self.copy_from_with_recurrent(live, seqlen_offsets, recurrent_state_indices)?;
        rebound.paged_context_lens_cpu = live.paged_context_lens_cpu.clone();
        rebound.full_paged_context_lens_cpu = live.full_paged_context_lens_cpu.clone();
        rebound.block_table_signature = self.block_table_signature.clone();
        rebound.full_block_table_signature = self.full_block_table_signature.clone();
        rebound.block_tables_row0_cpu = live.block_tables_row0_cpu.clone();
        rebound.full_block_tables_row0_cpu = live.full_block_tables_row0_cpu.clone();
        rebound.slot_real_lens_cpu = live.slot_real_lens_cpu.clone();
        rebound.block_tables_cpu = live.block_tables_cpu.clone();
        rebound.full_block_tables_cpu = live.full_block_tables_cpu.clone();
        rebound.decode_tokens_cpu = live.decode_tokens_cpu.clone();
        rebound.is_first_prompt_chunk = live.is_first_prompt_chunk;
        rebound.disable_cuda_graphs = live.disable_cuda_graphs;
        Ok(())
    }

    /// Build a [`PagedAttentionInputMetadata`] that references the stable device
    /// buffers instead of the freshly-built per-step tensors, so the warmed forward
    /// reads from the buffers that [`Self::copy_from`] updates in place.
    fn metadata_from(
        &self,
        metadata: &PagedAttentionInputMetadata,
        block_size: usize,
    ) -> PagedAttentionInputMetadata {
        PagedAttentionInputMetadata {
            block_tables: option_tensor_map_from_var_map(&self.block_tables),
            context_lens: option_tensor_map_from_var_map(&self.context_lens),
            block_size: metadata.block_size,
            paged_context_lens_cpu: metadata.paged_context_lens_cpu.clone(),
            full_paged_context_lens_cpu: metadata.full_paged_context_lens_cpu.clone(),
            slot_mappings: tensor_map_from_var_map(&self.slot_mappings),
            max_context_len: bucket_context_len_from_vars(&self.block_tables, block_size),
            full_block_tables: option_tensor_map_from_var_map(&self.full_block_tables),
            full_context_lens: option_tensor_map_from_var_map(&self.full_context_lens),
            full_max_context_len: bucket_context_len_from_vars(&self.full_block_tables, block_size),
            is_first_prompt_chunk: metadata.is_first_prompt_chunk,
            disable_cuda_graphs: metadata.disable_cuda_graphs,
            paged_kv_indptr: option_tensor_map_from_var_map(&self.paged_kv_indptr),
            paged_kv_indices: option_tensor_map_from_var_map(&self.paged_kv_indices),
            paged_kv_last_page_len: option_tensor_map_from_var_map(&self.paged_kv_last_page_len),
            full_paged_kv_indptr: option_tensor_map_from_var_map(&self.full_paged_kv_indptr),
            full_paged_kv_indices: option_tensor_map_from_var_map(&self.full_paged_kv_indices),
            full_paged_kv_last_page_len: option_tensor_map_from_var_map(
                &self.full_paged_kv_last_page_len,
            ),
            paged_kv_q_indptr: metadata.paged_kv_q_indptr.clone(),
            paged_kv_qo_tile_indices: metadata.paged_kv_qo_tile_indices.clone(),
            paged_kv_request_indices: option_tensor_map_from_var_map(
                &self.paged_kv_request_indices,
            ),
            paged_kv_tile_indices: option_tensor_map_from_var_map(&self.paged_kv_tile_indices),
            paged_kv_o_indptr: option_tensor_map_from_var_map(&self.paged_kv_o_indptr),
            paged_kv_chunk_size: option_tensor_map_from_var_map(&self.paged_kv_chunk_size),
            paged_kv_block_valid_mask: option_tensor_map_from_var_map(
                &self.paged_kv_block_valid_mask,
            ),
            block_table_signature: self.block_table_signature.clone(),
            full_paged_kv_q_indptr: metadata.full_paged_kv_q_indptr.clone(),
            full_paged_kv_qo_tile_indices: metadata.full_paged_kv_qo_tile_indices.clone(),
            full_paged_kv_request_indices: option_tensor_map_from_var_map(
                &self.full_paged_kv_request_indices,
            ),
            full_paged_kv_tile_indices: option_tensor_map_from_var_map(
                &self.full_paged_kv_tile_indices,
            ),
            full_paged_kv_o_indptr: option_tensor_map_from_var_map(&self.full_paged_kv_o_indptr),
            full_paged_kv_chunk_size: option_tensor_map_from_var_map(
                &self.full_paged_kv_chunk_size,
            ),
            full_paged_kv_block_valid_mask: option_tensor_map_from_var_map(
                &self.full_paged_kv_block_valid_mask,
            ),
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
            qsa_decode_graph: None,
        }
    }
}

/// Whether Metal decode graphs are enabled. Gated on `METAL_GRAPHS` / `GRAPHS`
/// (default on), mirroring `cuda_decode_graphs_enabled`.
pub(crate) fn metal_decode_graphs_enabled() -> bool {
    crate::perf_flags::metal_graphs_enabled()
}

/// Execute a Metal decode-graph forward step inside an RAII [`hanzo_ml::MetalGraphBatchGuard`]
/// scope (`MetalDevice::with_graph_batch`), coalescing all dispatches of a single decode step
/// into one `MTLCommandBuffer` (4096-dispatch budget) and committing once cleanly on scope exit.
/// On error or panic the guard drops automatically and restores normal per-buffer batching.
pub(crate) fn run_in_metal_graph_batch<T>(
    device: &Device,
    f: impl FnOnce() -> hanzo_ml::Result<T>,
) -> hanzo_ml::Result<T> {
    match device {
        Device::Metal(metal_dev) => metal_dev.with_graph_batch(f),
        _ => f(),
    }
}

pub(crate) fn parse_zen6_metal_graphs_flag(raw: Option<&str>) -> bool {
    match raw {
        Some(v) => !matches!(
            v.trim(),
            "0" | "false" | "FALSE" | "no" | "NO" | "off" | "OFF"
        ),
        None => true,
    }
}

/// Gate for `Zen6` / Zen 7 / Zen 7 Mini Metal decode graphs (both safetensors and GGUF).
/// Default-on; set `ENGINE_ZEN6_METAL_GRAPHS=0` (or `HANZO_ZEN6_METAL_GRAPHS=0` /
/// `METAL_GRAPHS=0` / `GRAPHS=0`) to force eager decode.
pub(crate) fn zen6_metal_decode_graphs_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = crate::engine_env_var("ENGINE_ZEN6_METAL_GRAPHS", "HANZO_ZEN6_METAL_GRAPHS").ok();
        parse_zen6_metal_graphs_flag(raw.as_deref())
    })
}

fn device_location_sort_key(location: &DeviceLocation) -> (u8, usize) {
    match location {
        DeviceLocation::Cpu => (0, 0),
        DeviceLocation::Cuda { gpu_id } => (1, *gpu_id),
        DeviceLocation::Metal { gpu_id } => (2, *gpu_id),
    }
}

fn push_graph_tensor_keys(
    name: &'static str,
    map: Option<&HashMap<DeviceLocation, Tensor>>,
    keys: &mut Vec<MetalGraphTensorKey>,
) {
    if let Some(map) = map {
        keys.extend(map.iter().map(|(location, tensor)| MetalGraphTensorKey {
            name,
            location: *location,
            shape: tensor.dims().to_vec(),
            dtype: tensor.dtype(),
        }));
    }
}

fn bucket_context_len(
    map: Option<&HashMap<DeviceLocation, Tensor>>,
    block_size: usize,
) -> Option<usize> {
    map.and_then(|map| map.values().next())
        .and_then(|tensor| tensor.dims().last().copied())
        .map(|blocks| blocks * block_size)
}

fn bucket_context_len_from_vars(
    map: &Option<MetalGraphVarMap>,
    block_size: usize,
) -> Option<usize> {
    map.as_ref()
        .and_then(|map| map.values().next())
        .and_then(|var| var.as_tensor().dims().last().copied())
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
) -> hanzo_ml::Result<MetalGraphVarMap> {
    map.iter()
        .map(|(location, tensor)| Ok((*location, Var::from_tensor(tensor)?)))
        .collect()
}

fn option_var_map_from_tensor_map(
    map: Option<&HashMap<DeviceLocation, Tensor>>,
) -> hanzo_ml::Result<Option<MetalGraphVarMap>> {
    map.map(var_map_from_tensor_map).transpose()
}

fn tensor_map_from_var_map(map: &MetalGraphVarMap) -> HashMap<DeviceLocation, Tensor> {
    map.iter()
        .map(|(location, var)| (*location, var.as_detached_tensor()))
        .collect()
}

fn option_tensor_map_from_var_map(
    map: &Option<MetalGraphVarMap>,
) -> Option<HashMap<DeviceLocation, Tensor>> {
    map.as_ref().map(tensor_map_from_var_map)
}

fn copy_var_map(
    dst: &MetalGraphVarMap,
    src: &HashMap<DeviceLocation, Tensor>,
    name: &str,
) -> hanzo_ml::Result<()> {
    if dst.len() != src.len() {
        hanzo_ml::bail!("{name} device count changed during Metal decode-graph replay");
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
    dst: &Option<MetalGraphVarMap>,
    src: Option<&HashMap<DeviceLocation, Tensor>>,
    name: &str,
) -> hanzo_ml::Result<()> {
    match (dst, src) {
        (Some(dst), Some(src)) => copy_var_map(dst, src, name),
        (None, None) => Ok(()),
        _ => hanzo_ml::bail!("{name} changed optional state during Metal decode-graph replay"),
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
) -> hanzo_ml::Result<MetalGraphVarMap> {
    slot_mappings
        .iter()
        .map(|(location, tensor)| {
            let positions = rope_positions_tensor(seqlen_offsets, tensor.device())?;
            Ok((*location, Var::from_tensor(&positions)?))
        })
        .collect()
}

fn copy_rope_positions(dst: &MetalGraphVarMap, seqlen_offsets: &[usize]) -> hanzo_ml::Result<()> {
    for dst in dst.values() {
        let positions = rope_positions_tensor(seqlen_offsets, dst.device())?;
        dst.set(&positions)?;
    }
    Ok(())
}

fn recurrent_indices_var_map(
    slot_mappings: &HashMap<DeviceLocation, Tensor>,
    indices: &Tensor,
) -> hanzo_ml::Result<MetalGraphVarMap> {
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

fn copy_recurrent_indices(dst: &MetalGraphVarMap, indices: &Tensor) -> hanzo_ml::Result<()> {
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

#[cfg(test)]
mod tests {
    use hanzo_ml::{Device, Tensor};

    use super::{
        parse_zen6_metal_graphs_flag, run_in_metal_graph_batch, zen6_metal_decode_graphs_enabled,
    };

    #[test]
    fn zen6_metal_decode_graphs_flag_default_on_and_opt_out() {
        assert!(parse_zen6_metal_graphs_flag(None));
        assert!(parse_zen6_metal_graphs_flag(Some("1")));
        assert!(parse_zen6_metal_graphs_flag(Some("true")));
        assert!(parse_zen6_metal_graphs_flag(Some("on")));
        assert!(!parse_zen6_metal_graphs_flag(Some("0")));
        assert!(!parse_zen6_metal_graphs_flag(Some("false")));
        assert!(!parse_zen6_metal_graphs_flag(Some("FALSE")));
        assert!(!parse_zen6_metal_graphs_flag(Some("no")));
        assert!(!parse_zen6_metal_graphs_flag(Some("NO")));
        assert!(!parse_zen6_metal_graphs_flag(Some("off")));
        assert!(!parse_zen6_metal_graphs_flag(Some("OFF")));
        // Default runtime gate is enabled unless explicitly disabled in env.
        if std::env::var("ENGINE_ZEN6_METAL_GRAPHS").is_err()
            && std::env::var("HANZO_ZEN6_METAL_GRAPHS").is_err()
        {
            assert!(zen6_metal_decode_graphs_enabled());
        }
    }

    #[test]
    fn metal_graph_batch_scope_coalesces_dispatches_and_restores_on_error() -> hanzo_ml::Result<()>
    {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let Device::Metal(metal_dev) = &dev else {
            unreachable!();
        };
        assert!(!metal_dev.is_graph_batch_active());

        let base = Tensor::ones((16,), hanzo_ml::DType::F32, &dev)?;
        dev.synchronize()?;
        let (dispatches_before, commits_before) = metal_dev.counts();

        // Issue >50 dispatches inside run_in_metal_graph_batch; all must coalesce into 1 CB commit.
        let out = run_in_metal_graph_batch(&dev, || {
            assert!(metal_dev.is_graph_batch_active());
            let mut acc = base.clone();
            for _ in 0..80 {
                acc = (&acc + &base)?;
            }
            Ok(acc)
        })?;
        assert!(!metal_dev.is_graph_batch_active());
        let (dispatches_after, commits_after) = metal_dev.counts();
        assert!(
            dispatches_after - dispatches_before >= 80,
            "expected >= 80 dispatches, got {}",
            dispatches_after - dispatches_before
        );
        assert_eq!(
            commits_after - commits_before,
            1,
            "expected 1 coalesced MTLCommandBuffer commit for 80 dispatches"
        );
        let vals = out.to_vec1::<f32>()?;
        assert!((vals[0] - 81.0).abs() < 1e-4);

        // Early error must still drop MetalGraphBatchGuard and restore normal batching.
        let err = run_in_metal_graph_batch::<()>(&dev, || {
            assert!(metal_dev.is_graph_batch_active());
            hanzo_ml::bail!("simulated batch error")
        });
        assert!(err.is_err());
        assert!(!metal_dev.is_graph_batch_active());
        Ok(())
    }
}
