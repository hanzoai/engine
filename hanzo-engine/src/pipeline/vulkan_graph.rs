//! Vulkan decode command-graph capture + replay for PagedAttention pipelines (`NormalPipeline`,
//! `GGUFPipeline`, `MultimodalPipeline`) over `hanzo_ml::VkGraph`.
//!
//! Captures the single-token paged decode forward into a reusable primary command buffer
//! (`vdev.begin_graph_capture()` .. `vdev.end_graph_capture()`), refreshes stable device `Var`
//! buffers in place between replays, syncs before `VkGraph::replay()`, and fails closed to eager
//! on any error.

#![cfg_attr(not(feature = "vulkan"), allow(dead_code))]

use std::collections::HashMap;

use hanzo_ml::{DType, Device, DeviceLocation, Tensor, Var};

use crate::paged_attention::PagedCacheType;
use crate::pipeline::text_models_inputs_processor::PagedAttentionInputMetadata;

/// Maximum number of distinct `(device, shape, bucketed_context_len)` Vulkan decode graphs cached
/// per pipeline (LRU eviction, matching `CUDA_DECODE_GRAPH_CACHE_CAPACITY` and
/// `ROCM_DECODE_GRAPH_CACHE_CAPACITY`).
#[allow(dead_code)]
pub(crate) const VULKAN_DECODE_GRAPH_CACHE_CAPACITY: usize = 32;

/// Maximum retired graphs parked awaiting deferred teardown (bounded so pinned intermediates
/// never accumulate unboundedly; drained right before the next capture or on pipeline cleanup).
#[allow(dead_code)]
pub(crate) const VULKAN_DECODE_GRAPH_MAX_RETIRED: usize = 2;

/// Maximum head dimension supported by the native Vulkan paged-attention kernels (`paged_attn`,
/// `paged_attn_q8`, and DSL paged FlashAttention) without falling back to a host-syncing CPU
/// gather path.
#[allow(dead_code)]
pub(crate) const VULKAN_DECODE_GRAPH_MAX_HEAD_DIM: usize = 256;

/// Whether Vulkan decode command-graphs are enabled (`VK_GRAPHS` / `GRAPHS` / `PERF`).
#[inline]
#[allow(dead_code)]
pub(crate) fn vulkan_decode_graphs_enabled() -> bool {
    #[cfg(feature = "vulkan")]
    {
        crate::perf_flags::vulkan_graphs_enabled()
    }
    #[cfg(not(feature = "vulkan"))]
    {
        false
    }
}

pub(crate) fn parse_zen6_vulkan_graphs_flag(raw: Option<&str>) -> bool {
    match raw {
        Some(v) => !matches!(
            v.trim(),
            "0" | "false" | "FALSE" | "no" | "NO" | "off" | "OFF"
        ),
        None => true,
    }
}

/// Gate for `Zen6` / Zen 7 / Zen 7 Mini Vulkan decode command graphs (both safetensors and GGUF).
/// Default-on; set `ENGINE_ZEN6_VULKAN_GRAPHS=0` (or `HANZO_ZEN6_VULKAN_GRAPHS=0` /
/// `ENGINE_ZEN6_VK_GRAPHS=0` / `VK_GRAPHS=0` / `GRAPHS=0`) to force eager decode.
#[allow(dead_code)]
pub(crate) fn zen6_vulkan_decode_graphs_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = crate::engine_env_var("ENGINE_ZEN6_VULKAN_GRAPHS", "HANZO_ZEN6_VULKAN_GRAPHS")
            .or_else(|_| crate::engine_env_var("ENGINE_ZEN6_VK_GRAPHS", "HANZO_ZEN6_VK_GRAPHS"))
            .ok();
        parse_zen6_vulkan_graphs_flag(raw.as_deref())
    })
}

/// Whether `cache_type` executes 100% on-device on Vulkan without host readbacks.
///
/// `Auto` (f32 paged KV) and `Int8` (packed u32 q8 shader) are fully GPU-resident; `Q4` and `Q3`
/// currently fall back to host `to_vec1()` packing/unpacking on Vulkan, and `F8E4M3` is not yet
/// supported on Vulkan paged attention.
#[inline]
pub(crate) const fn is_vulkan_decode_graph_cache_supported(cache_type: PagedCacheType) -> bool {
    matches!(cache_type, PagedCacheType::Auto | PagedCacheType::Int8)
}

/// Bucket identity key for a captured Vulkan paged decode graph.
///
/// Two decode steps share a captured command buffer iff they agree on device, input shape/dtype,
/// bucketed `max_context_len` / `full_max_context_len`, and the shape/dtype/location of every
/// rebindable paged-attention metadata tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct VulkanDecodeGraphKey {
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
    tensors: Vec<VulkanGraphTensorKey>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct VulkanGraphTensorKey {
    name: &'static str,
    location: DeviceLocation,
    shape: Vec<usize>,
    dtype: DType,
}

type VulkanGraphVarMap = HashMap<DeviceLocation, Var>;

/// Stable device buffers backing a captured Vulkan paged decode graph.
///
/// The recorded command buffer bakes these exact `VkBuffer` handles into its push descriptors;
/// [`Self::copy_from`] refreshes their contents in place via [`Var::set`] before each replay.
pub(crate) struct VulkanDecodeGraphMetadataBuffers {
    slot_mappings: VulkanGraphVarMap,
    block_tables: Option<VulkanGraphVarMap>,
    context_lens: Option<VulkanGraphVarMap>,
    full_block_tables: Option<VulkanGraphVarMap>,
    full_context_lens: Option<VulkanGraphVarMap>,
    rope_positions: VulkanGraphVarMap,
    recurrent_state_indices: Option<VulkanGraphVarMap>,
    block_table_signature: Option<Vec<u64>>,
    full_block_table_signature: Option<Vec<u64>>,
}

/// Summary telemetry for [`VulkanDecodeGraphState`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct VulkanDecodeGraphStats {
    pub(crate) captures: u64,
    pub(crate) replays: u64,
    pub(crate) evictions: u64,
    pub(crate) eager_steps: u64,
    pub(crate) disabled: bool,
    pub(crate) cached_entries: usize,
}

/// Cached captured Vulkan decode graph entry.
///
/// Field declaration order is load-bearing: `graph` MUST be declared before `logits`, `input_ids`,
/// `metadata_buffers`, and `_metadata` so that `VkGraph::drop` calls `device_wait_idle()` and
/// frees the recorded command buffer BEFORE any bound tensor buffers return to the pool.
#[allow(dead_code)]
pub(crate) struct VulkanDecodeGraphEntry {
    pub(crate) key: VulkanDecodeGraphKey,
    #[cfg(feature = "vulkan")]
    pub(crate) graph: hanzo_ml::VkGraph,
    pub(crate) input_ids: Var,
    pub(crate) metadata_buffers: VulkanDecodeGraphMetadataBuffers,
    pub(crate) _metadata: PagedAttentionInputMetadata,
    pub(crate) logits: Tensor,
}

/// Per-pipeline state for Vulkan paged decode command-graph capture and LRU replay.
#[derive(Default)]
pub(crate) struct VulkanDecodeGraphState {
    entries: Vec<VulkanDecodeGraphEntry>,
    retired: Vec<VulkanDecodeGraphEntry>,
    disabled: bool,
    captures: u64,
    replays: u64,
    evictions: u64,
    eager_steps: u64,
}

impl VulkanDecodeGraphState {
    #[inline]
    pub(crate) fn is_disabled(&self) -> bool {
        self.disabled
    }

    #[inline]
    pub(crate) fn record_eager_step(&mut self) {
        self.eager_steps += 1;
    }

    pub(crate) fn stats(&self) -> VulkanDecodeGraphStats {
        VulkanDecodeGraphStats {
            captures: self.captures,
            replays: self.replays,
            evictions: self.evictions,
            eager_steps: self.eager_steps,
            disabled: self.disabled,
            cached_entries: self.entries.len(),
        }
    }

    /// Fail-closed disable: drops all cached and retired graphs so eager decode continues cleanly.
    pub(crate) fn disable(&mut self) {
        self.disabled = true;
        self.entries.clear();
        self.retired.clear();
    }

    /// Clear cached and retired graphs (called during pipeline teardown) and return final stats.
    pub(crate) fn clear(&mut self) -> VulkanDecodeGraphStats {
        let stats = self.stats();
        self.entries.clear();
        self.retired.clear();
        stats
    }

    /// Park an evicted graph for deferred teardown at the next capture point so `device_wait_idle`
    /// never lands on a hot replay step.
    #[allow(dead_code)]
    fn park_retired(&mut self, entry: VulkanDecodeGraphEntry) {
        self.retired.push(entry);
        if self.retired.len() > VULKAN_DECODE_GRAPH_MAX_RETIRED {
            self.retired.remove(0);
        }
    }

    /// Insert a newly captured entry into the LRU cache, retiring the oldest entry on overflow.
    #[allow(dead_code)]
    pub(crate) fn insert_captured(&mut self, entry: VulkanDecodeGraphEntry) {
        if self.entries.len() >= VULKAN_DECODE_GRAPH_CACHE_CAPACITY {
            let evicted = self.entries.remove(0);
            self.park_retired(evicted);
            self.evictions += 1;
            crate::models::zen7_telemetry::record_decode_graph_eviction();
        }
        self.entries.push(entry);
        self.captures += 1;
    }

    #[cfg(feature = "vulkan")]
    fn take_matching(&mut self, key: &VulkanDecodeGraphKey) -> Option<VulkanDecodeGraphEntry> {
        let pos = self.entries.iter().position(|e| e.key == *key)?;
        Some(self.entries.remove(pos))
    }

    #[cfg(feature = "vulkan")]
    fn finish_replay(&mut self, entry: VulkanDecodeGraphEntry) {
        self.entries.push(entry);
        self.replays += 1;
    }
}

impl VulkanDecodeGraphKey {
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
            "rope_positions",
            metadata.rope_positions.as_ref(),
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
            tensors,
        })
    }

    pub(crate) fn with_recurrent_slot(mut self, slot: Option<usize>) -> Self {
        self.recurrent_slot = slot;
        self
    }
    pub(crate) fn with_recurrent_pool_gen(mut self, gen: u64) -> Self {
        self.recurrent_pool_gen = gen;
        self
    }
    pub(crate) fn recurrent_pool_gen(&self) -> u64 {
        self.recurrent_pool_gen
    }
    pub(crate) fn with_overlay_rev(mut self, rev: u32) -> Self {
        self.overlay_rev = rev;
        self
    }
    pub(crate) fn with_passes(mut self, passes: usize) -> Self {
        self.passes = passes;
        self
    }
    pub(crate) fn with_personalization(mut self, sig: u64, gen: u64) -> Self {
        self.personalization_sig = sig;
        self.personalization_gen = gen;
        self
    }
    pub(crate) fn personalization_gen(&self) -> u64 {
        self.personalization_gen
    }
    #[allow(dead_code)]
    pub(crate) fn input_shape(&self) -> &[usize] {
        &self.input_shape
    }
    #[allow(dead_code)]
    pub(crate) fn max_context_len(&self) -> Option<usize> {
        self.max_context_len
    }
    #[allow(dead_code)]
    pub(crate) fn full_max_context_len(&self) -> Option<usize> {
        self.full_max_context_len
    }
}

impl VulkanDecodeGraphMetadataBuffers {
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
            rope_positions,
            recurrent_state_indices,
            block_table_signature: metadata.block_table_signature.clone(),
            full_block_table_signature: metadata.full_block_table_signature.clone(),
        };
        let rebound = buffers.metadata_from(metadata, block_size);
        Ok((buffers, rebound))
    }

    /// Refresh all per-token metadata device buffers in place for the next decode step.
    ///
    /// `slot_mappings`, `context_lens`, `full_context_lens`, and `rope_positions` update every
    /// token; `block_tables` and `full_block_tables` update only when their signatures change.
    pub(crate) fn copy_from(
        &mut self,
        metadata: &PagedAttentionInputMetadata,
        seqlen_offsets: &[usize],
    ) -> hanzo_ml::Result<()> {
        self.copy_from_with_recurrent(metadata, seqlen_offsets, None)
    }

    /// Refresh all per-token metadata device buffers (plus optional batched recurrent state
    /// indices) in place for the next decode step.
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
        copy_rope_positions(&self.rope_positions, seqlen_offsets)?;
        match (&self.recurrent_state_indices, recurrent_state_indices) {
            (Some(dst), Some(src)) => copy_recurrent_indices(dst, src)?,
            (None, None) => {}
            _ => hanzo_ml::bail!(
                "recurrent_state_indices changed optional state during Vulkan decode graph replay"
            ),
        }
        Ok(())
    }

    /// Construct a `PagedAttentionInputMetadata` whose tensor maps alias our stable `Var` buffers
    /// and whose `max_context_len` / `full_max_context_len` hold the bucketed upper bounds so the
    /// captured Vulkan paged-attention push constants remain valid across all tokens in the bucket.
    fn metadata_from(
        &self,
        template: &PagedAttentionInputMetadata,
        block_size: usize,
    ) -> PagedAttentionInputMetadata {
        let block_tables = option_detached_tensor_map(self.block_tables.as_ref());
        let full_block_tables = option_detached_tensor_map(self.full_block_tables.as_ref());
        let max_context_len =
            bucket_context_len(block_tables.as_ref(), block_size).or(template.max_context_len);
        let full_max_context_len = bucket_context_len(full_block_tables.as_ref(), block_size)
            .or(template.full_max_context_len);
        let mut rebound = template.clone();
        rebound.slot_mappings = detached_tensor_map(&self.slot_mappings);
        rebound.block_tables = block_tables;
        rebound.context_lens = option_detached_tensor_map(self.context_lens.as_ref());
        rebound.max_context_len = max_context_len;
        rebound.full_block_tables = full_block_tables;
        rebound.full_context_lens = option_detached_tensor_map(self.full_context_lens.as_ref());
        rebound.full_max_context_len = full_max_context_len;
        rebound.rope_positions = Some(detached_tensor_map(&self.rope_positions));
        rebound.recurrent_state_indices =
            option_detached_tensor_map(self.recurrent_state_indices.as_ref());
        rebound.block_table_signature = self.block_table_signature.clone();
        rebound.full_block_table_signature = self.full_block_table_signature.clone();
        rebound
    }
}

/// Capture `forward` into a replayable [`hanzo_ml::VkGraph`] on a Vulkan device.
///
/// On any error mid-capture, calls `vdev.abort_graph_capture()` so the eager command submitter
/// and buffer pool return to a clean state before returning `Err`.
#[cfg(feature = "vulkan")]
pub(crate) fn capture_vulkan_decode_graph(
    device: &Device,
    forward: impl FnOnce() -> hanzo_ml::Result<Tensor>,
) -> hanzo_ml::Result<(hanzo_ml::VkGraph, Tensor)> {
    let Device::Vulkan(vdev) = device else {
        hanzo_ml::bail!("vulkan decode graph expected a Vulkan device");
    };
    let _gdn_capture_guard = crate::models::gdn::enter_graph_capture();
    vdev.begin_graph_capture()?;
    let logits = match forward() {
        Ok(logits) => logits,
        Err(err) => {
            vdev.abort_graph_capture();
            return Err(err);
        }
    };
    let graph = vdev.end_graph_capture()?;
    if graph.n_dispatch() == 0 {
        hanzo_ml::bail!("vulkan decode graph capture recorded zero dispatches");
    }
    Ok((graph, logits))
}

/// Replay a cached Vulkan paged decode graph or run an eager warmup + capture on cache miss.
///
/// Used by `NormalPipeline::try_vulkan_decode_graph_forward` as a thin delegate so `normal.rs`
/// stays minimal while all capture/replay/fail-closed logic lives here.
#[cfg(feature = "vulkan")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_vulkan_decode_graph<F>(
    state: &mut VulkanDecodeGraphState,
    input_ids: &Tensor,
    metadata: &PagedAttentionInputMetadata,
    seqlen_offsets: &[usize],
    block_size: usize,
    mut run_forward: F,
) -> hanzo_ml::Result<Option<Tensor>>
where
    F: FnMut(&Tensor, &PagedAttentionInputMetadata) -> hanzo_ml::Result<Tensor>,
{
    if state.is_disabled() {
        return Ok(None);
    }

    let key = VulkanDecodeGraphKey::new(input_ids, metadata, block_size)?;

    // Cache hit: refresh stable device buffers in place, drain eager batch copies, and replay.
    if let Some(mut entry) = state.take_matching(&key) {
        entry.input_ids.set(input_ids)?;
        entry.metadata_buffers.copy_from(metadata, seqlen_offsets)?;
        // Drain eager `Var::set` copy dispatches before the separate `VkGraph::replay()` queue
        // submit so the replay reads fresh inputs, never stale capture-time buffers.
        input_ids.device().synchronize()?;
        entry.graph.replay()?;
        let logits = entry.logits.clone();
        state.finish_replay(entry);
        crate::models::zen7_telemetry::record_decode_graph_replay(false);
        return Ok(Some(logits));
    }

    // Cache miss: run an eager warmup forward first so the caller receives exact logits even if
    // capture fails, and all pipelines/buffers are realized on-device before capture begins.
    let warmup_logits = run_forward(input_ids, metadata)?;
    input_ids.device().synchronize()?;

    // Drain graphs retired by earlier evictions here (never on a hot replay step).
    state.retired.clear();

    let graph_input_ids_var = Var::from_tensor(input_ids)?;
    let (metadata_buffers, bound_metadata) =
        VulkanDecodeGraphMetadataBuffers::new(metadata, seqlen_offsets, block_size)?;
    let graph_input_ids = graph_input_ids_var.as_detached_tensor();
    // Drain the `Var::from_tensor` staging uploads before opening the capture command buffer.
    input_ids.device().synchronize()?;

    match capture_vulkan_decode_graph(input_ids.device(), || {
        run_forward(&graph_input_ids, &bound_metadata)
    }) {
        Ok((graph, logits)) => {
            tracing::info!(
                "vulkan decode graph (normal): captured {} dispatches (shape={:?}, max_ctx={:?}, full_max_ctx={:?})",
                graph.n_dispatch(),
                key.input_shape,
                key.max_context_len,
                key.full_max_context_len,
            );
            state.insert_captured(VulkanDecodeGraphEntry {
                key,
                graph,
                input_ids: graph_input_ids_var,
                metadata_buffers,
                _metadata: bound_metadata,
                logits,
            });
            crate::models::zen7_telemetry::record_decode_graph_capture();
        }
        Err(err) => {
            tracing::warn!(
                "Vulkan decode graph capture failed; falling back to eager decode: {err}"
            );
            state.disable();
        }
    }

    Ok(Some(warmup_logits))
}

fn device_location_sort_key(location: &DeviceLocation) -> (u8, usize) {
    match location {
        DeviceLocation::Cpu => (0, 0),
        DeviceLocation::Cuda { gpu_id } => (1, *gpu_id),
        DeviceLocation::Metal { gpu_id } => (2, *gpu_id),
        #[cfg(feature = "rocm")]
        DeviceLocation::Rocm { gpu_id } => (3, *gpu_id),
        #[cfg(feature = "vulkan")]
        DeviceLocation::Vulkan { gpu_id } => (4, *gpu_id),
        #[cfg(feature = "wgpu")]
        DeviceLocation::Wgpu { gpu_id } => (5, *gpu_id),
    }
}

fn push_graph_tensor_keys(
    name: &'static str,
    map: Option<&HashMap<DeviceLocation, Tensor>>,
    keys: &mut Vec<VulkanGraphTensorKey>,
) {
    if let Some(map) = map {
        keys.extend(map.iter().map(|(location, tensor)| VulkanGraphTensorKey {
            name,
            location: *location,
            shape: tensor.dims().to_vec(),
            dtype: tensor.dtype(),
        }));
    }
}

fn bucket_context_len(
    block_tables: Option<&HashMap<DeviceLocation, Tensor>>,
    block_size: usize,
) -> Option<usize> {
    block_tables.and_then(|map| {
        map.values()
            .filter_map(|t| t.dims().get(1).copied())
            .max()
            .map(|blocks| blocks * block_size)
    })
}

fn var_map_from_tensor_map(
    map: &HashMap<DeviceLocation, Tensor>,
) -> hanzo_ml::Result<VulkanGraphVarMap> {
    let mut out = HashMap::with_capacity(map.len());
    for (location, tensor) in map {
        out.insert(*location, Var::from_tensor(tensor)?);
    }
    Ok(out)
}

fn option_var_map_from_tensor_map(
    map: Option<&HashMap<DeviceLocation, Tensor>>,
) -> hanzo_ml::Result<Option<VulkanGraphVarMap>> {
    map.map(var_map_from_tensor_map).transpose()
}

fn detached_tensor_map(map: &VulkanGraphVarMap) -> HashMap<DeviceLocation, Tensor> {
    map.iter()
        .map(|(location, var)| (*location, var.as_detached_tensor()))
        .collect()
}

fn option_detached_tensor_map(
    map: Option<&VulkanGraphVarMap>,
) -> Option<HashMap<DeviceLocation, Tensor>> {
    map.map(detached_tensor_map)
}

fn rope_positions_var_map(
    slot_mappings: &HashMap<DeviceLocation, Tensor>,
    seqlen_offsets: &[usize],
) -> hanzo_ml::Result<VulkanGraphVarMap> {
    let positions: Vec<u32> = seqlen_offsets.iter().map(|&o| o as u32).collect();
    let cpu = Tensor::from_vec(positions, (seqlen_offsets.len(),), &Device::Cpu)?;
    let mut out = HashMap::with_capacity(slot_mappings.len());
    for (location, slot_mapping) in slot_mappings {
        let on_dev = cpu.to_device(slot_mapping.device())?;
        out.insert(*location, Var::from_tensor(&on_dev)?);
    }
    Ok(out)
}

fn copy_rope_positions(dst: &VulkanGraphVarMap, seqlen_offsets: &[usize]) -> hanzo_ml::Result<()> {
    let positions: Vec<u32> = seqlen_offsets.iter().map(|&o| o as u32).collect();
    let cpu = Tensor::from_vec(positions, (seqlen_offsets.len(),), &Device::Cpu)?;
    for var in dst.values() {
        var.set(&cpu.to_device(var.device())?)?;
    }
    Ok(())
}

fn tensor_on_device(t: &Tensor, dev: &Device) -> hanzo_ml::Result<Tensor> {
    if t.device().same_device(dev) {
        Ok(t.clone())
    } else {
        t.to_device(dev)
    }
}

fn recurrent_indices_var_map(
    slot_mappings: &HashMap<DeviceLocation, Tensor>,
    indices: &Tensor,
) -> hanzo_ml::Result<VulkanGraphVarMap> {
    slot_mappings
        .iter()
        .map(|(loc, sm)| {
            Ok((
                *loc,
                Var::from_tensor(&tensor_on_device(indices, sm.device())?)?,
            ))
        })
        .collect()
}

fn copy_recurrent_indices(dst: &VulkanGraphVarMap, indices: &Tensor) -> hanzo_ml::Result<()> {
    for var in dst.values() {
        var.set(&tensor_on_device(indices, var.device())?)?;
    }
    Ok(())
}

fn copy_var_map(
    dst: &VulkanGraphVarMap,
    src: &HashMap<DeviceLocation, Tensor>,
    name: &'static str,
) -> hanzo_ml::Result<()> {
    if dst.len() != src.len() {
        hanzo_ml::bail!("{name} device count changed during Vulkan decode graph replay");
    }
    for (location, var) in dst {
        let src_tensor = src.get(location).ok_or_else(|| {
            hanzo_ml::Error::msg(format!(
                "{name} missing device {location:?} during Vulkan decode graph replay"
            ))
        })?;
        var.set(src_tensor)?;
    }
    Ok(())
}

fn copy_option_var_map(
    dst: &Option<VulkanGraphVarMap>,
    src: Option<&HashMap<DeviceLocation, Tensor>>,
    name: &'static str,
) -> hanzo_ml::Result<()> {
    match (dst, src) {
        (Some(dst), Some(src)) => copy_var_map(dst, src, name),
        (None, None) => Ok(()),
        _ => hanzo_ml::bail!("{name} changed optional state during Vulkan decode graph replay"),
    }
}

fn signature_changed(prev: &Option<Vec<u64>>, next: &Option<Vec<u64>>) -> bool {
    match (prev, next) {
        (Some(prev), Some(next)) => prev != next,
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_decode_metadata(
        slot: i64,
        ctx_len: u32,
        full_ctx_len: u32,
        blocks: &[u32],
        full_blocks: &[u32],
        sig: Option<Vec<u64>>,
        full_sig: Option<Vec<u64>>,
    ) -> hanzo_ml::Result<PagedAttentionInputMetadata> {
        let dev = &Device::Cpu;
        let loc = dev.location();
        let mut slot_mappings = HashMap::new();
        slot_mappings.insert(loc, Tensor::from_vec(vec![slot], (1, 1), dev)?);

        let mut block_tables = HashMap::new();
        block_tables.insert(
            loc,
            Tensor::from_vec(blocks.to_vec(), (1, blocks.len()), dev)?,
        );
        let mut context_lens = HashMap::new();
        context_lens.insert(loc, Tensor::from_vec(vec![ctx_len], (1,), dev)?);

        let mut full_block_tables = HashMap::new();
        full_block_tables.insert(
            loc,
            Tensor::from_vec(full_blocks.to_vec(), (1, full_blocks.len()), dev)?,
        );
        let mut full_context_lens = HashMap::new();
        full_context_lens.insert(loc, Tensor::from_vec(vec![full_ctx_len], (1,), dev)?);

        let mut rope_positions = HashMap::new();
        rope_positions.insert(
            loc,
            Tensor::from_vec(vec![ctx_len.saturating_sub(1)], (1,), dev)?,
        );

        let mut meta = PagedAttentionInputMetadata::dummy(dev)?;
        meta.slot_mappings = slot_mappings;
        meta.block_tables = Some(block_tables);
        meta.context_lens = Some(context_lens);
        meta.max_context_len = Some(ctx_len as usize);
        meta.full_block_tables = Some(full_block_tables);
        meta.full_context_lens = Some(full_context_lens);
        meta.full_max_context_len = Some(full_ctx_len as usize);
        meta.rope_positions = Some(rope_positions);
        meta.is_first_prompt_chunk = false;
        meta.block_table_signature = sig;
        meta.full_block_table_signature = full_sig;
        Ok(meta)
    }

    #[test]
    fn key_is_invariant_within_block_bucket_and_distinguishes_bucket_growth() -> hanzo_ml::Result<()>
    {
        let input = Tensor::from_vec(vec![42u32], (1, 1), &Device::Cpu)?;
        let meta_t1 = make_decode_metadata(
            10,
            11,
            11,
            &[1, 2, 0, 0],
            &[1, 2, 0, 0],
            Some(vec![1]),
            Some(vec![1]),
        )?;
        let meta_t2 = make_decode_metadata(
            11,
            12,
            12,
            &[1, 2, 0, 0],
            &[1, 2, 0, 0],
            Some(vec![1]),
            Some(vec![1]),
        )?;
        let meta_grown = make_decode_metadata(
            65,
            66,
            66,
            &[1, 2, 3, 4, 5, 0, 0, 0],
            &[1, 2, 3, 4, 5, 0, 0, 0],
            Some(vec![2]),
            Some(vec![2]),
        )?;

        let k1 = VulkanDecodeGraphKey::new(&input, &meta_t1, 16)?;
        let k2 = VulkanDecodeGraphKey::new(&input, &meta_t2, 16)?;
        let k_grown = VulkanDecodeGraphKey::new(&input, &meta_grown, 16)?;

        assert_eq!(k1, k2, "same block bucket must reuse one Vulkan graph key");
        assert_eq!(k1.max_context_len, Some(64));
        assert_eq!(k1.full_max_context_len, Some(64));
        assert_ne!(k1, k_grown, "grown block bucket must key a distinct graph");
        assert_eq!(k_grown.max_context_len, Some(128));
        Ok(())
    }

    #[test]
    fn metadata_buffers_refresh_in_place_and_honor_block_table_signatures() -> hanzo_ml::Result<()>
    {
        let loc = Device::Cpu.location();
        let meta_t1 = make_decode_metadata(
            5,
            6,
            10,
            &[1, 0, 0, 0],
            &[1, 2, 0, 0],
            Some(vec![11]),
            Some(vec![22]),
        )?;
        let (mut bufs, rebound) = VulkanDecodeGraphMetadataBuffers::new(&meta_t1, &[5], 16)?;

        // Bucketed capacity must override raw warmup lengths so captured push constants cover
        // the full bucket.
        assert_eq!(rebound.max_context_len, Some(64));
        assert_eq!(rebound.full_max_context_len, Some(64));

        // Step 2: same block-table signature, advancing slot/context/rope.
        let meta_t2 = make_decode_metadata(
            6,
            7,
            11,
            &[99, 0, 0, 0], // ignored because signature is unchanged
            &[1, 2, 0, 0],
            Some(vec![11]),
            Some(vec![22]),
        )?;
        bufs.copy_from(&meta_t2, &[6])?;

        assert_eq!(
            rebound.slot_mappings[&loc]
                .flatten_all()?
                .to_vec1::<i64>()?,
            vec![6]
        );
        assert_eq!(
            rebound.context_lens.as_ref().unwrap()[&loc].to_vec1::<u32>()?,
            vec![7]
        );
        assert_eq!(
            rebound.full_context_lens.as_ref().unwrap()[&loc].to_vec1::<u32>()?,
            vec![11]
        );
        assert_eq!(
            rebound.rope_positions.as_ref().unwrap()[&loc].to_vec1::<u32>()?,
            vec![6]
        );
        assert_eq!(
            rebound.block_tables.as_ref().unwrap()[&loc]
                .flatten_all()?
                .to_vec1::<u32>()?,
            vec![1, 0, 0, 0],
            "unchanged block-table signature should skip redundant copy"
        );

        // Step 3: signature changes -> block_tables and full_block_tables refresh in place.
        let meta_t3 = make_decode_metadata(
            16,
            17,
            17,
            &[1, 3, 0, 0],
            &[1, 2, 3, 0],
            Some(vec![12]),
            Some(vec![23]),
        )?;
        bufs.copy_from(&meta_t3, &[16])?;
        assert_eq!(
            rebound.block_tables.as_ref().unwrap()[&loc]
                .flatten_all()?
                .to_vec1::<u32>()?,
            vec![1, 3, 0, 0]
        );
        assert_eq!(
            rebound.full_block_tables.as_ref().unwrap()[&loc]
                .flatten_all()?
                .to_vec1::<u32>()?,
            vec![1, 2, 3, 0]
        );
        Ok(())
    }

    #[test]
    fn metadata_buffers_fail_closed_on_optional_presence_mismatch() -> hanzo_ml::Result<()> {
        let meta_t1 =
            make_decode_metadata(5, 6, 6, &[1, 0], &[1, 0], Some(vec![1]), Some(vec![1]))?;
        let (mut bufs, _) = VulkanDecodeGraphMetadataBuffers::new(&meta_t1, &[5], 16)?;
        let mut meta_bad =
            make_decode_metadata(6, 7, 7, &[1, 0], &[1, 0], Some(vec![1]), Some(vec![1]))?;
        meta_bad.full_context_lens = None;
        assert!(bufs.copy_from(&meta_bad, &[6]).is_err());
        Ok(())
    }

    #[test]
    fn state_disable_and_cache_type_guard_fail_closed() {
        let mut state = VulkanDecodeGraphState::default();
        assert!(!state.is_disabled());
        state.record_eager_step();
        assert_eq!(state.stats().eager_steps, 1);
        state.disable();
        assert!(state.is_disabled());
        let final_stats = state.clear();
        assert!(final_stats.disabled);
        assert_eq!(final_stats.cached_entries, 0);

        assert!(is_vulkan_decode_graph_cache_supported(PagedCacheType::Auto));
        assert!(is_vulkan_decode_graph_cache_supported(PagedCacheType::Int8));
        assert!(!is_vulkan_decode_graph_cache_supported(
            PagedCacheType::F8E4M3
        ));
        assert!(!is_vulkan_decode_graph_cache_supported(PagedCacheType::Q4));
        assert!(!is_vulkan_decode_graph_cache_supported(PagedCacheType::Q3));
        assert_eq!(VULKAN_DECODE_GRAPH_MAX_HEAD_DIM, 256);
    }

    #[cfg(not(feature = "vulkan"))]
    #[test]
    fn state_lru_eviction_and_bounded_retired_pool() -> hanzo_ml::Result<()> {
        let mut state = VulkanDecodeGraphState::default();
        let dev = &Device::Cpu;
        for i in 0..(VULKAN_DECODE_GRAPH_CACHE_CAPACITY + 5) {
            let input = Tensor::from_vec(vec![i as u32], (1, 1), dev)?;
            let blocks = vec![1u32; i + 1];
            let meta = make_decode_metadata(
                i as i64,
                (i + 1) as u32,
                (i + 1) as u32,
                &blocks,
                &blocks,
                Some(vec![i as u64]),
                Some(vec![i as u64]),
            )?;
            let key = VulkanDecodeGraphKey::new(&input, &meta, 16)?;
            let (metadata_buffers, bound) = VulkanDecodeGraphMetadataBuffers::new(&meta, &[i], 16)?;
            state.insert_captured(VulkanDecodeGraphEntry {
                key,
                input_ids: Var::from_tensor(&input)?,
                metadata_buffers,
                _metadata: bound,
                logits: Tensor::zeros((1, 4), DType::F32, dev)?,
            });
        }
        let st = state.stats();
        assert_eq!(st.captures, (VULKAN_DECODE_GRAPH_CACHE_CAPACITY + 5) as u64);
        assert_eq!(st.evictions, 5);
        assert_eq!(st.cached_entries, VULKAN_DECODE_GRAPH_CACHE_CAPACITY);
        assert_eq!(state.retired.len(), VULKAN_DECODE_GRAPH_MAX_RETIRED);
        Ok(())
    }
}
