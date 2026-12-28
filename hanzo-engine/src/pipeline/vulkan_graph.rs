//! Vulkan decode command-graph capture + replay for PagedAttention pipelines (`NormalPipeline`,
//! `GGUFPipeline`, `MultimodalPipeline`) over `hanzo_ml::VkGraph`.
//!
//! Enforces [`NativeGraphContract::for_kind(NativeGraphKind::VulkanCommandGraph)`]: reusable
//! primary `VkCommandBuffer` (`BATCH_CAP = 4096`), graph-lifetime pool reservation
//! (`forbids_auto_free_on_launch = true`), pinned const SSBOs, device-SSBO advancing step
//! metadata (`seq_k`, `context_lens`, `rope_positions`, hybrid recurrent slot & pool generation
//! eviction), zero synchronous H2D/D2H inside capture, and fail-closed eager fallback.

#![cfg_attr(not(feature = "vulkan"), allow(dead_code))]

use std::collections::HashMap;
use std::fmt;

use hanzo_kernel::graph_contract::{
    GraphCaptureAudit, GraphNodeSpec, GraphViolation, NativeGraphContract, NativeGraphKind,
    NATIVE_GRAPH_MAX_DISPATCHES_PER_BUFFER,
};
use hanzo_ml::{DType, Device, DeviceLocation, Tensor, Var};

use crate::paged_attention::PagedCacheType;
use crate::pipeline::text_models_inputs_processor::PagedAttentionInputMetadata;

pub(crate) const VULKAN_DECODE_GRAPH_CACHE_CAPACITY: usize = 32;
pub(crate) const VULKAN_DECODE_GRAPH_MAX_RETIRED: usize = 2;
pub(crate) const VULKAN_DECODE_GRAPH_MAX_HEAD_DIM: usize = 256;
pub(crate) const VULKAN_GRAPH_BATCH_CAP: usize = NATIVE_GRAPH_MAX_DISPATCHES_PER_BUFFER;

pub(crate) const fn vulkan_graph_contract() -> NativeGraphContract {
    NativeGraphContract::for_kind(NativeGraphKind::VulkanCommandGraph)
}

pub(crate) fn validate_vulkan_dispatch_budget(n_dispatches: usize) -> Result<(), GraphViolation> {
    let max_dispatches = vulkan_graph_contract().max_dispatches_per_buffer;
    if n_dispatches > max_dispatches {
        return Err(GraphViolation::DispatchBudgetExceeded {
            kind: NativeGraphKind::VulkanCommandGraph,
            total_dispatches: n_dispatches,
            max_dispatches,
        });
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct VulkanCapturePreconditions {
    pub(crate) device_ssbo_step_meta: bool,
    pub(crate) pool_reservation_active: bool,
    pub(crate) const_ssbo_pinned: bool,
    pub(crate) forbids_sync_transfers: bool,
    pub(crate) coalesced_single_cb: bool,
    pub(crate) cache_type: PagedCacheType,
    pub(crate) k_head_dim: usize,
    pub(crate) v_head_dim: usize,
    pub(crate) distinct_devices: usize,
}

impl VulkanCapturePreconditions {
    pub(crate) fn standard(cache_type: PagedCacheType, head_dim: usize) -> Self {
        Self {
            device_ssbo_step_meta: true,
            pool_reservation_active: true,
            const_ssbo_pinned: true,
            forbids_sync_transfers: true,
            coalesced_single_cb: true,
            cache_type,
            k_head_dim: head_dim,
            v_head_dim: head_dim,
            distinct_devices: 1,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum VulkanCaptureAuditError {
    UnsupportedCacheOrHeadDim(String),
    ZeroDispatches,
    ContractViolations(Vec<GraphViolation>),
}

impl fmt::Display for VulkanCaptureAuditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedCacheOrHeadDim(msg) => f.write_str(msg),
            Self::ZeroDispatches => f.write_str("Vulkan VkGraph plan has zero dispatches"),
            Self::ContractViolations(vs) => write!(f, "Vulkan VkGraph violations: {vs:?}"),
        }
    }
}

pub(crate) fn audit_vulkan_capture_plan(
    pre: &VulkanCapturePreconditions,
    nodes: &[GraphNodeSpec],
) -> Result<GraphCaptureAudit, VulkanCaptureAuditError> {
    if !is_vulkan_decode_graph_cache_supported(pre.cache_type)
        || pre.k_head_dim > VULKAN_DECODE_GRAPH_MAX_HEAD_DIM
        || pre.v_head_dim > VULKAN_DECODE_GRAPH_MAX_HEAD_DIM
    {
        return Err(VulkanCaptureAuditError::UnsupportedCacheOrHeadDim(format!(
            "unsupported Vulkan KV {:?} / head_dim ({}/{})",
            pre.cache_type, pre.k_head_dim, pre.v_head_dim
        )));
    }
    let mut audit = GraphCaptureAudit::new(vulkan_graph_contract());
    audit.record_node(
        &GraphNodeSpec::clean("vk:preconditions")
            .with_host_baked_dynamic_scalar(!pre.device_ssbo_step_meta)
            .with_unpinned_scratch(!pre.pool_reservation_active)
            .with_unpinned_const_meta(!pre.const_ssbo_pinned)
            .with_sync_htod(!pre.forbids_sync_transfers)
            .with_mid_graph_flush(!pre.coalesced_single_cb)
            .with_dispatch_count(0),
    );
    for node in nodes {
        audit.record_node(node);
    }
    audit.finalize(pre.distinct_devices);
    if !audit.violations.is_empty() {
        return Err(VulkanCaptureAuditError::ContractViolations(
            audit.violations,
        ));
    }
    if audit.total_dispatches == 0 {
        return Err(VulkanCaptureAuditError::ZeroDispatches);
    }
    Ok(audit)
}

#[inline]
pub(crate) fn vulkan_decode_graphs_enabled() -> bool {
    #[cfg(feature = "vulkan")]
    return crate::perf_flags::vulkan_graphs_enabled();
    #[cfg(not(feature = "vulkan"))]
    false
}

pub(crate) fn parse_zen6_vulkan_graphs_flag(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim),
        Some("0" | "false" | "FALSE" | "no" | "NO" | "off" | "OFF")
    )
}

pub(crate) fn zen6_vulkan_decode_graphs_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = crate::engine_env_var("ENGINE_ZEN6_VULKAN_GRAPHS", "HANZO_ZEN6_VULKAN_GRAPHS")
            .or_else(|_| crate::engine_env_var("ENGINE_ZEN6_VK_GRAPHS", "HANZO_ZEN6_VK_GRAPHS"))
            .ok();
        parse_zen6_vulkan_graphs_flag(raw.as_deref())
    })
}

#[inline]
pub(crate) const fn is_vulkan_decode_graph_cache_supported(cache_type: PagedCacheType) -> bool {
    matches!(cache_type, PagedCacheType::Auto | PagedCacheType::Int8)
}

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
    kv_generation: u64,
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct VulkanDecodeGraphStats {
    pub(crate) captures: u64,
    pub(crate) replays: u64,
    pub(crate) evictions: u64,
    pub(crate) eager_steps: u64,
    pub(crate) disabled: bool,
    pub(crate) cached_entries: usize,
}

/// `graph` MUST precede bound tensors so `VkGraph::drop` waits for device idle BEFORE buffers
/// return to the caching pool.
pub(crate) struct VulkanDecodeGraphEntry {
    pub(crate) key: VulkanDecodeGraphKey,
    #[cfg(feature = "vulkan")]
    pub(crate) graph: hanzo_ml::VkGraph,
    pub(crate) input_ids: Var,
    pub(crate) metadata_buffers: VulkanDecodeGraphMetadataBuffers,
    pub(crate) _metadata: PagedAttentionInputMetadata,
    pub(crate) logits: Tensor,
}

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
    pub(crate) fn reserved_graph_count(&self) -> usize {
        self.entries.len() + self.retired.len()
    }
    pub(crate) fn retain_generation(&mut self, pool_gen: u64, pers_gen: u64) -> usize {
        let mut evicted_count = 0usize;
        for entry in std::mem::take(&mut self.entries) {
            if entry.key.is_stale_for_generation(pool_gen, pers_gen) {
                self.park_retired(entry);
                self.evictions += 1;
                evicted_count += 1;
            } else {
                self.entries.push(entry);
            }
        }
        evicted_count
    }
    pub(crate) fn disable(&mut self) {
        self.disabled = true;
        self.entries.clear();
        self.retired.clear();
    }
    pub(crate) fn clear(&mut self) -> VulkanDecodeGraphStats {
        let stats = self.stats();
        self.entries.clear();
        self.retired.clear();
        stats
    }
    fn park_retired(&mut self, entry: VulkanDecodeGraphEntry) {
        self.retired.push(entry);
        if self.retired.len() > VULKAN_DECODE_GRAPH_MAX_RETIRED {
            self.retired.remove(0);
        }
    }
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
        for (name, map) in [
            ("slot_mappings", Some(&metadata.slot_mappings)),
            ("block_tables", metadata.block_tables.as_ref()),
            ("context_lens", metadata.context_lens.as_ref()),
            ("full_block_tables", metadata.full_block_tables.as_ref()),
            ("full_context_lens", metadata.full_context_lens.as_ref()),
            ("rope_positions", metadata.rope_positions.as_ref()),
        ] {
            if let Some(map) = map {
                for (location, t) in map {
                    tensors.push(VulkanGraphTensorKey {
                        name,
                        location: *location,
                        shape: t.dims().to_vec(),
                        dtype: t.dtype(),
                    });
                }
            }
        }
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

    pub(crate) fn with_recurrent_slot(mut self, slot: Option<usize>) -> Self {
        self.recurrent_slot = slot;
        self
    }
    pub(crate) fn with_recurrent_pool_gen(mut self, gen: u64) -> Self {
        self.recurrent_pool_gen = gen;
        self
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
    pub(crate) fn recurrent_pool_gen(&self) -> u64 {
        self.recurrent_pool_gen
    }
    pub(crate) fn personalization_gen(&self) -> u64 {
        self.personalization_gen
    }
    pub(crate) fn input_shape(&self) -> &[usize] {
        &self.input_shape
    }
    pub(crate) fn max_context_len(&self) -> Option<usize> {
        self.max_context_len
    }
    pub(crate) fn is_stale_for_generation(&self, pool_gen: u64, pers_gen: u64) -> bool {
        self.recurrent_pool_gen != pool_gen || self.personalization_gen != pers_gen
    }
    pub(crate) fn validate_device_locality(&self) -> Result<(), GraphViolation> {
        let mut distinct = vec![self.device];
        for t in &self.tensors {
            if !distinct.contains(&t.location) {
                distinct.push(t.location);
            }
        }
        if distinct.len() > 1 {
            return Err(GraphViolation::MultiDeviceCaptureUnsupported {
                kind: NativeGraphKind::VulkanCommandGraph,
                distinct_devices: distinct.len(),
            });
        }
        Ok(())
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
        let sm = &metadata.slot_mappings;
        let rope_cpu = rope_positions_tensor(seqlen_offsets)?;
        let opt_vars = |m: Option<&HashMap<DeviceLocation, Tensor>>| {
            m.map(var_map_from_tensor_map).transpose()
        };
        let buffers = Self {
            slot_mappings: var_map_from_tensor_map(sm)?,
            block_tables: opt_vars(metadata.block_tables.as_ref())?,
            context_lens: opt_vars(metadata.context_lens.as_ref())?,
            full_block_tables: opt_vars(metadata.full_block_tables.as_ref())?,
            full_context_lens: opt_vars(metadata.full_context_lens.as_ref())?,
            rope_positions: mk_tensor_map(sm, &rope_cpu)?,
            recurrent_state_indices: recurrent_state_indices
                .map(|idx| mk_tensor_map(sm, idx))
                .transpose()?,
            block_table_signature: metadata.block_table_signature.clone(),
            full_block_table_signature: metadata.full_block_table_signature.clone(),
        };
        let rebound = buffers.metadata_from(metadata, block_size);
        Ok((buffers, rebound))
    }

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
        copy_var_map(
            &self.slot_mappings,
            &metadata.slot_mappings,
            "slot_mappings",
        )?;
        copy_opt_var_map(
            &self.context_lens,
            metadata.context_lens.as_ref(),
            "context_lens",
        )?;
        copy_opt_var_map(
            &self.full_context_lens,
            metadata.full_context_lens.as_ref(),
            "full_context_lens",
        )?;
        for (dst, sig, src, nsig, name) in [
            (
                &self.block_tables,
                &mut self.block_table_signature,
                metadata.block_tables.as_ref(),
                &metadata.block_table_signature,
                "block_tables",
            ),
            (
                &self.full_block_tables,
                &mut self.full_block_table_signature,
                metadata.full_block_tables.as_ref(),
                &metadata.full_block_table_signature,
                "full_block_tables",
            ),
        ] {
            if sig_changed(sig, nsig) {
                copy_opt_var_map(dst, src, name)?;
                *sig = nsig.clone();
            }
        }
        copy_broadcast_var_map(
            &self.rope_positions,
            &rope_positions_tensor(seqlen_offsets)?,
        )?;
        match (&self.recurrent_state_indices, recurrent_state_indices) {
            (Some(dst), Some(src)) => copy_broadcast_var_map(dst, src)?,
            (None, None) => {}
            _ => hanzo_ml::bail!("recurrent_state_indices changed optional state during replay"),
        }
        Ok(())
    }

    pub(crate) fn metadata_from(
        &self,
        template: &PagedAttentionInputMetadata,
        block_size: usize,
    ) -> PagedAttentionInputMetadata {
        let bt = self.block_tables.as_ref().map(detached_tensor_map);
        let fbt = self.full_block_tables.as_ref().map(detached_tensor_map);
        let mut r = template.clone();
        r.slot_mappings = detached_tensor_map(&self.slot_mappings);
        r.max_context_len =
            bucket_context_len(bt.as_ref(), block_size).or(template.max_context_len);
        r.full_max_context_len =
            bucket_context_len(fbt.as_ref(), block_size).or(template.full_max_context_len);
        r.block_tables = bt;
        r.context_lens = self.context_lens.as_ref().map(detached_tensor_map);
        r.full_block_tables = fbt;
        r.full_context_lens = self.full_context_lens.as_ref().map(detached_tensor_map);
        r.rope_positions = Some(detached_tensor_map(&self.rope_positions));
        r.recurrent_state_indices = self
            .recurrent_state_indices
            .as_ref()
            .map(detached_tensor_map);
        r.block_table_signature = self.block_table_signature.clone();
        r.full_block_table_signature = self.full_block_table_signature.clone();
        r
    }
}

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
    let n_dispatch = graph.n_dispatch() as usize;
    if n_dispatch == 0 {
        hanzo_ml::bail!("vulkan decode graph capture recorded zero dispatches");
    }
    if let Err(violation) = validate_vulkan_dispatch_budget(n_dispatch) {
        hanzo_ml::bail!("{violation}");
    }
    Ok((graph, logits))
}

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
    if key.validate_device_locality().is_err() {
        return Ok(None);
    }
    if let Some(mut entry) = state.take_matching(&key) {
        entry.input_ids.set(input_ids)?;
        entry.metadata_buffers.copy_from(metadata, seqlen_offsets)?;
        input_ids.device().synchronize()?;
        entry.graph.replay()?;
        let logits = entry.logits.clone();
        state.finish_replay(entry);
        crate::models::zen7_telemetry::record_decode_graph_replay(false);
        return Ok(Some(logits));
    }
    let warmup_logits = run_forward(input_ids, metadata)?;
    input_ids.device().synchronize()?;
    state.retired.clear();

    let graph_input_ids_var = Var::from_tensor(input_ids)?;
    let (metadata_buffers, bound_metadata) =
        VulkanDecodeGraphMetadataBuffers::new(metadata, seqlen_offsets, block_size)?;
    let graph_input_ids = graph_input_ids_var.as_detached_tensor();
    input_ids.device().synchronize()?;

    #[cfg(feature = "vulkan")]
    match capture_vulkan_decode_graph(input_ids.device(), || {
        run_forward(&graph_input_ids, &bound_metadata)
    }) {
        Ok((graph, logits)) => {
            tracing::info!(
                "vulkan decode graph: captured {} dispatches",
                graph.n_dispatch()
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
            tracing::warn!("Vulkan decode graph capture failed; falling back to eager: {err}");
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

fn bucket_context_len(
    block_tables: Option<&HashMap<DeviceLocation, Tensor>>,
    block_size: usize,
) -> Option<usize> {
    block_tables
        .and_then(|m| m.values().filter_map(|t| t.dims().get(1).copied()).max())
        .map(|b| b * block_size)
}

fn var_map_from_tensor_map(
    m: &HashMap<DeviceLocation, Tensor>,
) -> hanzo_ml::Result<VulkanGraphVarMap> {
    m.iter()
        .map(|(loc, t)| Ok((*loc, Var::from_tensor(t)?)))
        .collect()
}

fn detached_tensor_map(m: &VulkanGraphVarMap) -> HashMap<DeviceLocation, Tensor> {
    m.iter()
        .map(|(loc, v)| (*loc, v.as_detached_tensor()))
        .collect()
}

fn rope_positions_tensor(offsets: &[usize]) -> hanzo_ml::Result<Tensor> {
    let pos: Result<Vec<u32>, _> = offsets.iter().map(|&o| u32::try_from(o)).collect();
    Tensor::from_vec(
        pos.map_err(hanzo_ml::Error::wrap)?,
        (offsets.len(),),
        &Device::Cpu,
    )
}

fn on_dev(src: &Tensor, dev: &Device) -> hanzo_ml::Result<Tensor> {
    if src.device().same_device(dev) {
        Ok(src.clone())
    } else {
        src.to_device(dev)
    }
}

fn mk_tensor_map(
    sm: &HashMap<DeviceLocation, Tensor>,
    src: &Tensor,
) -> hanzo_ml::Result<VulkanGraphVarMap> {
    sm.iter()
        .map(|(loc, t)| Ok((*loc, Var::from_tensor(&on_dev(src, t.device())?)?)))
        .collect()
}

fn copy_broadcast_var_map(dst: &VulkanGraphVarMap, src: &Tensor) -> hanzo_ml::Result<()> {
    for v in dst.values() {
        v.set(&on_dev(src, v.device())?)?;
    }
    Ok(())
}

fn copy_var_map(
    dst: &VulkanGraphVarMap,
    src: &HashMap<DeviceLocation, Tensor>,
    name: &str,
) -> hanzo_ml::Result<()> {
    if dst.len() != src.len() {
        hanzo_ml::bail!("{name} device count changed during Vulkan replay");
    }
    for (loc, v) in dst {
        let t = src
            .get(loc)
            .ok_or_else(|| hanzo_ml::Error::msg(format!("{name} missing {loc:?}")))?;
        v.set(t)?;
    }
    Ok(())
}

fn copy_opt_var_map(
    dst: &Option<VulkanGraphVarMap>,
    src: Option<&HashMap<DeviceLocation, Tensor>>,
    name: &str,
) -> hanzo_ml::Result<()> {
    match (dst, src) {
        (Some(d), Some(s)) => copy_var_map(d, s, name),
        (None, None) => Ok(()),
        _ => hanzo_ml::bail!("{name} changed optional state during Vulkan replay"),
    }
}

fn sig_changed(prev: &Option<Vec<u64>>, next: &Option<Vec<u64>>) -> bool {
    !matches!((prev, next), (Some(p), Some(n)) if p == n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use PagedCacheType as P;

    fn mk_meta(
        slot: i64,
        ctx: u32,
        fctx: u32,
        blk: &[u32],
        fblk: &[u32],
        sigs: (u64, u64),
    ) -> hanzo_ml::Result<PagedAttentionInputMetadata> {
        let (dev, loc) = (&Device::Cpu, Device::Cpu.location());
        let mut m = PagedAttentionInputMetadata::dummy(dev)?;
        let map = |t: Tensor| Some(HashMap::from([(loc, t)]));
        m.slot_mappings = HashMap::from([(loc, Tensor::from_vec(vec![slot], (1, 1), dev)?)]);
        m.block_tables = map(Tensor::from_vec(blk.to_vec(), (1, blk.len()), dev)?);
        m.context_lens = map(Tensor::from_vec(vec![ctx], (1,), dev)?);
        m.full_block_tables = map(Tensor::from_vec(fblk.to_vec(), (1, fblk.len()), dev)?);
        m.full_context_lens = map(Tensor::from_vec(vec![fctx], (1,), dev)?);
        m.rope_positions = map(Tensor::from_vec(vec![ctx.saturating_sub(1)], (1,), dev)?);
        m.max_context_len = Some(ctx as usize);
        m.full_max_context_len = Some(fctx as usize);
        m.is_first_prompt_chunk = false;
        m.block_table_signature = Some(vec![sigs.0]);
        m.full_block_table_signature = Some(vec![sigs.1]);
        Ok(m)
    }

    fn u32s(m: &Option<HashMap<DeviceLocation, Tensor>>, loc: &DeviceLocation) -> Vec<u32> {
        m.as_ref().unwrap()[loc]
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap()
    }

    #[test]
    fn key_invariance_bucket_growth_and_metadata_refresh() -> hanzo_ml::Result<()> {
        let loc = Device::Cpu.location();
        let inp = Tensor::from_vec(vec![42u32], (1, 1), &Device::Cpu)?;
        let m1 = mk_meta(5, 6, 10, &[1, 0, 0, 0], &[1, 2, 0, 0], (11, 22))?;
        let m2 = mk_meta(6, 7, 11, &[99, 0, 0, 0], &[1, 2, 0, 0], (11, 22))?;
        let b8 = [1, 2, 3, 4, 5, 0, 0, 0];
        let mg = mk_meta(65, 66, 66, &b8, &b8, (2, 2))?;
        let (k1, k2, kg) = (
            VulkanDecodeGraphKey::new(&inp, &m1, 16)?,
            VulkanDecodeGraphKey::new(&inp, &m2, 16)?,
            VulkanDecodeGraphKey::new(&inp, &mg, 16)?,
        );
        assert!(k1 == k2 && k1 != kg && k1.validate_device_locality().is_ok());
        assert_eq!(
            (k1.max_context_len(), kg.max_context_len()),
            (Some(64), Some(128))
        );

        let (mut bufs, r) = VulkanDecodeGraphMetadataBuffers::new(&m1, &[5], 16)?;
        assert_eq!(
            (r.max_context_len, r.full_max_context_len),
            (Some(64), Some(64))
        );
        bufs.copy_from(&m2, &[6])?;
        assert_eq!(r.slot_mappings[&loc].flatten_all()?.to_vec1::<i64>()?, [6]);
        assert_eq!(
            (
                u32s(&r.context_lens, &loc),
                u32s(&r.full_context_lens, &loc)
            ),
            (vec![7], vec![11])
        );
        assert_eq!(
            (u32s(&r.rope_positions, &loc), u32s(&r.block_tables, &loc)),
            (vec![6], vec![1, 0, 0, 0])
        );

        let m3 = mk_meta(16, 17, 17, &[1, 3, 0, 0], &[1, 2, 3, 0], (12, 23))?;
        bufs.copy_from(&m3, &[16])?;
        assert_eq!(
            (
                u32s(&r.block_tables, &loc),
                u32s(&r.full_block_tables, &loc)
            ),
            (vec![1, 3, 0, 0], vec![1, 2, 3, 0])
        );
        let mut bad = m3;
        bad.full_context_lens = None;
        assert!(bufs.copy_from(&bad, &[17]).is_err());
        Ok(())
    }

    #[test]
    fn vulkan_contract_audit_batch_cap_and_fail_closed_probes() {
        let c = vulkan_graph_contract();
        assert!(
            c.kind == NativeGraphKind::VulkanCommandGraph
                && c.requires_device_indirect_step_meta
                && c.forbids_sync_htod_in_capture
        );
        assert!(
            c.forbids_auto_free_on_launch
                && c.requires_const_pinning
                && c.coalesces_single_command_buffer
        );
        assert_eq!(c.max_dispatches_per_buffer, VULKAN_GRAPH_BATCH_CAP);
        assert!(validate_vulkan_dispatch_budget(VULKAN_GRAPH_BATCH_CAP).is_ok());
        assert!(validate_vulkan_dispatch_budget(VULKAN_GRAPH_BATCH_CAP + 1).is_err());

        let pre = VulkanCapturePreconditions::standard(P::Int8, 128);
        let clean = [
            GraphNodeSpec::clean("vk_paged_attn_q8").with_dispatch_count(2),
            GraphNodeSpec::clean("vk_gdn_step"),
        ];
        assert_eq!(
            audit_vulkan_capture_plan(&pre, &clean)
                .unwrap()
                .total_dispatches,
            3
        );
        for p in [
            VulkanCapturePreconditions::standard(P::Q4, 128),
            VulkanCapturePreconditions::standard(P::Auto, 320),
        ] {
            assert!(matches!(
                audit_vulkan_capture_plan(&p, &clean),
                Err(VulkanCaptureAuditError::UnsupportedCacheOrHeadDim(_))
            ));
        }
        let (mut p1, mut p2, mut p3) = (pre.clone(), pre.clone(), pre.clone());
        p1.pool_reservation_active = false;
        p2.const_ssbo_pinned = false;
        p3.distinct_devices = 2;
        for p in [p1, p2, p3] {
            assert!(audit_vulkan_capture_plan(&p, &clean).is_err());
        }
        assert!(audit_vulkan_capture_plan(
            &pre,
            &[GraphNodeSpec::clean("vk_huge").with_dispatch_count(VULKAN_GRAPH_BATCH_CAP + 1)]
        )
        .is_err());
    }

    #[test]
    fn state_disable_cache_guard_lru_and_hybrid_gen_eviction() -> hanzo_ml::Result<()> {
        let mut st = VulkanDecodeGraphState::default();
        st.record_eager_step();
        st.disable();
        assert!(st.is_disabled() && st.clear().cached_entries == 0);
        for (ct, ok) in [
            (P::Auto, true),
            (P::Int8, true),
            (P::F8E4M3, false),
            (P::Q4, false),
            (P::Q3, false),
        ] {
            assert_eq!(is_vulkan_decode_graph_cache_supported(ct), ok);
        }
        #[cfg(not(feature = "vulkan"))]
        {
            let (dev, cap) = (&Device::Cpu, VULKAN_DECODE_GRAPH_CACHE_CAPACITY);
            let mut st = VulkanDecodeGraphState::default();
            for i in 0..(cap + 5) {
                let (inp, blk, n) = (
                    Tensor::from_vec(vec![i as u32], (1, 1), dev)?,
                    vec![1u32; i + 1],
                    (i + 1) as u32,
                );
                let meta = mk_meta(i as i64, n, n, &blk, &blk, (i as u64, i as u64))?;
                let key = VulkanDecodeGraphKey::new(&inp, &meta, 16)?
                    .with_recurrent_slot(Some(i % 4))
                    .with_recurrent_pool_gen(if i < cap { 1 } else { 2 })
                    .with_personalization(7, 1);
                let (metadata_buffers, _metadata) =
                    VulkanDecodeGraphMetadataBuffers::new(&meta, &[i], 16)?;
                st.insert_captured(VulkanDecodeGraphEntry {
                    key,
                    input_ids: Var::from_tensor(&inp)?,
                    metadata_buffers,
                    _metadata,
                    logits: Tensor::zeros((1, 4), DType::F32, dev)?,
                });
            }
            assert_eq!(
                (
                    st.stats().evictions,
                    st.stats().cached_entries,
                    st.reserved_graph_count()
                ),
                (5, cap, cap + VULKAN_DECODE_GRAPH_MAX_RETIRED)
            );
            assert_eq!(
                (
                    st.retain_generation(2, 1),
                    st.retain_generation(2, 99),
                    st.stats().cached_entries
                ),
                (cap - 5, 5, 0)
            );
        }
        Ok(())
    }
}
