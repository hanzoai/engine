//! ROCm HIP decode-graph state, eligibility, capture, replay, and fail-closed
//! fallback for [`crate::pipeline::MultimodalPipeline`] (VLM text-decode steps
//! where `pixel_values.is_none()`).

#[cfg(feature = "rocm")]
use std::sync::Mutex as StdMutex;

use hanzo_ml::Tensor;
#[cfg(feature = "rocm")]
use hanzo_ml::Var;
#[cfg(feature = "rocm")]
use tracing::{info, warn};

use crate::paged_attention::CacheConfig;
#[cfg(feature = "rocm")]
use crate::pipeline::text_models_inputs_processor::FlashParams;
use crate::pipeline::text_models_inputs_processor::PagedAttentionInputMetadata;
use crate::pipeline::MultimodalModel;
#[cfg(feature = "rocm")]
use crate::pipeline::{AtomicForwardStepTelemetry, GeneralMetadata, ModelForwardContext};

#[cfg(feature = "rocm")]
use super::{capture_rocm_graph, rocm_decode_graphs_enabled};
use super::{
    DefaultRocmHandle, RocmDecodeGraphKey, RocmDecodeGraphMetadataBuffers,
    FP8_KV_SCALE_WARMUP_STEPS, ROCM_DECODE_GRAPH_CACHE_CAPACITY,
};

/// One cached ROCm HIP decode graph entry for `MultimodalPipeline`.
#[cfg_attr(not(feature = "rocm"), allow(dead_code))]
pub(crate) struct MultimodalRocmDecodeGraphEntry<H = DefaultRocmHandle> {
    pub(crate) key: RocmDecodeGraphKey,
    pub(crate) graph: H,
    pub(crate) input_ids: hanzo_ml::Var,
    pub(crate) metadata_buffers: RocmDecodeGraphMetadataBuffers,
    pub(crate) _metadata: PagedAttentionInputMetadata,
    pub(crate) logits: Tensor,
}

/// Per-pipeline ROCm HIP decode graph cache and fail-closed state for
/// `MultimodalPipeline`.
pub(crate) struct MultimodalRocmDecodeGraphState<H = DefaultRocmHandle> {
    pub(crate) entries: Vec<MultimodalRocmDecodeGraphEntry<H>>,
    pub(crate) disabled: bool,
    pub(crate) captures: u64,
    #[cfg_attr(not(feature = "rocm"), allow(dead_code))]
    pub(crate) replays: u64,
    pub(crate) evictions: u64,
    pub(crate) eager_steps: u64,
}

impl<H> Default for MultimodalRocmDecodeGraphState<H> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            disabled: false,
            captures: 0,
            replays: 0,
            evictions: 0,
            eager_steps: 0,
        }
    }
}

impl<H> MultimodalRocmDecodeGraphState<H> {
    /// Defers graph capture while FP8 (`F8E4M3`) KV scale calibration is active
    /// so `kv_scale_update` is never baked into a captured HIP graph.
    pub(crate) fn should_defer_fp8_kv_warmup(&mut self, is_fp8_kv: bool) -> bool {
        if is_fp8_kv && self.eager_steps < FP8_KV_SCALE_WARMUP_STEPS {
            self.eager_steps += 1;
            true
        } else {
            false
        }
    }

    pub(crate) fn take_entry(
        &mut self,
        key: &RocmDecodeGraphKey,
    ) -> Option<MultimodalRocmDecodeGraphEntry<H>> {
        let pos = self.entries.iter().position(|entry| entry.key == *key)?;
        Some(self.entries.remove(pos))
    }

    /// Inserts a newly captured entry into the LRU cache, evicting the oldest
    /// entry when at [`ROCM_DECODE_GRAPH_CACHE_CAPACITY`]. Returns `true` if an
    /// eviction occurred.
    pub(crate) fn insert_entry(&mut self, entry: MultimodalRocmDecodeGraphEntry<H>) -> bool {
        let evicted = if self.entries.len() >= ROCM_DECODE_GRAPH_CACHE_CAPACITY {
            self.entries.remove(0);
            self.evictions += 1;
            true
        } else {
            false
        };
        self.entries.push(entry);
        self.captures += 1;
        self.eager_steps += 1;
        evicted
    }

    /// Disables ROCm decode graphs fail-closed and clears all cached entries.
    /// Returns `true` if this call transitioned from enabled to disabled.
    pub(crate) fn disable_fail_closed(&mut self) -> bool {
        let first = !self.disabled;
        self.disabled = true;
        self.entries.clear();
        first
    }
}

/// Pure eligibility check for `MultimodalPipeline` ROCm HIP decode graphs.
/// Separated from HIP stream execution so every guard is unit-testable on CPU.
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_multimodal_eligibility(
    model: &(dyn MultimodalModel + Send + Sync),
    graphs_enabled: bool,
    device_is_rocm: bool,
    batch: usize,
    q_len: usize,
    seqlen_offsets: &[usize],
    context_lens: &[(usize, usize)],
    position_ids: &[usize],
    metadata: &PagedAttentionInputMetadata,
    cache_config: Option<&CacheConfig>,
) -> bool {
    if !graphs_enabled || !model.supports_rocm_decode_graphs() {
        return false;
    }
    if model.has_speculative_proposer() {
        return false;
    }
    if metadata.is_first_prompt_chunk
        || metadata.disable_cuda_graphs
        || metadata.num_cached_tokens.is_some()
    {
        return false;
    }
    if q_len != 1
        || !device_is_rocm
        || (model.rocm_decode_graph_single_seq_only() && batch != 1)
        || seqlen_offsets.len() != batch
        || context_lens.len() != batch
        || position_ids.len() != batch
        || !model.can_use_rocm_decode_graph(seqlen_offsets)
    {
        return false;
    }
    let max_kv_len = metadata
        .max_context_len
        .unwrap_or_else(|| seqlen_offsets.iter().copied().max().unwrap_or(0) + 1);
    if let Some(ref lsa_cfg) = crate::attention::LsaConfig::global() {
        if lsa_cfg.active_for_seq_len(max_kv_len) {
            return false;
        }
    }
    cache_config.is_some()
}

/// Attempts to satisfy a `MultimodalPipeline` text-decode step (`pixel_values.is_none()`)
/// via a captured HIP graph. Returns `Ok(None)` when ineligible (caller runs
/// eager), `Ok(Some(logits))` on replay or warmup+capture (including fail-closed
/// capture errors after warmup so the step is never double-forwarded), and
/// `Err(err)` on replay/setup errors so the caller disables ROCm graphs
/// fail-closed.
#[cfg(feature = "rocm")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_forward(
    graph_state: &StdMutex<MultimodalRocmDecodeGraphState>,
    model: &(dyn MultimodalModel + Send + Sync),
    general_metadata: &GeneralMetadata,
    forward_telemetry: &AtomicForwardStepTelemetry,
    input_ids: &Tensor,
    seqlen_offsets: &[usize],
    context_lens: &[(usize, usize)],
    position_ids: &[usize],
    paged_attn_meta: Option<(Vec<(Tensor, Tensor)>, &PagedAttentionInputMetadata)>,
    flash_meta: &FlashParams,
) -> hanzo_ml::Result<Option<Tensor>> {
    let Some((kv_cache, metadata)) = paged_attn_meta else {
        return Ok(None);
    };
    let (batch, q_len) = input_ids.dims2()?;
    if !check_multimodal_eligibility(
        model,
        rocm_decode_graphs_enabled(),
        input_ids.device().is_rocm(),
        batch,
        q_len,
        seqlen_offsets,
        context_lens,
        position_ids,
        metadata,
        general_metadata.cache_config.as_ref(),
    ) {
        return Ok(None);
    }
    let Some(cache_config) = general_metadata.cache_config.as_ref() else {
        return Ok(None);
    };
    let key = RocmDecodeGraphKey::new(input_ids, metadata, cache_config.block_size)?;

    let mut state = graph_state.lock().expect("ROCm graph mutex poisoned");
    if state.disabled {
        return Ok(None);
    }
    let is_fp8_kv = kv_cache
        .first()
        .is_some_and(|(k, _)| k.dtype() == hanzo_ml::DType::F8E4M3);
    if state.should_defer_fp8_kv_warmup(is_fp8_kv) {
        return Ok(None);
    }

    if let Some(mut entry) = state.take_entry(&key) {
        entry.input_ids.set(input_ids)?;
        entry.metadata_buffers.copy_from(metadata, seqlen_offsets)?;
        entry
            .graph
            .launch()
            .map_err(|err| err.context("ROCm multimodal graph replay launch failed"))?;
        forward_telemetry.record_decode_replay();
        state.replays += 1;
        let logits = entry.logits.clone();
        state.entries.push(entry);
        return Ok(Some(logits));
    }

    let (metadata_buffers, rebound_metadata) =
        RocmDecodeGraphMetadataBuffers::new(metadata, seqlen_offsets, cache_config.block_size)?;
    let mut warmup_ctx = ModelForwardContext::new(
        seqlen_offsets,
        context_lens,
        position_ids,
        Some((kv_cache.as_slice(), &rebound_metadata)),
        flash_meta,
    );
    let warmup_logits = model.forward(
        input_ids,
        None,
        model.default_model_specific_args(input_ids),
        &mut warmup_ctx,
    )?;
    input_ids.device().synchronize()?;

    match capture_multimodal_entry(
        key,
        model,
        input_ids,
        seqlen_offsets,
        context_lens,
        position_ids,
        &kv_cache,
        metadata_buffers,
        rebound_metadata,
        flash_meta,
    ) {
        Ok(entry) => {
            state.insert_entry(entry);
            forward_telemetry.record_decode_capture();
        }
        Err(err) => {
            warn!("ROCm multimodal decode graph capture failed: {err}");
            state.disable_fail_closed();
        }
    }
    Ok(Some(warmup_logits))
}

#[cfg(feature = "rocm")]
#[allow(clippy::too_many_arguments)]
fn capture_multimodal_entry(
    key: RocmDecodeGraphKey,
    model: &(dyn MultimodalModel + Send + Sync),
    input_ids: &Tensor,
    seqlen_offsets: &[usize],
    context_lens: &[(usize, usize)],
    position_ids: &[usize],
    kv_cache: &[(Tensor, Tensor)],
    metadata_buffers: RocmDecodeGraphMetadataBuffers,
    rebound_metadata: PagedAttentionInputMetadata,
    flash_meta: &FlashParams,
) -> hanzo_ml::Result<MultimodalRocmDecodeGraphEntry> {
    let input_ids_var = Var::from_tensor(input_ids)?;
    let graph_input_ids = input_ids_var.as_detached_tensor();

    let (graph, logits) = capture_rocm_graph(graph_input_ids.device(), || {
        let mut ctx = ModelForwardContext::new(
            seqlen_offsets,
            context_lens,
            position_ids,
            Some((kv_cache, &rebound_metadata)),
            flash_meta,
        );
        model
            .forward(
                &graph_input_ids,
                None,
                model.default_model_specific_args(&graph_input_ids),
                &mut ctx,
            )
            .map_err(|err| err.context("ROCm multimodal graph captured forward failed"))
    })?;

    Ok(MultimodalRocmDecodeGraphEntry {
        key,
        graph,
        input_ids: input_ids_var,
        metadata_buffers,
        _metadata: rebound_metadata,
        logits,
    })
}

/// Disables ROCm decode graphs for `MultimodalPipeline` fail-closed after an error.
#[cfg(feature = "rocm")]
pub(crate) fn disable(
    graph_state: &StdMutex<MultimodalRocmDecodeGraphState>,
    err: &hanzo_ml::Error,
) {
    let mut state = graph_state.lock().expect("ROCm graph mutex poisoned");
    if state.disable_fail_closed() {
        warn!(
            "ROCm decode graphs disabled for MultimodalPipeline after capture/replay error: {err}"
        );
    }
}

/// Logs the ROCm decode graph summary and frees all captured HIP graphs.
#[cfg(feature = "rocm")]
pub(crate) fn cleanup(
    graph_state: &StdMutex<MultimodalRocmDecodeGraphState>,
    model_id: &str,
    model: &(dyn MultimodalModel + Send + Sync),
) {
    let mut state = graph_state.lock().expect("ROCm graph mutex poisoned");
    info!(
        "rocm_decode_graph summary: pipeline=multimodal model={} eligible={} enabled={} single_seq_only={} captures={} replays={} evictions={} eager_steps={} disabled={}",
        model_id,
        model.supports_rocm_decode_graphs(),
        rocm_decode_graphs_enabled(),
        model.rocm_decode_graph_single_seq_only(),
        state.captures,
        state.replays,
        state.evictions,
        state.eager_steps,
        state.disabled,
    );
    state.entries.clear();
}

#[cfg(feature = "rocm")]
pub(crate) fn record_eager_step(graph_state: &StdMutex<MultimodalRocmDecodeGraphState>) {
    if let Ok(mut state) = graph_state.lock() {
        state.eager_steps += 1;
    }
}
