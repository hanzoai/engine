//! ROCm HIP decode-graph state, eligibility, capture, replay, and fail-closed
//! fallback for [`crate::pipeline::NormalPipeline`] (BF16 / FP8 / Safetensors /
//! ISQ / Zen 6 / Zen 7 models).

#[cfg(feature = "rocm")]
use std::sync::Arc;
#[cfg(feature = "rocm")]
use std::sync::Mutex as StdMutex;

use hanzo_ml::Tensor;
#[cfg(feature = "rocm")]
use hanzo_ml::Var;
#[cfg(feature = "rocm")]
use tracing::{info, warn};

#[cfg(feature = "rocm")]
use crate::memory::{OverlaySnapshot, RequestMemoryScope};
use crate::models::zen7_adapters::Zen7PersonalizationPin;
use crate::models::zen7_telemetry::DecodeGraphFallbackReason;
use crate::paged_attention::CacheConfig;
#[cfg(feature = "rocm")]
use crate::pipeline::text_models_inputs_processor::FlashParams;
use crate::pipeline::text_models_inputs_processor::PagedAttentionInputMetadata;
use crate::pipeline::NormalModel;
#[cfg(feature = "rocm")]
use crate::pipeline::{AtomicForwardStepTelemetry, GeneralMetadata, ModelForwardContext};

#[cfg(feature = "rocm")]
use super::{capture_rocm_graph, rocm_decode_graphs_enabled};
use super::{
    DefaultRocmHandle, RocmDecodeGraphKey, RocmDecodeGraphMetadataBuffers,
    FP8_KV_SCALE_WARMUP_STEPS, ROCM_DECODE_GRAPH_CACHE_CAPACITY,
};

/// One cached ROCm HIP decode graph entry for `NormalPipeline`.
#[cfg_attr(not(feature = "rocm"), allow(dead_code))]
pub(crate) struct NormalRocmDecodeGraphEntry<H = DefaultRocmHandle> {
    pub(crate) key: RocmDecodeGraphKey,
    pub(crate) graph: H,
    pub(crate) input_ids: hanzo_ml::Var,
    pub(crate) ngram_embed: Option<hanzo_ml::Var>,
    pub(crate) metadata_buffers: RocmDecodeGraphMetadataBuffers,
    pub(crate) _metadata: PagedAttentionInputMetadata,
    pub(crate) _personalization_pin: Zen7PersonalizationPin,
    pub(crate) logits: Tensor,
}

/// Per-pipeline ROCm HIP decode graph cache and fail-closed state for
/// `NormalPipeline`. Generic over handle `H` so CPU unit tests exercise the
/// exact production cache/eviction/denial/fallback state machine without
/// requiring ROCm hardware.
pub(crate) struct NormalRocmDecodeGraphState<H = DefaultRocmHandle> {
    pub(crate) entries: Vec<NormalRocmDecodeGraphEntry<H>>,
    pub(crate) disabled: bool,
    /// Multi-pass keys whose capture failed; they run eagerly while 1-pass and
    /// other cached buckets keep replaying.
    pub(crate) denied: Vec<RocmDecodeGraphKey>,
    pub(crate) captures: u64,
    #[cfg_attr(not(feature = "rocm"), allow(dead_code))]
    pub(crate) replays: u64,
    pub(crate) evictions: u64,
    pub(crate) eager_steps: u64,
}

impl<H> Default for NormalRocmDecodeGraphState<H> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            disabled: false,
            denied: Vec::new(),
            captures: 0,
            replays: 0,
            evictions: 0,
            eager_steps: 0,
        }
    }
}

impl<H> NormalRocmDecodeGraphState<H> {
    /// Evicts entries and denied keys captured against an older recurrent pool
    /// allocation or older personalization generation so freed device pointers
    /// are never replayed and unmounted adapters/deltas release their pins.
    pub(crate) fn retain_generation(&mut self, pool_gen: u64, pers_gen: u64) {
        self.entries.retain(|entry| {
            entry.key.recurrent_pool_gen() == pool_gen
                && entry.key.personalization_gen() == pers_gen
        });
        self.denied.retain(|denied| {
            denied.recurrent_pool_gen() == pool_gen && denied.personalization_gen() == pers_gen
        });
    }

    /// Defers graph capture while FP8 (`F8E4M3`) KV scale calibration is still
    /// active so `kv_scale_update` is never baked into a captured HIP graph.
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
    ) -> Option<NormalRocmDecodeGraphEntry<H>> {
        let pos = self.entries.iter().position(|entry| entry.key == *key)?;
        Some(self.entries.remove(pos))
    }

    /// Inserts a newly captured entry into the LRU cache, evicting the oldest
    /// entry when at [`ROCM_DECODE_GRAPH_CACHE_CAPACITY`]. Returns `true` if an
    /// eviction occurred.
    pub(crate) fn insert_entry(&mut self, entry: NormalRocmDecodeGraphEntry<H>) -> bool {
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

    /// Records a capture failure via the shared policy: multi-pass failures deny
    /// only that key; 1-pass failures disable ROCm graphs fail-closed and clear
    /// all cached entries.
    pub(crate) fn record_capture_failure(
        &mut self,
        key: RocmDecodeGraphKey,
        effective_passes: usize,
    ) -> bool {
        crate::pipeline::record_capture_failure(
            &mut self.denied,
            &mut self.disabled,
            &mut self.entries,
            key,
            effective_passes,
        )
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

/// Snapshot properties relevant to decode-graph capture safety.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct OverlayEligibilityFlags {
    pub(crate) has_contextual_gate: bool,
    pub(crate) has_value_proj_delta: bool,
    pub(crate) is_active: bool,
}

impl OverlayEligibilityFlags {
    #[cfg(feature = "rocm")]
    pub(crate) fn from_snapshot(snap: &OverlaySnapshot) -> Self {
        Self {
            has_contextual_gate: snap.has_contextual_gate,
            has_value_proj_delta: snap.has_value_proj_delta,
            is_active: snap.is_active(),
        }
    }
}

/// Pure eligibility check for `NormalPipeline` ROCm HIP decode graphs.
/// Separated from HIP stream execution so every guard is unit-testable on CPU.
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_normal_eligibility(
    model: &(dyn NormalModel + Send + Sync),
    graphs_enabled: bool,
    device_is_rocm: bool,
    draft_needs_target_hiddens: bool,
    batch: usize,
    q_len: usize,
    seqlen_offsets: &[usize],
    context_lens: &[(usize, usize)],
    position_ids: &[usize],
    kv_cache: &[(Tensor, Tensor)],
    metadata: &PagedAttentionInputMetadata,
    cache_config: Option<&CacheConfig>,
    overlay_flags: Option<OverlayEligibilityFlags>,
    passes: &[usize],
) -> Result<usize, DecodeGraphFallbackReason> {
    if q_len != 1 || metadata.is_first_prompt_chunk || metadata.num_cached_tokens.is_some() {
        return Err(DecodeGraphFallbackReason::PrefillOrCachedTokens);
    }
    if !graphs_enabled
        || !model.supports_rocm_decode_graphs()
        || metadata.disable_cuda_graphs
        || !device_is_rocm
    {
        return Err(DecodeGraphFallbackReason::DisabledOrUnsupported);
    }
    let effective_passes = model.effective_decode_passes(passes);
    if crate::recurrence::step_auto_halt() && effective_passes > 1 {
        return Err(DecodeGraphFallbackReason::Other);
    }
    if model.has_speculative_proposer()
        || (batch == 1 && effective_passes <= 1 && draft_needs_target_hiddens)
    {
        return Err(DecodeGraphFallbackReason::DraftNeedsTargetHiddens);
    }
    let qsa_cfg = model.qsa_decode_graph_config();
    let max_kv_len = metadata
        .max_context_len
        .unwrap_or_else(|| seqlen_offsets.iter().copied().max().unwrap_or(0) + 1);
    if qsa_cfg.is_none() {
        if let Some(ref lsa_cfg) = crate::attention::LsaConfig::global() {
            if lsa_cfg.active_for_seq_len(max_kv_len) {
                return Err(DecodeGraphFallbackReason::LsaActive);
            }
        }
    }
    if model.rocm_decode_graph_single_seq_only() && batch != 1 {
        return Err(DecodeGraphFallbackReason::BatchGtOne);
    }
    if seqlen_offsets.len() != batch
        || context_lens.len() != batch
        || position_ids.len() != batch
        || (passes.len() > 1 && passes.windows(2).any(|w| w[0] != w[1]))
    {
        return Err(DecodeGraphFallbackReason::Other);
    }
    if let Some(reason) = model.decode_graph_ineligible_reason(seqlen_offsets) {
        return Err(reason);
    }
    if !model.can_use_rocm_decode_graph(seqlen_offsets) {
        return Err(DecodeGraphFallbackReason::Other);
    }
    let Some(cache_config) = cache_config else {
        return Err(DecodeGraphFallbackReason::Other);
    };
    if let Some(cfg) = qsa_cfg {
        let is_packed_u32_kv = cache_config.cache_type.is_packed_quant()
            || kv_cache
                .iter()
                .any(|(k, _)| k.dtype() == hanzo_ml::DType::U32);
        if is_packed_u32_kv
            && crate::models::qsa::decode_graph_needs_packed_kv_read(cfg, seqlen_offsets)
        {
            return Err(DecodeGraphFallbackReason::Other);
        }
    }
    if let Some(flags) = overlay_flags {
        if flags.has_contextual_gate {
            return Err(DecodeGraphFallbackReason::ContextualMemoryGate);
        }
        if flags.has_value_proj_delta {
            return Err(DecodeGraphFallbackReason::ValueProjDelta);
        }
        if batch > 1 && flags.is_active {
            return Err(DecodeGraphFallbackReason::BatchGtOne);
        }
    }
    Ok(effective_passes)
}

/// Attempts to satisfy a `NormalPipeline` decode step via a captured HIP graph.
/// Returns `Ok(None)` when the step is ineligible (caller runs eager),
/// `Ok(Some(logits))` on cache hit replay or warmup+capture, and `Err(err)` on
/// replay/setup failure so the caller disables ROCm graphs fail-closed.
#[cfg(feature = "rocm")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_forward(
    graph_state: &StdMutex<NormalRocmDecodeGraphState>,
    model: &(dyn NormalModel + Send + Sync),
    general_metadata: &GeneralMetadata,
    forward_telemetry: &AtomicForwardStepTelemetry,
    draft_needs_target_hiddens: bool,
    input_ids: &Tensor,
    prior: &[Vec<u32>],
    seqlen_offsets: &[usize],
    context_lens: &[(usize, usize)],
    position_ids: &[usize],
    paged_attn_meta: Option<(Vec<(Tensor, Tensor)>, &PagedAttentionInputMetadata)>,
    flash_meta: &FlashParams,
    pinned_snapshot: Option<&Arc<OverlaySnapshot>>,
    memory_scope: &RequestMemoryScope,
    passes: &[usize],
    adapter_skus: &[Option<String>],
) -> hanzo_ml::Result<Option<Tensor>> {
    use crate::models::zen7_telemetry;

    let Some((kv_cache, metadata)) = paged_attn_meta else {
        return Ok(None);
    };
    let (batch, q_len) = input_ids.dims2()?;
    let overlay_snap = match pinned_snapshot {
        Some(s) => Some(Arc::clone(s)),
        None => model.memory_overlay_snapshot()?,
    };
    let effective_passes = match check_normal_eligibility(
        model,
        rocm_decode_graphs_enabled(),
        input_ids.device().is_rocm(),
        draft_needs_target_hiddens,
        batch,
        q_len,
        seqlen_offsets,
        context_lens,
        position_ids,
        &kv_cache,
        metadata,
        general_metadata.cache_config.as_ref(),
        overlay_snap
            .as_deref()
            .map(OverlayEligibilityFlags::from_snapshot),
        passes,
    ) {
        Ok(effective_passes) => effective_passes,
        Err(reason) => {
            zen7_telemetry::record_decode_graph_fallback(reason);
            return Ok(None);
        }
    };
    let Some(cache_config) = general_metadata.cache_config.as_ref() else {
        zen7_telemetry::record_decode_graph_fallback(DecodeGraphFallbackReason::Other);
        return Ok(None);
    };
    let qsa_cfg = model.qsa_decode_graph_config();
    let overlay_rev = overlay_snap.as_ref().map_or(0, |s| s.rev);
    let active_state_indices = if batch > 1 {
        model.active_recurrent_state_indices()
    } else {
        None
    };
    let pool_gen = model.recurrent_pool_generation();
    let pers_pin = model.pin_decode_personalization(adapter_skus)?;
    let pers_gen = pers_pin.personalization_gen;
    let is_personalized = pers_pin.is_personalized;
    let key = RocmDecodeGraphKey::new(input_ids, metadata, cache_config.block_size)?
        .with_recurrent_slot(model.active_recurrent_slot())
        .with_recurrent_pool_gen(pool_gen)
        .with_overlay_rev(overlay_rev)
        .with_passes(effective_passes)
        .with_personalization(pers_pin.personalization_sig, pers_gen)
        .with_qsa_mode(qsa_cfg, seqlen_offsets, metadata, cache_config.block_size);

    let mut state = graph_state.lock().expect("ROCm graph mutex poisoned");
    state.retain_generation(pool_gen, pers_gen);
    if state.disabled {
        zen7_telemetry::record_decode_graph_fallback(
            DecodeGraphFallbackReason::DisabledOrUnsupported,
        );
        return Ok(None);
    }
    if state.denied.contains(&key) {
        zen7_telemetry::record_decode_graph_fallback(DecodeGraphFallbackReason::CaptureDenied);
        return Ok(None);
    }
    let is_fp8_kv = kv_cache
        .first()
        .is_some_and(|(k, _)| k.dtype() == hanzo_ml::DType::F8E4M3);
    if state.should_defer_fp8_kv_warmup(is_fp8_kv) {
        zen7_telemetry::record_decode_graph_fallback(DecodeGraphFallbackReason::Fp8KvWarmup);
        return Ok(None);
    }

    let ngram_embed = model.compute_decode_ngram_embed(
        prior,
        input_ids,
        metadata.decode_tokens_cpu.as_deref(),
        overlay_snap.as_ref(),
        memory_scope,
    )?;

    if let Some(mut entry) = state.take_entry(&key) {
        entry.input_ids.set(input_ids)?;
        if let (Some(var), Some(embed)) = (&entry.ngram_embed, &ngram_embed) {
            var.set(embed)?;
        }
        entry.metadata_buffers.copy_from_with_recurrent(
            metadata,
            seqlen_offsets,
            active_state_indices.as_ref(),
        )?;
        entry.graph.launch()?;
        model.advance_hybrid_seqlen_offset(seqlen_offsets, effective_passes);
        forward_telemetry.record_decode_replay();
        zen7_telemetry::record_decode_graph_replay(is_personalized);
        state.replays += 1;
        let logits = entry.logits.clone();
        state.entries.push(entry);
        return Ok(Some(logits));
    }

    let (metadata_buffers, rebound_metadata) =
        RocmDecodeGraphMetadataBuffers::new_with_qsa_and_recurrent(
            metadata,
            seqlen_offsets,
            cache_config.block_size,
            qsa_cfg,
            active_state_indices.as_ref(),
        )?;
    let mut warmup_ctx = ModelForwardContext::new(
        seqlen_offsets,
        context_lens,
        position_ids,
        Some((kv_cache.as_slice(), &rebound_metadata)),
        flash_meta,
    )
    .with_prior(prior)
    .with_passes(passes)
    .with_adapter_skus(adapter_skus);
    let warmup_logits =
        model.forward_decode_graph(input_ids, ngram_embed.as_ref(), &mut warmup_ctx)?;
    input_ids.device().synchronize()?;

    let capture_key = key.clone();
    let capture_res = {
        let _no_obs = crate::recurrence::suppress_observation_for_capture();
        capture_normal_entry(
            key,
            model,
            input_ids,
            ngram_embed.as_ref(),
            seqlen_offsets,
            context_lens,
            position_ids,
            &kv_cache,
            metadata_buffers,
            rebound_metadata,
            flash_meta,
            pers_pin,
            passes,
            adapter_skus,
        )
    };
    match capture_res {
        Ok(entry) => {
            if state.insert_entry(entry) {
                zen7_telemetry::record_decode_graph_eviction();
            }
            forward_telemetry.record_decode_capture();
            zen7_telemetry::record_decode_graph_capture();
        }
        Err(err) => {
            warn!("ROCm decode graph capture failed (passes={effective_passes}): {err}");
            zen7_telemetry::record_decode_graph_fallback(DecodeGraphFallbackReason::CaptureFailed);
            state.record_capture_failure(capture_key, effective_passes);
        }
    }
    Ok(Some(warmup_logits))
}

#[cfg(feature = "rocm")]
#[allow(clippy::too_many_arguments)]
fn capture_normal_entry(
    key: RocmDecodeGraphKey,
    model: &(dyn NormalModel + Send + Sync),
    input_ids: &Tensor,
    ngram_embed: Option<&Tensor>,
    seqlen_offsets: &[usize],
    context_lens: &[(usize, usize)],
    position_ids: &[usize],
    kv_cache: &[(Tensor, Tensor)],
    metadata_buffers: RocmDecodeGraphMetadataBuffers,
    rebound_metadata: PagedAttentionInputMetadata,
    flash_meta: &FlashParams,
    personalization_pin: Zen7PersonalizationPin,
    passes: &[usize],
    adapter_skus: &[Option<String>],
) -> hanzo_ml::Result<NormalRocmDecodeGraphEntry> {
    let input_ids_var = Var::from_tensor(input_ids)?;
    let ngram_embed_var = ngram_embed.map(Var::from_tensor).transpose()?;
    let graph_input_ids = input_ids_var.as_detached_tensor();
    let graph_ngram_embed = ngram_embed_var.as_ref().map(Var::as_detached_tensor);

    let (graph, logits) = capture_rocm_graph(graph_input_ids.device(), || {
        let mut ctx = ModelForwardContext::new(
            seqlen_offsets,
            context_lens,
            position_ids,
            Some((kv_cache, &rebound_metadata)),
            flash_meta,
        )
        .with_passes(passes)
        .with_adapter_skus(adapter_skus);
        model.forward_decode_graph(&graph_input_ids, graph_ngram_embed.as_ref(), &mut ctx)
    })?;

    Ok(NormalRocmDecodeGraphEntry {
        key,
        graph,
        input_ids: input_ids_var,
        ngram_embed: ngram_embed_var,
        metadata_buffers,
        _metadata: rebound_metadata,
        _personalization_pin: personalization_pin,
        logits,
    })
}

/// Disables ROCm decode graphs for `NormalPipeline` fail-closed after an error.
#[cfg(feature = "rocm")]
pub(crate) fn disable(graph_state: &StdMutex<NormalRocmDecodeGraphState>, err: &hanzo_ml::Error) {
    let mut state = graph_state.lock().expect("ROCm graph mutex poisoned");
    if state.disable_fail_closed() {
        warn!("ROCm decode graphs disabled for NormalPipeline after capture/replay error: {err}");
    }
}

/// Logs the ROCm decode graph summary and frees all captured HIP graphs.
#[cfg(feature = "rocm")]
pub(crate) fn cleanup(
    graph_state: &StdMutex<NormalRocmDecodeGraphState>,
    model_id: &str,
    model: &(dyn NormalModel + Send + Sync),
) {
    let mut state = graph_state.lock().expect("ROCm graph mutex poisoned");
    info!(
        "rocm_decode_graph summary: pipeline=normal model={} eligible={} enabled={} single_seq_only={} captures={} replays={} evictions={} eager_steps={} disabled={}",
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
pub(crate) fn record_eager_step(graph_state: &StdMutex<NormalRocmDecodeGraphState>) {
    if let Ok(mut state) = graph_state.lock() {
        state.eager_steps += 1;
    }
}
