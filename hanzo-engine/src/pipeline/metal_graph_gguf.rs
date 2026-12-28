//! Metal decode-graph state, warm/replay runner, and fail-closed fallback for [`crate::pipeline::GGUFPipeline`].
//!
//! Keeps GGUF Metal decode-graph machinery isolated from the legacy `pipeline/gguf.rs` module
//! while reusing the stable device metadata buffer invariants in [`crate::pipeline::metal_graph`].

use std::sync::Mutex as StdMutex;

use hanzo_ml::{Device, Tensor, Var};
use tracing::{info, warn};

use crate::models::zen7_adapters::Zen7PersonalizationPin;
use crate::models::zen7_telemetry::{self, DecodeGraphFallbackReason as FallbackReason};
use crate::pipeline::metal_graph::{
    init_default_metal_graph_compute_budget, metal_decode_graphs_enabled, run_in_metal_graph_batch,
    unpaged_metal_graph_batch_enabled, MetalDecodeGraphKey, MetalDecodeGraphMetadataBuffers,
    METAL_DECODE_GRAPH_CACHE_CAPACITY,
};
use crate::pipeline::text_models_inputs_processor::PagedAttentionInputMetadata;
use crate::pipeline::AtomicForwardStepTelemetry;

#[derive(Default)]
pub(crate) struct GgufMetalDecodeGraphState {
    pub(crate) entries: Vec<GgufMetalDecodeGraphEntry>,
    pub(crate) disabled: bool,
    pub(crate) captures: u64,
    pub(crate) replays: u64,
    pub(crate) evictions: u64,
    pub(crate) eager_steps: u64,
}

pub(crate) struct GgufMetalDecodeGraphEntry {
    pub(crate) key: MetalDecodeGraphKey,
    pub(crate) input_ids: Var,
    pub(crate) ngram_embed: Option<Var>,
    pub(crate) metadata_buffers: MetalDecodeGraphMetadataBuffers,
    /// Owns the rebound metadata pointing at the stable Metal `Var` buffers.
    /// CPU mirror fields are refreshed in place on every replay step via `refresh_for_step`.
    pub(crate) metadata: PagedAttentionInputMetadata,
    pub(crate) _personalization_pin: Zen7PersonalizationPin,
}

/// Per-step inputs for a GGUF Metal decode-graph attempt.
pub(crate) struct GgufMetalDecodeStep<'a> {
    pub(crate) input_ids: &'a Tensor,
    pub(crate) seqlen_offsets: &'a [usize],
    pub(crate) context_lens: &'a [(usize, usize)],
    pub(crate) metadata: &'a PagedAttentionInputMetadata,
    pub(crate) block_size: usize,
    pub(crate) model_supported: bool,
    pub(crate) single_seq_only: bool,
    pub(crate) draft_needs_target_hiddens: bool,
    pub(crate) effective_passes: usize,
    pub(crate) passes: &'a [usize],
    pub(crate) active_state_indices: Option<Tensor>,
    pub(crate) recurrent_slot: Option<usize>,
    pub(crate) pool_gen: u64,
    pub(crate) overlay_rev: u32,
    pub(crate) pers_pin: Zen7PersonalizationPin,
    pub(crate) ngram_embed: Option<Tensor>,
}

/// Attempts to satisfy a GGUF single-token decode step using the Metal decode-graph cache.
///
/// Returns `Ok(None)` when the step is ineligible (caller runs eager), `Ok(Some(logits))` when
/// satisfied via warm or replay, or `Err(err)` when buffer refresh or forward fails (caller MUST
/// call [`disable_gguf_metal_decode_graph`] and fall back to eager — never return stale logits).
pub(crate) fn try_gguf_metal_decode_graph_forward<F>(
    state_mutex: &StdMutex<GgufMetalDecodeGraphState>,
    step: GgufMetalDecodeStep<'_>,
    forward_telemetry: &AtomicForwardStepTelemetry,
    run_forward: F,
) -> hanzo_ml::Result<Option<Tensor>>
where
    F: FnOnce(&Tensor, Option<&Tensor>, &PagedAttentionInputMetadata) -> hanzo_ml::Result<Tensor>,
{
    init_default_metal_graph_compute_budget();
    let (batch, q_len) = step.input_ids.dims2()?;
    if q_len != 1
        || step.metadata.is_first_prompt_chunk
        || step.metadata.num_cached_tokens.is_some()
    {
        zen7_telemetry::record_decode_graph_fallback(FallbackReason::PrefillOrCachedTokens);
        return Ok(None);
    }
    if !metal_decode_graphs_enabled()
        || !step.model_supported
        || step.metadata.disable_cuda_graphs
        || !step.input_ids.device().is_metal()
    {
        zen7_telemetry::record_decode_graph_fallback(FallbackReason::DisabledOrUnsupported);
        return Ok(None);
    }
    if step.draft_needs_target_hiddens {
        zen7_telemetry::record_decode_graph_fallback(FallbackReason::DraftNeedsTargetHiddens);
        return Ok(None);
    }
    if step.single_seq_only && batch != 1 {
        zen7_telemetry::record_decode_graph_fallback(FallbackReason::BatchGtOne);
        return Ok(None);
    }
    if step.seqlen_offsets.len() != batch || step.context_lens.len() != batch {
        zen7_telemetry::record_decode_graph_fallback(FallbackReason::Other);
        return Ok(None);
    }
    let max_kv_len = step.metadata.max_context_len.unwrap_or_else(|| {
        step.seqlen_offsets
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .saturating_add(1)
    });
    if let Some(ref lsa_cfg) = crate::attention::LsaConfig::global() {
        if lsa_cfg.active_for_seq_len(max_kv_len) {
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::LsaActive);
            return Ok(None);
        }
    }
    if step.passes.len() > 1 && step.passes.windows(2).any(|w| w[0] != w[1]) {
        zen7_telemetry::record_decode_graph_fallback(FallbackReason::Other);
        return Ok(None);
    }
    if crate::recurrence::step_auto_halt() && step.effective_passes > 1 {
        zen7_telemetry::record_decode_graph_fallback(FallbackReason::Other);
        return Ok(None);
    }

    let pool_gen = step.pool_gen;
    let pers_gen = step.pers_pin.personalization_gen;
    let is_personalized = step.pers_pin.is_personalized;
    let key = MetalDecodeGraphKey::new(step.input_ids, step.metadata, step.block_size)?
        .with_recurrent_slot(step.recurrent_slot)
        .with_recurrent_pool_gen(pool_gen)
        .with_overlay_rev(step.overlay_rev)
        .with_passes(step.effective_passes)
        .with_personalization(step.pers_pin.personalization_sig, pers_gen);

    let mut state = state_mutex.lock().expect("Metal graph mutex poisoned");
    // Drop entries tied to an older recurrent pool allocation or older personalization generation.
    state.entries.retain(|entry| {
        entry.key.recurrent_pool_gen() == pool_gen && entry.key.personalization_gen() == pers_gen
    });
    if state.disabled {
        zen7_telemetry::record_decode_graph_fallback(FallbackReason::DisabledOrUnsupported);
        return Ok(None);
    }

    // Cache hit: refresh stable device buffers and host mirrors in place, then replay forward.
    if let Some(pos) = state.entries.iter().position(|entry| entry.key == key) {
        let mut entry = state.entries.remove(pos);
        entry.input_ids.set(step.input_ids)?;
        match (&entry.ngram_embed, &step.ngram_embed) {
            (Some(var), Some(embed)) => var.set(embed)?,
            (None, None) => {}
            _ => hanzo_ml::bail!(
                "ngram_embed presence changed during GGUF Metal decode-graph replay"
            ),
        }
        entry.metadata_buffers.refresh_for_step(
            &mut entry.metadata,
            step.metadata,
            step.seqlen_offsets,
            step.active_state_indices.as_ref(),
        )?;
        let graph_input_ids = entry.input_ids.as_detached_tensor();
        let graph_ngram_embed = entry.ngram_embed.as_ref().map(Var::as_detached_tensor);
        let logits = run_in_metal_graph_batch(step.input_ids.device(), || {
            run_forward(
                &graph_input_ids,
                graph_ngram_embed.as_ref(),
                &entry.metadata,
            )
        })?;
        forward_telemetry.record_decode_replay();
        zen7_telemetry::record_decode_graph_replay(is_personalized);
        state.replays += 1;
        state.entries.push(entry);
        return Ok(Some(logits));
    }

    // Cache miss: warm a new entry against freshly allocated stable device buffers.
    let Device::Metal(_) = step.input_ids.device() else {
        zen7_telemetry::record_decode_graph_fallback(FallbackReason::DisabledOrUnsupported);
        return Ok(None);
    };
    let warm_input_ids = Var::from_tensor(step.input_ids)?;
    let warm_ngram_embed = step
        .ngram_embed
        .as_ref()
        .map(Var::from_tensor)
        .transpose()?;
    let (metadata_buffers, bound_metadata) = MetalDecodeGraphMetadataBuffers::new_with_recurrent(
        step.metadata,
        step.seqlen_offsets,
        step.block_size,
        step.active_state_indices.as_ref(),
    )?;
    let entry = GgufMetalDecodeGraphEntry {
        key,
        input_ids: warm_input_ids,
        ngram_embed: warm_ngram_embed,
        metadata_buffers,
        metadata: bound_metadata,
        _personalization_pin: step.pers_pin,
    };
    let graph_input_ids = entry.input_ids.as_detached_tensor();
    let graph_ngram_embed = entry.ngram_embed.as_ref().map(Var::as_detached_tensor);
    let warmup_logits = run_in_metal_graph_batch(step.input_ids.device(), || {
        run_forward(
            &graph_input_ids,
            graph_ngram_embed.as_ref(),
            &entry.metadata,
        )
    })?;
    step.input_ids.device().synchronize()?;

    if state.entries.len() >= METAL_DECODE_GRAPH_CACHE_CAPACITY {
        state.entries.remove(0);
        state.evictions += 1;
        zen7_telemetry::record_decode_graph_eviction();
    }
    state.entries.push(entry);
    state.captures += 1;
    state.eager_steps += 1;
    forward_telemetry.record_decode_capture();
    zen7_telemetry::record_decode_graph_capture();
    Ok(Some(warmup_logits))
}

/// Per-step inputs for an unpaged (`paged_attn_meta == None`) GGUF Metal decode-graph attempt.
pub(crate) struct GgufMetalUnpagedDecodeStep<'a> {
    pub(crate) input_ids: &'a Tensor,
    pub(crate) seqlen_offsets: &'a [usize],
    pub(crate) context_lens: &'a [(usize, usize)],
    pub(crate) model_supported: bool,
    pub(crate) draft_needs_target_hiddens: bool,
}

/// Attempts to satisfy an unpaged (`paged_attn_meta == None`) GGUF single-token Metal decode step
/// inside a pipelined `MetalGraphBatchGuard` scope (default `cap=64` dispatches per command buffer,
/// overridable via `METAL_GRAPH_MAX_COMPUTE_PER_BUFFER` / `ENGINE_GRAPH_MAX_COMPUTE_PER_BUFFER`).
///
/// Returns `Ok(None)` when ineligible (caller runs eager), `Ok(Some(logits))` when satisfied, or
/// `Err(err)` on failure (caller MUST call [`disable_gguf_metal_decode_graph`] and fall back to
/// eager).
pub(crate) fn try_gguf_metal_decode_graph_unpaged_forward<F>(
    state_mutex: &StdMutex<GgufMetalDecodeGraphState>,
    step: GgufMetalUnpagedDecodeStep<'_>,
    forward_telemetry: &AtomicForwardStepTelemetry,
    run_forward: F,
) -> hanzo_ml::Result<Option<Tensor>>
where
    F: FnOnce() -> hanzo_ml::Result<Tensor>,
{
    init_default_metal_graph_compute_budget();
    let (batch, q_len) = step.input_ids.dims2()?;
    if q_len != 1
        || step.seqlen_offsets.is_empty()
        || step.seqlen_offsets.iter().any(|&off| off == 0)
    {
        return Ok(None);
    }
    if !metal_decode_graphs_enabled()
        || !unpaged_metal_graph_batch_enabled()
        || !step.model_supported
        || !step.input_ids.device().is_metal()
    {
        return Ok(None);
    }
    if step.draft_needs_target_hiddens
        || step.seqlen_offsets.len() != batch
        || step.context_lens.len() != batch
    {
        return Ok(None);
    }
    let max_kv_len = step
        .seqlen_offsets
        .iter()
        .copied()
        .max()
        .unwrap_or(0)
        .saturating_add(1);
    if crate::attention::LsaConfig::global()
        .is_some_and(|lsa_cfg| lsa_cfg.active_for_seq_len(max_kv_len))
    {
        return Ok(None);
    }
    try_gguf_metal_decode_graph_unpaged_with_runner(
        state_mutex,
        step.input_ids.device(),
        forward_telemetry,
        run_forward,
    )
}

pub(crate) fn try_gguf_metal_decode_graph_unpaged_with_runner<F>(
    state_mutex: &StdMutex<GgufMetalDecodeGraphState>,
    device: &Device,
    forward_telemetry: &AtomicForwardStepTelemetry,
    run_forward: F,
) -> hanzo_ml::Result<Option<Tensor>>
where
    F: FnOnce() -> hanzo_ml::Result<Tensor>,
{
    let mut state = state_mutex.lock().expect("Metal graph mutex poisoned");
    if state.disabled {
        return Ok(None);
    }
    let is_warm = state.captures == 0;
    let logits = run_in_metal_graph_batch(device, run_forward)?;
    if is_warm {
        device.synchronize()?;
        state.captures += 1;
        forward_telemetry.record_decode_capture();
        zen7_telemetry::record_decode_graph_capture();
    } else {
        state.replays += 1;
        forward_telemetry.record_decode_replay();
        zen7_telemetry::record_decode_graph_replay(false);
    }
    Ok(Some(logits))
}

/// Fail-closed disable after any warm/replay error so the pipeline permanently falls back to
/// eager decode and can never surface stale logits.
pub(crate) fn disable_gguf_metal_decode_graph(
    state_mutex: &StdMutex<GgufMetalDecodeGraphState>,
    err: &hanzo_ml::Error,
) {
    let mut state = state_mutex.lock().expect("Metal graph mutex poisoned");
    if !state.disabled {
        warn!("GGUF Metal decode graphs disabled after warm/replay error: {err}");
    }
    state.disabled = true;
    state.entries.clear();
}

/// Log observed Metal decode-graph statistics and release cached buffer entries.
pub(crate) fn cleanup_gguf_metal_decode_graph(
    state_mutex: &StdMutex<GgufMetalDecodeGraphState>,
    model_name: &str,
    eligible: bool,
    single_seq_only: bool,
) {
    let mut state = state_mutex.lock().expect("Metal graph mutex poisoned");
    info!(
        "metal_decode_graph summary: model={} eligible={} enabled={} single_seq_only={} captures={} replays={} evictions={} eager_steps={} disabled={}",
        model_name,
        eligible,
        metal_decode_graphs_enabled(),
        single_seq_only,
        state.captures,
        state.replays,
        state.evictions,
        state.eager_steps,
        state.disabled,
    );
    state.entries.clear();
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex as StdMutex};

    use hanzo_ml::{Device, Tensor};

    use super::{
        disable_gguf_metal_decode_graph, try_gguf_metal_decode_graph_forward,
        GgufMetalDecodeGraphState, GgufMetalDecodeStep,
    };
    use crate::models::zen7_adapters::Zen7PersonalizationPin;
    use crate::pipeline::text_models_inputs_processor::PagedAttentionInputMetadata;
    use crate::pipeline::AtomicForwardStepTelemetry;

    fn make_metal_metadata(
        dev: &Device,
        slot: i64,
        ctx_len: u32,
        full_ctx_len: u32,
        bt_vals: &[u32],
        full_bt_vals: &[u32],
        sig: u64,
        full_sig: u64,
        decode_tok: u32,
    ) -> hanzo_ml::Result<PagedAttentionInputMetadata> {
        let loc = dev.location();
        let slot_t = Tensor::from_vec(vec![slot], (1,), dev)?;
        let ctx_t = Tensor::from_vec(vec![ctx_len], (1,), dev)?;
        let full_ctx_t = Tensor::from_vec(vec![full_ctx_len], (1,), dev)?;
        let bt_t = Tensor::from_vec(bt_vals.to_vec(), (1, bt_vals.len()), dev)?;
        let full_bt_t = Tensor::from_vec(full_bt_vals.to_vec(), (1, full_bt_vals.len()), dev)?;
        Ok(PagedAttentionInputMetadata {
            block_tables: Some(HashMap::from([(loc, bt_t)])),
            context_lens: Some(HashMap::from([(loc, ctx_t)])),
            block_size: Some(16),
            paged_context_lens_cpu: Some(vec![ctx_len as usize]),
            full_paged_context_lens_cpu: Some(vec![full_ctx_len as usize]),
            slot_mappings: HashMap::from([(loc, slot_t)]),
            max_context_len: Some(ctx_len as usize),
            full_block_tables: Some(HashMap::from([(loc, full_bt_t)])),
            full_context_lens: Some(HashMap::from([(loc, full_ctx_t)])),
            full_max_context_len: Some(full_ctx_len as usize),
            is_first_prompt_chunk: false,
            disable_cuda_graphs: false,
            paged_kv_indptr: None,
            paged_kv_indices: None,
            paged_kv_last_page_len: None,
            full_paged_kv_indptr: None,
            full_paged_kv_indices: None,
            full_paged_kv_last_page_len: None,
            paged_kv_q_indptr: None,
            paged_kv_qo_tile_indices: None,
            paged_kv_request_indices: None,
            paged_kv_tile_indices: None,
            paged_kv_o_indptr: None,
            paged_kv_chunk_size: None,
            paged_kv_block_valid_mask: None,
            block_table_signature: Some(vec![sig]),
            full_paged_kv_q_indptr: None,
            full_paged_kv_qo_tile_indices: None,
            full_paged_kv_request_indices: None,
            full_paged_kv_tile_indices: None,
            full_paged_kv_o_indptr: None,
            full_paged_kv_chunk_size: None,
            full_paged_kv_block_valid_mask: None,
            full_block_table_signature: Some(vec![full_sig]),
            rope_positions: None,
            num_cached_tokens: None,
            query_lens: None,
            cu_seqlens_q: None,
            cu_seqlens_kv: None,
            block_tables_row0_cpu: Some(Arc::new(bt_vals.iter().map(|&v| v as usize).collect())),
            full_block_tables_row0_cpu: Some(Arc::new(
                full_bt_vals.iter().map(|&v| v as usize).collect(),
            )),
            slot_real_lens_cpu: Some(vec![1]),
            block_tables_cpu: Some(Arc::new(vec![bt_vals.to_vec()])),
            full_block_tables_cpu: Some(Arc::new(vec![full_bt_vals.to_vec()])),
            decode_tokens_cpu: Some(vec![decode_tok]),
            recurrent_state_indices: None,
            qsa_decode_graph: None,
        })
    }

    #[test]
    fn gguf_metal_decode_graph_refreshes_full_and_windowed_metadata_in_place(
    ) -> hanzo_ml::Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let state = StdMutex::new(GgufMetalDecodeGraphState::default());
        let telemetry = AtomicForwardStepTelemetry::default();
        let loc = dev.location();

        // Step 1: warm entry (sliding window + full attention + n-gram embed + recurrent index).
        let ids1 = Tensor::from_vec(vec![42u32], (1, 1), &dev)?;
        let ngram1 = Tensor::from_vec(vec![1.5f32, -2.0f32], (1, 1, 2), &dev)?;
        let rec1 = Tensor::from_vec(vec![3u32], (1,), &dev)?;
        let meta1 =
            make_metal_metadata(&dev, 10, 11, 25, &[1, 0, 0, 0], &[1, 2, 0, 0], 100, 200, 42)?;
        let out1 = try_gguf_metal_decode_graph_forward(
            &state,
            GgufMetalDecodeStep {
                input_ids: &ids1,
                seqlen_offsets: &[10],
                context_lens: &[(0, 1)],
                metadata: &meta1,
                block_size: 16,
                model_supported: true,
                single_seq_only: false,
                draft_needs_target_hiddens: false,
                effective_passes: 1,
                passes: &[1],
                active_state_indices: Some(rec1),
                recurrent_slot: Some(3),
                pool_gen: 7,
                overlay_rev: 0,
                pers_pin: Zen7PersonalizationPin::none(1),
                ngram_embed: Some(ngram1),
            },
            &telemetry,
            |g_ids, g_ngram, g_meta| {
                let Device::Metal(metal_dev) = &dev else {
                    unreachable!();
                };
                assert!(metal_dev.is_graph_batch_active());
                assert_eq!(g_ids.to_vec2::<u32>()?, vec![vec![42]]);
                assert_eq!(
                    g_ngram.unwrap().flatten_all()?.to_vec1::<f32>()?,
                    vec![1.5, -2.0]
                );
                assert_eq!(g_meta.slot_mappings[&loc].to_vec1::<i64>()?, vec![10]);
                assert_eq!(
                    g_meta.context_lens.as_ref().unwrap()[&loc].to_vec1::<u32>()?,
                    vec![11]
                );
                assert_eq!(
                    g_meta.full_context_lens.as_ref().unwrap()[&loc].to_vec1::<u32>()?,
                    vec![25]
                );
                assert_eq!(
                    g_meta.rope_positions.as_ref().unwrap()[&loc].to_vec1::<u32>()?,
                    vec![10]
                );
                assert_eq!(
                    g_meta.recurrent_state_indices.as_ref().unwrap()[&loc].to_vec1::<u32>()?,
                    vec![3]
                );
                assert_eq!(g_meta.decode_tokens_cpu.as_deref(), Some(&[42u32][..]));
                Tensor::from_vec(vec![101.0f32], (1, 1), &dev)
            },
        )?;
        assert_eq!(out1.unwrap().flatten_all()?.to_vec1::<f32>()?, vec![101.0]);
        {
            let guard = state.lock().unwrap();
            assert_eq!(guard.captures, 1);
            assert_eq!(guard.replays, 0);
            assert_eq!(guard.entries.len(), 1);
        }

        // Step 2: same bucketed key, new token / slot / context_lens / full_context_lens /
        // block_tables / full_block_tables / rope_positions / ngram / recurrent index.
        let ids2 = Tensor::from_vec(vec![99u32], (1, 1), &dev)?;
        let ngram2 = Tensor::from_vec(vec![3.25f32, 4.5f32], (1, 1, 2), &dev)?;
        let rec2 = Tensor::from_vec(vec![5u32], (1,), &dev)?;
        let meta2 =
            make_metal_metadata(&dev, 11, 12, 26, &[1, 3, 0, 0], &[1, 2, 4, 0], 101, 201, 99)?;
        let out2 = try_gguf_metal_decode_graph_forward(
            &state,
            GgufMetalDecodeStep {
                input_ids: &ids2,
                seqlen_offsets: &[11],
                context_lens: &[(0, 1)],
                metadata: &meta2,
                block_size: 16,
                model_supported: true,
                single_seq_only: false,
                draft_needs_target_hiddens: false,
                effective_passes: 1,
                passes: &[1],
                active_state_indices: Some(rec2),
                recurrent_slot: Some(3),
                pool_gen: 7,
                overlay_rev: 0,
                pers_pin: Zen7PersonalizationPin::none(1),
                ngram_embed: Some(ngram2),
            },
            &telemetry,
            |g_ids, g_ngram, g_meta| {
                let Device::Metal(metal_dev) = &dev else {
                    unreachable!();
                };
                assert!(metal_dev.is_graph_batch_active());
                assert_eq!(g_ids.to_vec2::<u32>()?, vec![vec![99]]);
                assert_eq!(
                    g_ngram.unwrap().flatten_all()?.to_vec1::<f32>()?,
                    vec![3.25, 4.5]
                );
                assert_eq!(g_meta.slot_mappings[&loc].to_vec1::<i64>()?, vec![11]);
                assert_eq!(
                    g_meta.context_lens.as_ref().unwrap()[&loc].to_vec1::<u32>()?,
                    vec![12]
                );
                assert_eq!(
                    g_meta.full_context_lens.as_ref().unwrap()[&loc].to_vec1::<u32>()?,
                    vec![26]
                );
                assert_eq!(
                    g_meta.block_tables.as_ref().unwrap()[&loc].to_vec2::<u32>()?,
                    vec![vec![1, 3, 0, 0]]
                );
                assert_eq!(
                    g_meta.full_block_tables.as_ref().unwrap()[&loc].to_vec2::<u32>()?,
                    vec![vec![1, 2, 4, 0]]
                );
                assert_eq!(
                    g_meta.rope_positions.as_ref().unwrap()[&loc].to_vec1::<u32>()?,
                    vec![11]
                );
                assert_eq!(
                    g_meta.recurrent_state_indices.as_ref().unwrap()[&loc].to_vec1::<u32>()?,
                    vec![5]
                );
                // CPU mirrors must also reflect live step 2 (never stale warmup step 1).
                assert_eq!(g_meta.decode_tokens_cpu.as_deref(), Some(&[99u32][..]));
                assert_eq!(
                    g_meta.paged_context_lens_cpu.as_deref(),
                    Some(&[12usize][..])
                );
                assert_eq!(
                    g_meta.full_paged_context_lens_cpu.as_deref(),
                    Some(&[26usize][..])
                );
                Tensor::from_vec(vec![202.0f32], (1, 1), &dev)
            },
        )?;
        assert_eq!(out2.unwrap().flatten_all()?.to_vec1::<f32>()?, vec![202.0]);
        if let Device::Metal(metal_dev) = &dev {
            assert!(!metal_dev.is_graph_batch_active());
        }
        {
            let guard = state.lock().unwrap();
            assert_eq!(guard.captures, 1);
            assert_eq!(guard.replays, 1);
            assert_eq!(guard.entries.len(), 1);
        }
        Ok(())
    }

    #[test]
    fn gguf_metal_decode_graph_fails_closed_on_replay_error() -> hanzo_ml::Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let state = StdMutex::new(GgufMetalDecodeGraphState::default());
        let telemetry = AtomicForwardStepTelemetry::default();
        let ids = Tensor::from_vec(vec![7u32], (1, 1), &dev)?;
        let meta = make_metal_metadata(&dev, 1, 2, 2, &[0, 0], &[0, 0], 1, 1, 7)?;

        // Warm succeeds.
        let warm = try_gguf_metal_decode_graph_forward(
            &state,
            GgufMetalDecodeStep {
                input_ids: &ids,
                seqlen_offsets: &[1],
                context_lens: &[(0, 1)],
                metadata: &meta,
                block_size: 16,
                model_supported: true,
                single_seq_only: true,
                draft_needs_target_hiddens: false,
                effective_passes: 1,
                passes: &[1],
                active_state_indices: None,
                recurrent_slot: None,
                pool_gen: 0,
                overlay_rev: 0,
                pers_pin: Zen7PersonalizationPin::none(0),
                ngram_embed: None,
            },
            &telemetry,
            |_, _, _| Tensor::from_vec(vec![1.0f32], (1, 1), &dev),
        )?;
        assert!(warm.is_some());

        // Replay returns an error -> caller disables graph; subsequent step returns Ok(None).
        let err = try_gguf_metal_decode_graph_forward(
            &state,
            GgufMetalDecodeStep {
                input_ids: &ids,
                seqlen_offsets: &[2],
                context_lens: &[(0, 1)],
                metadata: &meta,
                block_size: 16,
                model_supported: true,
                single_seq_only: true,
                draft_needs_target_hiddens: false,
                effective_passes: 1,
                passes: &[1],
                active_state_indices: None,
                recurrent_slot: None,
                pool_gen: 0,
                overlay_rev: 0,
                pers_pin: Zen7PersonalizationPin::none(0),
                ngram_embed: None,
            },
            &telemetry,
            |_, _, _| hanzo_ml::bail!("simulated metal replay error"),
        )
        .expect_err("replay error must propagate for fail-closed disable");
        disable_gguf_metal_decode_graph(&state, &err);
        if let Device::Metal(metal_dev) = &dev {
            assert!(!metal_dev.is_graph_batch_active());
        }

        {
            let guard = state.lock().unwrap();
            assert!(guard.disabled);
            assert!(guard.entries.is_empty());
        }

        // Subsequent step returns Ok(None) so caller runs eager without calling run_forward.
        let mut called = false;
        let next = try_gguf_metal_decode_graph_forward(
            &state,
            GgufMetalDecodeStep {
                input_ids: &ids,
                seqlen_offsets: &[3],
                context_lens: &[(0, 1)],
                metadata: &meta,
                block_size: 16,
                model_supported: true,
                single_seq_only: true,
                draft_needs_target_hiddens: false,
                effective_passes: 1,
                passes: &[1],
                active_state_indices: None,
                recurrent_slot: None,
                pool_gen: 0,
                overlay_rev: 0,
                pers_pin: Zen7PersonalizationPin::none(0),
                ngram_embed: None,
            },
            &telemetry,
            |_, _, _| {
                called = true;
                Tensor::from_vec(vec![0.0f32], (1, 1), &dev)
            },
        )?;
        assert!(next.is_none());
        assert!(!called);
        Ok(())
    }

    #[test]
    fn gguf_metal_decode_graph_evicts_on_pool_or_personalization_gen_change() -> hanzo_ml::Result<()>
    {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let state = StdMutex::new(GgufMetalDecodeGraphState::default());
        let telemetry = AtomicForwardStepTelemetry::default();
        let ids = Tensor::from_vec(vec![5u32], (1, 1), &dev)?;
        let meta = make_metal_metadata(&dev, 0, 1, 1, &[0], &[0], 1, 1, 5)?;

        let _ = try_gguf_metal_decode_graph_forward(
            &state,
            GgufMetalDecodeStep {
                input_ids: &ids,
                seqlen_offsets: &[0],
                context_lens: &[(0, 1)],
                metadata: &meta,
                block_size: 16,
                model_supported: true,
                single_seq_only: false,
                draft_needs_target_hiddens: false,
                effective_passes: 1,
                passes: &[1],
                active_state_indices: None,
                recurrent_slot: Some(0),
                pool_gen: 1,
                overlay_rev: 0,
                pers_pin: Zen7PersonalizationPin::none(10),
                ngram_embed: None,
            },
            &telemetry,
            |_, _, _| Tensor::from_vec(vec![1.0f32], (1, 1), &dev),
        )?;
        assert_eq!(state.lock().unwrap().entries.len(), 1);

        // New personalization generation invalidates the prior entry and warms fresh.
        let _ = try_gguf_metal_decode_graph_forward(
            &state,
            GgufMetalDecodeStep {
                input_ids: &ids,
                seqlen_offsets: &[1],
                context_lens: &[(0, 1)],
                metadata: &meta,
                block_size: 16,
                model_supported: true,
                single_seq_only: false,
                draft_needs_target_hiddens: false,
                effective_passes: 1,
                passes: &[1],
                active_state_indices: None,
                recurrent_slot: Some(0),
                pool_gen: 1,
                overlay_rev: 0,
                pers_pin: Zen7PersonalizationPin::none(11),
                ngram_embed: None,
            },
            &telemetry,
            |_, _, _| Tensor::from_vec(vec![2.0f32], (1, 1), &dev),
        )?;
        let guard = state.lock().unwrap();
        assert_eq!(guard.captures, 2);
        assert_eq!(guard.replays, 0);
        assert_eq!(guard.entries.len(), 1);
        assert_eq!(guard.entries[0].key.personalization_gen(), 11);
        Ok(())
    }

    #[test]
    fn gguf_metal_decode_graph_unpaged_activates_skips_prefill_and_fails_closed(
    ) -> hanzo_ml::Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let state = StdMutex::new(GgufMetalDecodeGraphState::default());
        let telemetry = AtomicForwardStepTelemetry::default();
        let ids = Tensor::from_vec(vec![7u32], (1, 1), &dev)?;

        // Offset 0 (prefill) must skip unpaged Metal decode graph.
        let mut called = false;
        let prefill = super::try_gguf_metal_decode_graph_unpaged_forward(
            &state,
            super::GgufMetalUnpagedDecodeStep {
                input_ids: &ids,
                seqlen_offsets: &[0],
                context_lens: &[(0, 1)],
                model_supported: true,
                draft_needs_target_hiddens: false,
            },
            &telemetry,
            || {
                called = true;
                Tensor::from_vec(vec![0.0f32], (1, 1), &dev)
            },
        )?;
        assert!(prefill.is_none());
        assert!(!called);

        // Steady-state unpaged decode (offset > 0) enters MetalGraphBatchGuard.
        for step in 1..=3u32 {
            let out = super::try_gguf_metal_decode_graph_unpaged_forward(
                &state,
                super::GgufMetalUnpagedDecodeStep {
                    input_ids: &ids,
                    seqlen_offsets: &[step as usize],
                    context_lens: &[(0, 1)],
                    model_supported: true,
                    draft_needs_target_hiddens: false,
                },
                &telemetry,
                || {
                    let Device::Metal(metal_dev) = &dev else {
                        unreachable!();
                    };
                    assert!(metal_dev.is_graph_batch_active());
                    Tensor::from_vec(vec![step as f32], (1, 1), &dev)
                },
            )?
            .expect("unpaged GGUF Metal decode must enter MetalGraphBatchGuard");
            assert_eq!(out.flatten_all()?.to_vec1::<f32>()?, vec![step as f32]);
        }
        {
            let guard = state.lock().unwrap();
            assert_eq!(guard.captures, 1);
            assert_eq!(guard.replays, 2);
        }

        // Error propagates, RAII guard restores normal batching, and disable fails closed.
        let err = super::try_gguf_metal_decode_graph_unpaged_forward(
            &state,
            super::GgufMetalUnpagedDecodeStep {
                input_ids: &ids,
                seqlen_offsets: &[4],
                context_lens: &[(0, 1)],
                model_supported: true,
                draft_needs_target_hiddens: false,
            },
            &telemetry,
            || hanzo_ml::bail!("simulated unpaged gguf Metal error"),
        )
        .expect_err("error must propagate");
        disable_gguf_metal_decode_graph(&state, &err);
        if let Device::Metal(metal_dev) = &dev {
            assert!(!metal_dev.is_graph_batch_active());
        }
        let after = super::try_gguf_metal_decode_graph_unpaged_forward(
            &state,
            super::GgufMetalUnpagedDecodeStep {
                input_ids: &ids,
                seqlen_offsets: &[5],
                context_lens: &[(0, 1)],
                model_supported: true,
                draft_needs_target_hiddens: false,
            },
            &telemetry,
            || unreachable!("disabled GGUF unpaged Metal graph must return Ok(None)"),
        )?;
        assert!(after.is_none());
        assert!(state.lock().unwrap().disabled);
        Ok(())
    }
}
