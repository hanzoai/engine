//! Metal decode-graph state, warm/replay runner, and fail-closed fallback for
//! [`crate::pipeline::MultimodalPipeline`].
//!
//! Mirrors the CUDA text-decode graph path in `pipeline/multimodal.rs` while keeping all
//! Metal-specific state and buffer-refresh logic in a focused sibling module.

use std::sync::Mutex as StdMutex;

use hanzo_ml::{Device, Tensor, Var};
use tracing::{info, warn};

use crate::pipeline::metal_graph::{
    metal_decode_graphs_enabled, run_in_metal_graph_batch, MetalDecodeGraphKey,
    MetalDecodeGraphMetadataBuffers, METAL_DECODE_GRAPH_CACHE_CAPACITY,
};
use crate::pipeline::text_models_inputs_processor::{FlashParams, PagedAttentionInputMetadata};
use crate::pipeline::{
    AtomicForwardStepTelemetry, EitherCache, ModelForwardContext, MultimodalModel,
};

#[derive(Default)]
pub(crate) struct MultimodalMetalDecodeGraphState {
    pub(crate) entries: Vec<MultimodalMetalDecodeGraphEntry>,
    pub(crate) disabled: bool,
    pub(crate) captures: u64,
    pub(crate) replays: u64,
    pub(crate) evictions: u64,
    pub(crate) eager_steps: u64,
}

pub(crate) struct MultimodalMetalDecodeGraphEntry {
    pub(crate) key: MetalDecodeGraphKey,
    pub(crate) input_ids: Var,
    pub(crate) metadata_buffers: MetalDecodeGraphMetadataBuffers,
    /// Owns the rebound metadata pointing at the stable Metal `Var` buffers.
    /// CPU mirror fields are refreshed in place on every replay step via `refresh_for_step`.
    pub(crate) metadata: PagedAttentionInputMetadata,
}

/// Returns whether a multimodal model + device topology is eligible for Metal text-decode graphs.
pub(crate) fn multimodal_metal_decode_graph_eligible(
    model_supports_metal_graphs: bool,
    unique_device_count: usize,
) -> bool {
    unique_device_count <= 1 && model_supports_metal_graphs
}

/// Safe pipelined command-buffer dispatch budget for unpaged Metal multimodal decode graphs.
///
/// Full 24+ layer VLM decode emits ~700+ Metal dispatches per token. Holding all of them inside
/// `hanzo-ml`'s 4096-dispatch graph command buffer delays GPU start until the entire forward
/// finishes encoding (~4.5 ms idle bubble on M1 Max, dropping Zen 6 Nano 0.8B BF16 from
/// ~103 tok/s to ~78 tok/s). Using a pipelined 64-dispatch budget overlaps CPU encoding with
/// GPU execution and flushes the tail buffer cleanly at scope exit (+6.2% decode tok/s on M1 Max,
/// 2.6x lower variance). Overridable via `METAL_GRAPH_MAX_COMPUTE_PER_BUFFER` (`1..=128` enables
/// with a custom budget; `0` or `>128` disables unpaged Metal graph batching).
pub(crate) const DEFAULT_UNPAGED_METAL_GRAPH_MAX_COMPUTE_PER_BUFFER: usize = 64;

/// Ensures `METAL_GRAPH_MAX_COMPUTE_PER_BUFFER` defaults to the pipelined `64`-dispatch budget
/// before `Device::new_metal(...)` initializes `hanzo-ml`'s `Commands`, unless the caller has
/// explicitly configured `METAL_GRAPH_MAX_COMPUTE_PER_BUFFER`.
#[cfg(not(test))]
pub(crate) fn init_default_metal_graph_compute_budget() {
    static INIT: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    INIT.get_or_init(|| {
        let needs_default = match std::env::var("METAL_GRAPH_MAX_COMPUTE_PER_BUFFER") {
            Err(_) => true,
            Ok(v) => v.trim().is_empty(),
        };
        if needs_default {
            std::env::set_var(
                "METAL_GRAPH_MAX_COMPUTE_PER_BUFFER",
                DEFAULT_UNPAGED_METAL_GRAPH_MAX_COMPUTE_PER_BUFFER.to_string(),
            );
        }
    });
}

/// Returns whether unpaged multimodal decode (default on Apple Silicon when PagedAttention is
/// off) should enter a `MetalGraphBatchGuard` scope.
///
/// Defaults to enabled with the pipelined `64`-dispatch command-buffer budget unless
/// `METAL_GRAPH_MAX_COMPUTE_PER_BUFFER` is explicitly set to `0` or `>128`.
fn unpaged_metal_graph_batch_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        parse_unpaged_metal_graph_batch_cap(
            std::env::var("METAL_GRAPH_MAX_COMPUTE_PER_BUFFER")
                .ok()
                .as_deref(),
        )
    })
}

fn parse_unpaged_metal_graph_batch_cap(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        None | Some("") => true,
        Some(v) => v
            .parse::<usize>()
            .ok()
            .is_some_and(|cap| (1..=128).contains(&cap)),
    }
}

/// Attempts to satisfy a multimodal text-decode step (`pixel_values.is_none()`) via the Metal
/// decode-graph cache.
///
/// Returns `Ok(None)` when ineligible (caller runs eager), `Ok(Some(logits))` when satisfied via
/// warm or replay, or `Err(err)` on buffer refresh / forward failure (caller MUST call
/// [`disable_multimodal_metal_decode_graph`] and fall back to eager).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_multimodal_metal_decode_graph_forward(
    state_mutex: &StdMutex<MultimodalMetalDecodeGraphState>,
    model: &(dyn MultimodalModel + Send + Sync),
    unique_device_count: usize,
    block_size: Option<usize>,
    input_ids: &Tensor,
    seqlen_offsets: &[usize],
    context_lens: &[(usize, usize)],
    position_ids: &[usize],
    paged_attn_meta: Option<(Vec<(Tensor, Tensor)>, &PagedAttentionInputMetadata)>,
    flash_meta: &FlashParams,
    forward_telemetry: &AtomicForwardStepTelemetry,
) -> hanzo_ml::Result<Option<Tensor>> {
    if !metal_decode_graphs_enabled()
        || !multimodal_metal_decode_graph_eligible(
            model.supports_metal_decode_graphs(),
            unique_device_count,
        )
    {
        return Ok(None);
    }
    if model.has_speculative_proposer() {
        return Ok(None);
    }
    let (batch, q_len) = input_ids.dims2()?;
    if q_len != 1
        || seqlen_offsets.len() != batch
        || context_lens.len() != batch
        || position_ids.len() != batch
        || !input_ids.device().is_metal()
    {
        return Ok(None);
    }
    let Some((kv_cache, metadata)) = paged_attn_meta else {
        // Non-paged Metal decode (default on Apple Silicon when PagedAttention is off):
        // require every sequence to be past prompt prefill (`offset > 0`) and a pipelined
        // `METAL_GRAPH_MAX_COMPUTE_PER_BUFFER` cap (`1..=128`) so deep 24+ layer forwards
        // overlap CPU encoding with GPU execution instead of stalling behind a 4096-dispatch CB.
        if !unpaged_metal_graph_batch_enabled()
            || seqlen_offsets.is_empty()
            || seqlen_offsets.iter().any(|&off| off == 0)
        {
            return Ok(None);
        }
        let max_kv_len = seqlen_offsets
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .saturating_add(1);
        if let Some(ref lsa_cfg) = crate::attention::LsaConfig::global() {
            if lsa_cfg.active_for_seq_len(max_kv_len) {
                return Ok(None);
            }
        }
        return try_multimodal_metal_decode_graph_unpaged_with_runner(
            state_mutex,
            input_ids.device(),
            forward_telemetry,
            || {
                let mut ctx = ModelForwardContext::new(
                    seqlen_offsets,
                    context_lens,
                    position_ids,
                    None,
                    flash_meta,
                );
                model.forward(
                    input_ids,
                    None,
                    model.default_model_specific_args(input_ids),
                    &mut ctx,
                )
            },
        );
    };
    let max_kv_len = metadata.max_context_len.unwrap_or_else(|| {
        seqlen_offsets
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .saturating_add(1)
    });
    if let Some(ref lsa_cfg) = crate::attention::LsaConfig::global() {
        if lsa_cfg.active_for_seq_len(max_kv_len) {
            return Ok(None);
        }
    }
    if metadata.is_first_prompt_chunk
        || metadata.disable_cuda_graphs
        || metadata.num_cached_tokens.is_some()
    {
        return Ok(None);
    }
    let Some(block_size) = block_size else {
        return Ok(None);
    };
    let (recurrent_slot, pool_gen, active_state_indices) = match model.cache() {
        EitherCache::Hybrid(hybrid) => {
            let guard = hybrid.lock().expect("Hybrid cache mutex poisoned");
            let pool_gen = guard.recurrent_pool_generation();
            let slot = guard
                .state_indices_host()
                .filter(|slots| slots.len() == 1)
                .map(|slots| slots[0] as usize);
            let active_indices = if batch > 1 {
                guard.state_indices().cloned()
            } else {
                None
            };
            (slot, pool_gen, active_indices)
        }
        _ => (None, 0, None),
    };
    try_multimodal_metal_decode_graph_with_runner(
        state_mutex,
        input_ids,
        seqlen_offsets,
        metadata,
        block_size,
        recurrent_slot,
        pool_gen,
        active_state_indices.as_ref(),
        forward_telemetry,
        |graph_input_ids, bound_metadata| {
            let mut ctx = ModelForwardContext::new(
                seqlen_offsets,
                context_lens,
                position_ids,
                Some((kv_cache.as_slice(), bound_metadata)),
                flash_meta,
            );
            model.forward(
                graph_input_ids,
                None,
                model.default_model_specific_args(graph_input_ids),
                &mut ctx,
            )
        },
    )
}

fn try_multimodal_metal_decode_graph_unpaged_with_runner<F>(
    state_mutex: &StdMutex<MultimodalMetalDecodeGraphState>,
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
    } else {
        state.replays += 1;
        forward_telemetry.record_decode_replay();
    }
    Ok(Some(logits))
}

#[allow(clippy::too_many_arguments)]
fn try_multimodal_metal_decode_graph_with_runner<F>(
    state_mutex: &StdMutex<MultimodalMetalDecodeGraphState>,
    input_ids: &Tensor,
    seqlen_offsets: &[usize],
    metadata: &PagedAttentionInputMetadata,
    block_size: usize,
    recurrent_slot: Option<usize>,
    pool_gen: u64,
    active_state_indices: Option<&Tensor>,
    forward_telemetry: &AtomicForwardStepTelemetry,
    run_forward: F,
) -> hanzo_ml::Result<Option<Tensor>>
where
    F: FnOnce(&Tensor, &PagedAttentionInputMetadata) -> hanzo_ml::Result<Tensor>,
{
    let key = MetalDecodeGraphKey::new(input_ids, metadata, block_size)?
        .with_recurrent_slot(recurrent_slot)
        .with_recurrent_pool_gen(pool_gen);
    let mut state = state_mutex.lock().expect("Metal graph mutex poisoned");
    // Drop cached entries tied to a reallocated recurrent pool generation.
    state
        .entries
        .retain(|entry| entry.key.recurrent_pool_gen() == pool_gen);
    if state.disabled {
        return Ok(None);
    }

    if let Some(pos) = state.entries.iter().position(|entry| entry.key == key) {
        let mut entry = state.entries.remove(pos);
        entry.input_ids.set(input_ids)?;
        entry.metadata_buffers.refresh_for_step(
            &mut entry.metadata,
            metadata,
            seqlen_offsets,
            active_state_indices,
        )?;
        let graph_input_ids = entry.input_ids.as_detached_tensor();
        let logits = run_in_metal_graph_batch(input_ids.device(), || {
            run_forward(&graph_input_ids, &entry.metadata)
        })?;
        forward_telemetry.record_decode_replay();
        state.replays += 1;
        state.entries.push(entry);
        return Ok(Some(logits));
    }

    let Device::Metal(_) = input_ids.device() else {
        return Ok(None);
    };
    let warm_input_ids = Var::from_tensor(input_ids)?;
    let (metadata_buffers, bound_metadata) = MetalDecodeGraphMetadataBuffers::new_with_recurrent(
        metadata,
        seqlen_offsets,
        block_size,
        active_state_indices,
    )?;
    let entry = MultimodalMetalDecodeGraphEntry {
        key,
        input_ids: warm_input_ids,
        metadata_buffers,
        metadata: bound_metadata,
    };
    let graph_input_ids = entry.input_ids.as_detached_tensor();
    let warmup_logits = run_in_metal_graph_batch(input_ids.device(), || {
        run_forward(&graph_input_ids, &entry.metadata)
    })?;
    input_ids.device().synchronize()?;

    if state.entries.len() >= METAL_DECODE_GRAPH_CACHE_CAPACITY {
        state.entries.remove(0);
        state.evictions += 1;
    }
    state.entries.push(entry);
    state.captures += 1;
    state.eager_steps += 1;
    forward_telemetry.record_decode_capture();
    Ok(Some(warmup_logits))
}

/// Fail-closed disable after any warm/replay error so the multimodal pipeline permanently falls
/// back to eager decode.
pub(crate) fn disable_multimodal_metal_decode_graph(
    state_mutex: &StdMutex<MultimodalMetalDecodeGraphState>,
    err: &hanzo_ml::Error,
) {
    let mut state = state_mutex.lock().expect("Metal graph mutex poisoned");
    if !state.disabled {
        warn!("Multimodal Metal decode graphs disabled after warm/replay error: {err}");
    }
    state.disabled = true;
    state.entries.clear();
}

/// Log observed multimodal Metal decode-graph statistics and release cached buffer entries.
pub(crate) fn cleanup_multimodal_metal_decode_graph(
    state_mutex: &StdMutex<MultimodalMetalDecodeGraphState>,
    model_id: &str,
    eligible: bool,
) {
    let mut state = state_mutex.lock().expect("Metal graph mutex poisoned");
    info!(
        "multimodal metal_decode_graph summary: model={} eligible={} enabled={} captures={} replays={} evictions={} eager_steps={} disabled={}",
        model_id,
        eligible,
        metal_decode_graphs_enabled(),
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
        disable_multimodal_metal_decode_graph, multimodal_metal_decode_graph_eligible,
        try_multimodal_metal_decode_graph_with_runner, MultimodalMetalDecodeGraphState,
    };
    use crate::pipeline::text_models_inputs_processor::PagedAttentionInputMetadata;
    use crate::pipeline::AtomicForwardStepTelemetry;

    fn make_vlm_metadata(
        dev: &Device,
        slot: i64,
        ctx_len: u32,
        full_ctx_len: u32,
        bt: &[u32],
        full_bt: &[u32],
        sig: u64,
    ) -> hanzo_ml::Result<PagedAttentionInputMetadata> {
        let loc = dev.location();
        Ok(PagedAttentionInputMetadata {
            block_tables: Some(HashMap::from([(
                loc,
                Tensor::from_vec(bt.to_vec(), (1, bt.len()), dev)?,
            )])),
            context_lens: Some(HashMap::from([(
                loc,
                Tensor::from_vec(vec![ctx_len], (1,), dev)?,
            )])),
            block_size: Some(16),
            paged_context_lens_cpu: Some(vec![ctx_len as usize]),
            full_paged_context_lens_cpu: Some(vec![full_ctx_len as usize]),
            slot_mappings: HashMap::from([(loc, Tensor::from_vec(vec![slot], (1,), dev)?)]),
            max_context_len: Some(ctx_len as usize),
            full_block_tables: Some(HashMap::from([(
                loc,
                Tensor::from_vec(full_bt.to_vec(), (1, full_bt.len()), dev)?,
            )])),
            full_context_lens: Some(HashMap::from([(
                loc,
                Tensor::from_vec(vec![full_ctx_len], (1,), dev)?,
            )])),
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
            full_block_table_signature: Some(vec![sig]),
            rope_positions: None,
            num_cached_tokens: None,
            query_lens: None,
            cu_seqlens_q: None,
            cu_seqlens_kv: None,
            block_tables_row0_cpu: Some(Arc::new(bt.iter().map(|&v| v as usize).collect())),
            full_block_tables_row0_cpu: Some(Arc::new(
                full_bt.iter().map(|&v| v as usize).collect(),
            )),
            slot_real_lens_cpu: Some(vec![1]),
            block_tables_cpu: Some(Arc::new(vec![bt.to_vec()])),
            full_block_tables_cpu: Some(Arc::new(vec![full_bt.to_vec()])),
            decode_tokens_cpu: None,
            recurrent_state_indices: None,
            qsa_decode_graph: None,
        })
    }

    #[test]
    fn multimodal_metal_decode_graph_eligibility_requires_opt_in_and_single_device() {
        assert!(!multimodal_metal_decode_graph_eligible(false, 1));
        assert!(!multimodal_metal_decode_graph_eligible(true, 2));
        assert!(multimodal_metal_decode_graph_eligible(true, 1));
        assert!(multimodal_metal_decode_graph_eligible(true, 0));
    }

    #[test]
    fn multimodal_metal_decode_graph_warms_replays_and_fails_closed() -> hanzo_ml::Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let loc = dev.location();
        let state = StdMutex::new(MultimodalMetalDecodeGraphState::default());
        let telemetry = AtomicForwardStepTelemetry::default();

        // Warm step (e.g. Gemma3/4 sliding + global attention).
        let ids1 = Tensor::from_vec(vec![11u32], (1, 1), &dev)?;
        let meta1 = make_vlm_metadata(&dev, 20, 21, 50, &[0, 1], &[0, 1, 2, 3], 10)?;
        let out1 = try_multimodal_metal_decode_graph_with_runner(
            &state,
            &ids1,
            &[20],
            &meta1,
            16,
            None,
            0,
            None,
            &telemetry,
            |g_ids, g_meta| {
                let Device::Metal(metal_dev) = &dev else {
                    unreachable!();
                };
                assert!(metal_dev.is_graph_batch_active());
                assert_eq!(g_ids.to_vec2::<u32>()?, vec![vec![11]]);
                assert_eq!(
                    g_meta.context_lens.as_ref().unwrap()[&loc].to_vec1::<u32>()?,
                    vec![21]
                );
                assert_eq!(
                    g_meta.full_context_lens.as_ref().unwrap()[&loc].to_vec1::<u32>()?,
                    vec![50]
                );
                assert_eq!(
                    g_meta.rope_positions.as_ref().unwrap()[&loc].to_vec1::<u32>()?,
                    vec![20]
                );
                Tensor::from_vec(vec![1.0f32], (1, 1), &dev)
            },
        )?;
        assert_eq!(out1.unwrap().flatten_all()?.to_vec1::<f32>()?, vec![1.0]);

        // Replay step refreshes buffers + CPU mirrors in place.
        let ids2 = Tensor::from_vec(vec![22u32], (1, 1), &dev)?;
        let meta2 = make_vlm_metadata(&dev, 21, 22, 51, &[0, 2], &[0, 1, 2, 4], 11)?;
        let out2 = try_multimodal_metal_decode_graph_with_runner(
            &state,
            &ids2,
            &[21],
            &meta2,
            16,
            None,
            0,
            None,
            &telemetry,
            |g_ids, g_meta| {
                let Device::Metal(metal_dev) = &dev else {
                    unreachable!();
                };
                assert!(metal_dev.is_graph_batch_active());
                assert_eq!(g_ids.to_vec2::<u32>()?, vec![vec![22]]);
                assert_eq!(g_meta.slot_mappings[&loc].to_vec1::<i64>()?, vec![21]);
                assert_eq!(
                    g_meta.context_lens.as_ref().unwrap()[&loc].to_vec1::<u32>()?,
                    vec![22]
                );
                assert_eq!(
                    g_meta.full_context_lens.as_ref().unwrap()[&loc].to_vec1::<u32>()?,
                    vec![51]
                );
                assert_eq!(
                    g_meta.full_block_tables.as_ref().unwrap()[&loc].to_vec2::<u32>()?,
                    vec![vec![0, 1, 2, 4]]
                );
                assert_eq!(
                    g_meta.rope_positions.as_ref().unwrap()[&loc].to_vec1::<u32>()?,
                    vec![21]
                );
                assert_eq!(
                    g_meta.paged_context_lens_cpu.as_deref(),
                    Some(&[22usize][..])
                );
                assert_eq!(
                    g_meta.full_paged_context_lens_cpu.as_deref(),
                    Some(&[51usize][..])
                );
                Tensor::from_vec(vec![2.0f32], (1, 1), &dev)
            },
        )?;
        assert_eq!(out2.unwrap().flatten_all()?.to_vec1::<f32>()?, vec![2.0]);
        {
            let guard = state.lock().unwrap();
            assert_eq!(guard.captures, 1);
            assert_eq!(guard.replays, 1);
        }

        // Fail-closed on error.
        let err = try_multimodal_metal_decode_graph_with_runner(
            &state,
            &ids2,
            &[22],
            &meta2,
            16,
            None,
            0,
            None,
            &telemetry,
            |_, _| hanzo_ml::bail!("simulated multimodal metal replay failure"),
        )
        .expect_err("error must propagate");
        disable_multimodal_metal_decode_graph(&state, &err);
        if let Device::Metal(metal_dev) = &dev {
            assert!(!metal_dev.is_graph_batch_active());
        }
        let after = try_multimodal_metal_decode_graph_with_runner(
            &state,
            &ids2,
            &[23],
            &meta2,
            16,
            None,
            0,
            None,
            &telemetry,
            |_, _| unreachable!("disabled graph must return Ok(None)"),
        )?;
        assert!(after.is_none());
        assert!(state.lock().unwrap().disabled);
        Ok(())
    }

    #[test]
    fn multimodal_metal_decode_graph_qwen35_hybrid_recurrent_parity_and_pool_gen_eviction(
    ) -> hanzo_ml::Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        assert!(multimodal_metal_decode_graph_eligible(
            crate::pipeline::metal_graph::zen6_metal_decode_graphs_enabled(),
            1
        ));
        assert!(!multimodal_metal_decode_graph_eligible(
            crate::pipeline::metal_graph::zen6_metal_decode_graphs_enabled(),
            2
        ));

        let loc = dev.location();
        let state = StdMutex::new(MultimodalMetalDecodeGraphState::default());
        let telemetry = AtomicForwardStepTelemetry::default();

        // Synthetic Qwen3.5-style decode forward: maps token + MRoPE position into 16-vocab logits
        // so any stale input_ids / rope_positions / recurrent_slot immediately breaks parity.
        let synthetic_step = |ids: &Tensor, rope_pos: &Tensor| -> hanzo_ml::Result<Tensor> {
            let mrope = crate::vision_models::qwen3_5::decode_mrope_position_ids(rope_pos, None)?;
            let t_pos = mrope.narrow(0, 0, 1)?.reshape((1, 1))?;
            let combined =
                (ids.to_dtype(hanzo_ml::DType::F32)? + t_pos.to_dtype(hanzo_ml::DType::F32)?)?;
            let ramp = Tensor::arange(0f32, 16f32, &dev)?.reshape((1, 16))?;
            let scores = (combined.broadcast_mul(&ramp)?).sin()?;
            scores.to_dtype(hanzo_ml::DType::BF16)
        };

        for (step_idx, (tok, offset, pool_gen)) in
            [(7u32, 512usize, 1u64), (13, 513, 1), (19, 514, 2)]
                .into_iter()
                .enumerate()
        {
            let ids = Tensor::from_vec(vec![tok], (1, 1), &dev)?;
            let meta = make_vlm_metadata(
                &dev,
                offset as i64,
                (offset + 1) as u32,
                (offset + 1) as u32,
                &[0, 1],
                &[0, 1],
                100,
            )?;
            let eager_rp = Tensor::from_vec(vec![offset as u32], (1,), &dev)?;
            let eager_logits = synthetic_step(&ids, &eager_rp)?;
            let eager_top1 = crate::sampler_metal::metal_top1_batched(&eager_logits)?[0].token_id;

            let graph_logits = try_multimodal_metal_decode_graph_with_runner(
                &state,
                &ids,
                &[offset],
                &meta,
                16,
                Some(0),
                pool_gen,
                None,
                &telemetry,
                |g_ids, g_meta| {
                    let Device::Metal(metal_dev) = &dev else {
                        unreachable!();
                    };
                    assert!(metal_dev.is_graph_batch_active());
                    let rp = &g_meta.rope_positions.as_ref().unwrap()[&loc];
                    synthetic_step(g_ids, rp)
                },
            )?
            .expect("Qwen3.5 hybrid single-token decode must use Metal decode graph");

            let graph_top1 = crate::sampler_metal::metal_top1_batched(&graph_logits)?[0].token_id;
            assert_eq!(
                graph_top1, eager_top1,
                "step {step_idx} greedy token parity"
            );
            assert_eq!(
                graph_logits
                    .to_dtype(hanzo_ml::DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?,
                eager_logits
                    .to_dtype(hanzo_ml::DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?,
                "step {step_idx} exact logit parity"
            );
        }

        let guard = state.lock().unwrap();
        // Step 0 captured (pool_gen=1), step 1 replayed (pool_gen=1), step 2 evicted & re-captured (pool_gen=2).
        assert_eq!(guard.captures, 2);
        assert_eq!(guard.replays, 1);
        assert_eq!(guard.entries.len(), 1);
        Ok(())
    }

    #[test]
    fn multimodal_metal_decode_graph_unpaged_cap_defaults_to_pipelined_budget() {
        assert_eq!(
            super::DEFAULT_UNPAGED_METAL_GRAPH_MAX_COMPUTE_PER_BUFFER,
            64
        );
        assert!(super::parse_unpaged_metal_graph_batch_cap(None));
        assert!(super::parse_unpaged_metal_graph_batch_cap(Some("")));
        assert!(super::parse_unpaged_metal_graph_batch_cap(Some("   ")));
        assert!(!super::parse_unpaged_metal_graph_batch_cap(Some("0")));
        assert!(!super::parse_unpaged_metal_graph_batch_cap(Some("4096")));
        assert!(!super::parse_unpaged_metal_graph_batch_cap(Some("256")));
        assert!(!super::parse_unpaged_metal_graph_batch_cap(Some("invalid")));
        assert!(super::parse_unpaged_metal_graph_batch_cap(Some("64")));
        assert!(super::parse_unpaged_metal_graph_batch_cap(Some("100")));
        assert!(super::parse_unpaged_metal_graph_batch_cap(Some("128")));
    }

    #[test]
    fn multimodal_metal_decode_graph_unpaged_coalesces_and_fails_closed() -> hanzo_ml::Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let state = StdMutex::new(MultimodalMetalDecodeGraphState::default());
        let telemetry = AtomicForwardStepTelemetry::default();

        for step in 0..3u32 {
            let out = super::try_multimodal_metal_decode_graph_unpaged_with_runner(
                &state,
                &dev,
                &telemetry,
                || {
                    let Device::Metal(metal_dev) = &dev else {
                        unreachable!();
                    };
                    assert!(metal_dev.is_graph_batch_active());
                    Tensor::from_vec(vec![step as f32], (1, 1), &dev)
                },
            )?
            .expect("unpaged Metal decode step must run inside MetalGraphBatchGuard");
            assert_eq!(out.flatten_all()?.to_vec1::<f32>()?, vec![step as f32]);
        }
        {
            let guard = state.lock().unwrap();
            assert_eq!(guard.captures, 1);
            assert_eq!(guard.replays, 2);
        }

        let err = super::try_multimodal_metal_decode_graph_unpaged_with_runner(
            &state,
            &dev,
            &telemetry,
            || hanzo_ml::bail!("simulated unpaged Metal error"),
        )
        .expect_err("error must propagate");
        disable_multimodal_metal_decode_graph(&state, &err);
        if let Device::Metal(metal_dev) = &dev {
            assert!(!metal_dev.is_graph_batch_active());
        }
        let after = super::try_multimodal_metal_decode_graph_unpaged_with_runner(
            &state,
            &dev,
            &telemetry,
            || unreachable!("disabled unpaged graph must return Ok(None)"),
        )?;
        assert!(after.is_none());
        Ok(())
    }
}
