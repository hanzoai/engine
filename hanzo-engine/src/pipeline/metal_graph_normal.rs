//! Metal decode-graph state, warm/replay runner, unpaged pipelined `cap=64` batching, and
//! fail-closed fallback for [`crate::pipeline::NormalPipeline`].
//!
//! Keeps NormalPipeline Metal decode-graph machinery isolated from `pipeline/normal.rs` while
//! reusing the stable device metadata buffer invariants and pipelined command-buffer budget in
//! [`crate::pipeline::metal_graph`].

use std::sync::{Arc, Mutex as StdMutex};

use hanzo_ml::{Device, Tensor, Var};
use tracing::{info, warn};

use crate::pipeline::metal_graph::{
    init_default_metal_graph_compute_budget, metal_decode_graphs_enabled, run_in_metal_graph_batch,
    unpaged_metal_graph_batch_enabled, MetalDecodeGraphKey, MetalDecodeGraphMetadataBuffers,
    METAL_DECODE_GRAPH_CACHE_CAPACITY,
};
use crate::pipeline::text_models_inputs_processor::{FlashParams, PagedAttentionInputMetadata};
use crate::pipeline::{AtomicForwardStepTelemetry, ModelForwardContext, NormalModel};

#[derive(Default)]
pub(crate) struct NormalMetalDecodeGraphState {
    pub(crate) entries: Vec<NormalMetalDecodeGraphEntry>,
    pub(crate) disabled: bool,
    pub(crate) captures: u64,
    pub(crate) replays: u64,
    pub(crate) evictions: u64,
    pub(crate) eager_steps: u64,
}

pub(crate) struct NormalMetalDecodeGraphEntry {
    pub(crate) key: MetalDecodeGraphKey,
    pub(crate) input_ids: Var,
    pub(crate) metadata_buffers: MetalDecodeGraphMetadataBuffers,
    /// Owns the rebound metadata pointing at the stable Metal `Var` buffers.
    /// CPU mirror fields are refreshed in place on every replay step via `refresh_for_step`.
    pub(crate) metadata: PagedAttentionInputMetadata,
}

/// Returns whether a normal text model + device topology is eligible for Metal decode graphs.
pub(crate) fn normal_metal_decode_graph_eligible(
    model_supports_metal_graphs: bool,
    unique_device_count: usize,
) -> bool {
    unique_device_count <= 1 && model_supports_metal_graphs
}

/// Attempts to satisfy a `NormalPipeline` single-token decode step via Metal decode graphs
/// (both paged decode with stable in-place device buffers and unpaged decode via pipelined
/// `cap=64` `run_in_metal_graph_batch`).
///
/// Returns `Ok(None)` when ineligible (caller runs eager), `Ok(Some(logits))` when satisfied via
/// warm or replay, or `Err(err)` on buffer refresh / forward failure (caller MUST call
/// [`disable_normal_metal_decode_graph`] and fall back to eager).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_normal_metal_decode_graph_forward(
    state_mutex: &StdMutex<NormalMetalDecodeGraphState>,
    model: &(dyn NormalModel + Send + Sync),
    unique_device_count: usize,
    draft_needs_target_hiddens: bool,
    block_size: Option<usize>,
    input_ids: &Tensor,
    prior: &[Vec<u32>],
    seqlen_offsets: &[usize],
    context_lens: &[(usize, usize)],
    position_ids: &[usize],
    paged_attn_meta: Option<(Vec<(Tensor, Tensor)>, &PagedAttentionInputMetadata)>,
    flash_meta: &FlashParams,
    memory_snapshots: &[Option<Arc<crate::memory::OverlaySnapshot>>],
    memory_scopes: &[crate::memory::RequestMemoryScope],
    passes: &[usize],
    adapter_skus: &[Option<String>],
    forward_telemetry: &AtomicForwardStepTelemetry,
) -> hanzo_ml::Result<Option<Tensor>> {
    init_default_metal_graph_compute_budget();
    if !metal_decode_graphs_enabled()
        || !normal_metal_decode_graph_eligible(
            model.supports_metal_decode_graphs(),
            unique_device_count,
        )
    {
        return Ok(None);
    }
    if model.has_speculative_proposer() || draft_needs_target_hiddens {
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
        // Unpaged Metal decode (default on Apple Silicon when PagedAttention is off):
        // require every sequence to be past prompt prefill (`offset > 0`) and a pipelined
        // `METAL_GRAPH_MAX_COMPUTE_PER_BUFFER` cap (`1..=128`, default `64`).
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
        if crate::attention::LsaConfig::global()
            .is_some_and(|lsa_cfg| lsa_cfg.active_for_seq_len(max_kv_len))
        {
            return Ok(None);
        }
        return try_normal_metal_decode_graph_unpaged_with_runner(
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
                )
                .with_prior(prior)
                .with_memory(memory_snapshots, memory_scopes)
                .with_passes(passes)
                .with_adapter_skus(adapter_skus);
                model.forward(input_ids, &mut ctx)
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
    if crate::attention::LsaConfig::global()
        .is_some_and(|lsa_cfg| lsa_cfg.active_for_seq_len(max_kv_len))
    {
        return Ok(None);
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
    try_normal_metal_decode_graph_paged_with_runner(
        state_mutex,
        input_ids,
        seqlen_offsets,
        metadata,
        block_size,
        forward_telemetry,
        |graph_input_ids, bound_metadata| {
            let mut ctx = ModelForwardContext::new(
                seqlen_offsets,
                context_lens,
                position_ids,
                Some((kv_cache.as_slice(), bound_metadata)),
                flash_meta,
            )
            .with_prior(prior)
            .with_memory(memory_snapshots, memory_scopes)
            .with_passes(passes)
            .with_adapter_skus(adapter_skus);
            model.forward(graph_input_ids, &mut ctx)
        },
    )
}

pub(crate) fn try_normal_metal_decode_graph_unpaged_with_runner<F>(
    state_mutex: &StdMutex<NormalMetalDecodeGraphState>,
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

pub(crate) fn try_normal_metal_decode_graph_paged_with_runner<F>(
    state_mutex: &StdMutex<NormalMetalDecodeGraphState>,
    input_ids: &Tensor,
    seqlen_offsets: &[usize],
    metadata: &PagedAttentionInputMetadata,
    block_size: usize,
    forward_telemetry: &AtomicForwardStepTelemetry,
    run_forward: F,
) -> hanzo_ml::Result<Option<Tensor>>
where
    F: FnOnce(&Tensor, &PagedAttentionInputMetadata) -> hanzo_ml::Result<Tensor>,
{
    let key = MetalDecodeGraphKey::new(input_ids, metadata, block_size)?;
    let mut state = state_mutex.lock().expect("Metal graph mutex poisoned");
    if state.disabled {
        return Ok(None);
    }

    // A recording over buffers the cache has left would hold them.
    state
        .entries
        .retain(|entry| entry.key.kv_generation == key.kv_generation);

    if let Some(pos) = state.entries.iter().position(|entry| entry.key == key) {
        let mut entry = state.entries.remove(pos);
        entry.input_ids.set(input_ids)?;
        entry.metadata_buffers.refresh_for_step(
            &mut entry.metadata,
            metadata,
            seqlen_offsets,
            None,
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
    let (metadata_buffers, bound_metadata) =
        MetalDecodeGraphMetadataBuffers::new(metadata, seqlen_offsets, block_size)?;
    let entry = NormalMetalDecodeGraphEntry {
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

/// Fail-closed disable after any warm/replay error so `NormalPipeline` permanently falls back to
/// eager decode.
pub(crate) fn disable_normal_metal_decode_graph(
    state_mutex: &StdMutex<NormalMetalDecodeGraphState>,
    err: &hanzo_ml::Error,
) {
    let mut state = state_mutex.lock().expect("Metal graph mutex poisoned");
    if !state.disabled {
        warn!("Metal decode graphs disabled after warm/replay error: {err}");
    }
    state.disabled = true;
    state.entries.clear();
}

/// Record an eager single-token decode step on `NormalPipeline`'s Metal decode-graph state.
pub(crate) fn record_normal_metal_eager_step(state_mutex: &StdMutex<NormalMetalDecodeGraphState>) {
    if let Ok(mut state) = state_mutex.lock() {
        state.eager_steps += 1;
    }
}

/// Log observed `NormalPipeline` Metal decode-graph statistics and release cached entries.
pub(crate) fn cleanup_normal_metal_decode_graph(
    state_mutex: &StdMutex<NormalMetalDecodeGraphState>,
    model_id: &str,
    eligible: bool,
) {
    let mut state = state_mutex.lock().expect("Metal graph mutex poisoned");
    info!(
        "normal metal_decode_graph summary: model={} eligible={} enabled={} captures={} replays={} evictions={} eager_steps={} disabled={}",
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
        disable_normal_metal_decode_graph, normal_metal_decode_graph_eligible,
        try_normal_metal_decode_graph_paged_with_runner,
        try_normal_metal_decode_graph_unpaged_with_runner, NormalMetalDecodeGraphState,
    };
    use crate::pipeline::metal_graph::{
        parse_unpaged_metal_graph_batch_cap, resolve_metal_graph_compute_budget_override,
        DEFAULT_METAL_GRAPH_MAX_COMPUTE_PER_BUFFER,
    };
    use crate::pipeline::text_models_inputs_processor::PagedAttentionInputMetadata;
    use crate::pipeline::AtomicForwardStepTelemetry;

    fn make_normal_metadata(
        dev: &Device,
        slot: i64,
        ctx_len: u32,
        bt: &[u32],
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
            full_paged_context_lens_cpu: None,
            slot_mappings: HashMap::from([(loc, Tensor::from_vec(vec![slot], (1,), dev)?)]),
            max_context_len: Some(ctx_len as usize),
            full_block_tables: None,
            full_context_lens: None,
            full_max_context_len: None,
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
            full_block_table_signature: None,
            rope_positions: None,
            num_cached_tokens: None,
            query_lens: None,
            cu_seqlens_q: None,
            cu_seqlens_kv: None,
            block_tables_row0_cpu: Some(Arc::new(bt.iter().map(|&v| v as usize).collect())),
            full_block_tables_row0_cpu: None,
            slot_real_lens_cpu: Some(vec![1]),
            block_tables_cpu: Some(Arc::new(vec![bt.to_vec()])),
            full_block_tables_cpu: None,
            decode_tokens_cpu: None,
            recurrent_state_indices: None,
            qsa_decode_graph: None,
        })
    }

    #[test]
    fn metal_graph_compute_budget_override_precedence_and_zero_opt_out() {
        assert_eq!(DEFAULT_METAL_GRAPH_MAX_COMPUTE_PER_BUFFER, 64);

        // Neither env var set -> seed default 64, unpaged enabled.
        assert_eq!(
            resolve_metal_graph_compute_budget_override(None, None),
            Some("64".to_string())
        );
        assert_eq!(
            resolve_metal_graph_compute_budget_override(Some("  "), Some("")),
            Some("64".to_string())
        );
        assert!(parse_unpaged_metal_graph_batch_cap(None, None));
        assert!(parse_unpaged_metal_graph_batch_cap(Some(""), Some("  ")));

        // Explicit METAL_GRAPH_MAX_COMPUTE_PER_BUFFER always wins (including "0" for uncapped/eager).
        assert_eq!(
            resolve_metal_graph_compute_budget_override(Some("0"), Some("64")),
            None
        );
        assert!(!parse_unpaged_metal_graph_batch_cap(Some("0"), Some("64")));
        assert_eq!(
            resolve_metal_graph_compute_budget_override(Some("96"), Some("0")),
            None
        );
        assert!(parse_unpaged_metal_graph_batch_cap(Some("96"), Some("0")));
        assert!(!parse_unpaged_metal_graph_batch_cap(
            Some("4096"),
            Some("64")
        ));

        // ENGINE_GRAPH_MAX_COMPUTE_PER_BUFFER applies when METAL_... is unset/empty (including "0").
        assert_eq!(
            resolve_metal_graph_compute_budget_override(None, Some("0")),
            Some("0".to_string())
        );
        assert!(!parse_unpaged_metal_graph_batch_cap(None, Some("0")));
        assert_eq!(
            resolve_metal_graph_compute_budget_override(Some(""), Some("128")),
            Some("128".to_string())
        );
        assert!(parse_unpaged_metal_graph_batch_cap(Some(""), Some("128")));
        assert!(!parse_unpaged_metal_graph_batch_cap(None, Some("256")));
        assert!(!parse_unpaged_metal_graph_batch_cap(None, Some("invalid")));
    }

    #[test]
    fn normal_metal_decode_graph_eligibility_checks_opt_in_and_single_device() {
        assert!(!normal_metal_decode_graph_eligible(false, 1));
        assert!(!normal_metal_decode_graph_eligible(true, 2));
        assert!(normal_metal_decode_graph_eligible(true, 1));
        assert!(normal_metal_decode_graph_eligible(true, 0));
    }

    #[test]
    fn normal_metal_decode_graph_unpaged_activates_and_fails_closed() -> hanzo_ml::Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let state = StdMutex::new(NormalMetalDecodeGraphState::default());
        let telemetry = AtomicForwardStepTelemetry::default();

        for step in 0..3u32 {
            let out = try_normal_metal_decode_graph_unpaged_with_runner(
                &state,
                &dev,
                &telemetry,
                || {
                    let Device::Metal(metal_dev) = &dev else {
                        unreachable!();
                    };
                    assert!(metal_dev.is_graph_batch_active());
                    Tensor::from_vec(vec![(step + 1) as f32], (1, 1), &dev)
                },
            )?
            .expect("unpaged Normal Metal decode must enter MetalGraphBatchGuard");
            assert_eq!(
                out.flatten_all()?.to_vec1::<f32>()?,
                vec![(step + 1) as f32]
            );
        }
        {
            let guard = state.lock().unwrap();
            assert_eq!(guard.captures, 1);
            assert_eq!(guard.replays, 2);
        }

        // Error propagates, RAII guard restores normal batching, and disable fails closed.
        let err =
            try_normal_metal_decode_graph_unpaged_with_runner(&state, &dev, &telemetry, || {
                hanzo_ml::bail!("simulated normal unpaged Metal error")
            })
            .expect_err("error must propagate");
        disable_normal_metal_decode_graph(&state, &err);
        if let Device::Metal(metal_dev) = &dev {
            assert!(!metal_dev.is_graph_batch_active());
        }
        let after =
            try_normal_metal_decode_graph_unpaged_with_runner(&state, &dev, &telemetry, || {
                unreachable!("disabled Normal Metal graph must return Ok(None)")
            })?;
        assert!(after.is_none());
        assert!(state.lock().unwrap().disabled);
        Ok(())
    }

    #[test]
    fn normal_metal_decode_graph_paged_warms_replays_and_fails_closed() -> hanzo_ml::Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let loc = dev.location();
        let state = StdMutex::new(NormalMetalDecodeGraphState::default());
        let telemetry = AtomicForwardStepTelemetry::default();

        let ids1 = Tensor::from_vec(vec![10u32], (1, 1), &dev)?;
        let meta1 = make_normal_metadata(&dev, 5, 6, &[0, 1], 1)?;
        let out1 = try_normal_metal_decode_graph_paged_with_runner(
            &state,
            &ids1,
            &[5],
            &meta1,
            16,
            &telemetry,
            |g_ids, g_meta| {
                let Device::Metal(metal_dev) = &dev else {
                    unreachable!();
                };
                assert!(metal_dev.is_graph_batch_active());
                assert_eq!(g_ids.to_vec2::<u32>()?, vec![vec![10]]);
                assert_eq!(g_meta.slot_mappings[&loc].to_vec1::<i64>()?, vec![5]);
                assert_eq!(
                    g_meta.rope_positions.as_ref().unwrap()[&loc].to_vec1::<u32>()?,
                    vec![5]
                );
                Tensor::from_vec(vec![3.0f32], (1, 1), &dev)
            },
        )?;
        assert_eq!(out1.unwrap().flatten_all()?.to_vec1::<f32>()?, vec![3.0]);

        let ids2 = Tensor::from_vec(vec![20u32], (1, 1), &dev)?;
        let meta2 = make_normal_metadata(&dev, 6, 7, &[0, 2], 2)?;
        let out2 = try_normal_metal_decode_graph_paged_with_runner(
            &state,
            &ids2,
            &[6],
            &meta2,
            16,
            &telemetry,
            |g_ids, g_meta| {
                assert_eq!(g_ids.to_vec2::<u32>()?, vec![vec![20]]);
                assert_eq!(g_meta.slot_mappings[&loc].to_vec1::<i64>()?, vec![6]);
                assert_eq!(
                    g_meta.block_tables.as_ref().unwrap()[&loc].to_vec2::<u32>()?,
                    vec![vec![0, 2]]
                );
                assert_eq!(
                    g_meta.paged_context_lens_cpu.as_deref(),
                    Some(&[7usize][..])
                );
                Tensor::from_vec(vec![4.0f32], (1, 1), &dev)
            },
        )?;
        assert_eq!(out2.unwrap().flatten_all()?.to_vec1::<f32>()?, vec![4.0]);
        {
            let guard = state.lock().unwrap();
            assert_eq!(guard.captures, 1);
            assert_eq!(guard.replays, 1);
        }

        let err = try_normal_metal_decode_graph_paged_with_runner(
            &state,
            &ids2,
            &[7],
            &meta2,
            16,
            &telemetry,
            |_, _| hanzo_ml::bail!("simulated normal paged Metal error"),
        )
        .expect_err("error must propagate");
        disable_normal_metal_decode_graph(&state, &err);
        let after = try_normal_metal_decode_graph_paged_with_runner(
            &state,
            &ids2,
            &[8],
            &meta2,
            16,
            &telemetry,
            |_, _| unreachable!("disabled paged Normal Metal graph must return Ok(None)"),
        )?;
        assert!(after.is_none());
        Ok(())
    }
}
