//! Vulkan decode command-graph state, capture/replay runner, and fail-closed fallback for
//! [`crate::pipeline::GGUFPipeline`] (PagedAttention GGUF models: `Zen 6` / `Zen 7` / `Zen 7 Mini`,
//! Llama, Qwen2/3/3MoE/3.5, DeepSeek2).

#![cfg_attr(not(feature = "vulkan"), allow(dead_code))]

use std::sync::Mutex as StdMutex;

use hanzo_ml::{Device, Tensor, Var};
use tracing::{info, warn};

use crate::models::zen7_adapters::Zen7PersonalizationPin;
use crate::models::zen7_telemetry::{self, DecodeGraphFallbackReason as FallbackReason};
use crate::paged_attention::PagedCacheType;
use crate::pipeline::text_models_inputs_processor::PagedAttentionInputMetadata;
#[cfg(feature = "vulkan")]
use crate::pipeline::vulkan_graph::capture_vulkan_decode_graph;
use crate::pipeline::vulkan_graph::{
    is_vulkan_decode_graph_cache_supported, vulkan_decode_graphs_enabled, VulkanDecodeGraphKey,
    VulkanDecodeGraphMetadataBuffers, VULKAN_DECODE_GRAPH_CACHE_CAPACITY,
    VULKAN_DECODE_GRAPH_MAX_HEAD_DIM, VULKAN_DECODE_GRAPH_MAX_RETIRED,
};
use crate::pipeline::AtomicForwardStepTelemetry;

#[derive(Default)]
pub(crate) struct GgufVulkanDecodeGraphState {
    pub(crate) entries: Vec<GgufVulkanDecodeGraphEntry>,
    pub(crate) retired: Vec<GgufVulkanDecodeGraphEntry>,
    pub(crate) denied: Vec<VulkanDecodeGraphKey>,
    pub(crate) disabled: bool,
    pub(crate) captures: u64,
    pub(crate) replays: u64,
    pub(crate) evictions: u64,
    pub(crate) eager_steps: u64,
}

/// Cached Vulkan paged decode graph entry (`graph` MUST precede bound tensors so `VkGraph::drop`
/// waits for device idle before buffers or adapter pins are released).
pub(crate) struct GgufVulkanDecodeGraphEntry {
    pub(crate) key: VulkanDecodeGraphKey,
    #[cfg(feature = "vulkan")]
    pub(crate) graph: hanzo_ml::VkGraph,
    pub(crate) input_ids: Var,
    pub(crate) ngram_embed: Option<Var>,
    pub(crate) metadata_buffers: VulkanDecodeGraphMetadataBuffers,
    pub(crate) _metadata: PagedAttentionInputMetadata,
    pub(crate) _personalization_pin: Zen7PersonalizationPin,
    pub(crate) logits: Tensor,
}

impl GgufVulkanDecodeGraphState {
    #[inline]
    pub(crate) fn is_disabled(&self) -> bool {
        self.disabled
    }
    #[inline]
    pub(crate) fn record_eager_step(&mut self) {
        self.eager_steps += 1;
    }
    pub(crate) fn retain_generation(&mut self, pool_gen: u64, pers_gen: u64) {
        self.entries.retain(|e| {
            e.key.recurrent_pool_gen() == pool_gen && e.key.personalization_gen() == pers_gen
        });
        self.denied
            .retain(|k| k.recurrent_pool_gen() == pool_gen && k.personalization_gen() == pers_gen);
    }
    pub(crate) fn park_retired(&mut self, entry: GgufVulkanDecodeGraphEntry) {
        self.retired.push(entry);
        if self.retired.len() > VULKAN_DECODE_GRAPH_MAX_RETIRED {
            self.retired.remove(0);
        }
    }
    pub(crate) fn insert_captured(&mut self, entry: GgufVulkanDecodeGraphEntry) {
        if self.entries.len() >= VULKAN_DECODE_GRAPH_CACHE_CAPACITY {
            let evicted = self.entries.remove(0);
            self.park_retired(evicted);
            self.evictions += 1;
            zen7_telemetry::record_decode_graph_eviction();
        }
        self.entries.push(entry);
        self.captures += 1;
        self.eager_steps += 1;
    }
    pub(crate) fn disable(&mut self) -> bool {
        let first = !self.disabled;
        self.disabled = true;
        self.entries.clear();
        self.retired.clear();
        self.denied.clear();
        first
    }
}

/// Per-step inputs for a GGUF Vulkan paged decode-graph attempt.
pub(crate) struct GgufVulkanDecodeStep<'a> {
    pub(crate) input_ids: &'a Tensor,
    pub(crate) seqlen_offsets: &'a [usize],
    pub(crate) context_lens: &'a [(usize, usize)],
    pub(crate) metadata: &'a PagedAttentionInputMetadata,
    pub(crate) block_size: usize,
    pub(crate) cache_type: PagedCacheType,
    pub(crate) k_head_dim: usize,
    pub(crate) v_head_dim: usize,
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

#[inline]
fn is_vulkan_device(device: &Device) -> bool {
    #[cfg(feature = "vulkan")]
    {
        device.is_vulkan()
    }
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = device;
        false
    }
}

/// Pure per-step eligibility check for GGUF Vulkan paged decode command graphs.
pub(crate) fn check_gguf_vulkan_step_eligibility(
    step: &GgufVulkanDecodeStep<'_>,
    graphs_enabled: bool,
    device_is_vulkan: bool,
) -> hanzo_ml::Result<Option<FallbackReason>> {
    let (batch, q_len) = step.input_ids.dims2()?;
    if q_len != 1
        || step.metadata.is_first_prompt_chunk
        || step.metadata.num_cached_tokens.is_some()
    {
        return Ok(Some(FallbackReason::PrefillOrCachedTokens));
    }
    if !graphs_enabled
        || !step.model_supported
        || step.metadata.disable_cuda_graphs
        || !device_is_vulkan
        || !is_vulkan_decode_graph_cache_supported(step.cache_type)
        || step.k_head_dim > VULKAN_DECODE_GRAPH_MAX_HEAD_DIM
        || step.v_head_dim > VULKAN_DECODE_GRAPH_MAX_HEAD_DIM
    {
        return Ok(Some(FallbackReason::DisabledOrUnsupported));
    }
    if step.draft_needs_target_hiddens {
        return Ok(Some(FallbackReason::DraftNeedsTargetHiddens));
    }
    if step.single_seq_only && batch != 1 {
        return Ok(Some(FallbackReason::BatchGtOne));
    }
    if step.seqlen_offsets.len() != batch || step.context_lens.len() != batch {
        return Ok(Some(FallbackReason::Other));
    }
    let max_kv_len = step.metadata.max_context_len.unwrap_or_else(|| {
        step.seqlen_offsets
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .saturating_add(1)
    });
    if crate::attention::LsaConfig::global()
        .as_ref()
        .is_some_and(|c| c.active_for_seq_len(max_kv_len))
    {
        return Ok(Some(FallbackReason::LsaActive));
    }
    if (step.passes.len() > 1 && step.passes.windows(2).any(|w| w[0] != w[1]))
        || (crate::recurrence::step_auto_halt() && step.effective_passes > 1)
    {
        return Ok(Some(FallbackReason::Other));
    }
    Ok(None)
}

/// Satisfy a GGUF single-token paged decode step via captured Vulkan command graph (replay or
/// eager warmup + capture). Returns `Ok(None)` when ineligible, `Ok(Some(logits))` when satisfied,
/// or `Err` on buffer refresh / replay error (caller MUST call [`disable_gguf_vulkan_decode_graph`]).
pub(crate) fn try_gguf_vulkan_decode_graph_forward<F, A>(
    state_mutex: &StdMutex<GgufVulkanDecodeGraphState>,
    step: GgufVulkanDecodeStep<'_>,
    forward_telemetry: &AtomicForwardStepTelemetry,
    mut run_forward: F,
    on_replay: A,
) -> hanzo_ml::Result<Option<Tensor>>
where
    F: FnMut(&Tensor, Option<&Tensor>, &PagedAttentionInputMetadata) -> hanzo_ml::Result<Tensor>,
    A: FnOnce(),
{
    if let Some(reason) = check_gguf_vulkan_step_eligibility(
        &step,
        vulkan_decode_graphs_enabled(),
        is_vulkan_device(step.input_ids.device()),
    )? {
        zen7_telemetry::record_decode_graph_fallback(reason);
        return Ok(None);
    }

    let pool_gen = step.pool_gen;
    let pers_gen = step.pers_pin.personalization_gen;
    let is_personalized = step.pers_pin.is_personalized;
    let key = VulkanDecodeGraphKey::new(step.input_ids, step.metadata, step.block_size)?
        .with_recurrent_slot(step.recurrent_slot)
        .with_recurrent_pool_gen(pool_gen)
        .with_overlay_rev(step.overlay_rev)
        .with_passes(step.effective_passes)
        .with_personalization(step.pers_pin.personalization_sig, pers_gen);

    let mut state = state_mutex.lock().expect("Vulkan graph mutex poisoned");
    state.retain_generation(pool_gen, pers_gen);
    if state.is_disabled() {
        zen7_telemetry::record_decode_graph_fallback(FallbackReason::DisabledOrUnsupported);
        return Ok(None);
    }
    if state.denied.contains(&key) {
        zen7_telemetry::record_decode_graph_fallback(FallbackReason::CaptureDenied);
        return Ok(None);
    }

    #[cfg(feature = "vulkan")]
    {
        if let Some(pos) = state.entries.iter().position(|e| e.key == key) {
            let mut entry = state.entries.remove(pos);
            entry.input_ids.set(step.input_ids)?;
            match (&entry.ngram_embed, &step.ngram_embed) {
                (Some(var), Some(embed)) => var.set(embed)?,
                (None, None) => {}
                _ => hanzo_ml::bail!(
                    "ngram_embed presence changed during GGUF Vulkan decode-graph replay"
                ),
            }
            entry.metadata_buffers.copy_from_with_recurrent(
                step.metadata,
                step.seqlen_offsets,
                step.active_state_indices.as_ref(),
            )?;
            // Drain eager `Var::set` copies before the separate `VkGraph::replay()` submit.
            step.input_ids.device().synchronize()?;
            entry.graph.replay()?;
            on_replay();
            forward_telemetry.record_decode_replay();
            zen7_telemetry::record_decode_graph_replay(is_personalized);
            state.replays += 1;
            let logits = entry.logits.clone();
            state.entries.push(entry);
            return Ok(Some(logits));
        }

        let warmup_logits = run_forward(step.input_ids, step.ngram_embed.as_ref(), step.metadata)?;
        step.input_ids.device().synchronize()?;
        state.retired.clear();

        let graph_input_ids_var = Var::from_tensor(step.input_ids)?;
        let graph_ngram_embed_var = step
            .ngram_embed
            .as_ref()
            .map(Var::from_tensor)
            .transpose()?;
        let (metadata_buffers, bound_metadata) =
            VulkanDecodeGraphMetadataBuffers::new_with_recurrent(
                step.metadata,
                step.seqlen_offsets,
                step.block_size,
                step.active_state_indices.as_ref(),
            )?;
        let graph_input_ids = graph_input_ids_var.as_detached_tensor();
        let graph_ngram_embed = graph_ngram_embed_var.as_ref().map(Var::as_detached_tensor);
        step.input_ids.device().synchronize()?;

        let capture_key = key.clone();
        let capture_res = {
            let _no_obs = crate::recurrence::suppress_observation_for_capture();
            capture_vulkan_decode_graph(step.input_ids.device(), || {
                run_forward(
                    &graph_input_ids,
                    graph_ngram_embed.as_ref(),
                    &bound_metadata,
                )
            })
        };
        match capture_res {
            Ok((graph, logits)) => {
                info!(
                    "vulkan decode graph (gguf): captured {} dispatches (shape={:?}, max_ctx={:?}, full_max_ctx={:?})",
                    graph.n_dispatch(),
                    key.input_shape(),
                    key.max_context_len(),
                    key.full_max_context_len(),
                );
                state.insert_captured(GgufVulkanDecodeGraphEntry {
                    key,
                    graph,
                    input_ids: graph_input_ids_var,
                    ngram_embed: graph_ngram_embed_var,
                    metadata_buffers,
                    _metadata: bound_metadata,
                    _personalization_pin: step.pers_pin,
                    logits,
                });
                forward_telemetry.record_decode_capture();
                zen7_telemetry::record_decode_graph_capture();
            }
            Err(err) => {
                warn!(
                    "GGUF Vulkan decode graph capture failed (passes={}): {err}",
                    step.effective_passes
                );
                zen7_telemetry::record_decode_graph_fallback(FallbackReason::CaptureFailed);
                let state = &mut *state;
                crate::pipeline::record_capture_failure(
                    &mut state.denied,
                    &mut state.disabled,
                    &mut state.entries,
                    capture_key,
                    step.effective_passes,
                );
                if state.disabled {
                    state.retired.clear();
                }
            }
        }
        Ok(Some(warmup_logits))
    }

    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (
            forward_telemetry,
            is_personalized,
            &mut run_forward,
            on_replay,
        );
        Ok(None)
    }
}

pub(crate) fn disable_gguf_vulkan_decode_graph(
    state_mutex: &StdMutex<GgufVulkanDecodeGraphState>,
    err: &hanzo_ml::Error,
) {
    let mut state = state_mutex.lock().expect("Vulkan graph mutex poisoned");
    if state.disable() {
        warn!("GGUF Vulkan decode graphs disabled after capture/replay error: {err}");
    }
}

pub(crate) fn cleanup_gguf_vulkan_decode_graph(
    state_mutex: &StdMutex<GgufVulkanDecodeGraphState>,
    model_name: &str,
    eligible: bool,
    single_seq_only: bool,
) {
    let mut state = state_mutex.lock().expect("Vulkan graph mutex poisoned");
    info!(
        "vulkan_decode_graph summary (gguf): model={} eligible={} enabled={} single_seq_only={} captures={} replays={} evictions={} eager_steps={} disabled={}",
        model_name, eligible, vulkan_decode_graphs_enabled(), single_seq_only,
        state.captures, state.replays, state.evictions, state.eager_steps, state.disabled,
    );
    state.entries.clear();
    state.retired.clear();
    state.denied.clear();
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Mutex as StdMutex;

    #[cfg(not(feature = "vulkan"))]
    use hanzo_ml::Var;
    use hanzo_ml::{DType, Device, Tensor};

    use super::{
        check_gguf_vulkan_step_eligibility, cleanup_gguf_vulkan_decode_graph,
        disable_gguf_vulkan_decode_graph, try_gguf_vulkan_decode_graph_forward,
        GgufVulkanDecodeGraphState, GgufVulkanDecodeStep,
    };
    use crate::models::zen7_adapters::Zen7PersonalizationPin;
    use crate::models::zen7_telemetry::DecodeGraphFallbackReason as FallbackReason;
    use crate::paged_attention::PagedCacheType;
    use crate::pipeline::text_models_inputs_processor::PagedAttentionInputMetadata;
    use crate::pipeline::vulkan_graph::{
        parse_zen6_vulkan_graphs_flag, VulkanDecodeGraphKey, VulkanDecodeGraphMetadataBuffers,
        VULKAN_DECODE_GRAPH_MAX_HEAD_DIM,
    };
    #[cfg(not(feature = "vulkan"))]
    use crate::pipeline::vulkan_graph::{
        VULKAN_DECODE_GRAPH_CACHE_CAPACITY, VULKAN_DECODE_GRAPH_MAX_RETIRED,
    };
    use crate::pipeline::AtomicForwardStepTelemetry;

    fn make_meta(
        dev: &Device,
        slot: i64,
        ctx: u32,
        fctx: u32,
        bt: &[u32],
        fbt: &[u32],
        sig: u64,
    ) -> hanzo_ml::Result<PagedAttentionInputMetadata> {
        let loc = dev.location();
        let mut m = PagedAttentionInputMetadata::dummy(dev)?;
        m.slot_mappings = HashMap::from([(loc, Tensor::from_vec(vec![slot], (1,), dev)?)]);
        m.block_tables = Some(HashMap::from([(
            loc,
            Tensor::from_vec(bt.to_vec(), (1, bt.len()), dev)?,
        )]));
        m.context_lens = Some(HashMap::from([(
            loc,
            Tensor::from_vec(vec![ctx], (1,), dev)?,
        )]));
        m.max_context_len = Some(ctx as usize);
        m.full_block_tables = Some(HashMap::from([(
            loc,
            Tensor::from_vec(fbt.to_vec(), (1, fbt.len()), dev)?,
        )]));
        m.full_context_lens = Some(HashMap::from([(
            loc,
            Tensor::from_vec(vec![fctx], (1,), dev)?,
        )]));
        m.full_max_context_len = Some(fctx as usize);
        m.block_size = Some(16);
        m.is_first_prompt_chunk = false;
        m.disable_cuda_graphs = false;
        m.block_table_signature = Some(vec![sig]);
        m.full_block_table_signature = Some(vec![sig]);
        Ok(m)
    }

    fn base_step<'a>(
        input_ids: &'a Tensor,
        seqlen_offsets: &'a [usize],
        context_lens: &'a [(usize, usize)],
        metadata: &'a PagedAttentionInputMetadata,
        passes: &'a [usize],
    ) -> GgufVulkanDecodeStep<'a> {
        GgufVulkanDecodeStep {
            input_ids,
            seqlen_offsets,
            context_lens,
            metadata,
            block_size: 16,
            cache_type: PagedCacheType::Auto,
            k_head_dim: 128,
            v_head_dim: 128,
            model_supported: true,
            single_seq_only: false,
            draft_needs_target_hiddens: false,
            effective_passes: 1,
            passes,
            active_state_indices: None,
            recurrent_slot: Some(0),
            pool_gen: 1,
            overlay_rev: 0,
            pers_pin: Zen7PersonalizationPin::none(1),
            ngram_embed: None,
        }
    }

    #[test]
    fn zen6_vulkan_graphs_flag_defaults_on_and_honors_opt_out() {
        assert!(parse_zen6_vulkan_graphs_flag(None));
        assert!(parse_zen6_vulkan_graphs_flag(Some("1")));
        assert!(parse_zen6_vulkan_graphs_flag(Some("true")));
        for off in ["0", "false", "FALSE", "no", "NO", "off", "OFF", " 0 "] {
            assert!(!parse_zen6_vulkan_graphs_flag(Some(off)));
        }
    }

    #[test]
    fn gguf_vulkan_step_eligibility_enforces_all_fail_closed_guards() -> hanzo_ml::Result<()> {
        let dev = &Device::Cpu;
        let ids1 = Tensor::from_vec(vec![42u32], (1, 1), dev)?;
        let ids_prefill = Tensor::from_vec(vec![1u32, 2u32], (1, 2), dev)?;
        let ids_b2 = Tensor::from_vec(vec![1u32, 2u32], (2, 1), dev)?;
        let meta = make_meta(dev, 5, 6, 6, &[1, 0], &[1, 0], 10)?;

        let ok = base_step(&ids1, &[5], &[(0, 1)], &meta, &[1]);
        let check =
            |s: &GgufVulkanDecodeStep<'_>| check_gguf_vulkan_step_eligibility(s, true, true);
        assert_eq!(check(&ok)?, None);
        assert_eq!(
            check_gguf_vulkan_step_eligibility(&ok, false, true)?,
            Some(FallbackReason::DisabledOrUnsupported)
        );
        assert_eq!(
            check_gguf_vulkan_step_eligibility(&ok, true, false)?,
            Some(FallbackReason::DisabledOrUnsupported)
        );

        let mut int8_ok = base_step(&ids1, &[5], &[(0, 1)], &meta, &[1]);
        int8_ok.cache_type = PagedCacheType::Int8;
        int8_ok.k_head_dim = VULKAN_DECODE_GRAPH_MAX_HEAD_DIM;
        int8_ok.v_head_dim = VULKAN_DECODE_GRAPH_MAX_HEAD_DIM;
        assert_eq!(check(&int8_ok)?, None);

        let prefill = base_step(&ids_prefill, &[0], &[(0, 2)], &meta, &[1]);
        assert_eq!(
            check(&prefill)?,
            Some(FallbackReason::PrefillOrCachedTokens)
        );
        let mut first_meta = meta.clone();
        first_meta.is_first_prompt_chunk = true;
        assert_eq!(
            check(&base_step(&ids1, &[5], &[(0, 1)], &first_meta, &[1]))?,
            Some(FallbackReason::PrefillOrCachedTokens)
        );
        for bad in [
            PagedCacheType::F8E4M3,
            PagedCacheType::Q4,
            PagedCacheType::Q3,
        ] {
            let mut s = base_step(&ids1, &[5], &[(0, 1)], &meta, &[1]);
            s.cache_type = bad;
            assert_eq!(check(&s)?, Some(FallbackReason::DisabledOrUnsupported));
        }
        let mut big_hd = base_step(&ids1, &[5], &[(0, 1)], &meta, &[1]);
        big_hd.k_head_dim = VULKAN_DECODE_GRAPH_MAX_HEAD_DIM + 1;
        assert_eq!(check(&big_hd)?, Some(FallbackReason::DisabledOrUnsupported));
        let mut draft = base_step(&ids1, &[5], &[(0, 1)], &meta, &[1]);
        draft.draft_needs_target_hiddens = true;
        assert_eq!(
            check(&draft)?,
            Some(FallbackReason::DraftNeedsTargetHiddens)
        );
        let mut b2 = base_step(&ids_b2, &[5, 6], &[(0, 1), (0, 1)], &meta, &[1, 1]);
        b2.single_seq_only = true;
        assert_eq!(check(&b2)?, Some(FallbackReason::BatchGtOne));
        let het = base_step(&ids_b2, &[5, 6], &[(0, 1), (0, 1)], &meta, &[1, 2]);
        assert_eq!(check(&het)?, Some(FallbackReason::Other));
        Ok(())
    }

    #[test]
    fn gguf_vulkan_key_recurrent_buffers_and_fail_closed_disable() -> hanzo_ml::Result<()> {
        let dev = &Device::Cpu;
        let loc = dev.location();
        let ids = Tensor::from_vec(vec![7u32], (1, 1), dev)?;
        let meta1 = make_meta(dev, 10, 11, 25, &[1, 0], &[1, 2, 0, 0], 100)?;
        let base = VulkanDecodeGraphKey::new(&ids, &meta1, 16)?
            .with_recurrent_slot(Some(0))
            .with_recurrent_pool_gen(1)
            .with_overlay_rev(0)
            .with_passes(1)
            .with_personalization(0, 1);
        assert_ne!(base, base.clone().with_recurrent_slot(Some(1)));
        assert_ne!(base, base.clone().with_recurrent_pool_gen(2));
        assert_ne!(base, base.clone().with_overlay_rev(1));
        assert_ne!(base, base.clone().with_passes(2));
        assert_ne!(base, base.clone().with_personalization(99, 1));
        assert_ne!(base, base.clone().with_personalization(0, 2));

        let rec1 = Tensor::from_vec(vec![2u32, 5u32], (2,), dev)?;
        let (mut bufs, rebound) = VulkanDecodeGraphMetadataBuffers::new_with_recurrent(
            &meta1,
            &[10, 12],
            16,
            Some(&rec1),
        )?;
        assert_eq!(
            rebound.recurrent_state_indices.as_ref().unwrap()[&loc].to_vec1::<u32>()?,
            vec![2, 5]
        );
        let meta2 = make_meta(dev, 11, 12, 26, &[1, 3], &[1, 2, 4, 0], 101)?;
        let rec2 = Tensor::from_vec(vec![4u32, 7u32], (2,), dev)?;
        bufs.copy_from_with_recurrent(&meta2, &[11, 13], Some(&rec2))?;
        assert_eq!(
            rebound.recurrent_state_indices.as_ref().unwrap()[&loc].to_vec1::<u32>()?,
            vec![4, 7]
        );
        assert!(bufs
            .copy_from_with_recurrent(&meta2, &[11, 13], None)
            .is_err());

        let state = StdMutex::new(GgufVulkanDecodeGraphState::default());
        let telemetry = AtomicForwardStepTelemetry::default();
        let mut called = false;
        let res = try_gguf_vulkan_decode_graph_forward(
            &state,
            base_step(&ids, &[1], &[(0, 1)], &meta1, &[1]),
            &telemetry,
            |_, _, _| {
                called = true;
                Tensor::zeros((1, 4), DType::F32, dev)
            },
            || {},
        )?;
        assert!(res.is_none() && !called);
        disable_gguf_vulkan_decode_graph(&state, &hanzo_ml::Error::msg("simulated error"));
        assert!(state.lock().unwrap().is_disabled());
        cleanup_gguf_vulkan_decode_graph(&state, "Zen6", true, false);
        Ok(())
    }

    #[cfg(not(feature = "vulkan"))]
    #[test]
    fn gguf_vulkan_state_lru_eviction_and_generation_invalidation() -> hanzo_ml::Result<()> {
        use super::GgufVulkanDecodeGraphEntry;
        let dev = &Device::Cpu;
        let mut state = GgufVulkanDecodeGraphState::default();
        for i in 0..(VULKAN_DECODE_GRAPH_CACHE_CAPACITY + 4) {
            let ids = Tensor::from_vec(vec![i as u32], (1, 1), dev)?;
            let blocks = vec![1u32; i + 1];
            let meta = make_meta(
                dev,
                i as i64,
                (i + 1) as u32,
                (i + 1) as u32,
                &blocks,
                &blocks,
                i as u64,
            )?;
            let key = VulkanDecodeGraphKey::new(&ids, &meta, 16)?
                .with_recurrent_pool_gen(1)
                .with_personalization(0, 10);
            let (metadata_buffers, bound) = VulkanDecodeGraphMetadataBuffers::new(&meta, &[i], 16)?;
            state.insert_captured(GgufVulkanDecodeGraphEntry {
                key,
                input_ids: Var::from_tensor(&ids)?,
                ngram_embed: None,
                metadata_buffers,
                _metadata: bound,
                _personalization_pin: Zen7PersonalizationPin::none(10),
                logits: Tensor::zeros((1, 4), DType::F32, dev)?,
            });
        }
        assert_eq!(
            state.captures,
            (VULKAN_DECODE_GRAPH_CACHE_CAPACITY + 4) as u64
        );
        assert_eq!(state.evictions, 4);
        assert_eq!(state.entries.len(), VULKAN_DECODE_GRAPH_CACHE_CAPACITY);
        assert_eq!(state.retired.len(), VULKAN_DECODE_GRAPH_MAX_RETIRED);
        state.retain_generation(1, 11);
        assert!(state.entries.is_empty());
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn gguf_vulkan_decode_graph_live_capture_and_replay_smoke() -> hanzo_ml::Result<()> {
        let Ok(dev) = Device::new_vulkan(0) else {
            return Ok(());
        };
        let state = StdMutex::new(GgufVulkanDecodeGraphState::default());
        let telemetry = AtomicForwardStepTelemetry::default();
        let ids1 = Tensor::from_vec(vec![3u32], (1, 1), &dev)?;
        let meta1 = make_meta(&dev, 2, 3, 3, &[1, 0], &[1, 0], 1)?;
        let mut s1 = base_step(&ids1, &[2], &[(0, 1)], &meta1, &[1]);
        s1.ngram_embed = Some(Tensor::from_vec(vec![2.0f32, 4.0f32], (1, 1, 2), &dev)?);
        let mut replay_cb = 0usize;
        let out1 = try_gguf_vulkan_decode_graph_forward(
            &state,
            s1,
            &telemetry,
            |_ids, ngram, _meta| ngram.unwrap().affine(2.0, 1.0),
            || replay_cb += 1,
        )?;
        assert_eq!(
            out1.unwrap().flatten_all()?.to_vec1::<f32>()?,
            vec![5.0, 9.0]
        );
        let ids2 = Tensor::from_vec(vec![4u32], (1, 1), &dev)?;
        let meta2 = make_meta(&dev, 3, 4, 4, &[1, 0], &[1, 0], 1)?;
        let mut s2 = base_step(&ids2, &[3], &[(0, 1)], &meta2, &[1]);
        s2.ngram_embed = Some(Tensor::from_vec(vec![10.0f32, -3.0f32], (1, 1, 2), &dev)?);
        let out2 = try_gguf_vulkan_decode_graph_forward(
            &state,
            s2,
            &telemetry,
            |_, _, _| unreachable!("cache hit must replay VkGraph"),
            || replay_cb += 1,
        )?;
        assert_eq!(
            out2.unwrap().flatten_all()?.to_vec1::<f32>()?,
            vec![21.0, -5.0]
        );
        assert_eq!((replay_cb, state.lock().unwrap().replays), (1, 1));
        Ok(())
    }
}
