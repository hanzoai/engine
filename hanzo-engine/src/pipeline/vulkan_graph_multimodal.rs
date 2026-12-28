//! Vulkan decode command-graph state, capture/replay runner, and fail-closed fallback for
//! [`crate::pipeline::MultimodalPipeline`] (VLM text-decode steps where `pixel_values.is_none()`).

#![cfg_attr(not(feature = "vulkan"), allow(dead_code))]

use std::sync::Mutex as StdMutex;

use hanzo_ml::{Device, Tensor};
use tracing::{info, warn};

use crate::paged_attention::{CacheConfig, PagedCacheType};
use crate::pipeline::text_models_inputs_processor::{FlashParams, PagedAttentionInputMetadata};
#[cfg(feature = "vulkan")]
use crate::pipeline::vulkan_graph::execute_vulkan_decode_graph;
use crate::pipeline::vulkan_graph::{
    is_vulkan_decode_graph_cache_supported, vulkan_decode_graphs_enabled, VulkanDecodeGraphState,
    VulkanDecodeGraphStats, VULKAN_DECODE_GRAPH_MAX_HEAD_DIM,
};
#[cfg(feature = "vulkan")]
use crate::pipeline::ModelForwardContext;
use crate::pipeline::{AtomicForwardStepTelemetry, MultimodalModel};

/// Per-pipeline Vulkan decode command-graph state for [`crate::pipeline::MultimodalPipeline`].
#[derive(Default)]
pub(crate) struct MultimodalVulkanDecodeGraphState {
    inner: VulkanDecodeGraphState,
}

impl MultimodalVulkanDecodeGraphState {
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn is_disabled(&self) -> bool {
        self.inner.is_disabled()
    }
    #[inline]
    pub(crate) fn record_eager_step(&mut self) {
        self.inner.record_eager_step();
    }
    #[allow(dead_code)]
    pub(crate) fn stats(&self) -> VulkanDecodeGraphStats {
        self.inner.stats()
    }
    pub(crate) fn disable(&mut self) -> bool {
        let first = !self.inner.is_disabled();
        self.inner.disable();
        first
    }
    pub(crate) fn clear(&mut self) -> VulkanDecodeGraphStats {
        self.inner.clear()
    }
}

/// Returns whether a multimodal model + device topology is eligible for Vulkan text-decode graphs.
pub(crate) fn multimodal_vulkan_decode_graph_eligible(
    model_supports_vulkan_graphs: bool,
    unique_device_count: usize,
) -> bool {
    unique_device_count <= 1 && model_supports_vulkan_graphs
}

/// Returns whether the paged KV cache dtype and attention head dimensions execute 100% on-device.
#[inline]
pub(crate) const fn multimodal_vulkan_decode_graph_cache_eligible(
    cache_type: PagedCacheType,
    k_head_dim: usize,
    v_head_dim: usize,
) -> bool {
    is_vulkan_decode_graph_cache_supported(cache_type)
        && k_head_dim <= VULKAN_DECODE_GRAPH_MAX_HEAD_DIM
        && v_head_dim <= VULKAN_DECODE_GRAPH_MAX_HEAD_DIM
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

/// Pure eligibility check for `MultimodalPipeline` Vulkan text-decode command graphs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_multimodal_vulkan_eligibility(
    model_supports_vulkan_graphs: bool,
    has_speculative_proposer: bool,
    unique_device_count: usize,
    graphs_enabled: bool,
    device_is_vulkan: bool,
    batch: usize,
    q_len: usize,
    seqlen_offsets: &[usize],
    context_lens: &[(usize, usize)],
    position_ids: &[usize],
    metadata: &PagedAttentionInputMetadata,
    cache_config: Option<&CacheConfig>,
    k_head_dim: usize,
    v_head_dim: usize,
) -> bool {
    if !graphs_enabled
        || !multimodal_vulkan_decode_graph_eligible(
            model_supports_vulkan_graphs,
            unique_device_count,
        )
        || has_speculative_proposer
    {
        return false;
    }
    let Some(cache_config) = cache_config else {
        return false;
    };
    if !multimodal_vulkan_decode_graph_cache_eligible(
        cache_config.cache_type,
        k_head_dim,
        v_head_dim,
    ) {
        return false;
    }
    let max_kv_len = metadata.max_context_len.unwrap_or_else(|| {
        seqlen_offsets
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
        return false;
    }
    if metadata.is_first_prompt_chunk
        || metadata.disable_cuda_graphs
        || metadata.num_cached_tokens.is_some()
    {
        return false;
    }
    q_len == 1
        && device_is_vulkan
        && seqlen_offsets.len() == batch
        && context_lens.len() == batch
        && position_ids.len() == batch
}

/// Satisfy a multimodal text-decode step (`pixel_values.is_none()`) via a captured Vulkan command
/// graph. Returns `Ok(None)` when ineligible, `Ok(Some(logits))` on replay or warmup + capture
/// (fail-closed on capture error), or `Err` on buffer refresh / replay error.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_multimodal_vulkan_decode_graph_forward(
    state_mutex: &StdMutex<MultimodalVulkanDecodeGraphState>,
    model: &(dyn MultimodalModel + Send + Sync),
    unique_device_count: usize,
    cache_config: Option<&CacheConfig>,
    input_ids: &Tensor,
    seqlen_offsets: &[usize],
    context_lens: &[(usize, usize)],
    position_ids: &[usize],
    paged_attn_meta: Option<(Vec<(Tensor, Tensor)>, &PagedAttentionInputMetadata)>,
    flash_meta: &FlashParams,
    forward_telemetry: &AtomicForwardStepTelemetry,
) -> hanzo_ml::Result<Option<Tensor>> {
    let Some((kv_cache, metadata)) = paged_attn_meta else {
        return Ok(None);
    };
    let (batch, q_len) = input_ids.dims2()?;
    let cfg = model.config();
    if !check_multimodal_vulkan_eligibility(
        model.supports_vulkan_decode_graphs(),
        model.has_speculative_proposer(),
        unique_device_count,
        vulkan_decode_graphs_enabled(),
        is_vulkan_device(input_ids.device()),
        batch,
        q_len,
        seqlen_offsets,
        context_lens,
        position_ids,
        metadata,
        cache_config,
        cfg.k_head_dim,
        cfg.v_head_dim,
    ) {
        return Ok(None);
    }
    let Some(cache_config) = cache_config else {
        return Ok(None);
    };

    #[cfg(feature = "vulkan")]
    {
        let mut state = state_mutex.lock().expect("Vulkan graph mutex poisoned");
        let before = state.inner.stats();
        let out = execute_vulkan_decode_graph(
            &mut state.inner,
            input_ids,
            metadata,
            seqlen_offsets,
            cache_config.block_size,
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
        )?;
        let after = state.inner.stats();
        if after.replays > before.replays {
            forward_telemetry.record_decode_replay();
        } else if after.captures > before.captures {
            forward_telemetry.record_decode_capture();
        }
        Ok(out)
    }

    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (
            state_mutex,
            kv_cache,
            cache_config,
            flash_meta,
            forward_telemetry,
        );
        Ok(None)
    }
}

pub(crate) fn disable_multimodal_vulkan_decode_graph(
    state_mutex: &StdMutex<MultimodalVulkanDecodeGraphState>,
    err: &hanzo_ml::Error,
) {
    let mut state = state_mutex.lock().expect("Vulkan graph mutex poisoned");
    if state.disable() {
        warn!("Multimodal Vulkan decode graphs disabled after capture/replay error: {err}");
    }
}

pub(crate) fn cleanup_multimodal_vulkan_decode_graph(
    state_mutex: &StdMutex<MultimodalVulkanDecodeGraphState>,
    model_id: &str,
    eligible: bool,
) {
    let mut state = state_mutex.lock().expect("Vulkan graph mutex poisoned");
    let stats = state.clear();
    info!(
        "multimodal vulkan_decode_graph summary: model={} eligible={} enabled={} captures={} replays={} evictions={} eager_steps={} disabled={}",
        model_id, eligible, vulkan_decode_graphs_enabled(),
        stats.captures, stats.replays, stats.evictions, stats.eager_steps, stats.disabled,
    );
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Mutex as StdMutex;

    use hanzo_ml::{Device, Tensor};

    use super::{
        check_multimodal_vulkan_eligibility, cleanup_multimodal_vulkan_decode_graph,
        disable_multimodal_vulkan_decode_graph, multimodal_vulkan_decode_graph_cache_eligible,
        multimodal_vulkan_decode_graph_eligible, MultimodalVulkanDecodeGraphState,
    };
    use crate::paged_attention::{CacheConfig, PagedCacheType};
    use crate::pipeline::text_models_inputs_processor::PagedAttentionInputMetadata;
    use crate::pipeline::vulkan_graph::{
        VulkanDecodeGraphMetadataBuffers, VULKAN_DECODE_GRAPH_MAX_HEAD_DIM,
    };

    fn make_cfg(cache_type: PagedCacheType) -> CacheConfig {
        CacheConfig {
            block_size: 16,
            num_gpu_blocks: 64,
            cache_type,
            backing: Default::default(),
        }
    }

    fn make_vlm_meta(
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

    #[test]
    fn multimodal_vulkan_eligibility_and_step_guards() -> hanzo_ml::Result<()> {
        assert!(!multimodal_vulkan_decode_graph_eligible(false, 1));
        assert!(!multimodal_vulkan_decode_graph_eligible(true, 2));
        assert!(multimodal_vulkan_decode_graph_eligible(true, 1));
        assert!(multimodal_vulkan_decode_graph_eligible(true, 0));
        assert!(multimodal_vulkan_decode_graph_cache_eligible(
            PagedCacheType::Auto,
            128,
            128
        ));
        assert!(multimodal_vulkan_decode_graph_cache_eligible(
            PagedCacheType::Int8,
            VULKAN_DECODE_GRAPH_MAX_HEAD_DIM,
            VULKAN_DECODE_GRAPH_MAX_HEAD_DIM
        ));
        for bad in [
            PagedCacheType::F8E4M3,
            PagedCacheType::Q4,
            PagedCacheType::Q3,
        ] {
            assert!(!multimodal_vulkan_decode_graph_cache_eligible(
                bad, 128, 128
            ));
        }

        let dev = &Device::Cpu;
        let meta = make_vlm_meta(dev, 20, 21, 50, &[0, 1], &[0, 1, 2, 3], 10)?;
        let auto_cfg = make_cfg(PagedCacheType::Auto);
        let q4_cfg = make_cfg(PagedCacheType::Q4);
        struct Args<'a> {
            sup: bool,
            spec: bool,
            devs: usize,
            en: bool,
            vk: bool,
            b: usize,
            q: usize,
            m: &'a PagedAttentionInputMetadata,
            cfg: Option<&'a CacheConfig>,
            vhd: usize,
        }
        let eval = |mutate: fn(&mut Args<'_>)| {
            let mut a = Args {
                sup: true,
                spec: false,
                devs: 1,
                en: true,
                vk: true,
                b: 1,
                q: 1,
                m: &meta,
                cfg: Some(&auto_cfg),
                vhd: 128,
            };
            mutate(&mut a);
            check_multimodal_vulkan_eligibility(
                a.sup,
                a.spec,
                a.devs,
                a.en,
                a.vk,
                a.b,
                a.q,
                &[20],
                &[(0, 1)],
                &[20],
                a.m,
                a.cfg,
                128,
                a.vhd,
            )
        };
        assert!(eval(|_| {}));
        assert!(!eval(|a| a.sup = false));
        assert!(!eval(|a| a.spec = true));
        assert!(!eval(|a| a.devs = 2));
        assert!(!eval(|a| a.en = false));
        assert!(!eval(|a| a.vk = false));
        assert!(!eval(|a| a.q = 2));
        assert!(!eval(|a| a.b = 2));
        assert!(!eval(|a| a.cfg = None));
        assert!(!eval(|a| a.vhd = VULKAN_DECODE_GRAPH_MAX_HEAD_DIM + 1));
        assert!(!check_multimodal_vulkan_eligibility(
            true,
            false,
            1,
            true,
            true,
            1,
            1,
            &[20],
            &[(0, 1)],
            &[20],
            &meta,
            Some(&q4_cfg),
            128,
            128,
        ));
        let mut first = meta.clone();
        first.is_first_prompt_chunk = true;
        assert!(!check_multimodal_vulkan_eligibility(
            true,
            false,
            1,
            true,
            true,
            1,
            1,
            &[20],
            &[(0, 1)],
            &[20],
            &first,
            Some(&auto_cfg),
            128,
            128,
        ));
        Ok(())
    }

    #[test]
    fn multimodal_vulkan_vlm_buffers_and_fail_closed_disable() -> hanzo_ml::Result<()> {
        let dev = &Device::Cpu;
        let loc = dev.location();
        let meta1 = make_vlm_meta(dev, 20, 21, 50, &[0, 1], &[0, 1, 2, 3], 10)?;
        let (mut bufs, rebound) = VulkanDecodeGraphMetadataBuffers::new(&meta1, &[20], 16)?;
        assert_eq!(
            (rebound.max_context_len, rebound.full_max_context_len),
            (Some(32), Some(64))
        );

        let meta2 = make_vlm_meta(dev, 21, 22, 51, &[0, 2], &[0, 1, 2, 4], 11)?;
        bufs.copy_from(&meta2, &[21])?;
        assert_eq!(rebound.slot_mappings[&loc].to_vec1::<i64>()?, vec![21]);
        assert_eq!(
            rebound.context_lens.as_ref().unwrap()[&loc].to_vec1::<u32>()?,
            vec![22]
        );
        assert_eq!(
            rebound.full_context_lens.as_ref().unwrap()[&loc].to_vec1::<u32>()?,
            vec![51]
        );
        assert_eq!(
            rebound.full_block_tables.as_ref().unwrap()[&loc].to_vec2::<u32>()?,
            vec![vec![0, 1, 2, 4]]
        );
        assert_eq!(
            rebound.rope_positions.as_ref().unwrap()[&loc].to_vec1::<u32>()?,
            vec![21]
        );

        let state = StdMutex::new(MultimodalVulkanDecodeGraphState::default());
        state.lock().unwrap().record_eager_step();
        assert_eq!(state.lock().unwrap().stats().eager_steps, 1);
        disable_multimodal_vulkan_decode_graph(&state, &hanzo_ml::Error::msg("simulated failure"));
        assert!(state.lock().unwrap().is_disabled());
        cleanup_multimodal_vulkan_decode_graph(&state, "gemma3-vlm", true);
        assert_eq!(state.lock().unwrap().stats().cached_entries, 0);
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn multimodal_vulkan_decode_graph_live_capture_and_replay_smoke() -> hanzo_ml::Result<()> {
        let Ok(dev) = Device::new_vulkan(0) else {
            return Ok(());
        };
        let mut state = MultimodalVulkanDecodeGraphState::default();
        let ids1 = Tensor::from_vec(vec![11u32], (1, 1), &dev)?;
        let meta1 = make_vlm_meta(&dev, 20, 21, 50, &[0, 1], &[0, 1, 2, 3], 10)?;
        let out1 = super::execute_vulkan_decode_graph(
            &mut state.inner,
            &ids1,
            &meta1,
            &[20],
            16,
            |g_ids, _g_meta| g_ids.to_dtype(hanzo_ml::DType::F32)?.affine(3.0, 1.0),
        )?;
        assert_eq!(out1.unwrap().flatten_all()?.to_vec1::<f32>()?, vec![34.0]);
        let ids2 = Tensor::from_vec(vec![7u32], (1, 1), &dev)?;
        let meta2 = make_vlm_meta(&dev, 21, 22, 51, &[0, 2], &[0, 1, 2, 4], 11)?;
        let out2 = super::execute_vulkan_decode_graph(
            &mut state.inner,
            &ids2,
            &meta2,
            &[21],
            16,
            |_, _| unreachable!("cache hit must replay captured VkGraph"),
        )?;
        assert_eq!(out2.unwrap().flatten_all()?.to_vec1::<f32>()?, vec![22.0]);
        assert_eq!((state.stats().captures, state.stats().replays), (1, 1));
        Ok(())
    }
}
