use std::any::Any;
use std::collections::HashMap;
use std::sync::Arc;

use hanzo_ml::{DType, Device, DeviceLocation, Tensor, Var};

use crate::amoe::AnyMoeBaseModelMixin;
use crate::kv_cache::EitherCache;
use crate::models::zen7_adapters::Zen7PersonalizationPin;
use crate::models::zen7_telemetry::DecodeGraphFallbackReason;
use crate::paged_attention::{CacheConfig, ModelConfigMetadata};
use crate::pipeline::loaders::{MultimodalModel, NormalModel};
use crate::pipeline::text_models_inputs_processor::{FlashParams, PagedAttentionInputMetadata};
use crate::pipeline::{IsqModel, ModelForwardContext};
use crate::speculative::SpeculativeTargetMixin;
use crate::xlora_models::NonGranularState;

use super::multimodal::{
    check_multimodal_eligibility, MultimodalRocmDecodeGraphEntry, MultimodalRocmDecodeGraphState,
};
use super::normal::{
    check_normal_eligibility, NormalRocmDecodeGraphEntry, NormalRocmDecodeGraphState,
    OverlayEligibilityFlags,
};
use super::{
    rocm_decode_graphs_enabled, zen6_rocm_decode_graphs_enabled, RocmDecodeGraphKey,
    RocmDecodeGraphMetadataBuffers, FP8_KV_SCALE_WARMUP_STEPS, ROCM_DECODE_GRAPH_CACHE_CAPACITY,
};

fn paged_decode_metadata(
    dev: &Device,
    slot: i64,
    ctx_len: u32,
    full_ctx_len: u32,
    block_table: &[u32],
    full_block_table: &[u32],
    block_sig: Option<Vec<u64>>,
    full_block_sig: Option<Vec<u64>>,
) -> PagedAttentionInputMetadata {
    let loc = dev.location();
    let mut meta = PagedAttentionInputMetadata::dummy(dev).unwrap();
    meta.is_first_prompt_chunk = false;
    meta.block_size = Some(16);
    meta.slot_mappings = HashMap::from([(loc, Tensor::new(&[slot], dev).unwrap())]);
    meta.context_lens = Some(HashMap::from([(
        loc,
        Tensor::new(&[ctx_len], dev).unwrap(),
    )]));
    meta.full_context_lens = Some(HashMap::from([(
        loc,
        Tensor::new(&[full_ctx_len], dev).unwrap(),
    )]));
    meta.block_tables = Some(HashMap::from([(
        loc,
        Tensor::from_slice(block_table, (1, block_table.len()), dev).unwrap(),
    )]));
    meta.full_block_tables = Some(HashMap::from([(
        loc,
        Tensor::from_slice(full_block_table, (1, full_block_table.len()), dev).unwrap(),
    )]));
    meta.max_context_len = Some(ctx_len as usize);
    meta.full_max_context_len = Some(full_ctx_len as usize);
    meta.block_table_signature = block_sig;
    meta.full_block_table_signature = full_block_sig;
    meta
}

fn dummy_cache_config() -> CacheConfig {
    CacheConfig {
        block_size: 16,
        num_gpu_blocks: 32,
        cache_type: crate::paged_attention::PagedCacheType::Auto,
        backing: Default::default(),
    }
}

fn dummy_model_config() -> ModelConfigMetadata {
    ModelConfigMetadata {
        max_seq_len: 1024,
        num_layers: 1,
        hidden_size: 64,
        num_kv_heads: 1,
        num_attn_heads: 1,
        sliding_window: None,
        k_head_dim: 64,
        v_head_dim: 64,
        kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
    }
}

struct MockNormalModel {
    dev: Device,
    cache: EitherCache,
    cfg: ModelConfigMetadata,
    cuda_graphs: bool,
    rocm_override: Option<bool>,
    can_use: bool,
    single_seq_only: bool,
    ineligible_reason: Option<DecodeGraphFallbackReason>,
    has_speculative: bool,
}

impl MockNormalModel {
    fn new(cuda_graphs: bool) -> Self {
        Self {
            dev: Device::Cpu,
            cache: EitherCache::Normal(crate::kv_cache::NormalCache::new(1, 16)),
            cfg: dummy_model_config(),
            cuda_graphs,
            rocm_override: None,
            can_use: true,
            single_seq_only: false,
            ineligible_reason: None,
            has_speculative: false,
        }
    }
}

impl IsqModel for MockNormalModel {
    fn get_layers(
        &mut self,
    ) -> (
        Vec<(&mut Arc<dyn hanzo_quant::QuantMethod>, Option<usize>)>,
        &dyn crate::device_map::DeviceMapper,
    ) {
        unimplemented!()
    }
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
}

impl AnyMoeBaseModelMixin for MockNormalModel {}

impl SpeculativeTargetMixin for MockNormalModel {
    fn has_speculative_proposer(&self) -> bool {
        self.has_speculative
    }
}

impl NormalModel for MockNormalModel {
    fn forward(
        &self,
        _input_ids: &Tensor,
        _ctx: &mut ModelForwardContext<'_>,
    ) -> hanzo_ml::Result<Tensor> {
        unimplemented!()
    }
    fn xlora_forward(
        &self,
        _input_ids: &Tensor,
        _input_ids_full: &Tensor,
        _seqlen_offsets: &[usize],
        _seqlen_offsets_full: &[usize],
        _no_kv_cache: bool,
        _non_granular_state: &Option<NonGranularState>,
        _context_lens: Vec<(usize, usize)>,
        _position_ids: Vec<usize>,
        _flash_params: &FlashParams,
        _flash_params_full: &FlashParams,
    ) -> hanzo_ml::Result<Tensor> {
        unimplemented!()
    }
    fn cache(&self) -> &EitherCache {
        &self.cache
    }
    fn cache_mut(&mut self) -> &mut EitherCache {
        &mut self.cache
    }
    fn device(&self) -> &Device {
        &self.dev
    }
    fn is_xlora(&self) -> bool {
        false
    }
    fn max_seq_len(&self) -> usize {
        1024
    }
    fn config(&self) -> &ModelConfigMetadata {
        &self.cfg
    }
    fn supports_cuda_decode_graphs(&self) -> bool {
        self.cuda_graphs
    }
    fn supports_rocm_decode_graphs(&self) -> bool {
        self.rocm_override
            .unwrap_or_else(|| self.supports_cuda_decode_graphs())
    }
    fn can_use_cuda_decode_graph(&self, _seqlen_offsets: &[usize]) -> bool {
        self.can_use
    }
    fn decode_graph_ineligible_reason(
        &self,
        _seqlen_offsets: &[usize],
    ) -> Option<DecodeGraphFallbackReason> {
        self.ineligible_reason
    }
    fn cuda_decode_graph_single_seq_only(&self) -> bool {
        self.single_seq_only
    }
}

struct MockMultimodalModel {
    dev: Device,
    cache: EitherCache,
    cfg: ModelConfigMetadata,
    cuda_graphs: bool,
    rocm_override: Option<bool>,
    can_use: bool,
    single_seq_only: bool,
    has_speculative: bool,
}

impl MockMultimodalModel {
    fn new(cuda_graphs: bool) -> Self {
        Self {
            dev: Device::Cpu,
            cache: EitherCache::Normal(crate::kv_cache::NormalCache::new(1, 16)),
            cfg: dummy_model_config(),
            cuda_graphs,
            rocm_override: None,
            can_use: true,
            single_seq_only: false,
            has_speculative: false,
        }
    }
}

impl IsqModel for MockMultimodalModel {
    fn get_layers(
        &mut self,
    ) -> (
        Vec<(&mut Arc<dyn hanzo_quant::QuantMethod>, Option<usize>)>,
        &dyn crate::device_map::DeviceMapper,
    ) {
        unimplemented!()
    }
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
}

impl AnyMoeBaseModelMixin for MockMultimodalModel {}

impl SpeculativeTargetMixin for MockMultimodalModel {
    fn has_speculative_proposer(&self) -> bool {
        self.has_speculative
    }
}

impl MultimodalModel for MockMultimodalModel {
    fn forward(
        &self,
        _input_ids: &Tensor,
        _pixel_values: Option<Tensor>,
        _model_specific_args: Box<dyn Any>,
        _ctx: &mut ModelForwardContext<'_>,
    ) -> hanzo_ml::Result<Tensor> {
        unimplemented!()
    }
    fn device(&self) -> &Device {
        &self.dev
    }
    fn cache(&self) -> &EitherCache {
        &self.cache
    }
    fn cache_mut(&mut self) -> &mut EitherCache {
        &mut self.cache
    }
    fn max_seq_len(&self) -> usize {
        1024
    }
    fn config(&self) -> &ModelConfigMetadata {
        &self.cfg
    }
    fn default_model_specific_args(&self, _input_ids: &Tensor) -> Box<dyn Any> {
        Box::new(())
    }
    fn supports_cuda_decode_graphs(&self) -> bool {
        self.cuda_graphs
    }
    fn supports_rocm_decode_graphs(&self) -> bool {
        self.rocm_override
            .unwrap_or_else(|| self.supports_cuda_decode_graphs())
    }
    fn can_use_rocm_decode_graph(&self, _seqlen_offsets: &[usize]) -> bool {
        self.can_use
    }
    fn rocm_decode_graph_single_seq_only(&self) -> bool {
        self.single_seq_only
    }
}

fn make_normal_entry(
    dev: &Device,
    key: RocmDecodeGraphKey,
    meta: &PagedAttentionInputMetadata,
) -> NormalRocmDecodeGraphEntry<()> {
    let ids = Tensor::zeros((1, 1), DType::U32, dev).unwrap();
    let (buffers, rebound) = RocmDecodeGraphMetadataBuffers::new(meta, &[1], 16).unwrap();
    NormalRocmDecodeGraphEntry {
        key,
        graph: (),
        input_ids: Var::from_tensor(&ids).unwrap(),
        ngram_embed: None,
        metadata_buffers: buffers,
        _metadata: rebound,
        _personalization_pin: Zen7PersonalizationPin::none(0),
        logits: Tensor::zeros((1, 4), DType::F32, dev).unwrap(),
    }
}

fn make_multimodal_entry(
    dev: &Device,
    key: RocmDecodeGraphKey,
    meta: &PagedAttentionInputMetadata,
) -> MultimodalRocmDecodeGraphEntry<()> {
    let ids = Tensor::zeros((1, 1), DType::U32, dev).unwrap();
    let (buffers, rebound) = RocmDecodeGraphMetadataBuffers::new(meta, &[1], 16).unwrap();
    MultimodalRocmDecodeGraphEntry {
        key,
        graph: (),
        input_ids: Var::from_tensor(&ids).unwrap(),
        metadata_buffers: buffers,
        _metadata: rebound,
        logits: Tensor::zeros((1, 4), DType::F32, dev).unwrap(),
    }
}

#[test]
fn rocm_decode_graph_key_distinguishes_passes_and_zen6_default_enabled() {
    assert!(zen6_rocm_decode_graphs_enabled());
    assert!(rocm_decode_graphs_enabled());
    let dev = Device::Cpu;
    let ids = Tensor::zeros((1, 1), DType::U32, &dev).unwrap();
    let meta = PagedAttentionInputMetadata::dummy(&dev).unwrap();
    let k1 = RocmDecodeGraphKey::new(&ids, &meta, 16)
        .unwrap()
        .with_passes(1);
    let k3 = RocmDecodeGraphKey::new(&ids, &meta, 16)
        .unwrap()
        .with_passes(3);
    let k9 = RocmDecodeGraphKey::new(&ids, &meta, 16)
        .unwrap()
        .with_passes(9);
    assert_eq!(k1, RocmDecodeGraphKey::new(&ids, &meta, 16).unwrap());
    assert_ne!(k1, k3);
    assert_ne!(k3, k9);
}

#[test]
fn rocm_decode_graph_key_distinguishes_buckets_and_generation_state() {
    let dev = Device::Cpu;
    let ids = Tensor::zeros((1, 1), DType::U32, &dev).unwrap();
    let m1 = paged_decode_metadata(
        &dev,
        5,
        6,
        6,
        &[1, 2],
        &[3, 4],
        Some(vec![1]),
        Some(vec![2]),
    );
    // Same block-table shape (2 blocks -> bucket 32) but advancing context len: MUST share key!
    let m2 = paged_decode_metadata(
        &dev,
        6,
        7,
        7,
        &[1, 2],
        &[3, 4],
        Some(vec![1]),
        Some(vec![2]),
    );
    // Larger full_block_tables bucket (3 blocks -> bucket 48): MUST differ!
    let m3 = paged_decode_metadata(
        &dev,
        7,
        8,
        8,
        &[1, 2],
        &[3, 4, 5],
        Some(vec![1]),
        Some(vec![3]),
    );

    let k1 = RocmDecodeGraphKey::new(&ids, &m1, 16).unwrap();
    let k2 = RocmDecodeGraphKey::new(&ids, &m2, 16).unwrap();
    let k3 = RocmDecodeGraphKey::new(&ids, &m3, 16).unwrap();
    assert_eq!(k1, k2);
    assert_ne!(k1, k3);

    assert_ne!(
        k1.clone().with_recurrent_slot(Some(0)),
        k1.clone().with_recurrent_slot(Some(1))
    );
    assert_ne!(
        k1.clone().with_recurrent_pool_gen(1),
        k1.clone().with_recurrent_pool_gen(2)
    );
    assert_ne!(
        k1.clone().with_overlay_rev(0),
        k1.clone().with_overlay_rev(1)
    );
    assert_ne!(
        k1.clone().with_personalization(10, 1),
        k1.clone().with_personalization(11, 1)
    );
    let qsa_cfg = crate::models::qsa::Config::new(4, 64, 8, 64).unwrap();
    assert_ne!(
        k1.clone().with_qsa_mode(None, &[1], &m1, 16),
        k1.clone().with_qsa_mode(Some(qsa_cfg), &[1], &m1, 16)
    );
}

#[test]
fn rocm_decode_graph_metadata_refreshes_windowed_and_full_buffers_in_place() {
    let dev = Device::Cpu;
    let loc = DeviceLocation::Cpu;
    let warmup = paged_decode_metadata(
        &dev,
        10,
        11,
        25,
        &[1, 2],
        &[3, 4, 5],
        Some(vec![100]),
        Some(vec![200]),
    );
    let rec0 = Tensor::new(&[0u32], &dev).unwrap();
    let (mut buffers, rebound) = RocmDecodeGraphMetadataBuffers::new_with_qsa_and_recurrent(
        &warmup,
        &[10],
        16,
        None,
        Some(&rec0),
    )
    .unwrap();

    // Bucketed max lengths are fixed capacities (num_blocks * block_size), not live lengths.
    assert_eq!(rebound.max_context_len, Some(2 * 16));
    assert_eq!(rebound.full_max_context_len, Some(3 * 16));

    // Step 1: advance token with unchanged block-table signatures.
    // slot_mappings, context_lens, full_context_lens, rope_positions, recurrent_state_indices
    // MUST refresh in place inside the tensors aliased by `rebound`.
    let step1 = paged_decode_metadata(
        &dev,
        11,
        12,
        26,
        &[99, 99],     // unchanged signature -> should NOT overwrite
        &[88, 88, 88], // unchanged signature -> should NOT overwrite
        Some(vec![100]),
        Some(vec![200]),
    );
    let rec1 = Tensor::new(&[3u32], &dev).unwrap();
    buffers
        .copy_from_with_recurrent(&step1, &[11], Some(&rec1))
        .unwrap();

    assert_eq!(
        rebound.slot_mappings[&loc].to_vec1::<i64>().unwrap(),
        vec![11]
    );
    assert_eq!(
        rebound.context_lens.as_ref().unwrap()[&loc]
            .to_vec1::<u32>()
            .unwrap(),
        vec![12]
    );
    assert_eq!(
        rebound.full_context_lens.as_ref().unwrap()[&loc]
            .to_vec1::<u32>()
            .unwrap(),
        vec![26]
    );
    assert_eq!(
        rebound.rope_positions.as_ref().unwrap()[&loc]
            .to_vec1::<u32>()
            .unwrap(),
        vec![11]
    );
    assert_eq!(
        rebound.recurrent_state_indices.as_ref().unwrap()[&loc]
            .to_vec1::<u32>()
            .unwrap(),
        vec![3]
    );
    // Block tables were skipped because signatures matched.
    assert_eq!(
        rebound.block_tables.as_ref().unwrap()[&loc]
            .to_vec2::<u32>()
            .unwrap(),
        vec![vec![1, 2]]
    );
    assert_eq!(
        rebound.full_block_tables.as_ref().unwrap()[&loc]
            .to_vec2::<u32>()
            .unwrap(),
        vec![vec![3, 4, 5]]
    );

    // Step 2: signature changes -> BOTH windowed and full block tables refresh in place.
    let step2 = paged_decode_metadata(
        &dev,
        12,
        13,
        27,
        &[7, 8],
        &[9, 10, 11],
        Some(vec![101]),
        Some(vec![201]),
    );
    buffers
        .copy_from_with_recurrent(&step2, &[12], Some(&rec1))
        .unwrap();
    assert_eq!(
        rebound.block_tables.as_ref().unwrap()[&loc]
            .to_vec2::<u32>()
            .unwrap(),
        vec![vec![7, 8]]
    );
    assert_eq!(
        rebound.full_block_tables.as_ref().unwrap()[&loc]
            .to_vec2::<u32>()
            .unwrap(),
        vec![vec![9, 10, 11]]
    );
    assert_eq!(
        rebound.full_context_lens.as_ref().unwrap()[&loc]
            .to_vec1::<u32>()
            .unwrap(),
        vec![27]
    );
}

#[test]
fn normal_rocm_decode_graph_eligibility_and_default_trait_delegation() {
    let dev = Device::Cpu;
    let meta = paged_decode_metadata(&dev, 1, 2, 2, &[0], &[0], Some(vec![1]), Some(vec![1]));
    let cache_cfg = dummy_cache_config();

    let mut model = MockNormalModel::new(true);
    // Default supports_rocm_decode_graphs delegates to supports_cuda_decode_graphs.
    assert!(model.supports_rocm_decode_graphs());
    assert_eq!(
        check_normal_eligibility(
            &model,
            true,
            true,
            false,
            1,
            1,
            &[1],
            &[(1, 1)],
            &[1],
            &[],
            &meta,
            Some(&cache_cfg),
            None,
            &[],
        ),
        Ok(1)
    );

    // ROCM_GRAPHS=0 / GRAPHS=0 / PERF=0 disables graph path.
    assert_eq!(
        check_normal_eligibility(
            &model,
            false,
            true,
            false,
            1,
            1,
            &[1],
            &[(1, 1)],
            &[1],
            &[],
            &meta,
            Some(&cache_cfg),
            None,
            &[],
        ),
        Err(DecodeGraphFallbackReason::DisabledOrUnsupported)
    );

    // Non-ROCm device or q_len > 1 stays eager.
    assert_eq!(
        check_normal_eligibility(
            &model,
            true,
            false,
            false,
            1,
            1,
            &[1],
            &[(1, 1)],
            &[1],
            &[],
            &meta,
            Some(&cache_cfg),
            None,
            &[],
        ),
        Err(DecodeGraphFallbackReason::DisabledOrUnsupported)
    );
    assert_eq!(
        check_normal_eligibility(
            &model,
            true,
            true,
            false,
            1,
            2,
            &[1],
            &[(1, 1)],
            &[1],
            &[],
            &meta,
            Some(&cache_cfg),
            None,
            &[],
        ),
        Err(DecodeGraphFallbackReason::PrefillOrCachedTokens)
    );

    // single_seq_only blocks batch > 1.
    model.single_seq_only = true;
    assert_eq!(
        check_normal_eligibility(
            &model,
            true,
            true,
            false,
            2,
            1,
            &[1, 2],
            &[(1, 1), (1, 1)],
            &[1, 2],
            &[],
            &meta,
            Some(&cache_cfg),
            None,
            &[],
        ),
        Err(DecodeGraphFallbackReason::BatchGtOne)
    );
    model.single_seq_only = false;

    // Contextual memory gate, value-proj delta, and batched active overlay fall back eagerly.
    let gated = OverlayEligibilityFlags {
        has_contextual_gate: true,
        has_value_proj_delta: false,
        is_active: true,
    };
    assert_eq!(
        check_normal_eligibility(
            &model,
            true,
            true,
            false,
            1,
            1,
            &[1],
            &[(1, 1)],
            &[1],
            &[],
            &meta,
            Some(&cache_cfg),
            Some(gated),
            &[],
        ),
        Err(DecodeGraphFallbackReason::ContextualMemoryGate)
    );
    let vp_delta = OverlayEligibilityFlags {
        has_contextual_gate: false,
        has_value_proj_delta: true,
        is_active: true,
    };
    assert_eq!(
        check_normal_eligibility(
            &model,
            true,
            true,
            false,
            1,
            1,
            &[1],
            &[(1, 1)],
            &[1],
            &[],
            &meta,
            Some(&cache_cfg),
            Some(vp_delta),
            &[],
        ),
        Err(DecodeGraphFallbackReason::ValueProjDelta)
    );
    let active_batched = OverlayEligibilityFlags {
        has_contextual_gate: false,
        has_value_proj_delta: false,
        is_active: true,
    };
    assert_eq!(
        check_normal_eligibility(
            &model,
            true,
            true,
            false,
            2,
            1,
            &[1, 2],
            &[(1, 1), (1, 1)],
            &[1, 2],
            &[],
            &meta,
            Some(&cache_cfg),
            Some(active_batched),
            &[],
        ),
        Err(DecodeGraphFallbackReason::BatchGtOne)
    );

    // Explicit ROCm override=false blocks even when CUDA is true.
    model.rocm_override = Some(false);
    assert_eq!(
        check_normal_eligibility(
            &model,
            true,
            true,
            false,
            1,
            1,
            &[1],
            &[(1, 1)],
            &[1],
            &[],
            &meta,
            Some(&cache_cfg),
            None,
            &[],
        ),
        Err(DecodeGraphFallbackReason::DisabledOrUnsupported)
    );
}

#[test]
fn normal_rocm_decode_graph_state_fail_closed_eviction_and_generation() {
    let dev = Device::Cpu;
    let ids = Tensor::zeros((1, 1), DType::U32, &dev).unwrap();
    let meta = paged_decode_metadata(&dev, 1, 2, 2, &[0], &[0], Some(vec![1]), Some(vec![1]));
    let mut state = NormalRocmDecodeGraphState::<()>::default();

    // FP8 KV warmup deferral honors FP8_KV_SCALE_WARMUP_STEPS (KV_SCALE_UPDATE_ITERATION).
    let warmup_steps = FP8_KV_SCALE_WARMUP_STEPS;
    for _ in 0..warmup_steps {
        assert!(state.should_defer_fp8_kv_warmup(true));
    }
    assert!(!state.should_defer_fp8_kv_warmup(true));

    // LRU eviction at ROCM_DECODE_GRAPH_CACHE_CAPACITY.
    for rev in 0..(ROCM_DECODE_GRAPH_CACHE_CAPACITY as u32 + 2) {
        let key = RocmDecodeGraphKey::new(&ids, &meta, 16)
            .unwrap()
            .with_overlay_rev(rev)
            .with_recurrent_pool_gen(7)
            .with_personalization(0, 3);
        state.insert_entry(make_normal_entry(&dev, key, &meta));
    }
    assert_eq!(state.entries.len(), ROCM_DECODE_GRAPH_CACHE_CAPACITY);
    assert_eq!(state.evictions, 2);

    // Multi-pass capture failure denies only that key without disabling 1-pass cache.
    let mp_key = RocmDecodeGraphKey::new(&ids, &meta, 16)
        .unwrap()
        .with_passes(3)
        .with_recurrent_pool_gen(7)
        .with_personalization(0, 3);
    assert!(!state.record_capture_failure(mp_key.clone(), 3));
    assert!(!state.disabled);
    assert!(state.denied.contains(&mp_key));
    assert_eq!(state.entries.len(), ROCM_DECODE_GRAPH_CACHE_CAPACITY);

    // Generation bump invalidates stale entries and denied keys.
    state.retain_generation(8, 3);
    assert!(state.entries.is_empty());
    assert!(state.denied.is_empty());

    // 1-pass capture failure disables fail-closed and clears cache.
    let k1 = RocmDecodeGraphKey::new(&ids, &meta, 16).unwrap();
    state.insert_entry(make_normal_entry(&dev, k1.clone(), &meta));
    let hit = state.take_entry(&k1).expect("cached entry hit");
    state.entries.push(hit);
    assert!(state.record_capture_failure(k1, 1));
    assert!(state.disabled);
    assert!(state.entries.is_empty());
    assert!(!state.disable_fail_closed());
}

#[test]
fn multimodal_rocm_decode_graph_eligibility_and_fail_closed_fallback() {
    let dev = Device::Cpu;
    let ids = Tensor::zeros((1, 1), DType::U32, &dev).unwrap();
    let meta = paged_decode_metadata(&dev, 1, 2, 2, &[0], &[0], Some(vec![1]), Some(vec![1]));
    let cache_cfg = dummy_cache_config();

    let mut model = MockMultimodalModel::new(true);
    assert!(model.supports_rocm_decode_graphs());
    assert!(check_multimodal_eligibility(
        &model,
        true,
        true,
        1,
        1,
        &[1],
        &[(1, 1)],
        &[1],
        &meta,
        Some(&cache_cfg),
    ));

    // Disabled flag, non-ROCm device, prefill q_len > 1, speculative proposer, missing cache config.
    assert!(!check_multimodal_eligibility(
        &model,
        false,
        true,
        1,
        1,
        &[1],
        &[(1, 1)],
        &[1],
        &meta,
        Some(&cache_cfg),
    ));
    assert!(!check_multimodal_eligibility(
        &model,
        true,
        false,
        1,
        1,
        &[1],
        &[(1, 1)],
        &[1],
        &meta,
        Some(&cache_cfg),
    ));
    assert!(!check_multimodal_eligibility(
        &model,
        true,
        true,
        1,
        2,
        &[1],
        &[(1, 1)],
        &[1],
        &meta,
        Some(&cache_cfg),
    ));
    assert!(!check_multimodal_eligibility(
        &model,
        true,
        true,
        1,
        1,
        &[1],
        &[(1, 1)],
        &[1],
        &meta,
        None,
    ));

    model.single_seq_only = true;
    assert!(!check_multimodal_eligibility(
        &model,
        true,
        true,
        2,
        1,
        &[1, 2],
        &[(1, 1), (1, 1)],
        &[1, 2],
        &meta,
        Some(&cache_cfg),
    ));
    model.single_seq_only = false;

    model.can_use = false;
    assert!(!check_multimodal_eligibility(
        &model,
        true,
        true,
        1,
        1,
        &[1],
        &[(1, 1)],
        &[1],
        &meta,
        Some(&cache_cfg),
    ));
    model.can_use = true;

    model.has_speculative = true;
    assert!(!check_multimodal_eligibility(
        &model,
        true,
        true,
        1,
        1,
        &[1],
        &[(1, 1)],
        &[1],
        &meta,
        Some(&cache_cfg),
    ));

    // State cache eviction, FP8 warmup deferral, cache lookup + fail-closed disable.
    let mut state = MultimodalRocmDecodeGraphState::<()>::default();
    for _ in 0..FP8_KV_SCALE_WARMUP_STEPS {
        assert!(state.should_defer_fp8_kv_warmup(true));
    }
    assert!(!state.should_defer_fp8_kv_warmup(true));
    let mut last_key = None;
    for rev in 0..(ROCM_DECODE_GRAPH_CACHE_CAPACITY as u32 + 1) {
        let key = RocmDecodeGraphKey::new(&ids, &meta, 16)
            .unwrap()
            .with_overlay_rev(rev);
        last_key = Some(key.clone());
        state.insert_entry(make_multimodal_entry(&dev, key, &meta));
    }
    assert_eq!(state.entries.len(), ROCM_DECODE_GRAPH_CACHE_CAPACITY);
    assert_eq!(state.evictions, 1);
    let hit = state
        .take_entry(last_key.as_ref().unwrap())
        .expect("multimodal cache hit");
    state.entries.push(hit);

    assert!(state.disable_fail_closed());
    assert!(state.disabled);
    assert!(state.entries.is_empty());
    assert!(!state.disable_fail_closed());
}
