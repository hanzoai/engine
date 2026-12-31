use super::*;
use std::any::Any;
use std::sync::atomic::{AtomicU8, Ordering};

use hanzo_quant::IsqType;
use rand::SeedableRng;
use tokenizers::Tokenizer;

use crate::device_map::{DeviceMapper, DummyDeviceMapper};
use crate::kv_cache::{HybridCacheConfig, HybridLayerType, RecurrentLayerConfig};
use crate::paged_attention::{
    CacheConfig, CacheEngine, KvCacheLayout, ModelConfigMetadata, PagedCacheType,
};
use crate::pipeline::chat_template::ChatTemplate;
use crate::pipeline::{
    AnyMoePipelineMixin, CacheManagerMixin, GeneralMetadata, IsqPipelineMixin, MetadataMixin,
    Modalities, ModelKind, PreProcessingMixin, SupportedModality,
};
use crate::prefix_cacher::PrefixCacheManagerV2;
use crate::sequence::test_sequence;

const TEST_VOCAB: usize = 32;

const FAULT_NONE: u8 = 0;
const FAULT_ERROR: u8 = 1;
const FAULT_PANIC: u8 = 2;

#[test]
fn prune_to_live_shrinks_as_seqs_finish() {
    let mut caches: HashMap<usize, ()> = [0, 1, 2, 3].into_iter().map(|id| (id, ())).collect();
    assert_eq!(caches.len(), 4);

    // Sequences 1 and 3 finished this step; their draft caches must be released.
    prune_to_live(&mut caches, &[0, 2]);
    assert_eq!(caches.len(), 2);
    assert!(caches.contains_key(&0) && caches.contains_key(&2));
    assert!(!caches.contains_key(&1) && !caches.contains_key(&3));

    // All remaining sequences finished -> the map shrinks to empty (no leak).
    prune_to_live(&mut caches, &[]);
    assert!(caches.is_empty());

    // Live ids not present are harmless: still empty, no insertion.
    prune_to_live(&mut caches, &[7, 9]);
    assert!(caches.is_empty());
}

/// Stateful mock hybrid GDN + attention draft pipeline that genuinely mutates BOTH its
/// recurrent GDN pool state (using a rolling token checksum stored in `recurrent_state`)
/// AND its attention KV cache on every forward pass, emitting greedy argmax logits that
/// depend on the accumulated recurrent state + last attention key.
struct MockHybridDraftPipeline {
    cache: EitherCache,
    metadata: Arc<GeneralMetadata>,
    mapper: DummyDeviceMapper,
    forward_calls: Arc<Mutex<Vec<(usize, Vec<u32>)>>>,
    fault_mode: Arc<AtomicU8>,
}

impl MockHybridDraftPipeline {
    fn new(max_capacity: Option<usize>) -> Self {
        Self::with_cache_engine(max_capacity, None)
    }

    fn with_cache_engine(max_capacity: Option<usize>, cache_engine: Option<CacheEngine>) -> Self {
        let mut hc = HybridCache::new(
            HybridCacheConfig::uniform(
                vec![HybridLayerType::Recurrent, HybridLayerType::Attention],
                256,
                RecurrentLayerConfig {
                    conv_dim: 4,
                    conv_width: 2,
                    state_dims: vec![1, 2, 2],
                    conv_dtype: DType::F32,
                    state_dtype: DType::F32,
                },
            ),
            &Device::Cpu,
        )
        .expect("build mock hybrid cache");
        if let Some(cap) = max_capacity {
            hc.set_max_recurrent_slots(Some(cap));
        }
        Self {
            cache: EitherCache::Hybrid(Arc::new(Mutex::new(hc))),
            metadata: Arc::new(GeneralMetadata {
                max_seq_len: 256,
                llg_factory: None,
                no_kv_cache: false,
                no_prefix_cache: false,
                num_hidden_layers: 2,
                eos_tok: vec![],
                kind: ModelKind::Normal,
                is_xlora: false,
                activation_dtype: DType::F32,
                sliding_window: None,
                cache_config: None,
                cache_engine,
                model_metadata: None,
                modalities: Modalities {
                    input: vec![SupportedModality::Text],
                    output: vec![SupportedModality::Text],
                },
                qsa_sliding_capable: false,
            }),
            mapper: DummyDeviceMapper {
                nm_device: Device::Cpu,
            },
            forward_calls: Arc::new(Mutex::new(Vec::new())),
            fault_mode: Arc::new(AtomicU8::new(FAULT_NONE)),
        }
    }
}

impl PreProcessingMixin for MockHybridDraftPipeline {
    fn get_chat_template(&self) -> Option<Arc<ChatTemplate>> {
        None
    }
    fn get_input_processor_config(&self) -> Option<Arc<dyn Any>> {
        None
    }
}

impl IsqPipelineMixin for MockHybridDraftPipeline {
    fn re_isq_model(&mut self, _dtype: IsqType) -> anyhow::Result<()> {
        Ok(())
    }
}

impl CacheManagerMixin for MockHybridDraftPipeline {
    fn clone_in_cache(&self, _seqs: &mut [&mut Sequence]) {}
    fn clone_out_cache(&self, _seqs: &mut [&mut Sequence]) {}
    fn set_none_cache(
        &self,
        _seqs: &mut [&mut Sequence],
        _reset_non_granular: bool,
        _modify_draft_cache: bool,
        _load_preallocated_cache: bool,
    ) {
    }
    fn cache(&self) -> &EitherCache {
        &self.cache
    }
    fn has_hybrid_cache(&self) -> bool {
        true
    }
}

impl MetadataMixin for MockHybridDraftPipeline {
    fn device(&self) -> Device {
        Device::Cpu
    }
    fn tokenizer(&self) -> Option<Arc<Tokenizer>> {
        None
    }
    fn name(&self) -> String {
        "mock-hybrid-draft".to_string()
    }
    fn reset_non_granular_state(&self) {}
    fn get_metadata(&self) -> Arc<GeneralMetadata> {
        self.metadata.clone()
    }
    fn device_mapper(&self) -> Option<&dyn DeviceMapper> {
        Some(&self.mapper)
    }
}

impl AnyMoePipelineMixin for MockHybridDraftPipeline {}

#[async_trait::async_trait]
impl Pipeline for MockHybridDraftPipeline {
    fn forward_inputs(
        &mut self,
        inputs: Box<dyn Any>,
        _return_raw_logits: bool,
    ) -> Result<ForwardInputsResult> {
        match self.fault_mode.load(Ordering::SeqCst) {
            FAULT_ERROR => hanzo_ml::bail!("injected draft forward error"),
            FAULT_PANIC => panic!("injected draft forward panic"),
            _ => {}
        }

        let model_inputs = *inputs
            .downcast::<ModelInputs>()
            .expect("expected ModelInputs");
        let toks = model_inputs.input_ids.flatten_all()?.to_vec1::<u32>()?;
        let start = model_inputs.seqlen_offsets[0];
        self.forward_calls
            .lock()
            .unwrap()
            .push((start, toks.clone()));

        let mut hc = self.cache.hybrid();
        let slot = hc
            .state_indices_host()
            .and_then(|s| s.first().copied())
            .expect("hybrid draft forward must bind a recurrent slot") as usize;

        // Update recurrent state deterministically from previous state + new tokens.
        let mut acc_val: f32 = 0.0;
        for layer in hc.caches.iter_mut() {
            match layer {
                HybridLayerCache::Recurrent(pool) => {
                    pool.ensure_materialized()?;
                    let cur_off = pool.get_seqlen_offset(slot);
                    assert_eq!(
                        cur_off, start,
                        "hybrid recurrent offset ({cur_off}) must equal seqlen_offset ({start})"
                    );
                    let idx_t = Tensor::from_vec(vec![slot as u32], (1,), &Device::Cpu)?;
                    let prev_rec = pool
                        .gather_recurrent_state(&idx_t)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    let mut acc = prev_rec[0];
                    for (i, &t) in toks.iter().enumerate() {
                        let pos = (start + i + 1) as f32;
                        acc = (acc * 3.0 + (t as f32 + 1.0) * pos) % 997.0;
                    }
                    acc_val = acc;
                    let new_rec = Tensor::from_vec(
                        vec![acc, acc + 1.0, acc + 2.0, acc + 3.0],
                        (1, 1, 2, 2),
                        &Device::Cpu,
                    )?;
                    let new_conv = Tensor::from_vec(vec![acc; 8], (1, 4, 2), &Device::Cpu)?;
                    pool.scatter_recurrent_state(&[slot as u32], &new_rec)?;
                    pool.scatter_conv_state(&[slot as u32], &new_conv)?;
                    pool.set_seqlen_offset(slot, start + toks.len());
                }
                HybridLayerCache::Attention(kv) => {
                    assert_eq!(
                        kv.current_seq_len(),
                        start,
                        "hybrid attention len ({}) must equal seqlen_offset ({start})",
                        kv.current_seq_len()
                    );
                    let k = Tensor::full(acc_val, (1, 1, toks.len(), 2), &Device::Cpu)?;
                    let v = Tensor::full(acc_val, (1, 1, toks.len(), 2), &Device::Cpu)?;
                    kv.append(&k, &v)?;
                }
            }
        }

        let next_tok = ((acc_val as usize) % (TEST_VOCAB - 1)) + 1;
        let mut logits_vec = vec![-10.0f32; TEST_VOCAB];
        logits_vec[next_tok] = 10.0;
        let logits = Tensor::from_vec(logits_vec, (1, 1, TEST_VOCAB), &Device::Cpu)?;
        Ok(ForwardInputsResult::CausalGeneration { logits })
    }

    async fn sample_causal_gen(
        &self,
        _seqs: &mut [&mut Sequence],
        _logits: Vec<Tensor>,
        _prefix_cacher: &mut PrefixCacheManagerV2,
        _disable_eos_stop: bool,
        _rng: Arc<Mutex<Isaac64Rng>>,
    ) -> Result<()> {
        unreachable!()
    }

    fn category(&self) -> crate::ModelCategory {
        crate::ModelCategory::Text
    }
}

fn try_propose_tokens(
    proposer: &mut DraftModelProposer,
    toks: &[u32],
    seq_id: usize,
    rng: Arc<Mutex<Isaac64Rng>>,
) -> Result<Vec<u32>> {
    let base_len = toks.len() - 1;
    let anchor = *toks.last().unwrap();
    let seq = test_sequence(toks.to_vec(), None);
    let sampled_tokens = [anchor];
    let seq_ids = [seq_id];
    let base_lens = [base_len];
    let sequences = [&seq];
    let ctx = SpeculativeProposeBatchCtx {
        sampled_tokens: &sampled_tokens,
        sampled_tokens_emitted: true,
        seq_ids: &seq_ids,
        base_lens: &base_lens,
        sequences: &sequences,
        cache: super::super::SpeculativeKvCache::Normal,
        target_hiddens: None,
        target_hidden_layers: None,
        rng,
    };
    let batch = proposer.propose(ctx, None)?;
    Ok(batch.proposals[0].tokens.clone())
}

fn propose_tokens(
    proposer: &mut DraftModelProposer,
    toks: &[u32],
    seq_id: usize,
    rng: Arc<Mutex<Isaac64Rng>>,
) -> Vec<u32> {
    try_propose_tokens(proposer, toks, seq_id, rng).expect("draft propose must succeed")
}

#[test]
fn draft_proposer_rejects_paged_attention_backed_draft_pipeline_fail_closed() {
    let model_cfg = ModelConfigMetadata {
        max_seq_len: 64,
        num_layers: 1,
        hidden_size: 4,
        num_kv_heads: 1,
        num_attn_heads: 1,
        sliding_window: None,
        k_head_dim: 4,
        v_head_dim: 4,
        kv_cache_layout: KvCacheLayout::StandardNoFlashInfer,
    };
    let cache_cfg = CacheConfig {
        block_size: 16,
        num_gpu_blocks: 4,
        cache_type: PagedCacheType::Auto,
    };
    let cache_engine = CacheEngine::new(&model_cfg, &cache_cfg, DType::F32, &Device::Cpu, vec![])
        .expect("build cpu cache engine");
    let mock = MockHybridDraftPipeline::with_cache_engine(None, Some(cache_engine));
    let draft: DraftPipeline = Arc::new(AsyncMutex::new(mock));

    let err = DraftModelProposer::new(draft, 4)
        .err()
        .expect("PagedAttention-backed draft pipeline must be rejected fail-closed");
    assert!(
        err.to_string().contains("without PagedAttention"),
        "unexpected error: {err}"
    );
}

#[test]
fn hybrid_cache_draft_snapshot_rollback_matches_clean_forward_across_all_accept_cases() {
    let mock = MockHybridDraftPipeline::new(None);
    let calls = mock.forward_calls.clone();
    let draft: DraftPipeline = Arc::new(AsyncMutex::new(mock));
    let mut proposer =
        DraftModelProposer::new(draft.clone(), 4).expect("hybrid draft proposer must build");
    let rng = Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(42)));

    // Round 1: initial prompt [1, 2, 3] + anchor 4 (base_len = 3).
    let r1 = propose_tokens(&mut proposer, &[1, 2, 3, 4], 0, rng.clone());
    assert_eq!(r1.len(), 4);

    // Case A: 0 draft tokens accepted, target emits correction token 19.
    calls.lock().unwrap().clear();
    let r2_reject = propose_tokens(&mut proposer, &[1, 2, 3, 4, 19], 0, rng.clone());
    assert_eq!(
        calls.lock().unwrap().len(),
        4,
        "full rejection must restore anchor checkpoint with 0 re-prefill forwards"
    );
    let mut fresh_a = DraftModelProposer::new(draft.clone(), 4).unwrap();
    assert_eq!(
        r2_reject,
        propose_tokens(&mut fresh_a, &[1, 2, 3, 4, 19], 99, rng.clone()),
        "hybrid rollback on 0-accepted must match fresh forward bit-for-bit"
    );

    // Case B: partial acceptance — accept r2_reject[0..2], reject r2_reject[2], correction 25.
    let mut partial_toks = vec![1, 2, 3, 4, 19, r2_reject[0], r2_reject[1], 25];
    calls.lock().unwrap().clear();
    let r3_partial = propose_tokens(&mut proposer, &partial_toks, 0, rng.clone());
    {
        let recorded = calls.lock().unwrap();
        assert_eq!(recorded.len(), 5);
        assert_eq!(recorded[0], (5, vec![r2_reject[0], r2_reject[1]]));
    }
    let mut fresh_b = DraftModelProposer::new(draft.clone(), 4).unwrap();
    assert_eq!(
        r3_partial,
        propose_tokens(&mut fresh_b, &partial_toks, 98, rng.clone()),
        "hybrid partial-acceptance restore + short prefill must match fresh forward bit-for-bit"
    );

    // Case C: full acceptance — accept all 4 drafts r3_partial[0..4] + bonus token 27.
    partial_toks.extend_from_slice(&r3_partial);
    partial_toks.push(27);
    calls.lock().unwrap().clear();
    let r4_full = propose_tokens(&mut proposer, &partial_toks, 0, rng.clone());
    {
        let recorded = calls.lock().unwrap();
        assert_eq!(recorded.len(), 5);
        assert_eq!(recorded[0], (11, vec![r3_partial[3]]));
    }
    let mut fresh_c = DraftModelProposer::new(draft.clone(), 4).unwrap();
    assert_eq!(
        r4_full,
        propose_tokens(&mut fresh_c, &partial_toks, 97, rng.clone()),
        "hybrid full-acceptance post_propose restore must match fresh forward bit-for-bit"
    );
}

#[test]
fn shared_hybrid_draft_pipeline_isolates_two_proposers_and_preserves_live_slot() {
    let mock = MockHybridDraftPipeline::new(Some(1));
    let draft: DraftPipeline = Arc::new(AsyncMutex::new(mock));

    // Seed a live direct request in slot 0 on the shared draft pipeline.
    let live_sentinel = 777.5f32;
    {
        let guard = lock_draft_pipeline(&draft).unwrap();
        let mut hc = guard.cache().hybrid();
        let slot0 = hc.allocate_seq().expect("allocate live slot 0");
        assert_eq!(slot0, 0);
        if let Some(HybridLayerCache::Recurrent(pool)) = hc.get_mut(0) {
            pool.ensure_materialized().unwrap();
            let rec = Tensor::full(live_sentinel, (1, 1, 2, 2), &Device::Cpu).unwrap();
            let conv = Tensor::full(live_sentinel, (1, 4, 2), &Device::Cpu).unwrap();
            pool.scatter_recurrent_state(&[0], &rec).unwrap();
            pool.scatter_conv_state(&[0], &conv).unwrap();
            pool.set_seqlen_offset(0, 12);
        }
        hc.set_state_indices_host(Some(vec![0]));
    }

    let rng = Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(7)));
    let prompt_a = [2u32, 5, 8, 11];
    let prompt_b = [9u32, 14, 3, 21, 6];
    let expected_a = {
        let mut ref_a = DraftModelProposer::new(draft.clone(), 3).unwrap();
        propose_tokens(&mut ref_a, &prompt_a, 0, rng.clone())
    };
    let expected_b = {
        let mut ref_b = DraftModelProposer::new(draft.clone(), 3).unwrap();
        propose_tokens(&mut ref_b, &prompt_b, 0, rng.clone())
    };
    assert_ne!(expected_a, expected_b);

    let mut prop_a = DraftModelProposer::new(draft.clone(), 3).unwrap();
    let mut prop_b = DraftModelProposer::new(draft.clone(), 3).unwrap();

    let (got_a, got_b) = std::thread::scope(|s| {
        let h_a = s.spawn(|| {
            let r1 = propose_tokens(&mut prop_a, &prompt_a, 0, rng.clone());
            let mut next = prompt_a.to_vec();
            next.push(13);
            let r2 = propose_tokens(&mut prop_a, &next, 0, rng.clone());
            (r1, r2)
        });
        let h_b = s.spawn(|| {
            let r1 = propose_tokens(&mut prop_b, &prompt_b, 0, rng.clone());
            let mut next = prompt_b.to_vec();
            next.push(17);
            let r2 = propose_tokens(&mut prop_b, &next, 0, rng.clone());
            (r1, r2)
        });
        (h_a.join().unwrap(), h_b.join().unwrap())
    });

    assert_eq!(got_a.0, expected_a);
    assert_eq!(got_b.0, expected_b);

    let mut fresh_a2 = DraftModelProposer::new(draft.clone(), 3).unwrap();
    assert_eq!(
        got_a.1,
        propose_tokens(&mut fresh_a2, &[2, 5, 8, 11, 13], 0, rng.clone())
    );
    let mut fresh_b2 = DraftModelProposer::new(draft.clone(), 3).unwrap();
    assert_eq!(
        got_b.1,
        propose_tokens(&mut fresh_b2, &[9, 14, 3, 21, 6, 17], 0, rng.clone())
    );

    let guard = lock_draft_pipeline(&draft).unwrap();
    let hc = guard.cache().hybrid();
    assert_eq!(hc.state_indices_host(), Some(&[0u32][..]));
    assert_eq!(hc.recurrent_offset(0), Some(12));
    let idx_t = Tensor::from_vec(vec![0u32], (1,), &Device::Cpu).unwrap();
    if let Some(HybridLayerCache::Recurrent(pool)) = hc.get(0) {
        let rec = pool
            .gather_recurrent_state(&idx_t)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(rec.iter().all(|&v| (v - live_sentinel).abs() < 1e-6));
    }
}

#[test]
fn hybrid_raii_guard_restores_live_slot_and_frees_slots_on_error_and_panic() {
    let mock = MockHybridDraftPipeline::new(Some(2));
    let fault_mode = mock.fault_mode.clone();
    let draft: DraftPipeline = Arc::new(AsyncMutex::new(mock));

    // Seed live slot 0 + live attention KV state on the shared pipeline.
    let live_sentinel = 321.25f32;
    {
        let guard = lock_draft_pipeline(&draft).unwrap();
        let mut hc = guard.cache().hybrid();
        let slot0 = hc.allocate_seq().expect("allocate live slot 0");
        assert_eq!(slot0, 0);
        if let Some(HybridLayerCache::Recurrent(pool)) = hc.get_mut(0) {
            pool.ensure_materialized().unwrap();
            let rec = Tensor::full(live_sentinel, (1, 1, 2, 2), &Device::Cpu).unwrap();
            let conv = Tensor::full(live_sentinel, (1, 4, 2), &Device::Cpu).unwrap();
            pool.scatter_recurrent_state(&[0], &rec).unwrap();
            pool.scatter_conv_state(&[0], &conv).unwrap();
            pool.set_seqlen_offset(0, 7);
        }
        if let Some(HybridLayerCache::Attention(kv)) = hc.get_mut(1) {
            let k = Tensor::full(live_sentinel, (1, 1, 3, 2), &Device::Cpu).unwrap();
            let v = Tensor::full(live_sentinel, (1, 1, 3, 2), &Device::Cpu).unwrap();
            kv.append(&k, &v).unwrap();
        }
        hc.set_state_indices_host(Some(vec![0]));
    }

    let mut proposer = DraftModelProposer::new(draft.clone(), 3).unwrap();
    let rng = Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(99)));

    // 1. Error during forward_inputs: RAII Drop guard MUST free allocated slot 1 and restore
    //    live slot 0 + live attention len 3 + state_indices_host = [0].
    fault_mode.store(FAULT_ERROR, Ordering::SeqCst);
    assert!(try_propose_tokens(&mut proposer, &[1, 2, 3, 4], 0, rng.clone()).is_err());

    {
        let guard = lock_draft_pipeline(&draft).unwrap();
        let hc = guard.cache().hybrid();
        assert_eq!(hc.state_indices_host(), Some(&[0u32][..]));
        assert_eq!(hc.recurrent_offset(0), Some(7));
        if let Some(HybridLayerCache::Recurrent(pool)) = hc.get(0) {
            assert_eq!(pool.in_use_slots(), 1, "allocated draft slot must not leak on error");
        }
        if let Some(HybridLayerCache::Attention(kv)) = hc.get(1) {
            assert_eq!(kv.current_seq_len(), 3, "live attention KV must be restored on error");
        }
    }

    // 2. Panic during forward_inputs: RAII Drop guard MUST unwind cleanly with zero slot leaks.
    fault_mode.store(FAULT_PANIC, Ordering::SeqCst);
    let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = try_propose_tokens(&mut proposer, &[1, 2, 3, 4], 0, rng.clone());
    }));
    assert!(panic_res.is_err(), "expected injected panic");

    {
        let guard = lock_draft_pipeline(&draft).unwrap();
        let hc = guard.cache().hybrid();
        assert_eq!(hc.state_indices_host(), Some(&[0u32][..]));
        assert_eq!(hc.recurrent_offset(0), Some(7));
        if let Some(HybridLayerCache::Recurrent(pool)) = hc.get(0) {
            assert_eq!(pool.in_use_slots(), 1, "allocated draft slot must not leak on panic");
            let idx_t = Tensor::from_vec(vec![0u32], (1,), &Device::Cpu).unwrap();
            let rec = pool
                .gather_recurrent_state(&idx_t)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            assert!(rec.iter().all(|&v| (v - live_sentinel).abs() < 1e-6));
        }
        if let Some(HybridLayerCache::Attention(kv)) = hc.get(1) {
            assert_eq!(kv.current_seq_len(), 3, "live attention KV must be restored on panic");
        }
    }
}

#[test]
fn hybrid_installed_len_mismatch_triggers_full_reset_before_prefill() {
    let mock = MockHybridDraftPipeline::new(None);
    let draft: DraftPipeline = Arc::new(AsyncMutex::new(mock));
    let mut proposer = DraftModelProposer::new(draft.clone(), 3).unwrap();
    let rng = Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(19)));

    // Warm seq 0 on [1, 2, 3, 4].
    let _ = propose_tokens(&mut proposer, &[1, 2, 3, 4], 0, rng.clone());

    // Corrupt saved attention length so attention_len (2) != anchor_checkpoint.offset (4).
    if let DraftCacheBackend::Hybrid { caches, .. } = &mut proposer.backend {
        let st = caches.get_mut(&0).expect("seq 0 state present");
        for kv in st.attention_layers.iter_mut().flatten() {
            kv.set_len(2).unwrap();
        }
    } else {
        panic!("expected Hybrid backend");
    }

    // Proposing [1, 2, 3, 4, 19] detects a(2) != r(4) -> resets BOTH attention and recurrent to 0
    // and re-prefills cleanly, matching a brand-new proposer bit-for-bit!
    let recovered = propose_tokens(&mut proposer, &[1, 2, 3, 4, 19], 0, rng.clone());
    let mut fresh = DraftModelProposer::new(draft.clone(), 3).unwrap();
    assert_eq!(
        recovered,
        propose_tokens(&mut fresh, &[1, 2, 3, 4, 19], 88, rng.clone()),
        "attention/recurrent offset mismatch must trigger full reset before prefill"
    );

    // Also unit-test hybrid_installed_len directly for missing recurrent offset (slot=None with has_recurrent=true).
    let guard = lock_draft_pipeline(&draft).unwrap();
    let hc = guard.cache().hybrid();
    assert_eq!(
        hybrid_installed_len(&hc, true, None),
        HybridInstalledLen::Mismatched
    );
}

#[test]
fn hybrid_cache_handles_max_seq_len_overflow_and_prefix_mismatch_cleanly() {
    let mock = MockHybridDraftPipeline::new(None);
    let calls = mock.forward_calls.clone();
    let draft: DraftPipeline = Arc::new(AsyncMutex::new(mock));
    let mut proposer = DraftModelProposer::new(draft.clone(), 4).unwrap();
    let rng = Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(11)));

    let first = propose_tokens(&mut proposer, &[1, 2, 3, 4], 0, rng.clone());
    assert_eq!(first.len(), 4);

    // Adversarial 1: diverged prefix under the same seq_id must reset and match fresh forward.
    calls.lock().unwrap().clear();
    let diverged = propose_tokens(&mut proposer, &[1, 9, 9, 4, 22], 0, rng.clone());
    let mut fresh = DraftModelProposer::new(draft.clone(), 4).unwrap();
    assert_eq!(
        diverged,
        propose_tokens(&mut fresh, &[1, 9, 9, 4, 22], 55, rng.clone()),
        "exact prefix mismatch must reset hybrid recurrent state and match clean forward"
    );

    // Adversarial 2: base_len + gamma + 1 > max_seq_len (256) returns empty proposal without panic.
    let overflow_toks: Vec<u32> = (1..=253).map(|i| (i % 20) + 1).collect();
    calls.lock().unwrap().clear();
    let overflow_prop = propose_tokens(&mut proposer, &overflow_toks, 0, rng.clone());
    assert!(overflow_prop.is_empty());
    assert!(calls.lock().unwrap().is_empty());

    // Subsequent normal sequence still works cleanly with zero drift.
    let recovered = propose_tokens(&mut proposer, &[1, 2, 3, 4], 0, rng.clone());
    assert_eq!(recovered, first);

    // Adversarial 3: retain_seqs prunes finished hybrid sequence states cleanly.
    let _ = propose_tokens(&mut proposer, &[3, 4, 5], 1, rng.clone());
    proposer.retain_seqs(&[1]);
    if let DraftCacheBackend::Hybrid { caches, .. } = &proposer.backend {
        assert!(!caches.contains_key(&0));
        assert!(caches.contains_key(&1));
    } else {
        panic!("expected Hybrid backend");
    }
}
