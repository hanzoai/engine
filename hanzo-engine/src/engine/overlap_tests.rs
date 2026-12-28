//! Unit tests for `OverlapScheduler`: lookahead hits, EOS/stop/max_tokens/preemption
//! invalidation and zero-leak KV/recurrent-slot rollback, and `OVERLAP_SCHED` toggle.

use std::{
    sync::{Arc, Mutex as StdMutex},
    time::Duration,
};
use tokio::sync::mpsc::channel;

use crate::{
    engine::{
        overlap_scheduler::{
            InvalidationReason, LookaheadOutcome, OverlapScheduler, OverlapTelemetry,
            SequenceStepSnapshot,
        },
        IntervalLogger,
    },
    get_mut_arcmutex,
    paged_attention::{
        kv_cache_manager::KVCacheManager, CacheConfig, PagedAttentionScheduler,
        PagedAttentionSchedulerConfig, PagedCacheType,
    },
    response::Response,
    sampler::Logprobs,
    scheduler::Scheduler,
    sequence::{
        SeqStepType, Sequence, SequenceGroup, SequenceRecognizer, SequenceState, StopReason,
    },
};

const BLOCK_SIZE: usize = 16;

fn make_seq(id: usize, prompt_tokens: usize, max_len: Option<usize>) -> Sequence {
    let (tx, _rx) = channel::<Response>(32);
    let sampler =
        crate::sampler::Sampler::new(None, 0, None, None, None, None, None, 32, 1.0, 0.0, vec![])
            .unwrap();
    let group = Arc::new(tokio::sync::Mutex::new(SequenceGroup::new(
        1, true, true, None,
    )));
    let tokens: Vec<u32> = (0..prompt_tokens).map(|i| (i + 1) as u32).collect();
    Sequence::new_waiting(
        tokens,
        "test".to_string(),
        id,
        1_000,
        1,
        tx,
        sampler,
        vec![],
        vec![],
        max_len,
        false,
        false,
        group,
        0,
        1,
        SequenceRecognizer::None,
        None,
        None,
        None,
        None,
        None,
        Some(BLOCK_SIZE),
        None,
        None,
        SeqStepType::PromptAndDecode,
        None,
        None,
        None,
        false,
        vec![2],
    )
}

fn append_one_token(seq: &mut Sequence, token: u32, is_done: Option<StopReason>) {
    let lp = Logprobs {
        token,
        logprob: -0.1,
        bytes: Some("a".to_string()),
        top_logprobs: None,
    };
    seq.add_token(lp, b"a".to_vec(), &is_done);
    if let Some(reason) = is_done {
        seq.set_state(SequenceState::Done(reason));
    }
}

#[test]
fn lookahead_commits_steady_state_decode_and_computes_exact_slot() {
    let telemetry = Arc::new(OverlapTelemetry::default());
    let sched = OverlapScheduler::new(true, Arc::clone(&telemetry));
    let mut kv_mgr = KVCacheManager::new(16, BLOCK_SIZE, false, vec![0]);

    let mut seq = make_seq(1, 5, Some(10));
    seq.set_state(SequenceState::RunningCompletion);
    assert!(kv_mgr.allocate_slots(1, 6, &[]).is_some());
    let snap = SequenceStepSnapshot::capture(&seq, &kv_mgr);

    let plan = sched
        .prepare_lookahead(&[snap], BLOCK_SIZE)
        .expect("steady decode must produce lookahead plan");
    assert!(!plan.entries[0].needs_new_block);
    assert!(!plan.entries[0].predicted_finished_on_t);

    append_one_token(&mut seq, 42, None);
    let seq_arc = Arc::new(StdMutex::new(seq));
    let outcome = sched.reconcile_and_commit(
        plan,
        vec![Arc::clone(&seq_arc)],
        &mut kv_mgr,
        0,
        0,
        false,
        false,
    );

    match outcome {
        LookaheadOutcome::Committed(committed) => {
            assert_eq!(committed.scheduled.len(), 1);
            let block_id = kv_mgr.get_block_ids(1).unwrap()[0];
            let expected_slot = i64::try_from(block_id * BLOCK_SIZE + 5).unwrap();
            assert_eq!(
                committed.entries[0].precomputed_slot_t1,
                Some(expected_slot)
            );
        }
        LookaheadOutcome::Invalidated { reason, .. } => {
            panic!("expected commit, got invalidation {reason:?}");
        }
    }
    let stats = telemetry.snapshot();
    assert_eq!(stats.lookahead_prepared, 1);
    assert_eq!(stats.lookahead_hits, 1);
    assert_eq!(stats.overlapped_steps, 1);
    assert_eq!(stats.lookahead_invalidations, 0);
}

#[test]
fn lookahead_invalidates_and_rolls_back_blocks_on_eos_stop_and_preemption() {
    let telemetry = Arc::new(OverlapTelemetry::default());
    let sched = OverlapScheduler::new(true, Arc::clone(&telemetry));
    let mut kv_mgr = KVCacheManager::new(16, BLOCK_SIZE, false, vec![0]);
    let initial_free = kv_mgr.num_free_blocks();

    let mut seq = make_seq(7, 15, None);
    seq.set_state(SequenceState::RunningCompletion);
    seq.set_recurrent_state_idx(Some(3));
    assert!(kv_mgr.allocate_slots(7, 16, &[]).is_some());
    assert_eq!(kv_mgr.num_free_blocks(), initial_free - 1);

    // 1. Speculatively preallocate block 2 for step t+1, then step t hits EOS -> must roll back.
    let snap = SequenceStepSnapshot::capture(&seq, &kv_mgr);
    let mut plan = sched.prepare_lookahead(&[snap], BLOCK_SIZE).unwrap();
    assert!(plan.entries[0].needs_new_block);
    let pre = sched
        .speculative_preallocate_step_t1(&mut plan, &mut kv_mgr)
        .unwrap();
    assert_eq!(pre, 1);
    assert_eq!(kv_mgr.num_free_blocks(), initial_free - 2);
    assert_eq!(kv_mgr.get_block_ids(7).unwrap().len(), 2);

    append_one_token(&mut seq, 2, Some(StopReason::Eos));
    let seq_arc = Arc::new(StdMutex::new(seq));
    let outcome = sched.reconcile_and_commit(
        plan,
        vec![Arc::clone(&seq_arc)],
        &mut kv_mgr,
        0,
        0,
        false,
        false,
    );
    assert!(matches!(
        outcome,
        LookaheadOutcome::Invalidated {
            reason: InvalidationReason::EosOrStop,
            rolled_back_blocks: 1,
        }
    ));
    assert_eq!(kv_mgr.get_block_ids(7).unwrap().len(), 1);
    assert_eq!(kv_mgr.num_free_blocks(), initial_free - 1);
    kv_mgr.free(7);
    assert_eq!(kv_mgr.num_free_blocks(), initial_free);

    // 2. Stop-string invalidation + zero leaked blocks.
    let mut seq2 = make_seq(8, 15, None);
    seq2.set_state(SequenceState::RunningCompletion);
    assert!(kv_mgr.allocate_slots(8, 16, &[]).is_some());
    let snap2 = SequenceStepSnapshot::capture(&seq2, &kv_mgr);
    let mut plan2 = sched.prepare_lookahead(&[snap2], BLOCK_SIZE).unwrap();
    assert_eq!(
        sched.speculative_preallocate_step_t1(&mut plan2, &mut kv_mgr),
        Ok(1)
    );
    append_one_token(
        &mut seq2,
        99,
        Some(StopReason::StopString {
            stop_string_idx: 0,
            completion_bytes_pos: 0,
        }),
    );
    let outcome2 = sched.reconcile_and_commit(
        plan2,
        vec![Arc::new(StdMutex::new(seq2))],
        &mut kv_mgr,
        0,
        0,
        false,
        false,
    );
    assert!(matches!(
        outcome2,
        LookaheadOutcome::Invalidated {
            reason: InvalidationReason::EosOrStop,
            rolled_back_blocks: 1,
        }
    ));
    kv_mgr.free(8);
    assert_eq!(kv_mgr.num_free_blocks(), initial_free);

    // 3. KV exhaustion (preemption needed): 2 sequences cross block boundary, only 1 free block.
    //    First succeeds, second fails -> first MUST roll back atomically so zero blocks leak.
    let mut tight_kv = KVCacheManager::new(4, BLOCK_SIZE, false, vec![0]);
    let mut s_a = make_seq(10, 15, None);
    let mut s_b = make_seq(11, 15, None);
    s_a.set_state(SequenceState::RunningCompletion);
    s_b.set_state(SequenceState::RunningCompletion);
    assert!(tight_kv.allocate_slots(10, 16, &[]).is_some());
    assert!(tight_kv.allocate_slots(11, 16, &[]).is_some());
    assert_eq!(tight_kv.num_free_blocks(), 1);

    let snaps = vec![
        SequenceStepSnapshot::capture(&s_a, &tight_kv),
        SequenceStepSnapshot::capture(&s_b, &tight_kv),
    ];
    let plan_tight = sched.prepare_lookahead(&snaps, BLOCK_SIZE).unwrap();
    append_one_token(&mut s_a, 10, None);
    append_one_token(&mut s_b, 11, None);
    let outcome_tight = sched.reconcile_and_commit(
        plan_tight,
        vec![Arc::new(StdMutex::new(s_a)), Arc::new(StdMutex::new(s_b))],
        &mut tight_kv,
        0,
        0,
        false,
        false,
    );
    assert!(matches!(
        outcome_tight,
        LookaheadOutcome::Invalidated {
            reason: InvalidationReason::PreemptionNeeded,
            ..
        }
    ));
    assert_eq!(tight_kv.num_free_blocks(), 1);
    assert_eq!(tight_kv.get_block_ids(10).unwrap().len(), 1);
    assert_eq!(tight_kv.get_block_ids(11).unwrap().len(), 1);

    let stats = telemetry.snapshot();
    assert_eq!(stats.lookahead_blocks_preallocated, 3);
    assert_eq!(stats.lookahead_blocks_rolled_back, 3);
    assert_eq!(stats.lookahead_invalidations_eos_stop, 2);
    assert_eq!(stats.lookahead_invalidations_preemption, 1);
}

#[test]
fn lookahead_respects_hybrid_recurrent_slots_and_prefix_cache_boundaries() {
    let telemetry = Arc::new(OverlapTelemetry::default());
    let sched = OverlapScheduler::new(true, Arc::clone(&telemetry));
    let logger = IntervalLogger::new(Duration::from_secs(3600), None);

    let mut pa_sched = PagedAttentionScheduler::new(
        PagedAttentionSchedulerConfig { max_num_seqs: 4 },
        CacheConfig {
            block_size: BLOCK_SIZE,
            num_gpu_blocks: 8,
            cache_type: PagedCacheType::default(),
            backing: Default::default(),
        },
    );
    pa_sched.set_prefix_caching_enabled_sync(true);

    let mut seq = make_seq(21, 16, None);
    seq.set_recurrent_state_idx(Some(2));
    <PagedAttentionScheduler as Scheduler>::add_seq(&mut pa_sched, seq);
    let out = pa_sched.schedule(&logger);
    assert_eq!(out.scheduled.len(), 1);
    {
        let g = get_mut_arcmutex!(out.scheduled[0]);
        g.set_state(SequenceState::RunningCompletion);
    }

    let kv_arc = pa_sched.kv_cache_manager.clone();
    let snap = {
        let g = get_mut_arcmutex!(out.scheduled[0]);
        let kv = get_mut_arcmutex!(kv_arc);
        SequenceStepSnapshot::capture(&g, &kv)
    };
    let plan = sched.prepare_lookahead(&[snap], BLOCK_SIZE).unwrap();
    assert!(plan.any_prefix_cache_boundary());

    {
        let mut g = get_mut_arcmutex!(out.scheduled[0]);
        append_one_token(&mut g, 55, None);
    }
    let outcome = {
        let mut kv = get_mut_arcmutex!(kv_arc);
        sched.reconcile_and_commit(plan, out.scheduled.clone(), &mut kv, 0, 0, true, false)
    };
    assert!(matches!(
        outcome,
        LookaheadOutcome::Invalidated {
            reason: InvalidationReason::PrefixCacheBoundary,
            rolled_back_blocks: 0,
        }
    ));

    // Recurrent slot change / release also fails closed.
    let snap2 = {
        let g = get_mut_arcmutex!(out.scheduled[0]);
        let kv = get_mut_arcmutex!(kv_arc);
        SequenceStepSnapshot::capture(&g, &kv)
    };
    let plan2 = sched.prepare_lookahead(&[snap2], BLOCK_SIZE).unwrap();
    {
        let mut g = get_mut_arcmutex!(out.scheduled[0]);
        append_one_token(&mut g, 56, None);
        g.set_recurrent_state_idx(None);
    }
    let outcome2 = {
        let mut kv = get_mut_arcmutex!(kv_arc);
        sched.reconcile_and_commit(plan2, out.scheduled.clone(), &mut kv, 0, 0, false, false)
    };
    assert!(matches!(
        outcome2,
        LookaheadOutcome::Invalidated {
            reason: InvalidationReason::RecurrentSlotChanged,
            rolled_back_blocks: 0,
        }
    ));

    // Finish and reap -> zero leaked recurrent slots and zero leaked KV blocks.
    {
        let mut g = get_mut_arcmutex!(out.scheduled[0]);
        g.set_recurrent_state_idx(Some(2));
        g.set_state(SequenceState::Done(StopReason::Eos));
    }
    let finished_slots =
        <PagedAttentionScheduler as Scheduler>::get_finished_recurrent_indices(&pa_sched);
    assert_eq!(finished_slots, vec![2]);
    pa_sched.free_finished_sequence_groups();
    let kv = get_mut_arcmutex!(kv_arc);
    assert_eq!(kv.num_free_blocks(), kv.num_usable_blocks());
}

#[test]
fn committed_lookahead_rollback_on_new_arrival_leaks_zero_blocks() {
    let telemetry = Arc::new(OverlapTelemetry::default());
    let sched = OverlapScheduler::new(true, Arc::clone(&telemetry));
    let mut kv_mgr = KVCacheManager::new(16, BLOCK_SIZE, false, vec![0]);
    let initial_free = kv_mgr.num_free_blocks();

    let mut seq = make_seq(31, 15, None);
    seq.set_state(SequenceState::RunningCompletion);
    assert!(kv_mgr.allocate_slots(31, 16, &[]).is_some());
    assert_eq!(kv_mgr.num_free_blocks(), initial_free - 1);

    let snap = SequenceStepSnapshot::capture(&seq, &kv_mgr);
    let plan = sched.prepare_lookahead(&[snap], BLOCK_SIZE).unwrap();
    append_one_token(&mut seq, 42, None);

    let mut committed = match sched.reconcile_and_commit(
        plan,
        vec![Arc::new(StdMutex::new(seq))],
        &mut kv_mgr,
        0,
        0,
        false,
        false,
    ) {
        LookaheadOutcome::Committed(c) => c,
        LookaheadOutcome::Invalidated { reason, .. } => {
            panic!("expected commit before arrival, got {reason:?}");
        }
    };
    assert_eq!(kv_mgr.get_block_ids(31).unwrap().len(), 2);
    assert_eq!(kv_mgr.num_free_blocks(), initial_free - 2);

    // Simulate a new request arriving on rx before step t+1 executes.
    let freed = sched.rollback_committed(
        &mut committed,
        &mut kv_mgr,
        InvalidationReason::NewArrivalOrPrefill,
    );
    assert_eq!(freed, 1);
    assert_eq!(kv_mgr.get_block_ids(31).unwrap().len(), 1);
    assert_eq!(kv_mgr.num_free_blocks(), initial_free - 1);
    kv_mgr.free(31);
    assert_eq!(kv_mgr.num_free_blocks(), initial_free);
}

#[test]
fn disabled_overlap_scheduler_forces_legacy_path() {
    let telemetry = Arc::new(OverlapTelemetry::default());
    let sched = OverlapScheduler::new(false, Arc::clone(&telemetry));
    assert!(!sched.is_enabled());

    let mut kv_mgr = KVCacheManager::new(8, BLOCK_SIZE, false, vec![0]);
    let seq = make_seq(1, 4, None);
    seq.set_state(SequenceState::RunningCompletion);
    assert!(kv_mgr.allocate_slots(1, 5, &[]).is_some());
    let snap = SequenceStepSnapshot::capture(&seq, &kv_mgr);

    assert!(sched.prepare_lookahead(&[snap], BLOCK_SIZE).is_none());
    let stats = telemetry.snapshot();
    assert_eq!(stats.overlapped_steps, 0);
    assert_eq!(stats.lookahead_prepared, 0);
}
