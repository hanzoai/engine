//! Deterministic regression and sustained stress tests for hybrid recurrent-state pool
//! ownership, RAII reclamation, bounded admission, starvation prevention, overlap scheduling,
//! and cross-request state isolation.

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::collections::{HashMap, HashSet, VecDeque};
use std::num::NonZeroUsize;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;
use std::time::Duration;

use hanzo_ml::{DType, Device, IndexOp, Tensor};
use tokio::sync::mpsc::{channel, Receiver, Sender};

use crate::{
    engine::{
        hybrid_prefix::{
            find_duplicate_recurrent_slot_rows, find_longest_recurrent_prefix_snapshot,
            ForwardProgressMonitor,
        },
        logger::IntervalLogger,
        overlap_scheduler::{
            InvalidationReason, LookaheadOutcome, OverlapScheduler, OverlapTelemetry,
            SequenceStepSnapshot,
        },
    },
    get_mut_arcmutex,
    kv_cache::{
        HybridCache, HybridCacheConfig, HybridLayerCache, HybridLayerType, RecurrentLayerConfig,
        RecurrentPoolMetrics,
    },
    models::gdn::{forward_pooled, GdnLayerCache, PoolSlots},
    paged_attention::{
        block_hash::compute_block_hashes, CacheConfig, PagedAttentionScheduler,
        PagedAttentionSchedulerConfig, PagedCacheType,
    },
    prefix_cacher::{PrefixCacheManagerV2, RecurrentPrefixScope},
    response::Response,
    sampler::Sampler,
    scheduler::{DefaultScheduler, DefaultSchedulerMethod, Scheduler},
    sequence::{
        SeqStepType, Sequence, SequenceGroup, SequenceRecognizer, SequenceState, StopReason,
    },
};

const BLOCK_SIZE: usize = 16;

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }
}

fn quiet_logger() -> IntervalLogger {
    IntervalLogger::new(Duration::from_secs(3600), None)
}

fn make_hybrid_cache(cap: usize) -> HybridCache {
    let dev = Device::Cpu;
    let cfg = HybridCacheConfig::uniform(
        vec![
            HybridLayerType::Recurrent,
            HybridLayerType::Attention,
            HybridLayerType::Recurrent,
        ],
        1024,
        RecurrentLayerConfig {
            conv_dim: 4,
            conv_width: 2,
            state_dims: vec![1, 2, 2],
            conv_dtype: DType::F32,
            state_dtype: DType::F32,
        },
    );
    let mut cache = HybridCache::new(cfg, &dev).expect("hybrid cache");
    cache.set_max_recurrent_slots(Some(cap));
    // Materialize up to `cap` slots once and free them so capacity == cap deterministically.
    let mut leases = Vec::with_capacity(cap);
    for i in 0..cap {
        leases.push(
            cache
                .acquire_slot_lease(Some(10_000 + i))
                .expect("initial warm slot"),
        );
    }
    for lease in leases {
        assert!(cache.release_slot_lease(lease));
    }
    cache.verify_pool_invariants().expect("initial invariants");
    assert_eq!(cache.effective_recurrent_capacity(), cap);
    assert_eq!(cache.active_recurrent_slots(), 0);
    assert_eq!(cache.free_recurrent_slots(), cap);
    cache
}

fn make_scheduler(
    max_num_seqs: usize,
    num_gpu_blocks: usize,
    prefix_caching: bool,
    chunk_size: Option<usize>,
) -> PagedAttentionScheduler {
    let mut sched = PagedAttentionScheduler::new(
        PagedAttentionSchedulerConfig { max_num_seqs },
        CacheConfig {
            block_size: BLOCK_SIZE,
            num_gpu_blocks,
            cache_type: PagedCacheType::default(),
        },
    );
    sched.set_prefix_caching_enabled_sync(prefix_caching);
    sched.set_prefill_chunk_size(chunk_size);
    sched
}

fn make_sequence(
    id: usize,
    tokens: Vec<u32>,
    max_len: Option<usize>,
    block_size: Option<usize>,
    cancel_on_disconnect: bool,
) -> (Sequence, Receiver<Response>) {
    let (tx, rx) = channel::<Response>(4);
    let seq = make_sequence_with_tx(id, tokens, max_len, block_size, cancel_on_disconnect, tx);
    (seq, rx)
}

fn make_sequence_with_tx(
    id: usize,
    tokens: Vec<u32>,
    max_len: Option<usize>,
    block_size: Option<usize>,
    cancel_on_disconnect: bool,
    tx: Sender<Response>,
) -> Sequence {
    let sampler =
        Sampler::new(None, 0, None, None, None, None, None, 32, 1.0, 0.0, vec![]).unwrap();
    let group = Arc::new(tokio::sync::Mutex::new(SequenceGroup::new(
        1, false, true, None,
    )));
    let mut seq = Sequence::new_waiting(
        tokens,
        format!("req-{id}"),
        id,
        id as u128,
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
        0,
        SequenceRecognizer::None,
        None,
        None,
        None,
        None,
        None,
        block_size,
        None,
        None,
        SeqStepType::PromptAndDecode,
        None,
        None,
        None,
        false,
        vec![],
    );
    seq.set_cancel_on_disconnect(cancel_on_disconnect);
    seq
}

/// Deterministic, non-commutative token-dependent recurrent update so any cross-request bleed,
/// stale state, missed reset, or corrupt snapshot causes an immediate numerical mismatch.
fn apply_recurrent_tokens(
    cache: &mut HybridCache,
    slot_idx: usize,
    tokens: &[u32],
) -> hanzo_ml::Result<()> {
    for &tok in tokens {
        let t = (tok as f32 % 97.0 + 1.0) * 0.0137;
        let offset = cache.recurrent_offset(slot_idx).unwrap_or(0);
        for layer_idx in [0usize, 2usize] {
            let layer_bias = (layer_idx as f32 + 1.0) * 0.11;
            if let Some(HybridLayerCache::Recurrent(pool)) = cache.get_mut(layer_idx) {
                forward_pooled(
                    pool,
                    PoolSlots::One {
                        slot: slot_idx,
                        offset,
                    },
                    layer_idx,
                    false,
                    |c: &mut GdnLayerCache| {
                        let dev = c.conv_state.device().clone();
                        let decay_c = Tensor::full(0.75f32, c.conv_state.shape(), &dev)?;
                        let add_c = Tensor::full(t + layer_bias, c.conv_state.shape(), &dev)?;
                        c.conv_state = ((&c.conv_state * &decay_c)? + &add_c)?;

                        let decay_r = Tensor::full(0.875f32, c.recurrent_state.shape(), &dev)?;
                        let add_r = Tensor::full(
                            t * 2.0 + layer_bias * 0.5,
                            c.recurrent_state.shape(),
                            &dev,
                        )?;
                        c.recurrent_state = ((&c.recurrent_state * &decay_r)? + &add_r)?;
                        c.seqlen_offset += 1;
                        Ok(c.recurrent_state.clone())
                    },
                )?;
            }
        }
    }
    Ok(())
}

/// Replicates `Engine::admit_hybrid_recurrent_slots` + `restore_hybrid_recurrent_prefixes`
/// against a real `PagedAttentionScheduler`, `HybridCache`, and `PrefixCacheManagerV2`.
fn admit_and_restore_batch(
    sched: &mut PagedAttentionScheduler,
    cache: &mut HybridCache,
    prefix_cacher: &mut PrefixCacheManagerV2,
    output: &mut crate::paged_attention::PagedAttentionSchedulerOutput,
) -> (bool, usize, usize) {
    let scope = RecurrentPrefixScope::default();
    let live_seq_ids: HashSet<usize> = sched.live_recurrent_owner_seq_ids().into_iter().collect();

    cache.reclaim_pending();
    let mut admitted = Vec::with_capacity(output.scheduled.len());
    let mut deferred_ids = Vec::new();
    let mut reconciled_once = false;
    let mut claimed = HashSet::with_capacity(output.scheduled.len());

    for seq in output.scheduled.drain(..) {
        let mut g = get_mut_arcmutex!(seq);
        if g.is_finished_paged_attn() || g.is_client_disconnected() {
            if !g.is_finished_paged_attn() {
                g.set_state(SequenceState::Done(StopReason::Canceled));
            }
            if let Some(lease) = g.take_recurrent_slot_lease() {
                cache.release_slot_lease(lease);
            } else if let Some(slot) = g.release_recurrent_slot() {
                cache.free_seq(slot);
            }
            drop(g);
            continue;
        }
        if let Some(slot) = g.recurrent_state_idx() {
            assert!(claimed.insert(slot), "duplicate recurrent slot {slot}");
            drop(g);
            admitted.push(seq);
            continue;
        }
        let seq_id = *g.id();
        let mut lease = cache.acquire_slot_lease(Some(seq_id));
        if lease.is_none() && !reconciled_once {
            reconciled_once = true;
            let orphans = cache.reconcile_live_owners(&live_seq_ids);
            if !orphans.is_empty() {
                lease = cache.acquire_slot_lease(Some(seq_id));
            }
        }
        if let Some(lease) = lease {
            let slot_idx = lease.slot_idx();
            assert!(
                claimed.insert(slot_idx),
                "duplicate allocated slot {slot_idx}"
            );
            g.set_recurrent_slot_lease(lease);
            drop(g);
            admitted.push(seq);
        } else {
            deferred_ids.push(seq_id);
            drop(g);
        }
    }

    output.scheduled = admitted;
    let deferred_count = deferred_ids.len();
    if deferred_count > 0 {
        cache.record_admission_deferral(deferred_count);
        sched.set_max_recurrent_slots(Some(cache.effective_recurrent_capacity().max(1)));
        sched.requeue_prefill_ids(&deferred_ids);
        drain_scheduler_slots(sched, cache);
    }
    if output.scheduled.is_empty() {
        return (false, deferred_count, 0);
    }

    // Verify no duplicate slots in the admitted batch.
    let batch_slots: Vec<Option<usize>> = output
        .scheduled
        .iter()
        .map(|s| get_mut_arcmutex!(s).recurrent_state_idx())
        .collect();
    assert!(
        find_duplicate_recurrent_slot_rows(&batch_slots).is_empty(),
        "batch must never alias recurrent slots: {batch_slots:?}"
    );

    // Restore block-hash-keyed recurrent prefixes (with walk-back + KV fallback requeue).
    let kv_mgr_arc = sched.kv_cache_manager().unwrap();
    let mut fallback_requeue = Vec::new();
    let mut prefix_hits = 0usize;

    for seq_arc in &output.scheduled {
        let mut seq = get_mut_arcmutex!(seq_arc);
        if seq.prefill_started() {
            continue;
        }
        let cached_prefix_len = seq.prefix_cache_len();
        let slot_idx = seq.recurrent_state_idx().expect("admitted slot");
        if cached_prefix_len == 0 {
            if cache.recurrent_offset(slot_idx) != Some(0) {
                cache.reset_seq(slot_idx).expect("reset fresh slot");
            }
            seq.set_prefill_chunk_offset(0);
            continue;
        }

        let num_prefix_blocks = cached_prefix_len / BLOCK_SIZE;
        let hashes = compute_block_hashes(seq.get_toks(), BLOCK_SIZE, &[], &[]);
        let mut fallback = false;
        if let Some((matched_blocks, snaps)) =
            find_longest_recurrent_prefix_snapshot(num_prefix_blocks, BLOCK_SIZE, |k, exp| {
                prefix_cacher.get_paged_recurrent_prefix_if_valid(&scope, &hashes[..k], |s| {
                    cache.recurrent_prefix_snapshots_valid(s, exp, None)
                })
            })
        {
            let matched_len = matched_blocks * BLOCK_SIZE;
            let mut kv_ready = true;
            if matched_blocks < num_prefix_blocks {
                let seq_id = *seq.id();
                let num_tokens = seq.get_toks().len();
                let mut kv_mgr = get_mut_arcmutex!(kv_mgr_arc);
                kv_mgr.free(seq_id);
                let computed = kv_mgr.get_computed_blocks(&hashes[..matched_blocks], num_tokens);
                kv_ready = computed.num_computed_tokens == matched_len
                    && kv_mgr
                        .allocate_slots(seq_id, num_tokens, &computed.block_ids)
                        .is_some();
            }
            if kv_ready && cache.restore_recurrent_state(slot_idx, &snaps).is_ok() {
                prefix_hits += 1;
                if matched_blocks < num_prefix_blocks {
                    seq.set_prefix_cache_len(matched_len);
                    seq.set_recurrent_snapshot_target(Some(cached_prefix_len));
                } else {
                    seq.set_recurrent_snapshot_target(None);
                }
            } else {
                fallback = true;
            }
        } else {
            seq.set_recurrent_snapshot_target(Some(cached_prefix_len));
            fallback = true;
        }

        if fallback {
            let seq_id = *seq.id();
            let num_tokens = seq.get_toks().len();
            let mut kv_mgr = get_mut_arcmutex!(kv_mgr_arc);
            kv_mgr.free(seq_id);
            let realloc_ok = kv_mgr.allocate_slots(seq_id, num_tokens, &[]).is_some();
            drop(kv_mgr);
            if !realloc_ok {
                fallback_requeue.push(seq_id);
            } else if cache.recurrent_offset(slot_idx) != Some(0) {
                cache.reset_seq(slot_idx).expect("reset fallback slot");
            }
            seq.set_prefix_cache_len(0);
        }
        let off = seq.prefix_cache_len();
        seq.set_prefill_chunk_offset(off);
    }

    if !fallback_requeue.is_empty() {
        sched.requeue_prefill_ids(&fallback_requeue);
        drain_scheduler_slots(sched, cache);
        output
            .scheduled
            .retain(|s| !fallback_requeue.contains(get_mut_arcmutex!(s).id()));
    }

    (!output.scheduled.is_empty(), deferred_count, prefix_hits)
}

fn drain_scheduler_slots(sched: &mut PagedAttentionScheduler, cache: &mut HybridCache) {
    let raw = sched.take_preempted_recurrent_indices();
    cache.reclaim_pending();
    for slot in raw {
        cache.free_seq(slot);
    }
}

fn reap_all(sched: &mut PagedAttentionScheduler, cache: &mut HybridCache) {
    let _ = sched.cancel_disconnected_sequences();
    sched.free_finished_sequence_groups();
    drain_scheduler_slots(sched, cache);
    let live: HashSet<usize> = sched.live_recurrent_owner_seq_ids().into_iter().collect();
    let orphans = cache.reconcile_live_owners(&live);
    assert!(
        orphans.is_empty(),
        "RAII + scheduler reclamation should leave zero orphans, found: {orphans:?}"
    );
    cache.verify_pool_invariants().expect("pool invariants");
}

fn capture_block_snapshots(
    cache: &HybridCache,
    prefix_cacher: &mut PrefixCacheManagerV2,
    seq: &Sequence,
) {
    let scope = RecurrentPrefixScope::default();
    let Some(slot_idx) = seq.recurrent_state_idx() else {
        return;
    };
    let Some(seq_len) = cache.recurrent_offset(slot_idx) else {
        return;
    };
    if seq_len == 0 || !seq_len.is_multiple_of(BLOCK_SIZE) || seq_len > seq.get_toks().len() {
        return;
    }
    let snaps = cache
        .snapshot_recurrent_state(slot_idx)
        .expect("snapshot state");
    let num_blocks = seq_len / BLOCK_SIZE;
    let hashes = compute_block_hashes(seq.get_toks(), BLOCK_SIZE, &[], &[]);
    if hashes.len() >= num_blocks {
        prefix_cacher.add_paged_recurrent_prefix(scope, hashes[..num_blocks].to_vec(), snaps);
    }
}

/// 1. Verifies RAII lease exact-once reclamation, double-free immunity, ABA protection,
///    device sync barrier tracking, panic-unwind reclamation, and orphan fail-safe.
#[test]
fn raii_lease_exact_once_aba_double_free_and_panic_unwind() {
    let mut cache = make_hybrid_cache(4);
    let m0 = cache.pool_metrics();
    assert!(m0.invariant_ok);
    assert_eq!(m0.active_slots, 0);
    assert_eq!(m0.free_slots, 4);

    // Acquire all 4 slots; 5th must fail cleanly without growing past cap=4.
    let l0 = cache.acquire_slot_lease(Some(1)).expect("slot 0");
    let l1 = cache.acquire_slot_lease(Some(2)).expect("slot 1");
    let l2 = cache.acquire_slot_lease(Some(3)).expect("slot 2");
    let l3 = cache.acquire_slot_lease(Some(4)).expect("slot 3");
    assert!(cache.acquire_slot_lease(Some(5)).is_none());
    assert_eq!(cache.active_recurrent_slots(), 4);
    assert_eq!(cache.free_recurrent_slots(), 0);
    cache.verify_pool_invariants().unwrap();

    // Explicit release + idempotent double release.
    let released_slot = l0.slot_idx();
    assert!(l0.release());
    assert!(!l0.release(), "second release must be exact-once no-op");
    assert!(!cache.release_slot_lease(l0), "already released via queue");
    assert_eq!(cache.active_recurrent_slots(), 3);
    assert_eq!(cache.free_recurrent_slots(), 1);

    // Reallocate that slot (ABA scenario) and verify new lease is independent.
    let l_reused = cache.acquire_slot_lease(Some(5)).expect("reused slot");
    assert_eq!(l_reused.slot_idx(), released_slot);
    assert_eq!(cache.active_recurrent_slots(), 4);

    // Panic unwind holding a Sequence + RecurrentSlotLease must still return slot via Drop.
    let (mut panic_seq, _rx) = make_sequence(2, vec![1, 2, 3, 4], Some(4), Some(BLOCK_SIZE), true);
    panic_seq.set_recurrent_slot_lease(l1);
    let unwind = catch_unwind(AssertUnwindSafe(move || {
        let _held = panic_seq;
        panic!("simulated mid-forward panic");
    }));
    assert!(unwind.is_err());
    assert_eq!(cache.reclaim_pending(), 1);
    let m_after_panic = cache.pool_metrics();
    assert_eq!(m_after_panic.drop_reclamations_total, 1);
    assert_eq!(m_after_panic.active_slots, 3);
    assert_eq!(m_after_panic.free_slots, 1);
    assert!(m_after_panic.sync_barriers_total >= 2);
    assert!(m_after_panic.invariant_ok);

    // Direct Drop of l2 returns slot via pending reclaim.
    drop(l2);
    assert_eq!(cache.reclaim_pending(), 1);
    assert_eq!(cache.active_recurrent_slots(), 2);

    // Orphan fail-safe: forget l3 (simulating catastrophic handle loss) and reconcile.
    let l3_slot = l3.slot_idx();
    std::mem::forget(l3);
    let live: HashSet<usize> = [5usize].into_iter().collect();
    let orphans = cache.reconcile_live_owners(&live);
    assert_eq!(orphans, vec![(l3_slot, 4)]);
    assert_eq!(cache.pool_metrics().orphan_reclamations_total, 1);
    assert_eq!(cache.active_recurrent_slots(), 1);

    // Release final lease and verify exact conservation.
    assert!(cache.release_slot_lease(l_reused));
    let mf = cache.pool_metrics();
    assert!(mf.invariant_ok);
    assert_eq!(mf.active_slots, 0);
    assert_eq!(mf.free_slots, 4);
    assert_eq!(mf.allocations_total, mf.reclamations_total);
}

/// 2. Reproduces the exact bounded-pool `cap=4 deferred=4` leak scenarios (schedule-reaped errors,
///    `_preempt` on terminal seqs, oversized rejections, waiting cancellations, disconnects,
///    and `DefaultScheduler` completion drops) and proves zero slots leak.
#[test]
fn regression_schedule_free_finished_error_preempt_cancel_never_leaks_slots() {
    let logger = quiet_logger();
    let mut cache = make_hybrid_cache(4);
    let mut sched = make_scheduler(4, 32, true, None);
    let mut prefix_cacher = PrefixCacheManagerV2::new(16, false, true);

    // Admit 4 prompts filling the entire cap=4 recurrent pool.
    let mut receivers = Vec::new();
    for id in 1..=4usize {
        let toks: Vec<u32> = (0..16).map(|k| (id as u32) * 100 + k).collect();
        let (seq, rx) = make_sequence(id, toks, Some(4), Some(BLOCK_SIZE), true);
        receivers.push(Some(rx));
        sched.add_seq(seq);
    }

    let mut out = sched.schedule(&logger);
    assert_eq!(out.scheduled.len(), 4);
    let (any, deferred, _) =
        admit_and_restore_batch(&mut sched, &mut cache, &mut prefix_cacher, &mut out);
    assert!(any);
    assert_eq!(deferred, 0);
    assert_eq!(cache.active_recurrent_slots(), 4);
    assert_eq!(cache.free_recurrent_slots(), 0);

    // Transition all 4 to different terminal/failure states WITHOUT calling Engine::reap_finished_sequences():
    // - seq 1: pipeline forward error (previously leaked when schedule() called free_finished_sequence_groups!)
    // - seq 2: finished normally via EOS
    // - seq 3: client disconnected mid-flight
    // - seq 4: canceled
    get_mut_arcmutex!(out.scheduled[0]).set_state(SequenceState::Error);
    get_mut_arcmutex!(out.scheduled[1]).set_state(SequenceState::Done(StopReason::Eos));
    receivers[2] = None; // Drop receiver for seq 3!
    get_mut_arcmutex!(out.scheduled[3]).set_state(SequenceState::Done(StopReason::Canceled));

    // Also enqueue an oversized sequence (> usable blocks) and a disconnected waiting sequence.
    let (oversized, _rx_over) = make_sequence(
        50,
        vec![7u32; 32 * BLOCK_SIZE],
        Some(4),
        Some(BLOCK_SIZE),
        true,
    );
    sched.add_seq(oversized);
    let (disc_wait, rx_disc_wait) =
        make_sequence(51, vec![9u32; 16], Some(4), Some(BLOCK_SIZE), true);
    drop(rx_disc_wait);
    sched.add_seq(disc_wait);

    // Next 4 healthy prompts arrive. Under the old buggy code, all 4 slots were leaked ->
    // `deferred=4 cap=4` livelocked forever!
    let mut fresh_rxs = Vec::new();
    for id in 101..=104usize {
        let toks: Vec<u32> = (0..16).map(|k| (id as u32) * 100 + k).collect();
        let (seq, rx) = make_sequence(id, toks, Some(4), Some(BLOCK_SIZE), true);
        fresh_rxs.push(rx);
        sched.add_seq(seq);
    }

    // Even if `schedule()` runs directly before `reap_finished_sequences()`, RAII leases drop
    // and reclaim cleanly so ALL 4 fresh prompts admit immediately with ZERO deferrals!
    let _ = sched.cancel_disconnected_sequences();
    let mut out2 = sched.schedule(&logger);
    assert_eq!(out2.scheduled.len(), 4);
    let (any2, deferred2, _) =
        admit_and_restore_batch(&mut sched, &mut cache, &mut prefix_cacher, &mut out2);
    assert!(any2);
    assert_eq!(
        deferred2, 0,
        "zero slots may leak from prior error/done/cancel/disconnect batch"
    );
    assert_eq!(cache.active_recurrent_slots(), 4);

    // Finish fresh batch and verify 0 active, 4 free, 100% KV blocks returned.
    for seq in &out2.scheduled {
        get_mut_arcmutex!(seq).set_state(SequenceState::Done(StopReason::Eos));
    }
    reap_all(&mut sched, &mut cache);
    assert_eq!(cache.active_recurrent_slots(), 0);
    assert_eq!(cache.free_recurrent_slots(), 4);
    let kv = sched.kv_cache_manager().unwrap();
    let kv_g = get_mut_arcmutex!(kv);
    assert_eq!(kv_g.num_free_blocks(), kv_g.num_usable_blocks());

    // Also verify DefaultScheduler releases recurrent slots on completion & disconnect.
    let mut def_sched = DefaultScheduler::<VecDeque<Sequence>>::new(DefaultSchedulerMethod::Fixed(
        NonZeroUsize::new(4).unwrap(),
    ));
    let mut def_rxs = Vec::new();
    for id in 201..=204usize {
        let (mut seq, rx) = make_sequence(id, vec![1, 2, 3, 4], Some(2), None, true);
        let lease = cache
            .acquire_slot_lease(Some(id))
            .expect("default scheduler lease");
        seq.set_recurrent_slot_lease(lease);
        def_rxs.push(Some(rx));
        def_sched.add_seq(seq);
    }
    assert_eq!(cache.active_recurrent_slots(), 4);
    def_rxs[0] = None; // Disconnect seq 201 while waiting
    assert_eq!(def_sched.cancel_disconnected_sequences(), 1);
    let out_def = def_sched.schedule(&logger);
    for seq in out_def.prompt.iter() {
        seq.set_state(SequenceState::Done(StopReason::Eos));
    }
    let _ = def_sched.schedule(&logger);
    cache.reclaim_pending();
    assert_eq!(cache.active_recurrent_slots(), 0);
    assert_eq!(cache.free_recurrent_slots(), 4);
    let m = cache.pool_metrics();
    assert!(m.invariant_ok);
    assert_eq!(m.allocations_total, m.reclamations_total);
}

/// 3. Concurrency matrix `c = 1, 2, 4, 8, 16` against bounded `cap = 4` pool, plus
///    anti-starvation verification for older long prompts under continuous short-prompt bursts.
#[test]
fn concurrency_matrix_1_2_4_8_16_bounded_pool_and_anti_starvation() {
    let logger = quiet_logger();
    for &concurrency in &[1usize, 2, 4, 8, 16] {
        let cap = 4usize;
        let mut cache = make_hybrid_cache(cap);
        // For c > cap, allow multi-prompt prefill batches (chunk=128) so the first burst
        // genuinely overflows cap=4 and exercises bounded deferral + requeue recovery.
        let chunk = if concurrency > cap {
            Some(128)
        } else {
            Some(16)
        };
        let mut sched = make_scheduler(concurrency.max(cap), 96, true, chunk);
        let mut prefix_cacher = PrefixCacheManagerV2::new(16, false, true);

        let total_reqs = concurrency * 6;
        let mut next_id = 1usize;
        let mut in_flight: HashMap<usize, Receiver<Response>> = HashMap::new();
        let mut decode_left: HashMap<usize, usize> = HashMap::new();
        let mut completed = 0usize;
        let mut max_active_seen = 0usize;
        let mut total_deferred_for_c = 0usize;

        let mut ticks = 0usize;
        while completed < total_reqs {
            ticks += 1;
            assert!(
                ticks < 20_000,
                "livelock detected at concurrency={concurrency} (completed={completed}/{total_reqs})"
            );

            // Refill up to `concurrency` live requests.
            while in_flight.len() < concurrency && next_id <= total_reqs {
                let id = next_id;
                next_id += 1;
                let shared_len = if id.is_multiple_of(2) { 16 } else { 0 };
                let mut toks = Vec::with_capacity(shared_len + 16);
                for k in 0..shared_len {
                    toks.push(500 + k as u32);
                }
                for k in 0..16 {
                    toks.push((id as u32) * 31 + k as u32 + 1000);
                }
                let (seq, rx) = make_sequence(id, toks, Some(4), Some(BLOCK_SIZE), true);
                in_flight.insert(id, rx);
                decode_left.insert(id, 3);
                sched.add_seq(seq);
            }

            let mut out = sched.schedule(&logger);
            if !out.scheduled.is_empty() {
                let is_prompt = get_mut_arcmutex!(out.scheduled[0]).is_prompt();
                if is_prompt {
                    let (ok, deferred, _) = admit_and_restore_batch(
                        &mut sched,
                        &mut cache,
                        &mut prefix_cacher,
                        &mut out,
                    );
                    total_deferred_for_c += deferred;
                    if !ok {
                        reap_all(&mut sched, &mut cache);
                        continue;
                    }
                    for seq_arc in &out.scheduled {
                        let mut seq = get_mut_arcmutex!(seq_arc);
                        let slot = seq.recurrent_state_idx().expect("prompt slot");
                        let start = seq.prefill_chunk_offset();
                        let end = (start + BLOCK_SIZE).min(seq.get_toks().len());
                        let chunk: Vec<u32> = seq.get_toks()[start..end].to_vec();
                        apply_recurrent_tokens(&mut cache, slot, &chunk).unwrap();
                        seq.set_prefill_started(true);
                        seq.set_prefill_chunk_offset(end);
                        capture_block_snapshots(&cache, &mut prefix_cacher, &seq);
                        if !seq.is_prefill_in_progress() {
                            seq.set_state(SequenceState::RunningCompletion);
                        }
                    }
                } else {
                    for seq_arc in &out.scheduled {
                        let seq = get_mut_arcmutex!(seq_arc);
                        let id = *seq.id();
                        let slot = seq.recurrent_state_idx().expect("decode slot");
                        let tok = (id as u32).wrapping_mul(17).wrapping_add(ticks as u32);
                        apply_recurrent_tokens(&mut cache, slot, &[tok]).unwrap();
                        let left = decode_left.get_mut(&id).unwrap();
                        *left = left.saturating_sub(1);
                        if *left == 0 {
                            seq.set_state(SequenceState::Done(StopReason::Eos));
                            in_flight.remove(&id);
                            completed += 1;
                        }
                    }
                }
            }

            reap_all(&mut sched, &mut cache);
            let m = cache.pool_metrics();
            assert!(m.invariant_ok);
            assert!(
                m.active_slots <= cap,
                "bounded admission exceeded cap={cap}"
            );
            assert_eq!(m.active_slots + m.free_slots, cap);
            max_active_seen = max_active_seen.max(m.active_slots);
        }

        let mf = cache.pool_metrics();
        assert_eq!(mf.active_slots, 0);
        assert_eq!(mf.free_slots, cap);
        assert_eq!(mf.allocations_total, mf.reclamations_total);
        assert!(max_active_seen <= cap);
        if concurrency >= 16 {
            assert!(
                total_deferred_for_c > 0 && mf.deferrals_total > 0,
                "burst concurrency={concurrency} (> cap={cap}) must exercise deferral+requeue path"
            );
        }
        let kv = sched.kv_cache_manager().unwrap();
        let kv_g = get_mut_arcmutex!(kv);
        assert_eq!(kv_g.num_free_blocks(), kv_g.num_usable_blocks());
    }

    // Anti-starvation check: an older long prompt (4 blocks) queued under tight KV blocks
    // must NOT be starved indefinitely by a steady stream of short 1-block prompts.
    let mut sched = make_scheduler(4, 7, false, None); // 6 usable blocks
    let mut rxs = Vec::new();
    // Occupy 3 blocks with one running sequence so only 3 blocks remain free (long prompt needs 4).
    let (holder, rx_h) = make_sequence(1, vec![10u32; 48], Some(2), Some(BLOCK_SIZE), true);
    rxs.push(rx_h);
    sched.add_seq(holder);
    let out = sched.schedule(&logger);
    assert_eq!(out.scheduled.len(), 1);
    get_mut_arcmutex!(out.scheduled[0]).set_state(SequenceState::RunningCompletion);

    // Enqueue older long prompt (id=2, 4 blocks) followed by 40 short prompts (1 block each).
    let (long_seq, rx_l) = make_sequence(2, vec![20u32; 64], Some(2), Some(BLOCK_SIZE), true);
    rxs.push(rx_l);
    sched.add_seq(long_seq);
    for id in 3..=42usize {
        let (s, rx) = make_sequence(id, vec![id as u32; 16], Some(2), Some(BLOCK_SIZE), true);
        rxs.push(rx);
        sched.add_seq(s);
    }

    // Run short-prompt admissions while holder is active: after MAX_WAITING_BYPASSES (32),
    // the scheduler must stop bypassing id=2 so it cannot starve forever.
    let mut bypassed_admissions = 0usize;
    for _ in 0..40 {
        let out = sched.schedule(&logger);
        for seq_arc in &out.scheduled {
            let g = get_mut_arcmutex!(seq_arc);
            if g.is_prompt() && *g.id() != 2 {
                bypassed_admissions += 1;
                g.set_state(SequenceState::Done(StopReason::Eos));
            }
        }
        sched.free_finished_sequence_groups();
    }
    assert!(
        bypassed_admissions <= 32,
        "anti-starvation cap must prevent unbounded bypassing of older long prompt (got {bypassed_admissions})"
    );
    // Once holder finishes, older long prompt id=2 is admitted immediately next!
    let out_dec = sched.schedule(&logger);
    for s in &out_dec.scheduled {
        get_mut_arcmutex!(s).set_state(SequenceState::Done(StopReason::Eos));
    }
    sched.free_finished_sequence_groups();
    let out_long = sched.schedule(&logger);
    assert!(
        out_long
            .scheduled
            .iter()
            .any(|s| *get_mut_arcmutex!(s).id() == 2),
        "older long prompt must be admitted immediately once blocks free"
    );
}

/// 4. Sustained 1,200-request mixed-prefix chaos stress test exercising concurrency waves up to
///    16 on a cap=4 pool with disconnects, cancellations, timeouts, pipeline errors, panic unwinds,
///    prefix evictions, chunked prefill, and OverlapScheduler reconciliation.
#[test]
fn sustained_1200_request_mixed_prefix_chaos_stress() {
    const TOTAL_REQUESTS: usize = 1_200;
    const POOL_CAP: usize = 4;

    let logger = quiet_logger();
    let mut rng = XorShift64::new(0x5A7E_0738_C0DE_BEEF);
    let mut cache = make_hybrid_cache(POOL_CAP);
    let mut sched = make_scheduler(8, 56, true, Some(16));
    let mut prefix_cacher = PrefixCacheManagerV2::new(12, false, true);
    let overlap_telemetry = Arc::new(OverlapTelemetry::default());
    let overlap = OverlapScheduler::new(true, Arc::clone(&overlap_telemetry));

    // Four shared system-prompt prefix families (lengths 16, 32, 48, 64).
    let shared_prefixes: Vec<Vec<u32>> = (0..4usize)
        .map(|fam| {
            let len = (fam + 1) * BLOCK_SIZE;
            (0..len)
                .map(|i| ((fam as u32 + 1) * 10_000) + i as u32)
                .collect()
        })
        .collect();

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum FaultPlan {
        Normal,
        DisconnectWaiting,
        DisconnectMidPrefill,
        DisconnectMidDecode,
        DisconnectOnFinalSend,
        ExplicitCancel,
        TimeoutCancel,
        PipelineError,
    }

    struct ReqMeta {
        rx: Option<Receiver<Response>>,
        decode_left: usize,
        fault: FaultPlan,
        age_ticks: usize,
        finished: bool,
    }

    let mut reqs: HashMap<usize, ReqMeta> = HashMap::new();
    let mut next_id = 1usize;
    let mut total_completed = 0usize;
    let mut total_faulted = 0usize;
    let mut total_prefix_hits = 0usize;
    let mut total_deferrals = 0usize;
    let mut total_panic_recoveries = 0usize;
    let mut ticks = 0usize;

    let wave_sizes = [1usize, 2, 4, 8, 12, 16];

    while next_id <= TOTAL_REQUESTS
        || sched.running_len() > 0
        || sched.waiting_len() > 0
        || sched.prefilling_len() > 0
    {
        ticks += 1;
        assert!(
            ticks < 250_000,
            "livelock in 1,200-request stress test at tick {ticks}: next_id={next_id}, running={}, prefilling={}, waiting={}, active={}",
            sched.running_len(),
            sched.prefilling_len(),
            sched.waiting_len(),
            cache.active_recurrent_slots()
        );

        // Admit concurrency waves up to 16 (> cap=4).
        let target_concurrency = wave_sizes[(ticks / 37) % wave_sizes.len()];
        while sched.running_len() + sched.waiting_len() < target_concurrency
            && next_id <= TOTAL_REQUESTS
        {
            let id = next_id;
            next_id += 1;

            let fault = match id % 50 {
                3 | 17 | 31 => FaultPlan::DisconnectWaiting,
                7 | 23 => FaultPlan::DisconnectMidPrefill,
                11 | 29 => FaultPlan::DisconnectMidDecode,
                19 => FaultPlan::DisconnectOnFinalSend,
                13 | 37 => FaultPlan::ExplicitCancel,
                41 => FaultPlan::TimeoutCancel,
                43 => FaultPlan::PipelineError,
                _ => FaultPlan::Normal,
            };

            let mut toks = if !id.is_multiple_of(5) {
                shared_prefixes[rng.next_usize(shared_prefixes.len())].clone()
            } else {
                Vec::new()
            };
            let suffix_len = 8 + rng.next_usize(28);
            for k in 0..suffix_len {
                toks.push(500_000 + (id as u32) * 64 + k as u32);
            }
            let decode_steps = 1 + rng.next_usize(5);
            let (seq, rx) = make_sequence(id, toks, Some(decode_steps + 2), Some(BLOCK_SIZE), true);
            let rx_opt = if fault == FaultPlan::DisconnectWaiting {
                drop(rx);
                None
            } else {
                Some(rx)
            };
            reqs.insert(
                id,
                ReqMeta {
                    rx: rx_opt,
                    decode_left: decode_steps,
                    fault,
                    age_ticks: 0,
                    finished: false,
                },
            );
            sched.add_seq(seq);
        }

        // Periodic panic-unwind test while pool is under live traffic.
        if ticks.is_multiple_of(500) && cache.free_recurrent_slots() > 0 {
            if let Some(lease) = cache.acquire_slot_lease(Some(999_000 + ticks)) {
                let (mut s, _rx) = make_sequence(
                    999_000 + ticks,
                    vec![1, 2, 3, 4],
                    Some(2),
                    Some(BLOCK_SIZE),
                    true,
                );
                s.set_recurrent_slot_lease(lease);
                let res = catch_unwind(AssertUnwindSafe(move || {
                    let _s = s;
                    panic!("injected mid-stress unwind");
                }));
                assert!(res.is_err());
                assert_eq!(cache.reclaim_pending(), 1);
                total_panic_recoveries += 1;
            }
        }

        let _ = sched.cancel_disconnected_sequences();
        let mut out = sched.schedule(&logger);
        drain_scheduler_slots(&mut sched, &mut cache);

        if !out.scheduled.is_empty() {
            let is_prompt = get_mut_arcmutex!(out.scheduled[0]).is_prompt();
            if is_prompt {
                let (any, deferred, hits) =
                    admit_and_restore_batch(&mut sched, &mut cache, &mut prefix_cacher, &mut out);
                total_deferrals += deferred;
                total_prefix_hits += hits;
                if any {
                    let mut skip_explicit_reap = false;
                    for seq_arc in &out.scheduled {
                        let mut seq = get_mut_arcmutex!(seq_arc);
                        let id = *seq.id();
                        let Some(meta) = reqs.get_mut(&id) else {
                            continue;
                        };
                        meta.age_ticks += 1;
                        let slot = seq.recurrent_state_idx().expect("prompt slot");

                        if meta.fault == FaultPlan::DisconnectMidPrefill {
                            meta.rx = None;
                            // Wait one chunk or finish immediately as disconnected.
                            if seq.is_client_disconnected() {
                                seq.set_state(SequenceState::Done(StopReason::Canceled));
                                meta.finished = true;
                                total_faulted += 1;
                                continue;
                            }
                        }
                        if meta.fault == FaultPlan::PipelineError {
                            // Deliberately test both immediate reaping and schedule()-side reaping!
                            seq.set_state(SequenceState::Error);
                            meta.finished = true;
                            total_faulted += 1;
                            if id.is_multiple_of(2) {
                                skip_explicit_reap = true;
                            }
                            continue;
                        }

                        let start = seq.prefill_chunk_offset();
                        let end = (start + BLOCK_SIZE).min(seq.get_toks().len());
                        let chunk: Vec<u32> = seq.get_toks()[start..end].to_vec();
                        apply_recurrent_tokens(&mut cache, slot, &chunk).unwrap();
                        seq.set_prefill_started(true);
                        seq.set_prefill_chunk_offset(end);
                        capture_block_snapshots(&cache, &mut prefix_cacher, &seq);
                        if !seq.is_prefill_in_progress() {
                            seq.set_state(SequenceState::RunningCompletion);
                        }
                    }
                    if skip_explicit_reap {
                        // Do NOT call reap_all here; verify the next `sched.schedule()` reaps
                        // the errored sequence without leaking its slot!
                        continue;
                    }
                }
            } else {
                // Exercise OverlapScheduler lookahead preparation alongside decode.
                let kv_arc = sched.kv_cache_manager().unwrap();
                let snapshots = {
                    let kv_mgr = get_mut_arcmutex!(kv_arc);
                    out.scheduled
                        .iter()
                        .map(|s| {
                            let seq = get_mut_arcmutex!(s);
                            SequenceStepSnapshot::capture(&seq, &kv_mgr)
                        })
                        .collect::<Vec<_>>()
                };
                let has_waiting_or_prefilling =
                    sched.waiting_len() > 0 || sched.prefilling_len() > 0;
                let plan = if !has_waiting_or_prefilling {
                    overlap.prepare_lookahead(&snapshots, BLOCK_SIZE)
                } else {
                    None
                };

                for seq_arc in &out.scheduled {
                    let seq = get_mut_arcmutex!(seq_arc);
                    let id = *seq.id();
                    let Some(meta) = reqs.get_mut(&id) else {
                        continue;
                    };
                    meta.age_ticks += 1;
                    let slot = seq.recurrent_state_idx().expect("decode slot");

                    match meta.fault {
                        FaultPlan::DisconnectMidDecode => {
                            meta.rx = None;
                            assert!(seq.is_client_disconnected());
                            seq.set_state(SequenceState::Done(StopReason::Canceled));
                            meta.finished = true;
                            total_faulted += 1;
                            continue;
                        }
                        FaultPlan::ExplicitCancel => {
                            seq.set_state(SequenceState::Done(StopReason::Canceled));
                            meta.finished = true;
                            total_faulted += 1;
                            continue;
                        }
                        FaultPlan::TimeoutCancel if meta.age_ticks >= 2 => {
                            seq.set_state(SequenceState::Done(StopReason::Canceled));
                            meta.finished = true;
                            total_faulted += 1;
                            continue;
                        }
                        _ => {}
                    }

                    let tok = (id as u32).wrapping_mul(29).wrapping_add(ticks as u32);
                    apply_recurrent_tokens(&mut cache, slot, &[tok]).unwrap();
                    meta.decode_left = meta.decode_left.saturating_sub(1);
                    if meta.decode_left == 0 {
                        if meta.fault == FaultPlan::DisconnectOnFinalSend {
                            // Dropping receiver right at final send cancels ONLY this sequence,
                            // never poisoning co-scheduled healthy batch peers.
                            meta.rx = None;
                            seq.set_state(SequenceState::Done(StopReason::Canceled));
                            meta.finished = true;
                            total_faulted += 1;
                        } else {
                            seq.set_state(SequenceState::Done(StopReason::Eos));
                            meta.finished = true;
                            total_completed += 1;
                        }
                    }
                }

                if let Some(plan) = plan {
                    let mut kv_mgr = get_mut_arcmutex!(kv_arc);
                    let caching = kv_mgr.caching_enabled();
                    let _ = overlap.reconcile_and_commit(
                        plan,
                        out.scheduled,
                        &mut kv_mgr,
                        sched.waiting_len(),
                        sched.prefilling_len(),
                        caching,
                        false,
                    );
                }
            }
        }

        reap_all(&mut sched, &mut cache);

        // Count any sequences dropped while waiting due to DisconnectWaiting.
        for meta in reqs.values_mut() {
            if !meta.finished && meta.fault == FaultPlan::DisconnectWaiting {
                meta.finished = true;
                total_faulted += 1;
            }
        }

        let m = cache.pool_metrics();
        assert!(
            m.invariant_ok,
            "pool invariant violated at tick {ticks}: {m:?}"
        );
        assert!(m.active_slots <= POOL_CAP);
        assert_eq!(m.active_slots + m.free_slots, POOL_CAP);
    }

    // Final post-drain assertions.
    let mf = cache.pool_metrics();
    logger.set_recurrent_pool_metrics(mf);
    assert_eq!(logger.recurrent_pool_metrics(), Some(mf));

    assert_eq!(total_completed + total_faulted, TOTAL_REQUESTS);
    assert!(
        total_completed >= 900,
        "expected >=900 clean completions, got {total_completed}"
    );
    assert!(
        total_faulted >= 100,
        "expected fault injections exercised, got {total_faulted}"
    );
    assert!(
        total_prefix_hits > 0,
        "expected recurrent prefix hits during stress"
    );
    assert!(
        total_panic_recoveries > 0,
        "expected panic unwind recoveries"
    );
    assert!(mf.invariant_ok);
    assert_eq!(mf.active_slots, 0);
    assert_eq!(mf.free_slots, POOL_CAP);
    assert_eq!(mf.pending_reclaim, 0);
    assert_eq!(mf.allocations_total, mf.reclamations_total);
    assert!(mf.allocations_total >= 1_000);
    assert!(mf.sync_barriers_total > 0);
    assert_eq!(mf.orphan_reclamations_total, 0);

    let kv = sched.kv_cache_manager().unwrap();
    let kv_g = get_mut_arcmutex!(kv);
    assert_eq!(kv_g.num_free_blocks(), kv_g.num_usable_blocks());
    assert_eq!(sched.running_len(), 0);
    assert_eq!(sched.prefilling_len(), 0);
    assert_eq!(sched.waiting_len(), 0);

    eprintln!(
        "[stress_1200] ticks={ticks} completed={total_completed} faulted={total_faulted} \
         prefix_hits={total_prefix_hits} deferrals={total_deferrals} allocs={} reclaims={} \
         drop_reclaims={} sync_barriers={} panic_recoveries={total_panic_recoveries}",
        mf.allocations_total,
        mf.reclamations_total,
        mf.drop_reclamations_total,
        mf.sync_barriers_total
    );
}

/// 5. Verifies bit-exact cross-request state isolation and output parity against uncached
///    single-request controls under concurrent mixed-prefix reuse, slot churn, errors, and evictions.
#[test]
fn cross_request_state_isolation_and_uncached_output_parity() -> hanzo_ml::Result<()> {
    const NUM_REQUESTS: usize = 64;
    const POOL_CAP: usize = 4;

    let logger = quiet_logger();
    let mut cache = make_hybrid_cache(POOL_CAP);
    let mut sched = make_scheduler(8, 64, true, Some(16));
    let mut prefix_cacher = PrefixCacheManagerV2::new(8, false, true);

    // 3 shared prefixes of lengths 16, 32, 48 + unique suffixes + 3 decode tokens each.
    let shared: Vec<Vec<u32>> = vec![
        (100..116).collect(),
        (200..232).collect(),
        (300..348).collect(),
    ];

    type LayerStates = Vec<(Vec<f32>, Vec<f32>, usize)>;

    let mut prompt_map: HashMap<usize, Vec<u32>> = HashMap::new();
    let mut decode_toks_map: HashMap<usize, Vec<u32>> = HashMap::new();
    let mut observed_states: HashMap<usize, LayerStates> = HashMap::new();
    let mut rxs: HashMap<usize, Receiver<Response>> = HashMap::new();
    let mut decode_pos: HashMap<usize, usize> = HashMap::new();

    for id in 1..=NUM_REQUESTS {
        let mut toks = if !id.is_multiple_of(4) {
            shared[id % shared.len()].clone()
        } else {
            Vec::new()
        };
        for k in 0..(10 + (id % 20)) {
            toks.push(20_000 + (id as u32) * 100 + k as u32);
        }
        let dec = vec![
            80_000 + (id as u32) * 3,
            80_001 + (id as u32) * 3,
            80_002 + (id as u32) * 3,
        ];
        prompt_map.insert(id, toks.clone());
        decode_toks_map.insert(id, dec);
        decode_pos.insert(id, 0);

        let (seq, rx) = make_sequence(id, toks, Some(5), Some(BLOCK_SIZE), true);
        // Inject 8 mid-flight disconnects/errors interleaved with healthy requests.
        if id.is_multiple_of(8) {
            drop(rx);
        } else {
            rxs.insert(id, rx);
        }
        sched.add_seq(seq);
    }

    let snapshot_layers = |c: &HybridCache, slot: usize| -> hanzo_ml::Result<LayerStates> {
        let mut out = Vec::new();
        for layer_idx in [0usize, 2usize] {
            let pool = c.get(layer_idx).unwrap().as_recurrent_pool().unwrap();
            let conv = pool.conv_state.i(slot)?.flatten_all()?.to_vec1::<f32>()?;
            let rec = pool
                .recurrent_state
                .i(slot)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            out.push((conv, rec, pool.get_seqlen_offset(slot)));
        }
        Ok(out)
    };

    let mut ticks = 0usize;
    while sched.running_len() > 0 || sched.waiting_len() > 0 || sched.prefilling_len() > 0 {
        ticks += 1;
        assert!(ticks < 20_000, "parity stress livelocked");

        let _ = sched.cancel_disconnected_sequences();
        let mut out = sched.schedule(&logger);
        drain_scheduler_slots(&mut sched, &mut cache);
        if !out.scheduled.is_empty() {
            let is_prompt = get_mut_arcmutex!(out.scheduled[0]).is_prompt();
            if is_prompt {
                let (any, _, _) =
                    admit_and_restore_batch(&mut sched, &mut cache, &mut prefix_cacher, &mut out);
                if any {
                    for seq_arc in &out.scheduled {
                        let mut seq = get_mut_arcmutex!(seq_arc);
                        let id = *seq.id();
                        let slot = seq.recurrent_state_idx().expect("slot");
                        // Inject a mid-prefill error on id % 13 == 0 to verify error state
                        // never pollutes subsequent reusers of the same slot.
                        if id.is_multiple_of(13) {
                            apply_recurrent_tokens(&mut cache, slot, &[999_999, 888_888])?;
                            seq.set_state(SequenceState::Error);
                            continue;
                        }
                        let start = seq.prefill_chunk_offset();
                        let end = (start + BLOCK_SIZE).min(seq.get_toks().len());
                        let chunk: Vec<u32> = seq.get_toks()[start..end].to_vec();
                        apply_recurrent_tokens(&mut cache, slot, &chunk)?;
                        seq.set_prefill_started(true);
                        seq.set_prefill_chunk_offset(end);
                        capture_block_snapshots(&cache, &mut prefix_cacher, &seq);
                        if !seq.is_prefill_in_progress() {
                            seq.set_state(SequenceState::RunningCompletion);
                        }
                    }
                }
            } else {
                for seq_arc in &out.scheduled {
                    let seq = get_mut_arcmutex!(seq_arc);
                    let id = *seq.id();
                    let slot = seq.recurrent_state_idx().expect("decode slot");
                    let pos = decode_pos[&id];
                    let tok = decode_toks_map[&id][pos];
                    apply_recurrent_tokens(&mut cache, slot, &[tok])?;
                    let next_pos = pos + 1;
                    decode_pos.insert(id, next_pos);
                    if next_pos == decode_toks_map[&id].len() {
                        observed_states.insert(id, snapshot_layers(&cache, slot)?);
                        seq.set_state(SequenceState::Done(StopReason::Eos));
                    }
                }
            }
        }
        reap_all(&mut sched, &mut cache);
    }

    assert_eq!(cache.active_recurrent_slots(), 0);
    assert_eq!(cache.free_recurrent_slots(), POOL_CAP);
    assert!(observed_states.len() >= 50);

    // Compare EVERY completed cached request against a fresh, isolated uncached control!
    for (&id, observed) in &observed_states {
        let mut control_cache = make_hybrid_cache(1);
        let control_lease = control_cache
            .acquire_slot_lease(Some(id))
            .expect("control slot");
        let slot = control_lease.slot_idx();
        let mut all_toks = prompt_map[&id].clone();
        all_toks.extend_from_slice(&decode_toks_map[&id]);
        apply_recurrent_tokens(&mut control_cache, slot, &all_toks)?;
        let expected = snapshot_layers(&control_cache, slot)?;
        assert_eq!(
            observed, &expected,
            "state divergence between concurrent cached execution and uncached control for req {id}"
        );
        assert!(control_cache.release_slot_lease(control_lease));
    }

    Ok(())
}

/// 6. Verifies `OverlapScheduler::reconcile_and_commit` never starves parked `prefilling`
///    sequences holding recurrent slots and immediately invalidates on client disconnect.
#[test]
fn overlap_scheduler_does_not_starve_prefilling_or_disconnected_seqs() {
    let telemetry = Arc::new(OverlapTelemetry::default());
    let overlap = OverlapScheduler::new(true, Arc::clone(&telemetry));
    let mut kv_mgr = crate::paged_attention::KVCacheManager::new(16, BLOCK_SIZE, true, vec![0]);

    let (seq, rx) = make_sequence(7, vec![1u32; 8], Some(10), Some(BLOCK_SIZE), true);
    seq.set_state(SequenceState::RunningCompletion);
    assert!(kv_mgr.allocate_slots(7, 8, &[]).is_some());
    let snap = SequenceStepSnapshot::capture(&seq, &kv_mgr);
    let plan = overlap
        .prepare_lookahead(&[snap], BLOCK_SIZE)
        .expect("plan prepared");
    let seq_arc = Arc::new(std::sync::Mutex::new(seq));

    // Even when `waiting_len == 0`, `prefilling_len == 1` MUST invalidate lookahead so parked
    // hybrid prefill chunks holding recurrent slots get scheduled immediately.
    let outcome = overlap.reconcile_and_commit(
        plan,
        vec![Arc::clone(&seq_arc)],
        &mut kv_mgr,
        0,
        1,
        true,
        false,
    );
    assert!(matches!(
        outcome,
        LookaheadOutcome::Invalidated {
            reason: InvalidationReason::NewArrivalOrPrefill,
            ..
        }
    ));

    // Dropping downstream receiver must immediately invalidate lookahead with `Canceled`.
    let snap2 = {
        let g = seq_arc.lock().unwrap();
        SequenceStepSnapshot::capture(&g, &kv_mgr)
    };
    let plan2 = overlap
        .prepare_lookahead(&[snap2], BLOCK_SIZE)
        .expect("plan2 prepared");
    drop(rx);
    assert!(seq_arc.lock().unwrap().is_client_disconnected());
    let outcome2 = overlap.reconcile_and_commit(
        plan2,
        vec![Arc::clone(&seq_arc)],
        &mut kv_mgr,
        0,
        0,
        true,
        false,
    );
    assert!(matches!(
        outcome2,
        LookaheadOutcome::Invalidated {
            reason: InvalidationReason::Canceled,
            ..
        }
    ));
}

/// 7. Verifies `ForwardProgressMonitor` detects stalled waiting work and resets on progress.
#[test]
fn forward_progress_monitor_detects_stall_and_resets_on_progress() {
    let mut monitor = ForwardProgressMonitor::new(Duration::ZERO);
    assert_eq!(monitor.check_stall(0), None);
    assert!(monitor.check_stall(3).is_some());

    monitor.record_empty_tick(true);
    monitor.record_empty_tick(false);
    assert_eq!(monitor.consecutive_empty_ticks(), 2);
    assert_eq!(monitor.consecutive_deferrals(), 1);

    monitor.record_progress(16);
    assert_eq!(monitor.steps_completed(), 1);
    assert_eq!(monitor.consecutive_empty_ticks(), 0);
    assert_eq!(monitor.consecutive_deferrals(), 0);

    monitor.record_empty_tick(true);
    monitor.reset_idle();
    assert_eq!(monitor.consecutive_empty_ticks(), 0);
    assert_eq!(monitor.consecutive_deferrals(), 0);

    // Ensure non-zero threshold does not false-trigger immediately after progress.
    let fresh = ForwardProgressMonitor::new(Duration::from_secs(60));
    assert_eq!(fresh.check_stall(4), None);

    // Also verify RecurrentPoolMetrics default is clean.
    let def = RecurrentPoolMetrics::default();
    assert_eq!(def.active_slots, 0);
    assert_eq!(def.capacity, 0);
}
