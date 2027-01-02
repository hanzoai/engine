//! Hybrid recurrent-state slot admission, prefix snapshot restoration (with walk-back),
//! and post-step full-block snapshot capture for paged attention.

use std::collections::HashSet;
use std::time::{Duration, Instant};

use crate::{
    get_mut_arcmutex,
    paged_attention::{block_hash::compute_block_hashes, PagedAttentionSchedulerOutput},
    scheduler::Scheduler,
    sequence::Sequence,
};

use super::{
    paged_step::{WarnRateLimiter, BACKPRESSURE_WARN_INTERVAL_SECS},
    Engine,
};

/// Elapsed time without forward progress while work is waiting before emitting a stall diagnostic.
pub(super) const STALL_DIAGNOSTIC_THRESHOLD: Duration = Duration::from_secs(10);

static RECURRENT_POOL_WARN_LIMITER: WarnRateLimiter =
    WarnRateLimiter::from_secs(BACKPRESSURE_WARN_INTERVAL_SECS);
static RECURRENT_PREFIX_SNAPSHOT_WARN_LIMITER: WarnRateLimiter =
    WarnRateLimiter::from_secs(BACKPRESSURE_WARN_INTERVAL_SECS);
static KV_FALLBACK_REQUEUE_WARN_LIMITER: WarnRateLimiter =
    WarnRateLimiter::from_secs(BACKPRESSURE_WARN_INTERVAL_SECS);
static FORWARD_PROGRESS_WARN_LIMITER: WarnRateLimiter =
    WarnRateLimiter::from_secs(BACKPRESSURE_WARN_INTERVAL_SECS);

/// Tracks scheduler/engine forward progress and detects stalled recurrent-pool admission.
pub(crate) struct ForwardProgressMonitor {
    last_progress: Instant,
    stall_threshold: Duration,
    steps_completed: u64,
    tokens_completed: u64,
    consecutive_empty_ticks: u32,
    consecutive_deferrals: u32,
}

impl ForwardProgressMonitor {
    pub(crate) fn new(stall_threshold: Duration) -> Self {
        Self {
            last_progress: Instant::now(),
            stall_threshold,
            steps_completed: 0,
            tokens_completed: 0,
            consecutive_empty_ticks: 0,
            consecutive_deferrals: 0,
        }
    }

    pub(crate) fn record_progress(&mut self, tokens: usize) {
        self.last_progress = Instant::now();
        self.steps_completed = self.steps_completed.saturating_add(1);
        self.tokens_completed = self.tokens_completed.saturating_add(tokens as u64);
        self.consecutive_empty_ticks = 0;
        self.consecutive_deferrals = 0;
    }

    pub(crate) fn record_empty_tick(&mut self, deferred: bool) {
        self.consecutive_empty_ticks = self.consecutive_empty_ticks.saturating_add(1);
        if deferred {
            self.consecutive_deferrals = self.consecutive_deferrals.saturating_add(1);
        }
    }

    pub(crate) fn reset_idle(&mut self) {
        self.last_progress = Instant::now();
        self.consecutive_empty_ticks = 0;
        self.consecutive_deferrals = 0;
    }

    pub(crate) fn check_stall(&self, waiting: usize) -> Option<Duration> {
        if waiting == 0 {
            return None;
        }
        let elapsed = self.last_progress.elapsed();
        (elapsed >= self.stall_threshold).then_some(elapsed)
    }

    pub(crate) fn consecutive_empty_ticks(&self) -> u32 {
        self.consecutive_empty_ticks
    }

    pub(crate) fn consecutive_deferrals(&self) -> u32 {
        self.consecutive_deferrals
    }

    #[cfg(test)]
    pub(crate) fn steps_completed(&self) -> u64 {
        self.steps_completed
    }
}

/// Fail-closed check ensuring no two sequences in a batch alias the same recurrent state slot.
/// Returns the batch indices of any duplicate occurrences (after the first owner of each slot).
pub(crate) fn find_duplicate_recurrent_slot_rows(slots: &[Option<usize>]) -> Vec<usize> {
    let mut seen = std::collections::HashSet::with_capacity(slots.len());
    let mut dup_rows = Vec::new();
    for (row, &slot) in slots.iter().enumerate() {
        if let Some(slot_idx) = slot {
            if !seen.insert(slot_idx) {
                dup_rows.push(row);
            }
        }
    }
    dup_rows
}

/// Walk backwards from `num_prefix_blocks` down to `1` to find the longest
/// valid recurrent prefix snapshot whose `seqlen_offset == k * block_size`
/// (along with any caller-supplied pool validity checks).
pub(crate) fn find_longest_recurrent_prefix_snapshot<S, Lookup>(
    num_prefix_blocks: usize,
    block_size: usize,
    mut lookup_valid: Lookup,
) -> Option<(usize, S)>
where
    Lookup: FnMut(usize, usize) -> Option<S>,
{
    if block_size == 0 || num_prefix_blocks == 0 {
        return None;
    }
    for matched_blocks in (1..=num_prefix_blocks).rev() {
        let expected_len = matched_blocks * block_size;
        if let Some(snapshots) = lookup_valid(matched_blocks, expected_len) {
            return Some((matched_blocks, snapshots));
        }
    }
    None
}

impl Engine {
    /// Allocate RAII-owned hybrid recurrent-state slots on prompt admission, cleanly requeueing
    /// overflow prompts into `scheduler.waiting` if the pool is genuinely at capacity. Returns
    /// `false` if all scheduled prompts were deferred.
    pub(super) fn admit_hybrid_recurrent_slots(
        &self,
        scheduler: &mut dyn Scheduler,
        output: &mut PagedAttentionSchedulerOutput,
    ) -> bool {
        let has_hybrid = {
            let pipeline = get_mut_arcmutex!(self.pipeline);
            !pipeline.get_metadata().no_kv_cache && pipeline.has_hybrid_cache()
        };
        if !has_hybrid {
            return true;
        }
        let live_seq_ids: HashSet<usize> = scheduler
            .live_recurrent_owner_seq_ids()
            .into_iter()
            .collect();
        let mut admitted = Vec::with_capacity(output.scheduled.len());
        let mut deferred_ids = Vec::new();
        let mut new_slot_cap = None;
        let mut pool_metrics_snapshot = None;
        let mut reconciled_once = false;
        {
            let pipeline = get_mut_arcmutex!(self.pipeline);
            let mut hybrid_cache = pipeline.cache().hybrid();
            // Always drain pending RAII reclamations before attempting new allocations.
            hybrid_cache.reclaim_pending();
            let mut claimed_slots = HashSet::with_capacity(output.scheduled.len());
            for seq in output.scheduled.drain(..) {
                let mut seq_guard = get_mut_arcmutex!(seq);
                if seq_guard.is_finished_paged_attn() || seq_guard.is_client_disconnected() {
                    if !seq_guard.is_finished_paged_attn() {
                        seq_guard.set_state(crate::sequence::SequenceState::Done(
                            crate::sequence::StopReason::Canceled,
                        ));
                    }
                    if let Some(lease) = seq_guard.take_recurrent_slot_lease() {
                        hybrid_cache.release_slot_lease(lease);
                    } else if let Some(slot) = seq_guard.release_recurrent_slot() {
                        hybrid_cache.free_seq(slot);
                    }
                    drop(seq_guard);
                    continue;
                }
                if let Some(existing_slot) = seq_guard.recurrent_state_idx() {
                    if !claimed_slots.insert(existing_slot) {
                        tracing::error!(
                            seq_id = seq_guard.id(),
                            slot = existing_slot,
                            "Fail-closed: detected aliased recurrent slot across concurrent prompts; reallocating"
                        );
                        // Detach the duplicate without freeing the first owner's slot.
                        let _ = seq_guard.take_recurrent_slot_lease();
                        seq_guard.set_recurrent_state_idx(None);
                    }
                }
                if seq_guard.recurrent_state_idx().is_none() {
                    let seq_id = *seq_guard.id();
                    let mut lease = hybrid_cache.acquire_slot_lease(Some(seq_id));
                    if lease.is_none() && !reconciled_once {
                        reconciled_once = true;
                        let orphans = hybrid_cache.reconcile_live_owners(&live_seq_ids);
                        if !orphans.is_empty() {
                            tracing::error!(
                                orphans = ?orphans,
                                "Reclaimed orphaned recurrent state slot(s) during admission"
                            );
                            lease = hybrid_cache.acquire_slot_lease(Some(seq_id));
                        }
                    }
                    if let Some(lease) = lease {
                        let slot_idx = lease.slot_idx();
                        claimed_slots.insert(slot_idx);
                        seq_guard.set_recurrent_slot_lease(lease);
                        drop(seq_guard);
                        admitted.push(seq);
                    } else {
                        deferred_ids.push(seq_id);
                        new_slot_cap = Some(hybrid_cache.effective_recurrent_capacity().max(1));
                        drop(seq_guard);
                    }
                } else {
                    drop(seq_guard);
                    admitted.push(seq);
                }
            }
            if !deferred_ids.is_empty() {
                hybrid_cache.record_admission_deferral(deferred_ids.len());
                pool_metrics_snapshot = Some(hybrid_cache.pool_metrics());
            }
        }
        output.scheduled = admitted;
        if let Some(cap) = new_slot_cap {
            scheduler.set_max_recurrent_slots(Some(cap));
        }
        if !deferred_ids.is_empty() {
            let cap = new_slot_cap.unwrap_or(0);
            let m = pool_metrics_snapshot.unwrap_or_default();
            if let Some(suppressed) = RECURRENT_POOL_WARN_LIMITER.check() {
                tracing::warn!(
                    deferred = deferred_ids.len(),
                    cap,
                    active = m.active_slots,
                    free = m.free_slots,
                    pending_reclaim = m.pending_reclaim,
                    allocs = m.allocations_total,
                    reclaims = m.reclamations_total,
                    drop_reclaims = m.drop_reclamations_total,
                    orphan_reclaims = m.orphan_reclamations_total,
                    running = scheduler.running_len(),
                    prefilling = scheduler.prefilling_len(),
                    waiting = scheduler.waiting_len(),
                    max_hold_ms = m.max_slot_hold_ms,
                    invariant_ok = m.invariant_ok,
                    suppressed,
                    "Recurrent state pool at capacity; requeueing excess prompt(s) cleanly to waiting queue"
                );
            } else {
                tracing::debug!(
                    deferred = deferred_ids.len(),
                    cap,
                    active = m.active_slots,
                    free = m.free_slots,
                    running = scheduler.running_len(),
                    waiting = scheduler.waiting_len(),
                    "Recurrent state pool at capacity; requeueing excess prompt(s) cleanly to waiting queue"
                );
            }
            scheduler.requeue_prefill_ids(&deferred_ids);
            self.drain_scheduler_recurrent_slots(scheduler);
        }
        !output.scheduled.is_empty()
    }

    /// Emit actionable diagnostics when queued requests make no forward progress past threshold.
    pub(super) fn diagnose_forward_progress_stall(
        &self,
        scheduler: &dyn Scheduler,
        monitor: &ForwardProgressMonitor,
    ) {
        let waiting = scheduler.waiting_len();
        let Some(stalled_for) = monitor.check_stall(waiting) else {
            return;
        };
        let Some(suppressed) = FORWARD_PROGRESS_WARN_LIMITER.check() else {
            return;
        };
        let (metrics, owners) = {
            let pipeline = get_mut_arcmutex!(self.pipeline);
            if !pipeline.get_metadata().no_kv_cache && pipeline.has_hybrid_cache() {
                let hybrid = pipeline.cache().hybrid();
                (Some(hybrid.pool_metrics()), hybrid.active_slot_owners())
            } else {
                (None, Vec::new())
            }
        };
        let oldest_owner =
            owners
                .iter()
                .max_by_key(|(_, _, age)| *age)
                .map(|(slot, seq_id, age)| {
                    format!("slot={slot} seq={seq_id:?} age_ms={}", age.as_millis())
                });
        tracing::warn!(
            stalled_ms = u64::try_from(stalled_for.as_millis()).unwrap_or(u64::MAX),
            running = scheduler.running_len(),
            prefilling = scheduler.prefilling_len(),
            waiting,
            empty_ticks = monitor.consecutive_empty_ticks(),
            deferrals = monitor.consecutive_deferrals(),
            active_slots = metrics.map_or(0, |m| m.active_slots),
            free_slots = metrics.map_or(0, |m| m.free_slots),
            capacity = metrics.map_or(0, |m| m.capacity),
            pending_reclaim = metrics.map_or(0, |m| m.pending_reclaim),
            allocs = metrics.map_or(0, |m| m.allocations_total),
            reclaims = metrics.map_or(0, |m| m.reclamations_total),
            invariant_ok = metrics.is_none_or(|m| m.invariant_ok),
            oldest_owner = oldest_owner.as_deref().unwrap_or("none"),
            suppressed,
            "Engine forward-progress stall detected with waiting requests"
        );
    }

    /// Drain scheduler-reported preempted raw slots and pending RAII lease reclamations.
    pub(super) fn drain_scheduler_recurrent_slots(&self, scheduler: &mut dyn Scheduler) {
        let preempted_slots = scheduler.take_preempted_recurrent_indices();
        let pipeline = get_mut_arcmutex!(self.pipeline);
        if !pipeline.get_metadata().no_kv_cache && pipeline.has_hybrid_cache() {
            let mut hybrid_cache = pipeline.cache().hybrid();
            hybrid_cache.reclaim_pending();
            for idx in preempted_slots {
                hybrid_cache.free_seq(idx);
            }
        }
    }

    /// Restore recurrent state from block-hash-keyed prefix snapshots for hybrid models under
    /// paged attention. Returns `false` if KV-pressure fallback requeued every scheduled prompt.
    pub(super) fn restore_hybrid_recurrent_prefixes(
        &self,
        scheduler: &mut dyn Scheduler,
        output: &mut PagedAttentionSchedulerOutput,
    ) -> bool {
        let mut fallback_requeue_ids = Vec::new();
        {
            let pipeline = get_mut_arcmutex!(self.pipeline);
            if pipeline.has_hybrid_cache() {
                let block_size = scheduler.block_size().unwrap();
                let mut hybrid_cache = pipeline.cache().hybrid();
                let mut prefix_cacher = get_mut_arcmutex!(self.prefix_cacher);
                let kv_cache_manager = scheduler.kv_cache_manager().unwrap();

                for seq_arc in output.scheduled.iter() {
                    let mut seq = get_mut_arcmutex!(seq_arc);
                    if seq.prefill_started() {
                        continue;
                    }
                    let cached_prefix_len = seq.prefix_cache_len();
                    if cached_prefix_len == 0 {
                        if let Some(slot_idx) = seq.recurrent_state_idx() {
                            if hybrid_cache.recurrent_offset(slot_idx) != Some(0) {
                                if let Err(e) = hybrid_cache.reset_seq(slot_idx) {
                                    tracing::warn!(
                                        "Failed resetting recurrent state for re-prefilled sequence {}: {e}",
                                        seq.id()
                                    );
                                }
                            }
                        }
                        seq.set_prefill_chunk_offset(0);
                        continue;
                    }

                    let mut fallback_to_full_prompt = false;
                    let slot_idx = match seq.recurrent_state_idx() {
                        Some(idx) => idx,
                        None => {
                            tracing::warn!(
                                "Sequence {} has paged prefix hit but no recurrent_state_idx; recomputing full prompt.",
                                seq.id()
                            );
                            fallback_to_full_prompt = true;
                            0usize
                        }
                    };

                    if !fallback_to_full_prompt {
                        if cached_prefix_len % block_size != 0 {
                            tracing::warn!(
                                "Sequence {} has non-aligned paged prefix len {}; recomputing full prompt.",
                                seq.id(),
                                cached_prefix_len
                            );
                            fallback_to_full_prompt = true;
                        } else {
                            let num_prefix_blocks = cached_prefix_len / block_size;
                            let block_hashes = compute_block_hashes(
                                seq.get_toks(),
                                block_size,
                                seq.mm_features(),
                                &seq.prefix_hash_keys(),
                            );
                            let scope = crate::pipeline::recurrent_prefix_scope(&*pipeline, &seq);
                            let required_pools =
                                pipeline.recurrence_required_recurrent_pools(seq.passes());
                            if block_hashes.len() < num_prefix_blocks {
                                fallback_to_full_prompt = true;
                            } else if let Some((matched_blocks, snapshots)) =
                                find_longest_recurrent_prefix_snapshot(
                                    num_prefix_blocks,
                                    block_size,
                                    |k, expected_len| {
                                        prefix_cacher.get_paged_recurrent_prefix_if_valid(
                                            &scope,
                                            &block_hashes[..k],
                                            |snapshots| {
                                                hybrid_cache.recurrent_prefix_snapshots_valid(
                                                    snapshots,
                                                    expected_len,
                                                    required_pools,
                                                )
                                            },
                                        )
                                    },
                                )
                            {
                                let matched_len = matched_blocks * block_size;
                                let mut kv_ready = true;
                                if matched_blocks < num_prefix_blocks {
                                    let seq_id = *seq.id();
                                    let num_tokens = seq.get_toks().len();
                                    let mut kv_mgr = get_mut_arcmutex!(kv_cache_manager);
                                    kv_mgr.free(seq_id);
                                    let computed = kv_mgr.get_computed_blocks(
                                        &block_hashes[..matched_blocks],
                                        num_tokens,
                                    );
                                    let realloc_ok = computed.num_computed_tokens == matched_len
                                        && kv_mgr
                                            .allocate_slots(seq_id, num_tokens, &computed.block_ids)
                                            .is_some();
                                    drop(kv_mgr);
                                    if !realloc_ok {
                                        kv_ready = false;
                                    }
                                }

                                if !kv_ready {
                                    seq.set_recurrent_snapshot_target(Some(cached_prefix_len));
                                    fallback_to_full_prompt = true;
                                } else if let Err(e) =
                                    hybrid_cache.restore_recurrent_state(slot_idx, &snapshots)
                                {
                                    tracing::warn!(
                                        "Failed restoring paged recurrent prefix state for sequence {}: {e}",
                                        seq.id()
                                    );
                                    seq.set_recurrent_snapshot_target(Some(cached_prefix_len));
                                    fallback_to_full_prompt = true;
                                } else if matched_blocks < num_prefix_blocks {
                                    tracing::debug!(
                                        seq_id = seq.id(),
                                        cached_prefix_len,
                                        matched_len,
                                        delta_tokens =
                                            seq.get_toks().len().saturating_sub(matched_len),
                                        "Walked back paged recurrent prefix snapshot for sequence {} from {} to {} tokens.",
                                        seq.id(),
                                        cached_prefix_len,
                                        matched_len
                                    );
                                    seq.set_prefix_cache_len(matched_len);
                                    seq.set_recurrent_snapshot_target(Some(cached_prefix_len));
                                } else {
                                    seq.set_recurrent_snapshot_target(None);
                                }
                            } else {
                                if let Some(suppressed) =
                                    RECURRENT_PREFIX_SNAPSHOT_WARN_LIMITER.check()
                                {
                                    tracing::warn!(
                                        seq_id = seq.id(),
                                        cached_prefix_len,
                                        suppressed,
                                        "No recurrent prefix snapshot for sequence {} at cached prefix length {}; recomputing full prompt and capturing snapshot at {}.",
                                        seq.id(),
                                        cached_prefix_len,
                                        cached_prefix_len
                                    );
                                } else {
                                    tracing::debug!(
                                        seq_id = seq.id(),
                                        cached_prefix_len,
                                        "No recurrent prefix snapshot for sequence {} at cached prefix length {}; recomputing full prompt and capturing snapshot at {}.",
                                        seq.id(),
                                        cached_prefix_len,
                                        cached_prefix_len
                                    );
                                }
                                seq.set_recurrent_snapshot_target(Some(cached_prefix_len));
                                fallback_to_full_prompt = true;
                            }
                        }
                    }

                    if fallback_to_full_prompt {
                        let seq_id = *seq.id();
                        let num_tokens = seq.get_toks().len();
                        let mut kv_mgr = get_mut_arcmutex!(kv_cache_manager);
                        kv_mgr.free(seq_id);
                        let realloc_ok = kv_mgr.allocate_slots(seq_id, num_tokens, &[]).is_some();
                        drop(kv_mgr);

                        if !realloc_ok {
                            if let Some(suppressed) = KV_FALLBACK_REQUEUE_WARN_LIMITER.check() {
                                tracing::warn!(
                                    seq_id,
                                    suppressed,
                                    "KV cache temporarily full during recurrent-prefix fallback for sequence {}; requeueing to waiting queue.",
                                    seq_id
                                );
                            } else {
                                tracing::debug!(
                                    seq_id,
                                    "KV cache temporarily full during recurrent-prefix fallback for sequence {}; requeueing to waiting queue.",
                                    seq_id
                                );
                            }
                            fallback_requeue_ids.push(seq_id);
                        } else if let Some(slot_idx) = seq.recurrent_state_idx() {
                            if hybrid_cache.recurrent_offset(slot_idx) != Some(0) {
                                if let Err(e) = hybrid_cache.reset_seq(slot_idx) {
                                    tracing::warn!(
                                        "Failed resetting recurrent state for fallback sequence {}: {e}",
                                        seq_id
                                    );
                                }
                            }
                        }
                        seq.set_prefix_cache_len(0);
                    }
                    let new_offset = seq.prefix_cache_len();
                    seq.set_prefill_chunk_offset(new_offset);
                }
            }
        }

        if !fallback_requeue_ids.is_empty() {
            scheduler.requeue_prefill_ids(&fallback_requeue_ids);
            self.drain_scheduler_recurrent_slots(scheduler);
            output
                .scheduled
                .retain(|s| !fallback_requeue_ids.contains(get_mut_arcmutex!(s).id()));
            if output.scheduled.is_empty() {
                return false;
            }
        }
        true
    }

    /// Capture recurrent states at full-block boundaries so hybrid models can reuse recurrent
    /// prefix state when paged prefix caching hits.
    pub(super) fn capture_hybrid_recurrent_snapshots(
        &self,
        scheduler: &dyn Scheduler,
        guards_mut: &[&mut Sequence],
    ) {
        let pipeline = get_mut_arcmutex!(self.pipeline);
        if !pipeline.has_hybrid_cache() {
            return;
        }
        let block_size = scheduler.block_size().unwrap();
        let hybrid_cache = pipeline.cache().hybrid();
        let mut prefix_cacher = get_mut_arcmutex!(self.prefix_cacher);

        for seq in guards_mut.iter() {
            if seq.narrowed_from_budget() {
                continue;
            }
            let Some(slot_idx) = seq.recurrent_state_idx() else {
                continue;
            };
            let Some(seq_len) = hybrid_cache.recurrent_offset(slot_idx) else {
                continue;
            };
            if seq_len == 0 || seq_len % block_size != 0 || seq_len > seq.get_toks().len() {
                continue;
            }
            let snapshots = match hybrid_cache.snapshot_recurrent_state(slot_idx) {
                Ok(snapshots) => snapshots,
                Err(e) => {
                    tracing::warn!(
                        "Failed snapshotting recurrent state for sequence {}: {e}",
                        seq.id()
                    );
                    continue;
                }
            };
            if snapshots.is_empty() {
                continue;
            }
            let num_blocks = seq_len / block_size;
            let block_hashes = compute_block_hashes(
                seq.get_toks(),
                block_size,
                seq.mm_features(),
                &seq.prefix_hash_keys(),
            );
            if block_hashes.len() < num_blocks {
                continue;
            }
            let scope = crate::pipeline::recurrent_prefix_scope(&*pipeline, seq);
            prefix_cacher.add_paged_recurrent_prefix(
                scope,
                block_hashes[..num_blocks].to_vec(),
                snapshots,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{find_duplicate_recurrent_slot_rows, find_longest_recurrent_prefix_snapshot};

    #[test]
    fn find_longest_recurrent_prefix_snapshot_exact_partial_and_fallback() {
        const BLOCK_SIZE: usize = 32;

        let mut probed = Vec::new();
        let exact = find_longest_recurrent_prefix_snapshot(4, BLOCK_SIZE, |k, expected_len| {
            probed.push((k, expected_len));
            (k == 4).then_some(expected_len)
        });
        assert_eq!(exact, Some((4, 128)));
        assert_eq!(probed, vec![(4, 128)]);

        probed.clear();
        let partial = find_longest_recurrent_prefix_snapshot(4, BLOCK_SIZE, |k, expected_len| {
            probed.push((k, expected_len));
            (k == 2 || k == 1).then_some(expected_len)
        });
        assert_eq!(partial, Some((2, 64)));
        assert_eq!(probed, vec![(4, 128), (3, 96), (2, 64)]);

        let stored_offsets = [(4usize, 999usize), (2usize, 64usize)];
        let validated = find_longest_recurrent_prefix_snapshot(4, BLOCK_SIZE, |k, expected_len| {
            stored_offsets.iter().find_map(|&(blocks, offset)| {
                (blocks == k && offset == expected_len).then_some(offset)
            })
        });
        assert_eq!(validated, Some((2, 64)));

        probed.clear();
        let none = find_longest_recurrent_prefix_snapshot(3, BLOCK_SIZE, |k, expected_len| {
            probed.push((k, expected_len));
            Option::<usize>::None
        });
        assert_eq!(none, None);
        assert_eq!(probed, vec![(3, 96), (2, 64), (1, 32)]);

        assert_eq!(
            find_longest_recurrent_prefix_snapshot(0, BLOCK_SIZE, |_, _| Some(0usize)),
            None
        );
        assert_eq!(
            find_longest_recurrent_prefix_snapshot(4, 0, |_, _| Some(0usize)),
            None
        );
    }

    #[test]
    fn recurrent_prefix_walkback_realigns_prefix_cacher_and_kv_blocks() -> hanzo_ml::Result<()> {
        use crate::kv_cache::RecurrentStateSnapshot;
        use crate::paged_attention::block_hash::compute_block_hashes;
        use crate::paged_attention::kv_cache_manager::KVCacheManager;
        use crate::prefix_cacher::{PrefixCacheManagerV2, RecurrentPrefixScope};
        use hanzo_ml::{DType, Device, Tensor};

        const BLOCK_SIZE: usize = 16;
        let make_snap = |offset: usize| -> hanzo_ml::Result<RecurrentStateSnapshot> {
            Ok(RecurrentStateSnapshot {
                conv_state: Tensor::zeros((1, 2, 2), DType::F32, &Device::Cpu)?,
                recurrent_state: Tensor::zeros((1, 1, 2, 2), DType::F32, &Device::Cpu)?,
                seqlen_offset: offset,
            })
        };

        let mut prefix_cacher = PrefixCacheManagerV2::new(8, false, true);
        let mut kv_mgr = KVCacheManager::new(32, BLOCK_SIZE, true, vec![0]);
        let scope = RecurrentPrefixScope::default();

        let toks: Vec<u32> = (1..=80).collect();
        let hashes = compute_block_hashes(&toks, BLOCK_SIZE, &[], &[]);
        assert_eq!(hashes.len(), 5);

        assert!(kv_mgr.allocate_slots(1, 64, &[]).is_some());
        kv_mgr.cache_blocks(1, &hashes, 64);
        kv_mgr.free(1);

        prefix_cacher.add_paged_recurrent_prefix(
            scope.clone(),
            hashes[..4].to_vec(),
            vec![make_snap(0)?],
        );
        prefix_cacher.add_paged_recurrent_prefix(
            scope.clone(),
            hashes[..2].to_vec(),
            vec![make_snap(2 * BLOCK_SIZE)?],
        );

        let initial_computed = kv_mgr.get_computed_blocks(&hashes, toks.len());
        assert_eq!(initial_computed.num_computed_tokens, 64);
        assert!(kv_mgr
            .allocate_slots(2, toks.len(), &initial_computed.block_ids)
            .is_some());

        let (matched_blocks, restored) =
            find_longest_recurrent_prefix_snapshot(4, BLOCK_SIZE, |k, expected_len| {
                prefix_cacher.get_paged_recurrent_prefix_if_valid(&scope, &hashes[..k], |snaps| {
                    snaps.iter().all(|s| s.seqlen_offset == expected_len)
                })
            })
            .expect("must walk back past invalid k=4 to valid k=2");
        assert_eq!(matched_blocks, 2);
        assert_eq!(restored[0].seqlen_offset, 32);

        let matched_len = matched_blocks * BLOCK_SIZE;
        kv_mgr.free(2);
        let trimmed = kv_mgr.get_computed_blocks(&hashes[..matched_blocks], toks.len());
        assert_eq!(trimmed.num_computed_tokens, matched_len);
        assert_eq!(trimmed.block_ids.len(), matched_blocks);
        assert!(kv_mgr
            .allocate_slots(2, toks.len(), &trimmed.block_ids)
            .is_some());
        assert_eq!(kv_mgr.num_cached_blocks(2), matched_blocks);
        assert_eq!(kv_mgr.num_blocks_for_request(2), 5);
        Ok(())
    }

    #[test]
    fn duplicate_recurrent_slot_detection_fails_closed_for_multiseq_batches() {
        assert_eq!(
            find_duplicate_recurrent_slot_rows(&[Some(0), Some(1), Some(2), Some(3)]),
            Vec::<usize>::new()
        );
        assert_eq!(
            find_duplicate_recurrent_slot_rows(&[Some(2), Some(0), Some(2), Some(0)]),
            vec![2, 3]
        );
        assert_eq!(
            find_duplicate_recurrent_slot_rows(&[None, Some(1), None, Some(1)]),
            vec![3]
        );
    }

    #[test]
    fn multiseq_hybrid_prefix_reuse_isolates_recurrent_slots_and_states() -> hanzo_ml::Result<()> {
        use crate::kv_cache::{
            HybridCache, HybridCacheConfig, HybridLayerCache, HybridLayerType, RecurrentLayerConfig,
        };
        use crate::models::gdn::{forward_pooled, GdnLayerCache, PoolSlots};
        use crate::paged_attention::block_hash::compute_block_hashes;
        use crate::prefix_cacher::{PrefixCacheManagerV2, RecurrentPrefixScope};
        use hanzo_ml::{DType, Device, IndexOp, Tensor};

        const BLOCK_SIZE: usize = 4;
        let dev = Device::Cpu;
        let cfg = HybridCacheConfig::uniform(
            vec![
                HybridLayerType::Recurrent,
                HybridLayerType::Attention,
                HybridLayerType::Recurrent,
            ],
            64,
            RecurrentLayerConfig {
                conv_dim: 2,
                conv_width: 2,
                state_dims: vec![1, 2, 2],
                conv_dtype: DType::F32,
                state_dtype: DType::F32,
            },
        );
        let mut cache = HybridCache::new(cfg, &dev)?;
        let mut prefix_cacher = PrefixCacheManagerV2::new(8, false, true);
        let scope = RecurrentPrefixScope::default();

        // Advance slot 0 through a 1-block shared prefix (`offset = 4`) and capture snapshot.
        let s0 = cache.allocate_seq().expect("slot 0");
        let s1 = cache.allocate_seq().expect("slot 1");
        let s2 = cache.allocate_seq().expect("slot 2");
        let s3 = cache.allocate_seq().expect("slot 3");
        assert!(
            find_duplicate_recurrent_slot_rows(&[Some(s0), Some(s1), Some(s2), Some(s3)])
                .is_empty()
        );

        let step_tag =
            |c: &mut GdnLayerCache, tag: f32, tokens: usize| -> hanzo_ml::Result<Tensor> {
                let add_conv = Tensor::full(tag, c.conv_state.shape(), c.conv_state.device())?;
                let add_rec = Tensor::full(
                    tag * 2.0,
                    c.recurrent_state.shape(),
                    c.recurrent_state.device(),
                )?;
                c.conv_state = (&c.conv_state + &add_conv)?;
                c.recurrent_state = (&c.recurrent_state + &add_rec)?;
                c.seqlen_offset += tokens;
                Ok(c.recurrent_state.clone())
            };

        for layer_idx in [0usize, 2] {
            if let Some(HybridLayerCache::Recurrent(pool)) = cache.get_mut(layer_idx) {
                forward_pooled(
                    pool,
                    PoolSlots::One {
                        slot: s0,
                        offset: 0,
                    },
                    layer_idx,
                    false,
                    |c| step_tag(c, 3.0 + layer_idx as f32, BLOCK_SIZE),
                )?;
            }
        }
        let shared_toks = vec![10u32, 11, 12, 13, 20, 21];
        let hashes = compute_block_hashes(&shared_toks, BLOCK_SIZE, &[], &[]);
        let snaps = cache.snapshot_recurrent_state(s0)?;
        prefix_cacher.add_paged_recurrent_prefix(scope.clone(), hashes[..1].to_vec(), snaps);

        // Restore the shared prefix into slot 1 & slot 2, leave slot 3 fresh (offset 0),
        // then step all 4 concurrently in a permuted batch `[s2, s0, s3, s1]` and verify each
        // slot retains its own exact isolated state + offset without cross-slot bleed.
        let (_, restored_1) = find_longest_recurrent_prefix_snapshot(1, BLOCK_SIZE, |k, exp| {
            prefix_cacher.get_paged_recurrent_prefix_if_valid(&scope, &hashes[..k], |s| {
                cache.recurrent_prefix_snapshots_valid(s, exp, None)
            })
        })
        .expect("prefix hit for slot 1");
        cache.restore_recurrent_state(s1, &restored_1)?;
        cache.restore_recurrent_state(s2, &restored_1)?;
        assert_eq!(cache.recurrent_offset(s0), Some(BLOCK_SIZE));
        assert_eq!(cache.recurrent_offset(s1), Some(BLOCK_SIZE));
        assert_eq!(cache.recurrent_offset(s2), Some(BLOCK_SIZE));
        assert_eq!(cache.recurrent_offset(s3), Some(0));

        // Mutate slot 1 uniquely before batched forward to verify restored snapshots are deep-isolated.
        if let Some(HybridLayerCache::Recurrent(pool)) = cache.get_mut(0) {
            let bump = Tensor::full(100.0f32, (1, 1, 2, 2), &dev)?;
            pool.recurrent_state.slice_set(&bump, 0, s1)?;
        }
        let batch_slots = [s2 as u32, s0 as u32, s3 as u32, s1 as u32];
        let batch_dev = Tensor::from_slice(&batch_slots, batch_slots.len(), &dev)?;
        for layer_idx in [0usize, 2] {
            if let Some(HybridLayerCache::Recurrent(pool)) = cache.get_mut(layer_idx) {
                forward_pooled(
                    pool,
                    PoolSlots::Many {
                        device: &batch_dev,
                        host: &batch_slots,
                    },
                    layer_idx,
                    false,
                    |c| step_tag(c, 1.0, 2),
                )?;
            }
        }
        assert_eq!(cache.recurrent_offset(s0), Some(BLOCK_SIZE + 2));
        assert_eq!(cache.recurrent_offset(s1), Some(BLOCK_SIZE + 2));
        assert_eq!(cache.recurrent_offset(s2), Some(BLOCK_SIZE + 2));
        assert_eq!(cache.recurrent_offset(s3), Some(2));

        let pool0 = cache.get(0).unwrap().as_recurrent_pool().unwrap();
        let rec = |slot: usize| -> hanzo_ml::Result<Vec<f32>> {
            pool0
                .recurrent_state
                .i(slot)?
                .flatten_all()?
                .to_vec1::<f32>()
        };
        assert_eq!(rec(s0)?, vec![8.0; 4]);
        assert_eq!(rec(s1)?, vec![102.0; 4]);
        assert_eq!(rec(s2)?, vec![8.0; 4]);
        assert_eq!(rec(s3)?, vec![2.0; 4]);
        Ok(())
    }
}

#[cfg(test)]
#[path = "hybrid_prefix_stress_tests.rs"]
mod stress_tests;
