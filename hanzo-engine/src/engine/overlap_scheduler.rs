//! Step `t+1` lookahead / CPU-GPU overlap scheduler and telemetry.
//!
//! While step `t`'s paged-attention decode executes on the accelerator, [`OverlapScheduler`]
//! precomputes step `t+1`'s admission eligibility, slot-mapping / block-table metadata, and
//! prefix-cache boundary checks on a read-only snapshot of the active batch. Once step `t`
//! finishes, [`OverlapScheduler::reconcile_and_commit`] verifies every sequence fail-closed
//! against actual post-step state:
//! - If all sequences remain active at their expected lengths, recurrent slots are unchanged,
//!   no new requests or prefills arrived, and no prefix-cache block boundary was crossed, the
//!   precomputed step `t+1` batch is committed directly—skipping redundant triple reaping and
//!   per-step token-buffer cloning (`HashInputs::of`).
//! - If any sequence hit EOS, stop token/string, `max_tokens`, cancellation, error, preemption,
//!   or length divergence, any speculatively pre-allocated KV blocks are rolled back atomically
//!   via [`KVCacheManager::trim_request_to_num_tokens`] so zero KV blocks or recurrent slots leak,
//!   and scheduling falls back to canonical `Scheduler::schedule()`.

use std::sync::{
    atomic::{AtomicU64, AtomicUsize, Ordering},
    Arc, Mutex as StdMutex,
};
use tokio::task::JoinHandle;

use crate::{
    get_mut_arcmutex,
    paged_attention::kv_cache_manager::KVCacheManager,
    sequence::{Sequence, SequenceState, StopReason},
};

/// Reason a step `t+1` lookahead plan was invalidated and rolled back to canonical scheduling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InvalidationReason {
    Disabled,
    EosOrStop,
    MaxTokens,
    Canceled,
    SequenceError,
    LengthDiverged,
    RecurrentSlotChanged,
    PreemptionNeeded,
    NewArrivalOrPrefill,
    PrefixCacheBoundary,
    SpeculativeActive,
    TerminateSignal,
}

/// Lock-free telemetry counters for CPU/GPU overlap scheduling and async detokenize dispatch.
#[derive(Default)]
pub struct OverlapTelemetry {
    pub overlapped_steps: AtomicU64,
    pub lookahead_prepared: AtomicU64,
    pub lookahead_hits: AtomicU64,
    pub lookahead_invalidations: AtomicU64,
    pub lookahead_invalidations_eos_stop: AtomicU64,
    pub lookahead_invalidations_preemption: AtomicU64,
    pub lookahead_invalidations_arrival_or_boundary: AtomicU64,
    pub lookahead_blocks_preallocated: AtomicU64,
    pub lookahead_blocks_rolled_back: AtomicU64,
    pub async_detok_enqueued: AtomicU64,
    pub async_detok_completed: AtomicU64,
    pub async_detok_queue_depth: AtomicUsize,
    pub async_detok_max_queue_depth: AtomicUsize,
    pub async_detok_backpressure_waits: AtomicU64,
}

/// Point-in-time copy of [`OverlapTelemetry`] for metrics, logging, and tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OverlapStats {
    pub overlapped_steps: u64,
    pub lookahead_prepared: u64,
    pub lookahead_hits: u64,
    pub lookahead_invalidations: u64,
    pub lookahead_invalidations_eos_stop: u64,
    pub lookahead_invalidations_preemption: u64,
    pub lookahead_invalidations_arrival_or_boundary: u64,
    pub lookahead_blocks_preallocated: u64,
    pub lookahead_blocks_rolled_back: u64,
    pub async_detok_enqueued: u64,
    pub async_detok_completed: u64,
    pub async_detok_queue_depth: usize,
    pub async_detok_max_queue_depth: usize,
    pub async_detok_backpressure_waits: u64,
}

impl OverlapTelemetry {
    pub fn snapshot(&self) -> OverlapStats {
        OverlapStats {
            overlapped_steps: self.overlapped_steps.load(Ordering::Relaxed),
            lookahead_prepared: self.lookahead_prepared.load(Ordering::Relaxed),
            lookahead_hits: self.lookahead_hits.load(Ordering::Relaxed),
            lookahead_invalidations: self.lookahead_invalidations.load(Ordering::Relaxed),
            lookahead_invalidations_eos_stop: self
                .lookahead_invalidations_eos_stop
                .load(Ordering::Relaxed),
            lookahead_invalidations_preemption: self
                .lookahead_invalidations_preemption
                .load(Ordering::Relaxed),
            lookahead_invalidations_arrival_or_boundary: self
                .lookahead_invalidations_arrival_or_boundary
                .load(Ordering::Relaxed),
            lookahead_blocks_preallocated: self
                .lookahead_blocks_preallocated
                .load(Ordering::Relaxed),
            lookahead_blocks_rolled_back: self.lookahead_blocks_rolled_back.load(Ordering::Relaxed),
            async_detok_enqueued: self.async_detok_enqueued.load(Ordering::Relaxed),
            async_detok_completed: self.async_detok_completed.load(Ordering::Relaxed),
            async_detok_queue_depth: self.async_detok_queue_depth.load(Ordering::Relaxed),
            async_detok_max_queue_depth: self.async_detok_max_queue_depth.load(Ordering::Relaxed),
            async_detok_backpressure_waits: self
                .async_detok_backpressure_waits
                .load(Ordering::Relaxed),
        }
    }

    pub fn reset(&self) {
        self.overlapped_steps.store(0, Ordering::Relaxed);
        self.lookahead_prepared.store(0, Ordering::Relaxed);
        self.lookahead_hits.store(0, Ordering::Relaxed);
        self.lookahead_invalidations.store(0, Ordering::Relaxed);
        self.lookahead_invalidations_eos_stop
            .store(0, Ordering::Relaxed);
        self.lookahead_invalidations_preemption
            .store(0, Ordering::Relaxed);
        self.lookahead_invalidations_arrival_or_boundary
            .store(0, Ordering::Relaxed);
        self.lookahead_blocks_preallocated
            .store(0, Ordering::Relaxed);
        self.lookahead_blocks_rolled_back
            .store(0, Ordering::Relaxed);
        self.async_detok_enqueued.store(0, Ordering::Relaxed);
        self.async_detok_completed.store(0, Ordering::Relaxed);
        self.async_detok_queue_depth.store(0, Ordering::Relaxed);
        self.async_detok_max_queue_depth.store(0, Ordering::Relaxed);
        self.async_detok_backpressure_waits
            .store(0, Ordering::Relaxed);
    }

    pub(crate) fn record_invalidation(&self, reason: InvalidationReason) {
        self.lookahead_invalidations.fetch_add(1, Ordering::Relaxed);
        match reason {
            InvalidationReason::EosOrStop
            | InvalidationReason::MaxTokens
            | InvalidationReason::Canceled
            | InvalidationReason::SequenceError => {
                self.lookahead_invalidations_eos_stop
                    .fetch_add(1, Ordering::Relaxed);
            }
            InvalidationReason::PreemptionNeeded => {
                self.lookahead_invalidations_preemption
                    .fetch_add(1, Ordering::Relaxed);
            }
            InvalidationReason::NewArrivalOrPrefill
            | InvalidationReason::PrefixCacheBoundary
            | InvalidationReason::LengthDiverged
            | InvalidationReason::RecurrentSlotChanged
            | InvalidationReason::SpeculativeActive
            | InvalidationReason::TerminateSignal
            | InvalidationReason::Disabled => {
                self.lookahead_invalidations_arrival_or_boundary
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    pub(crate) fn record_detok_enqueue(&self) {
        self.async_detok_enqueued.fetch_add(1, Ordering::Relaxed);
        let depth = self.async_detok_queue_depth.fetch_add(1, Ordering::Relaxed) + 1;
        let mut prev_max = self.async_detok_max_queue_depth.load(Ordering::Relaxed);
        while depth > prev_max {
            match self.async_detok_max_queue_depth.compare_exchange_weak(
                prev_max,
                depth,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => prev_max = actual,
            }
        }
    }

    pub(crate) fn record_detok_complete(&self) {
        self.async_detok_completed.fetch_add(1, Ordering::Relaxed);
        let mut cur = self.async_detok_queue_depth.load(Ordering::Relaxed);
        while cur > 0 {
            match self.async_detok_queue_depth.compare_exchange_weak(
                cur,
                cur - 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }

    pub(crate) fn record_detok_backpressure_wait(&self) {
        self.async_detok_backpressure_waits
            .fetch_add(1, Ordering::Relaxed);
    }
}

/// Immutable per-sequence snapshot taken at the start of decode step `t`.
#[derive(Clone, Debug)]
pub struct SequenceStepSnapshot {
    pub seq_id: usize,
    pub step_t_len: usize,
    pub prompt_len: usize,
    pub max_len: Option<usize>,
    pub token_offset: usize,
    pub recurrent_state_idx: Option<usize>,
    pub staged_speculative_len: usize,
    pub block_table_snapshot: Vec<usize>,
    pub already_terminal: bool,
}

impl SequenceStepSnapshot {
    pub fn capture(seq: &Sequence, kv_mgr: &KVCacheManager) -> Self {
        let seq_id = *seq.id();
        let block_table_snapshot = kv_mgr
            .get_block_ids(seq_id)
            .map(<[usize]>::to_vec)
            .unwrap_or_default();
        Self {
            seq_id,
            step_t_len: seq.len(),
            prompt_len: seq.prompt_tokens(),
            max_len: seq.max_len(),
            token_offset: seq.token_offset(),
            recurrent_state_idx: seq.recurrent_state_idx(),
            staged_speculative_len: seq.active_staged_speculative_len(),
            block_table_snapshot,
            already_terminal: seq.is_finished_paged_attn(),
        }
    }
}

/// Precomputed step `t+1` scheduling & slot-mapping metadata for one decode sequence.
#[derive(Clone, Debug)]
pub struct StepLookaheadEntry {
    pub seq_id: usize,
    pub step_t_len: usize,
    pub expected_len_t1: usize,
    pub required_tokens_t1: usize,
    pub token_offset: usize,
    pub recurrent_state_idx: Option<usize>,
    pub predicted_finished_on_t: bool,
    pub needs_new_block: bool,
    pub preallocated_block: bool,
    pub rollback_num_tokens: usize,
    pub precomputed_slot_t1: Option<i64>,
    pub precomputed_block_table_t1: Vec<usize>,
    pub crosses_prefix_cache_block: bool,
}

/// Precomputed step `t+1` lookahead plan for the full active decode batch.
#[derive(Clone, Debug)]
pub struct StepLookaheadPlan {
    pub block_size: usize,
    pub entries: Vec<StepLookaheadEntry>,
}

impl StepLookaheadPlan {
    /// Whether any sequence in the plan statically hits its `max_len` or is already terminal on `t`.
    pub fn any_predicted_finish(&self) -> bool {
        self.entries.iter().any(|e| e.predicted_finished_on_t)
    }

    /// Whether any sequence in the plan will cross a prefix-cache full-block boundary on `t+1`.
    pub fn any_prefix_cache_boundary(&self) -> bool {
        self.entries.iter().any(|e| e.crosses_prefix_cache_block)
    }
}

/// Validated, ready-to-run step `t+1` decode batch committed after step `t` succeeded cleanly.
pub struct CommittedLookahead {
    pub scheduled: Vec<Arc<StdMutex<Sequence>>>,
    pub entries: Vec<StepLookaheadEntry>,
}

/// Outcome of reconciling a [`StepLookaheadPlan`] against actual post-step-`t` sequence state.
pub enum LookaheadOutcome {
    Committed(CommittedLookahead),
    Invalidated {
        reason: InvalidationReason,
        rolled_back_blocks: usize,
    },
}

/// Computes the physical KV cache slot for decode token position `block_pos` given `block_table`.
#[inline]
fn compute_physical_slot(
    block_table: &[usize],
    block_pos: usize,
    block_size: usize,
) -> Option<i64> {
    if block_size == 0 {
        return None;
    }
    let block_idx = block_pos / block_size;
    let block_number = *block_table.get(block_idx)?;
    let block_offset = block_pos % block_size;
    let slot = block_number
        .checked_mul(block_size)?
        .checked_add(block_offset)?;
    i64::try_from(slot).ok()
}

/// Pure read-only step `t+1` lookahead preparation. Safe to run on a worker thread overlapped
/// with step `t`'s GPU forward pass because it reads only immutable snapshots.
pub fn build_lookahead_plan(
    snapshots: &[SequenceStepSnapshot],
    block_size: usize,
) -> Option<StepLookaheadPlan> {
    if snapshots.is_empty() || block_size == 0 {
        return None;
    }

    let mut entries = Vec::with_capacity(snapshots.len());
    for snap in snapshots {
        if snap.staged_speculative_len > 0 || snap.block_table_snapshot.is_empty() {
            return None;
        }
        let generated_before_t = snap.step_t_len.saturating_sub(snap.prompt_len);
        let predicted_finished_on_t = snap.already_terminal
            || snap
                .max_len
                .is_some_and(|max_len| generated_before_t.saturating_add(1) >= max_len);

        let expected_len_t1 = snap.step_t_len.saturating_add(1);
        let required_tokens_t1 = expected_len_t1.saturating_add(1);
        let current_blocks = snap.block_table_snapshot.len();
        let required_blocks_t1 = required_tokens_t1.div_ceil(block_size);
        let needs_new_block = required_blocks_t1 > current_blocks;

        // Prefix-cache full blocks correspond to `kv_written(len) / block_size`, where
        // `kv_written(len) = len.saturating_sub(1)`. Detect when step `t` completes a new full
        // block so `PagedAttentionScheduler::schedule` can hash and register it cleanly.
        let prev_full_blocks = snap.step_t_len.saturating_sub(1) / block_size;
        let next_full_blocks = expected_len_t1.saturating_sub(1) / block_size;
        let crosses_prefix_cache_block = next_full_blocks > prev_full_blocks;

        // Decode step `t+1` writes token at position `start_pos = expected_len_t1 - 1`.
        let block_pos_t1 = expected_len_t1
            .saturating_sub(1)
            .saturating_sub(snap.token_offset);
        let precomputed_slot_t1 = if !needs_new_block {
            compute_physical_slot(&snap.block_table_snapshot, block_pos_t1, block_size)
        } else {
            None
        };

        entries.push(StepLookaheadEntry {
            seq_id: snap.seq_id,
            step_t_len: snap.step_t_len,
            expected_len_t1,
            required_tokens_t1,
            token_offset: snap.token_offset,
            recurrent_state_idx: snap.recurrent_state_idx,
            predicted_finished_on_t,
            needs_new_block,
            preallocated_block: false,
            rollback_num_tokens: snap.step_t_len.saturating_add(1),
            precomputed_slot_t1,
            precomputed_block_table_t1: snap.block_table_snapshot.clone(),
            crosses_prefix_cache_block,
        });
    }

    Some(StepLookaheadPlan {
        block_size,
        entries,
    })
}

/// CPU/GPU overlap scheduler coordinating step `t+1` lookahead preparation, speculative block
/// allocation, fail-closed rollback, and telemetry.
pub struct OverlapScheduler {
    enabled: bool,
    telemetry: Arc<OverlapTelemetry>,
}

impl OverlapScheduler {
    pub fn new(enabled: bool, telemetry: Arc<OverlapTelemetry>) -> Self {
        Self { enabled, telemetry }
    }

    pub fn from_perf_flags(telemetry: Arc<OverlapTelemetry>) -> Self {
        Self::new(crate::perf_flags::overlap_sched_enabled(), telemetry)
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[inline]
    pub fn telemetry(&self) -> &Arc<OverlapTelemetry> {
        &self.telemetry
    }

    /// Spawn read-only step `t+1` lookahead preparation so it overlaps concurrently with step
    /// `t`'s GPU forward pass. Returns `None` when overlap is disabled or batch is ineligible.
    pub fn spawn_prepare_lookahead(
        &self,
        snapshots: Vec<SequenceStepSnapshot>,
        block_size: usize,
        has_waiting_or_prefilling: bool,
    ) -> Option<JoinHandle<Option<StepLookaheadPlan>>> {
        if !self.enabled {
            return None;
        }
        if has_waiting_or_prefilling {
            self.telemetry
                .record_invalidation(InvalidationReason::NewArrivalOrPrefill);
            return None;
        }
        if snapshots.is_empty() {
            return None;
        }
        if snapshots.iter().any(|s| s.staged_speculative_len > 0) {
            self.telemetry
                .record_invalidation(InvalidationReason::SpeculativeActive);
            return None;
        }

        let telemetry = Arc::clone(&self.telemetry);
        Some(tokio::task::spawn_blocking(move || {
            let plan = build_lookahead_plan(&snapshots, block_size);
            if plan.is_some() {
                telemetry.lookahead_prepared.fetch_add(1, Ordering::Relaxed);
            }
            plan
        }))
    }

    /// Synchronous lookahead preparation helper (used in unit tests and inline callers).
    pub fn prepare_lookahead(
        &self,
        snapshots: &[SequenceStepSnapshot],
        block_size: usize,
    ) -> Option<StepLookaheadPlan> {
        if !self.enabled {
            return None;
        }
        let plan = build_lookahead_plan(snapshots, block_size);
        if plan.is_some() {
            self.telemetry
                .lookahead_prepared
                .fetch_add(1, Ordering::Relaxed);
        }
        plan
    }

    /// Speculatively pre-allocate boundary KV blocks for step `t+1` before step `t` resolves.
    /// Every pre-allocated block is tagged on its [`StepLookaheadEntry`] so
    /// [`Self::rollback_plan`] can reclaim it losslessly via `trim_request_to_num_tokens`.
    /// Fails closed (rolling back any partial allocations) if the KV pool lacks free blocks.
    pub fn speculative_preallocate_step_t1(
        &self,
        plan: &mut StepLookaheadPlan,
        kv_mgr: &mut KVCacheManager,
    ) -> Result<usize, InvalidationReason> {
        if !self.enabled {
            return Err(InvalidationReason::Disabled);
        }
        let mut allocated_count = 0usize;
        for entry in &mut plan.entries {
            if entry.predicted_finished_on_t || !entry.needs_new_block || entry.preallocated_block {
                continue;
            }
            if !kv_mgr.can_allocate_slots(entry.seq_id, entry.required_tokens_t1, &[]) {
                // Roll back any earlier pre-allocations in this batch before signaling preemption.
                let _ = self.rollback_plan(plan, kv_mgr);
                return Err(InvalidationReason::PreemptionNeeded);
            }
            let Some(new_blocks) =
                kv_mgr.allocate_slots(entry.seq_id, entry.required_tokens_t1, &[])
            else {
                let _ = self.rollback_plan(plan, kv_mgr);
                return Err(InvalidationReason::PreemptionNeeded);
            };
            if !new_blocks.is_empty() {
                entry.preallocated_block = true;
                allocated_count += new_blocks.len();
                self.telemetry
                    .lookahead_blocks_preallocated
                    .fetch_add(new_blocks.len() as u64, Ordering::Relaxed);
            }
            if let Some(table) = kv_mgr.get_block_ids(entry.seq_id) {
                entry.precomputed_block_table_t1 = table.to_vec();
                let block_pos_t1 = entry
                    .expected_len_t1
                    .saturating_sub(1)
                    .saturating_sub(entry.token_offset);
                entry.precomputed_slot_t1 =
                    compute_physical_slot(table, block_pos_t1, plan.block_size);
            }
        }
        Ok(allocated_count)
    }

    /// Fail-closed rollback: trims back every speculatively pre-allocated block in `plan` so
    /// zero KV blocks are leaked and prefix-cache block refcounts stay exact.
    pub fn rollback_plan(
        &self,
        plan: &mut StepLookaheadPlan,
        kv_mgr: &mut KVCacheManager,
    ) -> usize {
        let mut rolled_back = 0usize;
        for entry in &mut plan.entries {
            if entry.preallocated_block {
                let before = kv_mgr.get_block_ids(entry.seq_id).map_or(0, <[usize]>::len);
                kv_mgr.trim_request_to_num_tokens(entry.seq_id, entry.rollback_num_tokens);
                let after = kv_mgr.get_block_ids(entry.seq_id).map_or(0, <[usize]>::len);
                let freed = before.saturating_sub(after);
                rolled_back += freed;
                entry.preallocated_block = false;
                if freed > 0 {
                    self.telemetry
                        .lookahead_blocks_rolled_back
                        .fetch_add(freed as u64, Ordering::Relaxed);
                }
            }
        }
        rolled_back
    }

    /// Fail-closed rollback for an already-committed lookahead batch that was superseded before
    /// execution (for example, a new request arrived on `rx` or `TERMINATE_ALL_NEXT_STEP` fired
    /// between step `t` finishing and step `t+1` launching).
    pub fn rollback_committed(
        &self,
        committed: &mut CommittedLookahead,
        kv_mgr: &mut KVCacheManager,
        reason: InvalidationReason,
    ) -> usize {
        let mut rolled_back = 0usize;
        for entry in &mut committed.entries {
            if entry.preallocated_block {
                let before = kv_mgr.get_block_ids(entry.seq_id).map_or(0, <[usize]>::len);
                kv_mgr.trim_request_to_num_tokens(entry.seq_id, entry.rollback_num_tokens);
                let after = kv_mgr.get_block_ids(entry.seq_id).map_or(0, <[usize]>::len);
                let freed = before.saturating_sub(after);
                rolled_back += freed;
                entry.preallocated_block = false;
                if freed > 0 {
                    self.telemetry
                        .lookahead_blocks_rolled_back
                        .fetch_add(freed as u64, Ordering::Relaxed);
                }
            }
        }
        self.telemetry.record_invalidation(reason);
        rolled_back
    }

    /// Reconcile a prepared [`StepLookaheadPlan`] against actual post-step-`t` sequences.
    ///
    /// Guarantees fail-closed invalidation & rollback on any EOS, stop token/string, max_tokens,
    /// cancel, error, length divergence, hybrid recurrent-slot change, preemption pressure,
    /// prefix-cache full-block boundary, or new arrival.
    #[allow(clippy::too_many_arguments)]
    pub fn reconcile_and_commit(
        &self,
        mut plan: StepLookaheadPlan,
        scheduled: Vec<Arc<StdMutex<Sequence>>>,
        kv_mgr: &mut KVCacheManager,
        waiting_len: usize,
        prefilling_len: usize,
        prefix_caching_enabled: bool,
        terminate_requested: bool,
    ) -> LookaheadOutcome {
        let invalidate = |plan: &mut StepLookaheadPlan,
                          kv_mgr: &mut KVCacheManager,
                          reason: InvalidationReason| {
            let rolled_back_blocks = self.rollback_plan(plan, kv_mgr);
            self.telemetry.record_invalidation(reason);
            LookaheadOutcome::Invalidated {
                reason,
                rolled_back_blocks,
            }
        };

        if !self.enabled {
            return invalidate(&mut plan, kv_mgr, InvalidationReason::Disabled);
        }
        if terminate_requested {
            return invalidate(&mut plan, kv_mgr, InvalidationReason::TerminateSignal);
        }
        if waiting_len > 0 || prefilling_len > 0 {
            return invalidate(&mut plan, kv_mgr, InvalidationReason::NewArrivalOrPrefill);
        }
        if scheduled.len() != plan.entries.len() || scheduled.is_empty() {
            return invalidate(&mut plan, kv_mgr, InvalidationReason::LengthDiverged);
        }

        // Validate every sequence's post-step-t state fail-closed before touching KV slots.
        for (seq_arc, entry) in scheduled.iter().zip(plan.entries.iter()) {
            let seq = get_mut_arcmutex!(seq_arc);
            if *seq.id() != entry.seq_id {
                drop(seq);
                return invalidate(&mut plan, kv_mgr, InvalidationReason::LengthDiverged);
            }
            match seq.getstate() {
                SequenceState::RunningCompletion => {}
                SequenceState::Done(StopReason::Length(_) | StopReason::ModelLength(_)) => {
                    drop(seq);
                    return invalidate(&mut plan, kv_mgr, InvalidationReason::MaxTokens);
                }
                SequenceState::Done(StopReason::Canceled) => {
                    drop(seq);
                    return invalidate(&mut plan, kv_mgr, InvalidationReason::Canceled);
                }
                SequenceState::Done(_) => {
                    drop(seq);
                    return invalidate(&mut plan, kv_mgr, InvalidationReason::EosOrStop);
                }
                SequenceState::Error
                | SequenceState::FinishedAborted
                | SequenceState::FinishedIgnored => {
                    drop(seq);
                    return invalidate(&mut plan, kv_mgr, InvalidationReason::SequenceError);
                }
                SequenceState::Waiting
                | SequenceState::Swapped
                | SequenceState::RunningPrompt
                | SequenceState::RunningPrefillPrompt => {
                    drop(seq);
                    return invalidate(&mut plan, kv_mgr, InvalidationReason::PreemptionNeeded);
                }
            }
            if seq.is_client_disconnected() {
                drop(seq);
                return invalidate(&mut plan, kv_mgr, InvalidationReason::Canceled);
            }
            if seq.active_staged_speculative_len() > 0 {
                drop(seq);
                return invalidate(&mut plan, kv_mgr, InvalidationReason::SpeculativeActive);
            }
            if seq.len() != entry.expected_len_t1 {
                drop(seq);
                return invalidate(&mut plan, kv_mgr, InvalidationReason::LengthDiverged);
            }
            if seq.recurrent_state_idx() != entry.recurrent_state_idx {
                drop(seq);
                return invalidate(&mut plan, kv_mgr, InvalidationReason::RecurrentSlotChanged);
            }
            if prefix_caching_enabled && entry.crosses_prefix_cache_block {
                drop(seq);
                return invalidate(&mut plan, kv_mgr, InvalidationReason::PrefixCacheBoundary);
            }
        }

        // Allocate any step t+1 boundary KV blocks atomically (all-or-nothing).
        if let Err(reason) = self.speculative_preallocate_step_t1(&mut plan, kv_mgr) {
            return invalidate(&mut plan, kv_mgr, reason);
        }

        // Verify every sequence's block table covers step t+1's required slots.
        for entry in &mut plan.entries {
            let Some(table) = kv_mgr.get_block_ids(entry.seq_id) else {
                return invalidate(&mut plan, kv_mgr, InvalidationReason::PreemptionNeeded);
            };
            let required_blocks = entry.required_tokens_t1.div_ceil(plan.block_size);
            if table.len() < required_blocks {
                return invalidate(&mut plan, kv_mgr, InvalidationReason::PreemptionNeeded);
            }
            entry.precomputed_block_table_t1 = table.to_vec();
            let block_pos_t1 = entry
                .expected_len_t1
                .saturating_sub(1)
                .saturating_sub(entry.token_offset);
            entry.precomputed_slot_t1 = compute_physical_slot(table, block_pos_t1, plan.block_size);
        }

        self.telemetry
            .lookahead_hits
            .fetch_add(1, Ordering::Relaxed);
        self.telemetry
            .overlapped_steps
            .fetch_add(1, Ordering::Relaxed);

        LookaheadOutcome::Committed(CommittedLookahead {
            scheduled,
            entries: plan.entries,
        })
    }
}
