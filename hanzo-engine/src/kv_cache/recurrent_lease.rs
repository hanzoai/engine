use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ReclaimEntry {
    pub(crate) slot_idx: usize,
    pub(crate) lease_id: u64,
    pub(crate) from_drop: bool,
}

#[derive(Debug, Default)]
pub(crate) struct RecurrentReclaimQueue {
    pending: Mutex<Vec<ReclaimEntry>>,
}

impl RecurrentReclaimQueue {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn enqueue(&self, entry: ReclaimEntry) {
        // Recover from poison so unwind-triggered drops still return slots cleanly.
        let mut guard = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        guard.push(entry);
    }

    pub(crate) fn drain(&self) -> Vec<ReclaimEntry> {
        let mut guard = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *guard)
    }

    pub(crate) fn pending_len(&self) -> usize {
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

/// RAII ownership handle for a single recurrent-state slot in [`super::HybridCache`].
///
/// Guarantees exactly-once reclamation on every exit path (normal finish, error, cancel,
/// client disconnect, timeout, preemption, or panic unwind) without taking cache/GPU locks
/// inside `Drop`.
pub struct RecurrentSlotLease {
    slot_idx: usize,
    lease_id: u64,
    seq_id: Option<usize>,
    released: AtomicBool,
    reclaim: Arc<RecurrentReclaimQueue>,
}

impl std::fmt::Debug for RecurrentSlotLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RecurrentSlotLease")
            .field("slot_idx", &self.slot_idx)
            .field("lease_id", &self.lease_id)
            .field("seq_id", &self.seq_id)
            .field("released", &self.released.load(Ordering::Relaxed))
            .finish()
    }
}

impl RecurrentSlotLease {
    pub(crate) fn new(
        slot_idx: usize,
        lease_id: u64,
        seq_id: Option<usize>,
        reclaim: Arc<RecurrentReclaimQueue>,
    ) -> Self {
        Self {
            slot_idx,
            lease_id,
            seq_id,
            released: AtomicBool::new(false),
            reclaim,
        }
    }

    #[inline]
    pub fn slot_idx(&self) -> usize {
        self.slot_idx
    }

    #[inline]
    pub fn lease_id(&self) -> u64 {
        self.lease_id
    }

    #[inline]
    pub fn seq_id(&self) -> Option<usize> {
        self.seq_id
    }

    #[inline]
    pub fn is_released(&self) -> bool {
        self.released.load(Ordering::Acquire)
    }

    /// Enqueue this slot for exactly-once reclamation; subsequent calls and `Drop` are no-ops.
    pub fn release(&self) -> bool {
        if !self.released.swap(true, Ordering::AcqRel) {
            self.reclaim.enqueue(ReclaimEntry {
                slot_idx: self.slot_idx,
                lease_id: self.lease_id,
                from_drop: false,
            });
            true
        } else {
            false
        }
    }

    /// Claim exact-once direct release when the caller already holds `&mut HybridCache`.
    pub(crate) fn take_direct_release(&self) -> bool {
        !self.released.swap(true, Ordering::AcqRel)
    }
}

impl Drop for RecurrentSlotLease {
    fn drop(&mut self) {
        if !self.released.swap(true, Ordering::AcqRel) {
            self.reclaim.enqueue(ReclaimEntry {
                slot_idx: self.slot_idx,
                lease_id: self.lease_id,
                from_drop: true,
            });
        }
    }
}

/// Sequence-level recurrent slot ownership binding supporting both RAII leases and legacy raw slots.
#[derive(Debug, Default)]
pub struct RecurrentSlotBinding {
    lease: Option<RecurrentSlotLease>,
    raw_slot: Option<usize>,
}

impl RecurrentSlotBinding {
    pub fn empty() -> Self {
        Self {
            lease: None,
            raw_slot: None,
        }
    }

    pub fn from_raw(raw_slot: Option<usize>) -> Self {
        Self {
            lease: None,
            raw_slot,
        }
    }

    pub fn from_lease(lease: RecurrentSlotLease) -> Self {
        let slot = lease.slot_idx();
        Self {
            lease: Some(lease),
            raw_slot: Some(slot),
        }
    }

    #[inline]
    pub fn slot_idx(&self) -> Option<usize> {
        self.lease
            .as_ref()
            .filter(|l| !l.is_released())
            .map(RecurrentSlotLease::slot_idx)
            .or(self.raw_slot)
    }

    #[inline]
    pub fn lease(&self) -> Option<&RecurrentSlotLease> {
        self.lease.as_ref()
    }

    pub fn set_lease(&mut self, lease: RecurrentSlotLease) {
        self.raw_slot = Some(lease.slot_idx());
        self.lease = Some(lease);
    }

    pub fn set_raw(&mut self, idx: Option<usize>) {
        match idx {
            None => {
                // Dropping any active lease triggers RAII reclamation.
                self.lease = None;
                self.raw_slot = None;
            }
            Some(slot) => {
                if self
                    .lease
                    .as_ref()
                    .is_some_and(|existing| existing.slot_idx() != slot)
                {
                    self.lease = None;
                }
                self.raw_slot = Some(slot);
            }
        }
    }

    pub fn take_lease(&mut self) -> Option<RecurrentSlotLease> {
        self.raw_slot = None;
        self.lease.take()
    }

    /// Release ownership explicitly (marking any RAII lease released) and return the slot index.
    pub fn release(&mut self) -> Option<usize> {
        let slot = self.slot_idx();
        if let Some(lease) = self.lease.take() {
            lease.release();
        }
        self.raw_slot = None;
        slot
    }

    /// Release ownership explicitly; returns `Some(slot)` only for legacy unleased raw slots
    /// (RAII-leased slots reclaim via their `(slot_idx, lease_id)` queue without ABA risk).
    pub fn release_returning_unleased(&mut self) -> Option<usize> {
        if let Some(lease) = self.lease.take() {
            lease.release();
            self.raw_slot = None;
            None
        } else {
            self.raw_slot.take()
        }
    }
}

#[derive(Clone, Debug)]
pub struct SlotOwnershipRecord {
    pub lease_id: u64,
    pub seq_id: Option<usize>,
    pub acquired_at: Instant,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct RecurrentPoolCounters {
    pub(crate) allocations_total: u64,
    pub(crate) reclamations_total: u64,
    pub(crate) drop_reclamations_total: u64,
    pub(crate) orphan_reclamations_total: u64,
    pub(crate) deferrals_total: u64,
    pub(crate) sync_barriers_total: u64,
    pub(crate) double_free_ignored_total: u64,
    pub(crate) reset_failures_total: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RecurrentPoolMetrics {
    pub capacity: usize,
    pub max_capacity: Option<usize>,
    pub active_slots: usize,
    pub free_slots: usize,
    pub pending_reclaim: usize,
    pub allocations_total: u64,
    pub reclamations_total: u64,
    pub drop_reclamations_total: u64,
    pub orphan_reclamations_total: u64,
    pub deferrals_total: u64,
    pub sync_barriers_total: u64,
    pub double_free_ignored_total: u64,
    pub reset_failures_total: u64,
    pub max_slot_hold_ms: u64,
    pub invariant_ok: bool,
}
