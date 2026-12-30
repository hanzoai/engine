//! A persistent prefix belongs to one fully measured load. Later changes retire
//! its disk cache, even if the same adapter is removed or setting restored.

use std::sync::{atomic::Ordering, Arc, RwLock, RwLockWriteGuard};

use super::Measured;

pub(crate) struct SpillBinding {
    pub(crate) load: LoadRevision,
    pub(crate) identity: [u8; 32],
}

impl SpillBinding {
    pub(crate) fn current(&self) -> bool {
        self.load.current()
    }
}

/// Kept at sequence admission as well as by the cache. Identical files on
/// two separate loads do not make their in-flight requests interchangeable.
#[derive(Clone)]
pub(crate) struct LoadRevision {
    pub(crate) measured: Arc<Measured>,
    revision: u64,
}

impl LoadRevision {
    pub(crate) fn capture(measured: Arc<Measured>) -> Self {
        let revision = measured.revision.load(Ordering::Acquire);
        Self { measured, revision }
    }

    fn current(&self) -> bool {
        self.measured.revision.load(Ordering::Acquire) == self.revision
    }

    pub(crate) fn accepts(&self, admitted: Option<&Self>) -> bool {
        admitted.is_some_and(|request| {
            Arc::ptr_eq(&self.measured, &request.measured)
                && request.revision == self.revision
                && self.current()
        })
    }

    pub(crate) fn changed(&mut self) -> bool {
        let latest = self.measured.revision.load(Ordering::Acquire);
        std::mem::replace(&mut self.revision, latest) != latest
    }
}

impl Measured {
    /// Advance under the writer lock, before publishing the new state. A binding
    /// reads all three locks and checks its revision again after taking the digest.
    pub(super) fn changing<'a, T>(&self, lock: &'a RwLock<T>) -> RwLockWriteGuard<'a, T> {
        let guard = lock.write().expect("measured state lock");
        self.revision.fetch_add(1, Ordering::AcqRel);
        guard
    }

    /// Reboot can reuse this pipeline. The last ISQ label cannot distinguish
    /// a direct load from requantizing already quantized tensors in place.
    pub(super) fn record_runtime_isq(&self, label: String) {
        self.in_place_isq.store(true, Ordering::Release);
        *self.changing(&self.isq) = Some(label);
    }

    pub(crate) fn bind_spill(self: &Arc<Self>) -> Option<SpillBinding> {
        let load = LoadRevision::capture(Arc::clone(self));
        if !self.unmeasured().is_empty()
            || self.mounted_sha256().is_some()
            || self.in_place_isq.load(Ordering::Acquire)
        {
            return None;
        }
        let mut identity = [0; 32];
        hex::decode_to_slice(self.identity_sha256(), &mut identity).ok()?;
        let binding = SpillBinding { load, identity };
        binding.current().then_some(binding)
    }
}
