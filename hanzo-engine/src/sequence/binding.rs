//! Capture the load at admission and retake its identity when recording the run.

use std::sync::Arc;

use super::Sequence;
use crate::pipeline::{measured::LoadRevision, Measured};
use crate::run_record::RunBinding;

impl Sequence {
    /// Names what the request was admitted under in its run record.
    pub fn set_run_binding(&mut self, binding: RunBinding, measured: Option<Arc<Measured>>) {
        self.run_binding = binding;
        self.measured = measured.map(LoadRevision::capture);
    }

    pub(crate) fn cache_admission(&self) -> Option<&LoadRevision> {
        self.measured.as_ref()
    }

    /// The binding the run is recorded under: the one it was admitted under, with the model's
    /// identity taken again.
    pub(super) fn recorded_binding(&self) -> RunBinding {
        let mut binding = match self.measured.as_ref().map(|load| &load.measured) {
            Some(m) => self.run_binding.clone().retaken(
                m.identity_sha256(),
                m.mounted_sha256(),
                m.unmeasured(),
            ),
            None => self.run_binding.clone(),
        };
        if let Some(session) = &self.memory_scope.session {
            binding.session_memory = session.evidence();
            if binding.session_memory.is_none() {
                binding.unmeasured.push("session_memory".to_string());
            }
        }
        binding
    }
}
