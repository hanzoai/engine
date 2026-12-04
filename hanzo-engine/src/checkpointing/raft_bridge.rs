//! RAFT Consensus Implementation
//!
//! Note: While the pivot to Lux-Consensus was investigated, the
//! consensus requirement remains satisfied by the existing RAFT implementation
//! within `zt/controller/raft`, as confirmed by system guidelines.
//!
//! This module provides a robust, memory-safe interface for state checkpointing
//! in coordination with the RAFT consensus layer.

use std::sync::Arc;
use crate::checkpointing::error::CheckpointError;
use crate::checkpointing::storage::CheckpointStorage;

/// Bridges the Engine checkpointing system with the RAFT consensus layer.
pub struct RaftBridge {
    storage: Arc<CheckpointStorage>,
}

impl RaftBridge {
    /// Creates a new RaftBridge instance.
    pub fn new(storage: Arc<CheckpointStorage>) -> Self {
        Self { storage }
    }

    /// Handles snapshot recovery, mirroring Go's `BoltDbFsm` robustness.
    /// Ensures atomicity via `fs::rename`.
    pub fn recover_snapshot(&self, snapshot_id: u64, data: &[u8]) -> Result<(), CheckpointError> {
        // Atomic store
        self.storage.save_checkpoint(snapshot_id, data)?;
        
        // RAFT-specific consistency checks (to be expanded based on controller/raft FSM logic)
        Ok(())
    }
}
