//! Centralized ML Checkpointing and RAFT Integration
//!
//! Provides a robust, memory-safe checkpointing system that uses
//! RAFT to ensure consensus on checkpoint state across nodes.

pub mod error;
pub mod fsm;
pub mod raft_bridge;
pub mod storage;

pub use error::CheckpointError;
pub use storage::CheckpointStorage;
pub use raft_bridge::RaftBridge;
