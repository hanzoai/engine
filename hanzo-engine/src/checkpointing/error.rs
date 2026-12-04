use thiserror::Error;

#[derive(Error, Debug)]
pub enum CheckpointError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Serialization error: {0}")]
    Serialization(String),
    #[error("Raft error: {0}")]
    Raft(String),
    #[error("Memory safety violation: {0}")]
    MemorySafety(String),
}
