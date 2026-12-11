pub mod arithmetic;
pub mod quantization;
pub mod types;

use serde::{Serialize, Deserialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExecutionMode {
    Canonical,
    FastPath, // Non-deterministic, for research/testing only
}

pub trait DeterministicOp {
    fn execute(&self) -> Result<Vec<i32>, &'static str>;
}
