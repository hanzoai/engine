use serde::{Serialize, Deserialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionProfile {
    pub version: String,
    pub quantization_scale: i32,
    pub overflow_policy: OverflowPolicy,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum OverflowPolicy {
    Saturate,
    Panic,
}
