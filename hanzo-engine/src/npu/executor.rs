use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BucketSpec {
    pub batch: usize,
    pub seq: usize,
    // Compute precision only; inputs are always 32-bit token ids.
    pub dtype: String,
    pub hidden_dim: usize,
    // Relative to the model directory.
    pub file_name: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphBundle {
    pub executor: String,
    pub numerics: String,
    pub graphs: Vec<BucketSpec>,
}

// Probes must be cheap, side-effect free and repeatable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProbeStatus {
    Available,
    Unavailable(String),
}

impl ProbeStatus {
    pub fn is_available(&self) -> bool {
        matches!(self, Self::Available)
    }
}

pub trait GraphExecutor: Send + Sync {
    // Matches the manifest `executor` string.
    fn name(&self) -> &'static str;

    fn tier(&self) -> &'static str;

    fn probe(&self) -> ProbeStatus;

    // True only if concurrent `run` calls need no external lock.
    fn is_reentrant(&self) -> bool;

    fn warmup(&self) -> anyhow::Result<()> {
        Ok(())
    }

    fn load(&mut self, bundle: &GraphBundle) -> anyhow::Result<()>;

    // Executors with relative graph files need this so `run` never resolves them against the cwd.
    fn set_model_dir(&mut self, _dir: &std::path::Path) {}

    // Empty until `load`.
    fn shapes(&self) -> &[BucketSpec];

    // Returns `[batch, seq, hidden]` states, or `[batch, hidden]` for a graph that pools.
    fn run(
        &self,
        input_ids: &[u32],
        attention_mask: &[u8],
        bucket: &BucketSpec,
    ) -> anyhow::Result<Vec<f32>>;

    fn close(&mut self) -> anyhow::Result<()>;
}
