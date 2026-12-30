mod experts;
pub(crate) mod grouped;
pub mod hybrid_cold;

use hanzo_quant::Shard;

pub use experts::{MoEExperts, MoEExpertsConfig};
pub use hybrid_cold::{
    hybrid_cold_telemetry, reset_hybrid_cold_telemetry, ColdExpertBank, ColdExpertGroup,
    CpuTensorExpertBank, GgufCpuExpertBank, GgufHotExpertEvaluator, HotExpertAssignment,
    HotExpertEvaluator, HotExpertSet, HybridColdGgufAttachment, HybridColdTelemetry,
    HybridDispatchPlan, HybridExpertDispatch, QuantMethodExpertBank, TensorHotExpertEvaluator,
    TokenAssignment,
};

pub fn shard(dim: usize, rank: usize, world_size: usize) -> Shard {
    Shard::Simple {
        dim,
        rank,
        world_size,
    }
}
