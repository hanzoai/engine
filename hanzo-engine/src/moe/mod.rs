pub mod expert_cache;
mod experts;
pub(crate) mod grouped;
pub mod hybrid_cold;
pub mod prefetch;

use hanzo_quant::Shard;

pub use expert_cache::{
    active_expert_cache_policy, expert_cache_budget_bytes, expert_prefetch_enabled,
    set_expert_cache_budget_bytes, set_expert_cache_policy, set_expert_prefetch_enabled,
    CountMinSketch4, ExpertCache, ExpertCacheConfig, ExpertCachePolicy, ExpertCacheStats,
    ExpertKey, InsertOutcome, ShardedExpertCache,
};
pub use experts::{MoEExperts, MoEExpertsConfig};
pub use hybrid_cold::{
    hybrid_cold_telemetry, reset_hybrid_cold_telemetry, ColdExpertBank, ColdExpertGroup,
    CpuTensorExpertBank, GgufCpuExpertBank, GgufHotExpertEvaluator, HotExpertAssignment,
    HotExpertEvaluator, HotExpertSet, HybridColdGgufAttachment, HybridColdTelemetry,
    HybridDispatchPlan, HybridExpertDispatch, QuantMethodExpertBank, TensorHotExpertEvaluator,
    TokenAssignment,
};
pub use prefetch::{
    predict_topk_from_logits_tensor, predict_topk_from_router_weights, CallbackPrefetchBackend,
    ExpertPrefetcher, LayerTransitionPredictor, MmapBankExtent, MmapExpertRegistry,
    MmapWillNeedBackend, PrefetchBackend, PrefetchConfig, PrefetchStats,
};

pub fn shard(dim: usize, rank: usize, world_size: usize) -> Shard {
    Shard::Simple {
        dim,
        rank,
        world_size,
    }
}
