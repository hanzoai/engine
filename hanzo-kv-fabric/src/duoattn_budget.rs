// Copyright 2026 Hanzo AI, Inc.
// SPDX-License-Identifier: MIT

//! Integration bridge between `hanzo_duoattn` head-partitioning profiles and KV-fabric block sizing.

use hanzo_duoattn::profile::{HeadCalibrationProfile, HeadRole};

/// Summarizes KV-fabric byte budgets derived from a calibrated [`HeadCalibrationProfile`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DuoAttnFabricBudget {
    pub retrieval_heads: usize,
    pub streaming_heads: usize,
    pub per_token_kv_bytes: usize,
}

/// Computes the per-token KV-fabric budget for a calibrated `hanzo-duoattn` profile.
pub fn fabric_budget_for_profile(
    profile: &HeadCalibrationProfile,
    bytes_per_elem: usize,
) -> DuoAttnFabricBudget {
    let retrieval_heads = profile
        .heads
        .iter()
        .filter(|h| h.role == HeadRole::Retrieval)
        .count();
    let streaming_heads = profile.heads.len().saturating_sub(retrieval_heads);
    let head_dim = profile.head_dim;
    let ret_bytes = retrieval_heads * 2 * head_dim * bytes_per_elem;
    let stream_cap = profile.sink_tokens + profile.window_tokens;
    let stream_bytes = if stream_cap == 0 {
        0
    } else {
        streaming_heads * 2 * head_dim * bytes_per_elem
    };
    DuoAttnFabricBudget {
        retrieval_heads,
        streaming_heads,
        per_token_kv_bytes: ret_bytes + stream_bytes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_duoattn::profile::{HeadCalibrationProfile, ModelIdentity};

    #[test]
    fn computes_budget_from_profile() {
        let model = ModelIdentity::pure_attention("test-9b".to_string(), 4, 8, 2, 64).unwrap();
        let alphas = vec![0.9_f32; model.num_attn_layers * model.num_kv_heads];
        let profile = HeadCalibrationProfile::from_alphas(&model, 4, 64, 0.5, 42, 10, 0.1, 1.0, 0.2, &alphas).unwrap();
        let b = fabric_budget_for_profile(&profile, 2);
        assert_eq!(b.retrieval_heads + b.streaming_heads, profile.heads.len());
        assert!(b.per_token_kv_bytes > 0);
    }
}
