//! Pure deterministic Break-Even Policy (`DisaggBreakEvenPolicy`) governing when
//! disaggregated prefill beats local execution.

use serde::{Deserialize, Serialize};

/// Standard link speeds (Gbps) exposed in break-even policy tables (`1 / 10 / 25 / 100 / 200 Gbps`).
pub const STANDARD_DISAGG_LINK_GBPS: [f64; 5] = [1.0, 10.0, 25.0, 100.0, 200.0];

/// Reason why disaggregated prefill was skipped in favor of local execution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum DisaggKeepLocalReason {
    PrefixCacheHit {
        hit_ratio: f64,
        floor: f64,
    },
    PromptTooShort {
        prompt_tokens: u64,
        min_prompt_tokens: u64,
    },
    InvalidLinkBandwidth {
        nic_link_gbps: f64,
    },
    NoPrefillSpeedup {
        prefill_speedup_ratio: f64,
    },
    TransferOverheadExceedsGain {
        estimated_transfer_ms: f64,
        estimated_prefill_saved_ms: f64,
        net_gain_ms: f64,
        min_net_gain_ms: f64,
    },
}

/// Pure deterministic routing decision emitted by [`DisaggBreakEvenPolicy::evaluate`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
pub enum DisaggDecision {
    KeepLocal(DisaggKeepLocalReason),
    Disaggregate {
        estimated_transfer_ms: f64,
        estimated_prefill_saved_ms: f64,
    },
}

/// Default workload parameters exposed alongside `/v1/internal/disagg/policy`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DisaggWorkloadProfile {
    /// Fixed F32 GDN recurrent + Conv1D state footprint (bytes). Zen 7 35B-A3B default: ~66 MB.
    pub fixed_recurrent_bytes: u64,
    /// Per-token PagedAttention KV footprint across active attention layers (bytes/token).
    /// Zen 7 35B-A3B BF16 default: 20,480 B/tok (10 layers * 2 K/V * 2 heads * 256 dim * 2 B).
    pub kv_bytes_per_tok: u64,
    /// Remote prefill throughput speedup over the local decode node (e.g. DGX vs EVO = 3.0x).
    pub prefill_speedup_ratio: f64,
}

impl Default for DisaggWorkloadProfile {
    fn default() -> Self {
        Self {
            fixed_recurrent_bytes: 66_000_000,
            kv_bytes_per_tok: 20_480,
            prefill_speedup_ratio: 3.0,
        }
    }
}

/// Break-even prompt threshold at a specific NIC link speed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LinkBreakEvenThreshold {
    pub nic_link_gbps: f64,
    pub effective_gbps: f64,
    /// Minimum prompt token count at which disaggregation clears `min_net_gain_ms`, or `None`
    /// when per-token transfer latency alone exceeds per-token prefill savings.
    pub break_even_prompt_tokens: Option<u64>,
    pub transfer_ms_at_16k_tokens: f64,
    pub prefill_saved_ms_at_16k_tokens: f64,
    pub decision_at_16k_tokens: DisaggDecision,
}

/// Pure deterministic estimator governing when prefill/decode disaggregation is profitable
/// over keeping prefill local.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DisaggBreakEvenPolicy {
    /// Never throw away a warm local prefix cache once hit ratio meets/exceeds this floor.
    pub local_prefix_hit_floor: f64,
    /// Minimum prompt length before disaggregation is considered.
    pub min_prompt_tokens: u64,
    /// Minimum net latency reduction (ms) required after paying HZHS wire transfer cost.
    pub min_net_gain_ms: f64,
    /// Fraction of nominal NIC link bandwidth sustained by payload transfer (default `0.80`).
    pub effective_nic_utilization: f64,
    /// Local decode node's baseline prefill throughput (tokens/sec).
    pub local_prefill_toks_per_sec: f64,
    /// Fixed per-request RPC/serialization overhead (ms).
    pub rpc_overhead_ms: f64,
}

impl Default for DisaggBreakEvenPolicy {
    fn default() -> Self {
        Self {
            local_prefix_hit_floor: 0.25,
            min_prompt_tokens: 2_048,
            min_net_gain_ms: 250.0,
            effective_nic_utilization: 0.80,
            local_prefill_toks_per_sec: 4_000.0,
            rpc_overhead_ms: 0.0,
        }
    }
}

impl DisaggBreakEvenPolicy {
    /// Estimates HZHS wire transfer latency in milliseconds:
    /// `(fixed_recurrent_bytes + prompt_tokens * kv_bytes_per_tok) / (nic_link_gbps * 1e9 / 8 * effective_util) * 1000`.
    #[allow(clippy::cast_precision_loss)]
    pub fn estimate_transfer_ms(
        &self,
        prompt_tokens: u64,
        nic_link_gbps: f64,
        fixed_recurrent_bytes: u64,
        kv_bytes_per_tok: u64,
    ) -> f64 {
        let state_bytes = fixed_recurrent_bytes
            .saturating_add(prompt_tokens.saturating_mul(kv_bytes_per_tok))
            as f64;
        let effective_bytes_per_sec =
            nic_link_gbps * (1_000_000_000.0 / 8.0) * self.effective_nic_utilization;
        (state_bytes / effective_bytes_per_sec) * 1000.0 + self.rpc_overhead_ms
    }

    /// Estimates prefill time saved (ms) by running uncached prompt tokens on a faster remote
    /// prefill worker with speedup `prefill_speedup_ratio`.
    #[allow(clippy::cast_precision_loss)]
    pub fn estimate_prefill_saved_ms(
        &self,
        prompt_tokens: u64,
        prefix_cache_hit_ratio: f64,
        prefill_speedup_ratio: f64,
    ) -> f64 {
        let clamped_hit = prefix_cache_hit_ratio.clamp(0.0, 1.0);
        let uncached_tokens = (prompt_tokens as f64) * (1.0 - clamped_hit);
        let local_prefill_ms = (uncached_tokens / self.local_prefill_toks_per_sec) * 1000.0;
        let remote_prefill_ms = local_prefill_ms / prefill_speedup_ratio;
        (local_prefill_ms - remote_prefill_ms).max(0.0)
    }

    /// Evaluates whether a request should stay local or disaggregate prefill to a remote node.
    pub fn evaluate(
        &self,
        prompt_tokens: u64,
        nic_link_gbps: f64,
        prefix_cache_hit_ratio: f64,
        fixed_recurrent_bytes: u64,
        kv_bytes_per_tok: u64,
        prefill_speedup_ratio: f64,
    ) -> DisaggDecision {
        // 1. Protect warm local prefix caches first.
        if prefix_cache_hit_ratio.is_finite()
            && prefix_cache_hit_ratio >= self.local_prefix_hit_floor
        {
            return DisaggDecision::KeepLocal(DisaggKeepLocalReason::PrefixCacheHit {
                hit_ratio: prefix_cache_hit_ratio,
                floor: self.local_prefix_hit_floor,
            });
        }

        // 2. Enforce minimum prompt length floor.
        if prompt_tokens < self.min_prompt_tokens {
            return DisaggDecision::KeepLocal(DisaggKeepLocalReason::PromptTooShort {
                prompt_tokens,
                min_prompt_tokens: self.min_prompt_tokens,
            });
        }

        // 3. Validate physical link bandwidth and speedup ratio.
        if !nic_link_gbps.is_finite()
            || nic_link_gbps <= 0.0
            || !self.effective_nic_utilization.is_finite()
            || self.effective_nic_utilization <= 0.0
        {
            return DisaggDecision::KeepLocal(DisaggKeepLocalReason::InvalidLinkBandwidth {
                nic_link_gbps,
            });
        }
        if !prefill_speedup_ratio.is_finite()
            || prefill_speedup_ratio <= 1.0
            || !self.local_prefill_toks_per_sec.is_finite()
            || self.local_prefill_toks_per_sec <= 0.0
        {
            return DisaggDecision::KeepLocal(DisaggKeepLocalReason::NoPrefillSpeedup {
                prefill_speedup_ratio,
            });
        }

        let estimated_transfer_ms = self.estimate_transfer_ms(
            prompt_tokens,
            nic_link_gbps,
            fixed_recurrent_bytes,
            kv_bytes_per_tok,
        );
        let estimated_prefill_saved_ms = self.estimate_prefill_saved_ms(
            prompt_tokens,
            prefix_cache_hit_ratio,
            prefill_speedup_ratio,
        );
        let net_gain_ms = estimated_prefill_saved_ms - estimated_transfer_ms;

        if net_gain_ms > self.min_net_gain_ms {
            DisaggDecision::Disaggregate {
                estimated_transfer_ms,
                estimated_prefill_saved_ms,
            }
        } else {
            DisaggDecision::KeepLocal(DisaggKeepLocalReason::TransferOverheadExceedsGain {
                estimated_transfer_ms,
                estimated_prefill_saved_ms,
                net_gain_ms,
                min_net_gain_ms: self.min_net_gain_ms,
            })
        }
    }

    /// Analytically computes the minimum prompt length (with cold local cache `hit_ratio = 0.0`)
    /// at which disaggregation clears `min_net_gain_ms` on `nic_link_gbps`, or `None` when
    /// per-token wire transfer cost is >= per-token prefill savings.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub fn break_even_prompt_tokens(
        &self,
        nic_link_gbps: f64,
        fixed_recurrent_bytes: u64,
        kv_bytes_per_tok: u64,
        prefill_speedup_ratio: f64,
    ) -> Option<u64> {
        if !nic_link_gbps.is_finite()
            || nic_link_gbps <= 0.0
            || !prefill_speedup_ratio.is_finite()
            || prefill_speedup_ratio <= 1.0
            || !self.local_prefill_toks_per_sec.is_finite()
            || self.local_prefill_toks_per_sec <= 0.0
            || !self.effective_nic_utilization.is_finite()
            || self.effective_nic_utilization <= 0.0
        {
            return None;
        }

        let effective_bytes_per_sec =
            nic_link_gbps * (1_000_000_000.0 / 8.0) * self.effective_nic_utilization;
        let saved_ms_per_tok =
            (1000.0 / self.local_prefill_toks_per_sec) * (1.0 - 1.0 / prefill_speedup_ratio);
        let xfer_ms_per_tok = (kv_bytes_per_tok as f64 / effective_bytes_per_sec) * 1000.0;
        let net_ms_per_tok = saved_ms_per_tok - xfer_ms_per_tok;
        if net_ms_per_tok <= 0.0 {
            return None;
        }

        let fixed_transfer_ms = (fixed_recurrent_bytes as f64 / effective_bytes_per_sec) * 1000.0
            + self.rpc_overhead_ms;
        let needed_tokens = ((fixed_transfer_ms + self.min_net_gain_ms) / net_ms_per_tok).ceil();
        if !needed_tokens.is_finite() || needed_tokens < 0.0 || needed_tokens > (u64::MAX as f64) {
            return None;
        }
        let mut candidate = (needed_tokens as u64).max(self.min_prompt_tokens);
        // Handle exact boundary where net_gain_ms == min_net_gain_ms (strict `>`).
        if matches!(
            self.evaluate(
                candidate,
                nic_link_gbps,
                0.0,
                fixed_recurrent_bytes,
                kv_bytes_per_tok,
                prefill_speedup_ratio,
            ),
            DisaggDecision::KeepLocal(_)
        ) {
            candidate = candidate.saturating_add(1);
        }
        Some(candidate)
    }

    /// Computes break-even prompt thresholds across `1 / 10 / 25 / 100 / 200 Gbps`.
    pub fn threshold_table(
        &self,
        fixed_recurrent_bytes: u64,
        kv_bytes_per_tok: u64,
        prefill_speedup_ratio: f64,
    ) -> Vec<LinkBreakEvenThreshold> {
        const REF_PROMPT_TOKENS: u64 = 16_384;
        STANDARD_DISAGG_LINK_GBPS
            .iter()
            .map(|&gbps| {
                let break_even_prompt_tokens = self.break_even_prompt_tokens(
                    gbps,
                    fixed_recurrent_bytes,
                    kv_bytes_per_tok,
                    prefill_speedup_ratio,
                );
                let transfer_ms_at_16k_tokens = self.estimate_transfer_ms(
                    REF_PROMPT_TOKENS,
                    gbps,
                    fixed_recurrent_bytes,
                    kv_bytes_per_tok,
                );
                let prefill_saved_ms_at_16k_tokens =
                    self.estimate_prefill_saved_ms(REF_PROMPT_TOKENS, 0.0, prefill_speedup_ratio);
                let decision_at_16k_tokens = self.evaluate(
                    REF_PROMPT_TOKENS,
                    gbps,
                    0.0,
                    fixed_recurrent_bytes,
                    kv_bytes_per_tok,
                    prefill_speedup_ratio,
                );
                LinkBreakEvenThreshold {
                    nic_link_gbps: gbps,
                    effective_gbps: gbps * self.effective_nic_utilization,
                    break_even_prompt_tokens,
                    transfer_ms_at_16k_tokens,
                    prefill_saved_ms_at_16k_tokens,
                    decision_at_16k_tokens,
                }
            })
            .collect()
    }
}
