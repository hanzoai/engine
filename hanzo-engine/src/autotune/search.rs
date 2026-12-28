//! Closed-loop 2-stage autotune search (coarse bracket -> fine polish) with a hard fail-closed
//! greedy token-parity gate, Pareto objective selection, and atomic profile persistence.

use std::collections::HashSet;
use std::fmt;
use std::path::PathBuf;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::discovery::{compute_safe_pa_context_len, BackendKind, HwDiscovery};
use super::profile::{
    load_cached_profile, now_unix_secs, save_cached_profile, AutotuneEntry, AutotuneProfile,
    AutotuneSettings, GraphMode, KvCacheDtype,
};
use crate::cluster::{DisaggBreakEvenPolicy, DisaggWorkloadProfile};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AutotuneObjective {
    Decode,
    Prefill,
    #[default]
    Balanced,
}

impl AutotuneObjective {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Decode => "decode",
            Self::Prefill => "prefill",
            Self::Balanced => "balanced",
        }
    }
}

impl fmt::Display for AutotuneObjective {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchStage {
    Reference,
    Coarse,
    Fine,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ParityVerdict {
    Verified {
        token_hash: String,
        token_count: usize,
    },
    TokenHashMismatch {
        expected: String,
        actual: String,
    },
    GraphSafetyViolation {
        reason: String,
    },
    ExecutionError {
        message: String,
    },
}

impl ParityVerdict {
    pub const fn is_verified(&self) -> bool {
        matches!(self, Self::Verified { .. })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutotuneCandidate {
    pub id: usize,
    pub stage: SearchStage,
    pub settings: AutotuneSettings,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AutotuneEvalResult {
    pub tg_tok_s: f64,
    pub pp_tok_s: f64,
    #[serde(default)]
    pub greedy_tokens: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub greedy_text: Option<String>,
    pub graph_safety_ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph_safety_note: Option<String>,
}

impl AutotuneEvalResult {
    pub fn parity_digest(&self) -> Option<(String, usize)> {
        if !self.greedy_tokens.is_empty() {
            return Some((
                compute_token_hash(&self.greedy_tokens),
                self.greedy_tokens.len(),
            ));
        }
        self.greedy_text
            .as_deref()
            .filter(|t| !t.is_empty())
            .map(|t| (compute_text_parity_hash(t), t.len()))
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CandidateOutcome {
    pub candidate: AutotuneCandidate,
    pub verdict: ParityVerdict,
    pub tg_tok_s: f64,
    pub pp_tok_s: f64,
    pub pareto_optimal: bool,
}

#[derive(Clone, Debug)]
pub struct AutotuneConfig {
    pub model_arch: String,
    pub quant_format: String,
    pub objective: AutotuneObjective,
    pub cache_dir: PathBuf,
    pub persist: bool,
    pub max_coarse_candidates: usize,
    pub max_fine_candidates: usize,
    pub estimated_model_bytes: u64,
}

impl AutotuneConfig {
    pub fn new(
        model_arch: impl Into<String>,
        quant_format: impl Into<String>,
        objective: AutotuneObjective,
        cache_dir: PathBuf,
    ) -> Self {
        Self {
            model_arch: model_arch.into(),
            quant_format: quant_format.into(),
            objective,
            cache_dir,
            persist: true,
            max_coarse_candidates: 10,
            max_fine_candidates: 6,
            estimated_model_bytes: 0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AutotuneReport {
    pub hw_fp: String,
    pub engine_rev: String,
    pub model_arch: String,
    pub quant_format: String,
    pub objective: AutotuneObjective,
    pub ref_token_hash: String,
    pub winner: AutotuneEntry,
    pub total_evaluated: usize,
    pub verified_count: usize,
    pub rejected_count: usize,
    pub pareto_frontier_ids: Vec<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub persisted_path: Option<PathBuf>,
    pub outcomes: Vec<CandidateOutcome>,
}

pub trait AutotuneEvaluator {
    fn evaluate(&mut self, candidate: &AutotuneCandidate) -> Result<AutotuneEvalResult>;
}

pub fn compute_token_hash(tokens: &[u32]) -> String {
    let mut h = Sha256::new();
    h.update(b"hanzo-autotune-tokens-v1\0");
    h.update(
        u64::try_from(tokens.len())
            .unwrap_or(u64::MAX)
            .to_le_bytes(),
    );
    for &tok in tokens {
        h.update(tok.to_le_bytes());
    }
    hex::encode(h.finalize())
}

pub fn compute_text_parity_hash(text: &str) -> String {
    let mut h = Sha256::new();
    h.update(b"hanzo-autotune-text-v1\0");
    h.update(u64::try_from(text.len()).unwrap_or(u64::MAX).to_le_bytes());
    h.update(text.as_bytes());
    hex::encode(h.finalize())
}

/// Compute disaggregated prefill break-even prompt threshold (tokens), auto-disabling (`None`)
/// when link bandwidth is absent or below break-even.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn compute_disagg_prompt_threshold(
    nic_link_gbps: Option<f64>,
    local_pp_tok_s: f64,
    kv_cache_dtype: KvCacheDtype,
) -> Option<usize> {
    let link = nic_link_gbps?;
    if !link.is_finite() || link <= 0.0 || !local_pp_tok_s.is_finite() || local_pp_tok_s <= 0.0 {
        return None;
    }
    let policy = DisaggBreakEvenPolicy {
        local_prefill_toks_per_sec: local_pp_tok_s,
        ..DisaggBreakEvenPolicy::default()
    };
    let wl = DisaggWorkloadProfile::default();
    let kv_bytes = ((wl.kv_bytes_per_tok as f64) * kv_cache_dtype.bytes_scale()).round() as u64;
    let threshold = policy.break_even_prompt_tokens(
        link,
        wl.fixed_recurrent_bytes,
        kv_bytes.max(1),
        wl.prefill_speedup_ratio,
    )?;
    (threshold <= 262_144)
        .then(|| usize::try_from(threshold).ok())
        .flatten()
}

pub struct AutotuneSearch;

impl AutotuneSearch {
    pub fn run<E: AutotuneEvaluator>(
        discovery: &HwDiscovery,
        config: &AutotuneConfig,
        evaluator: &mut E,
    ) -> Result<AutotuneReport> {
        let mut next_id = 0usize;
        let mut seen = HashSet::new();
        let mut outcomes = Vec::new();

        // 0. Deterministic greedy reference pass (conservative eager baseline).
        let ref_settings = build_reference_settings(discovery, config.estimated_model_bytes);
        seen.insert(ref_settings.clone());
        let ref_cand = AutotuneCandidate {
            id: next_id,
            stage: SearchStage::Reference,
            settings: ref_settings,
        };
        next_id += 1;

        let ref_eval = evaluator.evaluate(&ref_cand)?;
        if !ref_eval.graph_safety_ok {
            bail!(
                "reference baseline failed graph safety: {}",
                ref_eval
                    .graph_safety_note
                    .unwrap_or_else(|| "unknown".into())
            );
        }
        let (ref_token_hash, token_count) = ref_eval
            .parity_digest()
            .ok_or_else(|| anyhow::anyhow!("reference pass produced zero greedy tokens"))?;
        let (ref_tg, ref_pp) = (
            sanitize_rate(ref_eval.tg_tok_s),
            sanitize_rate(ref_eval.pp_tok_s),
        );
        outcomes.push(CandidateOutcome {
            candidate: ref_cand,
            verdict: ParityVerdict::Verified {
                token_hash: ref_token_hash.clone(),
                token_count,
            },
            tg_tok_s: ref_tg,
            pp_tok_s: ref_pp,
            pareto_optimal: false,
        });

        // 1. Stage 1 — Coarse bracket sweep.
        for settings in build_coarse_candidates(
            discovery,
            &outcomes[0].candidate.settings,
            config.max_coarse_candidates,
        ) {
            if seen.insert(settings.clone()) {
                let cand = AutotuneCandidate {
                    id: next_id,
                    stage: SearchStage::Coarse,
                    settings,
                };
                next_id += 1;
                outcomes.push(evaluate_with_parity_gate(cand, &ref_token_hash, evaluator));
            }
        }

        // 2. Stage 2 — Fine polish around the Stage-1 verified winner.
        let s1_best = select_best_index(&outcomes, config.objective, ref_tg, ref_pp);
        let seed = outcomes[s1_best].candidate.settings.clone();
        for settings in build_fine_neighbors(discovery, &seed, config.max_fine_candidates) {
            if seen.insert(settings.clone()) {
                let cand = AutotuneCandidate {
                    id: next_id,
                    stage: SearchStage::Fine,
                    settings,
                };
                next_id += 1;
                outcomes.push(evaluate_with_parity_gate(cand, &ref_token_hash, evaluator));
            }
        }

        // 3. Pareto frontier & objective winner among parity-verified candidates only.
        let pareto_frontier_ids = mark_pareto_frontier(&mut outcomes);
        let winner_idx = select_best_index(&outcomes, config.objective, ref_tg, ref_pp);
        let win = &outcomes[winner_idx];
        if !win.verdict.is_verified() {
            bail!("internal invariant violated: unverified winner selected");
        }

        let mut winning_settings = win.candidate.settings.clone();
        winning_settings.disagg_prompt_threshold_tokens = compute_disagg_prompt_threshold(
            discovery.probe.nic_link_gbps,
            win.pp_tok_s,
            winning_settings.kv_cache_dtype,
        );

        let winner = AutotuneEntry {
            model_arch: config.model_arch.clone(),
            quant_format: config.quant_format.clone(),
            objective: config.objective.to_string(),
            settings: winning_settings,
            parity_verified: true,
            parity_token_hash: ref_token_hash.clone(),
            measured_tg_tok_s: win.tg_tok_s,
            measured_pp_tok_s: win.pp_tok_s,
            updated_unix_secs: now_unix_secs(),
        };

        let persisted_path = if config.persist {
            let mut profile = load_cached_profile(
                &config.cache_dir,
                &discovery.hw_fp,
                &discovery.identity.engine_rev,
            )?
            .unwrap_or_else(|| {
                AutotuneProfile::new(
                    discovery.hw_fp.clone(),
                    discovery.identity.clone(),
                    discovery.probe.clone(),
                )
            });
            profile.probe = discovery.probe.clone();
            profile.upsert_entry(winner.clone());
            Some(save_cached_profile(&config.cache_dir, &profile)?)
        } else {
            None
        };

        let verified_count = outcomes.iter().filter(|o| o.verdict.is_verified()).count();
        Ok(AutotuneReport {
            hw_fp: discovery.hw_fp.clone(),
            engine_rev: discovery.identity.engine_rev.clone(),
            model_arch: config.model_arch.clone(),
            quant_format: config.quant_format.clone(),
            objective: config.objective,
            ref_token_hash,
            winner,
            total_evaluated: outcomes.len(),
            verified_count,
            rejected_count: outcomes.len().saturating_sub(verified_count),
            pareto_frontier_ids,
            persisted_path,
            outcomes,
        })
    }
}

fn evaluate_with_parity_gate<E: AutotuneEvaluator>(
    candidate: AutotuneCandidate,
    ref_hash: &str,
    evaluator: &mut E,
) -> CandidateOutcome {
    let eval = match evaluator.evaluate(&candidate) {
        Ok(e) => e,
        Err(err) => {
            return CandidateOutcome {
                candidate,
                verdict: ParityVerdict::ExecutionError {
                    message: err.to_string(),
                },
                tg_tok_s: 0.0,
                pp_tok_s: 0.0,
                pareto_optimal: false,
            };
        }
    };
    let (tg_tok_s, pp_tok_s) = (sanitize_rate(eval.tg_tok_s), sanitize_rate(eval.pp_tok_s));
    let verdict = if !eval.graph_safety_ok {
        ParityVerdict::GraphSafetyViolation {
            reason: eval
                .graph_safety_note
                .unwrap_or_else(|| "graph safety validation failed".into()),
        }
    } else if let Some((actual, token_count)) = eval.parity_digest() {
        if actual == ref_hash {
            ParityVerdict::Verified {
                token_hash: actual,
                token_count,
            }
        } else {
            ParityVerdict::TokenHashMismatch {
                expected: ref_hash.to_string(),
                actual,
            }
        }
    } else {
        ParityVerdict::ExecutionError {
            message: "candidate produced empty greedy output".into(),
        }
    };
    CandidateOutcome {
        candidate,
        verdict,
        tg_tok_s,
        pp_tok_s,
        pareto_optimal: false,
    }
}

fn sanitize_rate(v: f64) -> f64 {
    if v.is_finite() && v > 0.0 {
        (v * 100.0).round() / 100.0
    } else {
        0.0
    }
}

fn build_reference_settings(discovery: &HwDiscovery, est_model_bytes: u64) -> AutotuneSettings {
    let safe_pa_context_len = if est_model_bytes > 0 {
        compute_safe_pa_context_len(
            discovery.identity.unified_memory,
            discovery.identity.vram_bytes,
            discovery.probe.available_ram_bytes,
            est_model_bytes,
            262_144,
        )
    } else {
        discovery.brackets.safe_pa_context_len
    };
    AutotuneSettings {
        graph_mode: GraphMode::Eager,
        graph_max_compute_per_buffer: 64,
        kv_cache_dtype: KvCacheDtype::Bf16,
        paged_block_size: 32,
        prefill_chunk_size: 512,
        moe_stacked_threshold: 4,
        speculative_draft_k: 0,
        disagg_prompt_threshold_tokens: discovery.brackets.recommended_disagg_threshold_tokens,
        safe_pa_context_len,
    }
}

fn build_coarse_candidates(
    discovery: &HwDiscovery,
    base: &AutotuneSettings,
    max_candidates: usize,
) -> Vec<AutotuneSettings> {
    let b = &discovery.brackets;
    let graph = b.graph_modes.first().copied().unwrap_or(GraphMode::Eager);
    let blk0 = b.paged_block_sizes.first().copied().unwrap_or(32);
    let kv0 = b
        .kv_cache_dtypes
        .first()
        .copied()
        .unwrap_or(KvCacheDtype::Bf16);
    let mid_cb = b
        .graph_max_compute_per_buffer
        .get(b.graph_max_compute_per_buffer.len() / 2)
        .copied()
        .unwrap_or(100);
    let mut out = Vec::new();
    let mut push_mod = |f: &dyn Fn(&mut AutotuneSettings)| {
        let mut s = base.clone();
        s.graph_mode = graph;
        s.graph_max_compute_per_buffer = mid_cb;
        s.paged_block_size = blk0;
        s.kv_cache_dtype = kv0;
        f(&mut s);
        out.push(s);
    };
    for &cb in &b.graph_max_compute_per_buffer {
        push_mod(&|s| s.graph_max_compute_per_buffer = cb);
    }
    for &chunk in &b.prefill_chunk_sizes {
        push_mod(&|s| s.prefill_chunk_size = chunk);
    }
    for &kv in &b.kv_cache_dtypes {
        push_mod(&|s| s.kv_cache_dtype = kv);
    }
    for &blk in &b.paged_block_sizes {
        push_mod(&|s| s.paged_block_size = blk);
    }
    for &moe in &b.moe_stacked_thresholds {
        push_mod(&|s| s.moe_stacked_threshold = moe);
    }
    for &k in &b.speculative_draft_k {
        push_mod(&|s| s.speculative_draft_k = k);
    }
    out.truncate(max_candidates.max(1));
    out
}

fn build_fine_neighbors(
    discovery: &HwDiscovery,
    seed: &AutotuneSettings,
    max_candidates: usize,
) -> Vec<AutotuneSettings> {
    let b = &discovery.brackets;
    let mut out = Vec::new();
    let neighbors = |list: &[usize], cur: usize| -> Vec<usize> {
        list.iter()
            .position(|&x| x == cur)
            .map(|i| {
                [i.saturating_sub(1), i + 1]
                    .into_iter()
                    .filter_map(|j| list.get(j).copied())
                    .filter(|&v| v != cur)
                    .collect()
            })
            .unwrap_or_default()
    };
    for cb in neighbors(
        &b.graph_max_compute_per_buffer,
        seed.graph_max_compute_per_buffer,
    ) {
        let mut s = seed.clone();
        s.graph_max_compute_per_buffer = cb;
        out.push(s);
    }
    for chunk in neighbors(&b.prefill_chunk_sizes, seed.prefill_chunk_size) {
        let mut s = seed.clone();
        s.prefill_chunk_size = chunk;
        out.push(s);
    }
    for &blk in &b.paged_block_sizes {
        if blk != seed.paged_block_size {
            let mut s = seed.clone();
            s.paged_block_size = blk;
            out.push(s);
        }
    }
    for k in neighbors(&b.speculative_draft_k, seed.speculative_draft_k) {
        let mut s = seed.clone();
        s.speculative_draft_k = k;
        out.push(s);
    }
    out.truncate(max_candidates);
    out
}

fn mark_pareto_frontier(outcomes: &mut [CandidateOutcome]) -> Vec<usize> {
    let verified: Vec<usize> = outcomes
        .iter()
        .enumerate()
        .filter_map(|(i, o)| o.verdict.is_verified().then_some(i))
        .collect();
    let mut frontier = Vec::new();
    for &i in &verified {
        let (tg_i, pp_i) = (outcomes[i].tg_tok_s, outcomes[i].pp_tok_s);
        let dominated = verified.iter().any(|&j| {
            i != j
                && outcomes[j].tg_tok_s >= tg_i
                && outcomes[j].pp_tok_s >= pp_i
                && (outcomes[j].tg_tok_s > tg_i || outcomes[j].pp_tok_s > pp_i)
        });
        if !dominated {
            outcomes[i].pareto_optimal = true;
            frontier.push(outcomes[i].candidate.id);
        }
    }
    frontier
}

fn select_best_index(
    outcomes: &[CandidateOutcome],
    objective: AutotuneObjective,
    ref_tg: f64,
    ref_pp: f64,
) -> usize {
    let score = |o: &CandidateOutcome| match objective {
        AutotuneObjective::Decode => o.tg_tok_s + o.pp_tok_s * 1e-6,
        AutotuneObjective::Prefill => o.pp_tok_s + o.tg_tok_s * 1e-6,
        AutotuneObjective::Balanced => {
            ((o.tg_tok_s / ref_tg.max(1e-6)) * (o.pp_tok_s / ref_pp.max(1e-6))).sqrt()
        }
    };
    outcomes
        .iter()
        .enumerate()
        .filter(|(_, o)| o.verdict.is_verified())
        .max_by(|(_, a), (_, b)| score(a).total_cmp(&score(b)))
        .map_or(0, |(idx, _)| idx)
}

/// Zero-weight analytical evaluator for `--dry-run`.
pub struct DryRunEvaluator {
    backend: BackendKind,
    mem_bw_gbps: f64,
    cb_overhead_us: f64,
}

impl DryRunEvaluator {
    pub fn from_discovery(discovery: &HwDiscovery) -> Self {
        Self {
            backend: discovery.identity.backend,
            mem_bw_gbps: discovery.probe.mem_bandwidth_gbps.max(10.0),
            cb_overhead_us: discovery.probe.cb_submit_overhead_us.max(1.0),
        }
    }
}

impl AutotuneEvaluator for DryRunEvaluator {
    fn evaluate(&mut self, candidate: &AutotuneCandidate) -> Result<AutotuneEvalResult> {
        let s = &candidate.settings;
        let graph_gain = if s.graph_mode.is_native_graph() {
            match self.backend {
                BackendKind::Metal => match s.graph_max_compute_per_buffer {
                    32 => 1.08,
                    64 => 1.15,
                    100 => 1.19,
                    200 => 1.17,
                    _ => 1.04,
                },
                BackendKind::Cpu => 1.0,
                _ => 1.24,
            }
        } else {
            1.0
        };
        let kv_gain = match s.kv_cache_dtype {
            KvCacheDtype::Bf16 => 1.0,
            KvCacheDtype::Fp8 => 1.08,
            KvCacheDtype::Q8_0 => 1.05,
        };
        let chunk_gain = match s.prefill_chunk_size {
            256 => 0.94,
            512 => 1.0,
            1024 => 1.09,
            _ => 1.14,
        };
        let base_tg = (self.mem_bw_gbps * 0.25) / (1.0 + self.cb_overhead_us / 1000.0);
        let base_pp = self.mem_bw_gbps * 3.0;
        Ok(AutotuneEvalResult {
            tg_tok_s: base_tg * graph_gain * kv_gain,
            pp_tok_s: base_pp * chunk_gain,
            greedy_tokens: vec![128000, 9906, 11, 1917, 0, 42, 73, 314],
            greedy_text: None,
            graph_safety_ok: true,
            graph_safety_note: None,
        })
    }
}
