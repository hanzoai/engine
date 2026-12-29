//! Pure-CPU statistical comparator and acceptance-gate rescorer for Zen 7 qualification
//! receipts (`v2`, `v3`, and `v4`).
//!
//! Compares one or more `--candidate` receipts against a `--baseline` receipt using exact paired
//! statistical methods from [`hanzo_engine::bench_stats`]:
//! - Exact 95% Wilson CIs on every accuracy section (reasoning, controls, PR #247 gate, identity,
//!   tool calling, strict raw-JSON structured output).
//! - Exact two-sided McNemar binomial p-values + deterministic paired bootstrap 95% CIs on paired
//!   accuracy deltas (`candidate - baseline`) aligned by task/case `id`.
//! - Paired Student's t-test and 95% CI on per-passage NLL deltas (`candidate - baseline`).
//! - TTFT & decode throughput speed ratios with explicit host-contention validity status.
//! - Fail-closed rescoring of `v2`/`v3`/`v4` receipts (including strict `raw_strict_json` rescoring
//!   where recorded, explicit `missing` labeling for omitted measurements, and per-candidate
//!   `Passed` / `Failed` / `InvalidMeasurement` acceptance verdicts).
//!
//! Usage:
//! ```bash
//! cargo run -p hanzo-engine --example zen7_compare_receipts -- \
//!   --baseline /path/to/base.json \
//!   --candidate /path/to/cand1.json \
//!   --candidate /path/to/cand2.json \
//!   --out-json /tmp/comparison.json
//! ```

#[path = "zen7_compare_receipts/evidence.rs"]
mod evidence;
#[path = "zen7_compare_receipts/panel.rs"]
mod panel;
#[path = "zen7_compare_receipts/report.rs"]
mod report;
use panel::Regime;

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::Parser;
use hanzo_engine::bench_stats::{
    evaluate_qualification_decision, paired_nll_t_test, paired_proportion_diff_ci_95, wilson_ci_95,
    BuildProvenance, ConfidenceInterval, HostContentionSummary, LatencyDistribution,
    PairedNllTTest, PairedProportionDiff, PerformanceMeasurementStatus,
    ProgrammableMemoryGateInput, QualificationDecision, QualificationInputs, QualificationOutcome,
    QualificationThresholds,
};
use serde::{Deserialize, Serialize};

#[derive(Parser, Debug)]
#[command(name = "zen7_compare_receipts")]
struct Args {
    /// Baseline qualification receipt JSON (`zen7-mini-loop-qualify/v2`, `v3`, or `v4`).
    #[arg(long)]
    baseline: PathBuf,

    /// One or more candidate qualification receipt JSON files to compare against `--baseline`.
    #[arg(long, required = true)]
    candidate: Vec<PathBuf>,

    /// Number of deterministic paired bootstrap replicates for 95% accuracy-delta CIs.
    #[arg(long, default_value_t = 10_000)]
    n_boot: usize,

    /// Deterministic PRNG seed for paired bootstrap resampling.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Loop pass number to select when reading a `loop-equal-compute` receipt (defaults to pass 1).
    #[arg(long, default_value_t = 1)]
    pass: usize,

    /// Reasoning regime to select for `loop-equal-compute` receipts (`fixed`, `layer-matched`, `wall-clock`).
    #[arg(long, value_enum, default_value = "layer-matched")]
    regime: Regime,

    /// Optional minimum deterministic reasoning accuracy in `[0.0, 1.0]` for acceptance verdicts.
    #[arg(long)]
    min_reasoning_acc: Option<f64>,

    /// Optional minimum external controls overall accuracy in `[0.0, 1.0]` for acceptance verdicts.
    #[arg(long)]
    min_controls_acc: Option<f64>,

    /// Optional minimum PR #247 neutrality/factuality gate accuracy in `[0.0, 1.0]` for acceptance verdicts.
    #[arg(long)]
    min_gate_acc: Option<f64>,

    /// Optional output path to write the full structured JSON statistical comparison.
    #[arg(long)]
    out_json: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, Default)]
struct RescorePolicy {
    min_reasoning_acc: Option<f64>,
    min_controls_acc: Option<f64>,
    min_gate_acc: Option<f64>,
}

// --- Deserialization schema compatible with v2, v3, and v4 receipts ---

#[derive(Debug, Deserialize)]
struct ReceiptFile {
    schema_version: String,
    mode: Option<String>,
    provenance: ProvenanceView,
    #[serde(default)]
    host_contention: Option<HostContentionSummary>,
    #[serde(default)]
    qualification_decision: Option<QualificationDecision>,
    #[serde(default)]
    mini: Option<MiniReportView>,
    #[serde(default)]
    loop_equal_compute: Option<LoopEqualComputeView>,
}

#[derive(Debug, Deserialize)]
struct ProvenanceView {
    model: ModelFootprintView,
    #[serde(default)]
    total_disk_bytes: u64,
    #[serde(default)]
    git_commit_sha: Option<String>,
    #[serde(default)]
    build_provenance: Option<BuildProvenance>,
    #[serde(default)]
    runtime_cwd_git_mismatch: bool,
    #[serde(default)]
    runtime_cwd_git_warning: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ModelFootprintView {
    path: String,
    file_gib: f64,
}

#[derive(Debug, Deserialize)]
struct LatencyView {
    ttft_ms: f64,
    decode_ms_per_tok: f64,
    decode_tok_per_sec: f64,
    #[serde(default)]
    decode_ms_per_tok_dist: Option<LatencyDistribution>,
    #[serde(default)]
    contention_detected: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct PassagePplView {
    id: String,
    domain: Option<String>,
    prompt_tokens: Option<usize>,
    scored_tokens: Option<usize>,
    mean_nll: f64,
}

#[derive(Debug, Deserialize)]
struct PplSuiteView {
    passages_count: Option<usize>,
    total_scored_tokens: Option<usize>,
    mean_nll: f64,
    perplexity: f64,
    passages: Vec<PassagePplView>,
}

#[derive(Debug, Deserialize)]
struct ReasoningTaskView {
    category: Option<String>,
    expected: Option<String>,
    id: String,
    passed: bool,
}

#[derive(Debug, Deserialize)]
struct ReasoningSuiteView {
    #[serde(flatten)]
    budget: evidence::Budget,
    total: usize,
    passed: usize,
    #[serde(default)]
    contention_tainted: bool,
    tasks: Vec<ReasoningTaskView>,
}

#[derive(Debug, Deserialize)]
struct SimpleCaseView {
    expected_tool: Option<String>,
    id: String,
    passed: bool,
}

#[derive(Debug, Deserialize)]
struct SimpleSuiteView {
    total: usize,
    passed: usize,
    cases: Vec<SimpleCaseView>,
}

#[derive(Debug, Deserialize)]
struct StructuredOutputCaseView {
    id: String,
    #[serde(default)]
    raw_strict_json: Option<bool>,
    #[serde(default)]
    json_valid: Option<bool>,
    #[serde(default)]
    schema_ok: Option<bool>,
    passed: bool,
}

#[derive(Debug, Deserialize)]
struct StructuredOutputSuiteView {
    total: usize,
    #[serde(default)]
    raw_strict_json_count: Option<usize>,
    passed: usize,
    cases: Vec<StructuredOutputCaseView>,
}

#[derive(Debug, Deserialize)]
struct ProgrammableMemoryView {
    passed: bool,
    unauthorized_scope_vs_base_max_logit_diff: f32,
    rollback_vs_base_max_logit_diff: f32,
}

#[derive(Debug, Deserialize)]
struct ControlCaseView {
    tokens_generated: Option<usize>,
    id: String,
    kind: String,
    passed: bool,
}

#[derive(Debug, Deserialize)]
struct ControlScoreView {
    definitions_sha256: Option<String>,
    max_new_tokens: Option<usize>,
    total: usize,
    passed: usize,
    gate_total: usize,
    gate_passed: usize,
    cases: Vec<ControlCaseView>,
}

#[derive(Debug, Deserialize)]
struct MiniReportView {
    num_loops: usize,
    latency: LatencyView,
    perplexity: PplSuiteView,
    reasoning: ReasoningSuiteView,
    identity: SimpleSuiteView,
    tool_calling: SimpleSuiteView,
    structured_output: StructuredOutputSuiteView,
    #[serde(default)]
    programmable_memory: Option<ProgrammableMemoryView>,
    #[serde(default)]
    controls: Option<ControlScoreView>,
}

#[derive(Debug, Deserialize)]
struct LoopPassView {
    raw_layer_execs_per_token: Option<usize>,
    num_loops: usize,
    latency: LatencyView,
    perplexity: PplSuiteView,
    fixed_budget_reasoning: ReasoningSuiteView,
    layer_matched_equal_compute_reasoning: ReasoningSuiteView,
    wall_clock_matched_reasoning: ReasoningSuiteView,
    #[serde(default)]
    controls: Option<ControlScoreView>,
}

#[derive(Debug, Deserialize)]
struct LoopEqualComputeView {
    max_loops: Option<usize>,
    fixed_token_budget: Option<usize>,
    layer_matched_budgets: Option<Vec<usize>>,
    layer_matched_max_layer_tokens: Option<Vec<u64>>,
    wall_clock_budget_ms: Option<f64>,
    #[serde(default)]
    wall_clock_matched_tainted: bool,
    #[serde(default)]
    loop_verified_active: Option<bool>,
    passes: Vec<LoopPassView>,
}

// --- Extracted normalized snapshot for comparison & strict rescoring ---

struct RescoredStructuredOutput {
    total: usize,
    recorded_passed: usize,
    strict_passed: usize,
    strict_verified: bool,
    cases: Vec<(String, bool)>,
}

struct NormalizedEval<'a> {
    recorded: Option<&'a QualificationDecision>,
    recorded_pass: Option<usize>,
    selected: Regime,
    label: String,
    path: String,
    schema_version: &'a str,
    mode: &'static str,
    model_file_gib: f64,
    total_disk_gib: f64,
    num_loops: usize,
    latency: &'a LatencyView,
    perplexity: &'a PplSuiteView,
    reasoning: &'a ReasoningSuiteView,
    identity: Option<&'a SimpleSuiteView>,
    tool_calling: Option<&'a SimpleSuiteView>,
    structured_output: Option<RescoredStructuredOutput>,
    programmable_memory: Option<ProgrammableMemoryGateInput>,
    loop_verified_active: Option<bool>,
    controls: Option<&'a ControlScoreView>,
    host_contention: Option<&'a HostContentionSummary>,
    provenance_warnings: Vec<String>,
    wall_clock_tainted: bool,
}

#[derive(Debug, Serialize)]
struct ReceiptBaselineSummary {
    recorded_outcome: Option<QualificationOutcome>,
    recorded_pass: Option<usize>,
    rescored_outcome: QualificationOutcome,
    reasoning_budget: evidence::Budget,
    #[serde(skip_serializing_if = "Option::is_none")]
    control_definitions_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    control_max_new_tokens: Option<usize>,
    label: String,
    path: String,
    schema_version: String,
    mode: String,
    model_file_gib: f64,
    total_disk_gib: f64,
    num_loops: usize,
    corpus_mean_nll: f64,
    corpus_perplexity: f64,
    reasoning_passed: usize,
    reasoning_total: usize,
    reasoning_ci_95: ConfidenceInterval,
    controls_ci_95: Option<ConfidenceInterval>,
    gate_ci_95: Option<ConfidenceInterval>,
    identity_ci_95: Option<ConfidenceInterval>,
    tool_calling_ci_95: Option<ConfidenceInterval>,
    structured_output_ci_95: Option<ConfidenceInterval>,
    structured_output_strict_rescored_from: Option<(usize, usize)>,
    ttft_ms: f64,
    decode_ms_per_tok: f64,
    decode_tok_per_sec: f64,
    decode_cv_pct: Option<f64>,
    contention_status: String,
    performance_status: PerformanceMeasurementStatus,
    contention_warnings: Vec<String>,
    acceptance_decision: QualificationDecision,
}

#[derive(Debug, Serialize)]
struct CandidateComparison {
    candidate: ReceiptBaselineSummary,
    reasoning_paired: PairedProportionDiff,
    controls_paired: Option<PairedProportionDiff>,
    gate_paired: Option<PairedProportionDiff>,
    identity_paired: Option<PairedProportionDiff>,
    tool_calling_paired: Option<PairedProportionDiff>,
    structured_output_paired: Option<PairedProportionDiff>,
    #[serde(serialize_with = "evidence::serialize_nll")]
    passage_nll_paired: PairedNllTTest,
    corpus_nll_delta: f64,
    corpus_ppl_delta: f64,
    ttft_speed_ratio: Option<f64>,
    decode_speed_ratio: Option<f64>,
    contention_warnings: Vec<String>,
}

#[derive(Debug, Serialize)]
struct ComparisonReport {
    n_boot: usize,
    seed: u64,
    baseline: ReceiptBaselineSummary,
    comparisons: Vec<CandidateComparison>,
}

fn load_receipt(path: &Path) -> Result<ReceiptFile> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read receipt {}", path.display()))?;
    serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse receipt JSON {}", path.display()))
}

fn short_model_label(model_path: &str, receipt_path: &Path) -> String {
    let fname = Path::new(model_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty());
    if let Some(stem) = fname {
        stem.to_string()
    } else {
        receipt_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("receipt")
            .to_string()
    }
}

fn rescore_structured_output(so: &StructuredOutputSuiteView) -> RescoredStructuredOutput {
    if !so.cases.is_empty() {
        let mut strict_verified = true;
        let mut strict_passed = 0usize;
        let mut cases = Vec::with_capacity(so.cases.len());
        for c in &so.cases {
            let case_strict_ok = match (c.raw_strict_json, c.json_valid, c.schema_ok) {
                (Some(raw), Some(valid), Some(schema)) => c.passed && raw && valid && schema,
                (Some(raw), _, _) => raw && c.passed,
                (None, _, _) => {
                    strict_verified = false;
                    false
                }
            };
            if case_strict_ok {
                strict_passed += 1;
            }
            cases.push((c.id.clone(), case_strict_ok));
        }
        RescoredStructuredOutput {
            total: so.total.max(so.cases.len()),
            recorded_passed: so.passed,
            strict_passed,
            strict_verified,
            cases,
        }
    } else if let Some(raw_cnt) = so.raw_strict_json_count {
        // Without per-case records, strict pass can only be certified if all cases were raw_strict.
        let strict_verified = raw_cnt == so.total;
        let strict_passed = so.passed.min(raw_cnt);
        RescoredStructuredOutput {
            total: so.total,
            recorded_passed: so.passed,
            strict_passed,
            strict_verified,
            cases: Vec::new(),
        }
    } else {
        RescoredStructuredOutput {
            total: so.total,
            recorded_passed: so.passed,
            strict_passed: 0,
            strict_verified: false,
            cases: Vec::new(),
        }
    }
}

fn collect_provenance_warnings(label: &str, prov: &ProvenanceView) -> Vec<String> {
    let mut warnings = Vec::new();
    if prov.build_provenance.is_none() {
        warnings.push(format!(
            "{label}: receipt lacks compile-time build_provenance (legacy git_commit_sha={})",
            prov.git_commit_sha.as_deref().unwrap_or("missing")
        ));
    }
    if prov.runtime_cwd_git_mismatch {
        warnings.push(format!(
            "{label}: {}",
            prov.runtime_cwd_git_warning
                .as_deref()
                .unwrap_or("runtime CWD git SHA differed from compiled executable git SHA")
        ));
    }
    warnings
}

fn normalize_receipt<'a>(
    r: &'a ReceiptFile,
    path: &Path,
    pass: usize,
    regime: Regime,
) -> Result<NormalizedEval<'a>> {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let label = short_model_label(&r.provenance.model.path, path);
    let total_disk_gib = if r.provenance.total_disk_bytes > 0 {
        r.provenance.total_disk_bytes as f64 / GIB
    } else {
        r.provenance.model.file_gib
    };
    let provenance_warnings = collect_provenance_warnings(&label, &r.provenance);

    if r.mini.is_some() && r.loop_equal_compute.is_some() {
        bail!("ambiguous receipt contains both mini and loop sections");
    }
    if let Some(ref mini) = r.mini {
        let wall_clock_tainted = mini.reasoning.contention_tainted
            || r.host_contention
                .as_ref()
                .is_some_and(|h| h.wall_clock_matched_tainted);
        panel::validate(&mini.reasoning, mini.controls.as_ref())?;
        for (section, cases) in [
            ("identity", &mini.identity),
            ("tool calling", &mini.tool_calling),
        ] {
            panel::counts(
                cases.total,
                cases.passed,
                cases.cases.iter().map(|c| c.passed),
            )
            .context(section)?;
        }
        let so = &mini.structured_output;
        if !so.cases.is_empty() {
            panel::counts(so.total, so.passed, so.cases.iter().map(|c| c.passed))
                .context("structured output")?;
        }
        let rescored_so = rescore_structured_output(so);
        let pm = mini
            .programmable_memory
            .as_ref()
            .map(|m| ProgrammableMemoryGateInput {
                passed: m.passed,
                unauthorized_scope_vs_base_max_logit_diff: m
                    .unauthorized_scope_vs_base_max_logit_diff,
                rollback_vs_base_max_logit_diff: m.rollback_vs_base_max_logit_diff,
            });
        return evidence::checked(
            r,
            NormalizedEval {
                recorded: r.qualification_decision.as_ref(),
                recorded_pass: r.qualification_decision.as_ref().map(|_| mini.num_loops),
                selected: Regime::Fixed,
                label,
                path: path.display().to_string(),
                schema_version: &r.schema_version,
                mode: "mini",
                model_file_gib: r.provenance.model.file_gib,
                total_disk_gib,
                num_loops: mini.num_loops,
                latency: &mini.latency,
                perplexity: &mini.perplexity,
                reasoning: &mini.reasoning,
                identity: Some(&mini.identity),
                tool_calling: Some(&mini.tool_calling),
                structured_output: Some(rescored_so),
                programmable_memory: pm,
                loop_verified_active: None,
                controls: mini.controls.as_ref(),
                host_contention: r.host_contention.as_ref(),
                provenance_warnings,
                wall_clock_tainted,
            },
        );
    }

    if let Some(ref lec) = r.loop_equal_compute {
        let p = panel::exact_pass(lec.passes.iter().map(|p| (p.num_loops, p)), pass)?;
        let reasoning = match regime {
            Regime::Fixed => &p.fixed_budget_reasoning,
            Regime::WallClock => &p.wall_clock_matched_reasoning,
            Regime::LayerMatched => &p.layer_matched_equal_compute_reasoning,
        };
        panel::validate(reasoning, p.controls.as_ref())?;
        let wall_clock_tainted = lec.wall_clock_matched_tainted
            || reasoning.contention_tainted
            || r.host_contention
                .as_ref()
                .is_some_and(|h| h.wall_clock_matched_tainted);
        return evidence::checked(
            r,
            NormalizedEval {
                recorded: r.qualification_decision.as_ref(),
                recorded_pass: r
                    .qualification_decision
                    .as_ref()
                    .and_then(|_| lec.passes.last().map(|p| p.num_loops)),
                selected: regime,
                label: format!("{label} (L{})", p.num_loops),
                path: path.display().to_string(),
                schema_version: &r.schema_version,
                mode: "loop-equal-compute",
                model_file_gib: r.provenance.model.file_gib,
                total_disk_gib,
                num_loops: p.num_loops,
                latency: &p.latency,
                perplexity: &p.perplexity,
                reasoning,
                identity: None,
                tool_calling: None,
                structured_output: None,
                programmable_memory: None,
                loop_verified_active: lec.loop_verified_active,
                controls: p.controls.as_ref(),
                host_contention: r.host_contention.as_ref(),
                provenance_warnings,
                wall_clock_tainted,
            },
        );
    }

    bail!(
        "receipt {} has neither `mini` nor `loop_equal_compute` section",
        path.display()
    );
}

fn contention_diagnostics(
    ev: &NormalizedEval<'_>,
) -> (String, PerformanceMeasurementStatus, Vec<String>) {
    let mut warnings = ev.provenance_warnings.clone();
    if ev.latency.contention_detected == Some(true) {
        let reason = format!(
            "{} flagged host contention during latency measurement",
            ev.label
        );
        warnings.push(reason.clone());
        return (
            "INVALID (latency contention)".to_string(),
            PerformanceMeasurementStatus::InvalidMeasurement {
                reasons: vec![reason],
            },
            warnings,
        );
    }
    if let Some(hc) = ev.host_contention {
        let perf_status = hc.evaluate_performance_status();
        match &perf_status {
            PerformanceMeasurementStatus::InvalidMeasurement { reasons } => {
                let status = format!(
                    "INVALID (peak_load1={}, min_mem={}GiB)",
                    hc.peak_load1
                        .map_or_else(|| "missing".to_string(), |v| format!("{v:.1}")),
                    hc.min_mem_available_gib
                        .map_or_else(|| "missing".to_string(), |v| format!("{v:.1}")),
                );
                warnings.extend(reasons.iter().cloned());
                if ev.wall_clock_tainted {
                    warnings
                        .push("Host contention affected the time-limited evaluation.".to_string());
                }
                return (status, perf_status, warnings);
            }
            PerformanceMeasurementStatus::Valid => {
                return ("CLEAN".to_string(), perf_status, warnings);
            }
            PerformanceMeasurementStatus::Unmonitored => {
                warnings.push(format!(
                    "{}: host_contention has no stage snapshots (unmonitored)",
                    ev.label
                ));
                return ("missing (unmonitored)".to_string(), perf_status, warnings);
            }
        }
    }

    warnings.push(format!(
        "{} has no host telemetry in {}. Speed comparisons are unavailable.",
        ev.label, ev.schema_version
    ));
    (
        format!("missing ({})", ev.schema_version),
        PerformanceMeasurementStatus::Unmonitored,
        warnings,
    )
}

fn rescore_decision(
    ev: &NormalizedEval<'_>,
    perf_status: PerformanceMeasurementStatus,
    policy: RescorePolicy,
) -> QualificationDecision {
    let policy = evidence::preserve_minima(policy, ev.recorded);
    let thresholds = if ev.mode == "mini" {
        QualificationThresholds::mini_defaults(
            policy.min_reasoning_acc,
            policy.min_controls_acc,
            policy.min_gate_acc,
            true,
        )
    } else {
        QualificationThresholds::loop_equal_compute_defaults(
            policy.min_reasoning_acc,
            policy.min_controls_acc,
            policy.min_gate_acc,
            true,
        )
    };
    let inputs = QualificationInputs {
        identity: ev.identity.map(|s| (s.passed, s.total)),
        tool_calling: ev.tool_calling.map(|s| (s.passed, s.total)),
        structured_output: ev
            .structured_output
            .as_ref()
            .map(|s| (s.strict_passed, s.total)),
        structured_output_strict_verified: ev
            .structured_output
            .as_ref()
            .is_some_and(|s| s.strict_verified),
        programmable_memory: ev.programmable_memory,
        loop_verified_active: ev.loop_verified_active,
        reasoning: Some((ev.reasoning.passed, ev.reasoning.total)),
        controls: ev.controls.map(|c| (c.passed, c.total)),
        gate: ev.controls.map(|c| (c.gate_passed, c.gate_total)),
        performance_status: perf_status,
    };
    evaluate_qualification_decision(&inputs, thresholds)
}

fn summarize_eval(ev: &NormalizedEval<'_>, policy: RescorePolicy) -> ReceiptBaselineSummary {
    let (status, perf_status, mut warnings) = contention_diagnostics(ev);
    let rescored_from = ev.structured_output.as_ref().and_then(|s| {
        if s.strict_passed != s.recorded_passed {
            warnings.push(format!(
                "{}: structured_output rescored under strict raw_strict_json from {}/{} to {}/{}",
                ev.label, s.recorded_passed, s.total, s.strict_passed, s.total
            ));
            Some((s.recorded_passed, s.strict_passed))
        } else {
            None
        }
    });
    let mut acceptance_decision = rescore_decision(ev, perf_status.clone(), policy);
    let rescored_outcome = acceptance_decision.outcome;
    evidence::retain_failure(&mut acceptance_decision, ev.recorded);
    if ev.controls.is_some_and(|c| c.definitions_sha256.is_none()) {
        warnings.push("This receipt lacks control definitions and budget evidence. Paired control and gate statistics are unavailable.".to_string());
    }
    ReceiptBaselineSummary {
        recorded_outcome: ev.recorded.map(|d| d.outcome),
        recorded_pass: ev.recorded_pass,
        rescored_outcome,
        reasoning_budget: ev.reasoning.budget.clone(),
        control_definitions_sha256: ev.controls.and_then(|c| c.definitions_sha256.clone()),
        control_max_new_tokens: ev.controls.and_then(|c| c.max_new_tokens),
        label: ev.label.clone(),
        path: ev.path.clone(),
        schema_version: ev.schema_version.to_string(),
        mode: ev.mode.to_string(),
        model_file_gib: ev.model_file_gib,
        total_disk_gib: ev.total_disk_gib,
        num_loops: ev.num_loops,
        corpus_mean_nll: ev.perplexity.mean_nll,
        corpus_perplexity: ev.perplexity.perplexity,
        reasoning_passed: ev.reasoning.passed,
        reasoning_total: ev.reasoning.total,
        reasoning_ci_95: wilson_ci_95(ev.reasoning.passed, ev.reasoning.total),
        controls_ci_95: ev.controls.map(|c| wilson_ci_95(c.passed, c.total)),
        gate_ci_95: ev
            .controls
            .filter(|c| c.gate_total > 0)
            .map(|c| wilson_ci_95(c.gate_passed, c.gate_total)),
        identity_ci_95: ev.identity.map(|s| wilson_ci_95(s.passed, s.total)),
        tool_calling_ci_95: ev.tool_calling.map(|s| wilson_ci_95(s.passed, s.total)),
        structured_output_ci_95: ev
            .structured_output
            .as_ref()
            .map(|s| wilson_ci_95(s.strict_passed, s.total)),
        structured_output_strict_rescored_from: rescored_from,
        ttft_ms: ev.latency.ttft_ms,
        decode_ms_per_tok: ev.latency.decode_ms_per_tok,
        decode_tok_per_sec: ev.latency.decode_tok_per_sec,
        decode_cv_pct: ev.latency.decode_ms_per_tok_dist.as_ref().map(|d| d.cv_pct),
        contention_status: status,
        performance_status: perf_status,
        contention_warnings: warnings,
        acceptance_decision,
    }
}

fn compare_pair(
    base: &NormalizedEval<'_>,
    cand: &NormalizedEval<'_>,
    n_boot: usize,
    seed: u64,
    policy: RescorePolicy,
) -> Result<CandidateComparison> {
    if n_boot < 2 {
        bail!("paired confidence intervals require at least two bootstrap replicates");
    }
    evidence::compatible(base, cand)?;
    let (r_cand, r_base) = evidence::align(
        base.reasoning
            .tasks
            .iter()
            .map(|t| (t.id.as_str(), (&t.category, &t.expected), t.passed)),
        cand.reasoning
            .tasks
            .iter()
            .map(|t| (t.id.as_str(), (&t.category, &t.expected), t.passed)),
    )
    .context("reasoning")?;
    let reasoning_paired = paired_proportion_diff_ci_95(&r_cand, &r_base, n_boot, seed);

    let (controls_paired, gate_paired) = match (base.controls, cand.controls) {
        (Some(bc), Some(cc)) if evidence::same_controls(bc, cc)? => {
            let (c_cand, c_base) = evidence::align(
                bc.cases.iter().map(|c| (c.id.as_str(), &c.kind, c.passed)),
                cc.cases.iter().map(|c| (c.id.as_str(), &c.kind, c.passed)),
            )
            .context("controls")?;
            let gate = if bc.gate_total == 0 && cc.gate_total == 0 {
                None
            } else {
                let (g_cand, g_base) = panel::align(
                    bc.cases
                        .iter()
                        .filter(|c| panel::is_gate(c))
                        .map(|c| (c.id.as_str(), c.passed)),
                    cc.cases
                        .iter()
                        .filter(|c| panel::is_gate(c))
                        .map(|c| (c.id.as_str(), c.passed)),
                )
                .context("gate")?;
                Some(paired_proportion_diff_ci_95(&g_cand, &g_base, n_boot, seed))
            };
            (
                Some(paired_proportion_diff_ci_95(&c_cand, &c_base, n_boot, seed)),
                gate,
            )
        }
        _ => (None, None),
    };

    let pair_simple = |b: Option<&SimpleSuiteView>, c: Option<&SimpleSuiteView>| -> Result<_> {
        let (Some(bs), Some(cs)) = (b, c) else {
            return Ok(None);
        };
        let (cv, bv) = evidence::align(
            bs.cases
                .iter()
                .map(|x| (x.id.as_str(), &x.expected_tool, x.passed)),
            cs.cases
                .iter()
                .map(|x| (x.id.as_str(), &x.expected_tool, x.passed)),
        )?;
        Ok(Some(paired_proportion_diff_ci_95(&cv, &bv, n_boot, seed)))
    };
    let identity_paired = pair_simple(base.identity, cand.identity).context("identity")?;
    let tool_calling_paired =
        pair_simple(base.tool_calling, cand.tool_calling).context("tool calling")?;
    let structured_output_paired = match (&base.structured_output, &cand.structured_output) {
        (Some(bs), Some(cs)) if !bs.cases.is_empty() && !cs.cases.is_empty() => {
            let (cv, bv) = panel::align(
                bs.cases.iter().map(|(id, ok)| (id.as_str(), *ok)),
                cs.cases.iter().map(|(id, ok)| (id.as_str(), *ok)),
            )
            .context("structured output")?;
            Some(paired_proportion_diff_ci_95(&cv, &bv, n_boot, seed))
        }
        _ => None,
    };

    let (nll_cand, nll_base) = evidence::align(
        base.perplexity
            .passages
            .iter()
            .map(|p| (p.id.as_str(), (&p.domain, p.scored_tokens), p.mean_nll)),
        cand.perplexity
            .passages
            .iter()
            .map(|p| (p.id.as_str(), (&p.domain, p.scored_tokens), p.mean_nll)),
    )
    .context("passage NLL")?;
    if nll_base.len() < 2 {
        bail!("paired NLL t-test requires at least two passages");
    }
    let passage_nll_paired = paired_nll_t_test(&nll_cand, &nll_base);

    let corpus_nll_delta = cand.perplexity.mean_nll - base.perplexity.mean_nll;
    let corpus_ppl_delta = cand.perplexity.perplexity - base.perplexity.perplexity;

    evidence::finite_stats(&passage_nll_paired, corpus_nll_delta, corpus_ppl_delta)?;
    let cand_summary = summarize_eval(cand, policy);
    let (_, base_status, base_warns) = contention_diagnostics(base);
    let (ttft_speed_ratio, decode_speed_ratio) = if base_status.is_valid()
        && contention_diagnostics(cand).1.is_valid()
        && [base, cand]
            .iter()
            .all(|ev| ev.recorded.is_none_or(|d| d.performance_valid))
    {
        (
            evidence::ratio(base.latency.ttft_ms, cand.latency.ttft_ms),
            evidence::ratio(
                cand.latency.decode_tok_per_sec,
                base.latency.decode_tok_per_sec,
            ),
        )
    } else {
        (None, None)
    };
    let mut combined_warnings = base_warns;
    combined_warnings.extend(cand_summary.contention_warnings.iter().cloned());

    Ok(CandidateComparison {
        candidate: cand_summary,
        reasoning_paired,
        controls_paired,
        gate_paired,
        identity_paired,
        tool_calling_paired,
        structured_output_paired,
        passage_nll_paired,
        corpus_nll_delta,
        corpus_ppl_delta,
        ttft_speed_ratio,
        decode_speed_ratio,
        contention_warnings: combined_warnings,
    })
}

fn validate_optional_acc_threshold(flag: &str, val: Option<f64>) -> Result<()> {
    if let Some(v) = val {
        if !v.is_finite() || !(0.0..=1.0).contains(&v) {
            bail!("{flag} must be a finite number in [0.0, 1.0], got {v}");
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    validate_optional_acc_threshold("--min-reasoning-acc", args.min_reasoning_acc)?;
    validate_optional_acc_threshold("--min-controls-acc", args.min_controls_acc)?;
    validate_optional_acc_threshold("--min-gate-acc", args.min_gate_acc)?;

    let policy = RescorePolicy {
        min_reasoning_acc: args.min_reasoning_acc,
        min_controls_acc: args.min_controls_acc,
        min_gate_acc: args.min_gate_acc,
    };

    let base_raw = load_receipt(&args.baseline)?;
    let base_norm = normalize_receipt(&base_raw, &args.baseline, args.pass, args.regime)?;
    let baseline_summary = summarize_eval(&base_norm, policy);

    let mut cand_raws = Vec::with_capacity(args.candidate.len());
    for p in &args.candidate {
        cand_raws.push((p, load_receipt(p)?));
    }

    let mut comparisons = Vec::with_capacity(cand_raws.len());
    for (p, cr) in &cand_raws {
        let cand_norm = normalize_receipt(cr, p, args.pass, args.regime)?;
        comparisons.push(compare_pair(
            &base_norm,
            &cand_norm,
            args.n_boot,
            args.seed,
            policy,
        )?);
    }

    let report = ComparisonReport {
        n_boot: args.n_boot,
        seed: args.seed,
        baseline: baseline_summary,
        comparisons,
    };

    let md = report::render_markdown(&report);
    println!("{md}");

    if let Some(ref out_path) = args.out_json {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let json = serde_json::to_string_pretty(&report)?;
        std::fs::write(out_path, json)?;
        println!("[compare] Wrote JSON report to {}", out_path.display());
    }

    Ok(())
}

#[cfg(test)]
#[path = "zen7_compare_receipts/tests.rs"]
mod tests;
