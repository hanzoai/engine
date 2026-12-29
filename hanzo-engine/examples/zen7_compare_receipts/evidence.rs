use super::{
    panel, ControlScoreView, NormalizedEval, PairedNllTTest, PplSuiteView, QualificationDecision,
    QualificationOutcome, ReceiptFile, Regime, RescorePolicy,
};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize, Serializer};

const SCHEMA_V4: &str = "zen7-mini-loop-qualify/v4";
const FIXED: &str = "fixed";
const LAYER: &str = "equal_compute_layer_matched";
const WALL: &str = "equal_compute_wall_clock";

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(super) struct Budget {
    pub regime: Option<String>,
    pub num_loops: Option<usize>,
    pub max_new_tokens: Option<usize>,
    pub raw_layer_execs_per_token: Option<usize>,
    pub max_layer_tokens_budget: Option<u64>,
    pub wall_budget_ms: Option<f64>,
}

impl Budget {
    fn check(&self, selected: Regime, pass: usize, current: bool) -> Result<()> {
        let regime = match selected {
            Regime::Fixed => FIXED,
            Regime::LayerMatched => LAYER,
            Regime::WallClock => WALL,
        };
        ensure!(pass > 0, "invalid loop count");
        ensure!(
            self.regime.as_deref().map_or(!current, |s| s == regime),
            "reasoning regime disagrees with section"
        );
        ensure!(
            self.num_loops.map_or(!current, |n| n == pass),
            "reasoning pass disagrees with section"
        );
        ensure!(
            self.max_new_tokens.map_or(!current, |n| n > 0),
            "invalid token budget"
        );
        if current
            || self.raw_layer_execs_per_token.is_some()
            || self.max_layer_tokens_budget.is_some()
        {
            let width = self
                .raw_layer_execs_per_token
                .context("missing layer count")?;
            let tokens = self.max_new_tokens.context("missing token budget")?;
            let cost = (tokens as u64)
                .checked_mul(width as u64)
                .context("layer budget overflow")?;
            ensure!(
                cost > 0 && self.max_layer_tokens_budget == Some(cost),
                "inconsistent layer budget"
            );
        }
        if matches!(selected, Regime::WallClock) {
            ensure!(
                self.wall_budget_ms
                    .is_some_and(|ms| ms.is_finite() && ms > 0.0),
                "missing or invalid time budget"
            );
        } else {
            ensure!(self.wall_budget_ms.is_none(), "unexpected time budget");
        }
        Ok(())
    }
}

// Legacy scores remain useful as individual measurements, never as matched controls.
fn control_binding(score: Option<&ControlScoreView>) -> Result<Option<(&str, usize)>> {
    let Some(c) = score else { return Ok(None) };
    let mut ids = std::collections::HashSet::new();
    ensure!(
        !c.cases.is_empty()
            && c.cases.iter().all(|r| !r.id.trim().is_empty()
                && !r.kind.trim().is_empty()
                && ids.insert(r.id.trim())),
        "missing or ambiguous control identity"
    );
    match (c.definitions_sha256.as_deref(), c.max_new_tokens) {
        (None, None) => Ok(None),
        (Some(digest), Some(cap)) => {
            ensure!(
                digest.len() == 64
                    && digest
                        .bytes()
                        .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
                    && digest.bytes().any(|b| b != b'0'),
                "invalid control definitions digest"
            );
            ensure!(
                cap > 0
                    && c.cases
                        .iter()
                        .all(|r| r.tokens_generated.is_some_and(|n| (1..=cap).contains(&n))),
                "control token count missing or outside budget"
            );
            Ok(Some((digest, cap)))
        }
        _ => anyhow::bail!("incomplete control evidence"),
    }
}

pub(super) fn same_controls(a: &ControlScoreView, b: &ControlScoreView) -> Result<bool> {
    match (control_binding(Some(a))?, control_binding(Some(b))?) {
        (Some(x), Some(y)) => {
            ensure!(x == y, "control definitions or token budgets differ");
            Ok(true)
        }
        _ => Ok(false),
    }
}

pub(super) fn compatible(base: &NormalizedEval<'_>, cand: &NormalizedEval<'_>) -> Result<()> {
    let a = &base.reasoning.budget;
    let b = &cand.reasoning.budget;
    ensure!(
        a.max_new_tokens.is_some() && b.max_new_tokens.is_some(),
        "missing reasoning token budget"
    );
    let matches = match (base.selected, cand.selected) {
        (Regime::Fixed, Regime::Fixed) => a.max_new_tokens == b.max_new_tokens,
        (Regime::LayerMatched, Regime::LayerMatched) => {
            a.max_layer_tokens_budget.is_some()
                && a.max_layer_tokens_budget == b.max_layer_tokens_budget
        }
        (Regime::WallClock, Regime::WallClock) => {
            !base.wall_clock_tainted
                && !cand.wall_clock_tainted
                && a.wall_budget_ms == b.wall_budget_ms
                && a.max_new_tokens == b.max_new_tokens
                && [base, cand].iter().all(|e| {
                    e.host_contention
                        .is_some_and(|h| h.evaluate_performance_status().is_valid())
                })
        }
        _ => false,
    };
    ensure!(
        matches,
        "incompatible reasoning regimes, budgets or wall-clock telemetry"
    );
    Ok(())
}

fn expected_outcome(quality: bool, performance: bool) -> QualificationOutcome {
    if !quality {
        QualificationOutcome::Failed
    } else if !performance {
        QualificationOutcome::InvalidMeasurement
    } else {
        QualificationOutcome::Passed
    }
}

fn check_decision(recorded: &QualificationDecision) -> Result<()> {
    ensure!(
        recorded.outcome == expected_outcome(recorded.quality_passed, recorded.performance_valid),
        "contradictory recorded decision"
    );
    let t = &recorded.thresholds;
    for threshold in [
        t.min_identity_acc,
        t.min_tool_calling_acc,
        t.min_structured_output_acc,
        t.min_reasoning_acc,
        t.min_controls_acc,
        t.min_gate_acc,
    ] {
        super::validate_optional_acc_threshold("recorded threshold", threshold)?;
    }
    Ok(())
}

pub(super) fn preserve_minima(
    mut policy: RescorePolicy,
    recorded: Option<&QualificationDecision>,
) -> RescorePolicy {
    if let Some(d) = recorded {
        let stricter = |a: Option<f64>, b| a.into_iter().chain(b).reduce(f64::max);
        policy.min_reasoning_acc =
            stricter(policy.min_reasoning_acc, d.thresholds.min_reasoning_acc);
        policy.min_controls_acc = stricter(policy.min_controls_acc, d.thresholds.min_controls_acc);
        policy.min_gate_acc = stricter(policy.min_gate_acc, d.thresholds.min_gate_acc);
    }
    policy
}

pub(super) fn retain_failure(
    score: &mut QualificationDecision,
    recorded: Option<&QualificationDecision>,
) {
    if let Some(record) = recorded.filter(|d| d.outcome != QualificationOutcome::Passed) {
        score.quality_passed &= record.quality_passed;
        score.performance_valid &= record.performance_valid;
        score.outcome = expected_outcome(score.quality_passed, score.performance_valid);
        score.reasons.push(format!(
            "Original qualification outcome was {}",
            record.outcome
        ));
    }
}

pub(super) fn checked<'a>(raw: &ReceiptFile, ev: NormalizedEval<'a>) -> Result<NormalizedEval<'a>> {
    let current = match ev.schema_version {
        SCHEMA_V4 => true,
        "zen7-mini-loop-qualify/v2" | "zen7-mini-loop-qualify/v3" => false,
        _ => anyhow::bail!("unsupported qualification receipt schema"),
    };
    ensure!(
        raw.mode.as_deref().map_or(!current, |m| m == ev.mode),
        "receipt mode disagrees with selected section"
    );
    ensure!(
        !current || ev.recorded.is_some(),
        "missing qualification decision"
    );
    if let Some(d) = ev.recorded {
        check_decision(d)?;
    }
    let b = &ev.reasoning.budget;
    b.check(ev.selected, ev.num_loops, current)?;
    if let Some(sweep) = &raw.loop_equal_compute {
        let index = ev.num_loops - 1;
        if current || sweep.max_loops.is_some() {
            ensure!(
                (!current || sweep.passes.len() >= 2)
                    && sweep.max_loops == Some(sweep.passes.len())
                    && sweep
                        .passes
                        .iter()
                        .enumerate()
                        .all(|(i, p)| p.num_loops == i + 1),
                "incomplete or unordered loop sweep"
            );
            ensure!(
                sweep.passes[index].raw_layer_execs_per_token == b.raw_layer_execs_per_token,
                "pass layer count mismatch"
            );
        }
        let consistent = match ev.selected {
            Regime::Fixed => sweep
                .fixed_token_budget
                .map_or(!current, |n| Some(n) == b.max_new_tokens),
            Regime::LayerMatched => {
                sweep
                    .layer_matched_budgets
                    .as_ref()
                    .map_or(!current, |v| v.get(index).copied() == b.max_new_tokens)
                    && sweep
                        .layer_matched_max_layer_tokens
                        .as_ref()
                        .map_or(!current, |v| {
                            v.get(index).copied() == b.max_layer_tokens_budget
                        })
            }
            Regime::WallClock => sweep
                .wall_clock_budget_ms
                .map_or(!current, |ms| Some(ms) == b.wall_budget_ms),
        };
        ensure!(consistent, "pass budget disagrees with loop sweep");
    }

    if current {
        let present = |value: &Option<String>| value.as_ref().is_some_and(|s| !s.trim().is_empty());
        ensure!(
            ev.reasoning
                .tasks
                .iter()
                .all(|t| present(&t.category) && present(&t.expected)),
            "incomplete task identity"
        );
        if let Some(mini) = &raw.mini {
            let so = &mini.structured_output;
            let strict = so
                .cases
                .iter()
                .filter(|c| c.raw_strict_json == Some(true))
                .count();
            ensure!(
                so.total == so.cases.len()
                    && so.raw_strict_json_count == Some(strict)
                    && so.cases.iter().all(|c| matches!(
                        (c.raw_strict_json,c.json_valid,c.schema_ok),
                        (Some(raw),Some(valid),Some(schema)) if c.passed == (raw && valid && schema)
                    )),
                "contradictory strict JSON telemetry"
            );
        }
        if let Some(tools) = ev.tool_calling {
            ensure!(
                tools.cases.iter().all(|c| present(&c.expected_tool)),
                "missing expected tool"
            );
        }
    }
    let selected = control_binding(ev.controls)?;
    if let Some(sweep) = &raw.loop_equal_compute {
        for pass in &sweep.passes {
            ensure!(
                control_binding(pass.controls.as_ref())? == selected,
                "control definitions or budget changed during sweep"
            );
        }
    }
    let lat = ev.latency;
    ensure!(
        [lat.ttft_ms, lat.decode_ms_per_tok, lat.decode_tok_per_sec]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0),
        "invalid performance measurement"
    );
    if current {
        ensure!(
            (lat.decode_ms_per_tok == 0.0 && lat.decode_tok_per_sec == 0.0)
                || close(lat.decode_ms_per_tok * lat.decode_tok_per_sec, 1000.0),
            "contradictory decode measurements"
        );
    }
    check_ppl(ev.perplexity, current)?;
    Ok(ev)
}

// The writer weights the corpus NLL by scored tokens before exponentiation.
fn close(a: f64, b: f64) -> bool {
    const ROUNDING: f64 = 1e-10;
    a.is_finite() && b.is_finite() && (a - b).abs() <= ROUNDING * a.abs().max(b.abs()).max(1.0)
}

fn check_ppl(p: &PplSuiteView, current: bool) -> Result<()> {
    ensure!(
        p.passages_count.map_or(!current, |n| n == p.passages.len()),
        "passage count mismatch"
    );
    ensure!(
        p.mean_nll.is_finite()
            && p.mean_nll >= 0.0
            && p.perplexity.is_finite()
            && p.perplexity > 0.0,
        "invalid corpus measurement"
    );
    let mut tokens = 0usize;
    let mut nll = 0.0;
    let weighted = current
        || p.total_scored_tokens.is_some()
        || p.passages.iter().any(|r| r.scored_tokens.is_some());
    for row in &p.passages {
        ensure!(
            row.mean_nll.is_finite() && row.mean_nll >= 0.0,
            "invalid passage NLL"
        );
        ensure!(
            !current || row.domain.as_ref().is_some_and(|d| !d.trim().is_empty()),
            "missing passage domain"
        );
        if weighted {
            let n = row.scored_tokens.context("missing scored token count")?;
            ensure!(
                n > 0
                    && row
                        .prompt_tokens
                        .map_or(!current, |m| m.checked_sub(1) == Some(n)),
                "passage token count mismatch"
            );
            tokens = tokens
                .checked_add(n)
                .context("scored token count overflow")?;
            nll += row.mean_nll * n as f64;
        }
    }
    if weighted {
        ensure!(
            tokens > 0 && p.total_scored_tokens.map_or(!current, |n| tokens == n),
            "total scored token count mismatch"
        );
        ensure!(
            close(nll / tokens as f64, p.mean_nll) && close(p.mean_nll.exp(), p.perplexity),
            "corpus NLL or perplexity disagrees with passages"
        );
    }
    Ok(())
}

// IDs must refer to the same measured items. Never print expected answers.
pub(super) fn align<'a, K: PartialEq, T>(
    base: impl Iterator<Item = (&'a str, K, T)>,
    cand: impl Iterator<Item = (&'a str, K, T)>,
) -> Result<(Vec<T>, Vec<T>)> {
    let (a, b) = panel::align(
        base.map(|(id, k, v)| (id, (k, v))),
        cand.map(|(id, k, v)| (id, (k, v))),
    )?;
    let mut av = Vec::with_capacity(a.len());
    let mut bv = Vec::with_capacity(b.len());
    for ((ka, va), (kb, vb)) in a.into_iter().zip(b) {
        ensure!(ka == kb, "different item identity for matching sample IDs");
        av.push(va);
        bv.push(vb);
    }
    Ok((av, bv))
}

pub(super) fn ratio(a: f64, b: f64) -> Option<f64> {
    let value = a / b;
    (a > 0.0 && b > 0.0 && value.is_finite() && value > 0.0).then_some(value)
}

pub(super) fn finite_stats(t: &PairedNllTTest, nll: f64, ppl: f64) -> Result<()> {
    ensure!(
        [
            t.a_mean,
            t.b_mean,
            t.mean_diff,
            t.std_diff,
            t.std_err,
            t.t_stat,
            t.t_crit_95,
            t.p_value_two_sided,
            t.ci_95.lower,
            t.ci_95.upper,
            t.ci_95.half_width,
            nll,
            ppl
        ]
        .iter()
        .all(|v| v.is_finite()),
        "non-finite paired comparison"
    );
    Ok(())
}

// bench_stats uses a numerical sentinel at this threshold. It is not a t statistic.
pub(super) fn descriptive_only(t: &PairedNllTTest) -> bool {
    const DEGENERATE_ERROR: f64 = 1e-15;
    t.std_err <= DEGENERATE_ERROR
}

pub(super) fn serialize_nll<S: Serializer>(test: &PairedNllTTest, s: S) -> Result<S::Ok, S::Error> {
    if !descriptive_only(test) {
        return test.serialize(s);
    }
    let mut result = serde_json::to_value(test).map_err(serde::ser::Error::custom)?;
    for key in ["t_stat", "p_value_two_sided", "ci_95"] {
        result[key] = serde_json::Value::Null;
    }
    result["significant_at_05"] = false.into();
    result["inference_available"] = false.into();
    result.serialize(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn controls_require_a_complete_and_matching_definition_and_budget() {
        let mut raw = serde_json::json!({
            "total": 2, "passed": 0, "gate_total": 2, "gate_passed": 0,
            "cases": [
                {"id":"a","kind":"task","passed":false,"tokens_generated":1},
                {"id":"b","kind":"neutrality","passed":false,"tokens_generated":1}
            ]
        });
        let old: ControlScoreView = serde_json::from_value(raw.clone()).unwrap();
        raw["definitions_sha256"] =
            "dffa552d788a8cc31933cb4711fb9e16ec92584e607ea1305f55ed36cf96e782".into();
        raw["max_new_tokens"] = 1.into();
        let first: ControlScoreView = serde_json::from_value(raw.clone()).unwrap();
        let mut score: ControlScoreView = serde_json::from_value(raw).unwrap();
        assert!(!same_controls(&old, &old).unwrap());
        assert!(!same_controls(&old, &score).unwrap());
        assert!(same_controls(&first, &score).unwrap());
        score.max_new_tokens = Some(2);
        assert!(same_controls(&first, &score).is_err());
        score.max_new_tokens = None;
        assert!(same_controls(&score, &old).is_err());
        score.max_new_tokens = Some(0);
        assert!(same_controls(&score, &score).is_err());
        score.max_new_tokens = Some(1);
        score.cases[0].tokens_generated = Some(2);
        assert!(same_controls(&score, &score).is_err());
        score.cases[0].tokens_generated = None;
        assert!(same_controls(&score, &score).is_err());
        score.cases[0].tokens_generated = Some(1);
        score.definitions_sha256 =
            Some("70bd63fcd9fad9645dfa6449556671317815660257ebd70dffe17e6d21a58e86".into());
        assert!(same_controls(&first, &score).is_err());
        score.definitions_sha256 = Some("incomplete".into());
        assert!(same_controls(&score, &score).is_err());
    }

    #[test]
    fn selected_budget_matches_writer_layout_and_math() {
        let encoded = serde_json::json!({
            "regime": LAYER, "num_loops": 2, "max_new_tokens": 128,
            "raw_layer_execs_per_token": 56, "max_layer_tokens_budget": 7168,
            "wall_budget_ms": null, "total": 0, "passed": 0, "tasks": []
        });
        let row: crate::ReasoningSuiteView = serde_json::from_value(encoded).unwrap();
        let mut b = row.budget;
        assert!(b.check(Regime::LayerMatched, 2, true).is_ok());
        assert!(b.check(Regime::Fixed, 2, true).is_err());
        assert!(b.check(Regime::LayerMatched, 1, true).is_err());
        b.max_layer_tokens_budget = Some(7200);
        assert!(b.check(Regime::LayerMatched, 2, true).is_err());
        b.max_layer_tokens_budget = Some(7168);
        b.regime = Some(WALL.into());
        assert!(b.check(Regime::WallClock, 2, true).is_err());
        b.wall_budget_ms = Some(f64::INFINITY);
        assert!(b.check(Regime::WallClock, 2, true).is_err());
    }

    #[test]
    fn corpus_summary_requires_the_weighted_mean_and_complete_counts() {
        let mut p: PplSuiteView = serde_json::from_value(serde_json::json!({
            "passages_count": 2, "total_scored_tokens": 4, "mean_nll": 1.75, "perplexity": 1.75_f64.exp(),
            "passages": [
                {"id":"a","domain":"a","prompt_tokens":2,"scored_tokens":1,"mean_nll":1.0},
                {"id":"b","domain":"b","prompt_tokens":4,"scored_tokens":3,"mean_nll":2.0}
            ]
        })).unwrap();
        assert!(check_ppl(&p, true).is_ok());
        p.mean_nll = 1.5;
        assert!(check_ppl(&p, true).is_err());
        p.mean_nll = 1.75;
        p.passages.pop();
        assert!(check_ppl(&p, true).is_err());
    }

    #[test]
    fn recorded_failure_blocks_more_favorable_reassessment() {
        let mut failed = QualificationDecision {
            outcome: QualificationOutcome::Failed,
            quality_passed: false,
            performance_valid: true,
            reasons: vec![],
            missing_measurements: vec![],
            thresholds: crate::QualificationThresholds::loop_equal_compute_defaults(
                Some(1.0),
                None,
                None,
                false,
            ),
        };
        let mut rescored = failed.clone();
        rescored.quality_passed = true;
        rescored.outcome = QualificationOutcome::Passed;
        retain_failure(&mut rescored, Some(&failed));
        assert_eq!(rescored.outcome, QualificationOutcome::Failed);
        assert!(!rescored.quality_passed);
        failed.quality_passed = true;
        assert!(check_decision(&failed).is_err());
    }
}
