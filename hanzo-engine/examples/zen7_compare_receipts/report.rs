use super::{
    ComparisonReport, ConfidenceInterval, PairedNllTTest, PairedProportionDiff,
    QualificationOutcome, ReceiptBaselineSummary,
};

fn fmt_wilson(passed: usize, total: usize, ci: ConfidenceInterval) -> String {
    format!(
        "{passed}/{total} ({:.1}%, [{:.1}%, {:.1}%])",
        ci.mean * 100.0,
        ci.lower * 100.0,
        ci.upper * 100.0
    )
}

fn probability(p: f64) -> String {
    if p < 0.0001 {
        "p<0.0001".into()
    } else {
        format!("p={p:.4}")
    }
}

fn fmt_paired_pp(p: &PairedProportionDiff) -> String {
    let star = if p.significant_at_05 { "*" } else { "" };
    format!(
        "{:+.1}pp [{:+.1}, {:+.1}] (wins={}, losses={}, {}{})",
        p.diff * 100.0,
        p.ci_95.lower * 100.0,
        p.ci_95.upper * 100.0,
        p.a_only,
        p.b_only,
        probability(p.mcnemar_p_two_sided),
        star
    )
}

fn fmt_nll_t(t: &PairedNllTTest) -> String {
    if super::evidence::descriptive_only(t) {
        return format!(
            "{:+.4} (no measurable variance, t-test unavailable)",
            t.mean_diff
        );
    }
    let star = if t.significant_at_05 { "*" } else { "" };
    format!(
        "{:+.4} [{:+.4}, {:+.4}] (t={:+.2}, {}{})",
        t.mean_diff,
        t.ci_95.lower,
        t.ci_95.upper,
        t.t_stat,
        probability(t.p_value_two_sided),
        star
    )
}

fn speed(ratio: Option<f64>) -> String {
    ratio.map_or_else(|| "unavailable".to_owned(), |x| format!("{x:.2}x"))
}

fn fmt_outcome_badge(outcome: QualificationOutcome) -> &'static str {
    match outcome {
        QualificationOutcome::Passed => "Passed",
        QualificationOutcome::Failed => "Failed",
        QualificationOutcome::InvalidMeasurement => "InvalidMeasurement",
    }
}

pub(super) fn render_markdown(report: &ComparisonReport) -> String {
    let mut md = String::new();
    let b = &report.baseline;
    md.push_str("# Zen 7 Qualification Statistical Comparison\n\n");
    md.push_str(&format!(
        "- **Baseline:** `{}` (`{:.2} GiB` main / `{:.2} GiB` total, schema `{}`, mode `{}`, loops `{}`)\n",
        b.label, b.model_file_gib, b.total_disk_gib, b.schema_version, b.mode, b.num_loops
    ));
    md.push_str(&format!(
        "- **Bootstrap** uses {} replicates and seed {}. An asterisk marks an unadjusted two-sided p-value below 0.05. These tests do not adjust for multiple comparisons.\n\n",
        report.n_boot, report.seed
    ));

    // Show the absolute metrics before the paired differences.
    md.push_str("## 1. Absolute Metrics (with 95% Wilson CIs)\n\n");
    md.push_str("| Model | Main GiB | Corpus NLL (PPL) | Reasoning (95% Wilson CI) | Controls (95% Wilson CI) | PR #247 Gate (95% Wilson CI) | ID / Tool / Strict JSON | TTFT (ms) | Decode (tok/s) | Host Status | Verdict |\n");
    md.push_str("|---|---:|---:|---|---|---|---|---:|---:|---|---|\n");

    let push_abs_row = |md: &mut String, s: &ReceiptBaselineSummary, is_base: bool| {
        let tag = if is_base { " (base)" } else { "" };
        let ctrl_str = s.controls_ci_95.map_or_else(
            || "missing".to_string(),
            |ci| {
                format!(
                    "{:.1}% [{:.1}%, {:.1}%]",
                    ci.mean * 100.0,
                    ci.lower * 100.0,
                    ci.upper * 100.0
                )
            },
        );
        let gate_str = s.gate_ci_95.map_or_else(
            || "missing".to_string(),
            |ci| {
                format!(
                    "{:.1}% [{:.1}%, {:.1}%]",
                    ci.mean * 100.0,
                    ci.lower * 100.0,
                    ci.upper * 100.0
                )
            },
        );
        let aux_str = match (
            s.identity_ci_95,
            s.tool_calling_ci_95,
            s.structured_output_ci_95,
        ) {
            (Some(id), Some(tl), Some(js)) => {
                let rescore_note = match s.structured_output_strict_rescored_from {
                    Some((was, now)) => format!(" (rescored {was}->{now})"),
                    None => String::new(),
                };
                format!(
                    "{:.0}% / {:.0}% / {:.0}%{rescore_note}",
                    id.mean * 100.0,
                    tl.mean * 100.0,
                    js.mean * 100.0
                )
            }
            _ => "missing".to_string(),
        };
        let dec_str = match s.decode_cv_pct {
            _ if s.decode_tok_per_sec <= 0.0 => "unavailable".to_owned(),
            Some(cv) => format!("{:.2} (CV {:.1}%)", s.decode_tok_per_sec, cv),
            None => format!("{:.2}", s.decode_tok_per_sec),
        };
        md.push_str(&format!(
            "| `{}{}` | {:.2} | {:.4} ({:.3}) | {} | {} | {} | {} | {:.1} | {} | {} | **{}** |\n",
            s.label,
            tag,
            s.model_file_gib,
            s.corpus_mean_nll,
            s.corpus_perplexity,
            fmt_wilson(s.reasoning_passed, s.reasoning_total, s.reasoning_ci_95),
            ctrl_str,
            gate_str,
            aux_str,
            s.ttft_ms,
            dec_str,
            s.contention_status,
            fmt_outcome_badge(s.acceptance_decision.outcome),
        ));
    };

    push_abs_row(&mut md, b, true);
    for cmp in &report.comparisons {
        push_abs_row(&mut md, &cmp.candidate, false);
    }

    // Table 2: Paired Deltas vs Baseline
    md.push_str("\n## 2. Paired Comparisons vs Baseline (`candidate - baseline`)\n\n");
    md.push_str("| Candidate | ΔReasoning (95% Boot CI, McNemar p) | ΔControls (95% Boot CI, McNemar p) | ΔPR #247 Gate (95% Boot CI, McNemar p) | ΔPassage NLL (95% t-CI, p) | TTFT Ratio | Decode Ratio |\n");
    md.push_str("|---|---|---|---|---|---:|---:|\n");

    for cmp in &report.comparisons {
        let ctrl_delta = cmp
            .controls_paired
            .as_ref()
            .map_or_else(|| "missing".to_string(), fmt_paired_pp);
        let gate_delta = cmp
            .gate_paired
            .as_ref()
            .map_or_else(|| "missing".to_string(), fmt_paired_pp);
        md.push_str(&format!(
            "| `{}` | {} | {} | {} | {} | {} | {} |\n",
            cmp.candidate.label,
            fmt_paired_pp(&cmp.reasoning_paired),
            ctrl_delta,
            gate_delta,
            fmt_nll_t(&cmp.passage_nll_paired),
            speed(cmp.ttft_speed_ratio),
            speed(cmp.decode_speed_ratio)
        ));
    }

    // Table 3: Rescored Enforceable Acceptance Decisions
    md.push_str("\n## 3. Recorded and rescored qualification\n\n");
    md.push_str("Recorded shows the original receipt outcome. Rescored uses the selected pass and preserves the stricter thresholds. Acceptance requires both when a recorded decision exists. Legacy rescoring alone cannot attest a recorded pass.\n\n");
    md.push_str("| Model | Schema | Mode | Recorded | Rescored | Quality Gate | Performance Valid | Acceptance | Missing Measurements | Reasons |\n");
    md.push_str("|---|---|---|---|---|---|---|---|---|---|\n");

    let push_decision_row = |md: &mut String, s: &ReceiptBaselineSummary, is_base: bool| {
        let tag = if is_base { " (base)" } else { "" };
        let d = &s.acceptance_decision;
        let recorded = match (s.recorded_outcome, s.recorded_pass) {
            (Some(value), Some(n)) => format!("{value} (L{n})"),
            _ => "missing".to_owned(),
        };
        let missing_str = if d.missing_measurements.is_empty() {
            "none".to_string()
        } else {
            d.missing_measurements.join(", ")
        };
        let reasons_str = if d.reasons.is_empty() {
            "no failures under these thresholds".to_string()
        } else {
            d.reasons.join("; ")
        };
        md.push_str(&format!(
            "| `{}{}` | `{}` | `{}` | {} | {} (L{}) | {} | {} | **{}** | {} | {} |\n",
            s.label,
            tag,
            s.schema_version,
            s.mode,
            recorded,
            s.rescored_outcome,
            s.num_loops,
            if d.quality_passed { "PASS" } else { "FAIL" },
            if d.performance_valid {
                "VALID"
            } else {
                "INVALID"
            },
            fmt_outcome_badge(d.outcome),
            missing_str,
            reasons_str,
        ));
    };

    push_decision_row(&mut md, b, true);
    for cmp in &report.comparisons {
        push_decision_row(&mut md, &cmp.candidate, false);
    }

    // Host contention & provenance notes
    let mut all_warns: Vec<String> = Vec::new();
    for w in &b.contention_warnings {
        if !all_warns.contains(w) {
            all_warns.push(w.clone());
        }
    }
    for cmp in &report.comparisons {
        for w in &cmp.contention_warnings {
            if !all_warns.contains(w) {
                all_warns.push(w.clone());
            }
        }
    }
    if !all_warns.is_empty() {
        md.push_str("\n## 4. Host Contention & Provenance Notes\n\n");
        for w in &all_warns {
            md.push_str(&format!("- ⚠️ {w}\n"));
        }
    }

    md
}
