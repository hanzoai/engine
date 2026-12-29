use super::*;
use hanzo_engine::bench_stats::{HostContentionSnapshot, StageContentionRecord};

fn quiet_host_summary() -> HostContentionSummary {
    let snap = HostContentionSnapshot::from_proc_text(
        "1.00 0.90 0.80 1/200 100\n",
        "MemTotal: 134217728 kB\nMemAvailable: 83886080 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n",
        20,
        None,
        24.0,
    );
    HostContentionSummary::from_stages(vec![StageContentionRecord::new(
        "latency_L1",
        snap.clone(),
        snap,
    )])
}

fn contended_host_summary() -> HostContentionSummary {
    let quiet = HostContentionSnapshot::from_proc_text(
        "1.00 0.90 0.80 1/200 100\n",
        "MemTotal: 134217728 kB\nMemAvailable: 83886080 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n",
        20,
        None,
        24.0,
    );
    let busy = HostContentionSnapshot::from_proc_text(
        "30.00 24.00 20.00 8/500 200\n",
        "MemTotal: 134217728 kB\nMemAvailable: 12582912 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n",
        20,
        None,
        24.0,
    );
    HostContentionSummary::from_stages(vec![StageContentionRecord::new("reasoning", quiet, busy)])
}

fn sample_receipt(
    schema: &str,
    pass_vec: &[bool],
    nll_shift: f64,
    tok_s: f64,
    host_contention: Option<HostContentionSummary>,
    so_cases: Vec<StructuredOutputCaseView>,
) -> ReceiptFile {
    let tasks: Vec<ReasoningTaskView> = pass_vec
        .iter()
        .enumerate()
        .map(|(i, &passed)| ReasoningTaskView {
            id: format!("t{i}"),
            category: None,
            expected: None,
            passed,
        })
        .collect();
    let passed = pass_vec.iter().filter(|&&b| b).count();
    let total = pass_vec.len();
    let so_total = so_cases.len();
    let so_passed = so_cases.iter().filter(|c| c.passed).count();
    let so_strict_count = so_cases
        .iter()
        .filter(|c| c.raw_strict_json == Some(true))
        .count();
    ReceiptFile {
        schema_version: schema.to_string(),
        mode: Some("mini".into()),
        provenance: ProvenanceView {
            model: ModelFootprintView {
                path: format!("/models/Zen7-Test-{tok_s:.0}.gguf"),
                file_gib: 12.0,
            },
            total_disk_bytes: 12 * 1024 * 1024 * 1024,
            git_commit_sha: Some("0123456789abcdef0123456789abcdef01234567".to_string()),
            build_provenance: None,
            runtime_cwd_git_mismatch: false,
            runtime_cwd_git_warning: None,
        },
        host_contention,
        qualification_decision: None,
        mini: Some(MiniReportView {
            num_loops: 1,
            latency: LatencyView {
                ttft_ms: 100.0,
                decode_ms_per_tok: 1000.0 / tok_s,
                decode_tok_per_sec: tok_s,
                decode_ms_per_tok_dist: None,
                contention_detected: None,
            },
            perplexity: PplSuiteView {
                passages_count: None,
                total_scored_tokens: None,
                mean_nll: 1.5 + nll_shift,
                perplexity: (1.5 + nll_shift).exp(),
                passages: vec![
                    PassagePplView {
                        domain: None,
                        prompt_tokens: None,
                        scored_tokens: None,
                        id: "p1".to_string(),
                        mean_nll: 1.2 + nll_shift,
                    },
                    PassagePplView {
                        domain: None,
                        prompt_tokens: None,
                        scored_tokens: None,
                        id: "p2".to_string(),
                        mean_nll: 1.4 + nll_shift,
                    },
                    PassagePplView {
                        domain: None,
                        prompt_tokens: None,
                        scored_tokens: None,
                        id: "p3".to_string(),
                        mean_nll: 1.6 + nll_shift,
                    },
                    PassagePplView {
                        domain: None,
                        prompt_tokens: None,
                        scored_tokens: None,
                        id: "p4".to_string(),
                        mean_nll: 1.8 + nll_shift,
                    },
                ],
            },
            reasoning: ReasoningSuiteView {
                budget: evidence::Budget {
                    regime: Some("fixed".to_owned()),
                    num_loops: Some(1),
                    max_new_tokens: Some(128),
                    ..Default::default()
                },
                total,
                passed,
                contention_tainted: false,
                tasks,
            },
            identity: SimpleSuiteView {
                total: 1,
                passed: 1,
                cases: vec![SimpleCaseView {
                    expected_tool: None,
                    id: "id1".to_string(),
                    passed: true,
                }],
            },
            tool_calling: SimpleSuiteView {
                total: 1,
                passed: 1,
                cases: vec![SimpleCaseView {
                    expected_tool: None,
                    id: "tl1".to_string(),
                    passed: true,
                }],
            },
            structured_output: StructuredOutputSuiteView {
                total: so_total,
                raw_strict_json_count: Some(so_strict_count),
                passed: so_passed,
                cases: so_cases,
            },
            programmable_memory: Some(ProgrammableMemoryView {
                passed: true,
                unauthorized_scope_vs_base_max_logit_diff: 0.0,
                rollback_vs_base_max_logit_diff: 0.0,
            }),
            controls: None,
        }),
        loop_equal_compute: None,
    }
}

fn strict_passing_so_cases() -> Vec<StructuredOutputCaseView> {
    vec![StructuredOutputCaseView {
        id: "js1".to_string(),
        raw_strict_json: Some(true),
        json_valid: Some(true),
        schema_ok: Some(true),
        passed: true,
    }]
}

#[test]
fn comparator_computes_paired_stats_and_speed_ratios() {
    let base_r = sample_receipt(
        "zen7-mini-loop-qualify/v2",
        &[
            true, false, false, false, false, false, false, false, false, false,
        ],
        0.0,
        25.0,
        Some(quiet_host_summary()),
        strict_passing_so_cases(),
    );
    let cand_r = sample_receipt(
        "zen7-mini-loop-qualify/v3",
        &[true, true, true, true, true, true, true, true, true, true],
        -0.25,
        50.0,
        Some(quiet_host_summary()),
        strict_passing_so_cases(),
    );
    let base = normalize_receipt(&base_r, Path::new("base.json"), 1, Regime::Fixed).unwrap();
    let cand = normalize_receipt(&cand_r, Path::new("cand.json"), 1, Regime::Fixed).unwrap();
    assert!(compare_pair(&base, &cand, 0, 42, RescorePolicy::default()).is_err());
    let cmp = compare_pair(&base, &cand, 2_000, 42, RescorePolicy::default()).unwrap();
    assert_eq!(cmp.reasoning_paired.a_only, 9);
    assert_eq!(cmp.reasoning_paired.b_only, 0);
    assert!((cmp.reasoning_paired.diff - 0.9).abs() < 1e-12);
    assert!(cmp.reasoning_paired.mcnemar_p_two_sided < 0.005);
    assert!((cmp.passage_nll_paired.mean_diff - (-0.25)).abs() < 1e-12);
    assert!((cmp.decode_speed_ratio.unwrap() - 2.0).abs() < 1e-12);
    assert!((cmp.ttft_speed_ratio.unwrap() - 1.0).abs() < 1e-12);
    let mut missing = base_r;
    missing.host_contention = None;
    let absent = normalize_receipt(&missing, Path::new("base.json"), 1, Regime::Fixed).unwrap();
    let unavailable = compare_pair(&absent, &cand, 2_000, 42, RescorePolicy::default()).unwrap();
    assert!(unavailable.decode_speed_ratio.is_none());
    assert!(unavailable.ttft_speed_ratio.is_none());
    assert_eq!(
        unavailable.reasoning_paired.a_only,
        cmp.reasoning_paired.a_only
    );
    assert_eq!(
        cmp.candidate.acceptance_decision.outcome,
        QualificationOutcome::Passed
    );
}

#[test]
fn comparator_rescores_v2_receipts_strictly_and_emits_explicit_acceptance_verdicts() {
    // Legacy v2 receipt where a markdown-fenced JSON case was previously marked passed=true
    // despite raw_strict_json=false!
    let fenced_v2 = sample_receipt(
        "zen7-mini-loop-qualify/v2",
        &[true, true, true, true],
        0.0,
        30.0,
        None,
        vec![
            StructuredOutputCaseView {
                id: "schema_person_card".to_string(),
                raw_strict_json: Some(true),
                json_valid: Some(true),
                schema_ok: Some(true),
                passed: true,
            },
            StructuredOutputCaseView {
                id: "schema_server_config".to_string(),
                raw_strict_json: Some(false),
                json_valid: Some(true),
                schema_ok: Some(true),
                passed: true, // legacy lenient pass!
            },
        ],
    );
    let norm_fenced =
        normalize_receipt(&fenced_v2, Path::new("fenced_v2.json"), 1, Regime::Fixed).unwrap();
    let sum_fenced = summarize_eval(&norm_fenced, RescorePolicy::default());
    assert_eq!(
        sum_fenced.structured_output_strict_rescored_from,
        Some((2, 1))
    );
    assert_eq!(
        sum_fenced.acceptance_decision.outcome,
        QualificationOutcome::Failed
    );
    assert!(!sum_fenced.acceptance_decision.quality_passed);
    assert!(!sum_fenced.acceptance_decision.performance_valid);
    assert!(sum_fenced
        .acceptance_decision
        .missing_measurements
        .iter()
        .any(|m| m == "host_contention"));
    assert!(sum_fenced
        .acceptance_decision
        .reasons
        .iter()
        .any(|r| r.contains("structured_output")));

    // Legacy v2 receipt with strict passing quality but missing host_contention -> InvalidMeasurement
    let strict_v2 = sample_receipt(
        "zen7-mini-loop-qualify/v2",
        &[true, true, true, true],
        0.0,
        30.0,
        None,
        strict_passing_so_cases(),
    );
    let norm_strict =
        normalize_receipt(&strict_v2, Path::new("strict_v2.json"), 1, Regime::Fixed).unwrap();
    let sum_strict = summarize_eval(&norm_strict, RescorePolicy::default());
    assert_eq!(
        sum_strict.acceptance_decision.outcome,
        QualificationOutcome::InvalidMeasurement
    );
    assert!(sum_strict.acceptance_decision.quality_passed);
    assert!(!sum_strict.acceptance_decision.performance_valid);
    assert!(sum_strict
        .acceptance_decision
        .missing_measurements
        .iter()
        .any(|m| m == "host_contention"));

    // v4/v3 receipt with mid-run contention -> InvalidMeasurement (preserving quality_passed=true)
    let contended_v3 = sample_receipt(
        "zen7-mini-loop-qualify/v3",
        &[true, true, true, true],
        0.0,
        30.0,
        Some(contended_host_summary()),
        strict_passing_so_cases(),
    );
    let norm_contended =
        normalize_receipt(&contended_v3, Path::new("contended.json"), 1, Regime::Fixed).unwrap();
    let sum_contended = summarize_eval(&norm_contended, RescorePolicy::default());
    assert_eq!(
        sum_contended.acceptance_decision.outcome,
        QualificationOutcome::InvalidMeasurement
    );
    assert!(sum_contended.acceptance_decision.quality_passed);
    assert!(!sum_contended.acceptance_decision.performance_valid);
    assert!(sum_contended.performance_status.is_invalid());
}

#[test]
fn missing_or_different_budgets_and_changed_keys_are_not_comparable() {
    let original = sample_receipt(
        "zen7-mini-loop-qualify/v3",
        &[false],
        0.0,
        1.0,
        None,
        vec![],
    );
    let base = normalize_receipt(&original, Path::new("base"), 1, Regime::Fixed).unwrap();
    let mut other = sample_receipt(
        "zen7-mini-loop-qualify/v3",
        &[false],
        0.0,
        1.0,
        None,
        vec![],
    );
    let compare = |r: &ReceiptFile| -> Result<()> {
        let c = normalize_receipt(r, Path::new("other"), 1, Regime::Fixed)?;
        compare_pair(&base, &c, 2, 0, RescorePolicy::default()).map(|_| ())
    };
    for n in [None, Some(0), Some(127)] {
        other.mini.as_mut().unwrap().reasoning.budget.max_new_tokens = n;
        assert!(compare(&other).is_err());
    }
    let r = &mut other.mini.as_mut().unwrap().reasoning;
    r.budget.max_new_tokens = Some(128);
    r.tasks[0].category = Some("changed".to_owned());
    assert!(compare(&other).is_err());
}

#[test]
fn original_failures_survive_rescoring_and_bad_measurements_fail_closed() {
    let mut r = sample_receipt(
        "zen7-mini-loop-qualify/v3",
        &[false],
        0.0,
        1.0,
        None,
        vec![],
    );
    let score = {
        let ev = normalize_receipt(&r, Path::new("base"), 1, Regime::Fixed).unwrap();
        rescore_decision(
            &ev,
            PerformanceMeasurementStatus::Unmonitored,
            RescorePolicy {
                min_reasoning_acc: Some(1.0),
                ..Default::default()
            },
        )
    };
    assert_eq!(score.outcome, QualificationOutcome::Failed);
    r.qualification_decision = Some(score);
    let ev = normalize_receipt(&r, Path::new("base"), 1, Regime::Fixed).unwrap();
    let summary = summarize_eval(&ev, RescorePolicy::default());
    assert_eq!(summary.recorded_outcome, Some(QualificationOutcome::Failed));
    assert_eq!(
        summary.acceptance_decision.thresholds.min_reasoning_acc,
        Some(1.0)
    );
    assert_eq!(
        summary.acceptance_decision.outcome,
        QualificationOutcome::Failed
    );
    r.mini.as_mut().unwrap().perplexity.passages[0].mean_nll = f64::NAN;
    assert!(normalize_receipt(&r, Path::new("base"), 1, Regime::Fixed).is_err());
}

#[test]
fn constant_deltas_do_not_claim_significance() {
    let mut paired = paired_nll_t_test(&[1.0, 2.0], &[2.0, 3.0]);
    let mut bytes = Vec::new();
    evidence::serialize_nll(&paired, &mut serde_json::Serializer::new(&mut bytes)).unwrap();
    let parsed: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(parsed["mean_diff"], -1.0);
    assert_eq!(parsed["significant_at_05"], false);
    assert!(parsed["p_value_two_sided"].is_null());
    assert!(parsed["t_stat"].is_null());
    assert!(evidence::ratio(1.0, 0.0).is_none());
    assert!(evidence::ratio(0.0, 1.0).is_none());
    paired.std_err = f64::INFINITY;
    assert!(evidence::finite_stats(&paired, 0.0, 0.0).is_err());
}
