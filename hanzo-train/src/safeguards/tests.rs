use super::*;

// ---- 1. Epoch-aware step planning ----

#[test]
fn target_epochs_computes_exact_and_rounded_steps() {
    // Exact integer result: 100 rows * 1.2 epochs / batch 4 = 30 steps.
    let plan = plan_training_steps(100, 4, 999, Some(1.2)).unwrap();
    assert_eq!(plan.steps, 30);
    assert!(plan.from_target_epochs);
    assert!((plan.effective_epochs - 1.2).abs() < 1e-9);

    // IEEE-754 decimal fuzz case: 100 * 1.1 / 10 = 11.000000000000002 -> must be 11, not 12.
    let plan = plan_training_steps(100, 10, 50, Some(1.1)).unwrap();
    assert_eq!(plan.steps, 11);

    // Genuine fractional ceiling: 101 rows * 1.0 / batch 4 = 25.25 -> 26 steps.
    let plan = plan_training_steps(101, 4, 50, Some(1.0)).unwrap();
    assert_eq!(plan.steps, 26);
    assert!((plan.effective_epochs - (104.0 / 101.0)).abs() < 1e-9);

    // Tiny target epochs clamps at >= 1 step.
    let plan = plan_training_steps(10, 32, 50, Some(0.01)).unwrap();
    assert_eq!(plan.steps, 1);

    // Max boundary 20.0 is accepted.
    let plan = plan_training_steps(50, 5, 10, Some(20.0)).unwrap();
    assert_eq!(plan.steps, 200);

    // Unset target_epochs preserves configured steps verbatim.
    let plan = plan_training_steps(100, 2, 75, None).unwrap();
    assert_eq!(plan.steps, 75);
    assert!(!plan.from_target_epochs);
    assert!((plan.effective_epochs - 1.5).abs() < 1e-9);
}

#[test]
fn target_epochs_rejects_invalid_values() {
    for bad in [
        0.0,
        -0.5,
        -1.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        20.01,
    ] {
        assert!(
            plan_training_steps(100, 2, 10, Some(bad)).is_err(),
            "expected error for target_epochs={bad}"
        );
    }
    assert!(plan_training_steps(0, 2, 10, Some(1.0)).is_err());
    assert!(plan_training_steps(10, 0, 10, Some(1.0)).is_err());
}

// ---- 2. Cosine LR schedule ----

#[test]
fn cosine_lr_warmup_and_decay_boundaries() {
    let base = 1e-4;
    let min_ratio = 0.1;

    // Warmup of 10 steps over 100 total steps.
    assert!((cosine_lr(base, 1, 100, 10, min_ratio) - 1e-5).abs() < 1e-12);
    assert!((cosine_lr(base, 5, 100, 10, min_ratio) - 5e-5).abs() < 1e-12);
    assert!((cosine_lr(base, 10, 100, 10, min_ratio) - base).abs() < 1e-12);

    // Exact decay midpoint (step 55 = 10 + 45 of 90 decay steps) -> 0.5 * (1.0 + 0.1) * base.
    let mid = cosine_lr(base, 55, 100, 10, min_ratio);
    assert!((mid - 0.55 * base).abs() < 1e-12, "mid={mid}");

    // Final step reaches exact floor base * min_lr_ratio.
    let end = cosine_lr(base, 100, 100, 10, min_ratio);
    assert!((end - base * min_ratio).abs() < 1e-12, "end={end}");

    // Monotonically non-increasing across decay phase.
    let mut prev = cosine_lr(base, 10, 100, 10, min_ratio);
    for s in 11..=100 {
        let cur = cosine_lr(base, s, 100, 10, min_ratio);
        assert!(cur <= prev + 1e-15, "step {s}: cur={cur} > prev={prev}");
        assert!(cur >= base * min_ratio - 1e-15);
        prev = cur;
    }
}

#[test]
fn cosine_lr_without_warmup_flat_fallback_and_nan_guard() {
    let base = 2e-4;
    assert!((cosine_lr(base, 1, 50, 0, 0.1) - base).abs() < 1e-12);
    assert!((cosine_lr(base, 50, 50, 0, 0.1) - 0.1 * base).abs() < 1e-12);
    assert!((cosine_lr(base, 1, 1, 0, 0.1) - base).abs() < 1e-12);

    // Minor #1: non-finite min_lr_ratio or base_lr never produces NaN.
    let nan_ratio_lr = cosine_lr(base, 25, 50, 0, f64::NAN);
    assert!(nan_ratio_lr.is_finite() && nan_ratio_lr >= 0.0);
    let inf_ratio_lr = cosine_lr(base, 50, 50, 0, f64::INFINITY);
    assert!(inf_ratio_lr.is_finite() && inf_ratio_lr == 0.0);
    assert_eq!(cosine_lr(f64::NAN, 10, 50, 0, 0.1), 0.0);

    // scheduled_lr with None/None stays strictly flat (backwards-compatible default).
    for step in [1, 25, 50] {
        assert!((scheduled_lr(base, step, 50, None, None) - base).abs() < 1e-12);
    }

    for bad in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
        assert!(validate_min_lr_ratio(bad).is_err());
    }
    assert!(validate_min_lr_ratio(0.0).is_ok());
    assert!(validate_min_lr_ratio(0.1).is_ok());
    assert!(validate_min_lr_ratio(1.0).is_ok());
}

// ---- 3. Early-stopping & best-adapter state machine ----

fn snap(step: usize, train_ce: f64, held_out_ce: f64, bos_collapse: bool) -> EvalSnapshot {
    EvalSnapshot {
        step,
        train_ce,
        held_out_ce,
        held_out_top1: 0.7,
        held_out_exact: 0.2,
        bos_top_token_share: if bos_collapse { 0.6 } else { 0.15 },
        bos_collapse_detected: bos_collapse,
        bos_top_token: Some(if bos_collapse { "!" } else { "def" }.to_string()),
    }
}

#[test]
fn early_stop_patience_triggers_and_preserves_step_700_over_step_1400() {
    let mut tracker = EvalTracker::new(Some(2), None, false);

    let d1 = tracker.record(snap(700, 0.35, 1.12, false));
    assert!(d1.is_new_best);
    assert_eq!(d1.stop_reason, None);

    let d2 = tracker.record(snap(1050, 0.18, 1.19, false));
    assert!(!d2.is_new_best);
    assert_eq!(d2.stop_reason, None);

    let d3 = tracker.record(snap(1400, 0.09, 1.27, false));
    assert!(!d3.is_new_best);
    assert_eq!(d3.stop_reason.as_deref(), Some("early_stop_patience"));

    let summary = tracker.into_summary(1400, Some(0.09));
    assert!(summary.early_stopped);
    assert_eq!(
        summary.early_stop_reason.as_deref(),
        Some("early_stop_patience")
    );
    assert_eq!(summary.best_step, Some(700));
    assert_eq!(summary.best_held_out_ce, Some(1.12));
    assert_eq!(summary.final_held_out_ce, Some(1.27));
    assert_eq!(summary.eval_history.len(), 3);
}

#[test]
fn memorization_guard_triggers_only_when_held_out_stalls() {
    let mut tracker = EvalTracker::new(None, Some(0.05), false);

    let d1 = tracker.record(snap(400, 0.08, 1.20, false));
    assert!(d1.is_new_best);
    assert_eq!(d1.stop_reason, None);

    // Train CE < 0.05, BUT held-out improves by 0.02 (>= 0.005) -> continue!
    let d2 = tracker.record(snap(800, 0.04, 1.18, false));
    assert!(d2.is_new_best);
    assert_eq!(d2.stop_reason, None);

    // Train CE < 0.05 and held-out improves by only 0.002 (< 0.005) -> stop!
    let d3 = tracker.record(snap(1200, 0.03, 1.178, false));
    assert_eq!(d3.stop_reason.as_deref(), Some("memorization_guard"));
    assert!(tracker.early_stopped());
    assert_eq!(tracker.early_stop_reason(), Some("memorization_guard"));
}

#[test]
fn bos_collapse_never_overwrites_best_adapter_even_when_abort_is_false() {
    // Blocker #1 regression: abort_on_bos_collapse == false must STILL refuse
    // to promote a BOS-collapsed checkpoint into best_adapter/.
    let mut tracker = EvalTracker::new(Some(5), None, false);

    let d1 = tracker.record(snap(500, 0.30, 1.25, false));
    assert!(d1.is_new_best);
    assert_eq!(d1.stop_reason, None);

    // Collapsed step has lower numeric held_out_ce (1.10 < 1.25), but MUST NOT
    // become new best even though abort_on_bos_collapse is false.
    let d2 = tracker.record(snap(1000, 0.15, 1.10, true));
    assert!(!d2.is_new_best);
    assert_eq!(d2.stop_reason, None);
    assert_eq!(tracker.best_step(), Some(500));
    assert_eq!(tracker.best_held_out_ce(), Some(1.25));

    // A later healthy step improving on 1.25 DOES promote cleanly.
    let d3 = tracker.record(snap(1500, 0.12, 1.18, false));
    assert!(d3.is_new_best);
    assert_eq!(tracker.best_step(), Some(1500));
    assert_eq!(tracker.best_held_out_ce(), Some(1.18));
}

#[test]
fn bos_collapse_abort_stops_and_preserves_prior_best_adapter() {
    let mut tracker = EvalTracker::new(Some(5), Some(0.05), true);

    let d1 = tracker.record(snap(500, 0.30, 1.25, false));
    assert!(d1.is_new_best);
    assert_eq!(d1.stop_reason, None);

    let d2 = tracker.record(snap(1000, 0.12, 1.20, true));
    assert!(!d2.is_new_best);
    assert_eq!(d2.stop_reason.as_deref(), Some("bos_collapse"));
    assert_eq!(tracker.best_step(), Some(500));
    assert_eq!(tracker.best_held_out_ce(), Some(1.25));
}

#[test]
fn eval_tracker_handles_neg_inf_train_ce_and_nan_held_out_recovery_without_poison() {
    // Blocker #3 regression:
    // 1. `-Inf` train_ce must NOT falsely trigger memorization_guard.
    // 2. Transient `NaN` / `+Inf` held_out_ce must NOT overwrite best_adapter/
    //    and must NOT poison `prev_held_out_ce` for future finite recovery steps.
    let mut tracker = EvalTracker::new(Some(3), Some(0.05), false);

    // Step 100: healthy finite baseline.
    let d1 = tracker.record(snap(100, 0.40, 1.50, false));
    assert!(d1.is_new_best);
    assert_eq!(d1.stop_reason, None);

    // Step 200: train_ce is -Inf (non-finite) with stalled held_out_ce -> must NOT
    // trigger memorization_guard because train_ce is non-finite.
    let d2 = tracker.record(snap(200, f64::NEG_INFINITY, 1.50, false));
    assert!(!d2.is_new_best);
    assert_eq!(d2.stop_reason, None);

    // Step 300: transient NaN held_out_ce spike -> never overwrites best_adapter/,
    // increments patience (streak=2 < 3), and does NOT poison prev_held_out_ce (1.50).
    let d3 = tracker.record(snap(300, 0.20, f64::NAN, false));
    assert!(!d3.is_new_best);
    assert_eq!(d3.stop_reason, None);
    assert_eq!(tracker.best_step(), Some(100));
    assert_eq!(tracker.best_held_out_ce(), Some(1.50));

    // Step 400: finite recovery with train_ce < 0.05 AND genuine improvement
    // (1.50 -> 1.40, delta = 0.10 >= 0.005). Because prev_held_out_ce was NOT
    // poisoned by NaN at step 300, memorization_guard stays quiet and step 400 wins!
    let d4 = tracker.record(snap(400, 0.03, 1.40, false));
    assert!(d4.is_new_best);
    assert_eq!(d4.stop_reason, None);
    assert_eq!(tracker.best_step(), Some(400));
    assert_eq!(tracker.best_held_out_ce(), Some(1.40));

    // Minor #2 regression: summary containing NaN/-Inf history entries MUST
    // serialize and deserialize cleanly through serde_json.
    let summary = tracker.into_summary(400, Some(f64::NAN));
    assert_eq!(summary.final_train_ce, None);
    assert_eq!(summary.final_held_out_ce, Some(1.40));
    let json = serde_json::to_string_pretty(&summary).unwrap();
    let parsed: DistillSummary = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed.steps_completed, 400);
    assert_eq!(parsed.best_step, Some(400));
    assert_eq!(parsed.best_held_out_ce, Some(1.40));
    assert_eq!(parsed.final_train_ce, None);
    assert_eq!(parsed.eval_history.len(), 4);
    assert!(parsed.eval_history[1].train_ce.is_nan());
    assert!(parsed.eval_history[2].held_out_ce.is_nan());
}

// ---- 4. BOS / first-token collapse detector ----

#[test]
fn bos_collapse_catches_zen2_stray_bang_and_passes_diverse_tokens() {
    // Zen2 failure mode: 5/10 held-out rows predict stray "!" (50% > 35%).
    let collapsed: Vec<(u32, String)> = vec![
        (33, "!".into()),
        (33, "!".into()),
        (33, "!".into()),
        (33, "!".into()),
        (33, "!".into()),
        (10, "def".into()),
        (11, "Here".into()),
        (12, "To".into()),
        (13, "The".into()),
        (14, "import".into()),
    ];
    let report = detect_bos_collapse(&collapsed, DEFAULT_BOS_COLLAPSE_SHARE);
    assert!(report.bos_collapse_detected, "{report:?}");
    assert!((report.bos_top_token_share - 0.5).abs() < 1e-9);
    assert_eq!(report.top_token_id, Some(33));
    assert_eq!(report.top_token_text.as_deref(), Some("!"));

    // Normal diverse first tokens (even with an alphanumeric majority like "def" at 50%).
    let diverse_alpha: Vec<(u32, String)> = vec![
        (10, "def".into()),
        (10, "def".into()),
        (10, "def".into()),
        (10, "def".into()),
        (10, "def".into()),
        (11, "class".into()),
        (12, "import".into()),
        (13, "Here".into()),
        (14, "To".into()),
        (15, "The".into()),
    ];
    let report = detect_bos_collapse(&diverse_alpha, DEFAULT_BOS_COLLAPSE_SHARE);
    assert!(!report.bos_collapse_detected, "{report:?}");
    assert!((report.bos_top_token_share - 0.5).abs() < 1e-9);

    // At or below 35% threshold (3/10 = 30%) does not trigger.
    let low_share: Vec<(u32, String)> = vec![
        (33, "!".into()),
        (33, "!".into()),
        (33, "!".into()),
        (10, "def".into()),
        (11, "class".into()),
        (12, "import".into()),
        (13, "Here".into()),
        (14, "To".into()),
        (15, "The".into()),
        (16, "In".into()),
    ];
    let report = detect_bos_collapse(&low_share, DEFAULT_BOS_COLLAPSE_SHARE);
    assert!(!report.bos_collapse_detected, "{report:?}");
    assert!((report.bos_top_token_share - 0.3).abs() < 1e-9);

    // Legitimate ground-truth non-alphanumeric prefix (e.g. ``` code fences
    // present in targets too) is not falsely flagged as model collapse.
    let code_fences: Vec<(u32, String)> = (0..6).map(|_| (99, "```".into())).collect();
    let targets = vec![99u32; 6];
    let report =
        detect_bos_collapse_with_targets(&code_fences, Some(&targets), DEFAULT_BOS_COLLAPSE_SHARE);
    assert!(!report.bos_collapse_detected, "{report:?}");

    // Same ``` prediction when ground-truth targets are normal prose IS flagged.
    let prose_targets = vec![10u32, 11, 12, 13, 14, 15];
    let report = detect_bos_collapse_with_targets(
        &code_fences,
        Some(&prose_targets),
        DEFAULT_BOS_COLLAPSE_SHARE,
    );
    assert!(report.bos_collapse_detected, "{report:?}");
}

#[test]
fn bos_collapse_catches_immediate_eos_and_special_tokens() {
    // Blocker #4 regression: immediate-EOS collapse onto `<|im_end|>`, `</s>`,
    // `<eos>`, `<bos>`, or custom tokenizer-marked special tokens must trigger
    // immediately while preserving raw `top_token_text` for diagnostics.
    for (id, marker) in [
        (151645u32, "<|im_end|>"),
        (2u32, "</s>"),
        (1u32, "<eos>"),
        (0u32, "<bos>"),
    ] {
        let preds: Vec<(u32, String)> = (0..5).map(|_| (id, marker.to_string())).collect();
        let report = detect_bos_collapse(&preds, DEFAULT_BOS_COLLAPSE_SHARE);
        assert!(
            report.bos_collapse_detected,
            "expected immediate-EOS/special collapse for {marker}: {report:?}"
        );
        assert!((report.bos_top_token_share - 1.0).abs() < 1e-9);
        assert_eq!(report.top_token_id, Some(id));
        assert_eq!(report.top_token_text.as_deref(), Some(marker));
    }

    // Custom tokenizer special token (not matching `<|...|>` or `</s>`) flagged
    // via `is_special_token = true` (decode(true) empty while decode(false) non-empty).
    let custom_special: Vec<FirstTokenPred> = (0..4)
        .map(|_| FirstTokenPred {
            token_id: 999,
            raw_text: "CUSTOM_END_TOKEN".to_string(),
            is_special_token: true,
        })
        .collect();
    let targets = vec![10u32, 11, 12, 13];
    let report =
        detect_bos_collapse_detailed(&custom_special, Some(&targets), DEFAULT_BOS_COLLAPSE_SHARE);
    assert!(report.bos_collapse_detected, "{report:?}");
    assert_eq!(report.top_token_text.as_deref(), Some("CUSTOM_END_TOKEN"));
}

// ---- 5. Atomic 0644 JSON & atomic directory swap ----

#[test]
fn write_json_0644_writes_atomically_with_0644_mode_and_no_leftover_temps() {
    // Blocker #2 regression: atomic temp-file + persist leaves no stray temp
    // files, overwrites an existing file cleanly, and sets exact 0644 mode.
    let dir = tempfile::tempdir().unwrap();
    let nested = dir.path().join("nested_out");
    let summary_path = nested.join(DISTILL_SUMMARY_FILENAME);

    let first = EvalTracker::new(Some(2), Some(0.05), true).into_summary(50, Some(0.42));
    write_json_0644(&summary_path, &first).unwrap();

    let second = EvalTracker::new(Some(2), Some(0.05), true).into_summary(120, Some(0.14));
    write_json_0644(&summary_path, &second).unwrap();

    let loaded: DistillSummary =
        serde_json::from_str(&fs::read_to_string(&summary_path).unwrap()).unwrap();
    assert_eq!(loaded, second);

    // Only the final file exists inside `nested` (no orphan temp files).
    let entries: Vec<_> = fs::read_dir(&nested)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(entries.len(), 1, "unexpected leftover files: {entries:?}");

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&summary_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o644, "expected 0644 mode, got {:04o}", mode);
    }
}

#[test]
fn swap_dir_atomic_replaces_existing_best_adapter_cleanly() {
    // Minor #4 regression: atomic staging swap replaces old directory and cleans up backup.
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("best_adapter");

    let stage1 = dir.path().join(".best_adapter.tmp.1");
    fs::create_dir_all(&stage1).unwrap();
    fs::write(stage1.join("marker.txt"), "step-100").unwrap();
    swap_dir_atomic(&stage1, &target, 100).unwrap();
    assert_eq!(
        fs::read_to_string(target.join("marker.txt")).unwrap(),
        "step-100"
    );
    assert!(!stage1.exists());

    let stage2 = dir.path().join(".best_adapter.tmp.2");
    fs::create_dir_all(&stage2).unwrap();
    fs::write(stage2.join("marker.txt"), "step-200").unwrap();
    swap_dir_atomic(&stage2, &target, 200).unwrap();
    assert_eq!(
        fs::read_to_string(target.join("marker.txt")).unwrap(),
        "step-200"
    );
    assert!(!stage2.exists());

    // Only `best_adapter` remains (no leftover `.old` or `.tmp` dirs).
    let names: Vec<_> = fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
        .collect();
    assert_eq!(names, vec!["best_adapter".to_string()]);
}
