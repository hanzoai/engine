//! Training safeguards for distillation and supervised fine-tuning:
//!
//! 1. **Epoch-aware step planning** (`plan_training_steps`) — derives effective
//!    optimizer steps from `target_epochs`, `train_rows`, and `batch_size`.
//! 2. **Cosine annealing LR schedule with floor** (`scheduled_lr`, `cosine_lr`) —
//!    optional linear warmup + cosine decay from `lr` down to `lr * min_lr_ratio`.
//! 3. **Held-out first-token / BOS collapse detector** (`detect_bos_collapse`) —
//!    flags greedy first-token collapse onto repeated non-alphanumeric junk
//!    tokens (e.g. `>35%` stray `"!"`) using already-computed logits (zero extra
//!    forward passes).
//! 4. **Early-stopping & best-adapter tracker** (`EvalTracker`) — tracks best
//!    `(held_out_ce, step)`, enforces patience, memorization guard
//!    (`train_ce < min_train_ce` with `< 0.005` held-out improvement), and
//!    optional BOS-collapse abort while preserving `best_adapter/`.
//! 5. **Artifact writers** (`write_json_0644`) — writes `best_adapter_meta.json`
//!    and `distill_summary.json` with explicit `0644` permissions on Unix.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Result};
use serde::{Deserialize, Serialize};

/// Maximum permitted `--target-epochs` value to guard against runaway cooking.
pub const MAX_TARGET_EPOCHS: f64 = 20.0;

/// Minimum held-out CE improvement required between consecutive evaluations to
/// prevent the `--min-train-ce` memorization guard from stopping training.
pub const MEMORIZATION_MIN_HELD_OUT_IMPROVEMENT: f64 = 0.005;

/// Default share threshold above which an identical non-alphanumeric greedy
/// first token across held-out rows is flagged as BOS / first-token collapse.
pub const DEFAULT_BOS_COLLAPSE_SHARE: f64 = 0.35;

/// Filename for best-adapter metadata inside `<out>/best_adapter/`.
pub const BEST_ADAPTER_META_FILENAME: &str = "best_adapter_meta.json";

/// Filename for the compact end-of-run summary inside `<out>/`.
pub const DISTILL_SUMMARY_FILENAME: &str = "distill_summary.json";

/// Opt-in safeguards attached to [`crate::SftConfig`] and [`crate::DistillConfig`].
///
/// Every field defaults to `None` / `false` so existing runs behave identically
/// unless new flags are explicitly enabled.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TrainingSafeguards {
    /// Target epochs over the training set (`0.0 < e <= 20.0`). When set,
    /// overrides `steps` with `ceil(train_rows * target_epochs / batch_size).max(1)`.
    pub target_epochs: Option<f64>,
    /// Optional cosine LR floor ratio (`0.0 <= r <= 1.0`). When `None`, LR
    /// remains flat at `cfg.lr` (existing behavior).
    pub min_lr_ratio: Option<f64>,
    /// Linear warmup steps before cosine decay (or before flat LR when
    /// `min_lr_ratio` is `None`). Defaults to `0`.
    pub warmup_steps: Option<usize>,
    /// Optional held-out `{prompt, completion}` JSONL path for periodic evaluation.
    pub held_out: Option<PathBuf>,
    /// Evaluate `held_out` every `N` optimizer steps (`N >= 1`).
    pub score_every: Option<usize>,
    /// Snapshot the adapter with lowest `held_out_ce` into `<out>/best_adapter/`
    /// alongside a `0644` `best_adapter_meta.json`.
    pub save_best: bool,
    /// Stop cleanly after this many consecutive `--score-every` checks without
    /// improving `best_held_out_ce`.
    pub early_stop_patience: Option<usize>,
    /// Memorization guard: if `train_ce < min_train_ce` AND `held_out_ce` did
    /// not improve by at least `0.005` since the previous check, stop cleanly
    /// with `early_stop_reason = "memorization_guard"`.
    pub min_train_ce: Option<f64>,
    /// Stop cleanly (`early_stop_reason = "bos_collapse"`) and preserve
    /// `best_adapter/` when held-out first-token collapse is detected.
    pub abort_on_bos_collapse: bool,
    /// Destination directory for `best_adapter/` when `save_best` is enabled.
    /// Set by `run_distill` to `<out>/best_adapter`; falls back to a sibling of
    /// `SftConfig::out` if unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_adapter_dir: Option<PathBuf>,
    /// Optional destination path for `distill_summary.json` (`0644`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary_path: Option<PathBuf>,
}

impl TrainingSafeguards {
    /// Validate all configured safeguard parameters fail-closed before training starts.
    pub fn validate(&self) -> Result<()> {
        if let Some(epochs) = self.target_epochs {
            validate_target_epochs(epochs)?;
        }
        if let Some(ratio) = self.min_lr_ratio {
            validate_min_lr_ratio(ratio)?;
        }
        if let Some(every) = self.score_every {
            ensure!(every >= 1, "score_every must be >= 1, got {every}");
        }
        if let Some(patience) = self.early_stop_patience {
            ensure!(
                patience >= 1,
                "early_stop_patience must be >= 1, got {patience}"
            );
        }
        if let Some(min_ce) = self.min_train_ce {
            ensure!(
                min_ce.is_finite() && min_ce > 0.0,
                "min_train_ce must be finite and > 0.0, got {min_ce}"
            );
        }
        Ok(())
    }

    /// True if any held-out safeguard flag is enabled.
    pub fn uses_held_out_guards(&self) -> bool {
        self.save_best
            || self.early_stop_patience.is_some()
            || self.min_train_ce.is_some()
            || self.abort_on_bos_collapse
    }
}

/// Resolved optimizer step count and corresponding epoch coverage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepPlan {
    pub steps: usize,
    pub effective_epochs: f64,
    pub from_target_epochs: bool,
}

/// Validate `--target-epochs`: must be finite, `> 0.0`, and `<= 20.0`.
pub fn validate_target_epochs(target_epochs: f64) -> Result<()> {
    ensure!(
        target_epochs.is_finite() && target_epochs > 0.0 && target_epochs <= MAX_TARGET_EPOCHS,
        "target_epochs must be finite, > 0.0, and <= {MAX_TARGET_EPOCHS}, got {target_epochs}"
    );
    Ok(())
}

/// Validate `--min-lr-ratio`: must be finite and within `[0.0, 1.0]`.
pub fn validate_min_lr_ratio(min_lr_ratio: f64) -> Result<()> {
    ensure!(
        min_lr_ratio.is_finite() && (0.0..=1.0).contains(&min_lr_ratio),
        "min_lr_ratio must be finite and in [0.0, 1.0], got {min_lr_ratio}"
    );
    Ok(())
}

/// Compute the effective optimizer step count from either `target_epochs` (when
/// `Some`) or the fallback `configured_steps` (when `None`).
///
/// When `target_epochs` is set:
/// `steps = ceil(train_rows * target_epochs / batch_size).max(1)`, with tiny
/// IEEE-754 decimal fuzz (`1e-9`) snapped before ceiling so exact products like
/// `100 * 1.1 / 10` yield `11` rather than `12`.
pub fn plan_training_steps(
    train_rows: usize,
    batch_size: usize,
    configured_steps: usize,
    target_epochs: Option<f64>,
) -> Result<StepPlan> {
    ensure!(train_rows >= 1, "train_rows must be >= 1, got {train_rows}");
    ensure!(batch_size >= 1, "batch_size must be >= 1, got {batch_size}");

    match target_epochs {
        Some(epochs) => {
            validate_target_epochs(epochs)?;
            let raw = (train_rows as f64 * epochs) / (batch_size as f64);
            let steps = (raw - 1e-9).ceil().max(1.0) as usize;
            let effective_epochs = (steps as f64 * batch_size as f64) / (train_rows as f64);
            Ok(StepPlan {
                steps,
                effective_epochs,
                from_target_epochs: true,
            })
        }
        None => {
            let effective_epochs =
                (configured_steps as f64 * batch_size as f64) / (train_rows as f64);
            Ok(StepPlan {
                steps: configured_steps,
                effective_epochs,
                from_target_epochs: false,
            })
        }
    }
}

/// Learning rate for 1-indexed `step` in `1..=total_steps` under linear warmup
/// + cosine annealing down to `base_lr * min_lr_ratio`.
pub fn cosine_lr(
    base_lr: f64,
    step: usize,
    total_steps: usize,
    warmup_steps: usize,
    min_lr_ratio: f64,
) -> f64 {
    if total_steps <= 1 {
        return base_lr;
    }
    let ratio = min_lr_ratio.clamp(0.0, 1.0);
    let min_lr = base_lr * ratio;
    let clamped_step = step.clamp(1, total_steps);
    let effective_warmup = warmup_steps.min(total_steps);

    if effective_warmup > 0 && clamped_step <= effective_warmup {
        return base_lr * (clamped_step as f64 / effective_warmup as f64);
    }

    let progress = if effective_warmup == 0 {
        (clamped_step - 1) as f64 / (total_steps - 1) as f64
    } else {
        let decay_steps = total_steps.saturating_sub(effective_warmup);
        if decay_steps == 0 {
            1.0
        } else {
            (clamped_step - effective_warmup) as f64 / decay_steps as f64
        }
    }
    .clamp(0.0, 1.0);

    let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
    min_lr + (base_lr - min_lr) * cosine
}

/// Resolve the learning rate for `step` using optional `min_lr_ratio` and
/// `warmup_steps`. Preserves exact flat `base_lr` when both are `None`.
pub fn scheduled_lr(
    base_lr: f64,
    step: usize,
    total_steps: usize,
    min_lr_ratio: Option<f64>,
    warmup_steps: Option<usize>,
) -> f64 {
    match (min_lr_ratio, warmup_steps) {
        (None, None) => base_lr,
        (None, Some(warmup)) => cosine_lr(base_lr, step, total_steps, warmup, 1.0),
        (Some(ratio), warmup) => cosine_lr(base_lr, step, total_steps, warmup.unwrap_or(0), ratio),
    }
}

/// Result of analyzing greedy first-predicted tokens across held-out rows.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BosCollapseReport {
    /// Fraction of held-out rows sharing the most frequent predicted first token.
    pub bos_top_token_share: f64,
    /// True when predictions collapse onto a repeated non-alphanumeric junk token.
    pub bos_collapse_detected: bool,
    /// Token id of the dominant first prediction, if any rows were evaluated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_token_id: Option<u32>,
    /// Decoded string of the dominant first prediction, if any rows were evaluated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_token_text: Option<String>,
    /// Number of rows matching `top_token_id`.
    pub top_token_count: usize,
    /// Total rows inspected.
    pub total_rows: usize,
}

/// Returns true when a decoded token contains no alphanumeric characters
/// (punctuation, stray symbols like `"!"`, pure whitespace/newlines, or empty).
pub fn is_non_alphanumeric_token(decoded: &str) -> bool {
    !decoded.chars().any(char::is_alphanumeric)
}

/// Detect whether greedy first predicted tokens across held-out rows collapse
/// onto a single repeated non-alphanumeric punctuation/junk token (e.g. `>35%`
/// of rows starting with `"!"`).
pub fn detect_bos_collapse(
    first_predictions: &[(u32, String)],
    share_threshold: f64,
) -> BosCollapseReport {
    detect_bos_collapse_with_targets(first_predictions, None, share_threshold)
}

/// Same as [`detect_bos_collapse`], additionally comparing against ground-truth
/// held-out first target tokens when available so legitimate shared prefixes
/// present in the ground-truth targets are not misclassified as model collapse.
pub fn detect_bos_collapse_with_targets(
    first_predictions: &[(u32, String)],
    first_targets: Option<&[u32]>,
    share_threshold: f64,
) -> BosCollapseReport {
    let total_rows = first_predictions.len();
    if total_rows == 0 {
        return BosCollapseReport::default();
    }

    let mut counts: BTreeMap<u32, (usize, &str)> = BTreeMap::new();
    for (tok_id, text) in first_predictions {
        counts
            .entry(*tok_id)
            .and_modify(|(c, _)| *c += 1)
            .or_insert((1, text.as_str()));
    }

    // BTreeMap iterates in ascending token_id order; pick highest count,
    // deterministically breaking ties by smallest token_id.
    let mut top_id = 0u32;
    let mut top_count = 0usize;
    let mut top_text = "";
    for (tok_id, (count, text)) in counts {
        if count > top_count {
            top_id = tok_id;
            top_count = count;
            top_text = text;
        }
    }

    let share = top_count as f64 / total_rows as f64;
    let matches_ground_truth_prefix = first_targets.is_some_and(|targets| {
        if targets.is_empty() {
            return false;
        }
        let target_matches = targets.iter().filter(|&&t| t == top_id).count();
        let target_share = target_matches as f64 / targets.len() as f64;
        target_share >= share * 0.5
    });

    let collapsed = top_count >= 2
        && share > share_threshold
        && is_non_alphanumeric_token(top_text)
        && !matches_ground_truth_prefix;

    BosCollapseReport {
        bos_top_token_share: share,
        bos_collapse_detected: collapsed,
        top_token_id: Some(top_id),
        top_token_text: Some(top_text.to_string()),
        top_token_count: top_count,
        total_rows,
    }
}

/// One periodic held-out evaluation record written to `distill_summary.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvalSnapshot {
    pub step: usize,
    pub train_ce: f64,
    pub held_out_ce: f64,
    pub held_out_top1: f64,
    pub held_out_exact: f64,
    pub bos_top_token_share: f64,
    pub bos_collapse_detected: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bos_top_token: Option<String>,
}

/// Metadata saved to `<out>/best_adapter/best_adapter_meta.json` (`0644`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BestAdapterMeta {
    pub step: usize,
    pub train_ce: f64,
    pub held_out_ce: f64,
    pub held_out_top1: f64,
    pub held_out_exact: f64,
}

impl From<&EvalSnapshot> for BestAdapterMeta {
    fn from(s: &EvalSnapshot) -> Self {
        Self {
            step: s.step,
            train_ce: s.train_ce,
            held_out_ce: s.held_out_ce,
            held_out_top1: s.held_out_top1,
            held_out_exact: s.held_out_exact,
        }
    }
}

/// Compact end-of-run summary written to `<out>/distill_summary.json` (`0644`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DistillSummary {
    pub steps_completed: usize,
    pub early_stopped: bool,
    pub early_stop_reason: Option<String>,
    pub best_step: Option<usize>,
    pub best_held_out_ce: Option<f64>,
    pub final_train_ce: Option<f64>,
    pub final_held_out_ce: Option<f64>,
    pub bos_top_token_share: Option<f64>,
    pub bos_collapse_detected: bool,
    pub eval_history: Vec<EvalSnapshot>,
}

/// Action returned by [`EvalTracker::record`] after each held-out evaluation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvalDecision {
    /// True when this step achieved a strictly better `held_out_ce` and is
    /// eligible to become the new `best_adapter/`.
    pub is_new_best: bool,
    /// Non-None when training should stop cleanly immediately after this step.
    pub stop_reason: Option<String>,
}

/// Pure state machine tracking best held-out CE, early-stop patience,
/// memorization guard, and BOS-collapse abort.
#[derive(Clone, Debug)]
pub struct EvalTracker {
    early_stop_patience: Option<usize>,
    min_train_ce: Option<f64>,
    abort_on_bos_collapse: bool,
    best_step: Option<usize>,
    best_held_out_ce: Option<f64>,
    prev_held_out_ce: Option<f64>,
    no_improve_streak: usize,
    early_stopped: bool,
    early_stop_reason: Option<String>,
    eval_history: Vec<EvalSnapshot>,
}

impl EvalTracker {
    pub fn new(
        early_stop_patience: Option<usize>,
        min_train_ce: Option<f64>,
        abort_on_bos_collapse: bool,
    ) -> Self {
        Self {
            early_stop_patience,
            min_train_ce,
            abort_on_bos_collapse,
            best_step: None,
            best_held_out_ce: None,
            prev_held_out_ce: None,
            no_improve_streak: 0,
            early_stopped: false,
            early_stop_reason: None,
            eval_history: Vec::new(),
        }
    }

    pub fn from_safeguards(cfg: &TrainingSafeguards) -> Self {
        Self::new(
            cfg.early_stop_patience,
            cfg.min_train_ce,
            cfg.abort_on_bos_collapse,
        )
    }

    pub fn best_step(&self) -> Option<usize> {
        self.best_step
    }

    pub fn best_held_out_ce(&self) -> Option<f64> {
        self.best_held_out_ce
    }

    pub fn early_stopped(&self) -> bool {
        self.early_stopped
    }

    pub fn early_stop_reason(&self) -> Option<&str> {
        self.early_stop_reason.as_deref()
    }

    pub fn eval_history(&self) -> &[EvalSnapshot] {
        &self.eval_history
    }

    /// Record a held-out evaluation snapshot and decide whether to save
    /// `best_adapter/` and/or stop training cleanly.
    pub fn record(&mut self, snapshot: EvalSnapshot) -> EvalDecision {
        // If BOS collapse abort is enabled and triggered, preserve the prior
        // healthy best_adapter/ and stop immediately.
        if self.abort_on_bos_collapse && snapshot.bos_collapse_detected {
            let reason = "bos_collapse".to_string();
            self.prev_held_out_ce = Some(snapshot.held_out_ce);
            self.eval_history.push(snapshot);
            self.early_stopped = true;
            self.early_stop_reason = Some(reason.clone());
            return EvalDecision {
                is_new_best: false,
                stop_reason: Some(reason),
            };
        }

        let improved_best = snapshot.held_out_ce.is_finite()
            && self
                .best_held_out_ce
                .is_none_or(|best| snapshot.held_out_ce < best);

        if improved_best {
            self.best_held_out_ce = Some(snapshot.held_out_ce);
            self.best_step = Some(snapshot.step);
            self.no_improve_streak = 0;
        } else {
            self.no_improve_streak += 1;
        }

        let mut stop_reason: Option<String> = None;

        // Memorization guard: train_ce below floor AND held_out_ce failed to
        // improve by at least 0.005 since the previous check.
        if let Some(min_ce) = self.min_train_ce {
            if snapshot.train_ce < min_ce {
                if let Some(prev_ce) = self.prev_held_out_ce {
                    let improvement = prev_ce - snapshot.held_out_ce;
                    if !improvement.is_finite()
                        || improvement < MEMORIZATION_MIN_HELD_OUT_IMPROVEMENT
                    {
                        stop_reason = Some("memorization_guard".to_string());
                    }
                }
            }
        }

        // Patience guard: held_out_ce failed to beat best_held_out_ce for
        // `patience` consecutive evaluations.
        if stop_reason.is_none() {
            if let Some(patience) = self.early_stop_patience {
                if patience > 0 && self.no_improve_streak >= patience {
                    stop_reason = Some("early_stop_patience".to_string());
                }
            }
        }

        self.prev_held_out_ce = Some(snapshot.held_out_ce);
        self.eval_history.push(snapshot);

        if let Some(ref reason) = stop_reason {
            self.early_stopped = true;
            self.early_stop_reason = Some(reason.clone());
        }

        EvalDecision {
            is_new_best: improved_best,
            stop_reason,
        }
    }

    /// Build the final [`DistillSummary`] snapshot at end of training.
    pub fn into_summary(
        self,
        steps_completed: usize,
        final_train_ce: Option<f64>,
    ) -> DistillSummary {
        let last = self.eval_history.last();
        let final_held_out_ce = last.map(|e| e.held_out_ce);
        let bos_top_token_share = last.map(|e| e.bos_top_token_share);
        let bos_collapse_detected = last.is_some_and(|e| e.bos_collapse_detected);
        DistillSummary {
            steps_completed,
            early_stopped: self.early_stopped,
            early_stop_reason: self.early_stop_reason,
            best_step: self.best_step,
            best_held_out_ce: self.best_held_out_ce,
            final_train_ce,
            final_held_out_ce,
            bos_top_token_share,
            bos_collapse_detected,
            eval_history: self.eval_history,
        }
    }
}

/// Serialize `value` as pretty JSON with a trailing newline and explicitly set
/// `0644` file permissions on Unix (independent of process umask).
pub fn write_json_0644<T: Serialize>(path: impl AsRef<Path>, value: &T) -> Result<()> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let payload = format!("{}\n", serde_json::to_string_pretty(value)?);
    fs::write(path, payload)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o644))?;
    }
    Ok(())
}

/// Convenience validation helper that rejects non-finite or non-positive values.
pub fn ensure_positive_lr(lr: f64) -> Result<()> {
    if !lr.is_finite() || lr <= 0.0 {
        bail!("lr must be finite and > 0.0, got {lr}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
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
        for bad in [0.0, -0.5, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 20.01] {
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
    fn cosine_lr_without_warmup_and_flat_fallback() {
        let base = 2e-4;
        // Without warmup: step 1 == base_lr, final step == base_lr * ratio.
        assert!((cosine_lr(base, 1, 50, 0, 0.1) - base).abs() < 1e-12);
        assert!((cosine_lr(base, 50, 50, 0, 0.1) - 0.1 * base).abs() < 1e-12);

        // Single-step schedule returns base_lr.
        assert!((cosine_lr(base, 1, 1, 0, 0.1) - base).abs() < 1e-12);

        // scheduled_lr with None/None stays strictly flat (backwards-compatible default).
        for step in [1, 25, 50] {
            assert!((scheduled_lr(base, step, 50, None, None) - base).abs() < 1e-12);
        }

        // Validation rejects out-of-range ratios.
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

        // Step 700 sets the best checkpoint.
        let d1 = tracker.record(snap(700, 0.35, 1.12, false));
        assert!(d1.is_new_best);
        assert_eq!(d1.stop_reason, None);

        // Step 1050 regresses (streak = 1 < 2).
        let d2 = tracker.record(snap(1050, 0.18, 1.19, false));
        assert!(!d2.is_new_best);
        assert_eq!(d2.stop_reason, None);

        // Step 1400 regresses again (streak = 2 >= 2) -> triggers patience stop.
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

        // Initial check: train_ce still above 0.05.
        let d1 = tracker.record(snap(400, 0.08, 1.20, false));
        assert!(d1.is_new_best);
        assert_eq!(d1.stop_reason, None);

        // Train CE drops below 0.05, BUT held-out improves by 0.02 (>= 0.005) -> continue!
        let d2 = tracker.record(snap(800, 0.04, 1.18, false));
        assert!(d2.is_new_best);
        assert_eq!(d2.stop_reason, None);

        // Train CE stays below 0.05 and held-out improves by only 0.002 (< 0.005) -> stop!
        let d3 = tracker.record(snap(1200, 0.03, 1.178, false));
        assert_eq!(d3.stop_reason.as_deref(), Some("memorization_guard"));
        assert!(tracker.early_stopped());
        assert_eq!(tracker.early_stop_reason(), Some("memorization_guard"));
    }

    #[test]
    fn bos_collapse_abort_stops_and_preserves_prior_best_adapter() {
        let mut tracker = EvalTracker::new(Some(5), Some(0.05), true);

        let d1 = tracker.record(snap(500, 0.30, 1.25, false));
        assert!(d1.is_new_best);
        assert_eq!(d1.stop_reason, None);

        // Even if raw held_out_ce looks slightly lower, BOS collapse abort must
        // NOT overwrite best_adapter/ and must stop immediately.
        let d2 = tracker.record(snap(1000, 0.12, 1.20, true));
        assert!(!d2.is_new_best);
        assert_eq!(d2.stop_reason.as_deref(), Some("bos_collapse"));
        assert_eq!(tracker.best_step(), Some(500));
        assert_eq!(tracker.best_held_out_ce(), Some(1.25));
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

    // ---- 5. 0644 permissions on distill_summary.json ----

    #[test]
    fn write_json_0644_writes_valid_summary_with_0644_mode() {
        let dir = tempfile::tempdir().unwrap();
        let summary_path = dir.path().join(DISTILL_SUMMARY_FILENAME);
        let tracker = EvalTracker::new(Some(2), Some(0.05), true);
        let summary = tracker.into_summary(120, Some(0.14));

        write_json_0644(&summary_path, &summary).unwrap();

        let loaded: DistillSummary =
            serde_json::from_str(&fs::read_to_string(&summary_path).unwrap()).unwrap();
        assert_eq!(loaded, summary);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&summary_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o644, "expected 0644 mode, got {:04o}", mode);
        }
    }
}
