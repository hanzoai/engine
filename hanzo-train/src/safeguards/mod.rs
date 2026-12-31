//! Training safeguards for distillation and supervised fine-tuning:
//!
//! 1. **Epoch-aware step planning** (`plan_training_steps`) — derives effective
//!    optimizer steps from `target_epochs`, `train_rows`, and `batch_size`.
//! 2. **Cosine annealing LR schedule with floor** (`scheduled_lr`, `cosine_lr`) —
//!    optional linear warmup + cosine decay from `lr` down to `lr * min_lr_ratio`.
//! 3. **Held-out first-token / BOS collapse detector** (`detect_bos_collapse`,
//!    `detect_bos_collapse_detailed`) — flags greedy first-token collapse onto
//!    repeated non-alphanumeric junk or special/EOS/BOS tokens (e.g. `>35%`
//!    stray `"!"`, `<|im_end|>`, `</s>`) using already-computed logits (zero
//!    extra forward passes).
//! 4. **Early-stopping & best-adapter tracker** (`EvalTracker`) — tracks best
//!    `(held_out_ce, step)` (unconditionally excluding BOS-collapsed or
//!    non-finite checkpoints), enforces patience, memorization guard
//!    (`train_ce < min_train_ce` with `< 0.005` held-out improvement), and
//!    optional BOS-collapse abort while preserving `best_adapter/`.
//! 5. **Atomic artifact writers** (`write_json_0644`, `swap_dir_atomic`) —
//!    writes `best_adapter_meta.json` and `distill_summary.json` atomically via
//!    `NamedTempFile` + `sync_all` + explicit `0644` permissions on Unix.

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use tempfile::NamedTempFile;

/// Maximum permitted `--target-epochs` value to guard against runaway cooking.
pub const MAX_TARGET_EPOCHS: f64 = 20.0;

/// Minimum held-out CE improvement required between consecutive evaluations to
/// prevent the `--min-train-ce` memorization guard from stopping training.
pub const MEMORIZATION_MIN_HELD_OUT_IMPROVEMENT: f64 = 0.005;

/// Default share threshold above which an identical non-content greedy first
/// token across held-out rows is flagged as BOS / first-token collapse.
pub const DEFAULT_BOS_COLLAPSE_SHARE: f64 = 0.35;

/// Filename for best-adapter metadata inside `<out>/best_adapter/`.
pub const BEST_ADAPTER_META_FILENAME: &str = "best_adapter_meta.json";

/// Filename for the compact end-of-run summary inside `<out>/`.
pub const DISTILL_SUMMARY_FILENAME: &str = "distill_summary.json";

/// Custom serde adapter that serializes finite `f64` as a JSON number and
/// non-finite `f64` (`NaN`/`±Inf`) as JSON `null`, deserializing `null` back
/// to `f64::NAN` so `distill_summary.json` always round-trips through `serde_json`.
mod json_safe_f64 {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S>(v: &f64, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        if v.is_finite() {
            serializer.serialize_f64(*v)
        } else {
            serializer.serialize_none()
        }
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<f64, D::Error>
    where
        D: Deserializer<'de>,
    {
        Ok(Option::<f64>::deserialize(deserializer)?.unwrap_or(f64::NAN))
    }
}

/// Custom serde adapter for `Option<f64>` that drops non-finite values to `null`/`None`.
mod json_safe_opt_f64 {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S>(v: &Option<f64>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match v.filter(|x| x.is_finite()) {
            Some(x) => serializer.serialize_some(&x),
            None => serializer.serialize_none(),
        }
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Option<f64>, D::Error>
    where
        D: Deserializer<'de>,
    {
        Ok(Option::<f64>::deserialize(deserializer)?.filter(|x| x.is_finite()))
    }
}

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
///
/// Safely guards non-finite `min_lr_ratio` (clamping to `0.0`) and non-finite
/// or non-positive `base_lr` (returning `0.0`) so direct library callers never
/// propagate `NaN` into optimizer updates.
pub fn cosine_lr(
    base_lr: f64,
    step: usize,
    total_steps: usize,
    warmup_steps: usize,
    min_lr_ratio: f64,
) -> f64 {
    if !base_lr.is_finite() || base_lr <= 0.0 {
        return 0.0;
    }
    if total_steps <= 1 {
        return base_lr;
    }
    let ratio = if min_lr_ratio.is_finite() {
        min_lr_ratio.clamp(0.0, 1.0)
    } else {
        0.0
    };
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

/// One held-out row's greedy first-token prediction with both raw
/// (`skip_special_tokens = false`) text for diagnostics and a flag indicating
/// whether the tokenizer marks the token as special/EOS/BOS.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FirstTokenPred {
    pub token_id: u32,
    /// Raw decoded text (`tokenizer.decode(&[token_id], false)`), preserved in
    /// `BosCollapseReport::top_token_text` for operator diagnostics.
    pub raw_text: String,
    /// True when the token is an EOS/BOS/special token (e.g. `decode(true)` is
    /// empty/whitespace while `decode(false)` is non-empty).
    pub is_special_token: bool,
}

/// Result of analyzing greedy first-predicted tokens across held-out rows.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BosCollapseReport {
    /// Fraction of held-out rows sharing the most frequent predicted first token.
    #[serde(with = "json_safe_f64")]
    pub bos_top_token_share: f64,
    /// True when predictions collapse onto a repeated non-content/junk/special token.
    pub bos_collapse_detected: bool,
    /// Token id of the dominant first prediction, if any rows were evaluated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_token_id: Option<u32>,
    /// Decoded string (`decode(&[id], false)`) of the dominant first prediction.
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

/// Returns true when `decoded` matches a common LLM special/EOS/BOS/control
/// token marker (e.g. `<|im_end|>`, `<|endoftext|>`, `</s>`, `<s>`, `<eos>`,
/// `<bos>`, `<pad>`, `<end_of_turn>`, `<start_of_turn>`).
pub fn is_special_token_marker(decoded: &str) -> bool {
    let t = decoded.trim();
    if t.is_empty() {
        return true;
    }
    if t.starts_with("<|") && t.ends_with("|>") && t.len() >= 4 {
        return true;
    }
    matches!(
        t.to_ascii_lowercase().as_str(),
        "</s>"
            | "<s>"
            | "<eos>"
            | "<bos>"
            | "<pad>"
            | "<unk>"
            | "<end_of_turn>"
            | "<start_of_turn>"
            | "[eos]"
            | "[bos]"
            | "[pad]"
            | "[cls]"
            | "[sep]"
    )
}

/// Returns true when a token is a collapsible non-content token: either
/// non-alphanumeric punctuation/junk, a common special/EOS/BOS marker, or
/// explicitly marked special by the tokenizer (`is_special_token == true`).
pub fn is_collapsible_non_content_token(raw_text: &str, is_special_token: bool) -> bool {
    is_special_token || is_non_alphanumeric_token(raw_text) || is_special_token_marker(raw_text)
}

/// Detect whether greedy first predicted tokens across held-out rows collapse
/// onto a single repeated non-content/junk/special token (e.g. `>35%` of rows
/// starting with `"!"`, `<|im_end|>`, or `</s>`).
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
    let detailed: Vec<FirstTokenPred> = first_predictions
        .iter()
        .map(|(id, raw)| FirstTokenPred {
            token_id: *id,
            raw_text: raw.clone(),
            is_special_token: false,
        })
        .collect();
    detect_bos_collapse_detailed(&detailed, first_targets, share_threshold)
}

/// Full BOS / first-token collapse detector accepting tokenizer-level
/// `is_special_token` classification alongside `raw_text` (`decode(false)`).
pub fn detect_bos_collapse_detailed(
    first_predictions: &[FirstTokenPred],
    first_targets: Option<&[u32]>,
    share_threshold: f64,
) -> BosCollapseReport {
    let total_rows = first_predictions.len();
    if total_rows == 0 {
        return BosCollapseReport::default();
    }

    let mut counts: BTreeMap<u32, (usize, &str, bool)> = BTreeMap::new();
    for pred in first_predictions {
        counts
            .entry(pred.token_id)
            .and_modify(|(c, _, is_sp)| {
                *c += 1;
                *is_sp |= pred.is_special_token;
            })
            .or_insert((1, pred.raw_text.as_str(), pred.is_special_token));
    }

    // BTreeMap iterates in ascending token_id order; pick highest count,
    // deterministically breaking ties by smallest token_id.
    let mut top_id = 0u32;
    let mut top_count = 0usize;
    let mut top_text = "";
    let mut top_is_special = false;
    for (tok_id, (count, text, is_sp)) in counts {
        if count > top_count {
            top_id = tok_id;
            top_count = count;
            top_text = text;
            top_is_special = is_sp;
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
        && is_collapsible_non_content_token(top_text, top_is_special)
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
    #[serde(with = "json_safe_f64")]
    pub train_ce: f64,
    #[serde(with = "json_safe_f64")]
    pub held_out_ce: f64,
    #[serde(with = "json_safe_f64")]
    pub held_out_top1: f64,
    #[serde(with = "json_safe_f64")]
    pub held_out_exact: f64,
    #[serde(with = "json_safe_f64")]
    pub bos_top_token_share: f64,
    pub bos_collapse_detected: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bos_top_token: Option<String>,
}

/// Metadata saved to `<out>/best_adapter/best_adapter_meta.json` (`0644`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BestAdapterMeta {
    pub step: usize,
    #[serde(with = "json_safe_f64")]
    pub train_ce: f64,
    #[serde(with = "json_safe_f64")]
    pub held_out_ce: f64,
    #[serde(with = "json_safe_f64")]
    pub held_out_top1: f64,
    #[serde(with = "json_safe_f64")]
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
    #[serde(with = "json_safe_opt_f64")]
    pub best_held_out_ce: Option<f64>,
    #[serde(with = "json_safe_opt_f64")]
    pub final_train_ce: Option<f64>,
    #[serde(with = "json_safe_opt_f64")]
    pub final_held_out_ce: Option<f64>,
    #[serde(with = "json_safe_opt_f64")]
    pub bos_top_token_share: Option<f64>,
    pub bos_collapse_detected: bool,
    pub eval_history: Vec<EvalSnapshot>,
}

/// Action returned by [`EvalTracker::record`] after each held-out evaluation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvalDecision {
    /// True when this step achieved a strictly better finite `held_out_ce`,
    /// did not exhibit BOS collapse, and is eligible for `best_adapter/`.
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
            if snapshot.held_out_ce.is_finite() {
                self.prev_held_out_ce = Some(snapshot.held_out_ce);
            }
            self.eval_history.push(snapshot);
            self.early_stopped = true;
            self.early_stop_reason = Some(reason.clone());
            return EvalDecision {
                is_new_best: false,
                stop_reason: Some(reason),
            };
        }

        // Unconditionally refuse to promote a BOS-collapsed or non-finite
        // checkpoint into `best_adapter/`, even when `abort_on_bos_collapse` is false.
        let improved_best = !snapshot.bos_collapse_detected
            && snapshot.held_out_ce.is_finite()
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

        // Memorization guard: require finite `train_ce < min_ce` AND held-out
        // improvement < 0.005 since the last valid finite check.
        if let Some(min_ce) = self.min_train_ce {
            if snapshot.train_ce.is_finite() && snapshot.train_ce < min_ce {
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

        // Only advance `prev_held_out_ce` on finite observations so a transient
        // NaN/Inf spike never poisons future finite recovery steps.
        if snapshot.held_out_ce.is_finite() {
            self.prev_held_out_ce = Some(snapshot.held_out_ce);
        }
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
        let final_held_out_ce = last.map(|e| e.held_out_ce).filter(|v| v.is_finite());
        let bos_top_token_share = last
            .map(|e| e.bos_top_token_share)
            .filter(|v| v.is_finite());
        let bos_collapse_detected = last.is_some_and(|e| e.bos_collapse_detected);
        DistillSummary {
            steps_completed,
            early_stopped: self.early_stopped,
            early_stop_reason: self.early_stop_reason,
            best_step: self.best_step,
            best_held_out_ce: self.best_held_out_ce.filter(|v| v.is_finite()),
            final_train_ce: final_train_ce.filter(|v| v.is_finite()),
            final_held_out_ce,
            bos_top_token_share,
            bos_collapse_detected,
            eval_history: self.eval_history,
        }
    }
}

/// Atomically serialize `value` as pretty JSON with a trailing newline into
/// `path`: writes to a sibling [`NamedTempFile`], sets explicit `0644`
/// permissions on Unix, calls `sync_all()`, and atomically `persist()`s over
/// `path` so readers never observe partial JSON or restrictive `0600` modes.
pub fn write_json_0644<T: Serialize>(path: impl AsRef<Path>, value: &T) -> Result<()> {
    let path = path.as_ref();
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => {
            if !p.exists() {
                fs::create_dir_all(p)?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    fs::set_permissions(p, fs::Permissions::from_mode(0o755))?;
                }
            }
            p
        }
        _ => Path::new("."),
    };

    let payload = format!("{}\n", serde_json::to_string_pretty(value)?);
    let mut tmp = NamedTempFile::new_in(parent)
        .with_context(|| format!("failed to create temp file in {}", parent.display()))?;
    tmp.as_file_mut().write_all(payload.as_bytes())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(tmp.path(), fs::Permissions::from_mode(0o644))?;
    }
    tmp.as_file().sync_all()?;
    tmp.persist(path)
        .map_err(|e| anyhow::anyhow!("failed to persist {}: {}", path.display(), e.error))?;
    Ok(())
}

/// Atomically replace `target_dir` with a fully-populated sibling `staging_dir`.
///
/// If `target_dir` already exists, it is moved aside to a sibling backup before
/// promoting `staging_dir`, and restored if promotion fails — so a crash or
/// error mid-save never corrupts an existing healthy `best_adapter/`.
pub fn swap_dir_atomic(staging_dir: &Path, target_dir: &Path, step: usize) -> Result<()> {
    let parent = target_dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let base_name = target_dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("best_adapter");

    if target_dir.exists() {
        let backup = parent.join(format!(".{base_name}.old.{}.{step}", std::process::id()));
        if backup.exists() {
            let _ = fs::remove_dir_all(&backup);
        }
        fs::rename(target_dir, &backup).with_context(|| {
            format!(
                "failed to rotate previous {} -> {}",
                target_dir.display(),
                backup.display()
            )
        })?;
        if let Err(err) = fs::rename(staging_dir, target_dir) {
            let _ = fs::rename(&backup, target_dir);
            let _ = fs::remove_dir_all(staging_dir);
            return Err(err).with_context(|| {
                format!(
                    "failed to promote {} -> {}",
                    staging_dir.display(),
                    target_dir.display()
                )
            });
        }
        let _ = fs::remove_dir_all(&backup);
    } else {
        fs::rename(staging_dir, target_dir).with_context(|| {
            format!(
                "failed to promote {} -> {}",
                staging_dir.display(),
                target_dir.display()
            )
        })?;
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
mod tests;
