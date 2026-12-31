//! Recurrent multi-pass execution of a contiguous layer span ("loop in the middle").
//!
//! A decoder runs `prelude | span | coda`. With `T` passes the span runs `T` times over the same
//! tokens: pass 0 is the stock network; pass `p >= 1` re-enters the span from the prelude's output
//! (the *anchor*) and the previous pass's exit state, through a [`Mixer`].
//!
//! The model owns norms, attention, residuals and recurrent state. This module owns what is the
//! same for every model:
//!
//! - [`Passes`]: the request parameter (`1`, `2`, `3`, `auto`) and its resolution.
//! - [`Unroll`]: the cache layout. Pass 0 uses the stock layer indices; pass `p >= 1` gets its own
//!   bank of cache layers appended after them, so each pass keeps independent KV and recurrent
//!   state and no token is ever inserted twice into one cache.
//! - [`Mixer`]: how a pass enters the span, what it carries into individual layers, how much of
//!   the span's exit state it writes, and any router bias. [`LowRank`] is the generic single-stream mixer.
//! - [`run`]: the pass loop. With one pass it calls the layers and nothing else: the mixer, its
//!   norms included, is bypassed, so `T = 1` is bit-exact with a model that has no recurrence.

use hanzo_ml::{DType, Device, Result, Tensor, D};
use serde::{Deserialize, Serialize};

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::time::Instant;

pub mod adaptive_depth;
pub use adaptive_depth::{
    run_with_prefix_register_adaptive, AdaptiveDepthConfig, AdaptiveDepthController,
    AdaptiveDepthMetrics, AdaptiveDepthStats, ConvergenceSample, HaltReason, HopDecision,
    LatentConvergenceGate, LoopKvCache, DEFAULT_ADAPTIVE_COSINE_THRESHOLD,
    DEFAULT_ADAPTIVE_MAX_HOPS, DEFAULT_ADAPTIVE_MIN_HOPS, DEFAULT_ADAPTIVE_PATIENCE,
    DEFAULT_ADAPTIVE_REL_DELTA_THRESHOLD, DEFAULT_ADAPTIVE_REQUIRE_BOTH, ENV_ADAPTIVE_COSINE,
    ENV_ADAPTIVE_DEPTH, ENV_ADAPTIVE_MAX_HOPS, ENV_ADAPTIVE_MIN_HOPS, ENV_ADAPTIVE_REL_DELTA,
    MAX_ADAPTIVE_HOPS,
};

/// Default relative L2 state shift (`||s_p - s_{p-1}|| / ||s_p||`) at or below which
/// `passes="auto"` / `loop_mode="adaptive"` halts early.
/// Overridable via `ENGINE_ZEN7_LOOP_EPSILON` or `ENGINE_ZEN7_AUTO_HALT_DELTA_RMS`.
pub const DEFAULT_AUTO_HALT_DELTA_RMS: f32 = 0.08;

/// Default convergence epsilon for `loop_mode=adaptive` (`ENGINE_ZEN7_LOOP_EPSILON`).
pub const DEFAULT_ADAPTIVE_LOOP_EPSILON: f32 = DEFAULT_AUTO_HALT_DELTA_RMS;

/// Execution mode for Zen 7's recurrent loop (`layers 12..28`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LoopMode {
    /// Fixed pass depth per request (`passes=1..=max` or prefill-only `passes="auto"`).
    #[default]
    Fixed,
    /// Adaptive latent recurrence: gates passes `1..=max_passes` via on-device hidden-state
    /// residual convergence (`||h_p - h_{p-1}|| / ||h_p||`) and/or logit entropy/margin so
    /// easy/boilerplate tokens exit early at 1 pass (`exit_reason="adaptive_converged"`) while
    /// hard reasoning tokens automatically run `2..=max_passes` passes.
    Adaptive,
}

impl LoopMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::Adaptive => "adaptive",
        }
    }
}

impl std::fmt::Display for LoopMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for LoopMode {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fixed" => Ok(Self::Fixed),
            "adaptive" => Ok(Self::Adaptive),
            other => Err(format!(
                "`loop_mode` must be `fixed` or `adaptive`, got `{other}`"
            )),
        }
    }
}

/// Process-wide loop mode configured via `--loop-mode` (`0` = unset, defer to env;
/// `1` = `Fixed`; `2` = `Adaptive`).
static SERVED_LOOP_MODE: AtomicU8 = AtomicU8::new(0);

/// Configure the process-wide loop mode (called by `--loop-mode fixed|adaptive`).
pub fn set_loop_mode(mode: LoopMode) {
    let encoded = match mode {
        LoopMode::Fixed => 1,
        LoopMode::Adaptive => 2,
    };
    SERVED_LOOP_MODE.store(encoded, Ordering::Relaxed);
}

/// Active loop mode: `--loop-mode` CLI flag takes precedence, then `ENGINE_ZEN7_LOOP_MODE`,
/// defaulting to [`LoopMode::Fixed`].
pub fn loop_mode() -> LoopMode {
    match SERVED_LOOP_MODE.load(Ordering::Relaxed) {
        1 => LoopMode::Fixed,
        2 => LoopMode::Adaptive,
        _ => std::env::var("ENGINE_ZEN7_LOOP_MODE")
            .ok()
            .and_then(|v| v.parse::<LoopMode>().ok())
            .unwrap_or(LoopMode::Fixed),
    }
}

fn parse_env_f32(name: &str) -> Option<f32> {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
}

/// Active convergence epsilon for `loop_mode=adaptive` (`ENGINE_ZEN7_LOOP_EPSILON`,
/// falling back to `ENGINE_ZEN7_AUTO_HALT_DELTA_RMS`, then [`DEFAULT_ADAPTIVE_LOOP_EPSILON`]).
pub fn adaptive_loop_epsilon() -> f32 {
    parse_env_f32("ENGINE_ZEN7_LOOP_EPSILON")
        .or_else(|| parse_env_f32("ENGINE_ZEN7_AUTO_HALT_DELTA_RMS"))
        .unwrap_or(DEFAULT_ADAPTIVE_LOOP_EPSILON)
}

/// Active convergence threshold for `passes="auto"` early-exit halting.
pub fn auto_halt_threshold() -> f32 {
    adaptive_loop_epsilon()
}

/// Gate configuration for adaptive latent recurrence across passes `1..=max_passes`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdaptiveGateConfig {
    /// Relative hidden-state residual threshold `||h_p - h_{p-1}||_2 / (||h_p||_2 + eps)`.
    pub epsilon: f32,
    /// When `true` (`LoopMode::Adaptive`), evaluate `||h_0 - anchor||_2 / (||h_0||_2 + eps)`
    /// right after pass 0 so easy/boilerplate tokens exit early at 1 pass.
    pub allow_pass0_exit: bool,
    /// Optional top1-top2 logit margin threshold at or above which a token is high-confidence
    /// enough to exit early (`ENGINE_ZEN7_LOOP_MARGIN`).
    pub logit_margin_threshold: Option<f32>,
    /// Optional softmax entropy threshold (nats) at or below which a token is high-confidence
    /// enough to exit early (`ENGINE_ZEN7_LOOP_ENTROPY`).
    pub logit_entropy_threshold: Option<f32>,
}

impl AdaptiveGateConfig {
    /// Standard adaptive gate with pass-0 early exit enabled.
    pub fn adaptive(epsilon: f32) -> Self {
        Self {
            epsilon,
            allow_pass0_exit: true,
            logit_margin_threshold: None,
            logit_entropy_threshold: None,
        }
    }

    /// Legacy `passes="auto"` gate (pass >= 1 convergence only, no pass-0 exit).
    pub fn legacy_auto(epsilon: f32) -> Self {
        Self {
            epsilon,
            allow_pass0_exit: false,
            logit_margin_threshold: None,
            logit_entropy_threshold: None,
        }
    }

    /// Build an adaptive gate from an [`crate::policy::InferencePolicy`] when `early_halt_rms`
    /// is configured, honoring `allow_pass0_exit` for pass-0 vs pass >= 1 halting.
    pub fn from_policy(
        policy: &crate::policy::InferencePolicy,
        allow_pass0_exit: bool,
    ) -> Option<Self> {
        policy.early_halt_rms.map(|epsilon| Self {
            epsilon,
            allow_pass0_exit,
            logit_margin_threshold: None,
            logit_entropy_threshold: None,
        })
    }

    /// Build an adaptive gate from process environment variables:
    /// `ENGINE_ZEN7_LOOP_EPSILON` (or `ENGINE_ZEN7_AUTO_HALT_DELTA_RMS`),
    /// optional `ENGINE_ZEN7_LOOP_MARGIN`, optional `ENGINE_ZEN7_LOOP_ENTROPY`.
    pub fn from_env() -> Self {
        Self {
            epsilon: adaptive_loop_epsilon(),
            allow_pass0_exit: true,
            logit_margin_threshold: parse_env_f32("ENGINE_ZEN7_LOOP_MARGIN"),
            logit_entropy_threshold: parse_env_f32("ENGINE_ZEN7_LOOP_ENTROPY"),
        }
    }

    /// Decide whether the current 0-indexed `pass` (out of `total_passes`) should halt early.
    pub fn should_exit_early(
        &self,
        pass: usize,
        total_passes: usize,
        delta_rms: Option<f32>,
        logit_margin: Option<f32>,
        logit_entropy: Option<f32>,
    ) -> bool {
        if pass + 1 >= total_passes {
            return false;
        }
        if pass == 0 && !self.allow_pass0_exit {
            return false;
        }
        if let Some(d) = delta_rms {
            if d.is_finite() && d <= self.epsilon {
                return true;
            }
        }
        if let (Some(min_margin), Some(margin)) = (self.logit_margin_threshold, logit_margin) {
            if margin.is_finite() && margin >= min_margin {
                return true;
            }
        }
        if let (Some(max_entropy), Some(entropy)) = (self.logit_entropy_threshold, logit_entropy) {
            if entropy.is_finite() && entropy <= max_entropy {
                return true;
            }
        }
        false
    }
}

/// Whether `reasoning_effort` implicitly selects a multi-pass loop count when explicit `passes`
/// is omitted. Defaults to `true` on looped Zen 7 checkpoints (`low=1, medium=2, high=3, xhigh=9`,
/// clamped to the server's max passes); opt out with `ENGINE_ZEN7_EFFORT_LOOPS=0`.
pub fn effort_loops_enabled() -> bool {
    std::env::var("ENGINE_ZEN7_EFFORT_LOOPS")
        .ok()
        .map(|v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            )
        })
        .unwrap_or(true)
}

/// Pass cap for `passes="auto"`: defaults to the checkpoint's trained pass count (clamped to
/// `1..=max`) so auto early-exit never overshoots into untrained extrapolated passes unless
/// explicitly raised via `ENGINE_ZEN7_AUTO_MAX_PASSES`.
pub fn auto_max_passes(trained: usize, max: usize) -> usize {
    let ceiling = max.max(1);
    let default_cap = trained.clamp(1, ceiling);
    std::env::var("ENGINE_ZEN7_AUTO_MAX_PASSES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .map(|n| n.min(ceiling))
        .unwrap_or(default_cap)
}

/// Per-lap observability statistics for one pass of a looped span.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[cfg_attr(feature = "pyo3_macros", pyo3::pyclass(get_all))]
pub struct LapStat {
    /// 0-indexed pass number (`0` = stock span pass, `1..` = recurrent refinement laps).
    pub pass: usize,
    /// Mean relative L2 state shift `||s_p - s_{p-1}||_2 / (||s_p||_2 + eps)` (`None` for pass 0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delta_rms: Option<f32>,
    /// Mean cosine similarity between `s_{p-1}` and `s_p` (`None` for pass 0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cosine_sim: Option<f32>,
    /// Cumulative wall-clock duration spent in this pass across all observed steps (ms).
    pub duration_ms: f32,
}

/// Canonical lowercase backend identifier for a `hanzo_ml::Device`.
pub fn device_backend_name(dev: &Device) -> &'static str {
    if dev.is_cuda() {
        "cuda"
    } else if dev.is_metal() {
        "metal"
    } else if dev.is_rocm() {
        "rocm"
    } else if dev.is_vulkan() {
        "vulkan"
    } else if dev.is_cpu() {
        "cpu"
    } else {
        "unknown"
    }
}

/// Request-scoped per-lap loop telemetry attached to `Usage` and surfaced in `timings.loop`.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[cfg_attr(feature = "pyo3_macros", pyo3::pyclass(get_all))]
pub struct LoopTelemetry {
    /// Execution backend that served the request (`"cuda"`, `"metal"`, `"rocm"`, `"vulkan"`, `"cpu"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    /// Active loop mode (`"fixed"` or `"adaptive"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_mode: Option<String>,
    /// The most passes the request may run: the fixed count, or the Auto/Adaptive ceiling.
    pub passes_requested: usize,
    /// Whether the request asked for `passes="auto"` / adaptive recurrence.
    pub auto: bool,
    /// The depth the sequence runs at after the last step: `passes_requested` for a fixed
    /// request, what Auto/Adaptive settled on after a halt.
    pub passes_selected: usize,
    /// Laps the last forward step executed.
    pub passes_executed: usize,
    /// Mean passes executed per forward step across the request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub avg_passes: Option<f32>,
    /// Maximum passes executed on any single forward step across the request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_passes_executed: Option<usize>,
    /// Peak physical depth of the batch, including laps used only by another row.
    /// Per-request depths and lap statistics above track the selected row's work.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_batch_passes_executed: Option<usize>,
    /// Fraction of observed forward steps that exited before `passes_requested` (`0.0..=1.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub early_exit_rate: Option<f32>,
    /// Whether `passes="auto"` or `loop_mode="adaptive"` halted before reaching `passes_requested`.
    pub halted_early: bool,
    /// Explicit reason the recurrent loop exited or settled at `passes_selected`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_reason: Option<String>,
    /// Convergence threshold used when `auto == true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub halt_threshold: Option<f32>,
    /// The `delta_rms` observed on the lap that triggered an Auto/Adaptive halt.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub halt_delta_rms: Option<f32>,
    /// Number of trained passes in the attached loop checkpoint (e.g. `3`; passes above this are
    /// fixed-point extrapolations).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trained_passes: Option<usize>,
    /// Number of forward steps (prefill + decode) aggregated into `laps`.
    pub steps: usize,
    /// Cumulative passes executed across all `steps` (used to compute `avg_passes`).
    #[serde(default)]
    pub total_passes_executed: usize,
    /// Count of forward steps that exited early (`passes_executed < passes_requested`).
    #[serde(default)]
    pub early_exit_steps: usize,
    /// Aggregated per-lap metrics (pass 0..passes_executed).
    pub laps: Vec<LapStat>,
    /// Conservative selective `L=1 -> L=2` adaptive escalation record when invoked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selective_escalation: Option<crate::models::zen7_loop::EscalationTelemetryRecord>,
}

impl LoopTelemetry {
    /// Merge one forward step's lap trace into this request's cumulative telemetry.
    pub fn merge_step(
        &mut self,
        step: &StepLapTrace,
        requested: usize,
        selected: usize,
        auto: bool,
    ) {
        self.merge_batch_step(step, requested, selected, auto, requested);
    }

    pub(crate) fn merge_batch_step(
        &mut self,
        step: &StepLapTrace,
        requested: usize,
        selected: usize,
        auto: bool,
        batch_depth: usize,
    ) {
        // A shared recurrence runs to the deepest row, then selects a state per
        // row. Only narrow telemetry if a deeper peer explains the extra laps.
        // A single-row overrun or a malformed trace must remain observable.
        let shared = batch_depth > requested
            && step.passes_requested == batch_depth
            && step.passes_executed <= batch_depth;
        let executed = if shared {
            requested.min(step.passes_executed)
        } else {
            step.passes_executed
        };
        // An explicitly single-pass row cannot have adaptively recurred
        // just because a deeper peer used adaptive execution in its own laps.
        let peer_only = shared && !auto && requested == 1 && executed == 1;
        let adaptive_mode = step.adaptive_mode && !peer_only;
        let halt_threshold = if peer_only { None } else { step.halt_threshold };
        self.max_batch_passes_executed = Some(
            self.max_batch_passes_executed
                .unwrap_or(0)
                .max(step.passes_executed),
        );
        if self.steps == 0 {
            self.passes_requested = requested;
            self.auto = auto;
            self.halt_threshold = halt_threshold;
            self.trained_passes = step.trained_passes;
            self.loop_mode = Some(
                if adaptive_mode {
                    LoopMode::Adaptive
                } else {
                    LoopMode::Fixed
                }
                .as_str()
                .to_string(),
            );
        } else {
            if self.trained_passes.is_none() {
                self.trained_passes = step.trained_passes;
            }
            if adaptive_mode {
                self.loop_mode = Some(LoopMode::Adaptive.as_str().to_string());
            }
            if self.halt_threshold.is_none() {
                self.halt_threshold = halt_threshold;
            }
        }
        self.passes_selected = selected;
        self.passes_executed = executed;
        let halted = step.halted_early && (!shared || executed < requested);
        if halted && self.halt_delta_rms.is_none() {
            self.halt_delta_rms = step.laps.last().and_then(|l| l.delta_rms);
        }
        let step_exited_early =
            halted || (self.passes_requested > 1 && executed < self.passes_requested);
        self.halted_early |= halted;

        let prev_steps = self.steps as f32;
        self.steps += 1;
        let new_steps = self.steps as f32;

        self.total_passes_executed = self.total_passes_executed.saturating_add(executed);
        if step_exited_early {
            self.early_exit_steps = self.early_exit_steps.saturating_add(1);
        }
        self.max_passes_executed = Some(self.max_passes_executed.unwrap_or(0).max(executed));
        self.avg_passes = Some(self.total_passes_executed as f32 / new_steps);
        self.early_exit_rate = Some(self.early_exit_steps as f32 / new_steps);

        let is_adaptive = self.loop_mode.as_deref() == Some("adaptive");
        self.exit_reason = Some(
            if is_adaptive && (self.halted_early || self.early_exit_steps > 0) {
                "adaptive_converged"
            } else if is_adaptive {
                "adaptive_max_passes"
            } else if auto && self.halted_early {
                "auto_converged_delta_rms"
            } else if auto {
                "auto_cap_reached"
            } else if self.passes_requested <= 1 {
                "single_pass_default"
            } else {
                "fixed_depth"
            }
            .to_string(),
        );

        for lap in &step.laps {
            if shared && lap.pass >= executed {
                continue;
            }
            if let Some(existing) = self.laps.iter_mut().find(|l| l.pass == lap.pass) {
                existing.duration_ms += lap.duration_ms;
                if let Some(d) = lap.delta_rms {
                    existing.delta_rms = Some(match existing.delta_rms {
                        Some(prev) => (prev * prev_steps + d) / new_steps,
                        None => d,
                    });
                }
                if let Some(c) = lap.cosine_sim {
                    existing.cosine_sim = Some(match existing.cosine_sim {
                        Some(prev) => (prev * prev_steps + c) / new_steps,
                        None => c,
                    });
                }
            } else {
                self.laps.push(lap.clone());
            }
        }
        self.laps.sort_by_key(|l| l.pass);
    }
}

/// Single forward-step lap trace emitted by [`run_observed`] and consumed by `finish_forward_step`.
#[derive(Clone, Debug, Default)]
pub struct StepLapTrace {
    pub passes_requested: usize,
    pub passes_executed: usize,
    pub halted_early: bool,
    pub adaptive_mode: bool,
    pub halt_threshold: Option<f32>,
    pub trained_passes: Option<usize>,
    pub laps: Vec<LapStat>,
}

/// Process-wide Prometheus counters for looped execution and adaptive halting.
pub struct LapMetrics {
    laps_executed: AtomicU64,
    auto_requests: AtomicU64,
    auto_halted_early: AtomicU64,
    auto_laps_saved: AtomicU64,
}

pub static LAP_METRICS: LapMetrics = LapMetrics {
    laps_executed: AtomicU64::new(0),
    auto_requests: AtomicU64::new(0),
    auto_halted_early: AtomicU64::new(0),
    auto_laps_saved: AtomicU64::new(0),
};

impl LapMetrics {
    pub fn record_laps(&self, n: u64) {
        self.laps_executed.fetch_add(n, Ordering::Relaxed);
    }

    pub fn record_auto_request(&self) {
        self.auto_requests.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_early_halt(&self, laps_saved: u64) {
        self.auto_halted_early.fetch_add(1, Ordering::Relaxed);
        self.auto_laps_saved
            .fetch_add(laps_saved, Ordering::Relaxed);
    }

    /// `[laps_executed, auto_requests, auto_halted_early, auto_laps_saved]`.
    pub fn snapshot(&self) -> [u64; 4] {
        [
            self.laps_executed.load(Ordering::Relaxed),
            self.auto_requests.load(Ordering::Relaxed),
            self.auto_halted_early.load(Ordering::Relaxed),
            self.auto_laps_saved.load(Ordering::Relaxed),
        ]
    }
}

thread_local! {
    static STEP_AUTO_HALT: Cell<bool> = const { Cell::new(false) };
    static STEP_LOOP_MODE: Cell<LoopMode> = const { Cell::new(LoopMode::Fixed) };
    static STEP_OBSERVE: Cell<bool> = const { Cell::new(true) };
    static STEP_LAP_TRACE: RefCell<Option<StepLapTrace>> = const { RefCell::new(None) };
}

/// RAII guard that disables per-lap host readbacks (`state_convergence`) during CUDA graph
/// capture so stream capture never fails on DtoH scalar syncs, restoring the prior state on drop.
pub(crate) struct CaptureObserveGuard {
    prev_observe: bool,
    prev_auto_halt: bool,
}

impl Drop for CaptureObserveGuard {
    fn drop(&mut self) {
        STEP_OBSERVE.with(|c| c.set(self.prev_observe));
        STEP_AUTO_HALT.with(|c| c.set(self.prev_auto_halt));
    }
}

/// Suppress host-side lap convergence observations and auto-halting for the duration of a CUDA
/// graph capture call.
pub(crate) fn suppress_observation_for_capture() -> CaptureObserveGuard {
    let prev_observe = STEP_OBSERVE.with(|c| c.replace(false));
    let prev_auto_halt = STEP_AUTO_HALT.with(|c| c.replace(false));
    CaptureObserveGuard {
        prev_observe,
        prev_auto_halt,
    }
}

/// Whether per-lap host convergence observations (`delta_rms`, `cosine_sim`) are permitted in the
/// current forward step (`false` during CUDA graph capture).
pub(crate) fn step_observe() -> bool {
    STEP_OBSERVE.with(|c| c.get())
}

/// Configure whether the current forward step allows `passes="auto"` / `loop_mode="adaptive"`
/// convergence early exit, clearing any stale trace from a prior step.
pub(crate) fn begin_step_observation_with_mode(allow_auto_halt: bool, mode: LoopMode) {
    STEP_AUTO_HALT.with(|c| c.set(allow_auto_halt));
    STEP_LOOP_MODE.with(|c| c.set(mode));
    STEP_OBSERVE.with(|c| c.set(true));
    STEP_LAP_TRACE.with(|t| *t.borrow_mut() = None);
}

/// Configure whether the current forward step allows `passes="auto"` convergence early exit,
/// clearing any stale trace from a prior step.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn begin_step_observation(allow_auto_halt: bool) {
    begin_step_observation_with_mode(allow_auto_halt, LoopMode::Fixed);
}

/// Active loop mode for the current forward step.
pub(crate) fn step_loop_mode() -> LoopMode {
    STEP_LOOP_MODE.with(|c| c.get())
}

/// Whether the current forward step may halt early under `passes="auto"` or `loop_mode="adaptive"`.
pub(crate) fn step_auto_halt() -> bool {
    STEP_AUTO_HALT.with(|c| c.get())
}

/// Store the current forward step's lap trace for `finish_forward_step`.
pub(crate) fn record_step_trace(trace: StepLapTrace) {
    STEP_LAP_TRACE.with(|t| *t.borrow_mut() = Some(trace));
}

/// Take the current forward step's lap trace (and reset auto-halt flag).
pub(crate) fn take_step_trace() -> Option<StepLapTrace> {
    STEP_AUTO_HALT.with(|c| c.set(false));
    STEP_LOOP_MODE.with(|c| c.set(LoopMode::Fixed));
    STEP_LAP_TRACE.with(|t| t.borrow_mut().take())
}

static SERVED: AtomicUsize = AtomicUsize::new(0);

/// The pass count a server serves by default and at most (`--num-loops`); 0 leaves it to the
/// environment.
pub fn serve_passes(n: usize) {
    SERVED.store(n, Ordering::Relaxed);
}

pub(crate) fn served_passes() -> Option<usize> {
    Some(SERVED.load(Ordering::Relaxed)).filter(|n| *n > 0)
}

/// Decoder-layer executions, in layer-tokens (one layer over one token), by where they ran and what
/// the layer is. Counted where the layers run, so a pass a batch's other row asked for is counted.
pub struct Work {
    counts: [AtomicU64; 4],
}

/// Where a layer ran: the stock network, or a pass of a looped span beyond the first.
#[derive(Clone, Copy)]
pub enum Where {
    Stock = 0,
    Extra = 2,
}

/// What a layer is, for its cost: linear-attention and attention layers differ.
#[derive(Clone, Copy)]
pub enum Kind {
    Recurrent = 0,
    Attention = 1,
}

pub static WORK: Work = Work {
    counts: [
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    ],
};

impl Work {
    pub fn add(&self, at: Where, kind: Kind, layer_tokens: u64) {
        self.counts[at as usize + kind as usize].fetch_add(layer_tokens, Ordering::Relaxed);
    }

    /// `[stock recurrent, stock attention, extra-pass recurrent, extra-pass attention]`.
    pub fn snapshot(&self) -> [u64; 4] {
        std::array::from_fn(|i| self.counts[i].load(Ordering::Relaxed))
    }
}

/// RMS epsilon of [`rms_match`].
pub const RMS_EPS: f64 = 1e-6;

/// The `passes` request parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "PassesRepr", into = "PassesRepr")]
pub enum Passes {
    Count(usize),
    /// Prefill convergence-gated pass selection (`passes="auto"`).
    Auto,
    /// Adaptive residual/entropy-gated latent recurrence (`passes="adaptive"`), allowing
    /// easy/boilerplate tokens to exit early at 1 pass while hard reasoning tokens run
    /// `2..=max_passes`.
    Adaptive,
}

#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum PassesRepr {
    Count(usize),
    Word(String),
}

impl TryFrom<PassesRepr> for Passes {
    type Error = String;
    fn try_from(r: PassesRepr) -> std::result::Result<Self, String> {
        match r {
            PassesRepr::Count(n) => Ok(Self::Count(n)),
            PassesRepr::Word(w) => w.parse(),
        }
    }
}

impl From<Passes> for PassesRepr {
    fn from(p: Passes) -> Self {
        match p {
            Passes::Count(n) => Self::Count(n),
            Passes::Auto => Self::Word("auto".into()),
            Passes::Adaptive => Self::Word("adaptive".into()),
        }
    }
}

impl Passes {
    /// Implicit loop pass count derived from `reasoning_effort` when a request does not specify
    /// an explicit `passes` override:
    /// - `none` / `off` / `minimal` / `low` -> `1`
    /// - `medium` -> `2` (clamped to `max_passes`)
    /// - `high` -> `3` (clamped to `max_passes`)
    /// - `xhigh` / `max` / `extra high` -> `max_passes` (up to 9x)
    pub fn from_reasoning_effort(effort: &str, max_passes: usize) -> Option<usize> {
        let cap = max_passes.max(1);
        match effort.trim().to_ascii_lowercase().as_str() {
            "none" | "off" | "minimal" | "low" => Some(1),
            "medium" => Some(2.min(cap)),
            "high" => Some(3.min(cap)),
            "xhigh" | "max" | "extra high" | "extra_high" => Some(cap),
            _ => None,
        }
    }
}

impl std::str::FromStr for Passes {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s.trim() {
            "auto" => Ok(Self::Auto),
            "adaptive" => Ok(Self::Adaptive),
            n => n
                .parse::<usize>()
                .map(Self::Count)
                .map_err(|_| format!("`passes` must be 1..=9, `auto`, or `adaptive`, got `{s}`")),
        }
    }
}

/// What a loaded model allows: the pass count it uses when a request names none, and the most it
/// holds cache for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub default: usize,
    pub max: usize,
}

impl Limits {
    /// Resolve `(request, reasoning_effort)` with explicit trained-pass ceiling, opt-in effort
    /// policy, and active server [`LoopMode`].
    ///
    /// Returns `(passes_budget, is_auto, effective_loop_mode)`.
    pub fn resolve_request_with_mode(
        &self,
        request: Option<Passes>,
        reasoning_effort: Option<&str>,
        trained_passes: Option<usize>,
        allow_effort_loops: bool,
        server_mode: LoopMode,
    ) -> std::result::Result<(usize, bool, LoopMode), String> {
        match request {
            Some(Passes::Adaptive) => Ok((
                auto_max_passes(trained_passes.unwrap_or(self.max), self.max),
                true,
                LoopMode::Adaptive,
            )),
            Some(Passes::Auto) => Ok((
                auto_max_passes(trained_passes.unwrap_or(self.max), self.max),
                true,
                server_mode,
            )),
            Some(Passes::Count(n)) if (1..=self.max).contains(&n) => {
                Ok((n, false, LoopMode::Fixed))
            }
            Some(Passes::Count(n)) => Err(format!(
                "passes={n} is outside 1..={}: this server holds cache for {} pass(es)",
                self.max, self.max
            )),
            None => {
                if server_mode == LoopMode::Adaptive && self.max > 1 {
                    let cap = if allow_effort_loops {
                        reasoning_effort
                            .and_then(|e| Passes::from_reasoning_effort(e, self.max))
                            .unwrap_or_else(|| {
                                auto_max_passes(trained_passes.unwrap_or(self.max), self.max)
                            })
                    } else {
                        auto_max_passes(trained_passes.unwrap_or(self.max), self.max)
                    };
                    if cap <= 1 {
                        return Ok((1, false, LoopMode::Fixed));
                    }
                    return Ok((cap, true, LoopMode::Adaptive));
                }
                if allow_effort_loops && self.max > 1 {
                    if let Some(implicit) =
                        reasoning_effort.and_then(|e| Passes::from_reasoning_effort(e, self.max))
                    {
                        return Ok((implicit, false, LoopMode::Fixed));
                    }
                }
                Ok((self.default, false, LoopMode::Fixed))
            }
        }
    }

    /// Resolve `(request, reasoning_effort)` with explicit trained-pass ceiling and opt-in policy.
    ///
    /// Precedence:
    /// 1. Explicit `passes` (`Some(Passes::Count(n))`, `Some(Passes::Auto)`, or `Some(Passes::Adaptive)`)
    ///    always overrides. `Passes::Auto` / `Passes::Adaptive` cap at
    ///    `auto_max_passes(trained_passes, self.max)` so auto mode stays within the trained range
    ///    (e.g. 1..=3) unless explicitly raised.
    /// 2. Otherwise, when `allow_effort_loops` is true (default ON; `ENGINE_ZEN7_EFFORT_LOOPS=0` opts out) and
    ///    `self.max > 1`, map `reasoning_effort` implicitly.
    /// 3. Otherwise, fall back to `self.default`.
    pub fn resolve_request_with_policy(
        &self,
        request: Option<Passes>,
        reasoning_effort: Option<&str>,
        trained_passes: Option<usize>,
        allow_effort_loops: bool,
    ) -> std::result::Result<(usize, bool), String> {
        self.resolve_request_with_mode(
            request,
            reasoning_effort,
            trained_passes,
            allow_effort_loops,
            LoopMode::Fixed,
        )
        .map(|(n, auto, _)| (n, auto))
    }

    /// Resolve `(request, reasoning_effort)` using process env opt-in (`ENGINE_ZEN7_EFFORT_LOOPS`).
    pub fn resolve_request_with_effort(
        &self,
        request: Option<Passes>,
        reasoning_effort: Option<&str>,
    ) -> std::result::Result<(usize, bool), String> {
        self.resolve_request_with_policy(request, reasoning_effort, None, effort_loops_enabled())
    }

    /// Resolve `request` into `(passes_budget, is_auto)`.
    pub fn resolve_request(
        &self,
        request: Option<Passes>,
    ) -> std::result::Result<(usize, bool), String> {
        self.resolve_request_with_policy(request, None, None, false)
    }

    /// The pass count of a request: `request` or the default, within `1..=max`.
    pub fn resolve(&self, request: Option<Passes>) -> std::result::Result<usize, String> {
        self.resolve_request(request).map(|(n, _)| n)
    }
}

/// The cache layout of a looped span: `layers` decoder layers, the span `start..end`, and `passes`
/// passes. Pass 0 keeps the stock indices; pass `p` caches its span layers at
/// `layers + (p - 1) * (end - start) + (l - start)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unroll {
    pub layers: usize,
    pub start: usize,
    pub end: usize,
    pub passes: usize,
}

impl Unroll {
    pub fn new(layers: usize, start: usize, end: usize, passes: usize) -> Result<Self> {
        if start >= end || end > layers {
            hanzo_ml::bail!("looped span {start}..{end} does not fit {layers} layers");
        }
        if passes == 0 {
            hanzo_ml::bail!("a looped model holds at least one pass");
        }
        Ok(Self {
            layers,
            start,
            end,
            passes,
        })
    }

    pub fn width(&self) -> usize {
        self.end - self.start
    }

    /// Cache layers in all: the stock layers and one bank per extra pass.
    pub fn total(&self) -> usize {
        self.layers + (self.passes - 1) * self.width()
    }

    /// The cache layer of decoder layer `l` on pass `p`.
    pub fn cache(&self, l: usize, p: usize) -> usize {
        if p == 0 || !(self.start..self.end).contains(&l) {
            l
        } else {
            self.layers + (p - 1) * self.width() + (l - self.start)
        }
    }

    /// The cache layers of the decoder layers `keep` selects, in cache order: the stock layers,
    /// then each extra pass's span layers.
    pub fn expand(&self, keep: &dyn Fn(usize) -> bool) -> Vec<usize> {
        let mut out: Vec<usize> = (0..self.layers).filter(|&l| keep(l)).collect();
        for p in 1..self.passes {
            out.extend(
                (self.start..self.end)
                    .filter(|&l| keep(l))
                    .map(|l| self.cache(l, p)),
            );
        }
        out
    }
}

/// How passes `p >= 1` differ from the stock pass.
pub trait Mixer: Send + Sync {
    /// Passes the mixer has weights for.
    fn passes(&self) -> usize;

    /// The span's input on pass `p >= 1`, from the anchor (pass 0's span input) and `prev`, the
    /// exit state of pass `p - 1`.
    fn enter(&self, anchor: &Tensor, prev: &Tensor, pass: usize) -> Result<Tensor>;

    /// What pass `p >= 1` mixes into the state `h` before `layer`, from `prev`; `None` when
    /// `layer` takes nothing.
    fn carry(
        &self,
        _layer: usize,
        _h: &Tensor,
        _prev: &Tensor,
        _pass: usize,
    ) -> Result<Option<Tensor>> {
        Ok(None)
    }

    /// The state of pass `p >= 1`, from `prev`, the state of pass `p - 1`, and `raw`, the span's
    /// exit state on pass `p`. It is what the next pass enters from, what halting measures and
    /// what [`select`] returns.
    fn exit(&self, _prev: &Tensor, raw: Tensor, _pass: usize) -> Result<Tensor> {
        Ok(raw)
    }

    /// Bias `[experts]` added to `layer`'s router logits on pass `p >= 1`.
    fn router_bias(&self, _layer: usize, _pass: usize) -> Option<&Tensor> {
        None
    }
}

/// One layer call of [`run`].
pub struct Call<'a> {
    /// Decoder layer, whose weights run.
    pub layer: usize,
    pub pass: usize,
    /// Cache layer the call reads and writes ([`Unroll::cache`]).
    pub cache: usize,
    pub bias: Option<&'a Tensor>,
    /// The first layer of the pass.
    pub first: bool,
}

/// Compute `(delta_rms, cosine_sim)` between the last token's hidden state of `prev` and `curr`.
///
/// `delta_rms = ||curr - prev||_2 / (||curr||_2 + eps)` and
/// `cosine_sim = <prev, curr> / (||prev||_2 * ||curr||_2 + eps)`.
pub fn state_convergence(prev: &Tensor, curr: &Tensor) -> Result<(f32, f32)> {
    let slice_last = |t: &Tensor| -> Result<Tensor> {
        let dims = t.dims();
        if dims.len() >= 2 && dims[1] > 1 {
            t.narrow(1, dims[1] - 1, 1)?
                .to_dtype(DType::F32)?
                .flatten_all()
        } else {
            t.to_dtype(DType::F32)?.flatten_all()
        }
    };
    let a = slice_last(prev)?;
    let b = slice_last(curr)?;
    let diff = (&b - &a)?;
    let diff_sq = diff.sqr()?.sum_all()?.to_scalar::<f32>()?;
    let a_sq = a.sqr()?.sum_all()?.to_scalar::<f32>()?;
    let b_sq = b.sqr()?.sum_all()?.to_scalar::<f32>()?;
    let dot = (&a * &b)?.sum_all()?.to_scalar::<f32>()?;
    let eps = 1e-6f32;
    let delta_rms = diff_sq.max(0.0).sqrt() / (b_sq.max(0.0).sqrt() + eps);
    let denom = a_sq.max(0.0).sqrt() * b_sq.max(0.0).sqrt() + eps;
    let cosine_sim = (dot / denom).clamp(-1.0, 1.0);
    Ok((delta_rms, cosine_sim))
}

/// Compute `(top1_top2_margin, shannon_entropy_nats)` over the last token's logits.
///
/// Used as a fast token-level confidence gate for adaptive latent recurrence: high margin / low
/// entropy indicates an easy/boilerplate token that can exit early, while low margin / high
/// entropy indicates an uncertain reasoning token that benefits from additional passes.
pub fn logit_margin_entropy(logits: &Tensor) -> Result<(f32, f32)> {
    let dims = logits.dims();
    let vocab = *dims.last().ok_or_else(|| {
        hanzo_ml::Error::msg("logit_margin_entropy requires at least 1 dimension")
    })?;
    if vocab == 0 {
        hanzo_ml::bail!("logit_margin_entropy requires non-empty vocab dimension");
    }
    let last_row = match dims.len() {
        1 => logits.to_dtype(DType::F32)?,
        2 => logits
            .narrow(0, dims[0] - 1, 1)?
            .to_dtype(DType::F32)?
            .flatten_all()?,
        3 => logits
            .narrow(0, dims[0] - 1, 1)?
            .narrow(1, dims[1] - 1, 1)?
            .to_dtype(DType::F32)?
            .flatten_all()?,
        _ => {
            let flat = logits.reshape(((), vocab))?;
            let rows = flat.dim(0)?;
            flat.narrow(0, rows - 1, 1)?
                .to_dtype(DType::F32)?
                .flatten_all()?
        }
    };
    let vals = last_row.to_vec1::<f32>()?;
    let mut top1 = f32::NEG_INFINITY;
    let mut top2 = f32::NEG_INFINITY;
    for &v in &vals {
        if !v.is_finite() {
            continue;
        }
        if v >= top1 {
            top2 = top1;
            top1 = v;
        } else if v > top2 {
            top2 = v;
        }
    }
    let margin = if top1.is_finite() && top2.is_finite() {
        (top1 - top2).max(0.0)
    } else {
        0.0
    };
    if !top1.is_finite() {
        return Ok((0.0, 0.0));
    }
    let mut sum_exp = 0.0f64;
    for &v in &vals {
        if v.is_finite() {
            sum_exp += ((v - top1) as f64).exp();
        }
    }
    if sum_exp <= 0.0 || !sum_exp.is_finite() {
        return Ok((margin, 0.0));
    }
    let log_z = sum_exp.ln();
    let mut entropy = 0.0f64;
    for &v in &vals {
        if v.is_finite() {
            let log_p = (v - top1) as f64 - log_z;
            let p = log_p.exp();
            if p > 0.0 {
                entropy -= p * log_p;
            }
        }
    }
    Ok((margin, entropy.max(0.0) as f32))
}

/// Runs the span for up to `passes` passes from `anchor`, collecting per-lap timing and state
/// convergence (`delta_rms`, `cosine_sim`) and halting early according to `gate`.
///
/// When `gate` has `allow_pass0_exit == true` (`LoopMode::Adaptive`), pass 0 compares its output
/// `h_0` against `anchor` (`||h_0 - anchor|| / ||h_0||`); converged/easy tokens exit early after
/// 1 pass, while non-converged reasoning tokens continue for `2..=passes` passes.
pub fn run_observed_adaptive(
    mixer: Option<&dyn Mixer>,
    unroll: &Unroll,
    passes: usize,
    anchor: Tensor,
    gate: Option<AdaptiveGateConfig>,
    observe: bool,
    mut layer: impl FnMut(Call<'_>, Tensor) -> Result<Tensor>,
) -> Result<(Vec<Tensor>, StepLapTrace)> {
    if passes == 0 || passes > unroll.passes {
        hanzo_ml::bail!("{passes} pass(es) requested; {} are cached", unroll.passes);
    }
    let mut states: Vec<Tensor> = Vec::with_capacity(passes);
    let mut laps: Vec<LapStat> = Vec::with_capacity(passes);
    let mut halted_early = false;
    let adaptive_mode = gate.is_some_and(|g| g.allow_pass0_exit);
    let halt_threshold = gate.map(|g| g.epsilon);

    for pass in 0..passes {
        let t0 = Instant::now();
        let mut h = if pass == 0 {
            anchor.clone()
        } else {
            let Some(m) = mixer else {
                hanzo_ml::bail!("{passes} passes requested but the model has no mixer");
            };
            if pass >= m.passes() {
                hanzo_ml::bail!("the mixer holds {} pass(es), not {passes}", m.passes());
            }
            m.enter(&anchor, &states[pass - 1], pass)?
        };
        for l in unroll.start..unroll.end {
            let mut bias = None;
            if pass > 0 {
                let m = mixer.expect("mixer checked above");
                if let Some(mixed) = m.carry(l, &h, &states[pass - 1], pass)? {
                    h = mixed;
                }
                bias = m.router_bias(l, pass);
            }
            h = layer(
                Call {
                    layer: l,
                    pass,
                    cache: unroll.cache(l, pass),
                    bias,
                    first: l == unroll.start,
                },
                h,
            )?;
        }
        if pass > 0 {
            let m = mixer.expect("mixer checked above");
            h = m.exit(&states[pass - 1], h, pass)?;
        }
        let (delta_rms, cosine_sim) = if pass == 0 {
            if adaptive_mode && passes > 1 {
                let (d, c) = state_convergence(&anchor, &h)?;
                (Some(d), Some(c))
            } else {
                (None, None)
            }
        } else if observe || gate.is_some() {
            let (d, c) = state_convergence(&states[pass - 1], &h)?;
            (Some(d), Some(c))
        } else {
            (None, None)
        };
        let duration_ms = t0.elapsed().as_secs_f32() * 1000.0;
        laps.push(LapStat {
            pass,
            delta_rms,
            cosine_sim,
            duration_ms,
        });
        states.push(h);
        LAP_METRICS.record_laps(1);

        if let Some(g) = gate {
            if g.should_exit_early(pass, passes, delta_rms, None, None) {
                halted_early = true;
                LAP_METRICS.record_early_halt((passes - (pass + 1)) as u64);
                break;
            }
        }
    }

    let trace = StepLapTrace {
        passes_requested: passes,
        passes_executed: states.len(),
        halted_early,
        adaptive_mode,
        halt_threshold,
        trained_passes: None,
        laps,
    };
    Ok((states, trace))
}

/// Runs the span for up to `passes` passes from `anchor`, collecting per-lap timing and state
/// convergence (`delta_rms`, `cosine_sim`) and halting early when `halt_threshold` is met.
///
/// With `passes == 1` only pass 0 runs and no convergence reduction is performed.
pub fn run_observed(
    mixer: Option<&dyn Mixer>,
    unroll: &Unroll,
    passes: usize,
    anchor: Tensor,
    halt_threshold: Option<f32>,
    observe: bool,
    layer: impl FnMut(Call<'_>, Tensor) -> Result<Tensor>,
) -> Result<(Vec<Tensor>, StepLapTrace)> {
    let gate = halt_threshold.map(AdaptiveGateConfig::legacy_auto);
    run_observed_adaptive(mixer, unroll, passes, anchor, gate, observe, layer)
}

/// Runs the span for `passes` passes from `anchor` and returns every pass's exit state.
///
/// `layer` runs one decoder layer. With `passes == 1` only `layer` is called, and the mixer is not
/// touched.
pub fn run(
    mixer: Option<&dyn Mixer>,
    unroll: &Unroll,
    passes: usize,
    anchor: Tensor,
    layer: impl FnMut(Call<'_>, Tensor) -> Result<Tensor>,
) -> Result<Vec<Tensor>> {
    run_observed(mixer, unroll, passes, anchor, None, false, layer).map(|(s, _)| s)
}

/// Per row `b` of `[b, ...]`, the state of pass `passes[b] - 1`. `states[p]` is pass `p`'s exit
/// state; every row's count is within `1..=states.len()`.
pub fn select(states: &[Tensor], passes: &[usize]) -> Result<Tensor> {
    let last = states.len();
    if passes.iter().any(|&p| p == 0 || p > last) {
        hanzo_ml::bail!("row pass counts {passes:?} outside 1..={last}");
    }
    if passes.iter().all(|&p| p == last) {
        return Ok(states[last - 1].clone());
    }
    let dev = states[0].device();
    let dims = states[0].dims().len();
    let mut out = states[0].clone();
    for (p, state) in states.iter().enumerate().skip(1) {
        let take: Vec<u8> = passes.iter().map(|&n| u8::from(n == p + 1)).collect();
        let mut shape = vec![1usize; dims];
        shape[0] = take.len();
        let mask = Tensor::from_vec(take, shape, dev)?.broadcast_as(state.shape())?;
        out = mask.where_cond(state, &out)?;
    }
    Ok(out)
}

/// `src` scaled so its RMS over the last axis equals `reference`'s, in f32.
pub fn rms_match(src: &Tensor, reference: &Tensor) -> Result<Tensor> {
    let rms =
        |t: &Tensor| -> Result<Tensor> { (t.sqr()?.mean_keepdim(D::Minus1)? + RMS_EPS)?.sqrt() };
    let src = src.to_dtype(DType::F32)?;
    let reference = reference.to_dtype(DType::F32)?;
    let scale = rms(&reference)?.broadcast_div(&rms(&src)?)?;
    src.broadcast_mul(&scale)
}

/// The generic mixer for single-stream models: with `h_p` the previous pass's exit state,
///
/// ```text
/// h_{p+1} = RMSMatch(h_p + g_p ⊙ B_p A_p h_p, h_p)
/// ```
///
/// `A_p` is `[rank, hidden]`, `B_p` is `[hidden, rank]` and `g_p` is `[hidden]`, one set per pass
/// `p >= 1`. The mixer carries nothing into individual layers.
pub struct LowRank {
    a: Vec<Tensor>,
    b: Vec<Tensor>,
    g: Vec<Tensor>,
}

impl LowRank {
    /// A mixer from per-pass factors and gates (`a[p - 1]`, `b[p - 1]`, `g[p - 1]` for pass `p`).
    pub fn new(a: Vec<Tensor>, b: Vec<Tensor>, g: Vec<Tensor>) -> Result<Self> {
        if a.len() != b.len() || a.len() != g.len() {
            hanzo_ml::bail!("low-rank mixer: factor and gate counts differ");
        }
        for ((a, b), g) in a.iter().zip(&b).zip(&g) {
            let (rank, hidden) = a.dims2()?;
            if b.dims2()? != (hidden, rank) || g.dims1()? != hidden {
                hanzo_ml::bail!(
                    "low-rank mixer: A {:?}, B {:?}, g {:?} do not agree",
                    a.dims(),
                    b.dims(),
                    g.dims()
                );
            }
        }
        Ok(Self { a, b, g })
    }

    /// Factors for training: `A` random, `B` and `g` zero. One factor is zero so the mixer starts
    /// as the identity; the other is not, so `B` has a gradient.
    pub fn init(
        hidden: usize,
        rank: usize,
        passes: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let std = 1.0 / (hidden as f64).sqrt();
        let extra = passes.saturating_sub(1);
        let a = (0..extra)
            .map(|_| Tensor::randn(0f32, std as f32, (rank, hidden), device)?.to_dtype(dtype))
            .collect::<Result<Vec<_>>>()?;
        let b = (0..extra)
            .map(|_| Tensor::zeros((hidden, rank), dtype, device))
            .collect::<Result<Vec<_>>>()?;
        let g = (0..extra)
            .map(|_| Tensor::zeros(hidden, dtype, device))
            .collect::<Result<Vec<_>>>()?;
        Self::new(a, b, g)
    }
}

impl Mixer for LowRank {
    fn passes(&self) -> usize {
        self.a.len() + 1
    }

    fn enter(&self, _anchor: &Tensor, prev: &Tensor, pass: usize) -> Result<Tensor> {
        let (a, b, g) = (&self.a[pass - 1], &self.b[pass - 1], &self.g[pass - 1]);
        let h = prev.to_dtype(DType::F32)?;
        let dims = h.dims().to_vec();
        let hidden = *dims.last().expect("hidden axis");
        let flat = h.reshape(((), hidden))?;
        let down = flat.matmul(&a.to_dtype(DType::F32)?.t()?)?;
        let up = down.matmul(&b.to_dtype(DType::F32)?.t()?)?;
        let delta = up
            .reshape(dims.as_slice())?
            .broadcast_mul(&g.to_dtype(DType::F32)?)?;
        rms_match(&(&h + delta)?, &h)?.to_dtype(prev.dtype())
    }
}

/// Maximum number of virtual prefix register slots supported in a single recurrent pass.
pub const MAX_PREFIX_REGISTER_SLOTS: usize = 64;
/// Maximum sliding n-gram window tracked by [`RepetitionHaltGuard`].
pub const MAX_PREFIX_REGISTER_NGRAM: usize = 64;
/// Upper bound on distinct n-grams retained by [`RepetitionHaltGuard`] to keep memory bounded
/// even when `max_slots == 0` (unbounded reasoning budget).
pub const MAX_REPETITION_TRACKED_NGRAMS: usize = 4096;

/// Opt-in environment flag enabling the zero-parameter virtual-prefix register (`0`/`1`).
pub const ENV_PREFIX_REGISTER: &str = "ENGINE_PREFIX_REGISTER";
/// Optional environment override for the silent/latent reasoning-slot cap (`0` = unbounded).
pub const ENV_REASONING_BUDGET: &str = "ENGINE_REASONING_BUDGET";
/// Optional environment override for the repetition-halt sliding n-gram window (`0` = disabled).
pub const ENV_REPETITION_NGRAM: &str = "ENGINE_REPETITION_NGRAM";
/// Optional environment override for repeated n-gram hits before halting (`>= 2`).
pub const ENV_REPETITION_MAX_HITS: &str = "ENGINE_REPETITION_MAX_HITS";

fn parse_bool_flag(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn parse_env_bool_with(lookup: &dyn Fn(&str) -> Option<String>, name: &str) -> Option<bool> {
    lookup(name).and_then(|v| parse_bool_flag(&v))
}

fn parse_env_usize_with(lookup: &dyn Fn(&str) -> Option<String>, name: &str) -> Option<usize> {
    lookup(name).and_then(|v| v.trim().parse::<usize>().ok())
}

/// Whether `ENGINE_PREFIX_REGISTER` opts into virtual-prefix register execution (default `false`).
pub fn prefix_register_enabled() -> bool {
    parse_env_bool_with(&|k| std::env::var(k).ok(), ENV_PREFIX_REGISTER).unwrap_or(false)
}

/// Configuration for a zero-parameter virtual-prefix KV / recurrent-state register (`PrefixRegister`).
///
/// Projects an intermediate recurrent hidden state out of output logit space (`W_out`) back onto
/// the input token embedding manifold (`E_in`) via top-`k` soft decoding with RMS matching, then
/// commits `slots` latent vectors immediately after the leading `bos_count` token(s):
///
/// ```text
/// [BOS, z_1, ..., z_M, x_2, ..., x_T]
/// ```
///
/// Subsequent passes attend to dedicated KV memory slots (and prime linear-recurrent state in
/// hybrid attention models) without emitting visible tokens or adding architectural parameters.
/// Overwriting the `M` slots in place keeps active sequence length `O(1)` across arbitrarily many
/// compositional hops.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrefixRegisterConfig {
    /// Number of dedicated latent prefix slots `M` (`1..=64`).
    #[serde(default = "default_prefix_register_slots")]
    pub slots: usize,
    /// Top-`k` vocabulary support used for output-to-input manifold projection.
    #[serde(default = "default_prefix_register_top_k")]
    pub top_k: usize,
    /// Positive softmax temperature `tau` for top-`k` projection weights.
    #[serde(default = "default_prefix_register_tau")]
    pub tau: f32,
    /// Number of leading BOS/sink tokens preserved before the register slots.
    #[serde(default = "default_prefix_register_bos_count")]
    pub bos_count: usize,
    /// Scale projected slot vectors to match the mean per-token RMS of `E_in`.
    #[serde(default = "default_prefix_register_match_rms")]
    pub match_embed_rms: bool,
    /// Hard budget on silent/latent reasoning slots (`0` = unbounded).
    #[serde(default = "default_prefix_register_max_reasoning_slots")]
    pub max_reasoning_slots: usize,
    /// Sliding n-gram window for repetition-loop early halting (`0` = disabled).
    #[serde(default = "default_prefix_register_rep_ngram")]
    pub repetition_ngram: usize,
    /// Number of repeated occurrences of an n-gram that triggers early halt (`>= 2`).
    #[serde(default = "default_prefix_register_rep_max_hits")]
    pub repetition_max_hits: usize,
}

fn default_prefix_register_slots() -> usize {
    4
}
fn default_prefix_register_top_k() -> usize {
    128
}
fn default_prefix_register_tau() -> f32 {
    1.0
}
fn default_prefix_register_bos_count() -> usize {
    1
}
fn default_prefix_register_match_rms() -> bool {
    true
}
fn default_prefix_register_max_reasoning_slots() -> usize {
    512
}
fn default_prefix_register_rep_ngram() -> usize {
    8
}
fn default_prefix_register_rep_max_hits() -> usize {
    3
}

impl Default for PrefixRegisterConfig {
    fn default() -> Self {
        Self {
            slots: default_prefix_register_slots(),
            top_k: default_prefix_register_top_k(),
            tau: default_prefix_register_tau(),
            bos_count: default_prefix_register_bos_count(),
            match_embed_rms: default_prefix_register_match_rms(),
            max_reasoning_slots: default_prefix_register_max_reasoning_slots(),
            repetition_ngram: default_prefix_register_rep_ngram(),
            repetition_max_hits: default_prefix_register_rep_max_hits(),
        }
    }
}

impl PrefixRegisterConfig {
    /// Automatically derive principled `PrefixRegisterConfig` hyperparameters from model geometry:
    ///
    /// - Compact models (`hidden_size < 2048`, e.g. 0.8B–2B) use `2` register slots and a `256`-slot
    ///   reasoning budget to preserve throughput and avoid overfitting low-rank embedding subspaces.
    /// - Mid-scale and flagship models (`hidden_size >= 2048`, e.g. 4B–35B+) use `4` register slots
    ///   and a `512`-slot reasoning budget.
    /// - Deeper recurrent schedules (`trained_passes >= 3`) sharpen `tau` to `0.85` so multi-hop
    ///   bridge vectors crystallize cleanly on `E_in`; hybrid linear-recurrent + attention stacks
    ///   preserve `bos_count = 1` so both the attention sink and initial recurrent state stay intact.
    pub fn autotune(
        hidden_size: usize,
        vocab_size: usize,
        trained_passes: usize,
        _is_hybrid_recurrent: bool,
    ) -> Self {
        let slots = if hidden_size < 2048 { 2 } else { 4 };
        let top_k = if vocab_size == 0 {
            128
        } else if vocab_size < 32_768 {
            64.min(vocab_size)
        } else {
            128.min(vocab_size)
        };
        let tau = if trained_passes >= 3 { 0.85 } else { 1.0 };
        let max_reasoning_slots = if hidden_size < 2048 { 256 } else { 512 };
        Self {
            slots,
            top_k,
            tau,
            bos_count: 1,
            match_embed_rms: true,
            max_reasoning_slots,
            repetition_ngram: 8,
            repetition_max_hits: 3,
        }
    }

    /// Build a validated [`PrefixRegisterConfig`] from environment variables when
    /// `ENGINE_PREFIX_REGISTER` is enabled (`1`/`true`/`yes`/`on`), starting from
    /// [`Self::autotune`] and applying optional single-knob overrides:
    ///
    /// - `ENGINE_REASONING_BUDGET` (`usize`, `0` = unbounded)
    /// - `ENGINE_REPETITION_NGRAM` (`usize`, `0` = disabled)
    /// - `ENGINE_REPETITION_MAX_HITS` (`usize`, clamped to `>= 2` when `repetition_ngram > 0`)
    ///
    /// Returns `None` by default so serving stays bit-exact when opt-in is unset or `0`.
    pub fn from_env_or_autotune(
        hidden_size: usize,
        vocab_size: usize,
        trained_passes: usize,
        is_hybrid_recurrent: bool,
    ) -> Option<Self> {
        Self::from_lookup_or_autotune(
            &|k| std::env::var(k).ok(),
            hidden_size,
            vocab_size,
            trained_passes,
            is_hybrid_recurrent,
        )
    }

    pub(crate) fn from_lookup_or_autotune(
        lookup: &dyn Fn(&str) -> Option<String>,
        hidden_size: usize,
        vocab_size: usize,
        trained_passes: usize,
        is_hybrid_recurrent: bool,
    ) -> Option<Self> {
        if !parse_env_bool_with(lookup, ENV_PREFIX_REGISTER).unwrap_or(false) {
            return None;
        }
        let mut cfg = Self::autotune(hidden_size, vocab_size, trained_passes, is_hybrid_recurrent);
        if let Some(budget) = parse_env_usize_with(lookup, ENV_REASONING_BUDGET) {
            cfg.max_reasoning_slots = budget;
        }
        if let Some(ngram) = parse_env_usize_with(lookup, ENV_REPETITION_NGRAM) {
            cfg.repetition_ngram = ngram.min(MAX_PREFIX_REGISTER_NGRAM);
        }
        if let Some(max_hits) = parse_env_usize_with(lookup, ENV_REPETITION_MAX_HITS) {
            cfg.repetition_max_hits = if cfg.repetition_ngram > 0 {
                max_hits.max(2)
            } else {
                max_hits
            };
        }
        Some(cfg)
    }

    /// Validate all fields fail-closed before constructing a [`PrefixRegister`].
    pub fn validate(&self) -> Result<()> {
        if self.slots == 0 || self.slots > MAX_PREFIX_REGISTER_SLOTS {
            hanzo_ml::bail!(
                "prefix_register.slots ({}) must be in 1..={MAX_PREFIX_REGISTER_SLOTS}",
                self.slots
            );
        }
        if self.top_k == 0 {
            hanzo_ml::bail!("prefix_register.top_k must be >= 1");
        }
        if !self.tau.is_finite() || self.tau <= 0.0 {
            hanzo_ml::bail!(
                "prefix_register.tau ({}) must be finite and positive",
                self.tau
            );
        }
        if self.repetition_ngram > MAX_PREFIX_REGISTER_NGRAM {
            hanzo_ml::bail!(
                "prefix_register.repetition_ngram ({}) must be <= {MAX_PREFIX_REGISTER_NGRAM}",
                self.repetition_ngram
            );
        }
        if self.repetition_ngram > 0 && self.repetition_max_hits < 2 {
            hanzo_ml::bail!(
                "prefix_register.repetition_max_hits ({}) must be >= 2 when repetition_ngram > 0",
                self.repetition_max_hits
            );
        }
        Ok(())
    }
}

/// Zero-parameter recurrent virtual-prefix register with precomputed `E_in` RMS reference.
///
/// Supports tied, untied, and quantized output heads: callers either pass precomputed logits to
/// [`PrefixRegister::project_logits_to_embed`] or pass hidden states and `W_out` to
/// [`PrefixRegister::project_hidden_to_embed`].
#[derive(Clone, Debug)]
pub struct PrefixRegister {
    cfg: PrefixRegisterConfig,
    ref_rms: f32,
}

impl PrefixRegister {
    /// Compute the scalar mean per-token RMS of an embedding matrix `E_in` of shape `[V, D]`.
    pub fn embed_mean_rms(embed_weight: &Tensor) -> Result<f32> {
        let dims = embed_weight.dims();
        if dims.len() != 2 || dims[0] == 0 || dims[1] == 0 {
            hanzo_ml::bail!(
                "PrefixRegister expects 2D non-empty embed_weight [V, D], got {:?}",
                dims
            );
        }
        let rms = (embed_weight
            .to_dtype(DType::F32)?
            .sqr()?
            .mean(D::Minus1)?
            + RMS_EPS)?
            .sqrt()?
            .mean_all()?
            .to_scalar::<f32>()?;
        if !rms.is_finite() || rms <= 0.0 {
            hanzo_ml::bail!("embed_weight produced non-positive/non-finite mean RMS ({rms})");
        }
        Ok(rms)
    }

    /// Construct a [`PrefixRegister`], validating `cfg` and caching `E_in`'s mean per-token RMS.
    pub fn new(cfg: PrefixRegisterConfig, embed_weight: &Tensor) -> Result<Self> {
        cfg.validate()?;
        let ref_rms = if cfg.match_embed_rms {
            Self::embed_mean_rms(embed_weight)?
        } else {
            1.0
        };
        Ok(Self { cfg, ref_rms })
    }

    /// Construct a [`PrefixRegister`] from a precomputed `ref_rms` scalar (useful when `E_in`
    /// lives on another device or is quantized).
    pub fn from_ref_rms(cfg: PrefixRegisterConfig, ref_rms: f32) -> Result<Self> {
        cfg.validate()?;
        if cfg.match_embed_rms && (!ref_rms.is_finite() || ref_rms <= 0.0) {
            hanzo_ml::bail!("PrefixRegister ref_rms ({ref_rms}) must be finite and positive");
        }
        Ok(Self { cfg, ref_rms })
    }

    pub fn config(&self) -> &PrefixRegisterConfig {
        &self.cfg
    }

    pub fn ref_rms(&self) -> f32 {
        self.ref_rms
    }

    /// Project output-space `logits` (`[..., V]`) back onto `E_in` (`[V, D]`) via top-`k`
    /// softmax convex combination with optional RMS matching to `self.ref_rms`.
    ///
    /// Returns projected embeddings of shape `[..., D]` in `target_dtype` on `logits.device()`.
    pub fn project_logits_to_embed(
        &self,
        logits: &Tensor,
        embed_weight: &Tensor,
        target_dtype: DType,
    ) -> Result<Tensor> {
        let l_dims = logits.dims();
        if l_dims.is_empty() {
            hanzo_ml::bail!("project_logits_to_embed requires at least 1D logits");
        }
        let (vocab, hidden) = embed_weight.dims2()?;
        if vocab == 0 || hidden == 0 {
            hanzo_ml::bail!("embed_weight must be non-empty, got ({vocab}, {hidden})");
        }
        let v_logits = *l_dims.last().expect("non-empty dims");
        if v_logits != vocab {
            hanzo_ml::bail!(
                "logits vocab ({v_logits}) does not match embed_weight vocab ({vocab})"
            );
        }
        let k_eff = self.cfg.top_k.min(vocab);
        let leading = &l_dims[..l_dims.len() - 1];
        let rows: usize = leading.iter().copied().product();
        if rows == 0 {
            hanzo_ml::bail!(
                "project_logits_to_embed requires non-empty leading dimensions, got {:?}",
                l_dims
            );
        }
        let flat_logits = logits.to_dtype(DType::F32)?.reshape((rows, vocab))?;
        let flat_vals = flat_logits.to_vec2::<f32>()?;

        let inv_tau = 1.0f64 / (self.cfg.tau as f64);
        let mut all_idx: Vec<u32> = Vec::with_capacity(rows * k_eff);
        let mut all_probs: Vec<f32> = Vec::with_capacity(rows * k_eff);

        for row in &flat_vals {
            let mut pairs: Vec<(usize, f32)> = row
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let norm_v = if v.is_finite() {
                        if v == 0.0 {
                            0.0
                        } else {
                            v
                        }
                    } else {
                        f32::NEG_INFINITY
                    };
                    (i, norm_v)
                })
                .collect();
            if k_eff < vocab {
                pairs.select_nth_unstable_by(k_eff - 1, |a, b| {
                    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                });
                pairs.truncate(k_eff);
            }
            // Sort retained top-k indices for deterministic accumulation across runs/platforms.
            pairs.sort_unstable_by_key(|&(i, _)| i);
            let max_v = pairs
                .iter()
                .map(|&(_, v)| v)
                .fold(f32::NEG_INFINITY, f32::max);
            let mut exps: Vec<f64> = Vec::with_capacity(k_eff);
            let mut sum = 0.0f64;
            for &(idx, v) in &pairs {
                all_idx.push(idx as u32);
                let e = if !max_v.is_finite() {
                    1.0
                } else if v.is_finite() {
                    (((v - max_v) as f64) * inv_tau).exp()
                } else {
                    0.0
                };
                exps.push(e);
                sum += e;
            }
            let inv_sum = if sum > 0.0 && sum.is_finite() {
                1.0 / sum
            } else {
                1.0 / (k_eff as f64)
            };
            for e in exps {
                all_probs.push((e * inv_sum) as f32);
            }
        }

        let emb_dev = embed_weight.device();
        let target_dev = logits.device();
        let idx_t = Tensor::from_vec(all_idx, (rows * k_eff,), emb_dev)?;
        let gathered = embed_weight
            .index_select(&idx_t, 0)?
            .to_dtype(DType::F32)?
            .to_device(target_dev)?
            .reshape((rows, k_eff, hidden))?;
        let probs_t = Tensor::from_vec(all_probs, (rows, k_eff, 1), target_dev)?;
        let mut z = gathered.broadcast_mul(&probs_t)?.sum(1)?; // [rows, hidden]

        if self.cfg.match_embed_rms {
            let z_rms = (z.sqr()?.mean_keepdim(D::Minus1)? + RMS_EPS)?.sqrt()?;
            let scale = (Tensor::new(self.ref_rms, target_dev)?.broadcast_div(&z_rms))?;
            z = z.broadcast_mul(&scale)?;
        }

        let mut out_shape = leading.to_vec();
        out_shape.push(hidden);
        z.reshape(out_shape.as_slice())?.to_dtype(target_dtype)
    }

    /// Project intermediate post-norm hidden states (`[..., D]`) through `lm_head_weight` (`[V, D]`)
    /// back onto `embed_weight` (`[V, D]`), returning `(projected_slots, logits_f32)`.
    pub fn project_hidden_to_embed(
        &self,
        hidden: &Tensor,
        lm_head_weight: &Tensor,
        embed_weight: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let h_dims = hidden.dims();
        if h_dims.is_empty() {
            hanzo_ml::bail!("project_hidden_to_embed requires at least 1D hidden states");
        }
        let d = *h_dims.last().expect("non-empty dims");
        let (vocab, w_d) = lm_head_weight.dims2()?;
        if vocab == 0 || w_d == 0 {
            hanzo_ml::bail!("lm_head_weight must be non-empty, got ({vocab}, {w_d})");
        }
        if d != w_d {
            hanzo_ml::bail!("hidden dim ({d}) does not match lm_head_weight dim ({w_d})");
        }
        let leading = &h_dims[..h_dims.len() - 1];
        let rows: usize = leading.iter().copied().product();
        if rows == 0 {
            hanzo_ml::bail!(
                "project_hidden_to_embed requires non-empty leading dimensions, got {:?}",
                h_dims
            );
        }
        let h_flat = hidden
            .to_device(lm_head_weight.device())?
            .to_dtype(lm_head_weight.dtype())?
            .reshape((rows, d))?;
        let logits_flat = h_flat.matmul(&lm_head_weight.t()?)?.to_dtype(DType::F32)?;
        let mut logit_shape = leading.to_vec();
        logit_shape.push(vocab);
        let logits = logits_flat
            .reshape(logit_shape.as_slice())?
            .to_device(hidden.device())?;
        let z = self.project_logits_to_embed(&logits, embed_weight, hidden.dtype())?;
        Ok((z, logits))
    }

    /// Insert `slots` (`[B, M, D]`) immediately after the leading `bos_count` token(s) of
    /// `prompt_embeds` (`[B, T, D]`), yielding `[B, T + M, D]` and an optional updated 2D mask
    /// `[B, T + M]` (all-padding rows remain masked as `0`).
    pub fn inject(
        &self,
        prompt_embeds: &Tensor,
        slots: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let (b, t, d) = prompt_embeds.dims3()?;
        let (sb, m, sd) = slots.dims3()?;
        if sb != b || sd != d {
            hanzo_ml::bail!(
                "PrefixRegister::inject shape mismatch: prompt {:?} vs slots {:?}",
                prompt_embeds.dims(),
                slots.dims()
            );
        }
        if m != self.cfg.slots {
            hanzo_ml::bail!(
                "PrefixRegister::inject requires slots.dim(1) == cfg.slots ({m} != {})",
                self.cfg.slots
            );
        }
        let bos = self.cfg.bos_count;
        if bos > t {
            hanzo_ml::bail!("bos_count ({bos}) exceeds prompt length ({t})");
        }
        let slots_cast = slots
            .to_device(prompt_embeds.device())?
            .to_dtype(prompt_embeds.dtype())?;

        let mut parts: Vec<Tensor> = Vec::with_capacity(3);
        if bos > 0 {
            parts.push(prompt_embeds.narrow(1, 0, bos)?);
        }
        if m > 0 {
            parts.push(slots_cast);
        }
        if bos < t {
            parts.push(prompt_embeds.narrow(1, bos, t - bos)?);
        }
        let combined = Tensor::cat(&parts, 1)?;

        let combined_mask = match attention_mask {
            None => None,
            Some(mask) => {
                let (mb, mt) = mask.dims2()?;
                if mb != b || mt != t {
                    hanzo_ml::bail!(
                        "attention_mask shape {:?} does not match ({b}, {t})",
                        mask.dims()
                    );
                }
                let active_rows = mask
                    .to_dtype(DType::F32)?
                    .abs()?
                    .sum_keepdim(1)?
                    .gt(0.0f32)?
                    .to_dtype(mask.dtype())?;
                let slot_mask = active_rows.broadcast_as((b, m))?.contiguous()?;
                let mut m_parts: Vec<Tensor> = Vec::with_capacity(3);
                if bos > 0 {
                    m_parts.push(mask.narrow(1, 0, bos)?);
                }
                if m > 0 {
                    m_parts.push(slot_mask);
                }
                if bos < t {
                    m_parts.push(mask.narrow(1, bos, t - bos)?);
                }
                Some(Tensor::cat(&m_parts, 1)?)
            }
        };

        Ok((combined, combined_mask))
    }

    /// Overwrite the fixed `M` virtual-prefix register slots immediately after `bos_count` in
    /// `seq_embeds` (`[B, L, D]`), preserving `O(1)` sequence length across multi-hop recurrence.
    pub fn overwrite(&self, seq_embeds: &Tensor, new_slots: &Tensor) -> Result<Tensor> {
        let (b, l, d) = seq_embeds.dims3()?;
        let (sb, m, sd) = new_slots.dims3()?;
        if sb != b || sd != d {
            hanzo_ml::bail!(
                "PrefixRegister::overwrite shape mismatch: seq {:?} vs new_slots {:?}",
                seq_embeds.dims(),
                new_slots.dims()
            );
        }
        if m != self.cfg.slots {
            hanzo_ml::bail!(
                "PrefixRegister::overwrite requires new_slots.dim(1) == cfg.slots ({m} != {})",
                self.cfg.slots
            );
        }
        let bos = self.cfg.bos_count;
        if bos + m > l {
            hanzo_ml::bail!("bos_count + slots ({}) exceeds seq_len ({l})", bos + m);
        }
        let slots_cast = new_slots
            .to_device(seq_embeds.device())?
            .to_dtype(seq_embeds.dtype())?;
        let mut parts: Vec<Tensor> = Vec::with_capacity(3);
        if bos > 0 {
            parts.push(seq_embeds.narrow(1, 0, bos)?);
        }
        parts.push(slots_cast);
        let tail_start = bos + m;
        if tail_start < l {
            parts.push(seq_embeds.narrow(1, tail_start, l - tail_start)?);
        }
        Tensor::cat(&parts, 1)
    }
}

/// Execute `hops` compositional recurrent passes over `prompt_embeds` (`[B, T, D]`) using a
/// zero-parameter [`PrefixRegister`], keeping active sequence length strictly `O(1)` (`T + M`).
///
/// - Hop `0`: runs `run_pass(0, &prompt_embeds, attention_mask.as_ref())` -> `h_0`. When
///   `hops > 1`, projects `slots_0 = project_slots(&h_0)` and injects `[BOS, z_1..z_M, x_2..x_T]`
///   via [`PrefixRegister::inject`], yielding `(seq, mask)`.
/// - Hops `1..hops`: runs `run_pass(hop, &seq, mask.as_ref())` -> `h_hop`. When `hop + 1 < hops`,
///   projects `next_slots = project_slots(&h_hop)` and updates `seq` in-place via
///   [`PrefixRegister::overwrite`] so sequence length remains `T + M` across arbitrary hops.
///
/// Returns `(final_hidden, committed_slot_history)` where `committed_slot_history` holds the
/// `hops - 1` slot tensors committed into the prefix register between hops.
pub fn run_with_prefix_register(
    register: &PrefixRegister,
    hops: usize,
    prompt_embeds: Tensor,
    attention_mask: Option<Tensor>,
    mut run_pass: impl FnMut(usize, &Tensor, Option<&Tensor>) -> Result<Tensor>,
    mut project_slots: impl FnMut(&Tensor) -> Result<Tensor>,
) -> Result<(Tensor, Vec<Tensor>)> {
    if hops == 0 {
        hanzo_ml::bail!("run_with_prefix_register requires hops >= 1");
    }
    let (b, t, d) = prompt_embeds.dims3()?;
    if b == 0 || t == 0 || d == 0 {
        hanzo_ml::bail!(
            "run_with_prefix_register requires non-empty 3D prompt_embeds [B, T, D], got {:?}",
            prompt_embeds.dims()
        );
    }
    if register.config().bos_count > t {
        hanzo_ml::bail!(
            "bos_count ({}) exceeds prompt length ({t})",
            register.config().bos_count
        );
    }
    if let Some(ref mask) = attention_mask {
        let (mb, mt) = mask.dims2()?;
        if mb != b || mt != t {
            hanzo_ml::bail!(
                "attention_mask shape {:?} does not match ({b}, {t})",
                mask.dims()
            );
        }
    }

    let mut hidden = run_pass(0, &prompt_embeds, attention_mask.as_ref())?;
    if hidden.dims().is_empty() || hidden.elem_count() == 0 {
        hanzo_ml::bail!(
            "run_with_prefix_register received empty hidden state on hop 0: {:?}",
            hidden.dims()
        );
    }
    if hops == 1 {
        return Ok((hidden, Vec::new()));
    }

    let mut committed_slot_history = Vec::with_capacity(hops - 1);
    let slots_0 = project_slots(&hidden)?;
    let (mut seq, mask) = register.inject(&prompt_embeds, &slots_0, attention_mask.as_ref())?;
    committed_slot_history.push(slots_0);

    for hop in 1..hops {
        hidden = run_pass(hop, &seq, mask.as_ref())?;
        if hidden.dims().is_empty() || hidden.elem_count() == 0 {
            hanzo_ml::bail!(
                "run_with_prefix_register received empty hidden state on hop {hop}: {:?}",
                hidden.dims()
            );
        }
        if hop + 1 < hops {
            let next_slots = project_slots(&hidden)?;
            seq = register.overwrite(&seq, &next_slots)?;
            committed_slot_history.push(next_slots);
        }
    }

    Ok((hidden, committed_slot_history))
}

/// Control decision returned per silent/latent reasoning step by [`RepetitionHaltGuard`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningBudgetAction {
    /// Continue latent/reasoning rollout.
    Continue,
    /// Terminate reasoning early because a repeated n-gram cycle was detected.
    HaltRepetition,
    /// Terminate reasoning because the configured reasoning-slot budget was reached.
    HaltBudget,
}

/// Lightweight per-request guard enforcing a bounded reasoning-slot cap and sliding n-gram
/// repetition-loop early halting so models exit cleanly into final answer emission instead of
/// burning budget on degenerate loops.
#[derive(Clone, Debug)]
pub struct RepetitionHaltGuard {
    max_slots: usize,
    ngram: usize,
    max_hits: usize,
    steps: usize,
    halted: Option<ReasoningBudgetAction>,
    history: std::collections::VecDeque<u32>,
    evict_ring: std::collections::VecDeque<Vec<u32>>,
    counts: std::collections::HashMap<Vec<u32>, usize>,
}

impl RepetitionHaltGuard {
    pub fn from_config(cfg: &PrefixRegisterConfig) -> Self {
        Self::new(
            cfg.max_reasoning_slots,
            cfg.repetition_ngram,
            cfg.repetition_max_hits,
        )
    }

    pub fn new(max_slots: usize, ngram: usize, max_hits: usize) -> Self {
        let ngram = ngram.min(MAX_PREFIX_REGISTER_NGRAM);
        Self {
            max_slots,
            ngram,
            max_hits: max_hits.max(2),
            steps: 0,
            halted: None,
            history: std::collections::VecDeque::with_capacity(ngram),
            evict_ring: std::collections::VecDeque::new(),
            counts: std::collections::HashMap::new(),
        }
    }

    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub fn ngram(&self) -> usize {
        self.ngram
    }

    pub fn max_hits(&self) -> usize {
        self.max_hits
    }

    /// Returns `true` when either a reasoning-slot budget or n-gram repetition window is active.
    pub fn is_enabled(&self) -> bool {
        self.max_slots > 0 || self.ngram > 0
    }

    pub fn steps(&self) -> usize {
        self.steps
    }

    /// Record one emitted reasoning token/slot ID and return whether reasoning should continue or
    /// halt early. Once halted, subsequent calls return the halted action idempotently without
    /// growing internal state.
    pub fn observe(&mut self, token_id: u32) -> ReasoningBudgetAction {
        if let Some(action) = self.halted {
            return action;
        }
        if !self.is_enabled() {
            return ReasoningBudgetAction::Continue;
        }
        self.steps += 1;
        if self.ngram > 0 {
            if self.history.len() == self.ngram {
                self.history.pop_front();
            }
            self.history.push_back(token_id);
            if self.history.len() == self.ngram {
                let key: Vec<u32> = self.history.iter().copied().collect();
                if let Some(entry) = self.counts.get_mut(&key) {
                    *entry += 1;
                    if *entry >= self.max_hits {
                        self.halted = Some(ReasoningBudgetAction::HaltRepetition);
                        return ReasoningBudgetAction::HaltRepetition;
                    }
                } else {
                    if self.counts.len() >= MAX_REPETITION_TRACKED_NGRAMS {
                        if let Some(oldest) = self.evict_ring.pop_front() {
                            self.counts.remove(&oldest);
                        }
                    }
                    self.evict_ring.push_back(key.clone());
                    self.counts.insert(key, 1);
                }
            }
        }
        if self.max_slots > 0 && self.steps >= self.max_slots {
            self.halted = Some(ReasoningBudgetAction::HaltBudget);
            return ReasoningBudgetAction::HaltBudget;
        }
        ReasoningBudgetAction::Continue
    }
}

/// Build a [`RepetitionHaltGuard`] from environment variables when either
/// `ENGINE_PREFIX_REGISTER` is enabled or a positive `ENGINE_REASONING_BUDGET` /
/// `ENGINE_REPETITION_NGRAM` is configured.
///
/// Defaults when enabled: `ENGINE_REASONING_BUDGET=0` (unbounded),
/// `ENGINE_REPETITION_NGRAM=8`, `ENGINE_REPETITION_MAX_HITS=3`.
/// Returns `None` when disabled (including when both `max_slots == 0` and `ngram == 0`).
pub fn reasoning_guard_from_env() -> Option<RepetitionHaltGuard> {
    reasoning_guard_from_lookup(&|k| std::env::var(k).ok())
}

pub(crate) fn reasoning_guard_from_lookup(
    lookup: &dyn Fn(&str) -> Option<String>,
) -> Option<RepetitionHaltGuard> {
    let prefix_on = parse_env_bool_with(lookup, ENV_PREFIX_REGISTER).unwrap_or(false);
    let budget_env = parse_env_usize_with(lookup, ENV_REASONING_BUDGET);
    let ngram_env = parse_env_usize_with(lookup, ENV_REPETITION_NGRAM);
    let hits_env = parse_env_usize_with(lookup, ENV_REPETITION_MAX_HITS);

    let any_enabled =
        prefix_on || budget_env.is_some_and(|n| n > 0) || ngram_env.is_some_and(|n| n > 0);
    if !any_enabled {
        return None;
    }
    let max_slots = budget_env.unwrap_or(0);
    let ngram = ngram_env
        .unwrap_or(default_prefix_register_rep_ngram())
        .min(MAX_PREFIX_REGISTER_NGRAM);
    let max_hits = hits_env
        .unwrap_or(default_prefix_register_rep_max_hits())
        .max(2);
    if max_slots == 0 && ngram == 0 {
        return None;
    }
    Some(RepetitionHaltGuard::new(max_slots, ngram, max_hits))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(v: &[f32], shape: &[usize]) -> Tensor {
        Tensor::from_vec(v.to_vec(), shape, &Device::Cpu).unwrap()
    }

    #[test]
    fn passes_parse_and_resolve() {
        assert_eq!("2".parse(), Ok(Passes::Count(2)));
        assert_eq!("auto".parse(), Ok(Passes::Auto));
        assert!("two".parse::<Passes>().is_err());
        assert_eq!(
            serde_json::from_str::<Passes>("3").unwrap(),
            Passes::Count(3)
        );
        assert_eq!(
            serde_json::from_str::<Passes>("\"auto\"").unwrap(),
            Passes::Auto
        );
        let lim = Limits { default: 1, max: 3 };
        assert_eq!(lim.resolve(None), Ok(1));
        assert_eq!(lim.resolve(Some(Passes::Count(3))), Ok(3));
        assert!(lim.resolve(Some(Passes::Count(4))).is_err());
        assert!(lim.resolve(Some(Passes::Count(0))).is_err());
        assert_eq!(lim.resolve_request(Some(Passes::Auto)), Ok((3, true)));
        assert_eq!(lim.resolve(Some(Passes::Auto)), Ok(3));
    }

    #[test]
    fn run_observed_tracks_convergence_and_halts_early_on_auto() {
        struct ConvergingMixer;
        impl Mixer for ConvergingMixer {
            fn passes(&self) -> usize {
                3
            }
            fn enter(&self, _anchor: &Tensor, prev: &Tensor, _p: usize) -> Result<Tensor> {
                Ok(prev.clone())
            }
        }
        let u = Unroll::new(4, 1, 3, 3).unwrap();
        let anchor = t(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 4]);

        // Identity span -> pass 1 has delta_rms == 0.0 <= 0.08 -> halts after 2 passes (skipping pass 2).
        let (states, trace) = run_observed(
            Some(&ConvergingMixer),
            &u,
            3,
            anchor.clone(),
            Some(0.08),
            true,
            |_call, h| Ok(h),
        )
        .unwrap();
        assert_eq!(states.len(), 2);
        assert!(trace.halted_early);
        assert_eq!(trace.passes_requested, 3);
        assert_eq!(trace.passes_executed, 2);
        assert_eq!(trace.laps.len(), 2);
        assert!(trace.laps[0].delta_rms.is_none());
        let d1 = trace.laps[1].delta_rms.unwrap();
        let c1 = trace.laps[1].cosine_sim.unwrap();
        assert!(d1 < 1e-5, "expected near-zero delta_rms, got {d1}");
        assert!(c1 > 0.9999, "expected near-1 cosine_sim, got {c1}");

        // Without halt threshold, all 3 passes execute and telemetry aggregates cleanly.
        let (states_full, trace_full) = run_observed(
            Some(&ConvergingMixer),
            &u,
            3,
            anchor,
            None,
            true,
            |call, h| &h + (call.pass as f64 + 1.0) * 0.5,
        )
        .unwrap();
        assert_eq!(states_full.len(), 3);
        assert!(!trace_full.halted_early);
        assert_eq!(trace_full.laps.len(), 3);
        assert!(trace_full.laps[1].delta_rms.unwrap() > 0.05);
        assert!(trace_full.laps[2].delta_rms.unwrap() > 0.05);

        let mut agg = LoopTelemetry::default();
        agg.merge_step(&trace_full, 3, 3, false);
        agg.merge_step(&trace_full, 3, 3, false);
        assert_eq!(agg.steps, 2);
        assert_eq!(agg.passes_executed, 3);
        assert_eq!(agg.laps.len(), 3);
    }

    #[test]
    fn unroll_appends_one_bank_per_extra_pass() {
        let u = Unroll::new(8, 2, 6, 3).unwrap();
        assert_eq!(u.total(), 16);
        assert_eq!(u.cache(1, 2), 1);
        assert_eq!(u.cache(3, 0), 3);
        assert_eq!(u.cache(2, 1), 8);
        assert_eq!(u.cache(5, 1), 11);
        assert_eq!(u.cache(2, 2), 12);
        // attention at 1, 3, 7: stock layers first, then each pass's copy of layer 3
        assert_eq!(
            u.expand(&|l| l == 1 || l == 3 || l == 7),
            vec![1, 3, 7, 9, 13]
        );
        assert!(Unroll::new(8, 6, 6, 1).is_err());
    }

    struct Add;
    impl Mixer for Add {
        fn passes(&self) -> usize {
            3
        }
        fn enter(&self, anchor: &Tensor, prev: &Tensor, _p: usize) -> Result<Tensor> {
            anchor + prev
        }
    }

    #[test]
    fn one_pass_never_touches_the_mixer() {
        struct Boom;
        impl Mixer for Boom {
            fn passes(&self) -> usize {
                3
            }
            fn enter(&self, _: &Tensor, _: &Tensor, _: usize) -> Result<Tensor> {
                hanzo_ml::bail!("mixer ran")
            }
            fn carry(&self, _: usize, _: &Tensor, _: &Tensor, _: usize) -> Result<Option<Tensor>> {
                hanzo_ml::bail!("carry ran")
            }
        }
        let u = Unroll::new(4, 1, 3, 3).unwrap();
        let mut seen = vec![];
        let out = run(Some(&Boom), &u, 1, t(&[1.0], &[1]), |c, h| {
            seen.push((c.layer, c.pass, c.cache));
            h + 1.0
        })
        .unwrap();
        assert_eq!(seen, vec![(1, 0, 1), (2, 0, 2)]);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].to_vec1::<f32>().unwrap(), vec![3.0]);
    }

    #[test]
    fn passes_chain_through_the_mixer_and_banks() {
        let u = Unroll::new(4, 1, 3, 3).unwrap();
        let mut seen = vec![];
        let states = run(Some(&Add), &u, 3, t(&[1.0], &[1]), |c, h| {
            seen.push((c.layer, c.pass, c.cache));
            h * 2.0
        })
        .unwrap();
        // pass 0: 1 -> 4; pass 1: (1 + 4) -> 20; pass 2: (1 + 20) -> 84
        let v: Vec<f32> = states
            .iter()
            .map(|s| s.to_vec1::<f32>().unwrap()[0])
            .collect();
        assert_eq!(v, vec![4.0, 20.0, 84.0]);
        assert_eq!(
            seen,
            vec![
                (1, 0, 1),
                (2, 0, 2),
                (1, 1, 4),
                (2, 1, 5),
                (1, 2, 6),
                (2, 2, 7)
            ]
        );
        assert!(run(Some(&Add), &u, 4, t(&[1.0], &[1]), |_, h| Ok(h)).is_err());
    }

    #[test]
    fn select_takes_each_rows_own_pass() {
        let s = vec![
            t(&[1.0, 2.0, 3.0], &[3, 1]),
            t(&[10.0, 20.0, 30.0], &[3, 1]),
            t(&[100.0, 200.0, 300.0], &[3, 1]),
        ];
        let out = select(&s, &[1, 3, 2]).unwrap();
        assert_eq!(
            out.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            vec![1.0, 200.0, 30.0]
        );
        assert!(select(&s, &[0, 1, 1]).is_err());
        assert!(select(&s, &[1, 4, 1]).is_err());
    }

    #[test]
    fn low_rank_matches_the_formula() {
        // hidden 2, rank 1: A = [1, 1], B = [1, 0]^T, g = [0.5, 0.5]
        let a = t(&[1.0, 1.0], &[1, 2]);
        let b = t(&[1.0, 0.0], &[2, 1]);
        let g = t(&[0.5, 0.5], &[2]);
        let m = LowRank::new(vec![a], vec![b], vec![g]).unwrap();
        let prev = t(&[3.0, 4.0], &[1, 1, 2]);
        let out = m
            .enter(&prev, &prev, 1)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        // B A h = [7, 0]; h + g * that = [6.5, 4]; rescaled to h's rms
        let (x, y) = (6.5f64, 4.0f64);
        let want = ((25.0f64 / 2.0 + 1e-6) / ((x * x + y * y) / 2.0 + 1e-6)).sqrt();
        assert!((out[0] as f64 - x * want).abs() < 1e-5, "{out:?}");
        assert!((out[1] as f64 - y * want).abs() < 1e-5, "{out:?}");
    }

    #[test]
    fn low_rank_init_is_the_identity_with_a_live_gradient_path() {
        let m = LowRank::init(8, 2, 3, DType::F32, &Device::Cpu).unwrap();
        assert_eq!(m.passes(), 3);
        let prev = Tensor::randn(0f32, 1.0, (1, 4, 8), &Device::Cpu).unwrap();
        let out = m.enter(&prev, &prev, 1).unwrap();
        let diff = (out - &prev)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(diff < 1e-5, "{diff}");
        assert!(
            m.a[0]
                .abs()
                .unwrap()
                .sum_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
                > 0.0
        );
        assert_eq!(
            m.b[0]
                .abs()
                .unwrap()
                .sum_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap(),
            0.0
        );
    }

    #[test]
    fn reasoning_effort_is_opt_in_auto_caps_at_trained_and_explicit_overrides() {
        let lim9 = Limits { default: 1, max: 9 };

        // Default (allow_effort_loops = false): reasoning_effort does NOT silently add loop passes.
        assert_eq!(
            lim9.resolve_request_with_policy(None, Some("high"), Some(3), false),
            Ok((1, false))
        );
        assert_eq!(
            lim9.resolve_request_with_policy(None, Some("xhigh"), Some(3), false),
            Ok((1, false))
        );

        // Opt-in (allow_effort_loops = true): reasoning_effort maps cleanly.
        assert_eq!(
            lim9.resolve_request_with_policy(None, None, Some(3), true),
            Ok((1, false))
        );
        assert_eq!(
            lim9.resolve_request_with_policy(None, Some("low"), Some(3), true),
            Ok((1, false))
        );
        assert_eq!(
            lim9.resolve_request_with_policy(None, Some("medium"), Some(3), true),
            Ok((2, false))
        );
        assert_eq!(
            lim9.resolve_request_with_policy(
                None,
                Some(crate::request::ReasoningEffort::High.as_str()),
                Some(3),
                true
            ),
            Ok((3, false))
        );
        assert_eq!(
            lim9.resolve_request_with_policy(
                None,
                Some(crate::request::ReasoningEffort::XHigh.as_str()),
                Some(3),
                true
            ),
            Ok((9, false))
        );

        // Passes::Auto caps at trained passes (3) on a 9x server by default.
        assert_eq!(
            lim9.resolve_request_with_policy(Some(Passes::Auto), Some("low"), Some(3), false),
            Ok((3, true))
        );

        // Explicit passes always overrides both default and opt-in effort mapping; 10 is rejected.
        assert_eq!(
            lim9.resolve_request_with_policy(Some(Passes::Count(1)), Some("xhigh"), Some(3), true),
            Ok((1, false))
        );
        assert_eq!(
            lim9.resolve_request_with_policy(Some(Passes::Count(5)), Some("low"), Some(3), false),
            Ok((5, false))
        );
        assert_eq!(
            lim9.resolve_request_with_policy(Some(Passes::Count(9)), Some("low"), Some(3), false),
            Ok((9, false))
        );
        assert!(lim9
            .resolve_request_with_policy(Some(Passes::Count(10)), None, Some(3), false)
            .is_err());

        // Non-looped model (max=1) ignores implicit reasoning effort cleanly.
        let lim1 = Limits { default: 1, max: 1 };
        assert_eq!(
            lim1.resolve_request_with_policy(None, Some("xhigh"), None, true),
            Ok((1, false))
        );
        assert!(lim1
            .resolve_request_with_policy(Some(Passes::Count(2)), None, None, false)
            .is_err());
    }

    #[test]
    fn capture_guard_suppresses_observations_and_telemetry_preserves_requested_budget() {
        begin_step_observation(true);
        assert!(step_observe());
        assert!(step_auto_halt());
        {
            let _guard = suppress_observation_for_capture();
            assert!(!step_observe());
            assert!(!step_auto_halt());
        }
        assert!(step_observe());
        assert!(step_auto_halt());

        // Step 0 halts early at 2 of 9 requested; subsequent decode step runs 2.
        // passes_requested must preserve the original budget (9), not mutate to 2.
        let mut tel = LoopTelemetry::default();
        let step0 = StepLapTrace {
            passes_requested: 9,
            passes_executed: 2,
            halted_early: true,
            adaptive_mode: false,
            halt_threshold: Some(0.08),
            trained_passes: Some(3),
            laps: vec![
                LapStat {
                    pass: 0,
                    delta_rms: None,
                    cosine_sim: None,
                    duration_ms: 10.0,
                },
                LapStat {
                    pass: 1,
                    delta_rms: Some(0.05),
                    cosine_sim: Some(0.998),
                    duration_ms: 12.0,
                },
            ],
        };
        tel.merge_step(&step0, 9, 2, true);
        let step1 = StepLapTrace {
            passes_requested: 2,
            passes_executed: 2,
            halted_early: false,
            adaptive_mode: false,
            halt_threshold: None,
            trained_passes: Some(3),
            laps: vec![
                LapStat {
                    pass: 0,
                    delta_rms: None,
                    cosine_sim: None,
                    duration_ms: 8.0,
                },
                LapStat {
                    pass: 1,
                    delta_rms: Some(0.04),
                    cosine_sim: Some(0.999),
                    duration_ms: 9.0,
                },
            ],
        };
        tel.merge_step(&step1, 2, 2, true);
        assert_eq!(tel.passes_requested, 9);
        assert_eq!(tel.passes_selected, 2);
        assert_eq!(tel.passes_executed, 2);
        assert_eq!(tel.halt_delta_rms, Some(0.05));
        assert_eq!(tel.trained_passes, Some(3));
        assert!(tel.halted_early);
        assert_eq!(tel.steps, 2);
    }

    #[test]
    fn effort_loops_defaults_enabled_without_env_var() {
        // Default policy with ENGINE_ZEN7_EFFORT_LOOPS unset is enabled (true).
        if std::env::var_os("ENGINE_ZEN7_EFFORT_LOOPS").is_none() {
            assert!(effort_loops_enabled());
            let lim9 = Limits { default: 1, max: 9 };
            assert_eq!(
                lim9.resolve_request_with_effort(None, Some("low")),
                Ok((1, false))
            );
            assert_eq!(
                lim9.resolve_request_with_effort(None, Some("medium")),
                Ok((2, false))
            );
            assert_eq!(
                lim9.resolve_request_with_effort(None, Some("high")),
                Ok((3, false))
            );
            assert_eq!(
                lim9.resolve_request_with_effort(None, Some("xhigh")),
                Ok((9, false))
            );
        }
    }

    #[test]
    fn adaptive_early_exit_triggers_at_pass1_on_converged_hidden_states() {
        struct PassThroughMixer;
        impl Mixer for PassThroughMixer {
            fn passes(&self) -> usize {
                3
            }
            fn enter(&self, _anchor: &Tensor, prev: &Tensor, _p: usize) -> Result<Tensor> {
                Ok(prev.clone())
            }
        }
        let u = Unroll::new(4, 1, 3, 3).unwrap();
        let anchor = t(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 4]);
        let gate = AdaptiveGateConfig::adaptive(0.08);

        // Near-identity span (easy/boilerplate token): delta_0 == 0.0 <= 0.08 -> exits at 1 pass.
        let (states, trace) = run_observed_adaptive(
            Some(&PassThroughMixer),
            &u,
            3,
            anchor,
            Some(gate),
            true,
            |_call, h| Ok(h),
        )
        .unwrap();

        assert_eq!(states.len(), 1);
        assert!(trace.halted_early);
        assert!(trace.adaptive_mode);
        assert_eq!(trace.passes_requested, 3);
        assert_eq!(trace.passes_executed, 1);
        assert_eq!(trace.laps.len(), 1);
        assert!(trace.laps[0].delta_rms.unwrap() < 1e-5);

        let mut tel = LoopTelemetry::default();
        tel.merge_step(&trace, 3, 1, true);
        assert_eq!(tel.loop_mode.as_deref(), Some("adaptive"));
        assert_eq!(tel.exit_reason.as_deref(), Some("adaptive_converged"));
        assert_eq!(tel.passes_requested, 3);
        assert_eq!(tel.passes_executed, 1);
        assert_eq!(tel.max_passes_executed, Some(1));
        assert!((tel.avg_passes.unwrap() - 1.0).abs() < 1e-5);
        assert!((tel.early_exit_rate.unwrap() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn adaptive_deeper_passes_trigger_on_non_converged_states() {
        struct PassThroughMixer;
        impl Mixer for PassThroughMixer {
            fn passes(&self) -> usize {
                3
            }
            fn enter(&self, _anchor: &Tensor, prev: &Tensor, _p: usize) -> Result<Tensor> {
                Ok(prev.clone())
            }
        }
        let u = Unroll::new(4, 1, 3, 3).unwrap();
        let anchor = t(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 4]);
        let gate = AdaptiveGateConfig::adaptive(0.08);

        // Non-converged hard reasoning token: large residual shift on every pass -> runs all 3 passes.
        let (states_hard, trace_hard) = run_observed_adaptive(
            Some(&PassThroughMixer),
            &u,
            3,
            anchor.clone(),
            Some(gate),
            true,
            |call, h| &h + (call.pass as f64 + 1.0) * 2.0,
        )
        .unwrap();
        assert_eq!(states_hard.len(), 3);
        assert!(!trace_hard.halted_early);
        assert!(trace_hard.adaptive_mode);
        assert_eq!(trace_hard.passes_executed, 3);
        assert!(trace_hard.laps[0].delta_rms.unwrap() > 0.08);
        assert!(trace_hard.laps[1].delta_rms.unwrap() > 0.08);

        let mut tel_hard = LoopTelemetry::default();
        tel_hard.merge_step(&trace_hard, 3, 3, true);
        assert_eq!(tel_hard.exit_reason.as_deref(), Some("adaptive_max_passes"));
        assert!((tel_hard.avg_passes.unwrap() - 3.0).abs() < 1e-5);
        assert!((tel_hard.early_exit_rate.unwrap() - 0.0).abs() < 1e-5);

        // Pass 0 shifts strongly (delta_0 > 0.08), pass 1 converges (delta_1 == 0.0 <= 0.08) -> exits at 2 passes.
        let (states_mid, trace_mid) = run_observed_adaptive(
            Some(&PassThroughMixer),
            &u,
            3,
            anchor,
            Some(gate),
            true,
            |call, h| {
                if call.pass == 0 {
                    &h + 5.0
                } else {
                    Ok(h)
                }
            },
        )
        .unwrap();
        assert_eq!(states_mid.len(), 2);
        assert!(trace_mid.halted_early);
        assert_eq!(trace_mid.passes_executed, 2);
        assert!(trace_mid.laps[0].delta_rms.unwrap() > 0.08);
        assert!(trace_mid.laps[1].delta_rms.unwrap() < 1e-5);
    }

    #[test]
    fn adaptive_loop_telemetry_reports_accurate_avg_passes_and_early_exit_rate() {
        let mut tel = LoopTelemetry::default();
        let mk_step = |executed: usize, halted: bool, delta: f32| StepLapTrace {
            passes_requested: 3,
            passes_executed: executed,
            halted_early: halted,
            adaptive_mode: true,
            halt_threshold: Some(0.08),
            trained_passes: Some(3),
            laps: (0..executed)
                .map(|p| LapStat {
                    pass: p,
                    delta_rms: Some(delta),
                    cosine_sim: Some(0.99),
                    duration_ms: 4.0,
                })
                .collect(),
        };

        // 4 steps with budget 3: [3, 2, 1, 1] -> avg = 7/4 = 1.75, max = 3, early_exit_rate = 3/4 = 0.75.
        tel.merge_step(&mk_step(3, false, 0.25), 3, 3, true);
        tel.merge_step(&mk_step(2, true, 0.04), 3, 2, true);
        tel.merge_step(&mk_step(1, true, 0.01), 3, 1, true);
        tel.merge_step(&mk_step(1, false, 0.01), 1, 1, true);

        assert_eq!(tel.steps, 4);
        assert_eq!(tel.passes_requested, 3);
        assert_eq!(tel.max_passes_executed, Some(3));
        assert_eq!(tel.passes_executed, 1);
        assert!((tel.avg_passes.unwrap() - 1.75).abs() < 1e-5);
        assert!((tel.early_exit_rate.unwrap() - 0.75).abs() < 1e-5);
        let json = serde_json::to_value(&tel).unwrap();
        assert_eq!(json["total_passes_executed"], 7);
        assert_eq!(json["early_exit_steps"], 3);
        assert_eq!(serde_json::from_value::<LoopTelemetry>(json).unwrap(), tel);
        assert_eq!(tel.exit_reason.as_deref(), Some("adaptive_converged"));
        assert_eq!(tel.loop_mode.as_deref(), Some("adaptive"));
    }

    #[test]
    fn fixed_depth_reports_zero_early_exits_and_reads_older_receipts() {
        let mut tel = LoopTelemetry::default();
        let step = StepLapTrace {
            passes_requested: 3,
            passes_executed: 3,
            ..Default::default()
        };
        for _ in 0..4 {
            tel.merge_step(&step, 3, 3, false);
        }
        let mut json = serde_json::to_value(&tel).unwrap();
        assert_eq!(json["steps"], 4);
        assert_eq!(json["total_passes_executed"], 12);
        assert_eq!(json["early_exit_steps"], 0);

        // Older receipts omitted these counters. Do not infer a measured
        // count from the requested budget when reading those receipts.
        let map = json.as_object_mut().unwrap();
        map.remove("total_passes_executed");
        map.remove("early_exit_steps");
        let legacy: LoopTelemetry = serde_json::from_value(json).unwrap();
        assert_eq!(legacy.steps, 4);
        assert_eq!(legacy.total_passes_executed, 0);
    }

    #[test]
    fn logit_margin_entropy_gates_confident_vs_uncertain_tokens() {
        let confident = t(&[12.0, 0.0, 0.0, 0.0], &[1, 1, 4]);
        let (margin_hi, ent_lo) = logit_margin_entropy(&confident).unwrap();
        assert!((margin_hi - 12.0).abs() < 1e-4);
        assert!(ent_lo < 1e-3, "expected near-zero entropy, got {ent_lo}");

        let uncertain = t(&[1.0, 1.0, 1.0, 1.0], &[1, 1, 4]);
        let (margin_lo, ent_hi) = logit_margin_entropy(&uncertain).unwrap();
        assert!(margin_lo < 1e-5);
        assert!((ent_hi - (4.0f32).ln()).abs() < 1e-4);

        let gate = AdaptiveGateConfig {
            epsilon: 0.05,
            allow_pass0_exit: true,
            logit_margin_threshold: Some(4.0),
            logit_entropy_threshold: Some(0.25),
        };
        assert!(gate.should_exit_early(0, 3, Some(0.30), Some(margin_hi), Some(ent_lo)));
        assert!(!gate.should_exit_early(0, 3, Some(0.30), Some(margin_lo), Some(ent_hi)));
    }

    #[test]
    fn loop_mode_parse_and_adaptive_limits_resolution() {
        assert_eq!("fixed".parse(), Ok(LoopMode::Fixed));
        assert_eq!("adaptive".parse(), Ok(LoopMode::Adaptive));
        assert!("bogus".parse::<LoopMode>().is_err());
        assert_eq!("adaptive".parse(), Ok(Passes::Adaptive));
        assert_eq!(
            serde_json::from_str::<Passes>("\"adaptive\"").unwrap(),
            Passes::Adaptive
        );

        let lim3 = Limits { default: 1, max: 3 };
        // Adaptive server mode with omitted `passes` activates adaptive 3-pass budget.
        assert_eq!(
            lim3.resolve_request_with_mode(None, None, Some(3), true, LoopMode::Adaptive),
            Ok((3, true, LoopMode::Adaptive))
        );
        // Explicit `passes=1` overrides adaptive server mode back to fixed 1-pass.
        assert_eq!(
            lim3.resolve_request_with_mode(
                Some(Passes::Count(1)),
                None,
                Some(3),
                true,
                LoopMode::Adaptive
            ),
            Ok((1, false, LoopMode::Fixed))
        );
        // Explicit `passes="adaptive"` activates adaptive even on a fixed-default server.
        assert_eq!(
            lim3.resolve_request_with_mode(
                Some(Passes::Adaptive),
                None,
                Some(3),
                false,
                LoopMode::Fixed
            ),
            Ok((3, true, LoopMode::Adaptive))
        );
    }

    #[test]
    fn prefix_register_autotune_and_validation() {
        let nano = PrefixRegisterConfig::autotune(1024, 151_936, 2, true);
        assert_eq!(nano.slots, 2);
        assert_eq!(nano.top_k, 128);
        assert_eq!(nano.max_reasoning_slots, 256);
        assert!((nano.tau - 1.0).abs() < 1e-6);
        assert!(nano.validate().is_ok());

        let flagship = PrefixRegisterConfig::autotune(4096, 248_320, 3, true);
        assert_eq!(flagship.slots, 4);
        assert_eq!(flagship.top_k, 128);
        assert_eq!(flagship.max_reasoning_slots, 512);
        assert!((flagship.tau - 0.85).abs() < 1e-6);
        assert!(flagship.validate().is_ok());

        let small_vocab = PrefixRegisterConfig::autotune(2048, 8_192, 2, false);
        assert_eq!(small_vocab.top_k, 64);

        let mut bad = flagship.clone();
        bad.slots = 0;
        assert!(bad.validate().is_err());

        let mut bad_tau = flagship.clone();
        bad_tau.tau = 0.0;
        assert!(bad_tau.validate().is_err());

        let mut bad_hits = flagship;
        bad_hits.repetition_max_hits = 1;
        assert!(bad_hits.validate().is_err());
    }

    #[test]
    fn prefix_register_projects_untied_manifold_with_rms_match() {
        // V = 5, D = 4 untied E_in and W_out
        let embed = t(
            &[
                2.0, 0.0, 0.0, 0.0, // token 0: rms = 1.0
                0.0, 2.0, 0.0, 0.0, // token 1: rms = 1.0
                0.0, 0.0, 2.0, 0.0, // token 2: rms = 1.0
                0.0, 0.0, 0.0, 2.0, // token 3: rms = 1.0
                1.0, 1.0, 1.0, 1.0, // token 4: rms = 1.0
            ],
            &[5, 4],
        );
        let lm_head = t(
            &[
                10.0, 0.0, 0.0, 0.0, // selects token 0 strongly when h = [1, 0, 0, 0]
                0.0, 10.0, 0.0, 0.0, // selects token 1 strongly when h = [0, 1, 0, 0]
                0.0, 0.0, 1.0, 0.0, //
                0.0, 0.0, 0.0, 1.0, //
                0.0, 0.0, 0.0, 0.0, //
            ],
            &[5, 4],
        );
        let cfg = PrefixRegisterConfig {
            slots: 2,
            top_k: 2,
            tau: 1.0,
            bos_count: 1,
            match_embed_rms: true,
            ..Default::default()
        };
        let reg = PrefixRegister::new(cfg, &embed).unwrap();
        assert!((reg.ref_rms() - 1.0).abs() < 1e-4);

        let hidden = t(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], &[2, 1, 4]);
        let (z, logits) = reg
            .project_hidden_to_embed(&hidden, &lm_head, &embed)
            .unwrap();
        assert_eq!(z.dims(), &[2, 1, 4]);
        assert_eq!(logits.dims(), &[2, 1, 5]);

        let zv = z.to_vec3::<f32>().unwrap();
        // Row 0 concentrates on E_in[0] = [2, 0, 0, 0] with RMS matched to 1.0.
        assert!(zv[0][0][0] > 1.99);
        assert!(zv[1][0][1] > 1.99);
        for row in &zv {
            let rms = (row[0].iter().map(|x| x * x).sum::<f32>() / 4.0).sqrt();
            assert!((rms - 1.0).abs() < 1e-3, "expected RMS ~1.0, got {rms}");
        }

        // Zero-vector safety: uniform logits must never produce NaN.
        let zeros = t(&[0.0; 4], &[1, 4]);
        let (z0, _) = reg
            .project_hidden_to_embed(&zeros, &lm_head, &embed)
            .unwrap();
        for v in z0.flatten_all().unwrap().to_vec1::<f32>().unwrap() {
            assert!(v.is_finite(), "non-finite value {v}");
        }
    }

    #[test]
    fn prefix_register_inject_and_o1_overwrite() {
        let embed = t(&[1.0; 16], &[4, 4]);
        let cfg = PrefixRegisterConfig {
            slots: 2,
            top_k: 4,
            bos_count: 1,
            ..Default::default()
        };
        let reg = PrefixRegister::new(cfg, &embed).unwrap();

        // B = 2, T = 3, D = 2
        let prompt = t(
            &[
                1.0, 1.0, 2.0, 2.0, 3.0, 3.0, // row 0: [BOS=1, x2=2, x3=3]
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, // row 1: all-pad
            ],
            &[2, 3, 2],
        );
        let slots1 = t(
            &[
                10.0, 10.0, 11.0, 11.0, // row 0 slots
                20.0, 20.0, 21.0, 21.0, // row 1 slots
            ],
            &[2, 2, 2],
        );
        let mask = t(&[1.0, 1.0, 1.0, 0.0, 0.0, 0.0], &[2, 3]);

        let (injected, new_mask) = reg.inject(&prompt, &slots1, Some(&mask)).unwrap();
        assert_eq!(injected.dims(), &[2, 5, 2]);
        let iv = injected.to_vec3::<f32>().unwrap();
        // Row 0 layout: [BOS(1), z1(10), z2(11), x2(2), x3(3)]
        assert_eq!(iv[0][0], [1.0, 1.0]);
        assert_eq!(iv[0][1], [10.0, 10.0]);
        assert_eq!(iv[0][2], [11.0, 11.0]);
        assert_eq!(iv[0][3], [2.0, 2.0]);
        assert_eq!(iv[0][4], [3.0, 3.0]);

        // All-pad row 1 stays masked 0; active row 0 gets 1s for injected slots.
        let mv = new_mask.unwrap().to_vec2::<f32>().unwrap();
        assert_eq!(mv[0], vec![1.0, 1.0, 1.0, 1.0, 1.0]);
        assert_eq!(mv[1], vec![0.0, 0.0, 0.0, 0.0, 0.0]);

        // O(1) overwrite keeps sequence length fixed at 5 while updating slots 1..3.
        let slots2 = t(
            &[
                90.0, 90.0, 91.0, 91.0, //
                92.0, 92.0, 93.0, 93.0, //
            ],
            &[2, 2, 2],
        );
        let updated = reg.overwrite(&injected, &slots2).unwrap();
        assert_eq!(updated.dims(), &[2, 5, 2]);
        let uv = updated.to_vec3::<f32>().unwrap();
        assert_eq!(uv[0][0], [1.0, 1.0]);
        assert_eq!(uv[0][1], [90.0, 90.0]);
        assert_eq!(uv[0][2], [91.0, 91.0]);
        assert_eq!(uv[0][3], [2.0, 2.0]);
        assert_eq!(uv[0][4], [3.0, 3.0]);
    }

    #[test]
    fn repetition_halt_guard_stops_cycles_and_budget() {
        let mut g = RepetitionHaltGuard::new(32, 3, 2);
        for tok in [1, 2, 3, 4, 5, 1, 2] {
            assert_eq!(g.observe(tok), ReasoningBudgetAction::Continue);
        }
        // Second occurrence of [1, 2, 3] triggers repetition halt.
        assert_eq!(g.observe(3), ReasoningBudgetAction::HaltRepetition);

        let mut budgeted = RepetitionHaltGuard::new(4, 0, 2);
        assert_eq!(budgeted.observe(10), ReasoningBudgetAction::Continue);
        assert_eq!(budgeted.observe(11), ReasoningBudgetAction::Continue);
        assert_eq!(budgeted.observe(12), ReasoningBudgetAction::Continue);
        assert_eq!(budgeted.observe(13), ReasoningBudgetAction::HaltBudget);
    }

    #[test]
    fn prefix_register_sota_manifold_and_100hop_invariance() {
        // Untied E_in (rms = 0.5) and W_out (amplified 20x) to stress manifold drift.
        let embed = t(
            &[
                1.0, 0.0, 0.0, 0.0, // token 0: rms = 0.5
                0.0, 1.0, 0.0, 0.0, // token 1: rms = 0.5
                0.0, 0.0, 1.0, 0.0, // token 2: rms = 0.5
                0.0, 0.0, 0.0, 1.0, // token 3: rms = 0.5
            ],
            &[4, 4],
        );
        let lm_head = t(
            &[
                20.0, 0.0, 0.0, 0.0, //
                0.0, 20.0, 0.0, 0.0, //
                0.0, 0.0, 20.0, 0.0, //
                0.0, 0.0, 0.0, 20.0, //
            ],
            &[4, 4],
        );
        let cfg = PrefixRegisterConfig::autotune(2048, 4, 3, true);
        assert_eq!(cfg.slots, 4);
        assert_eq!(cfg.top_k, 4);
        let reg = PrefixRegister::new(cfg.clone(), &embed).unwrap();
        assert!((reg.ref_rms() - 0.5).abs() < 1e-4);

        // Prompt: B=1, T=3, D=4 -> injected sequence length stays fixed at T + M = 7 across 100 hops.
        let prompt = t(
            &[
                0.5, 0.5, 0.5, 0.5, // BOS
                0.1, 0.2, 0.3, 0.4, // x2
                0.4, 0.3, 0.2, 0.1, // x3
            ],
            &[1, 3, 4],
        );
        let init_slots = t(&[0.5; 16], &[1, 4, 4]);
        let (mut seq, _) = reg.inject(&prompt, &init_slots, None).unwrap();
        assert_eq!(seq.dims(), &[1, 7, 4]);

        for hop in 0..100usize {
            // Simulate drifted off-manifold hidden states (10x norm blowup) at 4 slots.
            let mut raw = vec![0.0f32; 16];
            for s in 0..4 {
                raw[s * 4 + ((hop + s) % 4)] = 10.0;
            }
            let h_drifted = t(&raw, &[1, 4, 4]);
            let (projected, _) = reg
                .project_hidden_to_embed(&h_drifted, &lm_head, &embed)
                .unwrap();
            seq = reg.overwrite(&seq, &projected).unwrap();
            assert_eq!(seq.dims(), &[1, 7, 4]);

            // Every committed slot matches E_in's native RMS (0.5) and stays finite.
            let sv = seq.to_vec3::<f32>().unwrap();
            for slot in 1..=4 {
                let rms = (sv[0][slot].iter().map(|x| x * x).sum::<f32>() / 4.0).sqrt();
                assert!((rms - 0.5).abs() < 1e-3, "hop {hop} slot {slot} rms={rms}");
            }
            assert_eq!(sv[0][0], [0.5, 0.5, 0.5, 0.5]);
            assert_eq!(sv[0][5], [0.1, 0.2, 0.3, 0.4]);
            assert_eq!(sv[0][6], [0.4, 0.3, 0.2, 0.1]);
        }

        // Verify repetition-loop guard saves >90% of a 512-slot budget on an 8-token cycle.
        let mut guard = RepetitionHaltGuard::from_config(&cfg);
        let mut halted_step = None;
        for step in 0..cfg.max_reasoning_slots {
            if guard.observe((step % 8) as u32) != ReasoningBudgetAction::Continue {
                halted_step = Some(step + 1);
                break;
            }
        }
        let stopped = halted_step.expect("periodic 8-token loop must halt early");
        assert!(stopped < 40, "expected >90% budget savings, halted at {stopped}/512");
    }

    fn env_lookup<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |k| {
            pairs
                .iter()
                .find(|&&(pk, _)| pk == k)
                .map(|&(_, v)| v.to_string())
        }
    }

    #[test]
    fn prefix_register_from_env_or_autotune_and_guard_helper() {
        // Default OFF when unset or explicitly 0.
        assert!(
            PrefixRegisterConfig::from_lookup_or_autotune(&env_lookup(&[]), 4096, 151_936, 3, true)
                .is_none()
        );
        assert!(PrefixRegisterConfig::from_lookup_or_autotune(
            &env_lookup(&[(ENV_PREFIX_REGISTER, "0")]),
            4096,
            151_936,
            3,
            true
        )
        .is_none());
        assert!(reasoning_guard_from_lookup(&env_lookup(&[])).is_none());
        assert!(reasoning_guard_from_lookup(&env_lookup(&[
            (ENV_PREFIX_REGISTER, "0"),
            (ENV_REASONING_BUDGET, "0"),
            (ENV_REPETITION_NGRAM, "0"),
        ]))
        .is_none());

        // Opt-in with zero manual tuning uses autotune defaults.
        let auto = PrefixRegisterConfig::from_lookup_or_autotune(
            &env_lookup(&[(ENV_PREFIX_REGISTER, "1")]),
            4096,
            248_320,
            3,
            true,
        )
        .unwrap();
        assert_eq!(
            auto,
            PrefixRegisterConfig::autotune(4096, 248_320, 3, true)
        );
        assert!(auto.validate().is_ok());

        // Single-knob overrides compose cleanly; max_hits < 2 clamps when ngram > 0.
        let overridden = PrefixRegisterConfig::from_lookup_or_autotune(
            &env_lookup(&[
                (ENV_PREFIX_REGISTER, "true"),
                (ENV_REASONING_BUDGET, "128"),
                (ENV_REPETITION_NGRAM, "5"),
                (ENV_REPETITION_MAX_HITS, "1"),
            ]),
            1024,
            16_384,
            2,
            false,
        )
        .unwrap();
        assert_eq!(overridden.slots, 2);
        assert_eq!(overridden.top_k, 64);
        assert_eq!(overridden.max_reasoning_slots, 128);
        assert_eq!(overridden.repetition_ngram, 5);
        assert_eq!(overridden.repetition_max_hits, 2);
        assert!(overridden.validate().is_ok());

        // Guard helper defaults when ENGINE_PREFIX_REGISTER=1: budget=0, ngram=8, max_hits=3.
        let guard_default =
            reasoning_guard_from_lookup(&env_lookup(&[(ENV_PREFIX_REGISTER, "1")])).unwrap();
        assert_eq!(guard_default.max_slots(), 0);
        assert_eq!(guard_default.ngram(), 8);
        assert_eq!(guard_default.max_hits(), 3);
        assert!(guard_default.is_enabled());

        // Budget-only guard without ENGINE_PREFIX_REGISTER.
        let guard_budget = reasoning_guard_from_lookup(&env_lookup(&[
            (ENV_REASONING_BUDGET, "64"),
            (ENV_REPETITION_NGRAM, "0"),
        ]))
        .unwrap();
        assert_eq!(guard_budget.max_slots(), 64);
        assert_eq!(guard_budget.ngram(), 0);
        assert!(guard_budget.is_enabled());

        // Disabled when max_slots=0 && ngram=0 even if ENGINE_PREFIX_REGISTER=1.
        assert!(reasoning_guard_from_lookup(&env_lookup(&[
            (ENV_PREFIX_REGISTER, "1"),
            (ENV_REASONING_BUDGET, "0"),
            (ENV_REPETITION_NGRAM, "0"),
        ]))
        .is_none());

        // Direct RepetitionHaltGuard(0, 0, _) is disabled and never records history.
        let mut disabled = RepetitionHaltGuard::new(0, 0, 3);
        assert!(!disabled.is_enabled());
        for tok in 0..32u32 {
            assert_eq!(disabled.observe(tok % 2), ReasoningBudgetAction::Continue);
        }
        assert_eq!(disabled.steps(), 0);
    }

    #[test]
    fn prefix_register_edge_cases_bos0_topk_gt_vocab_slots1_and_half_dtypes() {
        // bos_count = 0, top_k > vocab, slots = 1.
        let embed = t(
            &[
                2.0, 0.0, 0.0, 0.0, // token 0
                0.0, 2.0, 0.0, 0.0, // token 1
                0.0, 0.0, 2.0, 0.0, // token 2
            ],
            &[3, 4],
        );
        let lm_head = t(
            &[
                8.0, 0.0, 0.0, 0.0, //
                0.0, 8.0, 0.0, 0.0, //
                0.0, 0.0, 8.0, 0.0, //
            ],
            &[3, 4],
        );
        let cfg = PrefixRegisterConfig {
            slots: 1,
            top_k: 64, // > vocab (3)
            tau: 1.0,
            bos_count: 0,
            match_embed_rms: true,
            ..Default::default()
        };
        let reg = PrefixRegister::new(cfg, &embed).unwrap();

        let prompt = t(&[1.0; 8], &[1, 2, 4]);
        let slot0 = t(&[9.0; 4], &[1, 1, 4]);
        let mask = t(&[1.0, 1.0], &[1, 2]);
        let (injected, inj_mask) = reg.inject(&prompt, &slot0, Some(&mask)).unwrap();
        assert_eq!(injected.dims(), &[1, 3, 4]);
        assert_eq!(inj_mask.unwrap().to_vec2::<f32>().unwrap(), vec![vec![1.0, 1.0, 1.0]]);
        let iv = injected.to_vec3::<f32>().unwrap();
        assert_eq!(iv[0][0], [9.0, 9.0, 9.0, 9.0]);
        assert_eq!(iv[0][1], [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(iv[0][2], [1.0, 1.0, 1.0, 1.0]);

        let hidden = t(&[1.0, 0.0, 0.0, 0.0], &[1, 1, 4]);
        let (proj, logits) = reg
            .project_hidden_to_embed(&hidden, &lm_head, &embed)
            .unwrap();
        assert_eq!(proj.dims(), &[1, 1, 4]);
        assert_eq!(logits.dims(), &[1, 1, 3]);
        let updated = reg.overwrite(&injected, &proj).unwrap();
        assert_eq!(updated.dims(), &[1, 3, 4]);
        let uv = updated.to_vec3::<f32>().unwrap();
        assert!(uv[0][0][0] > 1.99);
        assert_eq!(uv[0][1], [1.0, 1.0, 1.0, 1.0]);

        // f16 and bf16 input/weight dtypes preserve target dtype and finite RMS-matched output.
        for dt in [DType::F16, DType::BF16] {
            let emb_dt = embed.to_dtype(dt).unwrap();
            let head_dt = lm_head.to_dtype(dt).unwrap();
            let h_dt = hidden.to_dtype(dt).unwrap();
            let reg_dt = PrefixRegister::new(
                PrefixRegisterConfig {
                    slots: 1,
                    top_k: 64,
                    tau: 1.0,
                    bos_count: 0,
                    match_embed_rms: true,
                    ..Default::default()
                },
                &emb_dt,
            )
            .unwrap();
            let (z_dt, l_dt) = reg_dt
                .project_hidden_to_embed(&h_dt, &head_dt, &emb_dt)
                .unwrap();
            assert_eq!(z_dt.dtype(), dt);
            assert_eq!(l_dt.dtype(), DType::F32);
            let zv = z_dt
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            assert!(zv[0] > 1.9, "dtype {dt:?} produced {zv:?}");
            let rms = (zv.iter().map(|x| x * x).sum::<f32>() / 4.0).sqrt();
            assert!((rms - 1.0).abs() < 0.05, "dtype {dt:?} rms={rms}");
            for v in zv {
                assert!(v.is_finite(), "dtype {dt:?} non-finite {v}");
            }
        }
    }

    #[test]
    fn prefix_register_masks_non_finite_logits_deterministically() {
        // V = 4, D = 4: tokens 1, 2, 3 are masked (-inf / NaN / -inf) while token 0 is finite.
        // With top_k = 3, masked entries enter the top-k candidate slice alongside token 0;
        // their softmax weights must be exact 0.0 (never corrupting z).
        let embed = t(
            &[
                2.0, 0.0, 0.0, 0.0, // token 0 (only finite logit)
                0.0, 2.0, 0.0, 0.0, // token 1 (-inf)
                0.0, 0.0, 2.0, 0.0, // token 2 (NaN)
                0.0, 0.0, 0.0, 2.0, // token 3 (-inf)
            ],
            &[4, 4],
        );
        let cfg = PrefixRegisterConfig {
            slots: 1,
            top_k: 3,
            tau: 1.0,
            bos_count: 1,
            match_embed_rms: true,
            ..Default::default()
        };
        let reg = PrefixRegister::new(cfg, &embed).unwrap();

        let masked = t(
            &[0.5, f32::NEG_INFINITY, f32::NAN, f32::NEG_INFINITY],
            &[1, 4],
        );
        let z = reg
            .project_logits_to_embed(&masked, &embed, DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!((z[0] - 2.0).abs() < 1e-4, "expected exact token 0, got {z:?}");
        assert!(z[1].abs() < 1e-5 && z[2].abs() < 1e-5 && z[3].abs() < 1e-5, "{z:?}");

        // Deterministic tie-breaking with -0.0 and +0.0 selects lowest token indices (0, 1).
        let tied = t(&[0.0, -0.0, 0.0, -0.0], &[1, 4]);
        let reg_tie = PrefixRegister::new(
            PrefixRegisterConfig {
                slots: 1,
                top_k: 2,
                tau: 1.0,
                bos_count: 1,
                match_embed_rms: false,
                ..Default::default()
            },
            &embed,
        )
        .unwrap();
        let z_tie = reg_tie
            .project_logits_to_embed(&tied, &embed, DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!((z_tie[0] - 1.0).abs() < 1e-5 && (z_tie[1] - 1.0).abs() < 1e-5, "{z_tie:?}");
        assert_eq!(z_tie[2], 0.0);
        assert_eq!(z_tie[3], 0.0);
    }

    #[test]
    fn prefix_register_rejects_unknown_fields_empty_shapes_and_slot_mismatch() {
        // Serde deny_unknown_fields.
        let bad_json = r#"{"slots": 2, "bogus_field": true}"#;
        assert!(serde_json::from_str::<PrefixRegisterConfig>(bad_json).is_err());

        // repetition_ngram > MAX_PREFIX_REGISTER_NGRAM rejected by validate().
        let bad_ngram = PrefixRegisterConfig {
            repetition_ngram: MAX_PREFIX_REGISTER_NGRAM + 1,
            ..Default::default()
        };
        assert!(bad_ngram.validate().is_err());

        // Empty vocab / zero leading dim rejected without panic.
        let embed = t(&[1.0; 8], &[2, 4]);
        let reg = PrefixRegister::new(
            PrefixRegisterConfig {
                slots: 2,
                top_k: 2,
                ..Default::default()
            },
            &embed,
        )
        .unwrap();
        let empty_embed = Tensor::zeros((0, 4), DType::F32, &Device::Cpu).unwrap();
        let logits_empty = Tensor::zeros((1, 0), DType::F32, &Device::Cpu).unwrap();
        assert!(reg
            .project_logits_to_embed(&logits_empty, &empty_embed, DType::F32)
            .is_err());
        let zero_batch_logits = Tensor::zeros((0, 2), DType::F32, &Device::Cpu).unwrap();
        assert!(reg
            .project_logits_to_embed(&zero_batch_logits, &embed, DType::F32)
            .is_err());
        let zero_batch_hidden = Tensor::zeros((0, 4), DType::F32, &Device::Cpu).unwrap();
        assert!(reg
            .project_hidden_to_embed(&zero_batch_hidden, &embed, &embed)
            .is_err());

        // inject rejects m != cfg.slots (including m == 0) and m == 0 && t == 0.
        let prompt = t(&[1.0; 8], &[1, 2, 4]);
        let wrong_slots = t(&[1.0; 4], &[1, 1, 4]);
        assert!(reg.inject(&prompt, &wrong_slots, None).is_err());
        let empty_prompt = Tensor::zeros((1, 0, 4), DType::F32, &Device::Cpu).unwrap();
        let empty_slots = Tensor::zeros((1, 0, 4), DType::F32, &Device::Cpu).unwrap();
        assert!(reg.inject(&empty_prompt, &empty_slots, None).is_err());
    }

    #[test]
    fn repetition_halt_guard_bounds_memory_and_halts_idempotently() {
        let mut g = RepetitionHaltGuard::new(0, 2, 2);
        // Feed > MAX_REPETITION_TRACKED_NGRAMS unique bigrams with max_slots == 0.
        for i in 0..(MAX_REPETITION_TRACKED_NGRAMS + 256) as u32 {
            assert_eq!(g.observe(i), ReasoningBudgetAction::Continue);
        }
        assert_eq!(g.history.len(), 2);
        assert!(g.counts.len() <= MAX_REPETITION_TRACKED_NGRAMS);
        assert!(g.evict_ring.len() <= MAX_REPETITION_TRACKED_NGRAMS);

        // Once halted, further observations are idempotent and do not grow state.
        let mut g_halt = RepetitionHaltGuard::new(10, 2, 2);
        assert_eq!(g_halt.observe(7), ReasoningBudgetAction::Continue);
        assert_eq!(g_halt.observe(8), ReasoningBudgetAction::Continue);
        assert_eq!(g_halt.observe(7), ReasoningBudgetAction::Continue);
        assert_eq!(g_halt.observe(8), ReasoningBudgetAction::HaltRepetition);
        let steps_at_halt = g_halt.steps();
        let counts_at_halt = g_halt.counts.len();
        for tok in 0..20u32 {
            assert_eq!(g_halt.observe(tok), ReasoningBudgetAction::HaltRepetition);
        }
        assert_eq!(g_halt.steps(), steps_at_halt);
        assert_eq!(g_halt.counts.len(), counts_at_halt);
    }

    #[test]
    fn run_with_prefix_register_executes_3_hops_at_constant_length_and_rms() {
        // Untied E_in (rms = 0.5) and amplified W_out to catch off-manifold drift.
        let embed = t(
            &[
                1.0, 0.0, 0.0, 0.0, // token 0: rms = 0.5
                0.0, 1.0, 0.0, 0.0, // token 1: rms = 0.5
                0.0, 0.0, 1.0, 0.0, // token 2: rms = 0.5
                0.0, 0.0, 0.0, 1.0, // token 3: rms = 0.5
            ],
            &[4, 4],
        );
        let lm_head = t(
            &[
                10.0, 0.0, 0.0, 0.0, //
                0.0, 10.0, 0.0, 0.0, //
                0.0, 0.0, 10.0, 0.0, //
                0.0, 0.0, 0.0, 10.0, //
            ],
            &[4, 4],
        );
        let cfg = PrefixRegisterConfig {
            slots: 2,
            top_k: 4,
            tau: 0.85,
            bos_count: 1,
            match_embed_rms: true,
            ..Default::default()
        };
        let reg = PrefixRegister::new(cfg, &embed).unwrap();
        assert!((reg.ref_rms() - 0.5).abs() < 1e-4);

        // B = 2, T = 3, D = 4; row 1 is all-padding.
        let bos_r0 = [0.5f32, 0.5, 0.5, 0.5];
        let x2_r0 = [0.1f32, 0.2, 0.3, 0.4];
        let x3_r0 = [0.4f32, 0.3, 0.2, 0.1];
        let prompt = t(
            &[
                0.5, 0.5, 0.5, 0.5, 0.1, 0.2, 0.3, 0.4, 0.4, 0.3, 0.2, 0.1, // row 0
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, // row 1 (pad)
            ],
            &[2, 3, 4],
        );
        let mask = t(&[1.0, 1.0, 1.0, 0.0, 0.0, 0.0], &[2, 3]);

        let mut seen_hops: Vec<(usize, Vec<usize>, Vec<usize>)> = Vec::new();
        let mut seen_seqs: Vec<Vec<Vec<Vec<f32>>>> = Vec::new();
        let mut seen_masks: Vec<Vec<Vec<f32>>> = Vec::new();
        let (final_hidden, history) = run_with_prefix_register(
            &reg,
            3,
            prompt.clone(),
            Some(mask.clone()),
            |hop, seq, m| {
                seen_hops.push((
                    hop,
                    seq.dims().to_vec(),
                    m.unwrap().dims().to_vec(),
                ));
                seen_seqs.push(seq.to_vec3::<f32>()?);
                seen_masks.push(m.unwrap().to_vec2::<f32>()?);
                // Emit drifted high-norm hidden states unique to each hop.
                let mut vals = vec![0.0f32; 2 * 2 * 4];
                for b in 0..2 {
                    for s in 0..2 {
                        vals[(b * 2 + s) * 4 + ((hop + b + s) % 4)] = 10.0;
                    }
                }
                Tensor::from_vec(vals, (2, 2, 4), &Device::Cpu)
            },
            |h| Ok(reg.project_hidden_to_embed(h, &lm_head, &embed)?.0),
        )
        .unwrap();

        assert_eq!(seen_hops.len(), 3);
        assert_eq!(seen_hops[0], (0, vec![2, 3, 4], vec![2, 3]));
        assert_eq!(seen_hops[1], (1, vec![2, 5, 4], vec![2, 5]));
        assert_eq!(seen_hops[2], (2, vec![2, 5, 4], vec![2, 5]));
        assert_eq!(seen_masks[1][0], vec![1.0, 1.0, 1.0, 1.0, 1.0]);
        assert_eq!(seen_masks[1][1], vec![0.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(seen_masks[2], seen_masks[1]);

        assert_eq!(final_hidden.dims(), &[2, 2, 4]);
        assert_eq!(history.len(), 2);

        // Verify BOS and prompt tokens stay preserved and slots match E_in RMS on hops 1 and 2.
        for hop_idx in [1usize, 2] {
            let sv = &seen_seqs[hop_idx];
            assert_eq!(sv[0][0], bos_r0);
            assert_eq!(sv[0][3], x2_r0);
            assert_eq!(sv[0][4], x3_r0);
            let hist_v = history[hop_idx - 1].to_vec3::<f32>().unwrap();
            for b in 0..2 {
                for s in 0..2 {
                    assert_eq!(sv[b][1 + s], hist_v[b][s]);
                    let rms = (sv[b][1 + s].iter().map(|x| x * x).sum::<f32>() / 4.0).sqrt();
                    assert!(
                        (rms - 0.5).abs() < 1e-3,
                        "hop {hop_idx} batch {b} slot {s} rms={rms}"
                    );
                }
            }
        }
        // Hop 2 overwrote the register slots rather than repeating hop 1's slots.
        assert_ne!(
            history[0].to_vec3::<f32>().unwrap(),
            history[1].to_vec3::<f32>().unwrap()
        );

        // Single hop executes once without projecting slots.
        let mut proj_calls = 0usize;
        let (h1, hist1) = run_with_prefix_register(
            &reg,
            1,
            prompt.clone(),
            Some(mask.clone()),
            |hop, seq, _| {
                assert_eq!(hop, 0);
                Ok(seq.clone())
            },
            |h| {
                proj_calls += 1;
                Ok(h.clone())
            },
        )
        .unwrap();
        assert_eq!(h1.dims(), &[2, 3, 4]);
        assert!(hist1.is_empty());
        assert_eq!(proj_calls, 0);

        // Fail-closed validation checks.
        assert!(run_with_prefix_register(
            &reg,
            0,
            prompt.clone(),
            None,
            |_, h, _| Ok(h.clone()),
            |h| Ok(h.clone())
        )
        .is_err());
        let empty_prompt = Tensor::zeros((2, 0, 4), DType::F32, &Device::Cpu).unwrap();
        assert!(run_with_prefix_register(
            &reg,
            2,
            empty_prompt,
            None,
            |_, h, _| Ok(h.clone()),
            |h| Ok(h.clone())
        )
        .is_err());
        let bad_mask = t(&[1.0, 1.0], &[1, 2]);
        assert!(run_with_prefix_register(
            &reg,
            2,
            prompt,
            Some(bad_mask),
            |_, h, _| Ok(h.clone()),
            |h| Ok(h.clone())
        )
        .is_err());
        let reg_bos2 = PrefixRegister::new(
            PrefixRegisterConfig {
                bos_count: 2,
                slots: 2,
                top_k: 4,
                ..Default::default()
            },
            &embed,
        )
        .unwrap();
        let short_prompt = t(&[0.5; 4], &[1, 1, 4]);
        assert!(run_with_prefix_register(
            &reg_bos2,
            1,
            short_prompt,
            None,
            |_, h, _| Ok(h.clone()),
            |h| Ok(h.clone())
        )
        .is_err());
    }

    #[test]
    fn adaptive_depth_easy_contractive_step_halts_at_min_hops_with_savings() {
        let cfg = AdaptiveDepthConfig {
            enabled: true,
            min_hops: 1,
            max_hops: 4,
            rel_delta_threshold: 0.02,
            cosine_threshold: 0.995,
            require_both: true,
            patience: 1,
        };
        let mut ctrl = AdaptiveDepthController::new(cfg).unwrap();
        let mut h = t(&[1.0, 2.0, -3.0, 4.0], &[1, 1, 4]);

        for _ in 0..cfg.max_hops {
            // Easy contractive step: 0.1% perturbation -> rel_delta ~ 0.001, cosine ~ 1.0.
            let next = (&h * 1.001).unwrap();
            let dec = ctrl.step(&h, &next).unwrap();
            h = next;
            if dec.should_halt {
                assert!(dec.halted_early);
                assert!(dec.converged);
                assert_eq!(dec.halt_reason, Some(HaltReason::Converged));
                break;
            }
        }
        let metrics = ctrl.metrics();
        assert_eq!(metrics.hops_executed, 1);
        assert_eq!(metrics.max_hops, 4);
        assert!(metrics.halted_early);
        assert_eq!(metrics.halt_reason, HaltReason::Converged);
        assert!(metrics.compute_saved_ratio() >= 0.5);
        assert!((metrics.compute_saved_ratio() - 0.75).abs() < 1e-6);
        assert!(metrics.last_rel_delta.unwrap() <= 0.02);
        assert!(metrics.last_cosine_sim.unwrap() >= 0.995);

        // With min_hops = 2 and max_hops = 4, halts at hop 2 with 50% savings.
        let cfg2 = AdaptiveDepthConfig {
            min_hops: 2,
            ..cfg
        };
        let mut ctrl2 = AdaptiveDepthController::new(cfg2).unwrap();
        let base = t(&[1.0, 2.0, -3.0, 4.0], &[1, 1, 4]);
        let d1 = ctrl2.step(&base, &base).unwrap();
        assert!(!d1.should_halt);
        assert!(!d1.halted_early);
        assert_eq!(d1.hop, 1);
        let d2 = ctrl2.step(&base, &base).unwrap();
        assert!(d2.should_halt);
        assert!(d2.halted_early);
        assert_eq!(d2.hop, 2);
        let m2 = ctrl2.metrics();
        assert_eq!(m2.hops_executed, 2);
        assert!((m2.compute_saved_ratio() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn adaptive_depth_hard_oscillating_step_runs_full_max_hops() {
        let cfg = AdaptiveDepthConfig {
            enabled: true,
            min_hops: 1,
            max_hops: 4,
            rel_delta_threshold: 0.02,
            cosine_threshold: 0.995,
            require_both: true,
            patience: 1,
        };
        let mut ctrl = AdaptiveDepthController::new(cfg).unwrap();
        let mut h = t(&[1.0, 0.0, 0.0, 0.0], &[1, 1, 4]);

        let mut hops = 0usize;
        for hop in 0..cfg.max_hops {
            // Hard oscillating orthogonal step: rotates across axes every hop.
            let mut v = vec![0.0f32; 4];
            v[(hop + 1) % 4] = 1.0;
            let next = t(&v, &[1, 1, 4]);
            let dec = ctrl.step(&h, &next).unwrap();
            hops += 1;
            h = next;
            if dec.should_halt {
                assert_eq!(hop + 1, cfg.max_hops);
                assert!(!dec.halted_early);
                assert_eq!(dec.halt_reason, Some(HaltReason::MaxHopsReached));
                break;
            }
        }
        assert_eq!(hops, 4);
        let m = ctrl.metrics();
        assert_eq!(m.hops_executed, 4);
        assert!(!m.halted_early);
        assert_eq!(m.halt_reason, HaltReason::MaxHopsReached);
        assert_eq!(m.compute_saved_ratio(), 0.0);
    }

    #[test]
    fn adaptive_depth_require_both_blocks_scale_only_false_early_exit() {
        let cfg = AdaptiveDepthConfig {
            enabled: true,
            min_hops: 1,
            max_hops: 4,
            rel_delta_threshold: 0.02,
            cosine_threshold: 0.995,
            require_both: true,
            patience: 1,
        };
        let mut ctrl = AdaptiveDepthController::new(cfg).unwrap();
        let prev = [1.0f32, 2.0, -3.0, 4.0];
        let scaled_2x: Vec<f32> = prev.iter().map(|&x| x * 2.0).collect();

        // Pure 2x scale shift: cosine == 1.0, but rel_delta == 0.5 > 0.02 -> MUST NOT halt!
        let dec = ctrl.step_slices(&prev, &scaled_2x);
        assert!(!dec.should_halt);
        assert!(!dec.halted_early);
        assert!(!dec.converged);
        assert!((dec.rel_delta.unwrap() - 0.5).abs() < 1e-5);
        assert!((dec.cosine_sim.unwrap() - 1.0).abs() < 1e-5);

        // With require_both = false, cosine == 1.0 alone triggers early exit.
        let mut ctrl_or = AdaptiveDepthController::new(AdaptiveDepthConfig {
            require_both: false,
            ..cfg
        })
        .unwrap();
        let dec_or = ctrl_or.step_slices(&prev, &scaled_2x);
        assert!(dec_or.should_halt);
        assert!(dec_or.halted_early);
        assert!(dec_or.converged);
    }

    #[test]
    fn adaptive_depth_patience_requires_consecutive_converged_hops() {
        let cfg = AdaptiveDepthConfig {
            enabled: true,
            min_hops: 1,
            max_hops: 5,
            rel_delta_threshold: 0.02,
            cosine_threshold: 0.995,
            require_both: true,
            patience: 2,
        };
        let mut ctrl = AdaptiveDepthController::new(cfg).unwrap();
        let a = [1.0f32, 2.0, 3.0, 4.0];
        let b = [4.0f32, -3.0, 2.0, -1.0];

        // Hop 1: converged (streak = 1 < 2) -> continue.
        let d1 = ctrl.step_slices(&a, &a);
        assert!(!d1.should_halt);
        assert_eq!(d1.consecutive_converged, 1);

        // Hop 2: diverged -> streak resets to 0.
        let d2 = ctrl.step_slices(&a, &b);
        assert!(!d2.should_halt);
        assert_eq!(d2.consecutive_converged, 0);

        // Hop 3: converged (streak = 1 < 2) -> continue.
        let d3 = ctrl.step_slices(&b, &b);
        assert!(!d3.should_halt);
        assert_eq!(d3.consecutive_converged, 1);

        // Hop 4: converged (streak = 2 >= 2, hop 4 < 5) -> halt early!
        let d4 = ctrl.step_slices(&b, &b);
        assert!(d4.should_halt);
        assert!(d4.halted_early);
        assert_eq!(d4.consecutive_converged, 2);
        assert_eq!(d4.halt_reason, Some(HaltReason::Converged));

        let m = ctrl.metrics();
        assert_eq!(m.hops_executed, 4);
        assert!(m.halted_early);
        assert!((m.compute_saved_ratio() - 0.2).abs() < 1e-6);
    }

    #[test]
    fn adaptive_depth_non_finite_and_zero_norm_never_falsely_exit_early() {
        let cfg = AdaptiveDepthConfig {
            enabled: true,
            min_hops: 1,
            max_hops: 3,
            rel_delta_threshold: 0.5,
            cosine_threshold: 0.5,
            require_both: false,
            patience: 1,
        };

        let bad_cases: [(&str, [f32; 4], [f32; 4]); 4] = [
            ("nan_prev", [f32::NAN, 1.0, 2.0, 3.0], [1.0, 1.0, 2.0, 3.0]),
            ("nan_curr", [1.0, 1.0, 2.0, 3.0], [1.0, f32::NAN, 2.0, 3.0]),
            (
                "inf_curr",
                [1.0, 1.0, 2.0, 3.0],
                [1.0, f32::INFINITY, 2.0, 3.0],
            ),
            ("zero_norm", [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]),
        ];

        for (label, prev, curr) in bad_cases {
            let mut ctrl = AdaptiveDepthController::new(cfg).unwrap();
            for hop in 1..=cfg.max_hops {
                let dec = ctrl.step_slices(&prev, &curr);
                assert!(
                    !dec.halted_early,
                    "{label}: hop {hop} must never halt early"
                );
                assert!(!dec.converged, "{label}: hop {hop} must not mark converged");
                assert_eq!(dec.halt_reason, Some(HaltReason::NonFiniteGuard));
                assert_eq!(dec.should_halt, hop == cfg.max_hops);
            }
            let m = ctrl.metrics();
            assert_eq!(m.hops_executed, cfg.max_hops);
            assert!(!m.halted_early);
            assert_eq!(m.halt_reason, HaltReason::NonFiniteGuard);
            assert_eq!(m.compute_saved_ratio(), 0.0);
        }
    }

    #[test]
    fn adaptive_depth_config_validation_serde_autotune_and_env() {
        // Serde deny_unknown_fields.
        assert!(serde_json::from_str::<AdaptiveDepthConfig>(
            r#"{"enabled": true, "bogus_key": 123}"#
        )
        .is_err());

        // Autotune produces valid configs for compact and flagship shapes.
        let compact = AdaptiveDepthConfig::autotune(24, 1024);
        assert!(compact.validate().is_ok());
        assert_eq!(compact.max_hops, 3);
        let flagship = AdaptiveDepthConfig::autotune(40, 2048);
        assert!(flagship.validate().is_ok());
        assert_eq!(flagship.max_hops, 4);

        // Invalid field rejections.
        assert!(AdaptiveDepthConfig {
            min_hops: 0,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(AdaptiveDepthConfig {
            min_hops: 4,
            max_hops: 2,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(AdaptiveDepthConfig {
            max_hops: MAX_ADAPTIVE_HOPS + 1,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(AdaptiveDepthConfig {
            patience: 0,
            ..Default::default()
        }
        .validate()
        .is_err());

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.01, 1.01] {
            assert!(AdaptiveDepthConfig {
                rel_delta_threshold: bad,
                ..Default::default()
            }
            .validate()
            .is_err());
        }
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.01, 1.01] {
            assert!(AdaptiveDepthConfig {
                cosine_threshold: bad,
                ..Default::default()
            }
            .validate()
            .is_err());
        }

        // Strict env lookup & validation.
        let env_default =
            AdaptiveDepthConfig::from_lookup_or_autotune(&env_lookup(&[]), 40, 2048).unwrap();
        assert!(!env_default.enabled);
        assert_eq!(env_default.max_hops, 4);

        let env_valid = AdaptiveDepthConfig::from_lookup_or_autotune(
            &env_lookup(&[
                (ENV_ADAPTIVE_DEPTH, "1"),
                (ENV_ADAPTIVE_MIN_HOPS, "2"),
                (ENV_ADAPTIVE_MAX_HOPS, "6"),
                (ENV_ADAPTIVE_REL_DELTA, "0.015"),
                (ENV_ADAPTIVE_COSINE, "0.998"),
            ]),
            40,
            2048,
        )
        .unwrap();
        assert!(env_valid.enabled);
        assert_eq!(env_valid.min_hops, 2);
        assert_eq!(env_valid.max_hops, 6);
        assert!((env_valid.rel_delta_threshold - 0.015).abs() < 1e-6);
        assert!((env_valid.cosine_threshold - 0.998).abs() < 1e-6);

        // Reject NaN/Inf/out-of-range env values.
        assert!(AdaptiveDepthConfig::from_lookup_or_autotune(
            &env_lookup(&[(ENV_ADAPTIVE_REL_DELTA, "NaN")]),
            40,
            2048
        )
        .is_err());
        assert!(AdaptiveDepthConfig::from_lookup_or_autotune(
            &env_lookup(&[(ENV_ADAPTIVE_COSINE, "inf")]),
            40,
            2048
        )
        .is_err());
        assert!(AdaptiveDepthConfig::from_lookup_or_autotune(
            &env_lookup(&[(ENV_ADAPTIVE_MAX_HOPS, "64")]),
            40,
            2048
        )
        .is_err());
        assert!(AdaptiveDepthConfig::from_lookup_or_autotune(
            &env_lookup(&[(ENV_ADAPTIVE_MIN_HOPS, "0")]),
            40,
            2048
        )
        .is_err());
        assert!(AdaptiveDepthConfig::from_lookup_or_autotune(
            &env_lookup(&[(ENV_ADAPTIVE_DEPTH, "maybe")]),
            40,
            2048
        )
        .is_err());
    }

    #[test]
    fn adaptive_depth_stats_and_prefix_register_adaptive_execution() {
        let mut stats = AdaptiveDepthStats::new();
        assert_eq!(stats.avg_hops(), 0.0);
        assert_eq!(stats.early_exit_rate(), 0.0);
        assert_eq!(stats.compute_saved_pct(), 0.0);

        stats.record(&AdaptiveDepthMetrics {
            hops_executed: 1,
            max_hops: 4,
            halted_early: true,
            halt_reason: HaltReason::Converged,
            last_rel_delta: Some(0.005),
            last_cosine_sim: Some(0.9999),
        });
        stats.record(&AdaptiveDepthMetrics {
            hops_executed: 4,
            max_hops: 4,
            halted_early: false,
            halt_reason: HaltReason::MaxHopsReached,
            last_rel_delta: Some(0.25),
            last_cosine_sim: Some(0.70),
        });
        stats.record(&AdaptiveDepthMetrics {
            hops_executed: 1,
            max_hops: 4,
            halted_early: true,
            halt_reason: HaltReason::Converged,
            last_rel_delta: Some(0.001),
            last_cosine_sim: Some(1.0),
        });
        assert_eq!(stats.tokens, 3);
        assert_eq!(stats.total_hops, 6);
        assert_eq!(stats.early_exits, 2);
        assert!((stats.avg_hops() - 2.0).abs() < 1e-5);
        assert!((stats.early_exit_rate() - (2.0 / 3.0)).abs() < 1e-5);
        assert!((stats.compute_saved_pct() - 50.0).abs() < 1e-4);

        // End-to-end run_with_prefix_register_adaptive: easy vs hard + fixed depth.
        let embed = t(
            &[
                1.0, 0.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0, //
                0.0, 0.0, 0.0, 1.0, //
            ],
            &[4, 4],
        );
        let lm_head = (&embed * 10.0).unwrap();
        let reg = PrefixRegister::new(
            PrefixRegisterConfig {
                slots: 2,
                top_k: 4,
                tau: 0.85,
                bos_count: 1,
                match_embed_rms: true,
                ..Default::default()
            },
            &embed,
        )
        .unwrap();
        let prompt = t(
            &[
                0.5, 0.5, 0.5, 0.5, // BOS
                0.2, 0.3, 0.4, 0.5, // x2
                0.5, 0.4, 0.3, 0.2, // x3
            ],
            &[1, 3, 4],
        );

        let cfg_on = AdaptiveDepthConfig {
            enabled: true,
            min_hops: 1,
            max_hops: 4,
            rel_delta_threshold: 0.02,
            cosine_threshold: 0.995,
            require_both: true,
            patience: 1,
        };

        // Easy token: contractive hop 0 halts immediately at hop 1 (0.75 compute saved).
        let mut easy_calls = 0usize;
        let (out_easy, m_easy) = run_with_prefix_register_adaptive(
            &reg,
            &cfg_on,
            prompt.clone(),
            None,
            |_hop, seq, _| {
                easy_calls += 1;
                seq * 1.001
            },
            |h| Ok(reg.project_hidden_to_embed(&h.narrow(1, 0, 2)?, &lm_head, &embed)?.0),
        )
        .unwrap();
        assert_eq!(easy_calls, 1);
        assert_eq!(out_easy.dims(), &[1, 3, 4]);
        assert!(m_easy.halted_early);
        assert_eq!(m_easy.hops_executed, 1);
        assert_eq!(m_easy.halt_reason, HaltReason::Converged);
        assert!((m_easy.compute_saved_ratio() - 0.75).abs() < 1e-6);

        // Fixed depth (enabled = false): runs full max_hops at O(1) length (3, 5, 5, 5).
        let cfg_fixed = AdaptiveDepthConfig {
            enabled: false,
            ..cfg_on
        };
        let mut seq_lens = Vec::new();
        let (_out_fixed, m_fixed) = run_with_prefix_register_adaptive(
            &reg,
            &cfg_fixed,
            prompt,
            None,
            |_hop, seq, _| {
                seq_lens.push(seq.dims()[1]);
                Ok(seq.clone())
            },
            |h| Ok(reg.project_hidden_to_embed(&h.narrow(1, 0, 2)?, &lm_head, &embed)?.0),
        )
        .unwrap();
        assert_eq!(seq_lens, vec![3, 5, 5, 5]);
        assert_eq!(m_fixed.hops_executed, 4);
        assert!(!m_fixed.halted_early);
        assert_eq!(m_fixed.halt_reason, HaltReason::FixedDepth);
        assert_eq!(m_fixed.compute_saved_ratio(), 0.0);
    }

    #[test]
    fn loop_kv_cache_isolates_consecutive_loop_indices_without_collision() {
        let mut cache = LoopKvCache::new();
        assert!(cache.is_empty());
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.seq_len(0, 12), 0);

        // Pass 0, layer 12: append 2 tokens then 1 token -> total seq_len = 3.
        let k0_a = t(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2]);
        let v0_a = t(&[10.0, 20.0, 30.0, 40.0], &[1, 1, 2, 2]);
        let (k0, v0) = cache.update(0, 12, k0_a, v0_a).unwrap();
        assert_eq!(k0.dims(), &[1, 1, 2, 2]);
        assert_eq!(v0.dims(), &[1, 1, 2, 2]);
        assert_eq!(cache.seq_len(0, 12), 2);
        assert_eq!(cache.seq_len(1, 12), 0);

        // Pass 1, SAME layer 12: distinct values and length 1 -> must NOT collide with (0, 12).
        let k1_a = t(&[99.0, 98.0], &[1, 1, 1, 2]);
        let v1_a = t(&[-1.0, -2.0], &[1, 1, 1, 2]);
        let (k1, v1) = cache.update(1, 12, k1_a, v1_a).unwrap();
        assert_eq!(k1.dims(), &[1, 1, 1, 2]);
        assert_eq!(v1.dims(), &[1, 1, 1, 2]);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.seq_len(0, 12), 2);
        assert_eq!(cache.seq_len(1, 12), 1);

        // Append another token to pass 0, layer 12 -> seq_len(0, 12) = 3 while (1, 12) stays 1.
        let k0_b = t(&[5.0, 6.0], &[1, 1, 1, 2]);
        let v0_b = t(&[50.0, 60.0], &[1, 1, 1, 2]);
        let (k0_full, v0_full) = cache.update(0, 12, k0_b, v0_b).unwrap();
        assert_eq!(k0_full.dims(), &[1, 1, 3, 2]);
        assert_eq!(
            k0_full.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );
        assert_eq!(
            v0_full.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
        );
        assert_eq!(cache.seq_len(0, 12), 3);
        assert_eq!(cache.seq_len(1, 12), 1);
        let (k1_ref, v1_ref) = cache.get(1, 12).unwrap();
        assert_eq!(
            k1_ref.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            vec![99.0, 98.0]
        );
        assert_eq!(
            v1_ref.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            vec![-1.0, -2.0]
        );

        // Rank < 2 or mismatched k/v seq lengths are rejected fail-closed.
        let bad_1d = t(&[1.0, 2.0], &[2]);
        assert!(cache.update(0, 13, bad_1d.clone(), bad_1d).is_err());
        let k_mismatch = t(&[1.0; 4], &[1, 1, 2, 2]);
        let v_mismatch = t(&[1.0; 2], &[1, 1, 1, 2]);
        assert!(cache.update(0, 13, k_mismatch, v_mismatch).is_err());
    }

    #[test]
    fn loop_kv_cache_crop_and_reset_truncate_and_clear_cleanly() {
        let mut cache = LoopKvCache::new();
        let k0 = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[1, 1, 4, 2]);
        let v0 = t(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0], &[1, 1, 4, 2]);
        cache.update(0, 5, k0, v0).unwrap();
        let k1 = t(&[9.0, 10.0, 11.0, 12.0], &[1, 1, 2, 2]);
        let v1 = t(&[90.0, 100.0, 110.0, 120.0], &[1, 1, 2, 2]);
        cache.update(1, 5, k1, v1).unwrap();
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.seq_len(0, 5), 4);
        assert_eq!(cache.seq_len(1, 5), 2);

        // Crop to max_len = 2: (0, 5) truncates from 4 -> 2 preserving prefix; (1, 5) stays 2.
        cache.crop(2).unwrap();
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.seq_len(0, 5), 2);
        assert_eq!(cache.seq_len(1, 5), 2);
        let (k0_c, v0_c) = cache.get(0, 5).unwrap();
        assert_eq!(
            k0_c.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );
        assert_eq!(
            v0_c.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            vec![10.0, 20.0, 30.0, 40.0]
        );

        // Crop to max_len = 0 clears all cached entries cleanly.
        cache.crop(0).unwrap();
        assert!(cache.is_empty());
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.seq_len(0, 5), 0);

        // Populate and verify reset() clears completely.
        let k2 = t(&[1.0, 2.0], &[1, 1, 1, 2]);
        let v2 = t(&[3.0, 4.0], &[1, 1, 1, 2]);
        cache.update(2, 7, k2, v2).unwrap();
        assert_eq!(cache.len(), 1);
        cache.reset();
        assert!(cache.is_empty());
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.seq_len(2, 7), 0);
    }

    #[test]
    fn adaptive_depth_small_norm_precision_sub_eps_guard_and_batched_noncontiguous_tensors() {
        // P1-1: prev = curr = [1e-4] must give exact cosine_sim >= 0.9999 (NOT 0.5) and rel_delta == 0.0.
        let small = [1e-4_f32];
        let s_small = LatentConvergenceGate::measure_slices(&small, &small);
        assert!(s_small.is_valid);
        assert_eq!(s_small.rel_delta, 0.0);
        assert!(
            s_small.cosine_sim >= 0.9999,
            "expected cosine_sim >= 0.9999 for small norm [1e-4], got {}",
            s_small.cosine_sim
        );

        // P1-1: sub-epsilon opposing vectors [1e-12, 0.0] vs [-1e-12, 0.0] must return INVALID
        // and NEVER falsely trigger early exit.
        let tiny_pos = [1e-12_f32, 0.0];
        let tiny_neg = [-1e-12_f32, 0.0];
        let s_tiny = LatentConvergenceGate::measure_slices(&tiny_pos, &tiny_neg);
        assert!(!s_tiny.is_valid);
        let cfg = AdaptiveDepthConfig {
            enabled: true,
            min_hops: 1,
            max_hops: 3,
            rel_delta_threshold: 0.5,
            cosine_threshold: 0.5,
            require_both: false,
            patience: 1,
        };
        let mut ctrl = AdaptiveDepthController::new(cfg).unwrap();
        let dec = ctrl.step_slices(&tiny_pos, &tiny_neg);
        assert!(!dec.halted_early);
        assert!(!dec.converged);
        assert_eq!(dec.halt_reason, Some(HaltReason::NonFiniteGuard));

        // P2-1: B = 2 batched tensors with mismatched sequence lengths (triggers narrow() ->
        // non-contiguous slice -> contiguous() before flatten_all()).
        let prev_b2 = t(
            &[
                0.1, 0.2, 0.3, 0.4, // b0 t0
                1.0, 2.0, -3.0, 4.0, // b0 t_last
                0.5, 0.6, 0.7, 0.8, // b1 t0
                -2.0, 3.0, 1.0, -4.0, // b1 t_last
            ],
            &[2, 2, 4],
        );
        let curr_b2 = t(
            &[
                9.0, 9.0, 9.0, 9.0, // b0 t0 (prefix)
                8.0, 8.0, 8.0, 8.0, // b0 t1
                1.001, 2.002, -3.003, 4.004, // b0 t_last (matches prev b0 t_last)
                7.0, 7.0, 7.0, 7.0, // b1 t0 (prefix)
                6.0, 6.0, 6.0, 6.0, // b1 t1
                -2.002, 3.003, 1.001, -4.004, // b1 t_last (matches prev b1 t_last)
            ],
            &[2, 3, 4],
        );
        let s_b2 = LatentConvergenceGate::measure_tensors(&prev_b2, &curr_b2).unwrap();
        assert!(s_b2.is_valid);
        assert!(s_b2.rel_delta < 0.002, "rel_delta={}", s_b2.rel_delta);
        assert!(s_b2.cosine_sim > 0.9999, "cosine_sim={}", s_b2.cosine_sim);
    }

    #[test]
    fn loop_kv_cache_rejects_zero_len_dtype_mismatch_and_non_seq_dim_mismatch() {
        let mut cache = LoopKvCache::new();

        // Zero sequence length at dim -2 rejected.
        let k_zero = Tensor::zeros((1, 2, 0, 4), DType::F32, &Device::Cpu).unwrap();
        let v_zero = Tensor::zeros((1, 2, 0, 4), DType::F32, &Device::Cpu).unwrap();
        assert!(cache.update(0, 0, k_zero, v_zero).is_err());

        // Dtype mismatch between k and v rejected.
        let k_f32 = t(&[1.0; 8], &[1, 1, 2, 4]);
        let v_f16 = k_f32.to_dtype(DType::F16).unwrap();
        assert!(cache.update(0, 0, k_f32.clone(), v_f16).is_err());

        // Non-seq_dim batch/head mismatch between k and v rejected.
        let v_bad_heads = t(&[1.0; 16], &[1, 2, 2, 4]);
        assert!(cache.update(0, 0, k_f32.clone(), v_bad_heads).is_err());

        // Valid insert, then reject append with dtype mismatch or non-seq_dim mismatch.
        cache.update(0, 0, k_f32.clone(), k_f32.clone()).unwrap();
        let k_f16 = k_f32.to_dtype(DType::F16).unwrap();
        assert!(cache.update(0, 0, k_f16.clone(), k_f16).is_err());

        let k_bad_head_dim = t(&[1.0; 12], &[1, 1, 2, 6]);
        assert!(cache
            .update(0, 0, k_bad_head_dim.clone(), k_bad_head_dim)
            .is_err());
        let k_bad_batch = t(&[1.0; 16], &[2, 1, 2, 4]);
        assert!(cache
            .update(0, 0, k_bad_batch.clone(), k_bad_batch)
            .is_err());

        // Cache state remains uncorrupted after all rejected updates.
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.seq_len(0, 0), 2);
    }

    #[test]
    fn pareto_frontier_prefix_register_and_adaptive_depth_proof() {
        // Deterministic, self-contained CPU Pareto Frontier benchmark:
        // 64 tokens (50% easy 1-hop, 25% medium 2-hop, 25% hard 4-hop), D=256, M=4, T=64.
        const NUM_TOKENS: usize = 64;
        const D: usize = 256;
        const M: usize = 4;
        const T: usize = 64;
        const V: usize = 256;
        const K_MAX: usize = 4;

        // Build deterministic untied E_in [V, D] (unit-RMS rows) and amplified W_out [V, D].
        let mut embed_data = vec![0.0f32; V * D];
        let mut head_data = vec![0.0f32; V * D];
        for r in 0..V {
            let mut sq = 0.0f32;
            for c in 0..D {
                let phase = ((r * 31 + c * 17) as f32) * 0.07;
                let val = phase.sin() + 0.5 * (phase * 1.7).cos();
                embed_data[r * D + c] = val;
                sq += val * val;
            }
            let scale = 1.0 / (sq / D as f32).sqrt();
            for c in 0..D {
                let norm_val = embed_data[r * D + c] * scale;
                embed_data[r * D + c] = norm_val;
                // Amplified untied W_out to stress off-manifold hidden drift.
                head_data[r * D + c] = norm_val * 6.0;
            }
        }
        let embed = t(&embed_data, &[V, D]);
        let lm_head = t(&head_data, &[V, D]);

        // Deterministic projection matrix W_step [D, D] representing per-hop transformer work.
        let mut w_step_data = vec![0.0f32; D * D];
        for r in 0..D {
            for c in 0..D {
                let v = if r == c {
                    0.95
                } else {
                    (((r * 13 + c * 7) % 29) as f32 - 14.0) * 0.002
                };
                w_step_data[r * D + c] = v;
            }
        }
        let w_step = t(&w_step_data, &[D, D]);

        let reg_cfg = PrefixRegisterConfig {
            slots: M,
            top_k: 32,
            tau: 0.85,
            bos_count: 1,
            match_embed_rms: true,
            ..Default::default()
        };
        let reg = PrefixRegister::new(reg_cfg, &embed).unwrap();
        let target_rms = reg.ref_rms();
        assert!((target_rms - 1.0).abs() < 1e-3);

        // Prompt embeddings [1, T, D].
        let mut prompt_data = vec![0.0f32; T * D];
        for pos in 0..T {
            for c in 0..D {
                prompt_data[pos * D + c] = (((pos * 19 + c * 11) as f32) * 0.05).sin();
            }
        }
        let prompt = t(&prompt_data, &[1, T, D]);

        // Token difficulty schedule: 32 easy (50%), 16 medium (25%), 16 hard (25%).
        #[derive(Clone, Copy)]
        enum Difficulty {
            Easy,
            Medium,
            Hard,
        }
        let workload: Vec<Difficulty> = (0..NUM_TOKENS)
            .map(|i| match i % 4 {
                0 | 1 => Difficulty::Easy,
                2 => Difficulty::Medium,
                _ => Difficulty::Hard,
            })
            .collect();

        // Shared per-hop latent transform whose cost scales with active sequence length `seq.dim(1)`.
        let run_step = |diff: Difficulty, hop: usize, seq: &Tensor| -> Result<Tensor> {
            let l = seq.dims()[1];
            let flat = seq.reshape((l, D))?;
            let mixed = flat.matmul(&w_step)?.reshape((1, l, D))?;
            // Last-token state update depends on token difficulty and hop index.
            match diff {
                // Easy: near-contractive at hop 0 (rel_delta ~ 0.005, cos ~ 1.0).
                Difficulty::Easy => {
                    let delta = (&mixed - seq)?;
                    seq + (&delta * 0.01)?
                }
                // Medium: strong update on hop 0, converges cleanly onto refined state on hop 1.
                Difficulty::Medium => {
                    let flipped = (&mixed * -1.0)?;
                    let coeff = if hop == 0 { 0.10 } else { 0.102 };
                    (&flipped + (seq * coeff)?)
                }
                // Hard: oscillates strongly across all 4 hops (needs full recurrent depth).
                Difficulty::Hard => {
                    let sign = if hop % 2 == 0 { 1.0 } else { -1.0 };
                    let shifted = (&mixed * sign)?;
                    (&shifted + (seq * 0.25)?)
                }
            }
        };

        let project_last_m = |h: &Tensor| -> Result<Tensor> {
            let l = h.dims()[1];
            let tail = h.narrow(1, l - M, M)?;
            Ok(reg.project_hidden_to_embed(&tail, &lm_head, &embed)?.0)
        };

        // ------------------------------------------------------------------
        // Arm A: Baseline Fixed-Depth Naive Append (K=4), KV grows O(T + K*M)
        // ------------------------------------------------------------------
        let t_a = Instant::now();
        let mut arm_a_hops = 0usize;
        let mut arm_a_max_kv = 0usize;
        for &diff in &workload {
            let mut seq = prompt.clone();
            for hop in 0..K_MAX {
                let h = run_step(diff, hop, &seq).unwrap();
                arm_a_hops += 1;
                arm_a_max_kv = arm_a_max_kv.max(seq.dims()[1]);
                if hop + 1 < K_MAX {
                    let slots = project_last_m(&h).unwrap();
                    // Naive append grows sequence length linearly every hop: T + (hop+1)*M.
                    seq = Tensor::cat(&[&seq, &slots], 1).unwrap();
                }
            }
        }
        let arm_a_ms = t_a.elapsed().as_secs_f64() * 1000.0;
        let naive_kv_at_100 = T + 100 * M;

        // ------------------------------------------------------------------
        // Arm B: PrefixRegister Fixed-Depth (K=4), O(1) KV length = T + M
        // ------------------------------------------------------------------
        let fixed_cfg = AdaptiveDepthConfig {
            enabled: false,
            min_hops: 1,
            max_hops: K_MAX,
            ..Default::default()
        };
        let t_b = Instant::now();
        let mut arm_b_stats = AdaptiveDepthStats::new();
        let mut arm_b_max_kv = 0usize;
        let mut arm_b_hard_outputs = Vec::new();
        let mut max_rms_drift_pct = 0.0f32;
        for &diff in &workload {
            let (out, metrics) = run_with_prefix_register_adaptive(
                &reg,
                &fixed_cfg,
                prompt.clone(),
                None,
                |hop, seq, _| {
                    arm_b_max_kv = arm_b_max_kv.max(seq.dims()[1]);
                    if hop > 0 {
                        let sv = seq.narrow(1, 1, M)?.to_vec3::<f32>()?;
                        for slot in &sv[0] {
                            let rms =
                                (slot.iter().map(|x| x * x).sum::<f32>() / D as f32).sqrt();
                            let drift_pct = ((rms - target_rms).abs() / target_rms) * 100.0;
                            max_rms_drift_pct = max_rms_drift_pct.max(drift_pct);
                        }
                    }
                    run_step(diff, hop, seq)
                },
                project_last_m,
            )
            .unwrap();
            arm_b_stats.record(&metrics);
            if matches!(diff, Difficulty::Hard) {
                arm_b_hard_outputs.push(out);
            }
        }
        let arm_b_ms = t_b.elapsed().as_secs_f64() * 1000.0;

        // Verify O(1) KV length at 100 hops via PrefixRegister::overwrite.
        let init_slots = project_last_m(&prompt).unwrap();
        let (mut seq100, _) = reg.inject(&prompt, &init_slots, None).unwrap();
        for _ in 0..100 {
            seq100 = reg.overwrite(&seq100, &init_slots).unwrap();
        }
        let kv_len_at_hop_100 = seq100.dims()[1];

        // ------------------------------------------------------------------
        // Arm C: PrefixRegister + AdaptiveDepthController (min=1, max=4)
        // ------------------------------------------------------------------
        let adaptive_cfg = AdaptiveDepthConfig {
            enabled: true,
            min_hops: 1,
            max_hops: K_MAX,
            rel_delta_threshold: 0.02,
            cosine_threshold: 0.995,
            require_both: true,
            patience: 1,
        };
        let t_c = Instant::now();
        let mut arm_c_stats = AdaptiveDepthStats::new();
        let mut arm_c_max_kv = 0usize;
        let mut arm_c_hard_outputs = Vec::new();
        for &diff in &workload {
            let (out, metrics) = run_with_prefix_register_adaptive(
                &reg,
                &adaptive_cfg,
                prompt.clone(),
                None,
                |hop, seq, _| {
                    arm_c_max_kv = arm_c_max_kv.max(seq.dims()[1]);
                    run_step(diff, hop, seq)
                },
                project_last_m,
            )
            .unwrap();
            arm_c_stats.record(&metrics);
            if matches!(diff, Difficulty::Hard) {
                arm_c_hard_outputs.push(out);
            }
        }
        let arm_c_ms = t_c.elapsed().as_secs_f64() * 1000.0;

        // Verify hard tokens produce bit-exact parity with Arm B (zero degradation on hard tokens).
        assert_eq!(arm_b_hard_outputs.len(), 16);
        assert_eq!(arm_c_hard_outputs.len(), 16);
        for (hb, hc) in arm_b_hard_outputs.iter().zip(&arm_c_hard_outputs) {
            let max_diff = (hb - hc)
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            assert_eq!(max_diff, 0.0, "hard tokens must match Arm B exactly");
        }

        let speedup_vs_a = arm_a_ms / arm_c_ms.max(1e-6);
        let speedup_vs_b = arm_b_ms / arm_c_ms.max(1e-6);

        println!(
            "\n=== Pareto Frontier Proof (64 tokens: 50% easy / 25% med / 25% hard, D={D}, M={M}, T={T}, K={K_MAX}) ===\n\
             | Arm | Avg Hops | Early-Exit Rate | Compute Saved | Peak KV (K=4) | KV @ Hop 100 | RMS Drift | Wall (ms) | Speedup vs A |\n\
             |---|---:|---:|---:|---:|---:|---:|---:|---:|\n\
             | A: Naive Append (Fixed K=4) | {:.2} | 0.0% | 0.0% | {} | {} | n/a | {:.2} | 1.00x |\n\
             | B: PrefixRegister (Fixed K=4) | {:.2} | {:.1}% | {:.1}% | {} | {} | {:.4}% | {:.2} | {:.2}x |\n\
             | C: PrefixRegister + AdaptiveDepth | {:.2} | {:.1}% | {:.1}% | {} | {} | {:.4}% | {:.2} | {:.2}x (vs B: {:.2}x) |",
            arm_a_hops as f32 / NUM_TOKENS as f32,
            arm_a_max_kv,
            naive_kv_at_100,
            arm_a_ms,
            arm_b_stats.avg_hops(),
            arm_b_stats.early_exit_rate() * 100.0,
            arm_b_stats.compute_saved_pct(),
            arm_b_max_kv,
            kv_len_at_hop_100,
            max_rms_drift_pct,
            arm_b_ms,
            arm_a_ms / arm_b_ms.max(1e-6),
            arm_c_stats.avg_hops(),
            arm_c_stats.early_exit_rate() * 100.0,
            arm_c_stats.compute_saved_pct(),
            arm_c_max_kv,
            kv_len_at_hop_100,
            max_rms_drift_pct,
            arm_c_ms,
            speedup_vs_a,
            speedup_vs_b,
        );

        assert_eq!(arm_a_max_kv, T + (K_MAX - 1) * M);
        assert_eq!(arm_b_max_kv, T + M);
        assert_eq!(arm_c_max_kv, T + M);
        assert_eq!(kv_len_at_hop_100, T + M);
        assert_eq!(naive_kv_at_100, T + 100 * M);
        assert!((arm_b_stats.avg_hops() - 4.0).abs() < 1e-6);
        assert!((arm_c_stats.avg_hops() - 2.0).abs() < 1e-6);
        assert!((arm_c_stats.early_exit_rate() - 0.75).abs() < 1e-6);
        assert!((arm_c_stats.compute_saved_pct() - 50.0).abs() < 1e-4);
        assert!(max_rms_drift_pct < 0.5, "max_rms_drift_pct={max_rms_drift_pct}");
        assert!(speedup_vs_a > 1.2, "expected speedup_vs_a > 1.2x, got {speedup_vs_a:.2}x");
    }
}
