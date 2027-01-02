//! First-principles adaptive test-time depth controller for recurrent latent looping.
//!
//! Enables dynamic per-token early-exit halting across recurrent hops (`min_hops..=max_hops`)
//! using a dual-criteria [`LatentConvergenceGate`]:
//!
//! - Relative L2 state shift: `||h_k - h_{k-1}||_2 / (||h_k||_2 + eps) <= rel_delta_threshold`
//! - Directional alignment: `cos_sim(h_k, h_{k-1}) >= cosine_threshold`
//!
//! Requiring both criteria by default (`require_both = true`) prevents false early exits on
//! pure scale shifts (where cosine similarity is `1.0` despite large norm changes) and pure
//! rotational shifts (where norm changes are small relative to direction drift). Non-finite
//! (`NaN` / `Inf`) or zero-norm hidden states fail safe via [`HaltReason::NonFiniteGuard`] and
//! never trigger premature early exit.

use hanzo_ml::{DType, Result, Tensor, D};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use super::PrefixRegister;

/// Hard upper bound on adaptive recurrent hops per token.
pub const MAX_ADAPTIVE_HOPS: usize = 32;
/// Default minimum recurrent hops executed before early-exit checks can fire.
pub const DEFAULT_ADAPTIVE_MIN_HOPS: usize = 1;
/// Default maximum recurrent hops executed per token.
pub const DEFAULT_ADAPTIVE_MAX_HOPS: usize = 4;
/// Default relative L2 state-delta convergence threshold.
pub const DEFAULT_ADAPTIVE_REL_DELTA_THRESHOLD: f32 = 0.02;
/// Default cosine-similarity convergence threshold.
pub const DEFAULT_ADAPTIVE_COSINE_THRESHOLD: f32 = 0.995;
/// Default dual-criterion gate requirement (`rel_delta` AND `cosine_sim`).
pub const DEFAULT_ADAPTIVE_REQUIRE_BOTH: bool = true;
/// Default number of consecutive converged hops required before exiting early.
pub const DEFAULT_ADAPTIVE_PATIENCE: usize = 1;

/// Numerical stabilizer added to denominators in `f64` convergence reductions.
const CONVERGENCE_EPS: f64 = 1e-8;

/// Environment variable toggling adaptive depth early-exit (`0`/`1`/`true`/`false`).
pub const ENV_ADAPTIVE_DEPTH: &str = "HANZO_ADAPTIVE_DEPTH";
/// Environment override for [`AdaptiveDepthConfig::min_hops`].
pub const ENV_ADAPTIVE_MIN_HOPS: &str = "HANZO_ADAPTIVE_MIN_HOPS";
/// Environment override for [`AdaptiveDepthConfig::max_hops`].
pub const ENV_ADAPTIVE_MAX_HOPS: &str = "HANZO_ADAPTIVE_MAX_HOPS";
/// Environment override for [`AdaptiveDepthConfig::rel_delta_threshold`].
pub const ENV_ADAPTIVE_REL_DELTA: &str = "HANZO_ADAPTIVE_REL_DELTA";
/// Environment override for [`AdaptiveDepthConfig::cosine_threshold`].
pub const ENV_ADAPTIVE_COSINE: &str = "HANZO_ADAPTIVE_COSINE";

fn default_min_hops() -> usize {
    DEFAULT_ADAPTIVE_MIN_HOPS
}

fn default_max_hops() -> usize {
    DEFAULT_ADAPTIVE_MAX_HOPS
}

fn default_rel_delta_threshold() -> f32 {
    DEFAULT_ADAPTIVE_REL_DELTA_THRESHOLD
}

fn default_cosine_threshold() -> f32 {
    DEFAULT_ADAPTIVE_COSINE_THRESHOLD
}

fn default_require_both() -> bool {
    DEFAULT_ADAPTIVE_REQUIRE_BOTH
}

fn default_patience() -> usize {
    DEFAULT_ADAPTIVE_PATIENCE
}

/// Configuration for [`AdaptiveDepthController`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(deny_unknown_fields)]
pub struct AdaptiveDepthConfig {
    /// Whether dynamic convergence-based early exit is enabled (`false` runs fixed `max_hops`).
    #[serde(default)]
    pub enabled: bool,
    /// Minimum hops executed before early-exit convergence checks can halt (`>= 1`).
    #[serde(default = "default_min_hops")]
    pub min_hops: usize,
    /// Maximum hops executed per token (`min_hops <= max_hops <= 32`).
    #[serde(default = "default_max_hops")]
    pub max_hops: usize,
    /// Early-exit threshold on `||h_k - h_{k-1}||_2 / (||h_k||_2 + eps)` (finite in `[0.0, 1.0]`).
    #[serde(default = "default_rel_delta_threshold")]
    pub rel_delta_threshold: f32,
    /// Early-exit threshold on `cos_sim(h_k, h_{k-1})` (finite in `[-1.0, 1.0]`).
    #[serde(default = "default_cosine_threshold")]
    pub cosine_threshold: f32,
    /// Require BOTH relative L2 delta and cosine convergence (`true` by default).
    #[serde(default = "default_require_both")]
    pub require_both: bool,
    /// Consecutive converged hops (at or after `min_hops`) required before exiting (`>= 1`).
    #[serde(default = "default_patience")]
    pub patience: usize,
}

impl Default for AdaptiveDepthConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            min_hops: DEFAULT_ADAPTIVE_MIN_HOPS,
            max_hops: DEFAULT_ADAPTIVE_MAX_HOPS,
            rel_delta_threshold: DEFAULT_ADAPTIVE_REL_DELTA_THRESHOLD,
            cosine_threshold: DEFAULT_ADAPTIVE_COSINE_THRESHOLD,
            require_both: DEFAULT_ADAPTIVE_REQUIRE_BOTH,
            patience: DEFAULT_ADAPTIVE_PATIENCE,
        }
    }
}

impl AdaptiveDepthConfig {
    /// Validate all fields fail-closed, rejecting `NaN`, `Inf`, zero bounds, and out-of-range caps.
    pub fn validate(&self) -> std::result::Result<Self, String> {
        if self.min_hops < 1 {
            return Err(format!(
                "adaptive_depth.min_hops must be >= 1, got {}",
                self.min_hops
            ));
        }
        if self.max_hops < self.min_hops {
            return Err(format!(
                "adaptive_depth.max_hops ({}) must be >= min_hops ({})",
                self.max_hops, self.min_hops
            ));
        }
        if self.max_hops > MAX_ADAPTIVE_HOPS {
            return Err(format!(
                "adaptive_depth.max_hops ({}) exceeds hard cap {MAX_ADAPTIVE_HOPS}",
                self.max_hops
            ));
        }
        if !self.rel_delta_threshold.is_finite()
            || !(0.0..=1.0).contains(&self.rel_delta_threshold)
        {
            return Err(format!(
                "adaptive_depth.rel_delta_threshold must be finite in [0.0, 1.0], got {}",
                self.rel_delta_threshold
            ));
        }
        if !self.cosine_threshold.is_finite() || !(-1.0..=1.0).contains(&self.cosine_threshold) {
            return Err(format!(
                "adaptive_depth.cosine_threshold must be finite in [-1.0, 1.0], got {}",
                self.cosine_threshold
            ));
        }
        if self.patience < 1 {
            return Err(format!(
                "adaptive_depth.patience must be >= 1, got {}",
                self.patience
            ));
        }
        Ok(*self)
    }

    /// Derive principled adaptive depth hyperparameters from backbone layer count and hidden width.
    ///
    /// Compact models (`num_layers < 32 && hidden_size < 2048`) default to a 3-hop ceiling with
    /// slightly looser thresholds to avoid redundant hops on smaller residual streams; deeper or
    /// wider flagship models default to 4 hops with tighter dual convergence thresholds.
    pub fn autotune(num_layers: usize, hidden_size: usize) -> Self {
        let compact = num_layers < 32 && hidden_size < 2048;
        Self {
            enabled: true,
            min_hops: DEFAULT_ADAPTIVE_MIN_HOPS,
            max_hops: if compact { 3 } else { DEFAULT_ADAPTIVE_MAX_HOPS },
            rel_delta_threshold: if compact {
                0.025
            } else {
                DEFAULT_ADAPTIVE_REL_DELTA_THRESHOLD
            },
            cosine_threshold: if compact {
                0.994
            } else {
                DEFAULT_ADAPTIVE_COSINE_THRESHOLD
            },
            require_both: DEFAULT_ADAPTIVE_REQUIRE_BOTH,
            patience: DEFAULT_ADAPTIVE_PATIENCE,
        }
    }

    /// Build a strictly validated [`AdaptiveDepthConfig`] from environment variables over
    /// [`Self::autotune`].
    ///
    /// Reads:
    /// - `HANZO_ADAPTIVE_DEPTH` (`0`/`1`/`true`/`false`; defaults to `false` when unset)
    /// - `HANZO_ADAPTIVE_MIN_HOPS` (`usize`, `>= 1`)
    /// - `HANZO_ADAPTIVE_MAX_HOPS` (`usize`, `min_hops..=32`)
    /// - `HANZO_ADAPTIVE_REL_DELTA` (`f32`, finite in `[0.0, 1.0]`)
    /// - `HANZO_ADAPTIVE_COSINE` (`f32`, finite in `[-1.0, 1.0]`)
    ///
    /// Any malformed, non-finite, or out-of-range environment override returns `Err`.
    pub fn from_env_or_autotune(
        num_layers: usize,
        hidden_size: usize,
    ) -> std::result::Result<Self, String> {
        Self::from_lookup_or_autotune(&|k| std::env::var(k).ok(), num_layers, hidden_size)
    }

    pub(crate) fn from_lookup_or_autotune(
        lookup: &dyn Fn(&str) -> Option<String>,
        num_layers: usize,
        hidden_size: usize,
    ) -> std::result::Result<Self, String> {
        let mut cfg = Self::autotune(num_layers, hidden_size);
        cfg.enabled = match lookup(ENV_ADAPTIVE_DEPTH) {
            None => false,
            Some(raw) => parse_strict_bool(ENV_ADAPTIVE_DEPTH, &raw)?,
        };
        if let Some(raw) = lookup(ENV_ADAPTIVE_MIN_HOPS) {
            cfg.min_hops = parse_strict_usize(ENV_ADAPTIVE_MIN_HOPS, &raw)?;
        }
        if let Some(raw) = lookup(ENV_ADAPTIVE_MAX_HOPS) {
            cfg.max_hops = parse_strict_usize(ENV_ADAPTIVE_MAX_HOPS, &raw)?;
        }
        if let Some(raw) = lookup(ENV_ADAPTIVE_REL_DELTA) {
            cfg.rel_delta_threshold = parse_strict_f32(ENV_ADAPTIVE_REL_DELTA, &raw)?;
        }
        if let Some(raw) = lookup(ENV_ADAPTIVE_COSINE) {
            cfg.cosine_threshold = parse_strict_f32(ENV_ADAPTIVE_COSINE, &raw)?;
        }
        cfg.validate()
    }
}

fn parse_strict_bool(name: &str, raw: &str) -> std::result::Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        other => Err(format!(
            "{name} must be a boolean (0/1/true/false/yes/no/on/off), got `{other}`"
        )),
    }
}

fn parse_strict_usize(name: &str, raw: &str) -> std::result::Result<usize, String> {
    raw.trim()
        .parse::<usize>()
        .map_err(|_| format!("{name} must be a non-negative integer, got `{}`", raw.trim()))
}

fn parse_strict_f32(name: &str, raw: &str) -> std::result::Result<f32, String> {
    let val = raw
        .trim()
        .parse::<f32>()
        .map_err(|_| format!("{name} must be a finite float, got `{}`", raw.trim()))?;
    if !val.is_finite() {
        return Err(format!("{name} must be finite, got `{}`", raw.trim()));
    }
    Ok(val)
}

/// Terminal or per-hop guard reason reported by [`AdaptiveDepthController`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum HaltReason {
    /// Adaptive early-exit was disabled; the loop ran a fixed hop budget.
    FixedDepth,
    /// Latent hidden states converged within the configured thresholds and patience.
    Converged,
    /// Executed all `max_hops` without triggering early-exit convergence.
    MaxHopsReached,
    /// Non-finite (`NaN`/`Inf`) or zero-norm hidden states triggered the fail-safe guard.
    NonFiniteGuard,
}

/// Finite-safe convergence measurements between two consecutive latent hidden states.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConvergenceSample {
    /// Relative L2 delta: `||curr - prev||_2 / (||curr||_2 + eps)`.
    pub rel_delta: f32,
    /// Cosine similarity: `<prev, curr> / (||prev||_2 * ||curr||_2 + eps)`.
    pub cosine_sim: f32,
    /// `true` only when both inputs were non-empty, equal-length, finite, and non-zero norm.
    pub is_valid: bool,
}

impl ConvergenceSample {
    const INVALID: Self = Self {
        rel_delta: f32::NAN,
        cosine_sim: f32::NAN,
        is_valid: false,
    };
}

/// Stateless finite-safe evaluator for latent hidden-state convergence across recurrent hops.
pub struct LatentConvergenceGate;

impl LatentConvergenceGate {
    /// Measure exact `f64`-accumulated relative L2 delta and cosine similarity between `prev` and
    /// `curr` `f32` slices.
    ///
    /// Returns an invalid sample (`is_valid == false`) if slices are empty, length-mismatched,
    /// contain any `NaN`/`Inf` element, or have zero L2 norm — guaranteeing non-finite or
    /// collapsed hidden states never falsely trigger early exit.
    #[allow(clippy::cast_possible_truncation)]
    pub fn measure_slices(prev: &[f32], curr: &[f32]) -> ConvergenceSample {
        if prev.is_empty() || prev.len() != curr.len() {
            return ConvergenceSample::INVALID;
        }
        let mut diff_sq = 0.0f64;
        let mut prev_sq = 0.0f64;
        let mut curr_sq = 0.0f64;
        let mut dot = 0.0f64;

        for (&p, &c) in prev.iter().zip(curr.iter()) {
            if !p.is_finite() || !c.is_finite() {
                return ConvergenceSample::INVALID;
            }
            let pf = f64::from(p);
            let cf = f64::from(c);
            let d = cf - pf;
            diff_sq += d * d;
            prev_sq += pf * pf;
            curr_sq += cf * cf;
            dot += pf * cf;
        }

        if !diff_sq.is_finite()
            || !prev_sq.is_finite()
            || !curr_sq.is_finite()
            || !dot.is_finite()
            || prev_sq <= 0.0
            || curr_sq <= 0.0
        {
            return ConvergenceSample::INVALID;
        }

        let prev_norm = prev_sq.sqrt();
        let curr_norm = curr_sq.sqrt();
        let diff_norm = diff_sq.max(0.0).sqrt();
        let norm_prod = prev_norm * curr_norm;
        if !norm_prod.is_finite()
            || norm_prod <= 0.0
            || prev_norm <= CONVERGENCE_EPS
            || curr_norm <= CONVERGENCE_EPS
        {
            return ConvergenceSample::INVALID;
        }
        let rel_delta = (diff_norm / curr_norm) as f32;
        let cosine_sim = (dot / norm_prod).clamp(-1.0, 1.0) as f32;

        if !rel_delta.is_finite() || !cosine_sim.is_finite() {
            return ConvergenceSample::INVALID;
        }

        ConvergenceSample {
            rel_delta,
            cosine_sim,
            is_valid: true,
        }
    }

    /// Measure convergence between two Hanzo ML [`Tensor`] hidden states.
    ///
    /// When `prev` and `curr` share the same shape, compares all elements directly. When both are
    /// 3D `[B, L, D]` with matching `(B, D)` but different sequence lengths (e.g. hop 0 prompt
    /// output `[B, T, D]` vs hop 1 prefix-register output `[B, T + M, D]`), compares the aligned
    /// final token slice `[B, 1, D]`. Returns an error on incompatible shapes.
    pub fn measure_tensors(prev: &Tensor, curr: &Tensor) -> Result<ConvergenceSample> {
        let (a, b) = align_comparable_tensors(prev, curr)?;
        let a_vec = a
            .to_dtype(DType::F32)?
            .contiguous()?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let b_vec = b
            .to_dtype(DType::F32)?
            .contiguous()?
            .flatten_all()?
            .to_vec1::<f32>()?;
        Ok(Self::measure_slices(&a_vec, &b_vec))
    }

    /// Evaluate whether `sample` satisfies the convergence thresholds in `cfg`.
    #[inline]
    pub fn is_converged(cfg: &AdaptiveDepthConfig, sample: &ConvergenceSample) -> bool {
        if !sample.is_valid || !sample.rel_delta.is_finite() || !sample.cosine_sim.is_finite() {
            return false;
        }
        let delta_ok = sample.rel_delta <= cfg.rel_delta_threshold;
        let cosine_ok = sample.cosine_sim >= cfg.cosine_threshold;
        if cfg.require_both {
            delta_ok && cosine_ok
        } else {
            delta_ok || cosine_ok
        }
    }
}

fn align_comparable_tensors(prev: &Tensor, curr: &Tensor) -> Result<(Tensor, Tensor)> {
    let p_dims = prev.dims();
    let c_dims = curr.dims();
    if p_dims == c_dims {
        return Ok((prev.clone(), curr.clone()));
    }
    if p_dims.len() == 3
        && c_dims.len() == 3
        && p_dims[0] == c_dims[0]
        && p_dims[2] == c_dims[2]
        && p_dims[1] > 0
        && c_dims[1] > 0
    {
        let p_last = prev.narrow(1, p_dims[1] - 1, 1)?;
        let c_last = curr.narrow(1, c_dims[1] - 1, 1)?;
        return Ok((p_last, c_last));
    }
    hanzo_ml::bail!(
        "AdaptiveDepthController tensor shape mismatch: prev {:?} vs curr {:?}",
        p_dims,
        c_dims
    );
}

/// Per-hop control decision returned by [`AdaptiveDepthController::step`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HopDecision {
    /// 1-indexed hop count completed so far (`1..=max_hops`).
    pub hop: usize,
    /// Whether the recurrent loop should stop after this hop.
    pub should_halt: bool,
    /// Whether this hop exited strictly before `max_hops` due to convergence.
    pub halted_early: bool,
    /// Whether this hop met the convergence gate thresholds.
    pub converged: bool,
    /// Consecutive converged hops observed at or after `min_hops`.
    pub consecutive_converged: usize,
    /// Measured relative L2 delta for this hop (`None` if skipped or non-finite).
    pub rel_delta: Option<f32>,
    /// Measured cosine similarity for this hop (`None` if skipped or non-finite).
    pub cosine_sim: Option<f32>,
    /// Active halt or safety-guard reason on this hop (`None` while continuing normally).
    pub halt_reason: Option<HaltReason>,
}

/// Per-token adaptive depth execution summary.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AdaptiveDepthMetrics {
    pub hops_executed: usize,
    pub max_hops: usize,
    pub halted_early: bool,
    pub halt_reason: HaltReason,
    pub last_rel_delta: Option<f32>,
    pub last_cosine_sim: Option<f32>,
}

impl AdaptiveDepthMetrics {
    /// Fraction of maximum recurrent compute saved by early exit:
    /// `1.0 - (hops_executed as f32 / max_hops as f32)`, clamped to `[0.0, 1.0]`.
    #[inline]
    #[allow(clippy::cast_precision_loss)]
    pub fn compute_saved_ratio(&self) -> f32 {
        if self.max_hops == 0 {
            return 0.0;
        }
        (1.0 - (self.hops_executed as f32 / self.max_hops as f32)).clamp(0.0, 1.0)
    }
}

/// Stateful per-token controller governing adaptive recurrent test-time depth.
#[derive(Clone, Debug)]
pub struct AdaptiveDepthController {
    cfg: AdaptiveDepthConfig,
    hops_executed: usize,
    consecutive_converged: usize,
    halted_early: bool,
    saw_non_finite: bool,
    last_rel_delta: Option<f32>,
    last_cosine_sim: Option<f32>,
    halt_reason: HaltReason,
}

impl AdaptiveDepthController {
    /// Construct a validated controller from `cfg`.
    pub fn new(cfg: AdaptiveDepthConfig) -> std::result::Result<Self, String> {
        let cfg = cfg.validate()?;
        let halt_reason = if cfg.enabled {
            HaltReason::MaxHopsReached
        } else {
            HaltReason::FixedDepth
        };
        Ok(Self {
            cfg,
            hops_executed: 0,
            consecutive_converged: 0,
            halted_early: false,
            saw_non_finite: false,
            last_rel_delta: None,
            last_cosine_sim: None,
            halt_reason,
        })
    }

    /// Borrow the active validated [`AdaptiveDepthConfig`].
    #[inline]
    pub fn config(&self) -> &AdaptiveDepthConfig {
        &self.cfg
    }

    /// Reset internal per-token counters so the controller can be reused on the next token.
    pub fn reset(&mut self) {
        self.hops_executed = 0;
        self.consecutive_converged = 0;
        self.halted_early = false;
        self.saw_non_finite = false;
        self.last_rel_delta = None;
        self.last_cosine_sim = None;
        self.halt_reason = if self.cfg.enabled {
            HaltReason::MaxHopsReached
        } else {
            HaltReason::FixedDepth
        };
    }

    /// Evaluate one recurrent hop on raw `f32` hidden-state slices `(prev_h, curr_h)`.
    pub fn step_slices(&mut self, prev_h: &[f32], curr_h: &[f32]) -> HopDecision {
        if !self.cfg.enabled {
            return self.step_fixed();
        }
        let sample = LatentConvergenceGate::measure_slices(prev_h, curr_h);
        self.apply_sample(sample)
    }

    /// Evaluate one recurrent hop on Hanzo ML [`Tensor`] hidden states `(prev_h, curr_h)`.
    pub fn step(&mut self, prev_h: &Tensor, curr_h: &Tensor) -> Result<HopDecision> {
        if !self.cfg.enabled {
            let _ = align_comparable_tensors(prev_h, curr_h)?;
            return Ok(self.step_fixed());
        }
        let sample = LatentConvergenceGate::measure_tensors(prev_h, curr_h)?;
        Ok(self.apply_sample(sample))
    }

    /// Record an initial hop whose output shape cannot be elementwise-compared to the prompt input
    /// (for example when hop 0 emits extracted register slots `[B, M, D]` while the prompt has
    /// shape `[B, T, D]`). Never halts early; only halts when `max_hops` is already reached.
    pub fn record_initial_hop(&mut self) -> HopDecision {
        self.hops_executed = self.hops_executed.saturating_add(1);
        let hop = self.hops_executed;
        let at_cap = hop >= self.cfg.max_hops;
        let reason = if !self.cfg.enabled {
            self.halt_reason = HaltReason::FixedDepth;
            at_cap.then_some(HaltReason::FixedDepth)
        } else if at_cap {
            self.halt_reason = if self.saw_non_finite {
                HaltReason::NonFiniteGuard
            } else {
                HaltReason::MaxHopsReached
            };
            Some(self.halt_reason)
        } else {
            None
        };
        HopDecision {
            hop,
            should_halt: at_cap,
            halted_early: false,
            converged: false,
            consecutive_converged: self.consecutive_converged,
            rel_delta: None,
            cosine_sim: None,
            halt_reason: reason,
        }
    }

    fn step_fixed(&mut self) -> HopDecision {
        self.hops_executed = self.hops_executed.saturating_add(1);
        let hop = self.hops_executed;
        let should_halt = hop >= self.cfg.max_hops;
        self.halt_reason = HaltReason::FixedDepth;
        HopDecision {
            hop,
            should_halt,
            halted_early: false,
            converged: false,
            consecutive_converged: 0,
            rel_delta: None,
            cosine_sim: None,
            halt_reason: should_halt.then_some(HaltReason::FixedDepth),
        }
    }

    fn apply_sample(&mut self, sample: ConvergenceSample) -> HopDecision {
        self.hops_executed = self.hops_executed.saturating_add(1);
        let hop = self.hops_executed;
        let at_cap = hop >= self.cfg.max_hops;

        if !sample.is_valid {
            self.consecutive_converged = 0;
            self.saw_non_finite = true;
            self.last_rel_delta = None;
            self.last_cosine_sim = None;
            self.halt_reason = HaltReason::NonFiniteGuard;
            return HopDecision {
                hop,
                should_halt: at_cap,
                halted_early: false,
                converged: false,
                consecutive_converged: 0,
                rel_delta: None,
                cosine_sim: None,
                halt_reason: Some(HaltReason::NonFiniteGuard),
            };
        }

        self.last_rel_delta = Some(sample.rel_delta);
        self.last_cosine_sim = Some(sample.cosine_sim);
        let converged = LatentConvergenceGate::is_converged(&self.cfg, &sample);

        if hop < self.cfg.min_hops {
            self.consecutive_converged = 0;
            let halt_reason = if at_cap {
                self.halt_reason = if self.saw_non_finite {
                    HaltReason::NonFiniteGuard
                } else {
                    HaltReason::MaxHopsReached
                };
                Some(self.halt_reason)
            } else {
                None
            };
            return HopDecision {
                hop,
                should_halt: at_cap,
                halted_early: false,
                converged,
                consecutive_converged: 0,
                rel_delta: self.last_rel_delta,
                cosine_sim: self.last_cosine_sim,
                halt_reason,
            };
        }

        if converged {
            self.consecutive_converged = self.consecutive_converged.saturating_add(1);
        } else {
            self.consecutive_converged = 0;
        }

        let met_patience = self.consecutive_converged >= self.cfg.patience;
        if met_patience && !at_cap {
            self.halted_early = true;
            self.halt_reason = HaltReason::Converged;
            return HopDecision {
                hop,
                should_halt: true,
                halted_early: true,
                converged: true,
                consecutive_converged: self.consecutive_converged,
                rel_delta: self.last_rel_delta,
                cosine_sim: self.last_cosine_sim,
                halt_reason: Some(HaltReason::Converged),
            };
        }

        if at_cap {
            self.halt_reason = if self.saw_non_finite {
                HaltReason::NonFiniteGuard
            } else {
                HaltReason::MaxHopsReached
            };
            return HopDecision {
                hop,
                should_halt: true,
                halted_early: false,
                converged,
                consecutive_converged: self.consecutive_converged,
                rel_delta: self.last_rel_delta,
                cosine_sim: self.last_cosine_sim,
                halt_reason: Some(self.halt_reason),
            };
        }

        HopDecision {
            hop,
            should_halt: false,
            halted_early: false,
            converged,
            consecutive_converged: self.consecutive_converged,
            rel_delta: self.last_rel_delta,
            cosine_sim: self.last_cosine_sim,
            halt_reason: None,
        }
    }

    /// Snapshot the final per-token [`AdaptiveDepthMetrics`].
    #[inline]
    pub fn metrics(&self) -> AdaptiveDepthMetrics {
        AdaptiveDepthMetrics {
            hops_executed: self.hops_executed,
            max_hops: self.cfg.max_hops,
            halted_early: self.halted_early,
            halt_reason: self.halt_reason,
            last_rel_delta: self.last_rel_delta,
            last_cosine_sim: self.last_cosine_sim,
        }
    }
}

/// Running sequence-level accumulator over per-token [`AdaptiveDepthMetrics`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdaptiveDepthStats {
    pub tokens: usize,
    pub total_hops: usize,
    pub total_max_hops: usize,
    pub early_exits: usize,
}

impl AdaptiveDepthStats {
    /// Create an empty accumulator.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Accumulate one token's [`AdaptiveDepthMetrics`].
    #[inline]
    pub fn record(&mut self, metrics: &AdaptiveDepthMetrics) {
        self.tokens = self.tokens.saturating_add(1);
        self.total_hops = self.total_hops.saturating_add(metrics.hops_executed);
        self.total_max_hops = self.total_max_hops.saturating_add(metrics.max_hops);
        if metrics.halted_early {
            self.early_exits = self.early_exits.saturating_add(1);
        }
    }

    /// Mean hops executed per token (`0.0` when no tokens recorded).
    #[inline]
    #[allow(clippy::cast_precision_loss)]
    pub fn avg_hops(&self) -> f32 {
        if self.tokens == 0 {
            0.0
        } else {
            self.total_hops as f32 / self.tokens as f32
        }
    }

    /// Fraction of tokens that exited early (`0.0..=1.0`).
    #[inline]
    #[allow(clippy::cast_precision_loss)]
    pub fn early_exit_rate(&self) -> f32 {
        if self.tokens == 0 {
            0.0
        } else {
            self.early_exits as f32 / self.tokens as f32
        }
    }

    /// Percentage of maximum recurrent hop compute saved across the sequence (`0.0..=100.0`).
    #[inline]
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn compute_saved_pct(&self) -> f32 {
        if self.total_max_hops == 0 {
            return 0.0;
        }
        ((1.0 - (self.total_hops as f64 / self.total_max_hops as f64)).clamp(0.0, 1.0) * 100.0)
            as f32
    }
}

/// Execute up to `adaptive_cfg.max_hops` recurrent passes over `prompt_embeds` (`[B, T, D]`)
/// through a zero-parameter [`PrefixRegister`], evaluating [`AdaptiveDepthController::step`]
/// after each hop `>= min_hops` and halting cleanly on convergence.
///
/// Sequence length stays strictly `O(1)` (`T + M`) across all hops `>= 1` via in-place
/// [`PrefixRegister::overwrite`]. Returns `(final_hidden, AdaptiveDepthMetrics)`.
pub fn run_with_prefix_register_adaptive(
    register: &PrefixRegister,
    adaptive_cfg: &AdaptiveDepthConfig,
    prompt_embeds: Tensor,
    attention_mask: Option<Tensor>,
    mut run_pass: impl FnMut(usize, &Tensor, Option<&Tensor>) -> Result<Tensor>,
    mut project_slots: impl FnMut(&Tensor) -> Result<Tensor>,
) -> Result<(Tensor, AdaptiveDepthMetrics)> {
    let mut controller =
        AdaptiveDepthController::new(*adaptive_cfg).map_err(hanzo_ml::Error::Msg)?;
    let (b, t, d) = prompt_embeds.dims3()?;
    if b == 0 || t == 0 || d == 0 {
        hanzo_ml::bail!(
            "run_with_prefix_register_adaptive requires non-empty 3D prompt_embeds [B, T, D], got {:?}",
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
            "run_with_prefix_register_adaptive received empty hidden state on hop 0: {:?}",
            hidden.dims()
        );
    }

    let hop0_decision = if hidden.dims() == prompt_embeds.dims() {
        controller.step(&prompt_embeds, &hidden)?
    } else {
        controller.record_initial_hop()
    };
    if hop0_decision.should_halt {
        return Ok((hidden, controller.metrics()));
    }

    let slots_0 = project_slots(&hidden)?;
    let (mut seq, mask) = register.inject(&prompt_embeds, &slots_0, attention_mask.as_ref())?;

    for hop in 1..adaptive_cfg.max_hops {
        let prev_hidden = hidden;
        hidden = run_pass(hop, &seq, mask.as_ref())?;
        if hidden.dims().is_empty() || hidden.elem_count() == 0 {
            hanzo_ml::bail!(
                "run_with_prefix_register_adaptive received empty hidden state on hop {hop}: {:?}",
                hidden.dims()
            );
        }

        let decision = controller.step(&prev_hidden, &hidden)?;
        if decision.should_halt {
            break;
        }

        if hop + 1 < adaptive_cfg.max_hops {
            let next_slots = project_slots(&hidden)?;
            seq = register.overwrite(&seq, &next_slots)?;
        }
    }

    Ok((hidden, controller.metrics()))
}

/// Lightweight per-loop, per-layer KV cache indexed by `(loop_idx, layer_idx)`.
///
/// Isolates KV histories across consecutive recurrent passes over the same decoder layer so
/// pass `0` and pass `1..` never overwrite or collide in shared attention caches. Key and value
/// tensors are concatenated along the sequence dimension (`D::Minus2`, e.g. `[B, H, T, D]`).
#[derive(Clone, Debug, Default)]
pub struct LoopKvCache {
    entries: HashMap<(usize, usize), (Tensor, Tensor)>,
}

impl LoopKvCache {
    /// Create an empty [`LoopKvCache`].
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Append `(k, v)` for `(loop_idx, layer_idx)` along `dim -2` (`D::Minus2`) and return the
    /// full accumulated `(k_total, v_total)` pair for that `(loop_idx, layer_idx)` slot.
    pub fn update(
        &mut self,
        loop_idx: usize,
        layer_idx: usize,
        k: Tensor,
        v: Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let k_dims = k.dims();
        let v_dims = v.dims();
        let k_rank = k_dims.len();
        let v_rank = v_dims.len();
        if k_rank < 2 || v_rank < 2 {
            hanzo_ml::bail!(
                "LoopKvCache::update requires rank >= 2 tensors (sequence at dim -2), got k={:?}, v={:?}",
                k_dims,
                v_dims
            );
        }
        if k_rank != v_rank {
            hanzo_ml::bail!(
                "LoopKvCache::update rank mismatch: k={:?} vs v={:?}",
                k_dims,
                v_dims
            );
        }
        if k.dtype() != v.dtype() {
            hanzo_ml::bail!(
                "LoopKvCache::update dtype mismatch: k={:?} vs v={:?}",
                k.dtype(),
                v.dtype()
            );
        }
        if !k.device().same_device(v.device()) {
            hanzo_ml::bail!(
                "LoopKvCache::update device mismatch: k={:?} vs v={:?}",
                k.device(),
                v.device()
            );
        }
        let seq_dim = k_rank - 2;
        let k_seq = k.dim(D::Minus2)?;
        let v_seq = v.dim(D::Minus2)?;
        if k_seq == 0 || v_seq == 0 {
            hanzo_ml::bail!(
                "LoopKvCache::update requires non-zero sequence length at dim -2, got k={k_seq}, v={v_seq}"
            );
        }
        if k_seq != v_seq {
            hanzo_ml::bail!(
                "LoopKvCache::update sequence length mismatch at dim -2: k={k_seq} vs v={v_seq}"
            );
        }
        if k_dims[..seq_dim] != v_dims[..seq_dim] {
            hanzo_ml::bail!(
                "LoopKvCache::update batch/head dims mismatch: k={:?} vs v={:?}",
                k_dims,
                v_dims
            );
        }
        let key = (loop_idx, layer_idx);
        let (out_k, out_v) = if let Some((prev_k, prev_v)) = self.entries.get(&key) {
            if prev_k.dtype() != k.dtype() || prev_v.dtype() != v.dtype() {
                hanzo_ml::bail!(
                    "LoopKvCache::update dtype mismatch against cached entry ({loop_idx}, {layer_idx}): cached=({:?}, {:?}), new=({:?}, {:?})",
                    prev_k.dtype(),
                    prev_v.dtype(),
                    k.dtype(),
                    v.dtype()
                );
            }
            if !prev_k.device().same_device(k.device()) || !prev_v.device().same_device(v.device()) {
                hanzo_ml::bail!(
                    "LoopKvCache::update device mismatch against cached entry ({loop_idx}, {layer_idx})"
                );
            }
            if prev_k.dims().len() != k_rank || prev_v.dims().len() != v_rank {
                hanzo_ml::bail!(
                    "LoopKvCache::update rank mismatch against cached entry for ({loop_idx}, {layer_idx}): cached k={:?}, new k={:?}",
                    prev_k.dims(),
                    k_dims
                );
            }
            for ax in 0..k_rank {
                if ax == seq_dim {
                    continue;
                }
                if prev_k.dims()[ax] != k_dims[ax] || prev_v.dims()[ax] != v_dims[ax] {
                    hanzo_ml::bail!(
                        "LoopKvCache::update non-sequence dim {ax} mismatch for ({loop_idx}, {layer_idx}): cached k={:?}/v={:?}, new k={:?}/v={:?}",
                        prev_k.dims(),
                        prev_v.dims(),
                        k_dims,
                        v_dims
                    );
                }
            }
            let cat_k = Tensor::cat(&[prev_k, &k], seq_dim)?;
            let cat_v = Tensor::cat(&[prev_v, &v], seq_dim)?;
            (cat_k, cat_v)
        } else {
            (k, v)
        };
        self.entries.insert(key, (out_k.clone(), out_v.clone()));
        Ok((out_k, out_v))
    }

    /// Borrow the cached `(k, v)` tensors for `(loop_idx, layer_idx)`, if present.
    #[inline]
    pub fn get(&self, loop_idx: usize, layer_idx: usize) -> Option<(&Tensor, &Tensor)> {
        self.entries.get(&(loop_idx, layer_idx)).map(|(k, v)| (k, v))
    }

    /// Current cached sequence length (`dim -2`) for `(loop_idx, layer_idx)`, or `0` if absent.
    #[inline]
    pub fn seq_len(&self, loop_idx: usize, layer_idx: usize) -> usize {
        self.entries
            .get(&(loop_idx, layer_idx))
            .and_then(|(k, _)| k.dims().len().checked_sub(2).map(|ax| k.dims()[ax]))
            .unwrap_or(0)
    }

    /// Truncate every cached `(loop_idx, layer_idx)` entry along `dim -2` to at most `max_len`
    /// tokens atomically. When `max_len == 0`, clears all cached entries.
    pub fn crop(&mut self, max_len: usize) -> Result<()> {
        if max_len == 0 {
            self.entries.clear();
            return Ok(());
        }
        let mut staged: Vec<((usize, usize), (Tensor, Tensor))> = Vec::new();
        for (&key, (k, v)) in &self.entries {
            let seq_dim = k.dims().len() - 2;
            let cur_len = k.dims()[seq_dim];
            if cur_len > max_len {
                let new_k = k.narrow(seq_dim, 0, max_len)?.contiguous()?;
                let new_v = v.narrow(seq_dim, 0, max_len)?.contiguous()?;
                staged.push((key, (new_k, new_v)));
            }
        }
        for (key, (new_k, new_v)) in staged {
            self.entries.insert(key, (new_k, new_v));
        }
        Ok(())
    }

    /// Clear all cached `(loop_idx, layer_idx)` entries.
    #[inline]
    pub fn reset(&mut self) {
        self.entries.clear();
    }

    /// Number of populated `(loop_idx, layer_idx)` cache entries.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no `(loop_idx, layer_idx)` entries are cached.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
