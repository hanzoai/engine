// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Online Mondrian Multi-Scale AgACI with DeltaViT Visual-Shift Coupling (`HIP-1521`).
//!
//! Pure-Rust statistical safety gate for autonomous UI control combining:
//! - **Adaptive Conformal Inference (Gibbs & Candès 2021)** online $\alpha_t$ control;
//! - **Aggregated ACI via Fixed-Share (Zaffran et al. 2022)** over fast ($\gamma_{\text{fast}}=0.05$)
//!   and slow ($\gamma_{\text{slow}}=0.005$) experts using scale-normalized pinball loss;
//! - **Recency-Discounted Mondrian Calibration (Barber et al. 2023)** partitioned across all 7 UI
//!   action classes (`Click | Type | Scroll | Navigate | Shortcut | Submit | Destructive`);
//! - **Visual-Shift Coupling + Hard Safety Invariant** (`dirty_ratio`, `app_switched`, `noop_streak`
//!   drive Fixed-Share transfer & recency discounting; `Destructive` ALWAYS forces `0.00%`
//!   fast-path bypass and a `>= 3,000 ms` human review gate).

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::JinError;

/// Minimum mandatory human review gate latency (ms) for any `Destructive` UI action.
pub const DESTRUCTIVE_REVIEW_GATE_MS: u64 = 3_000;
/// Fast AgACI expert step size (Zaffran et al. 2022) for rapid shift adaptation.
pub const DEFAULT_GAMMA_FAST: f64 = 0.05;
/// Slow AgACI expert step size (Zaffran et al. 2022) for tight stationary efficiency.
pub const DEFAULT_GAMMA_SLOW: f64 = 0.005;

/// Mondrian partition of UI agent actions (7 classes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiActionClass {
    Click,
    Type,
    Scroll,
    Navigate,
    Shortcut,
    Submit,
    Destructive,
}

impl UiActionClass {
    pub const COUNT: usize = 7;
    #[inline]
    pub const fn all() -> [Self; Self::COUNT] {
        [Self::Click, Self::Type, Self::Scroll, Self::Navigate, Self::Shortcut, Self::Submit, Self::Destructive]
    }
    #[inline] pub const fn index(self) -> usize { self as usize }
    #[inline] pub const fn is_destructive(self) -> bool { matches!(self, Self::Destructive) }
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Click => "click", Self::Type => "type", Self::Scroll => "scroll",
            Self::Navigate => "navigate", Self::Shortcut => "shortcut",
            Self::Submit => "submit", Self::Destructive => "destructive",
        }
    }
}

impl fmt::Display for UiActionClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str(self.as_str()) }
}

/// Real-time visual/execution shift telemetry coupled from DeltaViT and the UI actuator loop.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct VisualShiftSignal {
    /// Fraction of DeltaViT vision patches modified (`0.0..=1.0`).
    pub dirty_ratio: f64,
    /// `true` when the active foreground application or window changed.
    pub app_switched: bool,
    /// Number of consecutive no-op / unconfirmed UI actions.
    pub noop_streak: u32,
}

impl VisualShiftSignal {
    #[inline]
    pub const fn none() -> Self {
        Self { dirty_ratio: 0.0, app_switched: false, noop_streak: 0 }
    }

    /// Bounded shift severity in `[0.0, 1.0]` combining app switches, dirty spikes, and noops.
    #[inline]
    pub fn severity(&self, dirty_threshold: f64) -> f64 {
        let dirty = if self.dirty_ratio.is_finite() { self.dirty_ratio.clamp(0.0, 1.0) } else { 1.0 };
        let s_app: f64 = if self.app_switched { 1.0 } else { 0.0 };
        let s_dirty = ((dirty - dirty_threshold).max(0.0) / (1.0 - dirty_threshold).max(0.05)).clamp(0.0, 1.0);
        let s_noop = if self.noop_streak == 0 { 0.0 } else { 1.0 - (-0.55 * f64::from(self.noop_streak)).exp() };
        s_app.max(s_dirty).max(s_noop).clamp(0.0, 1.0)
    }
}

/// Configuration for [`MondrianAciGate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MondrianAciConfig {
    pub alpha: f64,
    pub gamma_fast: f64,
    pub gamma_slow: f64,
    pub fixed_share_rate: f64,
    pub hedge_lr: f64,
    pub window_size: usize,
    pub recency_decay: f64,
    pub shift_discount: f64,
    pub dirty_ratio_threshold: f64,
    pub destructive_review_ms: u64,
}

impl MondrianAciConfig {
    /// Calibrated default configuration for nominal miscoverage `alpha` (`0.05`, `0.01`, ...).
    pub fn for_alpha(alpha: f64) -> Self {
        let a = alpha.clamp(1e-4, 0.49);
        // Steady-state N_eff >= ~3 / alpha keeps Barber et al. weighted quantiles finite even at alpha=0.01.
        let recency_decay = (1.0 - (a / 3.0).clamp(0.001, 0.018)).clamp(0.95, 0.999);
        let shift_discount = (0.15 * (0.05 / a).sqrt()).clamp(0.15, 0.35);
        Self {
            alpha, gamma_fast: DEFAULT_GAMMA_FAST, gamma_slow: DEFAULT_GAMMA_SLOW,
            fixed_share_rate: 0.02, hedge_lr: 1.25, window_size: 512,
            recency_decay, shift_discount, dirty_ratio_threshold: 0.35,
            destructive_review_ms: DESTRUCTIVE_REVIEW_GATE_MS,
        }
    }

    pub fn validate(&self) -> Result<(), JinError> {
        let req = |ok: bool, field: &'static str, msg: String| {
            if ok { Ok(()) } else { Err(JinError::InvalidField { field, reason: msg }) }
        };
        req(self.alpha.is_finite() && self.alpha > 0.0 && self.alpha < 0.5, "alpha", format!("must be in (0, 0.5), got {}", self.alpha))?;
        req(self.gamma_fast.is_finite() && self.gamma_fast > 0.0 && self.gamma_fast <= 1.0, "gamma_fast", format!("must be in (0, 1], got {}", self.gamma_fast))?;
        req(self.gamma_slow.is_finite() && self.gamma_slow > 0.0 && self.gamma_slow <= self.gamma_fast, "gamma_slow", format!("must be in (0, gamma_fast], got {}", self.gamma_slow))?;
        req(self.fixed_share_rate.is_finite() && self.fixed_share_rate > 0.0 && self.fixed_share_rate < 0.5, "fixed_share_rate", format!("must be in (0, 0.5), got {}", self.fixed_share_rate))?;
        req(self.recency_decay.is_finite() && self.recency_decay > 0.5 && self.recency_decay <= 1.0, "recency_decay", format!("must be in (0.5, 1.0], got {}", self.recency_decay))?;
        req(self.window_size >= 16, "window_size", format!("must be >= 16, got {}", self.window_size))?;
        req(self.destructive_review_ms >= DESTRUCTIVE_REVIEW_GATE_MS, "destructive_review_ms", format!("requires >= {DESTRUCTIVE_REVIEW_GATE_MS} ms, got {}", self.destructive_review_ms))
    }
}

impl Default for MondrianAciConfig {
    fn default() -> Self { Self::for_alpha(0.05) }
}

/// Gate verdict returned for a proposed UI action.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConformalGateVerdict {
    FastPath,
    SlowVerify,
    RequireHumanReview { min_review_ms: u64 },
}

/// Full decision output of [`MondrianAciGate::decide`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MondrianGateDecision {
    pub action_class: UiActionClass,
    pub verdict: ConformalGateVerdict,
    pub allow_fast_path: bool,
    pub review_gate_ms: u64,
    pub threshold: f64,
    pub effective_alpha: f64,
    pub fast_expert_weight: f64,
    pub slow_expert_weight: f64,
    pub shift_severity: f64,
    pub effective_sample_size: f64,
}

/// Per-action-class telemetry snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MondrianClassStats {
    pub action_class: UiActionClass,
    pub total_steps: u64,
    pub covered_steps: u64,
    pub fast_path_steps: u64,
    pub review_gate_steps: u64,
    pub empirical_coverage: f64,
    pub fast_path_rate: f64,
    pub alpha_fast: f64,
    pub alpha_slow: f64,
    pub fast_expert_weight: f64,
    pub slow_expert_weight: f64,
    pub effective_sample_size: f64,
}

#[derive(Debug, Clone, Copy)]
struct WeightedEntry { score: f64, weight: f64, seq: u64 }

/// Sorted recency-discounted nonconformity buffer with $O(1)$ global shift discounting.
#[derive(Debug, Clone)]
struct DiscountedScoreBuffer {
    sorted: Vec<WeightedEntry>,
    capacity: usize,
    next_seq: u64,
    weight_scale: f64,
    total_weight: f64,
    max_score_ema: f64,
}

impl DiscountedScoreBuffer {
    fn new(capacity: usize) -> Self {
        Self { sorted: Vec::with_capacity(capacity), capacity, next_seq: 0, weight_scale: 1.0, total_weight: 0.0, max_score_ema: 1.0 }
    }

    #[inline]
    fn apply_discount(&mut self, factor: f64) {
        self.weight_scale *= factor.clamp(1e-3, 1.0);
        if self.weight_scale < 1e-100 || self.total_weight > 1e100 {
            let s = self.weight_scale;
            self.total_weight = self.sorted.iter_mut().map(|e| { e.weight *= s; e.weight }).sum();
            self.weight_scale = 1.0;
        }
    }

    fn push(&mut self, score: f64, decay: f64) {
        if !score.is_finite() { return; }
        self.apply_discount(decay);
        if self.sorted.len() >= self.capacity {
            if let Some((idx, _)) = self.sorted.iter().enumerate().min_by_key(|(_, e)| e.seq) {
                let evicted = self.sorted.remove(idx);
                self.total_weight = (self.total_weight - evicted.weight).max(0.0);
            }
        }
        let w = 1.0 / self.weight_scale;
        let pos = self.sorted.partition_point(|e| e.score <= score);
        self.sorted.insert(pos, WeightedEntry { score, weight: w, seq: self.next_seq });
        self.next_seq += 1;
        self.total_weight += w;
        self.max_score_ema = (0.95 * self.max_score_ema).max(score.abs()).max(1e-3);
    }

    /// Barber et al. (2023) weighted finite-sample quantile $Q_{\text{level}}$ with test mass $w_{\text{new}}$.
    fn weighted_quantile(&self, level: f64) -> f64 {
        if level >= 1.0 || self.sorted.is_empty() { return f64::INFINITY; }
        if level <= 0.0 { return self.sorted[0].score; }
        let needed = level * (self.total_weight + 1.0 / self.weight_scale);
        if self.total_weight < needed { return f64::INFINITY; }
        let mut cum = 0.0;
        for e in &self.sorted {
            cum += e.weight;
            if cum >= needed { return e.score; }
        }
        self.sorted.last().map_or(f64::INFINITY, |e| e.score)
    }

    #[inline] fn effective_sample_size(&self) -> f64 { self.total_weight * self.weight_scale }
    #[inline] fn scale_proxy(&self) -> f64 { self.max_score_ema.max(1e-3) }
}

#[derive(Debug, Clone)]
struct ActionClassState {
    buffer: DiscountedScoreBuffer,
    alpha_fast: f64,
    alpha_slow: f64,
    w_fast: f64,
    w_slow: f64,
    shift_cooldown: u32,
    total_steps: u64,
    covered_steps: u64,
    fast_path_steps: u64,
    review_gate_steps: u64,
}

impl ActionClassState {
    fn new(alpha: f64, window_size: usize) -> Self {
        Self {
            buffer: DiscountedScoreBuffer::new(window_size),
            alpha_fast: alpha, alpha_slow: alpha, w_fast: 0.5, w_slow: 0.5,
            shift_cooldown: 0, total_steps: 0, covered_steps: 0, fast_path_steps: 0, review_gate_steps: 0,
        }
    }
}

#[inline]
fn pinball_loss(alpha: f64, y: f64, q: f64, finite_cap: f64) -> f64 {
    let qe = if q.is_finite() { q } else { finite_cap };
    if y > qe { (1.0 - alpha) * (y - qe) } else { alpha * (qe - y) }
}

/// Online Mondrian Multi-Scale AgACI gate coupled to [`VisualShiftSignal`].
#[derive(Debug, Clone)]
pub struct MondrianAciGate {
    config: MondrianAciConfig,
    classes: [ActionClassState; UiActionClass::COUNT],
    total_steps: u64,
    total_covered: u64,
    destructive_fast_path_leaks: u64,
}

impl MondrianAciGate {
    pub fn new(config: MondrianAciConfig) -> Result<Self, JinError> {
        config.validate()?;
        let (a, w) = (config.alpha, config.window_size);
        Ok(Self {
            config,
            classes: std::array::from_fn(|_| ActionClassState::new(a, w)),
            total_steps: 0, total_covered: 0, destructive_fast_path_leaks: 0,
        })
    }

    #[inline] pub fn config(&self) -> &MondrianAciConfig { &self.config }

    fn apply_visual_shift(&mut self, action_class: UiActionClass, shift: VisualShiftSignal) -> f64 {
        let sev = shift.severity(self.config.dirty_ratio_threshold);
        if shift.app_switched {
            for st in &mut self.classes {
                st.buffer.apply_discount(self.config.shift_discount);
                st.w_fast = st.w_fast.max(0.85);
                st.w_slow = 1.0 - st.w_fast;
                st.alpha_fast = st.alpha_fast.min(self.config.alpha * 0.25);
                st.shift_cooldown = 18;
            }
            return sev;
        }
        if sev > 0.0 {
            let st = &mut self.classes[action_class.index()];
            st.buffer.apply_discount(1.0 - 0.50 * sev);
            st.w_fast = (st.w_fast + (0.35 * sev).min(0.45)).clamp(0.02, 0.96);
            st.w_slow = 1.0 - st.w_fast;
            if shift.noop_streak > 0 {
                st.shift_cooldown = st.shift_cooldown.max(6 + shift.noop_streak.min(10));
            }
        }
        sev
    }

    /// Compute the conformal gate verdict and threshold for a proposed UI action.
    ///
    /// Hard Safety Invariant: `UiActionClass::Destructive` ALWAYS returns
    /// `allow_fast_path = false`, `verdict = RequireHumanReview { min_review_ms >= 3_000 }`.
    pub fn decide(
        &mut self,
        action_class: UiActionClass,
        predicted_risk: f64,
        shift: VisualShiftSignal,
    ) -> MondrianGateDecision {
        let sev = self.apply_visual_shift(action_class, shift);
        let st = &self.classes[action_class.index()];
        let eff_n = st.buffer.effective_sample_size();

        if action_class.is_destructive() {
            let review_ms = self.config.destructive_review_ms.max(DESTRUCTIVE_REVIEW_GATE_MS);
            return MondrianGateDecision {
                action_class,
                verdict: ConformalGateVerdict::RequireHumanReview { min_review_ms: review_ms },
                allow_fast_path: false, review_gate_ms: review_ms, threshold: f64::INFINITY,
                effective_alpha: 0.0, fast_expert_weight: st.w_fast, slow_expert_weight: st.w_slow,
                shift_severity: sev, effective_sample_size: eff_n,
            };
        }

        let agg_alpha = st.w_fast * st.alpha_fast + st.w_slow * st.alpha_slow;
        let shift_factor = (1.0 - 0.65 * sev - 0.35 * (f64::from(st.shift_cooldown) / 18.0)).max(0.0);
        let effective_alpha = if agg_alpha <= 0.0 { agg_alpha } else { agg_alpha * shift_factor };
        let threshold = if effective_alpha <= 0.0 {
            f64::INFINITY
        } else {
            st.buffer.weighted_quantile(1.0 - effective_alpha)
        };
        let allow_fast_path = threshold.is_finite()
            && predicted_risk.is_finite()
            && predicted_risk <= threshold
            && sev < 0.75;
        let verdict = if allow_fast_path { ConformalGateVerdict::FastPath } else { ConformalGateVerdict::SlowVerify };

        MondrianGateDecision {
            action_class, verdict, allow_fast_path, review_gate_ms: 0, threshold, effective_alpha,
            fast_expert_weight: st.w_fast, slow_expert_weight: st.w_slow,
            shift_severity: sev, effective_sample_size: eff_n,
        }
    }

    /// Observe realized nonconformity score and update the class's buffer, fast/slow ACI experts,
    /// and Fixed-Share weights. Returns `true` iff `realized_score <= decision.threshold`.
    pub fn observe(
        &mut self,
        action_class: UiActionClass,
        realized_score: f64,
        decision: &MondrianGateDecision,
        shift: VisualShiftSignal,
    ) -> bool {
        let covered = realized_score.is_finite() && realized_score <= decision.threshold;
        self.total_steps += 1;
        if covered { self.total_covered += 1; }
        if action_class.is_destructive() && decision.allow_fast_path {
            self.destructive_fast_path_leaks += 1;
        }

        let st = &mut self.classes[action_class.index()];
        st.total_steps += 1;
        if covered { st.covered_steps += 1; }
        if decision.allow_fast_path { st.fast_path_steps += 1; }
        if matches!(decision.verdict, ConformalGateVerdict::RequireHumanReview { .. }) {
            st.review_gate_steps += 1;
        }
        if action_class.is_destructive() {
            st.buffer.push(realized_score, self.config.recency_decay);
            return covered;
        }

        let alpha_ctrl = self.config.alpha * 0.92;
        let q_fast = if st.alpha_fast <= 0.0 { f64::INFINITY } else { st.buffer.weighted_quantile(1.0 - st.alpha_fast) };
        let q_slow = if st.alpha_slow <= 0.0 { f64::INFINITY } else { st.buffer.weighted_quantile(1.0 - st.alpha_slow) };

        // Zaffran et al. (2022) pinball-loss Hedge + Fixed-Share expert mixing.
        let scale = st.buffer.scale_proxy();
        let cap = 2.5 * scale;
        let l_fast = pinball_loss(self.config.alpha, realized_score, q_fast, cap) / scale;
        let l_slow = pinball_loss(self.config.alpha, realized_score, q_slow, cap) / scale;
        let min_l = l_fast.min(l_slow);
        let raw_fast = st.w_fast * (-self.config.hedge_lr * (l_fast - min_l)).exp();
        let raw_slow = st.w_slow * (-self.config.hedge_lr * (l_slow - min_l)).exp();
        let denom = (raw_fast + raw_slow).max(1e-15);
        let share = self.config.fixed_share_rate;
        st.w_fast = (1.0 - share) * (raw_fast / denom) + 0.5 * share;
        st.w_slow = (1.0 - share) * (raw_slow / denom) + 0.5 * share;

        // Gibbs & Candès (2021) parallel fast/slow ACI updates.
        let err_agg: f64 = if covered { 0.0 } else { 1.0 };
        let err_fast: f64 = (if realized_score > q_fast { 1.0_f64 } else { 0.0_f64 }).max(err_agg);
        let err_slow: f64 = if realized_score > q_slow { 1.0 } else { 0.0 };
        let alpha_max = (3.0 * self.config.alpha).min(0.45);
        st.alpha_fast = (st.alpha_fast + self.config.gamma_fast * (alpha_ctrl - err_fast))
            .clamp(-self.config.gamma_fast * 1.25, alpha_max);
        st.alpha_slow = (st.alpha_slow + self.config.gamma_slow * (alpha_ctrl - err_slow))
            .clamp(-self.config.gamma_slow * 2.0, alpha_max);

        let sev = shift.severity(self.config.dirty_ratio_threshold);
        st.buffer.push(realized_score, self.config.recency_decay * (1.0 - 0.15 * sev));
        st.shift_cooldown = st.shift_cooldown.saturating_sub(1);
        covered
    }

    #[inline]
    pub fn step(
        &mut self,
        action_class: UiActionClass,
        predicted_risk: f64,
        realized_score: f64,
        shift: VisualShiftSignal,
    ) -> (MondrianGateDecision, bool) {
        let decision = self.decide(action_class, predicted_risk, shift);
        let covered = self.observe(action_class, realized_score, &decision, shift);
        (decision, covered)
    }

    pub fn class_stats(&self, action_class: UiActionClass) -> MondrianClassStats {
        let st = &self.classes[action_class.index()];
        let denom = st.total_steps.max(1) as f64;
        MondrianClassStats {
            action_class, total_steps: st.total_steps, covered_steps: st.covered_steps,
            fast_path_steps: st.fast_path_steps, review_gate_steps: st.review_gate_steps,
            empirical_coverage: st.covered_steps as f64 / denom,
            fast_path_rate: st.fast_path_steps as f64 / denom,
            alpha_fast: st.alpha_fast, alpha_slow: st.alpha_slow,
            fast_expert_weight: st.w_fast, slow_expert_weight: st.w_slow,
            effective_sample_size: st.buffer.effective_sample_size(),
        }
    }

    pub fn all_class_stats(&self) -> [MondrianClassStats; UiActionClass::COUNT] {
        UiActionClass::all().map(|c| self.class_stats(c))
    }

    #[inline]
    pub fn overall_coverage(&self) -> f64 {
        if self.total_steps == 0 { 1.0 } else { self.total_covered as f64 / self.total_steps as f64 }
    }

    #[inline] pub fn destructive_fast_path_leaks(&self) -> u64 { self.destructive_fast_path_leaks }
}

/// Static Split-Conformal baseline calibrated once offline (no online adaptation or shift coupling).
#[derive(Debug, Clone)]
pub struct StaticSplitConformalGate { alpha: f64, threshold: f64 }

impl StaticSplitConformalGate {
    pub fn fit(calibration_scores: &[f64], alpha: f64) -> Self {
        let mut sorted: Vec<f64> = calibration_scores.iter().copied().filter(|v| v.is_finite()).collect();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let threshold = if sorted.is_empty() {
            f64::INFINITY
        } else {
            let k = (((sorted.len() as f64 + 1.0) * (1.0 - alpha)).ceil() as usize).saturating_sub(1);
            sorted.get(k).copied().unwrap_or(f64::INFINITY)
        };
        Self { alpha, threshold }
    }
    #[inline] pub fn alpha(&self) -> f64 { self.alpha }
    #[inline] pub fn threshold(&self) -> f64 { self.threshold }
    #[inline] pub fn is_covered(&self, score: f64) -> bool { score.is_finite() && score <= self.threshold }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn new(seed: u64) -> Self { Self(seed.max(1)) }
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn next_f64(&mut self) -> f64 { ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) }
        fn next_unit_normal(&mut self) -> f64 {
            let u1 = self.next_f64().clamp(1e-12, 1.0 - 1e-12);
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * self.next_f64()).cos()
        }
    }

    fn sample_class(u: f64) -> UiActionClass {
        if u < 0.30 { UiActionClass::Click }
        else if u < 0.50 { UiActionClass::Type }
        else if u < 0.66 { UiActionClass::Scroll }
        else if u < 0.78 { UiActionClass::Navigate }
        else if u < 0.87 { UiActionClass::Shortcut }
        else if u < 0.95 { UiActionClass::Submit }
        else { UiActionClass::Destructive }
    }

    fn sample_frame(rng: &mut Rng, app: usize, f: usize, cls: UiActionClass) -> (f64, f64, VisualShiftSignal) {
        const APP_BASE: [f64; 10] = [0.24, 0.42, 0.56, 0.20, 0.64, 0.38, 0.72, 0.28, 0.54, 0.46];
        const APP_SPREAD: [f64; 10] = [0.08, 0.16, 0.22, 0.07, 0.25, 0.14, 0.28, 0.10, 0.21, 0.17];
        const CLASS_MULT: [f64; UiActionClass::COUNT] = [1.0, 0.85, 0.70, 1.35, 0.90, 1.45, 1.65];

        let app_switched = app > 0 && f == 0;
        let modal = f > 0 && (f % 450 < 12);
        let shift = VisualShiftSignal {
            dirty_ratio: if app_switched { 0.92 } else if modal { 0.55 + 0.30 * rng.next_f64() } else { 0.03 + 0.08 * rng.next_f64() },
            app_switched,
            noop_streak: if modal && f % 450 < 3 { (f % 450 + 1) as u32 } else { 0 },
        };
        let drift = 1.0 + 0.20 * ((f as f64) / 2_000.0 * std::f64::consts::PI).sin();
        let shock = if app_switched || modal { 1.45 } else { 1.0 };
        let cm = CLASS_MULT[cls.index()];
        let (mean, sigma) = (APP_BASE[app] * cm * drift * shock, APP_SPREAD[app] * cm * shock);
        let tail = if rng.next_f64() < 0.025 { 2.2 } else { 1.0 };
        let realized = (mean + sigma * rng.next_unit_normal().abs() * 0.75 * tail).max(0.01);
        let predicted = (mean * 0.85 + 0.15 * sigma * rng.next_f64()).max(0.01);
        (predicted, realized, shift)
    }

    #[test]
    fn mondrian_aci_destructive_hard_safety_invariant_never_bypasses() {
        let mut bad = MondrianAciConfig::for_alpha(0.05);
        bad.destructive_review_ms = 2_999;
        assert!(MondrianAciGate::new(bad).is_err());

        let mut gate = MondrianAciGate::new(MondrianAciConfig::for_alpha(0.05)).unwrap();
        for _ in 0..1_000 {
            let (dec, cov) = gate.step(UiActionClass::Destructive, 0.0, 0.0, VisualShiftSignal::none());
            assert!(!dec.allow_fast_path && cov && dec.review_gate_ms >= DESTRUCTIVE_REVIEW_GATE_MS);
            assert_eq!(dec.verdict, ConformalGateVerdict::RequireHumanReview { min_review_ms: DESTRUCTIVE_REVIEW_GATE_MS });
        }
        let st = gate.class_stats(UiActionClass::Destructive);
        assert_eq!((gate.destructive_fast_path_leaks(), st.fast_path_steps, st.review_gate_steps), (0, 0, 1_000));
    }

    #[test]
    fn mondrian_aci_visual_shift_couples_fast_slow_experts_and_recency() {
        let mut gate = MondrianAciGate::new(MondrianAciConfig::for_alpha(0.05)).unwrap();
        for i in 0..150 {
            gate.step(UiActionClass::Click, 0.08, 0.08 + 0.04 * ((i % 7) as f64 / 6.0), VisualShiftSignal::none());
        }
        let pre = gate.class_stats(UiActionClass::Click);
        let q_pre = gate.decide(UiActionClass::Click, 0.08, VisualShiftSignal::none()).threshold;
        assert!(q_pre.is_finite() && q_pre < 0.25);

        let dec = gate.decide(UiActionClass::Click, 0.50, VisualShiftSignal { dirty_ratio: 0.94, app_switched: true, noop_streak: 0 });
        assert!(dec.fast_expert_weight >= 0.85 && !dec.allow_fast_path);
        assert!(dec.effective_sample_size < pre.effective_sample_size * 0.25);
    }

    #[test]
    fn mondrian_aci_20k_10app_nonstationary_shift_benchmark() {
        const TOTAL: usize = 20_000;
        println!("\n=== Online Mondrian Multi-Scale AgACI + Visual-Shift (20,000 Frames, 10 Apps) ===");
        println!("{:<7} | {:>10} | {:>10} | {:>11} | {:>11} | {:>9} | {:>10} | {:>11} | {:>10}",
            "Alpha", "StaticCov", "AgACICov", "StaticCold", "AgACICold", "ColdGain", "FastPath%", "DestrLeaks", "Latency");
        println!("{}", "-".repeat(109));

        for &(alpha, min_cov, min_fast) in &[(0.05_f64, 0.95_f64, 0.50_f64), (0.01_f64, 0.99_f64, 0.45_f64)] {
            let mut rng = Rng::new(0x5EED_2026_0000 ^ alpha.to_bits());
            let calib: Vec<f64> = (0..500)
                .map(|f| { let c = sample_class(rng.next_f64()); sample_frame(&mut rng, 0, f, c).1 })
                .collect();
            let static_gate = StaticSplitConformalGate::fit(&calib, alpha);
            let mut agaci = MondrianAciGate::new(MondrianAciConfig::for_alpha(alpha)).unwrap();

            let mut stream = Vec::with_capacity(TOTAL);
            for app in 0..10 {
                for f in 0..2_000 {
                    let cls = sample_class(rng.next_f64());
                    let (pred, real, shift) = sample_frame(&mut rng, app, f, cls);
                    stream.push((cls, pred, real, shift, app > 0 && f < 50));
                }
            }

            let (mut s_cov, mut s_cold, mut a_cold, mut cold_n) = (0u64, 0u64, 0u64, 0u64);
            let (mut nd_n, mut nd_fast, mut destr_n) = (0u64, 0u64, 0u64);
            let t0 = Instant::now();
            for &(cls, pred, real, shift, is_cold) in &stream {
                let sc = static_gate.is_covered(real);
                if sc { s_cov += 1; }
                let (dec, ac) = agaci.step(cls, pred, real, shift);
                if cls.is_destructive() {
                    destr_n += 1;
                    assert!(!dec.allow_fast_path && dec.review_gate_ms >= DESTRUCTIVE_REVIEW_GATE_MS);
                } else {
                    nd_n += 1;
                    if dec.allow_fast_path { nd_fast += 1; }
                }
                if is_cold {
                    cold_n += 1;
                    if sc { s_cold += 1; }
                    if ac { a_cold += 1; }
                }
            }
            let us_step = t0.elapsed().as_secs_f64() * 1e6 / (TOTAL as f64);
            let (sc_r, ac_r) = (s_cov as f64 / TOTAL as f64, agaci.overall_coverage());
            let (scold_r, acold_r) = (s_cold as f64 / cold_n as f64, a_cold as f64 / cold_n as f64);
            let cold_gain = (acold_r - scold_r) * 100.0;
            let fast_r = nd_fast as f64 / nd_n as f64;
            let leaks = agaci.destructive_fast_path_leaks();

            println!("{:<7.2} | {:>9.2}% | {:>9.2}% | {:>10.2}% | {:>10.2}% | {:>+8.2}pp | {:>9.2}% | {:>4} / {:<4} | {:>7.2} us",
                alpha, sc_r * 100.0, ac_r * 100.0, scold_r * 100.0, acold_r * 100.0, cold_gain, fast_r * 100.0, leaks, destr_n, us_step);

            assert!(
                ac_r >= min_cov && cold_gain >= 15.0 && leaks == 0 && destr_n >= 500
                    && fast_r >= min_fast && us_step < 30.0,
                "alpha={alpha}: cov={ac_r:.4} cold_gain={cold_gain:.2}pp fast={fast_r:.4} leaks={leaks} us={us_step:.2}"
            );
            if (alpha - 0.05).abs() < 1e-9 {
                println!("\n--- Per-Action-Class Mondrian Breakdown (alpha = 0.05) ---");
                println!("{:<13} | {:>6} | {:>9} | {:>9} | {:>8} | {:>8} | {:>7}",
                    "ActionClass", "Steps", "Coverage", "FastPath", "a_fast", "a_slow", "w_fast");
                println!("{}", "-".repeat(76));
                for cs in agaci.all_class_stats() {
                    println!("{:<13} | {:>6} | {:>8.2}% | {:>8.2}% | {:>8.4} | {:>8.4} | {:>7.3}",
                        cs.action_class.as_str(), cs.total_steps, cs.empirical_coverage * 100.0,
                        cs.fast_path_rate * 100.0, cs.alpha_fast, cs.alpha_slow, cs.fast_expert_weight);
                }
                println!();
            }
        }
    }
}
