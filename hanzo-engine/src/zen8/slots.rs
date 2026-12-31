//! Pure-Rust Zen 8 recurrent slot memory.
//!
//! Projects output logits back onto the input embedding table without extra parameters, matches
//! row RMS to the embedding table scale, attaches slots to prompt embeddings (`Suffix`, `Prefix`,
//! or `Fixed`), supports causal slot swaps, and checkpoints recurrent `DeltaProduct` state at
//! prompt end so suffix continuation reuses the prompt prefix without re-prefill.
//!
//! # Projection and RMS Matching
//! Given logits `l in R^{B x V}` and input embedding table `E in R^{V x d}` with detached mean
//! row RMS:
//! ```text
//! rho = mean_{v=1..V} sqrt(max(mean_d(E[v]^2), 1e-12))
//! ```
//! Sparse top-`k` projection (`hard_argmax = false`, differentiable, with `k_eff = min(top_k, V)`)
//! or detached argmax (`k = 1`):
//! ```text
//! p      = softmax(top_k(l) / tau)
//! z_bar  = sum_{j in top_k} p_j * E[j]
//! z      = z_bar * (rho / max(RMS(z_bar), eps))
//! ```
//!
//! # Opt-In Default
//! `SlotConfig::default().enabled == false`: existing Zen 7 and Zen 8 checkpoints behave
//! identically unless explicitly opted in.

use std::ops::Range;

use hanzo_ml::{DType, Device, Result, Tensor, D};
use serde::{Deserialize, Serialize};

use crate::kv_cache::RecurrentStateSnapshot;

use super::{DeltaProductSnapshot, DeltaProductState, Zen8SessionRuntime};

/// Maximum number of memory slots `M` permitted by [`SlotConfig`].
pub const MAX_SLOTS: usize = 32;

/// Minimum floor for per-row mean square when computing [`embed_rms`].
const EMBED_RMS_FLOOR: f64 = 1e-12;

#[inline]
#[allow(clippy::cast_precision_loss)]
fn usize_to_f64(n: usize) -> f64 {
    n as f64
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn f64_to_f32(x: f64) -> f32 {
    x as f32
}

#[inline]
fn usize_to_u32(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(|_| hanzo_ml::Error::Msg(format!("index {n} exceeds u32::MAX")))
}

/// Slot placement mode for second-phase sequence assembly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlotMode {
    /// `[x_1..x_T, z_1..z_M]` (`[B, T + M, d]`): preserves the prompt KV cache and recurrent
    /// state across `x_1..x_T` verbatim so continuation avoids re-prefill.
    #[default]
    Suffix,
    /// `[BOS, z_1..z_M, x_2..x_T]` (`[B, T + M, d]`): inserts memory slots immediately after BOS.
    Prefix,
    /// `[BOS, z^(s-1), x_2..x_T]` (`[B, T + 1, d]`): overwrites a single fixed slot position,
    /// keeping sequence length constant `O(1)` across arbitrarily many steps.
    Fixed,
}

/// Configuration for Zen 8 recurrent slot memory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SlotConfig {
    /// Opt-in switch (`false` by default — zero impact on existing models).
    pub enabled: bool,
    /// Slot placement mode (`Suffix` by default for long-context KV reuse).
    pub mode: SlotMode,
    /// Number of phase-1 slots `M` (`1..=32`, default `4`).
    pub num_slots: usize,
    /// Number of phase-1 passes `K1` (default `1`, validated `>= 1`).
    pub phase1_passes: usize,
    /// Number of phase-2 passes `K2` (default `1`, validated `>= 1`).
    pub phase2_passes: usize,
    /// Sparse vocabulary top-`k` truncation width (default `128`, validated `>= 1`;
    /// clamped safely to `min(top_k, V)` when `top_k > V`).
    pub top_k: usize,
    /// Softmax temperature `tau` (default `1.0`, validated `> 0.0` and finite).
    pub temperature: f32,
    /// `false`: differentiable sparse top-`k` convex blend;
    /// `true`: fast `k = 1` detached argmax lookup.
    pub hard_argmax: bool,
    /// Floor `eps` in RMS scale matching `rho / max(RMS(z_bar), eps)` (default `1e-6`).
    pub rms_eps: f32,
    /// Optional early-halt threshold on phase-1 slot Shannon entropy (nats).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adaptive_halt_entropy: Option<f32>,
}

impl Default for SlotConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            mode: SlotMode::Suffix,
            num_slots: 4,
            phase1_passes: 1,
            phase2_passes: 1,
            top_k: 128,
            temperature: 1.0,
            hard_argmax: false,
            rms_eps: 1e-6,
            adaptive_halt_entropy: None,
        }
    }
}

impl SlotConfig {
    /// Validate all numerical and structural invariants (fail-closed).
    pub fn validate(&self) -> Result<()> {
        if self.num_slots == 0 || self.num_slots > MAX_SLOTS {
            hanzo_ml::bail!(
                "SlotConfig: num_slots ({}) must be in 1..={MAX_SLOTS}",
                self.num_slots
            );
        }
        if self.phase1_passes == 0 {
            hanzo_ml::bail!("SlotConfig: phase1_passes must be >= 1");
        }
        if self.phase2_passes == 0 {
            hanzo_ml::bail!("SlotConfig: phase2_passes must be >= 1");
        }
        if self.top_k == 0 {
            hanzo_ml::bail!("SlotConfig: top_k must be >= 1");
        }
        if !self.temperature.is_finite() || self.temperature <= 0.0 {
            hanzo_ml::bail!(
                "SlotConfig: temperature ({}) must be finite and > 0.0",
                self.temperature
            );
        }
        if !self.rms_eps.is_finite() || self.rms_eps <= 0.0 {
            hanzo_ml::bail!(
                "SlotConfig: rms_eps ({}) must be finite and > 0.0",
                self.rms_eps
            );
        }
        if let Some(th) = self.adaptive_halt_entropy {
            if !th.is_finite() || th < 0.0 {
                hanzo_ml::bail!(
                    "SlotConfig: adaptive_halt_entropy ({th}) must be finite and >= 0.0"
                );
            }
        }
        Ok(())
    }

    /// Validate all invariants and check `phase1_passes + phase2_passes <= max_passes`
    /// with overflow-checked arithmetic.
    pub fn validate_with_max_passes(&self, max_passes: usize) -> Result<()> {
        self.validate()?;
        let total = self.phase1_passes.checked_add(self.phase2_passes).ok_or_else(|| {
            hanzo_ml::Error::Msg(format!(
                "SlotConfig: phase1_passes ({}) + phase2_passes ({}) overflows usize",
                self.phase1_passes, self.phase2_passes
            ))
        })?;
        if total > max_passes {
            hanzo_ml::bail!(
                "SlotConfig: phase1_passes ({}) + phase2_passes ({}) = {total} exceeds max_passes ({max_passes})",
                self.phase1_passes,
                self.phase2_passes
            );
        }
        Ok(())
    }

    /// Total pass count `K1 + K2` (overflow-checked).
    #[inline]
    pub fn total_passes(&self) -> Option<usize> {
        self.phase1_passes.checked_add(self.phase2_passes)
    }

    /// Returns `true` when `adaptive_halt_entropy` is set and every batch item in `slot` has
    /// Shannon entropy at or below the threshold.
    pub fn should_halt_phase1(&self, slot: &Slot) -> bool {
        let Some(th) = self.adaptive_halt_entropy else {
            return false;
        };
        !slot.entropy.is_empty() && slot.entropy.iter().all(|&h| h.is_finite() && h <= th)
    }

    /// Per-batch early-halt mask against `adaptive_halt_entropy`.
    pub fn should_halt_batch(&self, slot: &Slot) -> Vec<bool> {
        match self.adaptive_halt_entropy {
            None => vec![false; slot.entropy.len()],
            Some(th) => slot
                .entropy
                .iter()
                .map(|&h| h.is_finite() && h <= th)
                .collect(),
        }
    }
}

/// Projected memory slot and distribution statistics returned by [`project_slot`].
#[derive(Debug, Clone)]
pub struct Slot {
    /// RMS-matched projected slot embeddings `[B, d]`.
    pub tensor: Tensor,
    /// Deterministic argmax vocabulary token id per batch row (`len == B`).
    pub top1_token: Vec<u32>,
    /// Top-1 softmax probability mass per batch row (`len == B`).
    ///
    /// In soft top-`k` mode, computed over the truncated `min(top_k, V)` softmax; in `hard_argmax`
    /// mode, computed over the full-vocabulary softmax so confidence and early-halt thresholds
    /// remain informative.
    pub top1_prob: Vec<f32>,
    /// Shannon entropy `H(p) = -sum_i p_i ln(p_i)` in nats per batch row (`len == B`).
    pub entropy: Vec<f32>,
    /// Effective vocabulary support `exp(H(p))` per batch row (`len == B`).
    pub effective_support: Vec<f32>,
}

/// Compute the detached mean row RMS `rho` of embedding table `e_in` (`[V, d]`):
/// ```text
/// rho = mean_V(sqrt(max(mean_d(row^2), 1e-12)))
/// ```
///
/// Fails closed if `e_in` is not non-empty 2D or contains any `NaN`/`Inf`.
pub fn embed_rms(e_in: &Tensor) -> Result<f32> {
    let dims = e_in.dims();
    if dims.len() != 2 || dims[0] == 0 || dims[1] == 0 {
        hanzo_ml::bail!("embed_rms: expected non-empty 2D e_in [V, d], got {dims:?}");
    }
    let vocab = dims[0];
    let e_det = e_in.detach().to_dtype(DType::F32)?;
    let row_ms = e_det
        .sqr()?
        .mean(D::Minus1)?
        .to_device(&Device::Cpu)?
        .to_vec1::<f32>()?;

    let mut sum_rms = 0.0f64;
    for (row_idx, &ms) in row_ms.iter().enumerate() {
        if !ms.is_finite() || ms < 0.0 {
            hanzo_ml::bail!(
                "embed_rms: non-finite or invalid row mean-square ({ms}) at row {row_idx}"
            );
        }
        sum_rms += f64::from(ms).max(EMBED_RMS_FLOOR).sqrt();
    }
    let rho = f64_to_f32(sum_rms / usize_to_f64(vocab));
    if !rho.is_finite() || rho <= 0.0 {
        hanzo_ml::bail!("embed_rms: computed invalid mean row RMS ({rho})");
    }
    Ok(rho)
}

/// Verify that a tensor contains exclusively finite values (inspects detached CPU `F32` copy).
fn assert_all_finite(t: &Tensor, label: &str) -> Result<()> {
    let vals = t
        .detach()
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    for (idx, &v) in vals.iter().enumerate() {
        if !v.is_finite() {
            hanzo_ml::bail!("{label}: non-finite value ({v}) at flat index {idx}");
        }
    }
    Ok(())
}

/// Exact row-RMS scale matching: `z = z_bar * (rho / max(RMS(z_bar), rms_eps))`.
/// Preserves autograd connectivity through `z_bar`.
fn match_row_rms(z_bar: &Tensor, rho: f32, rms_eps: f32) -> Result<Tensor> {
    let dev = z_bar.device();
    let mean_sq = z_bar.sqr()?.mean_keepdim(D::Minus1)?; // [B, 1]
    // For rms_eps > 0, max(sqrt(mean_sq), rms_eps) == sqrt(max(mean_sq, rms_eps^2)).
    // Clamping before sqrt keeps gradients finite when z_bar == 0 while staying exact.
    let eps_sq_f64 = (f64::from(rms_eps) * f64::from(rms_eps)).max(f64::from(f32::MIN_POSITIVE));
    let eps_sq = Tensor::new(f64_to_f32(eps_sq_f64), dev)?.broadcast_as(mean_sq.shape())?;
    let eps_t = Tensor::new(rms_eps, dev)?.broadcast_as(mean_sq.shape())?;
    let denom = mean_sq.maximum(&eps_sq)?.sqrt()?.maximum(&eps_t)?;
    let rho_t = Tensor::new(rho, dev)?;
    let scale = rho_t.broadcast_div(&denom)?;
    z_bar.broadcast_mul(&scale)
}

/// Project logits `[B, V]` onto `e_in` `[V, d]` with exact row-RMS scale matching to `rho`.
///
/// - When `cfg.hard_argmax == true`: selects `argmax` per batch row (`k = 1`, detached) and maps
///   directly onto `e_in[argmax]` before RMS scale matching.
/// - When `cfg.hard_argmax == false`: clamps `k_eff = cfg.top_k.min(V)`, gathers sparse top-`k_eff`
///   logits differentiably, blends `e_in[idx]` by `softmax(vals / tau)`, and matches row RMS.
///
/// Fails closed on `NaN`/`Inf` logits or selected embeddings, `temperature <= 0`/non-finite,
/// `rms_eps <= 0`/non-finite, non-positive/non-finite `rho`, or shape mismatches.
pub fn project_slot(
    logits: &Tensor,
    e_in: &Tensor,
    rho: f32,
    cfg: &SlotConfig,
) -> Result<Slot> {
    cfg.validate()?;
    if !rho.is_finite() || rho <= 0.0 {
        hanzo_ml::bail!("project_slot: rho ({rho}) must be finite and > 0.0");
    }

    let l_dims = logits.dims();
    if l_dims.len() != 2 || l_dims[0] == 0 || l_dims[1] == 0 {
        hanzo_ml::bail!("project_slot: expected non-empty 2D logits [B, V], got {l_dims:?}");
    }
    let (batch, vocab) = (l_dims[0], l_dims[1]);

    let e_dims = e_in.dims();
    if e_dims.len() != 2 || e_dims[0] == 0 || e_dims[1] == 0 {
        hanzo_ml::bail!("project_slot: expected non-empty 2D e_in [V, d], got {e_dims:?}");
    }
    let (e_vocab, hidden) = (e_dims[0], e_dims[1]);
    if vocab != e_vocab {
        hanzo_ml::bail!("project_slot: logits vocab ({vocab}) != e_in vocab ({e_vocab})");
    }

    let target_dev = logits.device();
    let out_dtype = e_in.dtype();
    let logits_cpu = logits
        .detach()
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .to_vec2::<f32>()?;

    let inv_tau = 1.0f64 / f64::from(cfg.temperature);
    let mut top1_token = Vec::with_capacity(batch);
    let mut top1_prob = Vec::with_capacity(batch);
    let mut entropy = Vec::with_capacity(batch);
    let mut effective_support = Vec::with_capacity(batch);

    if cfg.hard_argmax {
        for (b, row) in logits_cpu.iter().enumerate() {
            let mut best_idx = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &v) in row.iter().enumerate() {
                if !v.is_finite() {
                    hanzo_ml::bail!(
                        "project_slot: non-finite logit ({v}) at batch {b}, vocab {i}"
                    );
                }
                if v > best_val {
                    best_val = v;
                    best_idx = i;
                }
            }
            let mut sum_exp = 0.0f64;
            let mut weighted_x = 0.0f64;
            for &v in row {
                let x = (f64::from(v) - f64::from(best_val)) * inv_tau;
                let e = x.exp();
                sum_exp += e;
                if e > 0.0 {
                    weighted_x += e * x;
                }
            }
            if !sum_exp.is_finite() || sum_exp <= 0.0 {
                hanzo_ml::bail!(
                    "project_slot: softmax normalization failed at batch {b} (sum_exp={sum_exp})"
                );
            }
            let p1 = (1.0 / sum_exp).clamp(0.0, 1.0);
            let h = (sum_exp.ln() - weighted_x / sum_exp).max(0.0);
            let eff = h.exp();

            top1_token.push(usize_to_u32(best_idx)?);
            top1_prob.push(f64_to_f32(p1));
            entropy.push(f64_to_f32(h));
            effective_support.push(f64_to_f32(eff));
        }

        let idx_t = Tensor::from_vec(top1_token.clone(), (batch,), e_in.device())?;
        let z_bar = e_in
            .detach()
            .index_select(&idx_t, 0)?
            .to_dtype(DType::F32)?
            .to_device(target_dev)?;
        assert_all_finite(&z_bar, "project_slot(hard_argmax selected e_in)")?;

        let tensor = match_row_rms(&z_bar, rho, cfg.rms_eps)?
            .detach()
            .to_dtype(out_dtype)?;
        assert_all_finite(&tensor, "project_slot(hard_argmax slot)")?;

        return Ok(Slot {
            tensor,
            top1_token,
            top1_prob,
            entropy,
            effective_support,
        });
    }

    // Sparse top-k differentiable convex blend over e_in[idx], clamping k to min(top_k, V).
    let k_eff = cfg.top_k.min(vocab);
    let mut all_idx: Vec<u32> = Vec::with_capacity(batch * k_eff);

    for (b, row) in logits_cpu.iter().enumerate() {
        let mut pairs: Vec<(usize, f32)> = Vec::with_capacity(vocab);
        for (i, &v) in row.iter().enumerate() {
            if !v.is_finite() {
                hanzo_ml::bail!("project_slot: non-finite logit ({v}) at batch {b}, vocab {i}");
            }
            // Canonicalize -0.0 to +0.0 for deterministic total_cmp tie-breaking.
            let norm_v = if v == 0.0 { 0.0 } else { v };
            pairs.push((i, norm_v));
        }
        if k_eff < vocab {
            pairs.select_nth_unstable_by(k_eff - 1, |a, b| {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            });
            pairs.truncate(k_eff);
        }
        // Deterministic descending-value, ascending-index order guarantees pairs[0] is top-1.
        pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let (best_idx, max_v) = pairs[0];
        let mut sum_exp = 0.0f64;
        let mut weighted_x = 0.0f64;
        for &(idx, v) in &pairs {
            all_idx.push(usize_to_u32(idx)?);
            let x = (f64::from(v) - f64::from(max_v)) * inv_tau;
            let e = x.exp();
            sum_exp += e;
            if e > 0.0 {
                weighted_x += e * x;
            }
        }
        if !sum_exp.is_finite() || sum_exp <= 0.0 {
            hanzo_ml::bail!(
                "project_slot: top-k softmax normalization failed at batch {b} (sum_exp={sum_exp})"
            );
        }
        let p1 = (1.0 / sum_exp).clamp(0.0, 1.0);
        let h = (sum_exp.ln() - weighted_x / sum_exp).max(0.0);
        let eff = h.exp();

        top1_token.push(usize_to_u32(best_idx)?);
        top1_prob.push(f64_to_f32(p1));
        entropy.push(f64_to_f32(h));
        effective_support.push(f64_to_f32(eff));
    }

    let top_idx = Tensor::from_vec(all_idx.clone(), (batch, k_eff), target_dev)?;
    let top_logits = logits.to_dtype(DType::F32)?.gather(&top_idx, 1)?; // [B, k_eff]
    let row_max = top_logits.max_keepdim(1)?.detach();
    let scaled = (top_logits.broadcast_sub(&row_max)? / f64::from(cfg.temperature))?;
    let weights = hanzo_nn::ops::softmax_last_dim(&scaled)?; // [B, k_eff]

    let flat_idx = Tensor::from_vec(all_idx, (batch * k_eff,), e_in.device())?;
    let gathered_e = e_in
        .index_select(&flat_idx, 0)?
        .to_dtype(DType::F32)?
        .to_device(target_dev)?
        .reshape((batch, k_eff, hidden))?;
    assert_all_finite(&gathered_e, "project_slot(soft gathered e_in)")?;

    let z_bar = gathered_e
        .broadcast_mul(&weights.unsqueeze(2)?)?
        .sum(1)?; // [B, d]
    assert_all_finite(&z_bar, "project_slot(soft z_bar)")?;

    let tensor = match_row_rms(&z_bar, rho, cfg.rms_eps)?.to_dtype(out_dtype)?;
    assert_all_finite(&tensor, "project_slot(soft slot)")?;

    Ok(Slot {
        tensor,
        top1_token,
        top1_prob,
        entropy,
        effective_support,
    })
}

/// Structural layout metadata for an assembled second-phase slot sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotLayout {
    pub mode: SlotMode,
    /// Prompt sequence length `T` (`>= 1`).
    pub prompt_len: usize,
    /// Active slot count in the assembled sequence (`M` for Prefix/Suffix, `1` for Fixed).
    pub active_slots: usize,
    /// Total sequence length (`T + active_slots`).
    pub total_seq_len: usize,
    /// Token position range occupied by slots in the assembled sequence.
    pub slot_range: Range<usize>,
    /// Leading prompt positions whose phase-1 KV cache remains valid without re-prefill.
    /// Equals `prompt_len` (`T`) in `Suffix` mode and `1` (BOS only) in `Prefix`/`Fixed`.
    pub kv_prefix_len: usize,
}

impl SlotLayout {
    /// Compute the exact sequence layout for `prompt_len` (`T`), `num_slots` (`M`), and `mode`.
    pub fn new(prompt_len: usize, num_slots: usize, mode: SlotMode) -> Result<Self> {
        if prompt_len == 0 {
            hanzo_ml::bail!("SlotLayout: prompt_len must be >= 1");
        }
        if num_slots == 0 {
            hanzo_ml::bail!("SlotLayout: num_slots must be >= 1");
        }
        let active_slots = match mode {
            SlotMode::Suffix | SlotMode::Prefix => num_slots,
            SlotMode::Fixed => 1,
        };
        let total_seq_len = prompt_len.checked_add(active_slots).ok_or_else(|| {
            hanzo_ml::Error::Msg(format!(
                "SlotLayout: prompt_len ({prompt_len}) + active_slots ({active_slots}) overflows usize"
            ))
        })?;
        let (slot_range, kv_prefix_len) = match mode {
            SlotMode::Suffix => (prompt_len..total_seq_len, prompt_len),
            SlotMode::Prefix => (1..(1 + active_slots), 1),
            SlotMode::Fixed => (1..2, 1),
        };
        Ok(Self {
            mode,
            prompt_len,
            active_slots,
            total_seq_len,
            slot_range,
            kv_prefix_len,
        })
    }

    /// Whether the entire phase-1 prompt KV and recurrent prefix (`0..T`) can be reused verbatim.
    #[inline]
    pub const fn can_reuse_full_prompt_kv(&self) -> bool {
        matches!(self.mode, SlotMode::Suffix)
    }

    /// Extract the active slot slice `[B, active_slots, d]` from an assembled sequence tensor.
    pub fn extract_slots(&self, assembled: &Tensor) -> Result<Tensor> {
        let dims = assembled.dims();
        if dims.len() != 3 || dims[1] != self.total_seq_len {
            hanzo_ml::bail!(
                "SlotLayout::extract_slots: expected [B, {}, d], got {dims:?}",
                self.total_seq_len
            );
        }
        assembled.narrow(1, self.slot_range.start, self.active_slots)
    }

    /// Replace the active slot slice of an assembled sequence `[B, total_seq_len, d]` with
    /// validated detached `donor_slots` (`[B, active_slots, d]`) for causal swap tests.
    pub fn replace_slots(&self, assembled: &Tensor, donor_slots: &Tensor) -> Result<Tensor> {
        let a_dims = assembled.dims();
        if a_dims.len() != 3 || a_dims[1] != self.total_seq_len {
            hanzo_ml::bail!(
                "SlotLayout::replace_slots: expected assembled [B, {}, d], got {a_dims:?}",
                self.total_seq_len
            );
        }
        let clean_donor = swap_slots(donor_slots)?;
        let d_dims = clean_donor.dims();
        if d_dims[0] != a_dims[0] || d_dims[1] != self.active_slots || d_dims[2] != a_dims[2] {
            hanzo_ml::bail!(
                "SlotLayout::replace_slots: donor shape {:?} != expected [{}, {}, {}]",
                d_dims,
                a_dims[0],
                self.active_slots,
                a_dims[2]
            );
        }
        if assembled.dtype() != clean_donor.dtype() {
            hanzo_ml::bail!(
                "SlotLayout::replace_slots: dtype mismatch ({:?} vs {:?})",
                assembled.dtype(),
                clean_donor.dtype()
            );
        }
        if !assembled.device().same_device(clean_donor.device()) {
            hanzo_ml::bail!("SlotLayout::replace_slots: device mismatch");
        }

        let mut parts: Vec<Tensor> = Vec::with_capacity(3);
        if self.slot_range.start > 0 {
            parts.push(assembled.narrow(1, 0, self.slot_range.start)?);
        }
        parts.push(clean_donor);
        if self.slot_range.end < self.total_seq_len {
            parts.push(assembled.narrow(
                1,
                self.slot_range.end,
                self.total_seq_len - self.slot_range.end,
            )?);
        }
        let refs: Vec<&Tensor> = parts.iter().collect();
        Tensor::cat(&refs, 1)
    }

    /// Build a [`ReusePlan`] from this layout (requires [`SlotMode::Suffix`]).
    pub fn reuse_plan(&self) -> Result<ReusePlan> {
        if self.mode != SlotMode::Suffix {
            hanzo_ml::bail!(
                "SlotLayout::reuse_plan requires SlotMode::Suffix, got {:?}",
                self.mode
            );
        }
        ReusePlan::new(self.prompt_len, self.active_slots)
    }
}

/// Attach projected slots (`[B, M, d]`) to `prompt_embeds` (`[B, T, d]`):
/// - [`SlotMode::Prefix`]: `[BOS, z_1..z_M, x_2..x_T]` (`[B, T + M, d]`)
/// - [`SlotMode::Suffix`]: `[x_1..x_T, z_1..z_M]` (`[B, T + M, d]`)
/// - [`SlotMode::Fixed`]: `[BOS, z^(s-1), x_2..x_T]` (`[B, T + 1, d]`, using the latest slot
///   `slots[:, M - 1 : M, :]` to maintain constant `O(1)` sequence length)
pub fn attach_slots(
    prompt_embeds: &Tensor,
    slots: &Tensor,
    mode: SlotMode,
) -> Result<Tensor> {
    let p_dims = prompt_embeds.dims();
    if p_dims.len() != 3 || p_dims[0] == 0 || p_dims[1] == 0 || p_dims[2] == 0 {
        hanzo_ml::bail!(
            "attach_slots: expected non-empty 3D prompt_embeds [B, T, d], got {p_dims:?}"
        );
    }
    let s_dims = slots.dims();
    if s_dims.len() != 3 || s_dims[0] == 0 || s_dims[1] == 0 || s_dims[2] == 0 {
        hanzo_ml::bail!("attach_slots: expected non-empty 3D slots [B, M, d], got {s_dims:?}");
    }
    let (batch, prompt_len, hidden) = (p_dims[0], p_dims[1], p_dims[2]);
    let (s_batch, num_slots, s_hidden) = (s_dims[0], s_dims[1], s_dims[2]);
    if batch != s_batch || hidden != s_hidden {
        hanzo_ml::bail!(
            "attach_slots: shape mismatch prompt_embeds [{batch}, {prompt_len}, {hidden}] vs slots [{s_batch}, {num_slots}, {s_hidden}]"
        );
    }
    if prompt_embeds.dtype() != slots.dtype() {
        hanzo_ml::bail!(
            "attach_slots: dtype mismatch ({:?} vs {:?})",
            prompt_embeds.dtype(),
            slots.dtype()
        );
    }
    if !prompt_embeds.device().same_device(slots.device()) {
        hanzo_ml::bail!("attach_slots: device mismatch between prompt_embeds and slots");
    }

    match mode {
        SlotMode::Suffix => Tensor::cat(&[prompt_embeds, slots], 1),
        SlotMode::Prefix => {
            let bos = prompt_embeds.narrow(1, 0, 1)?;
            if prompt_len == 1 {
                Tensor::cat(&[&bos, slots], 1)
            } else {
                let rest = prompt_embeds.narrow(1, 1, prompt_len - 1)?;
                Tensor::cat(&[&bos, slots, &rest], 1)
            }
        }
        SlotMode::Fixed => {
            let latest_slot = if num_slots == 1 {
                slots.clone()
            } else {
                slots.narrow(1, num_slots - 1, 1)?
            };
            let bos = prompt_embeds.narrow(1, 0, 1)?;
            if prompt_len == 1 {
                Tensor::cat(&[&bos, &latest_slot], 1)
            } else {
                let rest = prompt_embeds.narrow(1, 1, prompt_len - 1)?;
                Tensor::cat(&[&bos, &latest_slot, &rest], 1)
            }
        }
    }
}

/// Overwrite the single fixed slot at position `1` of an assembled [`SlotMode::Fixed`] sequence
/// `[BOS, z^(s-1), x_2..x_T]` (`[B, T + 1, d]`) with `new_slot` (`[B, d]` or `[B, 1, d]`),
/// keeping sequence length strictly constant at `T + 1`.
pub fn overwrite_slot(assembled: &Tensor, new_slot: &Tensor) -> Result<Tensor> {
    let a_dims = assembled.dims();
    if a_dims.len() != 3 || a_dims[0] == 0 || a_dims[1] < 2 || a_dims[2] == 0 {
        hanzo_ml::bail!("overwrite_slot: expected [B, T+1, d] with T+1 >= 2, got {a_dims:?}");
    }
    let (batch, total_len, hidden) = (a_dims[0], a_dims[1], a_dims[2]);
    let slot_3d = match new_slot.dims() {
        [b, d] if *b == batch && *d == hidden => new_slot.unsqueeze(1)?,
        [b, 1, d] if *b == batch && *d == hidden => new_slot.clone(),
        other => {
            hanzo_ml::bail!(
                "overwrite_slot: expected new_slot [{batch}, {hidden}] or [{batch}, 1, {hidden}], got {other:?}"
            );
        }
    };
    if assembled.dtype() != slot_3d.dtype() {
        hanzo_ml::bail!(
            "overwrite_slot: dtype mismatch ({:?} vs {:?})",
            assembled.dtype(),
            slot_3d.dtype()
        );
    }
    if !assembled.device().same_device(slot_3d.device()) {
        hanzo_ml::bail!("overwrite_slot: device mismatch");
    }

    let bos = assembled.narrow(1, 0, 1)?;
    if total_len == 2 {
        Tensor::cat(&[&bos, &slot_3d], 1)
    } else {
        let rest = assembled.narrow(1, 2, total_len - 2)?;
        Tensor::cat(&[&bos, &slot_3d, &rest], 1)
    }
}

/// Validate and detach `donor_slots` (`[B, M, d]`) for counterfactual causal slot swaps
/// without leaking gradients back into the donor trajectory.
pub fn swap_slots(donor_slots: &Tensor) -> Result<Tensor> {
    let dims = donor_slots.dims();
    if dims.len() != 3 || dims[0] == 0 || dims[1] == 0 || dims[2] == 0 {
        hanzo_ml::bail!("swap_slots: expected non-empty 3D donor_slots [B, M, d], got {dims:?}");
    }
    assert_all_finite(donor_slots, "swap_slots(donor_slots)")?;
    donor_slots.detach().contiguous()
}

/// Validate and detach `donor_slots` via [`swap_slots`] and attach them to `target_prompt_embeds`.
pub fn swap_into_sequence(
    target_prompt_embeds: &Tensor,
    donor_slots: &Tensor,
    mode: SlotMode,
) -> Result<Tensor> {
    let clean_donor = swap_slots(donor_slots)?;
    attach_slots(target_prompt_embeds, &clean_donor, mode)
}

/// Permute slots across the batch axis (`[B, M, d]`) according to `permutation` (detached).
pub fn permute_slots(slots: &Tensor, permutation: &[usize]) -> Result<Tensor> {
    let clean = swap_slots(slots)?;
    let batch = clean.dim(0)?;
    if permutation.len() != batch {
        hanzo_ml::bail!(
            "permute_slots: permutation len ({}) != batch size ({batch})",
            permutation.len()
        );
    }
    let mut idx_u32 = Vec::with_capacity(batch);
    for (pos, &src) in permutation.iter().enumerate() {
        if src >= batch {
            hanzo_ml::bail!(
                "permute_slots: permutation[{pos}] = {src} out of bounds for batch size {batch}"
            );
        }
        idx_u32.push(usize_to_u32(src)?);
    }
    let idx_t = Tensor::from_vec(idx_u32, (batch,), clean.device())?;
    clean.index_select(&idx_t, 0)
}

/// Suffix KV cache and Zen 8 `DeltaProduct` state reuse plan for [`SlotMode::Suffix`]
/// (`[x_1..x_T, z_1..z_M]`).
///
/// Captures per-layer [`RecurrentStateSnapshot`] and `f64` [`DeltaProductSnapshot`] checkpoints
/// at prompt end `seqlen_offset == T` so phase 2 resumes directly from token `T` and only runs
/// transitions over the `M` appended slots `z_1..z_M`.
#[derive(Debug, Clone)]
pub struct ReusePlan {
    /// Exact phase-1 KV prefix length `T` reused verbatim without re-prefill.
    pub kv_prefix_len: usize,
    /// Number of phase-1 slots `M` appended after token `T`.
    pub num_slots: usize,
    /// Total phase-2 sequence length `T + M`.
    pub total_seq_len: usize,
    /// Position range `T..T+M` of the newly appended slots requiring incremental compute.
    pub slot_positions: Range<usize>,
    /// Per-layer [`RecurrentStateSnapshot`]s checkpointed at prompt end `seqlen_offset == T`.
    pub recurrent_snapshots: Vec<RecurrentStateSnapshot>,
    /// Per-layer bit-exact `f64` [`DeltaProductSnapshot`]s checkpointed at prompt end `T`
    /// for `0.0`-drift restoration into [`DeltaProductState`] / [`Zen8SessionRuntime`].
    pub state_snapshots: Vec<DeltaProductSnapshot>,
}

impl ReusePlan {
    /// Construct a [`ReusePlan`] without recurrent state checkpoints (attention-only KV reuse).
    pub fn new(prompt_len: usize, num_slots: usize) -> Result<Self> {
        if prompt_len == 0 {
            hanzo_ml::bail!("ReusePlan: prompt_len must be >= 1");
        }
        if num_slots == 0 {
            hanzo_ml::bail!("ReusePlan: num_slots must be >= 1");
        }
        let total_seq_len = prompt_len.checked_add(num_slots).ok_or_else(|| {
            hanzo_ml::Error::Msg(format!(
                "ReusePlan: prompt_len ({prompt_len}) + num_slots ({num_slots}) overflows usize"
            ))
        })?;
        Ok(Self {
            kv_prefix_len: prompt_len,
            num_slots,
            total_seq_len,
            slot_positions: prompt_len..total_seq_len,
            recurrent_snapshots: Vec::new(),
            state_snapshots: Vec::new(),
        })
    }

    /// Capture both [`DeltaProductSnapshot`] and [`RecurrentStateSnapshot`] checkpoints across
    /// `layers` at prompt end `seqlen_offset == prompt_len`.
    ///
    /// Fails closed if any layer's `seqlen_offset()` does not equal `prompt_len`.
    pub fn capture_layers(
        prompt_len: usize,
        num_slots: usize,
        layers: &[DeltaProductState],
        device: &Device,
    ) -> Result<Self> {
        let mut plan = Self::new(prompt_len, num_slots)?;
        plan.state_snapshots.reserve(layers.len());
        plan.recurrent_snapshots.reserve(layers.len());
        for (layer_idx, layer) in layers.iter().enumerate() {
            if layer.seqlen_offset() != prompt_len {
                hanzo_ml::bail!(
                    "ReusePlan::capture_layers: layer {layer_idx} seqlen_offset ({}) != prompt_len ({prompt_len})",
                    layer.seqlen_offset()
                );
            }
            let dp_snap = layer.snapshot();
            let rec_snap = dp_snap.to_recurrent_state_snapshot(None, device)?;
            plan.state_snapshots.push(dp_snap);
            plan.recurrent_snapshots.push(rec_snap);
        }
        Ok(plan)
    }

    /// Capture prompt-end `T` checkpoints directly from a [`Zen8SessionRuntime`].
    pub fn capture_session(
        prompt_len: usize,
        num_slots: usize,
        session: &Zen8SessionRuntime,
        device: &Device,
    ) -> Result<Self> {
        Self::capture_layers(prompt_len, num_slots, &session.deltaproduct_layers, device)
    }

    /// Attach suffix slots `[x_1..x_T, z_1..z_M]` together with a verified [`ReusePlan`]
    /// snapshotting `layers` at prompt end `T`.
    pub fn attach_with_plan(
        prompt_embeds: &Tensor,
        slots: &Tensor,
        layers: &[DeltaProductState],
        device: &Device,
    ) -> Result<(Tensor, Self)> {
        let assembled = attach_slots(prompt_embeds, slots, SlotMode::Suffix)?;
        let prompt_len = prompt_embeds.dim(1)?;
        let num_slots = slots.dim(1)?;
        let plan = Self::capture_layers(prompt_len, num_slots, layers, device)?;
        Ok((assembled, plan))
    }

    /// Verify that all stored snapshots align strictly with `self.kv_prefix_len`.
    pub fn verify(&self) -> Result<()> {
        for (i, snap) in self.recurrent_snapshots.iter().enumerate() {
            if snap.seqlen_offset != self.kv_prefix_len {
                hanzo_ml::bail!(
                    "ReusePlan: recurrent_snapshots[{i}].seqlen_offset ({}) != kv_prefix_len ({})",
                    snap.seqlen_offset,
                    self.kv_prefix_len
                );
            }
        }
        for (i, snap) in self.state_snapshots.iter().enumerate() {
            if snap.seqlen_offset != self.kv_prefix_len {
                hanzo_ml::bail!(
                    "ReusePlan: state_snapshots[{i}].seqlen_offset ({}) != kv_prefix_len ({})",
                    snap.seqlen_offset,
                    self.kv_prefix_len
                );
            }
        }
        Ok(())
    }

    /// Restore `layers` back to the prompt-end `T` checkpoint so phase 2 processes only
    /// `z_1..z_M` without re-running `x_1..x_T`.
    ///
    /// Uses bit-exact `f64` [`DeltaProductSnapshot`] when present (`0.0` drift); otherwise
    /// reconstructs from [`RecurrentStateSnapshot`].
    pub fn restore_layers(&self, layers: &mut [DeltaProductState]) -> Result<()> {
        self.verify()?;
        if !self.state_snapshots.is_empty() {
            if layers.len() != self.state_snapshots.len() {
                hanzo_ml::bail!(
                    "ReusePlan::restore_layers: layer count mismatch ({} vs {})",
                    layers.len(),
                    self.state_snapshots.len()
                );
            }
            for (layer, snap) in layers.iter_mut().zip(self.state_snapshots.iter()) {
                layer.restore(snap)?;
            }
            return Ok(());
        }
        if !self.recurrent_snapshots.is_empty() {
            if layers.len() != self.recurrent_snapshots.len() {
                hanzo_ml::bail!(
                    "ReusePlan::restore_layers: layer count mismatch ({} vs {})",
                    layers.len(),
                    self.recurrent_snapshots.len()
                );
            }
            for (layer, rec_snap) in layers.iter_mut().zip(self.recurrent_snapshots.iter()) {
                let dp_snap = DeltaProductSnapshot::from_recurrent_state_snapshot(
                    rec_snap,
                    layer.config().clone(),
                )?;
                layer.restore(&dp_snap)?;
            }
            return Ok(());
        }
        if !layers.is_empty() {
            hanzo_ml::bail!(
                "ReusePlan::restore_layers: plan contains no snapshots for {} layers",
                layers.len()
            );
        }
        Ok(())
    }

    /// Restore a [`Zen8SessionRuntime`]'s `DeltaProduct` layers back to prompt end `T`.
    pub fn restore_session(&self, session: &mut Zen8SessionRuntime) -> Result<()> {
        self.restore_layers(&mut session.deltaproduct_layers)
    }

    /// Prompt tokens saved from re-prefill by suffix reuse.
    #[inline]
    pub const fn prefill_tokens_saved(&self) -> usize {
        self.kv_prefix_len
    }

    /// Incremental slot tokens processed during phase 2.
    #[inline]
    pub const fn incremental_len(&self) -> usize {
        self.num_slots
    }
}

#[cfg(test)]
mod tests {
    use hanzo_ml::Var;

    use crate::zen8::{DeltaProductConfig, DeltaProductWrite, Zen8RuntimeConfig};

    use super::*;

    fn row_rms_vec(t: &Tensor) -> Result<Vec<f32>> {
        let rows = t.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        Ok(rows
            .into_iter()
            .map(|r| {
                let ms = r.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>()
                    / usize_to_f64(r.len());
                f64_to_f32(ms.sqrt())
            })
            .collect())
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
        let va = a.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let vb = b.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(va.len(), vb.len());
        Ok(va
            .iter()
            .zip(vb.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max))
    }

    fn deterministic_embed_table(vocab: usize, hidden: usize) -> Result<Tensor> {
        let mut data = Vec::with_capacity(vocab * hidden);
        for v in 0..vocab {
            let scale = 0.25 + 0.08 * ((v % 17) as f32);
            for d in 0..hidden {
                let angle = ((v * 13 + d * 7 + 1) as f32) * 0.23;
                data.push(scale * angle.sin() + 0.05 * ((v + d) as f32 * 0.11).cos());
            }
        }
        Tensor::from_vec(data, (vocab, hidden), &Device::Cpu)
    }

    #[test]
    fn slot_config_defaults_serde_and_validation() -> Result<()> {
        let def = SlotConfig::default();
        assert!(!def.enabled);
        assert_eq!(def.mode, SlotMode::Suffix);
        assert_eq!(def.num_slots, 4);
        assert_eq!(def.phase1_passes, 1);
        assert_eq!(def.phase2_passes, 1);
        assert_eq!(def.top_k, 128);
        assert!((def.temperature - 1.0).abs() < 1e-7);
        assert!(!def.hard_argmax);
        assert!((def.rms_eps - 1e-6).abs() < 1e-12);
        assert!(def.adaptive_halt_entropy.is_none());
        assert_eq!(def.total_passes(), Some(2));
        def.validate()?;
        def.validate_with_max_passes(9)?;

        // Serde roundtrip with empty JSON object fills defaults cleanly
        let from_empty: SlotConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(from_empty, def);
        let serialized = serde_json::to_string(&def).unwrap();
        let roundtrip: SlotConfig = serde_json::from_str(&serialized).unwrap();
        assert_eq!(roundtrip, def);

        // Snake-case mode serde check
        for (json_mode, expected) in [
            ("\"suffix\"", SlotMode::Suffix),
            ("\"prefix\"", SlotMode::Prefix),
            ("\"fixed\"", SlotMode::Fixed),
        ] {
            let parsed: SlotMode = serde_json::from_str(json_mode).unwrap();
            assert_eq!(parsed, expected);
        }

        // Fail-closed boundary validation
        for bad in [
            SlotConfig {
                num_slots: 0,
                ..def.clone()
            },
            SlotConfig {
                num_slots: MAX_SLOTS + 1,
                ..def.clone()
            },
            SlotConfig {
                phase1_passes: 0,
                ..def.clone()
            },
            SlotConfig {
                phase2_passes: 0,
                ..def.clone()
            },
            SlotConfig {
                top_k: 0,
                ..def.clone()
            },
            SlotConfig {
                temperature: 0.0,
                ..def.clone()
            },
            SlotConfig {
                temperature: -0.0,
                ..def.clone()
            },
            SlotConfig {
                temperature: -0.5,
                ..def.clone()
            },
            SlotConfig {
                temperature: f32::NAN,
                ..def.clone()
            },
            SlotConfig {
                temperature: f32::INFINITY,
                ..def.clone()
            },
            SlotConfig {
                temperature: f32::NEG_INFINITY,
                ..def.clone()
            },
            SlotConfig {
                rms_eps: 0.0,
                ..def.clone()
            },
            SlotConfig {
                rms_eps: -1e-6,
                ..def.clone()
            },
            SlotConfig {
                rms_eps: f32::NAN,
                ..def.clone()
            },
            SlotConfig {
                rms_eps: f32::INFINITY,
                ..def.clone()
            },
            SlotConfig {
                adaptive_halt_entropy: Some(-0.01),
                ..def.clone()
            },
            SlotConfig {
                adaptive_halt_entropy: Some(f32::NAN),
                ..def.clone()
            },
            SlotConfig {
                adaptive_halt_entropy: Some(f32::INFINITY),
                ..def.clone()
            },
        ] {
            assert!(bad.validate().is_err(), "expected invalid config: {bad:?}");
        }

        // Max passes ceiling and usize overflow protection
        let over_max = SlotConfig {
            phase1_passes: 5,
            phase2_passes: 5,
            ..def.clone()
        };
        assert!(over_max.validate_with_max_passes(9).is_err());
        let overflow = SlotConfig {
            phase1_passes: usize::MAX,
            phase2_passes: 1,
            ..def
        };
        assert!(overflow.validate_with_max_passes(9).is_err());
        assert_eq!(overflow.total_passes(), None);
        Ok(())
    }

    #[test]
    fn embed_rms_exact_and_fail_closed() -> Result<()> {
        // Row 0: [2, 0, 0, 0] -> mean_sq = 1.0 -> rms = 1.0
        // Row 1: [0, 4, 0, 0] -> mean_sq = 4.0 -> rms = 2.0
        // Row 2: [0, 0, 0, 0] -> clamped to 1e-12 -> rms = 1e-6
        let e_in = Tensor::from_vec(
            vec![
                2.0f32, 0.0, 0.0, 0.0, //
                0.0, 4.0, 0.0, 0.0, //
                0.0, 0.0, 0.0, 0.0, //
            ],
            (3, 4),
            &Device::Cpu,
        )?;
        let rho = embed_rms(&e_in)?;
        let expected = (1.0 + 2.0 + 1e-6) / 3.0;
        assert!((rho - expected as f32).abs() < 1e-6, "rho={rho}");

        // Fail closed on NaN, +Inf, -Inf, wrong rank
        for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let e_bad = Tensor::from_vec(vec![1.0f32, bad_val, 0.0, 0.0], (2, 2), &Device::Cpu)?;
            assert!(embed_rms(&e_bad).is_err());
        }
        let e_1d = Tensor::from_vec(vec![1.0f32, 2.0], (2,), &Device::Cpu)?;
        assert!(embed_rms(&e_1d).is_err());
        let e_3d = Tensor::zeros((1, 2, 2), DType::F32, &Device::Cpu)?;
        assert!(embed_rms(&e_3d).is_err());
        Ok(())
    }

    #[test]
    fn project_slot_soft_topk_k1_k4_k128_and_k_gt_v_clamping() -> Result<()> {
        let vocab = 160usize;
        let hidden = 16usize;
        let e_in = deterministic_embed_table(vocab, hidden)?;
        let rho = embed_rms(&e_in)?;

        let logits_vec: Vec<f32> = (0..(2 * vocab))
            .map(|i| (((i * 19 + 3) % 97) as f32) * 0.07 - 3.0)
            .collect();
        let logits = Tensor::from_vec(logits_vec, (2, vocab), &Device::Cpu)?;

        for k in [1usize, 4, 128] {
            let cfg = SlotConfig {
                enabled: true,
                top_k: k,
                temperature: 1.0,
                hard_argmax: false,
                ..Default::default()
            };
            let proj = project_slot(&logits, &e_in, rho, &cfg)?;
            assert_eq!(proj.tensor.dims(), &[2, hidden]);
            assert_eq!(proj.top1_token.len(), 2);
            for (b, r) in row_rms_vec(&proj.tensor)?.iter().enumerate() {
                assert!(
                    (*r - rho).abs() < 1e-5,
                    "k={k} batch={b}: RMS {r} != rho {rho}"
                );
            }
            if k == 1 {
                for b in 0..2 {
                    assert!((proj.top1_prob[b] - 1.0).abs() < 1e-6);
                    assert!(proj.entropy[b].abs() < 1e-6);
                    assert!((proj.effective_support[b] - 1.0).abs() < 1e-5);
                }
            } else {
                for b in 0..2 {
                    assert!(
                        proj.effective_support[b] >= 1.0
                            && proj.effective_support[b] <= (k as f32) + 1e-3
                    );
                }
            }
        }

        // k > V clamping: top_k = 128 on small V = 16 matches top_k = 16 cleanly without panic
        let small_v = 16usize;
        let small_e = deterministic_embed_table(small_v, 8)?;
        let small_rho = embed_rms(&small_e)?;
        let small_logits = Tensor::from_vec(
            (0..(3 * small_v))
                .map(|i| ((i as f32) * 0.31).sin() * 2.5)
                .collect(),
            (3, small_v),
            &Device::Cpu,
        )?;
        let cfg_exact_v = SlotConfig {
            enabled: true,
            top_k: small_v,
            temperature: 1.0,
            ..Default::default()
        };
        let cfg_k_gt_v = SlotConfig {
            enabled: true,
            top_k: 128,
            temperature: 1.0,
            ..Default::default()
        };
        let p_exact = project_slot(&small_logits, &small_e, small_rho, &cfg_exact_v)?;
        let p_clamped = project_slot(&small_logits, &small_e, small_rho, &cfg_k_gt_v)?;
        assert!(max_abs_diff(&p_exact.tensor, &p_clamped.tensor)? < 1e-6);
        assert_eq!(p_exact.top1_token, p_clamped.top1_token);
        for b in 0..3 {
            assert!((p_exact.top1_prob[b] - p_clamped.top1_prob[b]).abs() < 1e-6);
            assert!((p_exact.entropy[b] - p_clamped.entropy[b]).abs() < 1e-6);
            assert!((p_exact.effective_support[b] - p_clamped.effective_support[b]).abs() < 1e-5);
        }
        Ok(())
    }

    #[test]
    fn project_slot_temperature_extremes_and_hard_argmax_matches_k1_soft() -> Result<()> {
        let e_in = deterministic_embed_table(16, 8)?;
        let rho = embed_rms(&e_in)?;
        let logits_var = Var::from_tensor(&Tensor::from_vec(
            vec![
                // Batch 0: clear winner at token 5
                -1.0f32, 0.2, 0.5, -0.3, 1.1, 3.4, 0.8, -0.9, 0.1, 0.0, -0.5, 0.7, 1.4, -0.2, 0.3,
                0.6,
                // Batch 1: clear winner at token 11
                0.1, -0.4, 0.9, 0.2, -0.7, 0.5, 0.0, 1.2, -0.2, 0.8, 0.3, 2.9, -0.6, 0.4, 0.7,
                -0.1,
            ],
            (2, 16),
            &Device::Cpu,
        )?)?;

        // Temperature sweep: tau = 0.05 (sharp) < tau = 1.0 < tau = 10.0 (flat)
        let mut entropies = Vec::new();
        let mut supports = Vec::new();
        for tau in [0.05f32, 1.0, 10.0] {
            let cfg = SlotConfig {
                enabled: true,
                top_k: 16,
                temperature: tau,
                hard_argmax: false,
                ..Default::default()
            };
            let proj = project_slot(logits_var.as_tensor(), &e_in, rho, &cfg)?;
            assert_eq!(proj.top1_token, vec![5, 11]);
            for r in row_rms_vec(&proj.tensor)? {
                assert!((r - rho).abs() < 1e-5);
            }
            entropies.push(proj.entropy);
            supports.push(proj.effective_support);
        }
        for b in 0..2 {
            assert!(
                entropies[0][b] < entropies[1][b] && entropies[1][b] < entropies[2][b],
                "entropy not monotonic in tau for batch {b}: {entropies:?}"
            );
            assert!(
                supports[0][b] < supports[1][b] && supports[1][b] < supports[2][b],
                "effective_support not monotonic in tau for batch {b}: {supports:?}"
            );
        }

        // Detached hard_argmax must match k=1 soft limit within 1e-5
        let soft_k1 = project_slot(
            logits_var.as_tensor(),
            &e_in,
            rho,
            &SlotConfig {
                enabled: true,
                top_k: 1,
                temperature: 1.0,
                hard_argmax: false,
                ..Default::default()
            },
        )?;
        let hard = project_slot(
            logits_var.as_tensor(),
            &e_in,
            rho,
            &SlotConfig {
                enabled: true,
                top_k: 128,
                temperature: 1.0,
                hard_argmax: true,
                ..Default::default()
            },
        )?;
        assert_eq!(soft_k1.top1_token, hard.top1_token);
        let diff = max_abs_diff(&soft_k1.tensor, &hard.tensor)?;
        assert!(
            diff < 1e-5,
            "hard_argmax slot diverged from k=1 soft limit by {diff}"
        );

        // Hard argmax is strictly detached (no gradient flows to logits_var)
        let hard_grads = hard.tensor.sum_all()?.backward()?;
        assert!(
            hard_grads.get(logits_var.as_tensor()).is_none(),
            "hard_argmax slot must be detached"
        );

        // Soft k=4 propagates finite non-zero gradients to logits_var
        let soft_k4 = project_slot(
            logits_var.as_tensor(),
            &e_in,
            rho,
            &SlotConfig {
                enabled: true,
                top_k: 4,
                temperature: 1.0,
                hard_argmax: false,
                ..Default::default()
            },
        )?;
        let target = Tensor::from_vec(
            (0..16).map(|i| ((i as f32) * 0.43).cos()).collect(),
            (2, 8),
            &Device::Cpu,
        )?;
        let soft_grads = (soft_k4.tensor * target)?.sum_all()?.backward()?;
        let l_grad = soft_grads
            .get(logits_var.as_tensor())
            .expect("soft top-k must propagate gradients to logits");
        let grad_vals = l_grad.flatten_all()?.to_vec1::<f32>()?;
        assert!(grad_vals.iter().all(|g| g.is_finite()));
        assert!(grad_vals.iter().any(|g| g.abs() > 1e-6));
        Ok(())
    }

    #[test]
    fn project_slot_zero_and_near_zero_rms_guard_and_fail_closed() -> Result<()> {
        let e_in = Tensor::from_vec(
            vec![
                0.0f32, 0.0, 0.0, 0.0, // exact zero
                1e-8, -1e-8, 1e-8, -1e-8, // rms = 1e-8 < 1e-6
                2.0, -2.0, 2.0, -2.0, // rms = 2.0
            ],
            (3, 4),
            &Device::Cpu,
        )?;
        let rho = embed_rms(&e_in)?;
        let cfg = SlotConfig {
            enabled: true,
            top_k: 1,
            temperature: 1.0,
            rms_eps: 1e-6,
            hard_argmax: false,
            ..Default::default()
        };

        // Exact zero vector: finite 0.0, no NaN / Inf
        let pick_zero = Tensor::from_vec(vec![10.0f32, 0.0, 0.0], (1, 3), &Device::Cpu)?;
        let p_zero = project_slot(&pick_zero, &e_in, rho, &cfg)?;
        let z0 = p_zero.tensor.flatten_all()?.to_vec1::<f32>()?;
        assert!(z0.iter().all(|&v| v.is_finite() && v == 0.0));

        // Near-zero vector (RMS = 1e-8 < rms_eps = 1e-6): denominator clamped by rms_eps
        let pick_tiny = Tensor::from_vec(vec![0.0f32, 10.0, 0.0], (1, 3), &Device::Cpu)?;
        let p_tiny = project_slot(&pick_tiny, &e_in, rho, &cfg)?;
        let z1 = p_tiny.tensor.flatten_all()?.to_vec1::<f32>()?;
        let expected_mag = 1e-8 * rho / 1e-6;
        assert!(z1.iter().all(|&v| v.is_finite()));
        assert!((z1[0] - expected_mag).abs() < 1e-5);
        assert!((z1[1] + expected_mag).abs() < 1e-5);

        // Hard argmax also guards zero & near-zero cleanly
        let hard_cfg = SlotConfig {
            hard_argmax: true,
            ..cfg.clone()
        };
        let p_zero_hard = project_slot(&pick_zero, &e_in, rho, &hard_cfg)?;
        assert!(p_zero_hard
            .tensor
            .flatten_all()?
            .to_vec1::<f32>()?
            .iter()
            .all(|&v| v.is_finite() && v == 0.0));

        // Fail-closed on non-finite logits (NaN, +Inf, -Inf), invalid tau, bad e_in, bad rho
        for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let bad_logits = Tensor::from_vec(vec![0.1f32, bad_val, 0.3], (1, 3), &Device::Cpu)?;
            assert!(project_slot(&bad_logits, &e_in, rho, &cfg).is_err());
            assert!(project_slot(&bad_logits, &e_in, rho, &hard_cfg).is_err());
        }
        let good_logits = Tensor::from_vec(vec![0.1f32, 0.2, 0.3], (1, 3), &Device::Cpu)?;
        for bad_tau in [0.0f32, -0.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let bad_cfg = SlotConfig {
                temperature: bad_tau,
                ..cfg.clone()
            };
            assert!(project_slot(&good_logits, &e_in, rho, &bad_cfg).is_err());
        }
        let bad_e = Tensor::from_vec(
            vec![
                1.0f32,
                f32::NAN,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
            ],
            (3, 4),
            &Device::Cpu,
        )?;
        assert!(project_slot(&pick_zero, &bad_e, rho, &cfg).is_err());
        assert!(project_slot(&pick_zero, &bad_e, rho, &hard_cfg).is_err());
        assert!(project_slot(
            &good_logits,
            &bad_e,
            rho,
            &SlotConfig {
                top_k: 3,
                ..cfg.clone()
            }
        )
        .is_err());
        assert!(project_slot(&good_logits, &e_in, 0.0, &cfg).is_err());
        assert!(project_slot(&good_logits, &e_in, -1.0, &cfg).is_err());
        assert!(project_slot(&good_logits, &e_in, f32::NAN, &cfg).is_err());
        let wrong_v_logits = Tensor::zeros((1, 4), DType::F32, &Device::Cpu)?;
        assert!(project_slot(&wrong_v_logits, &e_in, rho, &cfg).is_err());
        Ok(())
    }

    #[test]
    fn row_rms_matching_across_batches_hidden_dims_and_scale_invariance() -> Result<()> {
        let vocab = 24usize;
        for &batch in &[1usize, 4] {
            for &hidden in &[4usize, 16, 64] {
                let e_in = deterministic_embed_table(vocab, hidden)?;
                let rho = embed_rms(&e_in)?;
                let logits = Tensor::from_vec(
                    (0..(batch * vocab))
                        .map(|i| (((i * 11 + hidden) % 41) as f32) * 0.12 - 2.0)
                        .collect(),
                    (batch, vocab),
                    &Device::Cpu,
                )?;
                for hard_argmax in [false, true] {
                    let cfg = SlotConfig {
                        enabled: true,
                        top_k: 8,
                        temperature: 0.8,
                        hard_argmax,
                        ..Default::default()
                    };
                    let proj = project_slot(&logits, &e_in, rho, &cfg)?;
                    assert_eq!(proj.tensor.dims(), &[batch, hidden]);
                    for (b, r) in row_rms_vec(&proj.tensor)?.iter().enumerate() {
                        assert!(
                            (*r - rho).abs() < 1e-5,
                            "B={batch} d={hidden} hard={hard_argmax} b={b}: RMS {r} != rho {rho}"
                        );
                    }
                }
            }
        }

        // Global embedding scale invariance:
        // Scaling E -> c * E scales rho -> c * rho, and unit slot (slot / rho) is invariant.
        let base_e = deterministic_embed_table(16, 16)?;
        let base_rho = embed_rms(&base_e)?;
        let logits = Tensor::from_vec(
            (0..64).map(|i| ((i as f32) * 0.27).sin() * 2.0).collect(),
            (4, 16),
            &Device::Cpu,
        )?;
        let cfg = SlotConfig {
            enabled: true,
            top_k: 6,
            temperature: 0.9,
            hard_argmax: false,
            rms_eps: 1e-7,
            ..Default::default()
        };
        let base_unit = (project_slot(&logits, &base_e, base_rho, &cfg)?.tensor
            / f64::from(base_rho))?;
        let base_fixed_rho = project_slot(&logits, &base_e, 1.0, &cfg)?.tensor;

        for &scale in &[0.01f64, 7.5, 100.0] {
            let scaled_e = (&base_e * scale)?;
            let scaled_rho = embed_rms(&scaled_e)?;
            assert!((f64::from(scaled_rho) - f64::from(base_rho) * scale).abs() < 1e-4 * scale);

            let proj_scaled = project_slot(&logits, &scaled_e, scaled_rho, &cfg)?;
            let unit_scaled = (proj_scaled.tensor / f64::from(scaled_rho))?;
            assert!(
                max_abs_diff(&base_unit, &unit_scaled)? < 1e-5,
                "normalized slot drifted under E scale {scale}"
            );

            let fixed_scaled = project_slot(&logits, &scaled_e, 1.0, &cfg)?.tensor;
            assert!(
                max_abs_diff(&base_fixed_rho, &fixed_scaled)? < 1e-5,
                "fixed-rho slot drifted under E scale {scale}"
            );
        }
        Ok(())
    }

    #[test]
    fn attach_slots_prefix_suffix_and_fixed_layouts() -> Result<()> {
        let prompt = Tensor::from_vec(
            vec![
                10.0f32, 10.0, 20.0, 20.0, 30.0, 30.0, // batch 0: BOS, x2, x3
                11.0, 11.0, 21.0, 21.0, 31.0, 31.0, // batch 1: BOS, x2, x3
            ],
            (2, 3, 2),
            &Device::Cpu,
        )?;
        let slots = Tensor::from_vec(
            vec![
                1.0f32, 2.0, 3.0, 4.0, // batch 0: z1, z2
                5.0, 6.0, 7.0, 8.0, // batch 1: z1, z2
            ],
            (2, 2, 2),
            &Device::Cpu,
        )?;

        // Prefix: [BOS, z1, z2, x2, x3]
        let pref = attach_slots(&prompt, &slots, SlotMode::Prefix)?;
        assert_eq!(pref.dims(), &[2, 5, 2]);
        assert_eq!(
            pref.narrow(0, 0, 1)?.squeeze(0)?.to_vec2::<f32>()?,
            vec![
                vec![10.0, 10.0],
                vec![1.0, 2.0],
                vec![3.0, 4.0],
                vec![20.0, 20.0],
                vec![30.0, 30.0],
            ]
        );
        assert_eq!(
            pref.narrow(0, 1, 1)?.squeeze(0)?.to_vec2::<f32>()?,
            vec![
                vec![11.0, 11.0],
                vec![5.0, 6.0],
                vec![7.0, 8.0],
                vec![21.0, 21.0],
                vec![31.0, 31.0],
            ]
        );
        let pref_layout = SlotLayout::new(3, 2, SlotMode::Prefix)?;
        assert!(!pref_layout.can_reuse_full_prompt_kv());
        assert_eq!(pref_layout.kv_prefix_len, 1);
        assert_eq!(pref_layout.slot_range, 1..3);
        assert!(pref_layout.reuse_plan().is_err());
        assert!(max_abs_diff(&pref_layout.extract_slots(&pref)?, &slots)? < 1e-7);

        // Suffix: [BOS, x2, x3, z1, z2]
        let suff = attach_slots(&prompt, &slots, SlotMode::Suffix)?;
        assert_eq!(suff.dims(), &[2, 5, 2]);
        assert_eq!(
            suff.narrow(0, 0, 1)?.squeeze(0)?.to_vec2::<f32>()?,
            vec![
                vec![10.0, 10.0],
                vec![20.0, 20.0],
                vec![30.0, 30.0],
                vec![1.0, 2.0],
                vec![3.0, 4.0],
            ]
        );
        let suff_layout = SlotLayout::new(3, 2, SlotMode::Suffix)?;
        assert!(suff_layout.can_reuse_full_prompt_kv());
        assert_eq!(suff_layout.kv_prefix_len, 3);
        assert_eq!(suff_layout.slot_range, 3..5);
        assert!(max_abs_diff(&suff_layout.extract_slots(&suff)?, &slots)? < 1e-7);
        let plan = suff_layout.reuse_plan()?;
        assert_eq!(plan.kv_prefix_len, 3);
        assert_eq!(plan.slot_positions, 3..5);

        // Fixed: [BOS, z_last, x2, x3] -> [2, 4, 2]
        let fixed = attach_slots(&prompt, &slots, SlotMode::Fixed)?;
        assert_eq!(fixed.dims(), &[2, 4, 2]);
        assert_eq!(
            fixed.narrow(0, 0, 1)?.squeeze(0)?.to_vec2::<f32>()?,
            vec![
                vec![10.0, 10.0],
                vec![3.0, 4.0],
                vec![20.0, 20.0],
                vec![30.0, 30.0],
            ]
        );
        let fixed_layout = SlotLayout::new(3, 2, SlotMode::Fixed)?;
        assert_eq!(fixed_layout.active_slots, 1);
        assert_eq!(fixed_layout.total_seq_len, 4);
        assert_eq!(fixed_layout.slot_range, 1..2);

        // T=1 edge case (BOS only)
        let bos_only = Tensor::from_vec(vec![10.0f32, 10.0, 11.0, 11.0], (2, 1, 2), &Device::Cpu)?;
        let pref_t1 = attach_slots(&bos_only, &slots, SlotMode::Prefix)?;
        assert_eq!(pref_t1.dims(), &[2, 3, 2]);
        let fixed_t1 = attach_slots(&bos_only, &slots, SlotMode::Fixed)?;
        assert_eq!(fixed_t1.dims(), &[2, 2, 2]);

        // Mismatched batch/hidden dims fail closed
        let wrong_b = Tensor::zeros((1, 2, 2), DType::F32, &Device::Cpu)?;
        assert!(attach_slots(&prompt, &wrong_b, SlotMode::Suffix).is_err());
        let wrong_d = Tensor::zeros((2, 2, 3), DType::F32, &Device::Cpu)?;
        assert!(attach_slots(&prompt, &wrong_d, SlotMode::Prefix).is_err());
        Ok(())
    }

    #[test]
    fn causal_slot_swap_flips_output_deterministically_with_zero_false_flips() -> Result<()> {
        let vocab = 6usize;
        let mut e_data = vec![0.0f32; vocab * vocab];
        for i in 0..vocab {
            e_data[i * vocab + i] = 1.0;
        }
        let e_in = Tensor::from_vec(e_data, (vocab, vocab), &Device::Cpu)?;
        let rho = embed_rms(&e_in)?;
        let cfg = SlotConfig {
            enabled: true,
            num_slots: 3,
            top_k: vocab,
            temperature: 0.25,
            hard_argmax: false,
            ..Default::default()
        };

        let make_slots = |ans: usize| -> Result<Tensor> {
            let mut per_slot = Vec::with_capacity(3);
            for m in 0..3 {
                let mut l = vec![-2.0f32; vocab];
                l[ans] = 6.0 + (m as f32) * 0.25;
                let t = Tensor::from_vec(l, (1, vocab), &Device::Cpu)?;
                let proj = project_slot(&t, &e_in, rho, &cfg)?;
                per_slot.push(proj.tensor.unsqueeze(1)?);
            }
            let refs: Vec<&Tensor> = per_slot.iter().collect();
            Tensor::cat(&refs, 1) // [1, 3, vocab]
        };

        let make_prompt = |bias_scale: f32| -> Result<Tensor> {
            let mut p = vec![0.0f32; 3 * vocab];
            for t in 0..3 {
                p[t * vocab] = bias_scale; // neutral token 0 only
            }
            Tensor::from_vec(p, (1, 3, vocab), &Device::Cpu)
        };

        let phase2_predict = |assembled: &Tensor| -> Result<usize> {
            let pooled = assembled.mean(1)?; // [1, vocab]
            let scores = pooled.matmul(&e_in.t()?)?.squeeze(0)?.to_vec1::<f32>()?;
            let (argmax, _) = scores
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .expect("non-empty scores");
            Ok(argmax)
        };

        let pairs = [(1usize, 2usize), (2, 3), (3, 4), (4, 1)];
        let mut control_trials = 0usize;
        let mut control_false_flips = 0usize;
        let mut swap_trials = 0usize;
        let mut swap_successes = 0usize;

        for &(ans_a, ans_b) in &pairs {
            let prompt_a = make_prompt(0.05)?;
            let prompt_b = make_prompt(0.08)?;
            let slots_a = make_slots(ans_a)?;
            let slots_b = make_slots(ans_b)?;

            for mode in [SlotMode::Suffix, SlotMode::Prefix, SlotMode::Fixed] {
                let native_a = attach_slots(&prompt_a, &slots_a, mode)?;
                let native_b = attach_slots(&prompt_b, &slots_b, mode)?;
                control_trials += 2;
                if phase2_predict(&native_a)? != ans_a {
                    control_false_flips += 1;
                }
                if phase2_predict(&native_b)? != ans_b {
                    control_false_flips += 1;
                }

                let swapped_ab = swap_into_sequence(&prompt_a, &slots_b, mode)?;
                let swapped_ba = swap_into_sequence(&prompt_b, &slots_a, mode)?;
                swap_trials += 2;
                if phase2_predict(&swapped_ab)? == ans_b {
                    swap_successes += 1;
                }
                if phase2_predict(&swapped_ba)? == ans_a {
                    swap_successes += 1;
                }

                let layout = SlotLayout::new(3, 3, mode)?;
                let donor_slice = if mode == SlotMode::Fixed {
                    slots_b.narrow(1, 2, 1)?
                } else {
                    slots_b.clone()
                };
                let replaced = layout.replace_slots(&native_a, &donor_slice)?;
                assert_eq!(phase2_predict(&replaced)?, ans_b);
            }
        }

        assert_eq!(control_trials, 24);
        assert_eq!(
            control_false_flips, 0,
            "unswapped control must have 0% false flips"
        );
        assert_eq!(
            swap_successes, swap_trials,
            "causal slot swap must flip 100% deterministically"
        );

        // swap_slots detaches donor gradients and rejects non-finite donors fail-closed
        let donor_var = Var::from_tensor(&make_slots(2)?)?;
        let detached = swap_slots(donor_var.as_tensor())?;
        let grads = detached.sum_all()?.backward()?;
        assert!(grads.get(donor_var.as_tensor()).is_none());

        let nan_donor =
            Tensor::from_vec(vec![0.0f32, f32::NAN, 0.0, 0.0], (1, 2, 2), &Device::Cpu)?;
        assert!(swap_slots(&nan_donor).is_err());

        // Batched permutation swap test
        let s1 = make_slots(1)?;
        let s2 = make_slots(2)?;
        let batched = Tensor::cat(&[&s1, &s2], 0)?;
        let permuted = permute_slots(&batched, &[1, 0])?;
        assert!(max_abs_diff(&permuted.narrow(0, 0, 1)?, &s2)? < 1e-7);
        assert!(max_abs_diff(&permuted.narrow(0, 1, 1)?, &s1)? < 1e-7);
        assert!(permute_slots(&batched, &[0, 2]).is_err());
        Ok(())
    }

    #[test]
    fn fixed_slot_100_step_o1_memory_and_rms_stability() -> Result<()> {
        let vocab = 16usize;
        let hidden = 8usize;
        let e_in = deterministic_embed_table(vocab, hidden)?;
        let rho = embed_rms(&e_in)?;

        let batch = 2usize;
        let prompt_len = 5usize;
        let prompt_data: Vec<f32> = (0..(batch * prompt_len * hidden))
            .map(|i| ((i as f32) * 0.19).cos() * 0.4)
            .collect();
        let prompt = Tensor::from_vec(prompt_data, (batch, prompt_len, hidden), &Device::Cpu)?;
        let expected_bos = prompt.narrow(1, 0, 1)?;
        let expected_tail = prompt.narrow(1, 1, prompt_len - 1)?;

        let cfg = SlotConfig {
            enabled: true,
            mode: SlotMode::Fixed,
            num_slots: 1,
            top_k: 8,
            temperature: 0.7,
            hard_argmax: false,
            rms_eps: 1e-6,
            ..Default::default()
        };

        let init_logits = Tensor::zeros((batch, vocab), DType::F32, &Device::Cpu)?;
        let init_proj = project_slot(&init_logits, &e_in, rho, &cfg)?;
        let mut assembled = attach_slots(&prompt, &init_proj.tensor.unsqueeze(1)?, SlotMode::Fixed)?;
        assert_eq!(assembled.dims(), &[batch, prompt_len + 1, hidden]);

        let mut w_data = Vec::with_capacity(hidden * vocab);
        for d in 0..hidden {
            for v in 0..vocab {
                w_data.push((((d * 11 + v * 5) as f32) * 0.29).sin() * 1.3);
            }
        }
        let lm_head = Tensor::from_vec(w_data, (hidden, vocab), &Device::Cpu)?;

        // Run 100 fixed-slot overwrite steps
        for step in 0..100usize {
            let pooled = assembled.mean(1)?; // [B, d]
            let step_bias = Tensor::new(((step as f32) * 0.13).sin() * 0.2, &Device::Cpu)?;
            let logits = pooled.matmul(&lm_head)?.broadcast_add(&step_bias)?;

            let proj = project_slot(&logits, &e_in, rho, &cfg)?;
            for (b, rms) in row_rms_vec(&proj.tensor)?.iter().enumerate() {
                assert!(
                    (*rms - rho).abs() < 1e-4,
                    "step {step} batch {b}: slot RMS ({rms}) deviated from rho ({rho}) by >= 1e-4"
                );
            }

            assembled = overwrite_slot(&assembled, &proj.tensor)?;
            // Sequence length MUST stay strictly constant T + 1 (O(1) memory across all 100 steps)
            assert_eq!(
                assembled.dims(),
                &[batch, prompt_len + 1, hidden],
                "step {step}: Fixed slot sequence length drifted from T + 1"
            );

            // Active slot at position 1 retains locked RMS = rho within 1e-4
            let active_slot = assembled.narrow(1, 1, 1)?.squeeze(1)?;
            for (b, rms) in row_rms_vec(&active_slot)?.iter().enumerate() {
                assert!(
                    (*rms - rho).abs() < 1e-4,
                    "step {step} batch {b}: assembled slot RMS ({rms}) != rho ({rho})"
                );
            }
        }

        // BOS (pos 0) and prompt tail (pos 2..T+1) stay bit-exact untouched after 100 overwrites
        assert!(max_abs_diff(&assembled.narrow(1, 0, 1)?, &expected_bos)? == 0.0);
        assert!(max_abs_diff(&assembled.narrow(1, 2, prompt_len - 1)?, &expected_tail)? == 0.0);
        Ok(())
    }

    #[test]
    fn reuse_plan_deltaproduct_and_recurrent_snapshot_roundtrip() -> Result<()> {
        let dp_cfg = DeltaProductConfig::rank2(2, 4, 4);
        let prompt_len = 4usize;
        let num_slots = 3usize;

        let prompt_writes: Vec<Vec<Vec<f64>>> = (0..prompt_len)
            .map(|t| {
                vec![
                    vec![
                        ((t + 1) as f64) * 0.3,
                        ((t + 2) as f64) * -0.2,
                        0.5,
                        ((t + 3) as f64) * 0.1,
                    ],
                    vec![0.4, ((t + 1) as f64) * 0.25, -0.3, 0.2],
                ]
            })
            .collect();
        let slot_writes: Vec<Vec<Vec<f64>>> = (0..num_slots)
            .map(|m| {
                vec![
                    vec![0.2, ((m + 1) as f64) * 0.4, -0.1, 0.7],
                    vec![-0.5, 0.3, ((m + 2) as f64) * 0.2, 0.1],
                ]
            })
            .collect();

        let step_token = |layer: &mut DeltaProductState, vecs: &[Vec<f64>]| -> Result<()> {
            let writes: Vec<Vec<DeltaProductWrite<'_>>> = (0..2)
                .map(|_| {
                    vec![DeltaProductWrite {
                        key: &vecs[0],
                        value: &vecs[1],
                        beta: 0.9,
                    }]
                })
                .collect();
            layer.step_uniform_alpha(0.95, &writes, None)?;
            Ok(())
        };

        // Path A: Reference full re-prefill over [x_1..x_T, z_1..z_M]
        let mut ref_session = Zen8SessionRuntime::new(Zen8RuntimeConfig {
            enabled: true,
            ttt_e2e: None,
            deltaproduct: Some(dp_cfg.clone()),
            num_recurrent_layers: 2,
        })?;
        for tok in prompt_writes.iter().chain(slot_writes.iter()) {
            for layer in &mut ref_session.deltaproduct_layers {
                step_token(layer, tok)?;
            }
        }

        // Path B: Suffix reuse via high-precision DeltaProductSnapshot (bit-exact 0.0 drift)
        let mut reuse_session = Zen8SessionRuntime::new(Zen8RuntimeConfig {
            enabled: true,
            ttt_e2e: None,
            deltaproduct: Some(dp_cfg.clone()),
            num_recurrent_layers: 2,
        })?;
        for tok in &prompt_writes {
            for layer in &mut reuse_session.deltaproduct_layers {
                step_token(layer, tok)?;
            }
        }

        let prompt_embeds = Tensor::zeros((1, prompt_len, 4), DType::F32, &Device::Cpu)?;
        let slot_embeds = Tensor::ones((1, num_slots, 4), DType::F32, &Device::Cpu)?;
        let (assembled, plan) = ReusePlan::attach_with_plan(
            &prompt_embeds,
            &slot_embeds,
            &reuse_session.deltaproduct_layers,
            &Device::Cpu,
        )?;
        assert_eq!(assembled.dims(), &[1, prompt_len + num_slots, 4]);
        assert_eq!(plan.prefill_tokens_saved(), prompt_len);
        assert_eq!(plan.incremental_len(), num_slots);
        assert_eq!(plan.slot_positions, prompt_len..(prompt_len + num_slots));
        assert_eq!(plan.recurrent_snapshots.len(), 2);
        assert!(plan
            .recurrent_snapshots
            .iter()
            .all(|s| s.seqlen_offset == prompt_len));
        plan.verify()?;

        // Simulate phase-1 drafting advancing recurrent state past T
        for layer in &mut reuse_session.deltaproduct_layers {
            step_token(layer, &slot_writes[0])?;
            step_token(layer, &slot_writes[1])?;
        }
        assert_eq!(
            reuse_session.deltaproduct_layers[0].seqlen_offset(),
            prompt_len + 2
        );

        // Fail-closed: capturing when layer offset != prompt_len must error
        assert!(ReusePlan::capture_session(
            prompt_len,
            num_slots,
            &reuse_session,
            &Device::Cpu
        )
        .is_err());

        // Restore directly to prompt end T and advance ONLY over z_1..z_M
        plan.restore_session(&mut reuse_session)?;
        assert_eq!(
            reuse_session.deltaproduct_layers[0].seqlen_offset(),
            prompt_len
        );
        for slot_tok in &slot_writes {
            for layer in &mut reuse_session.deltaproduct_layers {
                step_token(layer, slot_tok)?;
            }
        }
        for (idx, (r_layer, u_layer)) in ref_session
            .deltaproduct_layers
            .iter()
            .zip(reuse_session.deltaproduct_layers.iter())
            .enumerate()
        {
            assert_eq!(r_layer.seqlen_offset(), prompt_len + num_slots);
            assert_eq!(
                r_layer.snapshot().sha256,
                u_layer.snapshot().sha256,
                "layer {idx} suffix reuse diverged from full re-prefill"
            );
        }

        // Path C: RecurrentStateSnapshot-only round-trip (as retrieved from prefix cache)
        let mut rec_only_plan = plan.clone();
        rec_only_plan.state_snapshots.clear();
        let mut rec_session = Zen8SessionRuntime::new(Zen8RuntimeConfig {
            enabled: true,
            ttt_e2e: None,
            deltaproduct: Some(dp_cfg),
            num_recurrent_layers: 2,
        })?;
        rec_only_plan.restore_session(&mut rec_session)?;
        assert_eq!(
            rec_session.deltaproduct_layers[0].seqlen_offset(),
            prompt_len
        );
        for slot_tok in &slot_writes {
            for layer in &mut rec_session.deltaproduct_layers {
                step_token(layer, slot_tok)?;
            }
        }
        for (r_layer, c_layer) in ref_session
            .deltaproduct_layers
            .iter()
            .zip(rec_session.deltaproduct_layers.iter())
        {
            assert_eq!(c_layer.seqlen_offset(), prompt_len + num_slots);
            let max_diff = r_layer
                .snapshot()
                .state
                .iter()
                .zip(c_layer.snapshot().state.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_diff < 1e-5,
                "RecurrentStateSnapshot round-trip drift ({max_diff}) exceeded 1e-5"
            );
        }

        // Fail-closed on misaligned snapshot offset
        let mut bad_plan = rec_only_plan;
        bad_plan.recurrent_snapshots[0].seqlen_offset = prompt_len + 1;
        assert!(bad_plan.verify().is_err());
        assert!(bad_plan.restore_session(&mut rec_session).is_err());
        Ok(())
    }

    #[test]
    fn adaptive_halt_entropy_triggers_on_peaked_not_uniform() -> Result<()> {
        let e_in = Tensor::from_vec(
            vec![
                1.0f32, 0.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0, //
                0.0, 0.0, 0.0, 1.0, //
            ],
            (4, 4),
            &Device::Cpu,
        )?;
        let rho = embed_rms(&e_in)?;
        let cfg = SlotConfig {
            enabled: true,
            top_k: 4,
            temperature: 1.0,
            adaptive_halt_entropy: Some(0.1),
            ..Default::default()
        };

        let uniform = Tensor::zeros((2, 4), DType::F32, &Device::Cpu)?;
        let proj_unif = project_slot(&uniform, &e_in, rho, &cfg)?;
        assert!(!cfg.should_halt_phase1(&proj_unif));
        assert_eq!(cfg.should_halt_batch(&proj_unif), vec![false, false]);

        let mixed = Tensor::from_vec(
            vec![10.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            (2, 4),
            &Device::Cpu,
        )?;
        let proj_mixed = project_slot(&mixed, &e_in, rho, &cfg)?;
        assert!(!cfg.should_halt_phase1(&proj_mixed));
        assert_eq!(cfg.should_halt_batch(&proj_mixed), vec![true, false]);

        let peaked = Tensor::from_vec(
            vec![10.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 12.0],
            (2, 4),
            &Device::Cpu,
        )?;
        let proj_peaked = project_slot(&peaked, &e_in, rho, &cfg)?;
        assert!(cfg.should_halt_phase1(&proj_peaked));
        assert_eq!(cfg.should_halt_batch(&proj_peaked), vec![true, true]);
        Ok(())
    }
}
