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
#[serde(default, deny_unknown_fields)]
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
    /// Softmax temperature `tau` (default `1.0`, validated `> 0.0`, finite, and finite reciprocal).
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
            hanzo_ml::bail!("SlotConfig: num_slots ({}) must be in 1..={MAX_SLOTS}", self.num_slots);
        }
        if self.phase1_passes == 0 || self.phase2_passes == 0 {
            hanzo_ml::bail!(
                "SlotConfig: phase1_passes ({}) and phase2_passes ({}) must be >= 1",
                self.phase1_passes,
                self.phase2_passes
            );
        }
        if self.top_k == 0 {
            hanzo_ml::bail!("SlotConfig: top_k must be >= 1");
        }
        if !self.temperature.is_finite()
            || self.temperature <= 0.0
            || !(1.0f32 / self.temperature).is_finite()
        {
            hanzo_ml::bail!(
                "SlotConfig: temperature ({}) must be finite, > 0.0, with finite reciprocal",
                self.temperature
            );
        }
        if !self.rms_eps.is_finite() || self.rms_eps <= 0.0 {
            hanzo_ml::bail!("SlotConfig: rms_eps ({}) must be finite and > 0.0", self.rms_eps);
        }
        if let Some(th) = self.adaptive_halt_entropy {
            if !th.is_finite() || th < 0.0 {
                hanzo_ml::bail!("SlotConfig: adaptive_halt_entropy ({th}) must be finite and >= 0.0");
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

    /// Returns `true` when `adaptive_halt_entropy` is a valid non-negative finite threshold and
    /// every batch item in `slot` has finite Shannon entropy at or below the threshold.
    pub fn should_halt_phase1(&self, slot: &Slot) -> bool {
        let Some(th) = self.adaptive_halt_entropy else {
            return false;
        };
        if !th.is_finite() || th < 0.0 {
            return false;
        }
        !slot.entropy.is_empty() && slot.entropy.iter().all(|&h| h.is_finite() && h <= th)
    }

    /// Per-batch early-halt mask against `adaptive_halt_entropy`.
    pub fn should_halt_batch(&self, slot: &Slot) -> Vec<bool> {
        match self.adaptive_halt_entropy {
            Some(th) if th.is_finite() && th >= 0.0 => slot
                .entropy
                .iter()
                .map(|&h| h.is_finite() && h <= th)
                .collect(),
            _ => vec![false; slot.entropy.len()],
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
    let e_det = e_in.detach().contiguous()?.to_dtype(DType::F32)?;
    let row_ms = e_det
        .sqr()?
        .mean(D::Minus1)?
        .to_device(&Device::Cpu)?
        .contiguous()?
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
        .contiguous()?
        .flatten_all()?
        .to_vec1::<f32>()?;
    for (idx, &v) in vals.iter().enumerate() {
        if !v.is_finite() {
            hanzo_ml::bail!("{label}: non-finite value ({v}) at flat index {idx}");
        }
    }
    Ok(())
}

/// Compute `(top1_prob, entropy, effective_support)` in `f64` from `(val - max_val) / tau`
/// over an iterator of finite logits.
fn softmax_row_stats(
    vals: impl Iterator<Item = f32>,
    max_val: f32,
    inv_tau: f64,
    batch_idx: usize,
) -> Result<(f32, f32, f32)> {
    let mut sum_exp = 0.0f64;
    let mut weighted_x = 0.0f64;
    for v in vals {
        let x = (f64::from(v) - f64::from(max_val)) * inv_tau;
        let e = x.exp();
        sum_exp += e;
        if e > 0.0 {
            weighted_x += e * x;
        }
    }
    if !sum_exp.is_finite() || sum_exp <= 0.0 {
        hanzo_ml::bail!(
            "project_slot: softmax normalization failed at batch {batch_idx} (sum_exp={sum_exp})"
        );
    }
    let p1 = (1.0 / sum_exp).clamp(0.0, 1.0);
    let h = (sum_exp.ln() - weighted_x / sum_exp).max(0.0);
    Ok((f64_to_f32(p1), f64_to_f32(h), f64_to_f32(h.exp())))
}

/// Exact row-RMS scale matching: `z = z_bar * (rho / max(RMS(z_bar), rms_eps))`.
/// Preserves autograd connectivity through `z_bar`.
fn match_row_rms(z_bar: &Tensor, rho: f32, rms_eps: f32) -> Result<Tensor> {
    let dev = z_bar.device();
    let mean_sq = z_bar.sqr()?.mean_keepdim(D::Minus1)?; // [B, 1]
    // For rms_eps > 0, max(sqrt(mean_sq), rms_eps) == sqrt(max(mean_sq, rms_eps^2)).
    // Clamping before sqrt keeps gradients finite when z_bar == 0, and clamping to f32::MAX
    // prevents overflow when rms_eps > sqrt(f32::MAX).
    let eps_sq_f64 = (f64::from(rms_eps) * f64::from(rms_eps))
        .clamp(f64::from(f32::MIN_POSITIVE), f64::from(f32::MAX));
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
/// Handles non-contiguous `logits` (e.g. narrowed last-token slices) and transposed/strided `e_in`
/// safely via explicit contiguity before `gather`/`index_select`. Fails closed on `NaN`/`Inf`
/// logits or selected embeddings, invalid `temperature`/`rms_eps`/`rho`, or shape mismatches.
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
        .contiguous()?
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
                    hanzo_ml::bail!("project_slot: non-finite logit ({v}) at batch {b}, vocab {i}");
                }
                if v > best_val {
                    best_val = v;
                    best_idx = i;
                }
            }
            let (p1, h, eff) = softmax_row_stats(row.iter().copied(), best_val, inv_tau, b)?;
            top1_token.push(usize_to_u32(best_idx)?);
            top1_prob.push(p1);
            entropy.push(h);
            effective_support.push(eff);
        }

        let idx_t = Tensor::from_vec(top1_token.clone(), (batch,), e_in.device())?;
        let z_bar = e_in
            .detach()
            .contiguous()?
            .index_select(&idx_t, 0)?
            .to_dtype(DType::F32)?
            .to_device(target_dev)?;
        assert_all_finite(&z_bar, "project_slot(hard_argmax selected e_in)")?;
        let tensor = match_row_rms(&z_bar, rho, cfg.rms_eps)?.detach().to_dtype(out_dtype)?;
        assert_all_finite(&tensor, "project_slot(hard_argmax slot)")?;
        return Ok(Slot { tensor, top1_token, top1_prob, entropy, effective_support });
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
            pairs.push((i, if v == 0.0 { 0.0 } else { v }));
        }
        if k_eff < vocab {
            pairs.select_nth_unstable_by(k_eff - 1, |a, b| {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            });
            pairs.truncate(k_eff);
        }
        pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let (best_idx, max_v) = pairs[0];
        for &(idx, _) in &pairs {
            all_idx.push(usize_to_u32(idx)?);
        }
        let (p1, h, eff) = softmax_row_stats(pairs.iter().map(|&(_, v)| v), max_v, inv_tau, b)?;
        top1_token.push(usize_to_u32(best_idx)?);
        top1_prob.push(p1);
        entropy.push(h);
        effective_support.push(eff);
    }

    let top_idx = Tensor::from_vec(all_idx.clone(), (batch, k_eff), target_dev)?;
    let top_logits = logits.to_dtype(DType::F32)?.contiguous()?.gather(&top_idx, 1)?;
    let row_max = top_logits.max_keepdim(1)?.detach();
    let scaled = (top_logits.broadcast_sub(&row_max)? / f64::from(cfg.temperature))?;
    let weights = hanzo_nn::ops::softmax_last_dim(&scaled)?;

    let flat_idx = Tensor::from_vec(all_idx, (batch * k_eff,), e_in.device())?;
    let gathered_e = e_in
        .contiguous()?
        .index_select(&flat_idx, 0)?
        .to_dtype(DType::F32)?
        .to_device(target_dev)?
        .reshape((batch, k_eff, hidden))?;
    assert_all_finite(&gathered_e, "project_slot(soft gathered e_in)")?;

    let z_bar = gathered_e.broadcast_mul(&weights.unsqueeze(2)?)?.sum(1)?;
    assert_all_finite(&z_bar, "project_slot(soft z_bar)")?;
    let tensor = match_row_rms(&z_bar, rho, cfg.rms_eps)?.to_dtype(out_dtype)?;
    assert_all_finite(&tensor, "project_slot(soft slot)")?;
    Ok(Slot { tensor, top1_token, top1_prob, entropy, effective_support })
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
        if prompt_len == 0 || num_slots == 0 {
            hanzo_ml::bail!(
                "SlotLayout: prompt_len ({prompt_len}) and num_slots ({num_slots}) must be >= 1"
            );
        }
        let active_slots = match mode {
            SlotMode::Suffix | SlotMode::Prefix => num_slots,
            SlotMode::Fixed => 1,
        };
        let total_seq_len = prompt_len.checked_add(active_slots).ok_or_else(|| {
            hanzo_ml::Error::Msg(format!(
                "SlotLayout: prompt_len ({prompt_len}) + active_slots ({active_slots}) overflows"
            ))
        })?;
        let (slot_range, kv_prefix_len) = match mode {
            SlotMode::Suffix => (prompt_len..total_seq_len, prompt_len),
            SlotMode::Prefix => (1..(1 + active_slots), 1),
            SlotMode::Fixed => (1..2, 1),
        };
        Ok(Self { mode, prompt_len, active_slots, total_seq_len, slot_range, kv_prefix_len })
    }

    /// Whether the entire phase-1 prompt KV and recurrent prefix (`0..T`) can be reused verbatim.
    #[inline]
    pub const fn can_reuse_full_prompt_kv(&self) -> bool {
        matches!(self.mode, SlotMode::Suffix)
    }

    /// Extract the active slot slice `[B, active_slots, d]` from an assembled sequence tensor.
    pub fn extract_slots(&self, assembled: &Tensor) -> Result<Tensor> {
        let dims = assembled.dims();
        if dims.len() != 3 || dims[0] == 0 || dims[1] != self.total_seq_len || dims[2] == 0 {
            hanzo_ml::bail!(
                "SlotLayout::extract_slots: expected non-empty [B, {}, d], got {dims:?}",
                self.total_seq_len
            );
        }
        assembled.narrow(1, self.slot_range.start, self.active_slots)
    }

    /// Replace the active slot slice of an assembled sequence `[B, total_seq_len, d]` with
    /// validated detached `donor_slots` (`[B, active_slots, d]`) for causal swap tests.
    pub fn replace_slots(&self, assembled: &Tensor, donor_slots: &Tensor) -> Result<Tensor> {
        let a_dims = assembled.dims();
        if a_dims.len() != 3 || a_dims[0] == 0 || a_dims[1] != self.total_seq_len || a_dims[2] == 0
        {
            hanzo_ml::bail!(
                "SlotLayout::replace_slots: expected non-empty assembled [B, {}, d], got {a_dims:?}",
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
            let tail = self.total_seq_len - self.slot_range.end;
            parts.push(assembled.narrow(1, self.slot_range.end, tail)?);
        }
        let refs: Vec<&Tensor> = parts.iter().collect();
        Tensor::cat(&refs, 1)
    }

    /// Build a [`ReusePlan`] from this layout (requires [`SlotMode::Suffix`]).
    pub fn reuse_plan(&self) -> Result<ReusePlan> {
        if self.mode != SlotMode::Suffix {
            hanzo_ml::bail!("SlotLayout::reuse_plan requires Suffix, got {:?}", self.mode);
        }
        ReusePlan::new(self.prompt_len, self.active_slots)
    }
}

/// Attach projected slots (`[B, M, d]`) to `prompt_embeds` (`[B, T, d]`):
/// - [`SlotMode::Prefix`]: `[BOS, z_1..z_M, x_2..x_T]` (`[B, T + M, d]`)
/// - [`SlotMode::Suffix`]: `[x_1..x_T, z_1..z_M]` (`[B, T + M, d]`)
/// - [`SlotMode::Fixed`]: `[BOS, z^(s-1), x_2..x_T]` (`[B, T + 1, d]`, using the latest slot
///   `slots[:, M - 1 : M, :]` to maintain constant `O(1)` sequence length)
pub fn attach_slots(prompt_embeds: &Tensor, slots: &Tensor, mode: SlotMode) -> Result<Tensor> {
    let p_dims = prompt_embeds.dims();
    if p_dims.len() != 3 || p_dims[0] == 0 || p_dims[1] == 0 || p_dims[2] == 0 {
        hanzo_ml::bail!("attach_slots: expected non-empty 3D prompt_embeds [B, T, d], got {p_dims:?}");
    }
    let s_dims = slots.dims();
    if s_dims.len() != 3 || s_dims[0] == 0 || s_dims[1] == 0 || s_dims[2] == 0 {
        hanzo_ml::bail!("attach_slots: expected non-empty 3D slots [B, M, d], got {s_dims:?}");
    }
    let (batch, prompt_len, hidden) = (p_dims[0], p_dims[1], p_dims[2]);
    let (s_batch, num_slots, s_hidden) = (s_dims[0], s_dims[1], s_dims[2]);
    if batch != s_batch || hidden != s_hidden {
        hanzo_ml::bail!(
            "attach_slots: shape mismatch [{batch}, {prompt_len}, {hidden}] vs [{s_batch}, {num_slots}, {s_hidden}]"
        );
    }
    if prompt_embeds.dtype() != slots.dtype() {
        hanzo_ml::bail!("attach_slots: dtype mismatch ({:?} vs {:?})", prompt_embeds.dtype(), slots.dtype());
    }
    if !prompt_embeds.device().same_device(slots.device()) {
        hanzo_ml::bail!("attach_slots: device mismatch between prompt_embeds and slots");
    }

    match mode {
        SlotMode::Suffix => Tensor::cat(&[prompt_embeds, slots], 1),
        SlotMode::Prefix | SlotMode::Fixed => {
            let block = match mode {
                SlotMode::Fixed if num_slots > 1 => slots.narrow(1, num_slots - 1, 1)?,
                _ => slots.clone(),
            };
            let bos = prompt_embeds.narrow(1, 0, 1)?;
            if prompt_len == 1 {
                Tensor::cat(&[&bos, &block], 1)
            } else {
                let rest = prompt_embeds.narrow(1, 1, prompt_len - 1)?;
                Tensor::cat(&[&bos, &block, &rest], 1)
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
        hanzo_ml::bail!("overwrite_slot: dtype mismatch ({:?} vs {:?})", assembled.dtype(), slot_3d.dtype());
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

/// Pre-validate that `snap` is shape-compatible with `layer` and contains exclusively finite
/// elements, ensuring [`ReusePlan::restore_layers`] can execute atomically.
fn check_layer_snapshot_compat(
    layer_idx: usize,
    layer: &DeltaProductState,
    snap: &DeltaProductSnapshot,
) -> Result<()> {
    let lcfg = layer.config();
    let expected_elems = lcfg.total_state_elems();
    if snap.state.len() != expected_elems
        || snap.config.num_heads != lcfg.num_heads
        || snap.config.head_k_dim != lcfg.head_k_dim
        || snap.config.head_v_dim != lcfg.head_v_dim
    {
        hanzo_ml::bail!(
            "ReusePlan::restore_layers: layer {layer_idx} snapshot shape/config mismatch (snap: len={}, heads={}, dk={}, dv={}; layer: len={expected_elems}, heads={}, dk={}, dv={})",
            snap.state.len(),
            snap.config.num_heads,
            snap.config.head_k_dim,
            snap.config.head_v_dim,
            lcfg.num_heads,
            lcfg.head_k_dim,
            lcfg.head_v_dim
        );
    }
    if let Some((elem_idx, v)) = snap.state.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        hanzo_ml::bail!(
            "ReusePlan::restore_layers: layer {layer_idx} non-finite value ({v}) at index {elem_idx}"
        );
    }
    Ok(())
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
        if prompt_len == 0 || num_slots == 0 {
            hanzo_ml::bail!(
                "ReusePlan: prompt_len ({prompt_len}) and num_slots ({num_slots}) must be >= 1"
            );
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
    /// Fails closed if any layer's `seqlen_offset()` does not equal `prompt_len` or contains
    /// non-finite values.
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
        plan.verify()?;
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

    /// Verify all plan invariants: positive dimensions, exact `total_seq_len` and `slot_positions`,
    /// dual-vector parity when both snapshot vectors are populated, offset alignment, config/length
    /// consistency, and finiteness of all stored state values and tensors.
    pub fn verify(&self) -> Result<()> {
        if self.kv_prefix_len == 0 || self.num_slots == 0 {
            hanzo_ml::bail!(
                "ReusePlan::verify: kv_prefix_len ({}) and num_slots ({}) must be >= 1",
                self.kv_prefix_len,
                self.num_slots
            );
        }
        let expected_total = self.kv_prefix_len.checked_add(self.num_slots).ok_or_else(|| {
            hanzo_ml::Error::Msg(format!(
                "ReusePlan::verify: kv_prefix_len ({}) + num_slots ({}) overflows usize",
                self.kv_prefix_len, self.num_slots
            ))
        })?;
        if self.total_seq_len != expected_total {
            hanzo_ml::bail!(
                "ReusePlan::verify: total_seq_len ({}) != kv_prefix_len + num_slots ({expected_total})",
                self.total_seq_len
            );
        }
        if self.slot_positions != (self.kv_prefix_len..expected_total) {
            hanzo_ml::bail!(
                "ReusePlan::verify: slot_positions ({:?}) != {:?}",
                self.slot_positions,
                self.kv_prefix_len..expected_total
            );
        }
        if !self.state_snapshots.is_empty()
            && !self.recurrent_snapshots.is_empty()
            && self.state_snapshots.len() != self.recurrent_snapshots.len()
        {
            hanzo_ml::bail!(
                "ReusePlan::verify: state_snapshots len ({}) != recurrent_snapshots len ({})",
                self.state_snapshots.len(),
                self.recurrent_snapshots.len()
            );
        }
        for (i, snap) in self.recurrent_snapshots.iter().enumerate() {
            if snap.seqlen_offset != self.kv_prefix_len {
                hanzo_ml::bail!(
                    "ReusePlan::verify: recurrent_snapshots[{i}].seqlen_offset ({}) != {}",
                    snap.seqlen_offset,
                    self.kv_prefix_len
                );
            }
            assert_all_finite(&snap.recurrent_state, &format!("ReusePlan::verify(recurrent[{i}])"))?;
            assert_all_finite(&snap.conv_state, &format!("ReusePlan::verify(conv[{i}])"))?;
        }
        for (i, snap) in self.state_snapshots.iter().enumerate() {
            if snap.seqlen_offset != self.kv_prefix_len {
                hanzo_ml::bail!(
                    "ReusePlan::verify: state_snapshots[{i}].seqlen_offset ({}) != {}",
                    snap.seqlen_offset,
                    self.kv_prefix_len
                );
            }
            snap.config.validate()?;
            let expected_elems = snap.config.total_state_elems();
            if snap.state.len() != expected_elems {
                hanzo_ml::bail!(
                    "ReusePlan::verify: state_snapshots[{i}].state len ({}) != {expected_elems}",
                    snap.state.len()
                );
            }
            if let Some((idx, v)) = snap.state.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                hanzo_ml::bail!(
                    "ReusePlan::verify: state_snapshots[{i}] non-finite ({v}) at index {idx}"
                );
            }
        }
        Ok(())
    }

    /// Atomically restore `layers` back to the prompt-end `T` checkpoint so phase 2 processes only
    /// `z_1..z_M` without re-running `x_1..x_T`.
    ///
    /// Pre-validates all layer counts, shapes, config compatibility, and finiteness (and converts
    /// all [`RecurrentStateSnapshot`]s when restoring from them) BEFORE mutating any layer,
    /// guaranteeing zero partial restores on failure.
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
            // Pre-validate every layer before mutating any layer (atomic all-or-nothing).
            for (idx, (layer, snap)) in layers.iter().zip(self.state_snapshots.iter()).enumerate() {
                check_layer_snapshot_compat(idx, layer, snap)?;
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
            // Pre-convert and pre-validate every layer before mutating any layer.
            let mut prepared = Vec::with_capacity(layers.len());
            for (idx, (layer, rec_snap)) in
                layers.iter().zip(self.recurrent_snapshots.iter()).enumerate()
            {
                let dp_snap = DeltaProductSnapshot::from_recurrent_state_snapshot(
                    rec_snap,
                    layer.config().clone(),
                )?;
                check_layer_snapshot_compat(idx, layer, &dp_snap)?;
                prepared.push(dp_snap);
            }
            for (layer, dp_snap) in layers.iter_mut().zip(prepared.iter()) {
                layer.restore(dp_snap)?;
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

    /// Atomically restore a [`Zen8SessionRuntime`]'s `DeltaProduct` layers back to prompt end `T`.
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
#[path = "slots_tests.rs"]
mod tests;
