//! Pure-Rust Quantization-Aware Training (STE fake-quantization) and PGD trust-region projection.
//!
//! Implements straight-through estimators (STE) for:
//! - [`QatMode::TernaryPtq1`]: `PTQ1_0` blockwise `{-1, 0, +1} * d` with 1-step optimal L2 scale
//!   refinement (default `group_size = 32`).
//! - [`QatMode::TernaryAfq2`]: lossless Apple MLX AFQ-2 ternary packing (`bias = -d`, `scale = +d`,
//!   `q in {0, 1, 2}`, strictly zero `q == 3` codes, default `group_size = 64`).
//! - [`QatMode::Int4`]: symmetric groupwise 4-bit `[-7, +7] * d` (default `group_size = 64`).
//!
//! All tensor math executes natively on the active device (`CPU`, `CUDA`, `Metal`, `ROCm`) via
//! `hanzo_ml::Tensor` primitives without host copies.

use std::fmt;
use std::str::FromStr;

use hanzo_ml::{DType, Result, Tensor, Var, D};
use serde::{Deserialize, Serialize};

/// Quantization-aware training (STE) scheme applied to effective weights `W_base + s * B @ A`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "snake_case")]
pub enum QatMode {
    /// No fake-quantization (standard full-precision / BF16 LoRA).
    #[default]
    None,
    /// `PTQ1_0` blockwise ternary `{-1, 0, +1} * d` with optimal L2 scale (default group size 32).
    TernaryPtq1,
    /// Lossless Apple MLX AFQ-2 ternary (`bias = -d, scale = +d, q in {0, 1, 2}`, default group size 64).
    TernaryAfq2,
    /// Symmetric 4-bit `[-7, +7] * d` (default group size 64).
    Int4,
}

impl QatMode {
    /// Parse `"none"`, `"ternary"`/`"ptq1"`/`"ptq1_0"`, `"afq2"`/`"ternary_afq2"`, or `"int4"`/`"q4"`.
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" | "off" => Ok(Self::None),
            "ternary" | "ptq1" | "ptq1_0" | "ternary_ptq1" | "ternary-ptq1" => {
                Ok(Self::TernaryPtq1)
            }
            "afq2" | "mlx2" | "mlx-2bit" | "ternary_afq2" | "ternary-afq2" => Ok(Self::TernaryAfq2),
            "int4" | "q4" | "q4_0" | "i4" => Ok(Self::Int4),
            _ => {
                anyhow::bail!("invalid QAT mode `{s}` (expected one of: none, ternary, afq2, int4)")
            }
        }
    }

    /// Canonical group size for this QAT mode when not overridden (`0` for `None`).
    pub fn default_group_size(self) -> usize {
        match self {
            Self::None => 0,
            Self::TernaryPtq1 => 32,
            Self::TernaryAfq2 | Self::Int4 => 64,
        }
    }

    pub fn is_enabled(self) -> bool {
        !matches!(self, Self::None)
    }
}

impl FromStr for QatMode {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl fmt::Display for QatMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => write!(f, "none"),
            Self::TernaryPtq1 => write!(f, "ternary"),
            Self::TernaryAfq2 => write!(f, "afq2"),
            Self::Int4 => write!(f, "int4"),
        }
    }
}

/// Configuration for STE fake-quantization and optional Frobenius trust-region PGD.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(default)]
pub struct QatConfig {
    pub mode: QatMode,
    /// Quantization group size (`0` => use `mode.default_group_size()`).
    pub group_size: usize,
    /// Optional relative Frobenius trust-region radius `||s * B @ A||_F <= max_rel_frob * ||W_base||_F`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_rel_frob: Option<f64>,
    /// When `true`, apply STE fake-quantization ONLY to LoRA-adapted projections (e.g. FFN-only
    /// `gate_proj,up_proj,down_proj` when attention/GDN remain `Q8_0`-protected).
    #[serde(default)]
    pub adapted_only: bool,
}

impl QatConfig {
    pub fn effective_group_size(&self) -> usize {
        if self.group_size > 0 {
            self.group_size
        } else {
            self.mode.default_group_size()
        }
    }
}

/// Detached quantized approximation `Q(w)` of a 2D weight tensor `(out_dim, in_dim)` in `F32`.
pub fn quantize_weight_detached(w: &Tensor, mode: QatMode, group_size: usize) -> Result<Tensor> {
    if !mode.is_enabled() {
        return Ok(w.detach());
    }
    let orig_dtype = w.dtype();
    let (out_dim, in_dim) = w.dims2()?;
    let gs = if group_size > 0 {
        group_size
    } else {
        mode.default_group_size()
    };

    let wd = w.detach().to_dtype(DType::F32)?.contiguous()?;
    let (n_groups, grp_width) = if gs > 0 && in_dim.is_multiple_of(gs) {
        (out_dim * (in_dim / gs), gs)
    } else {
        (out_dim, in_dim)
    };
    let wg = wd.reshape((n_groups, grp_width))?;
    let eps = 1e-8f64;

    let q_grp = match mode {
        QatMode::None => wg,
        QatMode::TernaryPtq1 | QatMode::TernaryAfq2 => {
            // AbsMean threshold followed by 1-step exact closed-form L2 optimal scale:
            // d* = sum(w * q) / max(sum(q^2), eps), matching PTQ1_0 and lossless AFQ-2
            // (bias = -d*, scale = +d*, q_code = q + 1 in {0, 1, 2}, zero q_code == 3).
            let mean_abs = wg.abs()?.mean_keepdim(D::Minus1)?.clamp(eps, f64::MAX)?;
            let q = wg
                .broadcast_div(&mean_abs)?
                .round()?
                .clamp(-1.0f64, 1.0f64)?;
            let num = (&wg * &q)?.sum_keepdim(D::Minus1)?;
            let den = q.sqr()?.sum_keepdim(D::Minus1)?.clamp(eps, f64::MAX)?;
            let d_opt = num.broadcast_div(&den)?;
            q.broadcast_mul(&d_opt)?
        }
        QatMode::Int4 => {
            let max_abs = wg.abs()?.max_keepdim(D::Minus1)?;
            let d = (max_abs / 7.0)?.clamp(eps, f64::MAX)?;
            let q = wg.broadcast_div(&d)?.round()?.clamp(-7.0f64, 7.0f64)?;
            q.broadcast_mul(&d)?
        }
    };

    let w_q = q_grp.reshape((out_dim, in_dim))?.detach();
    if orig_dtype != DType::F32 {
        w_q.to_dtype(orig_dtype)
    } else {
        Ok(w_q)
    }
}

/// `w` rounded to 16 evenly spaced levels between the smallest and the largest value of each group
/// along the last dimension: what a 4-bit checkpoint holds. Any rank; keeps the dtype.
pub fn round_affine4(w: &Tensor, group_size: usize) -> Result<Tensor> {
    let rounded = {
        let (wide, low, step) = affine4_levels(w, group_size)?;
        let level = wide.broadcast_sub(&low)?.broadcast_div(&step)?.round()?;
        level.broadcast_mul(&step)?.broadcast_add(&low)?
    };
    settle(rounded, w)
}

/// `w` with uniform noise of up to half a level of [`round_affine4`]: errors of the same size as a
/// 4-bit checkpoint's, drawn anew at every call.
pub fn noise_affine4(w: &Tensor, group_size: usize) -> Result<Tensor> {
    let moved = {
        let (wide, _, step) = affine4_levels(w, group_size)?;
        let noise = Tensor::rand(-0.5f32, 0.5f32, wide.shape(), w.device())?;
        (wide + noise.broadcast_mul(&step)?)?
    };
    settle(moved, w)
}

/// `made` in the shape and dtype of `w`. The pool hands out any free buffer that is large enough, so
/// it is emptied first: a weight that stays would otherwise keep one of the F32 buffers above.
fn settle(made: Tensor, w: &Tensor) -> Result<Tensor> {
    w.device().synchronize()?;
    Ok(made.reshape(w.shape())?.to_dtype(w.dtype())?.detach())
}

/// `w` in F32 as `(groups, width)`, with the smallest value and the level distance of each group.
fn affine4_levels(w: &Tensor, group_size: usize) -> Result<(Tensor, Tensor, Tensor)> {
    let last = w.dim(D::Minus1)?;
    let whole = group_size > 0 && last.is_multiple_of(group_size);
    let width = if whole { group_size } else { last };
    let wide = w.detach().to_dtype(DType::F32)?.contiguous()?;
    let wide = wide.reshape((w.elem_count() / width, width))?;
    let low = wide.min_keepdim(1)?;
    let step = ((wide.max_keepdim(1)? - &low)? / 15.0)?.clamp(1e-12f64, f64::MAX)?;
    Ok((wide, low, step))
}

/// Apply Straight-Through Estimator (STE) fake-quantization to `w`:
/// forward equals `Q(w)` while backward passes `∂L/∂w` straight through unchanged.
pub fn ste_fake_quantize(w: &Tensor, mode: QatMode, group_size: usize) -> Result<Tensor> {
    if !mode.is_enabled() {
        return Ok(w.clone());
    }
    let w_q = quantize_weight_detached(w, mode, group_size)?;
    let quant_err = (w_q - w.detach())?.detach();
    w + quant_err
}

/// Pack a 2D weight tensor into lossless Apple MLX AFQ-2 ternary parameters:
/// `q_codes` in `{0, 1, 2}` (strictly zero `3` codes), `scales = +d`, `biases = -d`.
/// Satisfies `w_recon = biases + scales * q_codes = {-d, 0, +d}`.
pub fn pack_ternary_afq2(w: &Tensor, group_size: usize) -> Result<(Vec<u8>, Vec<f32>, Vec<f32>)> {
    let (out_dim, in_dim) = w.dims2()?;
    let gs = if group_size > 0 { group_size } else { 64 };
    if !in_dim.is_multiple_of(gs) {
        hanzo_ml::bail!("in_dim={in_dim} must be divisible by group_size={gs} for AFQ-2 packing");
    }
    let vals = w
        .detach()
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let n_groups = out_dim * (in_dim / gs);
    let mut codes = Vec::with_capacity(vals.len());
    let mut scales = Vec::with_capacity(n_groups);
    let mut biases = Vec::with_capacity(n_groups);

    for g in 0..n_groups {
        let slice = &vals[g * gs..(g + 1) * gs];
        let mean_abs = (slice.iter().map(|v| v.abs()).sum::<f32>() / gs as f32).max(1e-8);
        let mut num = 0.0f32;
        let mut den = 0.0f32;
        let mut trits = [0i8; 256];
        let mut trits_vec = if gs > 256 { vec![0i8; gs] } else { Vec::new() };
        let tbuf: &mut [i8] = if gs > 256 {
            &mut trits_vec
        } else {
            &mut trits[..gs]
        };
        for (i, &v) in slice.iter().enumerate() {
            let q = (v / mean_abs).round().clamp(-1.0, 1.0) as i8;
            tbuf[i] = q;
            let qf = q as f32;
            num += v * qf;
            den += qf * qf;
        }
        let d_opt = if den > 0.0 { (num / den).max(0.0) } else { 0.0 };
        scales.push(d_opt);
        biases.push(-d_opt);
        for &q in tbuf.iter() {
            // Map {-1, 0, +1} -> {0, 1, 2}; code 3 is NEVER emitted.
            codes.push((q + 1) as u8);
        }
    }
    Ok((codes, scales, biases))
}

/// LoRA factors `(a, b)` of one projection with what bounds them.
pub struct Factors<'a> {
    pub a: &'a Var,
    pub b: &'a Var,
    pub scale: f64,
    /// Frobenius norm of the frozen weight.
    pub base_frob: f64,
}

/// Projects every pair onto the relative Frobenius ball
/// `||scale * B @ A||_F <= max_rel_frob * base_frob` by rescaling its `B` in place. Returns how many
/// were outside. All norms come back in one read: `||B @ A||_F^2` is the sum over the entries of
/// `(B^T B) * (A A^T)`, two matrices of the size of the rank.
pub fn project_frob_balls(pairs: &[Factors], max_rel_frob: f64) -> Result<usize> {
    if max_rel_frob <= 0.0 || !max_rel_frob.is_finite() {
        return Ok(0);
    }
    let bounded: Vec<&Factors> = pairs.iter().filter(|p| p.base_frob > 0.0).collect();
    if bounded.is_empty() {
        return Ok(0);
    }
    let square = |p: &&Factors| -> Result<Tensor> {
        let a = p.a.as_tensor().detach().to_dtype(DType::F32)?;
        let b = p.b.as_tensor().detach().to_dtype(DType::F32)?;
        (b.t()?.contiguous()?.matmul(&b)? * a.matmul(&a.t()?.contiguous()?)?)?.sum_all()
    };
    let squares: Vec<Tensor> = bounded.iter().map(square).collect::<Result<_>>()?;
    let squares = Tensor::stack(&squares, 0)?.to_vec1::<f32>()?;
    let mut outside = 0;
    for (p, square) in bounded.iter().zip(squares) {
        let norm = f64::from(square.max(0.0)).sqrt() * p.scale.abs();
        let cap = max_rel_frob * p.base_frob;
        if norm > cap && norm > 1e-12 {
            p.b.set(&(p.b.as_tensor().detach() * (cap / norm))?)?;
            outside += 1;
        }
    }
    Ok(outside)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_ml::Device;

    #[test]
    fn parse_qat_modes_roundtrip() {
        assert_eq!(QatMode::parse("none").unwrap(), QatMode::None);
        assert_eq!(QatMode::parse("ternary").unwrap(), QatMode::TernaryPtq1);
        assert_eq!(QatMode::parse("PTQ1_0").unwrap(), QatMode::TernaryPtq1);
        assert_eq!(QatMode::parse("afq2").unwrap(), QatMode::TernaryAfq2);
        assert_eq!(
            QatMode::parse("ternary-afq2").unwrap(),
            QatMode::TernaryAfq2
        );
        assert_eq!(QatMode::parse("int4").unwrap(), QatMode::Int4);
        assert!(QatMode::parse("fp8").is_err());
    }

    #[test]
    fn ste_ternary_forward_is_exact_trits_and_backward_is_identity() {
        let dev = Device::Cpu;
        let raw = Tensor::randn(0f32, 0.5f32, (4, 64), &dev).unwrap();
        let w = Var::from_tensor(&raw).unwrap();
        let w_ste = ste_fake_quantize(w.as_tensor(), QatMode::TernaryPtq1, 32).unwrap();

        // Forward must match detached quantized weights to within 1-ULP FP32 rounding (`w + (w_q - w)`).
        let w_q = quantize_weight_detached(w.as_tensor(), QatMode::TernaryPtq1, 32).unwrap();
        let diff = (&w_ste - &w_q)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            diff < 1e-6,
            "STE forward diverged from quantized weight: diff={diff}"
        );

        // Each 32-element group must have at most 3 distinct values {-d, 0, +d}.
        let vals = w_ste.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        for grp in vals.chunks_exact(32) {
            let max_abs = grp.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            for &v in grp {
                let err = (v.abs() - max_abs).abs().min(v.abs());
                assert!(err < 1e-5, "non-ternary value {v} (scale={max_abs})");
            }
        }

        // Backward through STE must be exact identity: d(sum(c * w_ste))/dw == c.
        let coeff = Tensor::randn(0f32, 1.0f32, (4, 64), &dev).unwrap();
        let loss = (&w_ste * &coeff).unwrap().sum_all().unwrap();
        let grads = loss.backward().unwrap();
        let gw = grads.get(w.as_tensor()).expect("STE gradient missing");
        let grad_err = (gw - &coeff)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(grad_err < 1e-5, "STE backward not identity: err={grad_err}");
    }

    #[test]
    fn affine_rounding_keeps_sixteen_levels_and_the_ends_of_each_group() {
        let v: Vec<f32> = (0..128)
            .map(|i| ((i * 37) % 101) as f32 * 0.01 - 0.3)
            .collect();
        let w = Tensor::from_vec(v, (2, 1, 64), &Device::Cpu).unwrap();
        let q = round_affine4(&w, 32).unwrap();
        assert_eq!(q.dims(), w.dims());
        let flat = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        for (w, q) in flat(&w).chunks(32).zip(flat(&q).chunks(32)) {
            let ends = |s: &[f32]| {
                s.iter()
                    .fold((f32::MAX, f32::MIN), |(l, h), &x| (l.min(x), h.max(x)))
            };
            let ((lo, hi), (qlo, qhi)) = (ends(w), ends(q));
            assert!((lo - qlo).abs() < 1e-6 && (hi - qhi).abs() < 1e-6);
            let half = (hi - lo) / 30.0 + 1e-6;
            assert!(w.iter().zip(q).all(|(a, b)| (a - b).abs() <= half));
            let mut levels: Vec<i64> = q.iter().map(|x| (x * 1e5).round() as i64).collect();
            levels.sort_unstable();
            levels.dedup();
            assert!(levels.len() <= 16);
        }
        let n = noise_affine4(&w, 32).unwrap();
        for ((w, n), again) in flat(&w)
            .chunks(32)
            .zip(flat(&n).chunks(32))
            .zip([1, 2, 3, 4])
        {
            let ends = w
                .iter()
                .fold((f32::MAX, f32::MIN), |(l, h), &x| (l.min(x), h.max(x)));
            let half = (ends.1 - ends.0) / 30.0 + 1e-6;
            assert!(
                w.iter().zip(n).all(|(a, b)| (a - b).abs() <= half),
                "group {again}"
            );
            assert!(w != n);
        }
    }

    #[test]
    fn afq2_packing_emits_zero_code_3_and_matches_quantize_detached() {
        let dev = Device::Cpu;
        let w = Tensor::randn(0f32, 1.0f32, (4, 128), &dev).unwrap();
        let (codes, scales, biases) = pack_ternary_afq2(&w, 64).unwrap();
        assert_eq!(codes.len(), 4 * 128);
        assert_eq!(scales.len(), 4 * 2);
        assert_eq!(biases.len(), 4 * 2);
        // Strictly ZERO q == 3 codes!
        assert!(codes.iter().all(|&q| q <= 2), "found forbidden q==3 code!");
        // Exact bias == -scale identity
        for (&s, &b) in scales.iter().zip(&biases) {
            assert_eq!(b, -s);
        }
        // Reconstruction must match quantize_weight_detached(TernaryAfq2, 64)
        let recon: Vec<f32> = codes
            .iter()
            .enumerate()
            .map(|(idx, &q)| {
                let g = idx / 64;
                biases[g] + scales[g] * (q as f32)
            })
            .collect();
        let want = quantize_weight_detached(&w, QatMode::TernaryAfq2, 64)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        for (r, e) in recon.iter().zip(&want) {
            assert!((r - e).abs() < 1e-5, "recon={r} vs want={e}");
        }
    }

    #[test]
    fn projection_shrinks_only_the_pair_outside_the_ball() {
        let dev = Device::Cpu;
        let var = |shape: (usize, usize), x: f32| {
            Var::from_tensor(&Tensor::full(x, shape, &dev).unwrap()).unwrap()
        };
        // B @ A is (4, 8), all 2.0 and all 0.02: norms 11.3 and 0.113.
        let far = (var((2, 8), 1.0), var((4, 2), 1.0));
        let near = (var((2, 8), 1.0), var((4, 2), 0.01));
        let pairs = [&far, &near].map(|(a, b)| Factors {
            a,
            b,
            scale: 1.0,
            base_frob: 10.0,
        });
        assert_eq!(project_frob_balls(&pairs, 0.05).unwrap(), 1);
        let norm = |(a, b): &(Var, Var)| {
            let delta = b.as_tensor().matmul(a.as_tensor()).unwrap();
            let square = delta.sqr().unwrap().sum_all().unwrap();
            square.to_scalar::<f32>().unwrap().sqrt()
        };
        assert!((norm(&far) - 0.5).abs() < 1e-4, "{}", norm(&far));
        assert!((norm(&near) - 0.1131).abs() < 1e-3, "{}", norm(&near));
        assert_eq!(project_frob_balls(&pairs, 0.05).unwrap(), 0);
    }
}
