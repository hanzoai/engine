// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Millisecond pre-eval quantization degeneracy gate (`DegeneracyGate`, `HIP-1518`/`HIP-1519`).
//!
//! Computes exact Cl(4,1) Witt null-cone ratio (`ZIP-0904`), Cayley-Dickson sedenion degeneracy
//! score (`ZIP-0905`), and spectral effective-rank collapse (`ZIP-0903`) over tensor slices in
//! pure Rust before spending GPU evaluation minutes — catching zero-shot `PTQ1_0` (`1.75 bpw`)
//! collapse without BF16-teacher QAT recovery and zero-shot Layer-2 PLE removal failure
//! (`ple_layer_ids = []`).

use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::{
    compute_cayley_dickson_degeneracy, reject_forbidden_quant_format, Cl41GradeEnergies,
    WitnessError,
};

/// Maximum folded Gram matrix dimension for sub-millisecond Jacobi spectral analysis.
const MAX_SPECTRAL_SKETCH_DIM: usize = 32;
const JACOBI_MAX_SWEEPS: usize = 24;
const ZERO_TOL: f32 = 1e-12;
const NORM_EPS: f64 = 1e-12;

/// Permitted canonical quantization formats (strictly excluding retired 2-bit pretenders).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantizationFormat {
    Bf16,
    Nvfp4,
    Q8_0,
    Q4Km,
    /// True ternary `{-1, 0, +1} * d` (`1.75 bpw`, GGML type `143`).
    Ptq1_0,
    /// True 1.58-bit `5-trits/byte` ternary (`1.64..1.69 bpw`).
    Tq1_58,
}

impl QuantizationFormat {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "BF16",
            Self::Nvfp4 => "NVFP4",
            Self::Q8_0 => "Q8_0",
            Self::Q4Km => "Q4_K_M",
            Self::Ptq1_0 => "PTQ1_0",
            Self::Tq1_58 => "TQ1_58",
        }
    }

    /// Parse a quantization format tag, failing closed on retired 2-bit ternary pretenders.
    pub fn from_str_checked(raw: &str) -> Result<Self, WitnessError> {
        reject_forbidden_quant_format(raw)?;
        match raw.trim().to_ascii_lowercase().as_str() {
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            "nvfp4" => Ok(Self::Nvfp4),
            "q8_0" => Ok(Self::Q8_0),
            "q4_k_m" | "q4km" => Ok(Self::Q4Km),
            "ptq1_0" | "ptq1-0" => Ok(Self::Ptq1_0),
            "tq1_58" | "tq1_58_super" => Ok(Self::Tq1_58),
            other => Err(WitnessError::InvalidField {
                field: "quantization_format",
                reason: format!("unsupported quantization format `{other}`"),
            }),
        }
    }
}

/// Configurable thresholds for [`DegeneracyGate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DegeneracyGateConfig {
    /// Maximum allowed Cl(4,1) Witt null-cone alignment ratio in `[0.0, 1.0]`.
    pub max_witt_null_cone_ratio: f64,
    /// Maximum allowed Cayley-Dickson sedenion zero-divisor degeneracy score in `[0.0, 1.0]`.
    pub max_cayley_dickson_degeneracy: f64,
    /// Minimum required normalized effective spectral rank `r_eff / d` in `(0.0, 1.0]`.
    pub min_effective_rank_ratio: f64,
    /// Maximum permitted fraction of exact/near-zero entries before ternary dead-zone collapse.
    pub max_zero_fraction: f64,
    /// Maximum permitted relative L2 quantization drift against a 16-bit BF16 teacher slice.
    pub max_relative_quant_drift: f64,
    /// Minimum preserved PLE transition residual energy ratio (`||cand|| / ||with_ple||`) when
    /// testing PLE-layer removal (`ple_layer_ids = []`) candidates.
    pub min_ple_energy_ratio: f64,
    /// Maximum permitted relative L2 activation divergence on PLE-removal transition checks.
    pub max_ple_activation_drift: f64,
}

impl Default for DegeneracyGateConfig {
    fn default() -> Self {
        Self {
            max_witt_null_cone_ratio: 0.72,
            max_cayley_dickson_degeneracy: 0.45,
            min_effective_rank_ratio: 0.30,
            max_zero_fraction: 0.85,
            max_relative_quant_drift: 0.35,
            min_ple_energy_ratio: 0.25,
            max_ple_activation_drift: 0.40,
        }
    }
}

/// Specific failure reason reported when [`DegeneracyGate`] rejects a tensor slice.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DegeneracyReason {
    EmptyTensor,
    DimensionMismatch { expected: usize, actual: usize },
    NonFiniteValues,
    AllZeroTensor,
    WittNullConeCollapse { ratio: f64, max: f64 },
    CayleyDicksonDegeneracy { score: f64, max: f64 },
    SpectralRankCollapse { effective_rank_ratio: f64, min: f64 },
    ExcessiveSparsity { zero_fraction: f64, max: f64 },
    QuantizationDriftExceeded { relative_l2: f64, max: f64 },
    PleRemovalCollapse { ple_energy_ratio: f64, min: f64 },
    PleActivationDriftExceeded { relative_l2: f64, max: f64 },
}

/// Diagnostic verdict produced in milliseconds by [`DegeneracyGate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DegeneracyVerdict {
    pub passed: bool,
    pub format: QuantizationFormat,
    pub witt_null_cone_ratio: f64,
    pub cayley_dickson_degeneracy: f64,
    pub effective_rank_ratio: f64,
    pub zero_fraction: f64,
    pub relative_quant_drift: Option<f64>,
    pub cl41_grade_energies: Cl41GradeEnergies,
    pub elapsed_us: u64,
    pub reasons: Vec<DegeneracyReason>,
}

/// Fast pure-Rust pre-eval analyzer guarding GPU evaluation slots against collapsed checkpoints.
#[derive(Debug, Clone)]
pub struct DegeneracyGate {
    cfg: DegeneracyGateConfig,
}

impl Default for DegeneracyGate {
    fn default() -> Self {
        Self::new(DegeneracyGateConfig::default())
    }
}

impl DegeneracyGate {
    pub fn new(cfg: DegeneracyGateConfig) -> Self {
        Self { cfg }
    }

    #[inline]
    pub fn config(&self) -> &DegeneracyGateConfig {
        &self.cfg
    }

    /// Analyze a row-major `[rows, cols]` weight or activation slice in milliseconds.
    pub fn analyze_matrix_slice(
        &self,
        matrix: &[f32],
        rows: usize,
        cols: usize,
        format: QuantizationFormat,
        bf16_reference: Option<&[f32]>,
    ) -> DegeneracyVerdict {
        let start = Instant::now();
        let mut reasons = Vec::new();

        if matrix.is_empty() || rows == 0 || cols == 0 {
            reasons.push(DegeneracyReason::EmptyTensor);
            return DegeneracyVerdict {
                passed: false,
                format,
                witt_null_cone_ratio: 1.0,
                cayley_dickson_degeneracy: 1.0,
                effective_rank_ratio: 0.0,
                zero_fraction: 1.0,
                relative_quant_drift: None,
                cl41_grade_energies: Cl41GradeEnergies::zero(),
                elapsed_us: start.elapsed().as_micros() as u64,
                reasons,
            };
        }

        let expected = rows.saturating_mul(cols);
        if matrix.len() != expected {
            reasons.push(DegeneracyReason::DimensionMismatch {
                expected,
                actual: matrix.len(),
            });
            return DegeneracyVerdict {
                passed: false,
                format,
                witt_null_cone_ratio: 1.0,
                cayley_dickson_degeneracy: 1.0,
                effective_rank_ratio: 0.0,
                zero_fraction: 1.0,
                relative_quant_drift: None,
                cl41_grade_energies: Cl41GradeEnergies::zero(),
                elapsed_us: start.elapsed().as_micros() as u64,
                reasons,
            };
        }

        if matrix.iter().any(|v| !v.is_finite()) {
            reasons.push(DegeneracyReason::NonFiniteValues);
            return DegeneracyVerdict {
                passed: false,
                format,
                witt_null_cone_ratio: 1.0,
                cayley_dickson_degeneracy: 1.0,
                effective_rank_ratio: 0.0,
                zero_fraction: 0.0,
                relative_quant_drift: None,
                cl41_grade_energies: Cl41GradeEnergies::zero(),
                elapsed_us: start.elapsed().as_micros() as u64,
                reasons,
            };
        }

        let zero_count = matrix.iter().filter(|&&v| v.abs() <= ZERO_TOL).count();
        let zero_fraction = (zero_count as f64) / (matrix.len() as f64);
        if zero_count == matrix.len() {
            reasons.push(DegeneracyReason::AllZeroTensor);
        } else if zero_fraction > self.cfg.max_zero_fraction {
            reasons.push(DegeneracyReason::ExcessiveSparsity {
                zero_fraction,
                max: self.cfg.max_zero_fraction,
            });
        }

        let cl41_grade_energies =
            Cl41GradeEnergies::from_f32_slice(matrix).unwrap_or_else(|_| Cl41GradeEnergies::zero());
        let witt_null_cone_ratio = compute_witt_null_cone_ratio(matrix);
        if witt_null_cone_ratio > self.cfg.max_witt_null_cone_ratio {
            reasons.push(DegeneracyReason::WittNullConeCollapse {
                ratio: witt_null_cone_ratio,
                max: self.cfg.max_witt_null_cone_ratio,
            });
        }

        let cayley_dickson_degeneracy = compute_cayley_dickson_degeneracy(matrix).unwrap_or(1.0);
        if cayley_dickson_degeneracy > self.cfg.max_cayley_dickson_degeneracy {
            reasons.push(DegeneracyReason::CayleyDicksonDegeneracy {
                score: cayley_dickson_degeneracy,
                max: self.cfg.max_cayley_dickson_degeneracy,
            });
        }

        let effective_rank_ratio = compute_effective_rank_ratio(matrix, rows, cols);
        if effective_rank_ratio < self.cfg.min_effective_rank_ratio {
            reasons.push(DegeneracyReason::SpectralRankCollapse {
                effective_rank_ratio,
                min: self.cfg.min_effective_rank_ratio,
            });
        }

        let relative_quant_drift = bf16_reference.map(|ref_slice| {
            let drift = compute_relative_l2_drift(ref_slice, matrix);
            if drift > self.cfg.max_relative_quant_drift {
                reasons.push(DegeneracyReason::QuantizationDriftExceeded {
                    relative_l2: drift,
                    max: self.cfg.max_relative_quant_drift,
                });
            }
            drift
        });

        DegeneracyVerdict {
            passed: reasons.is_empty(),
            format,
            witt_null_cone_ratio,
            cayley_dickson_degeneracy,
            effective_rank_ratio,
            zero_fraction,
            relative_quant_drift,
            cl41_grade_energies,
            elapsed_us: start.elapsed().as_micros() as u64,
            reasons,
        }
    }

    /// Analyze a candidate TableFree (`ple_layer_ids = []`) checkpoint activation slice against
    /// its PLE-enabled BF16 teacher activation slice to catch zero-shot PLE-removal collapse.
    pub fn analyze_ple_transition(
        &self,
        with_ple_activations: &[f32],
        candidate_activations: &[f32],
        rows: usize,
        cols: usize,
    ) -> DegeneracyVerdict {
        let start = Instant::now();
        let mut verdict = self.analyze_matrix_slice(
            candidate_activations,
            rows,
            cols,
            QuantizationFormat::Bf16,
            None,
        );

        let ref_norm = l2_norm_f32(with_ple_activations);
        let cand_norm = l2_norm_f32(candidate_activations);
        let energy_ratio = if ref_norm <= NORM_EPS {
            0.0
        } else {
            cand_norm / ref_norm
        };
        if energy_ratio < self.cfg.min_ple_energy_ratio {
            verdict.reasons.push(DegeneracyReason::PleRemovalCollapse {
                ple_energy_ratio: energy_ratio,
                min: self.cfg.min_ple_energy_ratio,
            });
        }

        let drift = compute_relative_l2_drift(with_ple_activations, candidate_activations);
        verdict.relative_quant_drift = Some(drift);
        if drift > self.cfg.max_ple_activation_drift {
            verdict
                .reasons
                .push(DegeneracyReason::PleActivationDriftExceeded {
                    relative_l2: drift,
                    max: self.cfg.max_ple_activation_drift,
                });
        }

        verdict.passed = verdict.reasons.is_empty();
        verdict.elapsed_us = start.elapsed().as_micros() as u64;
        verdict
    }
}

/// Cl(4,1) conformal signature `(+, +, +, +, -)` Witt null-cone proximity ratio in `[0.0, 1.0]`.
///
/// For each 5-tuple `v = (v0, v1, v2, v3, v4)`, `Q(v) = v0^2 + v1^2 + v2^2 + v3^2 - v4^2`
/// vanishes on the Witt null cone (`1.0`). Healthy non-degenerate tensors keep `|Q(v)| / E(v)`
/// bounded away from zero.
pub(crate) fn compute_witt_null_cone_ratio(slice: &[f32]) -> f64 {
    let chunks = slice.len() / 5;
    if chunks == 0 {
        return 1.0;
    }
    let mut sum = 0.0f64;
    for c in 0..chunks {
        let base = c * 5;
        let p = f64::from(slice[base]).powi(2)
            + f64::from(slice[base + 1]).powi(2)
            + f64::from(slice[base + 2]).powi(2)
            + f64::from(slice[base + 3]).powi(2);
        let n = f64::from(slice[base + 4]).powi(2);
        let energy = p + n;
        if energy <= NORM_EPS {
            sum += 1.0;
        } else {
            let q = (p - n).abs();
            sum += 1.0 - (q / energy);
        }
    }
    (sum / (chunks as f64)).clamp(0.0, 1.0)
}

fn l2_norm_f32(slice: &[f32]) -> f64 {
    slice
        .iter()
        .map(|&v| {
            let x = f64::from(v);
            x * x
        })
        .sum::<f64>()
        .sqrt()
}

fn compute_relative_l2_drift(reference: &[f32], candidate: &[f32]) -> f64 {
    if reference.len() != candidate.len() || reference.is_empty() {
        return f64::INFINITY;
    }
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&r, &c) in reference.iter().zip(candidate.iter()) {
        if !r.is_finite() || !c.is_finite() {
            return f64::INFINITY;
        }
        let rd = f64::from(r);
        let cd = f64::from(c);
        diff_sq += (rd - cd).powi(2);
        ref_sq += rd * rd;
    }
    if ref_sq <= NORM_EPS {
        if diff_sq <= NORM_EPS {
            0.0
        } else {
            f64::INFINITY
        }
    } else {
        (diff_sq / ref_sq).sqrt()
    }
}

/// Normalized spectral effective rank `exp(H(lambda)) / d` via deterministic folded Gram sketch
/// (`d <= 32`) + symmetric Jacobi eigendecomposition.
fn compute_effective_rank_ratio(matrix: &[f32], rows: usize, cols: usize) -> f64 {
    let min_dim = rows.min(cols);
    if min_dim == 0 {
        return 0.0;
    }
    if min_dim == 1 {
        let energy = l2_norm_f32(matrix);
        return if energy > NORM_EPS { 1.0 } else { 0.0 };
    }

    let d = min_dim.min(MAX_SPECTRAL_SKETCH_DIM);
    let inner = rows.max(cols).min(MAX_SPECTRAL_SKETCH_DIM * 4);
    let transpose = cols < rows;

    // Fold matrix deterministically into a compact [d, inner] sketch with alternating signs to
    // avoid artificial cancellation across periodic rows.
    let mut sketch = vec![0.0f64; d * inner];
    for r in 0..rows {
        let row_slice = &matrix[r * cols..(r + 1) * cols];
        for (c, &val) in row_slice.iter().enumerate() {
            let (si, sj) = if transpose {
                (c % d, r % inner)
            } else {
                (r % d, c % inner)
            };
            let sign = if ((r / d) ^ (c / inner)) & 1 == 1 {
                -1.0
            } else {
                1.0
            };
            sketch[si * inner + sj] += sign * f64::from(val);
        }
    }

    // Build symmetric d x d Gram matrix G = sketch * sketch^T.
    let mut gram = vec![0.0f64; d * d];
    for i in 0..d {
        let ri = &sketch[i * inner..(i + 1) * inner];
        for j in i..d {
            let rj = &sketch[j * inner..(j + 1) * inner];
            let dot: f64 = ri.iter().zip(rj.iter()).map(|(&a, &b)| a * b).sum();
            gram[i * d + j] = dot;
            gram[j * d + i] = dot;
        }
    }

    let eigenvalues = jacobi_symmetric_eigenvalues(&mut gram, d);
    let total: f64 = eigenvalues.iter().filter(|&&v| v > NORM_EPS).sum();
    if total <= NORM_EPS {
        return 0.0;
    }

    let mut entropy = 0.0f64;
    for &ev in &eigenvalues {
        if ev > NORM_EPS {
            let p = ev / total;
            entropy -= p * p.ln();
        }
    }
    let eff_rank = entropy.exp();
    (eff_rank / (d as f64)).clamp(0.0, 1.0)
}

fn jacobi_symmetric_eigenvalues(a: &mut [f64], n: usize) -> Vec<f64> {
    for _ in 0..JACOBI_MAX_SWEEPS {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= 1e-13 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r * n + p];
                    let arq = a[r * n + q];
                    let new_rp = c * arp - s * arq;
                    let new_rq = s * arp + c * arq;
                    a[r * n + p] = new_rp;
                    a[p * n + r] = new_rp;
                    a[r * n + q] = new_rq;
                    a[q * n + r] = new_rq;
                }
            }
        }
        if max_off <= 1e-12 {
            break;
        }
    }
    (0..n).map(|i| a[i * n + i].max(0.0)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo_orthogonal_matrix(rows: usize, cols: usize) -> Vec<f32> {
        // Deterministic well-conditioned full-rank matrix using orthogonal DCT-like basis.
        let mut out = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                let angle = std::f64::consts::PI * ((r as f64) + 0.5) * ((c as f64) + 0.5)
                    / (cols.max(rows) as f64);
                let v =
                    (angle.cos() * 0.75 + (angle * 1.7 + (r as f64) * 0.31).sin() * 0.25) as f32;
                out.push(v);
            }
        }
        out
    }

    #[test]
    fn healthy_bf16_and_qat_recovered_ptq1_0_pass_in_milliseconds() {
        let gate = DegeneracyGate::default();
        let bf16 = pseudo_orthogonal_matrix(32, 64);

        let v_bf16 = gate.analyze_matrix_slice(&bf16, 32, 64, QuantizationFormat::Bf16, None);
        assert!(v_bf16.passed, "healthy BF16 failed: {:?}", v_bf16.reasons);
        assert!(v_bf16.effective_rank_ratio > 0.65);
        assert!(v_bf16.elapsed_us < 50_000, "took {} us", v_bf16.elapsed_us);

        // Simulate QAT-recovered PTQ1_0 (1.75 bpw) with small residual error around BF16 teacher.
        let qat_ptq: Vec<f32> = bf16
            .iter()
            .enumerate()
            .map(|(i, &w)| {
                let jitter = if i % 3 == 0 { 0.04 } else { -0.03 };
                w + jitter
            })
            .collect();
        let v_qat =
            gate.analyze_matrix_slice(&qat_ptq, 32, 64, QuantizationFormat::Ptq1_0, Some(&bf16));
        assert!(
            v_qat.passed,
            "QAT-recovered PTQ1_0 failed: {:?}",
            v_qat.reasons
        );
    }

    #[test]
    fn catches_zero_shot_ptq1_0_collapse_and_witt_null_cone_degeneracy() {
        let gate = DegeneracyGate::default();
        let bf16 = pseudo_orthogonal_matrix(32, 64);

        // Simulate collapsed zero-shot PTQ1_0: rank-1 dead-zone ternary collapse (92% zeros + constant spikes).
        let mut collapsed = vec![0.0f32; 32 * 64];
        for r in 0..32 {
            collapsed[r * 64] = 1.0;
            collapsed[r * 64 + 1] = 1.0;
        }
        let v =
            gate.analyze_matrix_slice(&collapsed, 32, 64, QuantizationFormat::Ptq1_0, Some(&bf16));
        assert!(!v.passed, "collapsed zero-shot PTQ1_0 must be rejected");
        assert!(
            v.reasons
                .iter()
                .any(|r| matches!(r, DegeneracyReason::SpectralRankCollapse { .. })),
            "expected spectral rank collapse, got {:?}",
            v.reasons
        );
        assert!(
            v.reasons
                .iter()
                .any(|r| matches!(r, DegeneracyReason::ExcessiveSparsity { .. })),
            "expected excessive sparsity, got {:?}",
            v.reasons
        );
        assert!(
            v.reasons
                .iter()
                .any(|r| matches!(r, DegeneracyReason::QuantizationDriftExceeded { .. })),
            "expected quantization drift violation, got {:?}",
            v.reasons
        );

        // Explicit Cl(4,1) Witt null-cone vector: v0^2+v1^2+v2^2+v3^2 == v4^2 => Q(v) == 0.
        let mut null_cone = Vec::with_capacity(160);
        for _ in 0..32 {
            null_cone.extend_from_slice(&[1.0f32, 1.0, 1.0, 1.0, 2.0]);
        }
        let v_null =
            gate.analyze_matrix_slice(&null_cone, 16, 10, QuantizationFormat::Ptq1_0, None);
        assert!(!v_null.passed);
        assert!(v_null.witt_null_cone_ratio > 0.99);
        assert!(v_null
            .reasons
            .iter()
            .any(|r| matches!(r, DegeneracyReason::WittNullConeCollapse { .. })));
    }

    #[test]
    fn catches_zero_shot_ple_layer_removal_collapse() {
        let gate = DegeneracyGate::default();
        let with_ple = pseudo_orthogonal_matrix(16, 32);

        // Zero-shot PLE removal (`ple_layer_ids = []` without Stage-1 KL distillation) collapses
        // activation energy and diverges wildly from the PLE-enabled teacher.
        let collapsed_no_ple: Vec<f32> = with_ple.iter().map(|&v| v * 0.05).collect();
        let verdict = gate.analyze_ple_transition(&with_ple, &collapsed_no_ple, 16, 32);
        assert!(!verdict.passed);
        assert!(verdict
            .reasons
            .iter()
            .any(|r| matches!(r, DegeneracyReason::PleRemovalCollapse { .. })));
        assert!(verdict
            .reasons
            .iter()
            .any(|r| matches!(r, DegeneracyReason::PleActivationDriftExceeded { .. })));

        // Distilled TableFree student closely matching teacher activations passes.
        let distilled: Vec<f32> = with_ple.iter().map(|&v| v * 0.98).collect();
        let pass_verdict = gate.analyze_ple_transition(&with_ple, &distilled, 16, 32);
        assert!(
            pass_verdict.passed,
            "distilled PLE transition should pass: {:?}",
            pass_verdict.reasons
        );
    }

    #[test]
    fn rejects_retired_2bit_pretender_formats() {
        for bad in ["mlx-2bit", "PQ2_0", "Q2_0"] {
            assert!(matches!(
                QuantizationFormat::from_str_checked(bad),
                Err(WitnessError::ForbiddenQuantizationFormat(_))
            ));
        }
        assert_eq!(
            QuantizationFormat::from_str_checked("PTQ1_0").unwrap(),
            QuantizationFormat::Ptq1_0
        );
    }
}
