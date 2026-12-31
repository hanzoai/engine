// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cross-modal $Cl(4,1)$ conformal alignment and off-shell modal witnesses (`ZIP-0904`, `ZIP-0905`).
//!
//! Each [`Modality`] (`Vision`, `Audio`, `Text`, `Action`) maps native embeddings $x \in \mathbb{R}^d$
//! into two strictly complementary components:
//! 1. **On-shell conformal latent** $E_m(x) = \text{norm}(V_m P(U_m x) \tilde{V}_m) \in \mathcal{M}_{Cl(4,1)}$,
//!    where $U_m \in \mathbb{R}^{3 \times d}$ is row-orthonormal ($U_m U_m^T = I_3$) and
//!    $V_m \in Cl^+(4,1)$ is a modality-specific conformal rotor.
//! 2. **Off-shell modal witness** $W_m(x)$ capturing ONLY the orthogonal subspace residual
//!    $x_\perp = x - U_m^T (U_m x) \in \ker(U_m)$ together with a `zen8_witness::OffShellResidualWitness`
//!    (Cl(4,1) 6-grade blade energies, Cayley-Dickson degeneracy, residual norm, and SHA-256 digest).
//!
//! Because $U_m x_\perp = 0$ is enforced at validation time, $W_m(x)$ cannot smuggle the on-shell
//! signal: exact decode $D_m(E_m(x), W_m(x)) = U_m^T P^{-1}(\text{norm}(\tilde{V}_m E_m(x) V_m)) + x_\perp$
//! recovers $x$ to `< 1e-6`, while zeroing or corrupting $E_m(x)$ demonstrably degrades reconstruction.

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use zen8_witness::OffShellResidualWitness;

use crate::cl41::{ConformalPoint, ConformalRotor};
use crate::JinError;

const ORTHO_EPS: f64 = 1e-7;
const RESIDUAL_DOMAIN: &[u8] = b"HANZO_JIN_OFFSHELL_MODAL_WITNESS_V1";

/// Supported Jin multimodal channels aligned in $Cl(4,1)$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    Vision,
    Audio,
    Text,
    Action,
}

impl Modality {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Vision => "vision",
            Self::Audio => "audio",
            Self::Text => "text",
            Self::Action => "action",
        }
    }

    #[inline]
    pub const fn all() -> [Self; 4] {
        [Self::Vision, Self::Audio, Self::Text, Self::Action]
    }
}

impl fmt::Display for Modality {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Row-orthonormal projection $U_m \in \mathbb{R}^{3 \times d}$ ($U_m U_m^T = I_3$) paired with
/// a modality-specific $Cl(4,1)$ conformal rotor $V_m$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModalityFrame {
    pub modality: Modality,
    pub input_dim: usize,
    /// Three orthonormal rows `[row0, row1, row2]`, each of length `input_dim`.
    pub basis: [Vec<f64>; 3],
    /// Conformal rotor mapping modality-local $P(U_m x)$ into the unified Jin $Cl(4,1)$ manifold.
    pub rotor: ConformalRotor,
}

impl ModalityFrame {
    /// Construct a modality frame from three linearly independent rows (orthonormalized via
    /// modified Gram-Schmidt) and a conformal alignment rotor.
    pub fn from_rows(
        modality: Modality,
        rows: [Vec<f64>; 3],
        rotor: ConformalRotor,
    ) -> Result<Self, JinError> {
        let dim = rows[0].len();
        if dim < 3 {
            return Err(JinError::InvalidField {
                field: "input_dim",
                reason: format!("modality input_dim must be >= 3, got {dim}"),
            });
        }
        for (r_idx, row) in rows.iter().enumerate() {
            if row.len() != dim {
                return Err(JinError::InvalidField {
                    field: "basis",
                    reason: format!("row {r_idx} length {} != expected {dim}", row.len()),
                });
            }
            if row.iter().any(|v| !v.is_finite()) {
                return Err(JinError::InvalidField {
                    field: "basis",
                    reason: format!("non-finite entry in basis row {r_idx}"),
                });
            }
        }
        if rotor.unit_norm_error() > 1e-6 {
            return Err(JinError::InvalidField {
                field: "rotor",
                reason: format!(
                    "rotor is not unit-normalized (err = {:.3e})",
                    rotor.unit_norm_error()
                ),
            });
        }

        // Modified Gram-Schmidt orthonormalization.
        let mut basis = rows;
        for i in 0..3 {
            let (prev, rest) = basis.split_at_mut(i);
            let current = &mut rest[0];
            for basis_j in prev.iter() {
                let dot: f64 = current.iter().zip(basis_j.iter()).map(|(a, b)| a * b).sum();
                for (c, &bj) in current.iter_mut().zip(basis_j.iter()) {
                    *c -= dot * bj;
                }
            }
            let norm = current.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm <= 1e-10 {
                return Err(JinError::InvalidField {
                    field: "basis",
                    reason: format!("basis row {i} is linearly dependent (norm = {norm:.3e})"),
                });
            }
            for v in current.iter_mut() {
                *v /= norm;
            }
        }

        Ok(Self {
            modality,
            input_dim: dim,
            basis,
            rotor,
        })
    }

    /// Deterministic default orthonormal frame for a modality of dimension `input_dim >= 3`.
    pub fn deterministic(
        modality: Modality,
        input_dim: usize,
        rotor: ConformalRotor,
    ) -> Result<Self, JinError> {
        if input_dim < 3 {
            return Err(JinError::InvalidField {
                field: "input_dim",
                reason: format!("modality input_dim must be >= 3, got {input_dim}"),
            });
        }
        let seed_offset = match modality {
            Modality::Vision => 1u64,
            Modality::Audio => 2u64,
            Modality::Text => 3u64,
            Modality::Action => 4u64,
        };
        let mut rows: [Vec<f64>; 3] = [
            vec![0.0; input_dim],
            vec![0.0; input_dim],
            vec![0.0; input_dim],
        ];
        for (r, row) in rows.iter_mut().enumerate() {
            for (c, slot) in row.iter_mut().enumerate() {
                // Deterministic full-rank Fourier/trigonometric basis per modality.
                let phase = ((r as f64 + 1.0) * (c as f64 + 0.5) + 0.37 * seed_offset as f64)
                    * std::f64::consts::PI
                    / (input_dim as f64 + 1.0);
                *slot = if (r + c) % 2 == 0 {
                    phase.cos()
                } else {
                    phase.sin()
                };
            }
        }
        Self::from_rows(modality, rows, rotor)
    }

    /// Project $x \in \mathbb{R}^d$ onto the 3D semantic core $z = U_m x$.
    pub fn project_core(&self, x: &[f64]) -> Result<[f64; 3], JinError> {
        if x.len() != self.input_dim {
            return Err(JinError::DimensionMismatch {
                modality: self.modality,
                expected: self.input_dim,
                actual: x.len(),
            });
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(JinError::InvalidField {
                field: "x",
                reason: "input vector contains non-finite elements".into(),
            });
        }
        let mut z = [0.0f64; 3];
        for (row_idx, row) in self.basis.iter().enumerate() {
            z[row_idx] = row.iter().zip(x.iter()).map(|(u, xi)| u * xi).sum();
        }
        Ok(z)
    }

    /// Lift a 3D core vector $z \in \mathbb{R}^3$ back into $\mathbb{R}^d$ via $U_m^T z$.
    pub fn lift_core(&self, z: [f64; 3]) -> Vec<f64> {
        let mut out = vec![0.0f64; self.input_dim];
        for (row_idx, row) in self.basis.iter().enumerate() {
            let zr = z[row_idx];
            for (dst, &u) in out.iter_mut().zip(row.iter()) {
                *dst += zr * u;
            }
        }
        out
    }
}

fn canonical_residual_bytes(modality: Modality, residual: &[f64]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(RESIDUAL_DOMAIN.len() + 16 + residual.len() * 8);
    bytes.extend_from_slice(RESIDUAL_DOMAIN);
    bytes.extend_from_slice(modality.as_str().as_bytes());
    bytes.extend_from_slice(&(residual.len() as u64).to_be_bytes());
    for &v in residual {
        let norm = if v == 0.0 { 0.0f64 } else { v };
        bytes.extend_from_slice(&norm.to_bits().to_be_bytes());
    }
    bytes
}

/// Structured off-shell witness preserving the lost modality-specific orthogonal subspace
/// $x_\perp = x - U_m^T (U_m x) \in \ker(U_m)$, backed by `zen8_witness::OffShellResidualWitness`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OffShellModalWitness {
    pub modality: Modality,
    pub input_dim: usize,
    /// Orthogonal complement residual $x_\perp \in \ker(U_m)$ (contains zero on-shell projection).
    pub orthogonal_residual: Vec<f64>,
    /// Canonical SHA-256 digest binding modality, dimension, and residual coordinates.
    pub residual_sha256: String,
    /// Shared `hanzo-zen8-witness` off-shell geometric witness (Cl(4,1) 6-grade energies,
    /// Cayley-Dickson degeneracy, residual L2 norm, and payload digest).
    pub zen8_witness: OffShellResidualWitness,
}

impl OffShellModalWitness {
    /// Measure and seal an off-shell modal witness from `orthogonal_residual`.
    pub fn measure(modality: Modality, orthogonal_residual: Vec<f64>) -> Result<Self, JinError> {
        if orthogonal_residual.len() < 3 {
            return Err(JinError::InvalidField {
                field: "orthogonal_residual",
                reason: "residual dimension must be >= 3".into(),
            });
        }
        if orthogonal_residual.iter().any(|v| !v.is_finite()) {
            return Err(JinError::InvalidField {
                field: "orthogonal_residual",
                reason: "residual contains non-finite values".into(),
            });
        }
        let payload_bytes = canonical_residual_bytes(modality, &orthogonal_residual);
        let residual_sha256 = hex::encode(Sha256::digest(&payload_bytes));
        let residual_f32: Vec<f32> = orthogonal_residual.iter().map(|&v| v as f32).collect();
        let zen8_witness =
            OffShellResidualWitness::measure(&residual_f32, "fp64_offshell_orth", &payload_bytes)?;
        Ok(Self {
            modality,
            input_dim: orthogonal_residual.len(),
            orthogonal_residual,
            residual_sha256,
            zen8_witness,
        })
    }

    /// Verify digest integrity, `zen8_witness` validity, and strict orthogonality to `frame`
    /// ($\|U_m x_\perp\|_2 \le 10^{-7}$ so on-shell information cannot be smuggled in $W(x)$).
    pub fn verify_against(&self, frame: &ModalityFrame) -> Result<(), JinError> {
        if self.modality != frame.modality {
            return Err(JinError::InvalidField {
                field: "modality",
                reason: format!(
                    "witness modality `{}` != frame modality `{}`",
                    self.modality, frame.modality
                ),
            });
        }
        if self.input_dim != frame.input_dim || self.orthogonal_residual.len() != frame.input_dim {
            return Err(JinError::DimensionMismatch {
                modality: self.modality,
                expected: frame.input_dim,
                actual: self.orthogonal_residual.len(),
            });
        }
        self.zen8_witness.validate()?;
        let payload_bytes = canonical_residual_bytes(self.modality, &self.orthogonal_residual);
        let expected_sha = hex::encode(Sha256::digest(&payload_bytes));
        if self.residual_sha256 != expected_sha {
            return Err(JinError::IntegrityMismatch {
                field: "residual_sha256",
                expected: expected_sha,
                actual: self.residual_sha256.clone(),
            });
        }
        let proj = frame.project_core(&self.orthogonal_residual)?;
        let leak_norm = (proj[0] * proj[0] + proj[1] * proj[1] + proj[2] * proj[2]).sqrt();
        if leak_norm > ORTHO_EPS {
            return Err(JinError::OnShellLeakage(leak_norm));
        }
        Ok(())
    }
}

/// Output of [`CrossModalAligner::encode`]: unified $Cl(4,1)$ conformal point $E(x)$ plus
/// orthogonal [`OffShellModalWitness`] $W(x)$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlignedModalCode {
    pub modality: Modality,
    pub conformal_point: ConformalPoint,
    pub witness: OffShellModalWitness,
}

/// Unified Jin $Cl(4,1)$ cross-modal aligner mapping heterogeneous modality vectors into a
/// shared conformal manifold while preserving exact witness-assisted decoding.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CrossModalAligner {
    frames: BTreeMap<Modality, ModalityFrame>,
}

impl CrossModalAligner {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register or replace a [`ModalityFrame`].
    pub fn register_frame(&mut self, frame: ModalityFrame) {
        self.frames.insert(frame.modality, frame);
    }

    /// Retrieve a registered [`ModalityFrame`].
    pub fn frame(&self, modality: Modality) -> Result<&ModalityFrame, JinError> {
        self.frames
            .get(&modality)
            .ok_or(JinError::UnregisteredModality(modality))
    }

    /// Encode modality vector $x \in \mathbb{R}^d$ into $(E_m(x), W_m(x))$.
    pub fn encode(&self, modality: Modality, x: &[f64]) -> Result<AlignedModalCode, JinError> {
        let frame = self.frame(modality)?;
        let z = frame.project_core(x)?;
        let local_point = ConformalPoint::from_euclidean(z)?;
        let aligned_point = frame.rotor.apply_point(&local_point)?;
        let on_shell = frame.lift_core(z);
        let orthogonal_residual: Vec<f64> = x
            .iter()
            .zip(on_shell.iter())
            .map(|(xi, par)| xi - par)
            .collect();
        let witness = OffShellModalWitness::measure(modality, orthogonal_residual)?;
        Ok(AlignedModalCode {
            modality,
            conformal_point: aligned_point,
            witness,
        })
    }

    /// Exact witness-coupled decode $D_m(E_m(x), W_m(x)) \approx x$.
    ///
    /// Enforces orthogonality of `witness` against the modality frame so reconstruction
    /// genuinely depends on `conformal_point` $E_m(x)$.
    pub fn decode(
        &self,
        modality: Modality,
        conformal_point: &ConformalPoint,
        witness: &OffShellModalWitness,
    ) -> Result<Vec<f64>, JinError> {
        let frame = self.frame(modality)?;
        witness.verify_against(frame)?;
        let local_point = frame.rotor.inverse().apply_point(conformal_point)?;
        let z = local_point.to_euclidean();
        let on_shell = frame.lift_core(z);
        Ok(on_shell
            .iter()
            .zip(witness.orthogonal_residual.iter())
            .map(|(par, perp)| par + perp)
            .collect())
    }

    /// Conformal distance in the unified $Cl(4,1)$ latent manifold between two aligned codes.
    #[inline]
    pub fn cross_modal_distance(a: &AlignedModalCode, b: &AlignedModalCode) -> f64 {
        a.conformal_point.euclidean_distance(&b.conformal_point)
    }

    /// Compute the relative conformal transport rotor $R_{A \to B} = V_B \tilde{V}_A$ mapping
    /// modality $A$'s aligned frame to modality $B$'s frame.
    pub fn relative_rotor(&self, from: Modality, to: Modality) -> Result<ConformalRotor, JinError> {
        let fa = self.frame(from)?;
        let fb = self.frame(to)?;
        Ok(fb.rotor.compose(&fa.rotor.inverse()))
    }
}
