// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust **Jin** multimodal conformal geometric substrate for `hanzo-engine`.
//!
//! Implements Jin's unified multimodal latent geometry and simplicial cross-modal compatibility
//! primitives without external ML runtime or Python dependencies:
//! - **Cross-Modal $Cl(4,1)$ Conformal Alignment (`ZIP-0904`, `ZIP-0905`)**: Full 32-component
//!   Clifford algebra $Cl(4,1)$ with null basis $(e_\infty, e_0)$, horosphere points
//!   $P(x) = x + \frac{1}{2}\|x\|^2 e_\infty + e_0$, exact even versors (`ConformalRotor`)
//!   preserving conformal inner products across translation, rotation, and dilation, and
//!   `CrossModalAligner` pairing on-shell conformal codes $E(x)$ with orthogonal
//!   `OffShellModalWitness` residuals (`zen8_witness::OffShellResidualWitness`) so
//!   $D(E(x), W(x)) \approx x$ to `< 1e-6` with genuine $E(x)$-coupling.
//! - **Modal Horn Filling (`ZIP-0906`)**: `ModalHorn2` checks two compatibility faces across
//!   three modalities (e.g. `Audio <-> Text` and `Text <-> Vision`) and either synthesizes a
//!   coherent `ModalFiller` or returns a structured `ModalObstruction` when triangle or cocycle
//!   holonomy compatibility fails.
//!
//! Standards alignment:
//! - Open mathematical primitives: Zoo `ZIP-0903`–`ZIP-0909` (`ZIP-0904`, `ZIP-0905`, `ZIP-0906`).
//! - Hanzo ML framework / Engine / Bench runtime: `HIP-1518`–`HIP-1521`.

#![deny(warnings)]

pub mod aligner;
pub mod cl41;
pub mod horn;
pub mod mondrian_aci;

pub use aligner::{
    AlignedModalCode, CrossModalAligner, Modality, ModalityFrame, OffShellModalWitness,
};
pub use cl41::{Cl41Multivector, ConformalPoint, ConformalRotor, CL41_DIM};
pub use horn::{
    HornFillOutcome, ModalEdgeConstraint, ModalFiller, ModalHorn2, ModalObstruction,
    ObstructionKind,
};
pub use mondrian_aci::{
    ConformalGateVerdict, MondrianAciConfig, MondrianAciGate, MondrianClassStats,
    MondrianGateDecision, StaticSplitConformalGate, UiActionClass, VisualShiftSignal,
    DEFAULT_GAMMA_FAST, DEFAULT_GAMMA_SLOW, DESTRUCTIVE_REVIEW_GATE_MS,
};

/// Typed errors across Jin $Cl(4,1)$ conformal geometry, cross-modal alignment, and horn filling.
#[derive(Debug, thiserror::Error)]
pub enum JinError {
    #[error("invalid field `{field}`: {reason}")]
    InvalidField { field: &'static str, reason: String },
    #[error("dimension mismatch for modality `{modality}`: expected {expected}, got {actual}")]
    DimensionMismatch {
        modality: Modality,
        expected: usize,
        actual: usize,
    },
    #[error("modality `{0}` is not registered in aligner")]
    UnregisteredModality(Modality),
    #[error("conformal projective weight is degenerate ({0}); point cannot be normalized")]
    DegenerateConformalWeight(f64),
    #[error(
        "off-shell witness violates orthogonality to on-shell projection (leak norm = {0:.3e})"
    )]
    OnShellLeakage(f64),
    #[error("integrity mismatch on `{field}`: expected {expected}, got {actual}")]
    IntegrityMismatch {
        field: &'static str,
        expected: String,
        actual: String,
    },
    #[error("zen8 witness error: {0}")]
    Witness(#[from] zen8_witness::WitnessError),
}
