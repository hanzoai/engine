// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust **Sekai** interactive world geometry, off-shell physics residual witnesses, and
//! multi-agent epistemic world society substrate for `hanzo-engine`.
//!
//! Orthogonal to `hanzo-jin-conformal` and reusing `hanzo-zen8-witness` witness primitives:
//! - **Hypergeometric Conformal CSG/SDF World Geometry (`ZIP-0904`)**:
//!   Dual conformal balls $S = P(c) - \frac{1}{2}r^2 e_\infty$ with exact signed distance from
//!   the $Cl(4,1)$ conformal inner product, exact CSG AST (`Ball`, `Union`, `Intersect`, `Diff`,
//!   `Complement`, `SmoothUnion`), conformal versor scene transforms preserving exact containment
//!   and bit-exact De Morgan duality (`~(A U B) == (~A) n (~B)` with `0.0` error), and
//!   [`BlindSpotScanner`] synthesizing bridge balls to close uncovered regions.
//! - **Off-Shell Physics/State Residual Witnesses (`ZIP-0905`)**:
//!   [`WorldStateWitness`] and [`WorldReplayLog`] capture non-conservative / lossy tick residuals
//!   wrapped in `zen8_witness::OffShellResidualWitness` so causal auditing and reversible replay
//!   reconstruct exact pre-step world state.
//! - **Multi-Agent Epistemic World Society (`ZIP-0908`)**:
//!   [`SekaiAgent`]s equipped with orthogonal [`EpistemicLens`]es (`Formalist`, `Geometer`,
//!   `Empiricist`, `Obstructionist`) inhabit a shared [`SekaiWorld`], exchange back-translated
//!   hypotheses with lossless provenance without mutating [`BaseWorldRules`], and derive emergent
//!   world-state discoveries unreachable by any single agent alone.
//!
//! Standards alignment:
//! - Open mathematical primitives: Zoo `ZIP-0903`–`ZIP-0909` (`ZIP-0904`, `ZIP-0905`, `ZIP-0908`).
//! - Hanzo ML framework / Engine / Bench runtime: `HIP-1518`–`HIP-1521`.

#![deny(warnings)]

pub mod csg;
pub mod society;
pub mod witness;

pub use csg::{
    BlindSpotReport, BlindSpotScanConfig, BlindSpotScanner, ConformalBall, ConformalPoint3,
    CsgNode, WorldTransform,
};
pub use society::{
    BackTranslatedHypothesis, BaseWorldRules, EmergentDiscovery, EpistemicLens, SekaiAgent,
    SekaiWorld, SocietyRoundReport, WorldClaim, WorldHypothesis,
};
pub use witness::{
    WorldEntityState, WorldPhysicsConfig, WorldReplayLog, WorldStateWitness, WorldTickState,
};

/// Typed errors across Sekai conformal CSG geometry, physics witnesses, and epistemic society.
#[derive(Debug, thiserror::Error)]
pub enum SekaiError {
    #[error("invalid field `{field}`: {reason}")]
    InvalidField { field: &'static str, reason: String },
    #[error("integrity mismatch on `{field}`: expected {expected}, got {actual}")]
    IntegrityMismatch {
        field: &'static str,
        expected: String,
        actual: String,
    },
    #[error("state entity count mismatch: expected {expected}, got {actual}")]
    EntityCountMismatch { expected: usize, actual: usize },
    #[error("tick continuity violation: expected tick {expected}, got {actual}")]
    TickMismatch { expected: u64, actual: u64 },
    #[error("base world rules mutation detected: expected {expected}, got {actual}")]
    BaseRulesMutated { expected: String, actual: String },
    #[error("zen8 witness error: {0}")]
    Witness(#[from] zen8_witness::WitnessError),
}
