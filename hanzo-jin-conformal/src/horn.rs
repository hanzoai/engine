// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Simplicial modal 2-horn filling and honest obstruction detection (`ZIP-0906`, `HIP-1518`).
//!
//! Given a partial 2-horn $\Lambda^2_1$ across three distinct modalities $(A, B, C)$—for example
//! `Audio <-> Text` and `Text <-> Vision`—[`ModalHorn2`] either:
//! - constructs a coherent [`ModalFiller`] satisfying conformal boundary and cocycle bounds, OR
//! - returns a structured [`ModalObstruction`] diagnosing exact edge, triangle, or holonomy
//!   incompatibility without hallucinating a filler.

use serde::{Deserialize, Serialize};

use crate::aligner::Modality;
use crate::cl41::{ConformalPoint, ConformalRotor};
use crate::JinError;

/// Compatibility constraint along a 1-simplex (edge) between two modalities `from -> to`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ModalEdgeConstraint {
    pub from: Modality,
    pub to: Modality,
    /// Conformal transport rotor $R_{\text{from} \to \text{to}} \in Cl^+(4,1)$.
    pub transport: ConformalRotor,
    /// Maximum allowed conformal Euclidean distance residual after transport.
    pub max_error: f64,
}

impl ModalEdgeConstraint {
    pub fn new(
        from: Modality,
        to: Modality,
        transport: ConformalRotor,
        max_error: f64,
    ) -> Result<Self, JinError> {
        if from == to {
            return Err(JinError::InvalidField {
                field: "edge_modalities",
                reason: format!("edge endpoints must be distinct, got `{from}` twice"),
            });
        }
        if !max_error.is_finite() || max_error < 0.0 {
            return Err(JinError::InvalidField {
                field: "max_error",
                reason: format!("max_error must be finite and >= 0, got {max_error}"),
            });
        }
        if transport.unit_norm_error() > 1e-6 {
            return Err(JinError::InvalidField {
                field: "transport",
                reason: format!(
                    "transport rotor not unit-normalized (err = {:.3e})",
                    transport.unit_norm_error()
                ),
            });
        }
        Ok(Self {
            from,
            to,
            transport,
            max_error,
        })
    }

    /// Evaluate the conformal transport residual $d(R_{\text{from} \to \text{to}}(p_{\text{from}}), p_{\text{to}})$.
    pub fn residual(
        &self,
        p_from: &ConformalPoint,
        p_to: &ConformalPoint,
    ) -> Result<f64, JinError> {
        let mapped = self.transport.apply_point(p_from)?;
        Ok(mapped.euclidean_distance(p_to))
    }
}

/// Classification of an honest simplicial 2-horn obstruction (`ZIP-0906`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObstructionKind {
    /// One of the supplied horn edges itself violates its conformal boundary bound.
    HornEdgeViolation,
    /// Closing face distance exceeds the required compatibility budget or violates triangle bounds.
    TriangleBoundViolation,
    /// The composite transport $R_{B \to C} \circ R_{A \to B}$ disagrees with the direct
    /// constraint $R_{A \to C}$ beyond the cocycle holonomy tolerance.
    CocycleHolonomyObstruction,
}

/// Structured obstruction emitted whenever a modal 2-horn admits no coherent filler.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModalObstruction {
    pub kind: ObstructionKind,
    pub modalities: [Modality; 3],
    pub offending_edge: (Modality, Modality),
    pub measured_defect: f64,
    pub tolerance: f64,
    pub reason: String,
}

/// Coherent 2-simplex filler closing a [`ModalHorn2`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModalFiller {
    pub modalities: [Modality; 3],
    /// Completed conformal embeddings for `(A, B, C)` in the unified $Cl(4,1)$ manifold.
    pub point_a: ConformalPoint,
    pub point_b: ConformalPoint,
    pub point_c: ConformalPoint,
    /// Closing face transport $R_{A \to C}$ (composite $R_{B \to C} \circ R_{A \to B}$ or verified direct).
    pub closing_transport: ConformalRotor,
    /// Residual on edge `A <-> B`.
    pub edge_ab_residual: f64,
    /// Residual on edge `B <-> C`.
    pub edge_bc_residual: f64,
    /// Residual on closing face `A <-> C`.
    pub closing_ac_residual: f64,
    /// Cocycle holonomy discrepancy $d((R_{B\to C} \circ R_{A\to B})(p_A), R_{A\to C}(p_A))$.
    pub cocycle_holonomy_defect: f64,
}

/// Outcome of attempting to fill a modal 2-horn: either a verified [`ModalFiller`] or an honest
/// [`ModalObstruction`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum HornFillOutcome {
    Filled(Box<ModalFiller>),
    Obstructed(ModalObstruction),
}

impl HornFillOutcome {
    #[inline]
    pub fn is_filled(&self) -> bool {
        matches!(self, Self::Filled(_))
    }

    #[inline]
    pub fn is_obstructed(&self) -> bool {
        matches!(self, Self::Obstructed(_))
    }
}

/// Partial 2-horn $\Lambda^2_1$ over three distinct modalities `(A, B, C)` joined at pivot `B`
/// (edges `A -> B` and `B -> C`).
///
/// Supports both:
/// - **Missing vertex synthesis** (`point_c == None`): synthesize `point_c` from the horn edges
///   and validate against any closing `A -> C` cocycle constraint or distance budget.
/// - **Missing face filling** (`point_c == Some(p_c)`): validate both horn edges and construct
///   (or honestly obstruct) the closing `A -> C` 1-simplex face.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModalHorn2 {
    pub edge_ab: ModalEdgeConstraint,
    pub edge_bc: ModalEdgeConstraint,
    pub point_a: ConformalPoint,
    pub point_b: ConformalPoint,
    pub point_c: Option<ConformalPoint>,
    /// Optional direct `A -> C` cocycle / closing-face constraint to check consistency against.
    pub closing_ac_constraint: Option<ModalEdgeConstraint>,
    /// Optional Euclidean distance budget on the closing face `A <-> C` (checked against
    /// `d(R_{A->C}(p_A), p_C)`).
    pub max_closing_error: f64,
}

impl ModalHorn2 {
    /// Construct a 2-horn with a missing third modality embedding (`C`, e.g. missing `Vision`
    /// given `Audio` and `Text` plus `Audio <-> Text` and `Text <-> Vision` edges).
    pub fn missing_vertex(
        edge_ab: ModalEdgeConstraint,
        edge_bc: ModalEdgeConstraint,
        point_a: ConformalPoint,
        point_b: ConformalPoint,
        closing_ac_constraint: Option<ModalEdgeConstraint>,
    ) -> Result<Self, JinError> {
        validate_horn_topology(&edge_ab, &edge_bc, closing_ac_constraint.as_ref())?;
        let max_closing_error = closing_ac_constraint
            .map(|c| c.max_error)
            .unwrap_or_else(|| edge_ab.max_error + edge_bc.max_error);
        Ok(Self {
            edge_ab,
            edge_bc,
            point_a,
            point_b,
            point_c: None,
            closing_ac_constraint,
            max_closing_error,
        })
    }

    /// Construct a 2-horn where all three modality points are observed and the closing
    /// `A <-> C` face must be filled (or honestly obstructed).
    pub fn missing_face(
        edge_ab: ModalEdgeConstraint,
        edge_bc: ModalEdgeConstraint,
        point_a: ConformalPoint,
        point_b: ConformalPoint,
        point_c: ConformalPoint,
        closing_ac_constraint: Option<ModalEdgeConstraint>,
        max_closing_error: f64,
    ) -> Result<Self, JinError> {
        validate_horn_topology(&edge_ab, &edge_bc, closing_ac_constraint.as_ref())?;
        if !max_closing_error.is_finite() || max_closing_error < 0.0 {
            return Err(JinError::InvalidField {
                field: "max_closing_error",
                reason: format!("must be finite and >= 0, got {max_closing_error}"),
            });
        }
        Ok(Self {
            edge_ab,
            edge_bc,
            point_a,
            point_b,
            point_c: Some(point_c),
            closing_ac_constraint,
            max_closing_error,
        })
    }

    /// Attempt to fill the modal 2-horn.
    ///
    /// Never hallucinates a filler: returns [`HornFillOutcome::Obstructed`] whenever any horn edge,
    /// triangle inequality bound, or conformal cocycle holonomy condition fails.
    pub fn fill(&self) -> Result<HornFillOutcome, JinError> {
        let m_a = self.edge_ab.from;
        let m_b = self.edge_ab.to;
        let m_c = self.edge_bc.to;
        let modalities = [m_a, m_b, m_c];

        // Step 1: Verify the supplied horn face A -> B.
        let res_ab = self.edge_ab.residual(&self.point_a, &self.point_b)?;
        if res_ab > self.edge_ab.max_error {
            return Ok(HornFillOutcome::Obstructed(ModalObstruction {
                kind: ObstructionKind::HornEdgeViolation,
                modalities,
                offending_edge: (m_a, m_b),
                measured_defect: res_ab,
                tolerance: self.edge_ab.max_error,
                reason: format!(
                    "horn edge {m_a}->{m_b} residual {res_ab:.6e} exceeds bound {:.6e}",
                    self.edge_ab.max_error
                ),
            }));
        }

        // Composite conformal transport R_{A -> C}^{comp} = R_{B -> C} o R_{A -> B}.
        let composite_ac = self.edge_bc.transport.compose(&self.edge_ab.transport);
        let propagated_a_to_c = composite_ac.apply_point(&self.point_a)?;
        let transported_b_to_c = self.edge_bc.transport.apply_point(&self.point_b)?;

        // Step 2: Check cocycle holonomy if a direct A -> C transport constraint is supplied.
        let (closing_transport, holonomy_defect) = if let Some(direct_ac) =
            self.closing_ac_constraint
        {
            let direct_a_to_c = direct_ac.transport.apply_point(&self.point_a)?;
            let holonomy = propagated_a_to_c.euclidean_distance(&direct_a_to_c);
            let scale_bc = self.edge_bc.transport.dilation_factor();
            let cocycle_tol = direct_ac.max_error + scale_bc * self.edge_ab.max_error;
            if holonomy > cocycle_tol {
                return Ok(HornFillOutcome::Obstructed(ModalObstruction {
                    kind: ObstructionKind::CocycleHolonomyObstruction,
                    modalities,
                    offending_edge: (m_a, m_c),
                    measured_defect: holonomy,
                    tolerance: cocycle_tol,
                    reason: format!(
                        "cocycle holonomy d(R_{m_b}->{m_c}(R_{m_a}->{m_b}(p)), R_{m_a}->{m_c}(p)) = {holonomy:.6e} exceeds tolerance {cocycle_tol:.6e}"
                    ),
                }));
            }
            (direct_ac.transport, holonomy)
        } else {
            (composite_ac, 0.0)
        };

        // Step 3: Either synthesize missing vertex C or validate observed vertex C.
        let point_c = match self.point_c {
            Some(observed_c) => {
                let res_bc = self.edge_bc.residual(&self.point_b, &observed_c)?;
                if res_bc > self.edge_bc.max_error {
                    return Ok(HornFillOutcome::Obstructed(ModalObstruction {
                        kind: ObstructionKind::HornEdgeViolation,
                        modalities,
                        offending_edge: (m_b, m_c),
                        measured_defect: res_bc,
                        tolerance: self.edge_bc.max_error,
                        reason: format!(
                            "horn edge {m_b}->{m_c} residual {res_bc:.6e} exceeds bound {:.6e}",
                            self.edge_bc.max_error
                        ),
                    }));
                }
                observed_c
            }
            None => {
                // When direct A->C constraint is present, compute the Euclidean midpoint between
                // B->C transport and direct A->C transport so both constraints are satisfied
                // whenever their ball intersection is non-empty!
                if let Some(direct_ac) = self.closing_ac_constraint {
                    let direct_target = direct_ac.transport.apply_point(&self.point_a)?;
                    let gap = transported_b_to_c.euclidean_distance(&direct_target);
                    let sum_radii = self.edge_bc.max_error + direct_ac.max_error;
                    if gap > sum_radii {
                        return Ok(HornFillOutcome::Obstructed(ModalObstruction {
                            kind: ObstructionKind::TriangleBoundViolation,
                            modalities,
                            offending_edge: (m_a, m_c),
                            measured_defect: gap,
                            tolerance: sum_radii,
                            reason: format!(
                                "no coherent {m_c} embedding exists: gap {gap:.6e} between {m_b}->{m_c} and {m_a}->{m_c} targets exceeds combined tolerance {sum_radii:.6e}"
                            ),
                        }));
                    }
                    let eb = transported_b_to_c.to_euclidean();
                    let ea = direct_target.to_euclidean();
                    let t = if sum_radii <= 1e-15 {
                        0.5
                    } else {
                        self.edge_bc.max_error / sum_radii
                    };
                    let blended = [
                        eb[0] + t * (ea[0] - eb[0]),
                        eb[1] + t * (ea[1] - eb[1]),
                        eb[2] + t * (ea[2] - eb[2]),
                    ];
                    ConformalPoint::from_euclidean(blended)?
                } else {
                    transported_b_to_c
                }
            }
        };

        // Step 4: Verify final residuals on B->C and closing face A->C.
        let res_bc = self.edge_bc.residual(&self.point_b, &point_c)?;
        let mapped_ac = closing_transport.apply_point(&self.point_a)?;
        let res_ac = mapped_ac.euclidean_distance(&point_c);
        let effective_ac_budget = self
            .closing_ac_constraint
            .map(|c| c.max_error.min(self.max_closing_error))
            .unwrap_or(self.max_closing_error);

        if res_ac > effective_ac_budget + 1e-12 {
            return Ok(HornFillOutcome::Obstructed(ModalObstruction {
                kind: ObstructionKind::TriangleBoundViolation,
                modalities,
                offending_edge: (m_a, m_c),
                measured_defect: res_ac,
                tolerance: effective_ac_budget,
                reason: format!(
                    "closing face {m_a}->{m_c} residual {res_ac:.6e} exceeds budget {effective_ac_budget:.6e}"
                ),
            }));
        }

        Ok(HornFillOutcome::Filled(Box::new(ModalFiller {
            modalities,
            point_a: self.point_a,
            point_b: self.point_b,
            point_c,
            closing_transport,
            edge_ab_residual: res_ab,
            edge_bc_residual: res_bc,
            closing_ac_residual: res_ac,
            cocycle_holonomy_defect: holonomy_defect,
        })))
    }
}

fn validate_horn_topology(
    edge_ab: &ModalEdgeConstraint,
    edge_bc: &ModalEdgeConstraint,
    closing_ac: Option<&ModalEdgeConstraint>,
) -> Result<(), JinError> {
    if edge_ab.to != edge_bc.from {
        return Err(JinError::InvalidField {
            field: "horn_pivot",
            reason: format!(
                "edge_ab.to (`{}`) must equal edge_bc.from (`{}`)",
                edge_ab.to, edge_bc.from
            ),
        });
    }
    if edge_ab.from == edge_bc.to {
        return Err(JinError::InvalidField {
            field: "horn_modalities",
            reason: format!(
                "modal 2-horn requires 3 distinct modalities, got `{}` at both ends",
                edge_ab.from
            ),
        });
    }
    if let Some(ac) = closing_ac {
        if ac.from != edge_ab.from || ac.to != edge_bc.to {
            return Err(JinError::InvalidField {
                field: "closing_ac_constraint",
                reason: format!(
                    "closing constraint must connect `{}` -> `{}`, got `{}` -> `{}`",
                    edge_ab.from, edge_bc.to, ac.from, ac.to
                ),
            });
        }
    }
    Ok(())
}
