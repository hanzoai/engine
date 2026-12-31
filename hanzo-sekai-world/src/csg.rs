// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hypergeometric $Cl(4,1)$ conformal CSG/SDF world geometry and blind-spot bridge synthesis
//! (`ZIP-0904`, `HIP-1518`).
//!
//! In the $Cl(4,1)$ null basis $(e_1, e_2, e_3, e_\infty, e_0)$ with $e_\infty^2 = e_0^2 = 0$ and
//! $e_\infty \cdot e_0 = -1$:
//! - A Euclidean point $x \in \mathbb{R}^3$ lifts to $P(x) = x + \frac{1}{2}\|x\|^2 e_\infty + e_0$.
//! - A dual conformal sphere/ball $(c, r)$ lifts to $S = P(c) - \frac{1}{2}r^2 e_\infty$,
//!   satisfying $S \cdot S = r^2$ and $P(x) \cdot S = \frac{1}{2}(r^2 - \|x - c\|^2)$.
//! - Exact signed distance is recovered purely from conformal inner products:
//!   $$\text{sdf}_S(x) = \sqrt{\max(0,\, S \cdot S - 2(P(x) \cdot S))} - \sqrt{S \cdot S}.$$

use serde::{Deserialize, Serialize};

use crate::SekaiError;

const EPS: f64 = 1e-12;

/// Grade-1 conformal vector in the $Cl(4,1)$ null basis $(e_1, e_2, e_3, e_\infty, e_0)$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConformalPoint3 {
    pub x: [f64; 3],
    pub e_inf: f64,
    pub e_0: f64,
}

impl ConformalPoint3 {
    /// Lift $x \in \mathbb{R}^3$ to the null horosphere $P(x) = x + \frac{1}{2}\|x\|^2 e_\infty + e_0$.
    #[inline]
    pub fn from_euclidean(x: [f64; 3]) -> Self {
        let norm_sq = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
        Self {
            x,
            e_inf: 0.5 * norm_sq,
            e_0: 1.0,
        }
    }

    /// Exact $Cl(4,1)$ inner product in the null basis:
    /// $a \cdot b = a_1 b_1 + a_2 b_2 + a_3 b_3 - a_\infty b_0 - a_0 b_\infty$.
    #[inline]
    pub fn inner_product(&self, other: &Self) -> f64 {
        self.x[0] * other.x[0] + self.x[1] * other.x[1] + self.x[2] * other.x[2]
            - self.e_inf * other.e_0
            - self.e_0 * other.e_inf
    }
}

/// Dual conformal sphere/ball $S(c, r) = P(c) - \frac{1}{2}r^2 e_\infty$ in $Cl(4,1)$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConformalBall {
    /// Dual conformal grade-1 vector $(c_x, c_y, c_z, \frac{1}{2}(\|c\|^2 - r^2), 1)$.
    pub dual: ConformalPoint3,
}

impl ConformalBall {
    /// Construct a dual conformal ball centered at `center` with positive `radius`.
    pub fn new(center: [f64; 3], radius: f64) -> Result<Self, SekaiError> {
        for (i, &c) in center.iter().enumerate() {
            if !c.is_finite() {
                return Err(SekaiError::InvalidField {
                    field: "center",
                    reason: format!("non-finite center coordinate at axis {i}: {c}"),
                });
            }
        }
        if !radius.is_finite() || radius <= 0.0 {
            return Err(SekaiError::InvalidField {
                field: "radius",
                reason: format!("ball radius must be finite and > 0, got {radius}"),
            });
        }
        let c_norm_sq = center[0] * center[0] + center[1] * center[1] + center[2] * center[2];
        Ok(Self {
            dual: ConformalPoint3 {
                x: center,
                e_inf: 0.5 * (c_norm_sq - radius * radius),
                e_0: 1.0,
            },
        })
    }

    /// Euclidean center $c$ of the dual ball.
    #[inline]
    pub fn center(&self) -> [f64; 3] {
        [
            self.dual.x[0] / self.dual.e_0,
            self.dual.x[1] / self.dual.e_0,
            self.dual.x[2] / self.dual.e_0,
        ]
    }

    /// Exact squared radius $S \cdot S = r^2$ from the $Cl(4,1)$ conformal inner product.
    #[inline]
    pub fn radius_sq(&self) -> f64 {
        (self.dual.inner_product(&self.dual) / (self.dual.e_0 * self.dual.e_0)).max(0.0)
    }

    /// Exact radius $r = \sqrt{S \cdot S}$.
    #[inline]
    pub fn radius(&self) -> f64 {
        self.radius_sq().sqrt()
    }

    /// Exact $Cl(4,1)$ conformal inner product $P(x) \cdot S = \frac{1}{2}(r^2 - \|x - c\|^2)$.
    /// Positive inside the ball, zero on the boundary, negative outside.
    #[inline]
    pub fn conformal_inner_product(&self, x: [f64; 3]) -> f64 {
        ConformalPoint3::from_euclidean(x).inner_product(&self.dual) / self.dual.e_0
    }

    /// Exact Euclidean signed distance recovered directly from conformal inner products:
    /// $\text{sdf}_S(x) = \sqrt{\max(0, S\cdot S - 2(P(x)\cdot S))} - \sqrt{S\cdot S}$.
    #[inline]
    pub fn sdf(&self, x: [f64; 3]) -> f64 {
        let r_sq = self.radius_sq();
        let ip = self.conformal_inner_product(x);
        let dist_sq = (r_sq - 2.0 * ip).max(0.0);
        dist_sq.sqrt() - r_sq.sqrt()
    }

    /// True iff `x` lies inside or on the boundary of this ball (`sdf(x) <= 0.0`).
    #[inline]
    pub fn contains(&self, x: [f64; 3]) -> bool {
        self.sdf(x) <= 0.0
    }
}

/// Conformal versor similarity transform in $Cl^+(4,1)$: uniform scale $\lambda > 0$,
/// $SO(3)$ rotation $R$, and translation $t$ applied in order $x \mapsto \lambda R x + t$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WorldTransform {
    /// Row-major orthonormal $SO(3)$ rotation matrix.
    pub rotation: [[f64; 3]; 3],
    pub translation: [f64; 3],
    pub scale: f64,
}

impl WorldTransform {
    /// Identity conformal versor transform.
    #[inline]
    pub fn identity() -> Self {
        Self {
            rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            translation: [0.0, 0.0, 0.0],
            scale: 1.0,
        }
    }

    /// Pure translation versor $T_t$.
    pub fn from_translation(translation: [f64; 3]) -> Result<Self, SekaiError> {
        validate_vec3("translation", translation)?;
        Ok(Self {
            translation,
            ..Self::identity()
        })
    }

    /// Pure rotation versor about `axis` by `angle_rad` (Rodrigues formula for $R \in SO(3)$).
    pub fn from_axis_angle(axis: [f64; 3], angle_rad: f64) -> Result<Self, SekaiError> {
        validate_vec3("axis", axis)?;
        if !angle_rad.is_finite() {
            return Err(SekaiError::InvalidField {
                field: "angle_rad",
                reason: format!("non-finite angle {angle_rad}"),
            });
        }
        let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        if n <= EPS {
            return Err(SekaiError::InvalidField {
                field: "axis",
                reason: "rotation axis must be non-zero".into(),
            });
        }
        let (ux, uy, uz) = (axis[0] / n, axis[1] / n, axis[2] / n);
        let c = angle_rad.cos();
        let s = angle_rad.sin();
        let omc = 1.0 - c;
        let rotation = [
            [
                c + ux * ux * omc,
                ux * uy * omc - uz * s,
                ux * uz * omc + uy * s,
            ],
            [
                uy * ux * omc + uz * s,
                c + uy * uy * omc,
                uy * uz * omc - ux * s,
            ],
            [
                uz * ux * omc - uy * s,
                uz * uy * omc + ux * s,
                c + uz * uz * omc,
            ],
        ];
        Ok(Self {
            rotation,
            ..Self::identity()
        })
    }

    /// Pure uniform dilation versor $D_\lambda$ ($\lambda > 0$).
    pub fn from_scale(scale: f64) -> Result<Self, SekaiError> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(SekaiError::InvalidField {
                field: "scale",
                reason: format!("scale must be finite and > 0, got {scale}"),
            });
        }
        Ok(Self {
            scale,
            ..Self::identity()
        })
    }

    /// Compose `self` after `other`: `(self o other)(x) = self(other(x))`.
    pub fn compose(&self, other: &Self) -> Self {
        let mut rotation = [[0.0; 3]; 3];
        for (i, rot_row) in rotation.iter_mut().enumerate() {
            for (j, slot) in rot_row.iter_mut().enumerate() {
                *slot = self.rotation[i][0] * other.rotation[0][j]
                    + self.rotation[i][1] * other.rotation[1][j]
                    + self.rotation[i][2] * other.rotation[2][j];
            }
        }
        let rot_t = mat3_mul_vec3(&self.rotation, other.translation);
        let translation = [
            self.scale * rot_t[0] + self.translation[0],
            self.scale * rot_t[1] + self.translation[1],
            self.scale * rot_t[2] + self.translation[2],
        ];
        Self {
            rotation,
            translation,
            scale: self.scale * other.scale,
        }
    }

    /// Exact inverse conformal transform $V^{-1}$.
    pub fn inverse(&self) -> Self {
        let inv_scale = 1.0 / self.scale;
        let rt = [
            [
                self.rotation[0][0],
                self.rotation[1][0],
                self.rotation[2][0],
            ],
            [
                self.rotation[0][1],
                self.rotation[1][1],
                self.rotation[2][1],
            ],
            [
                self.rotation[0][2],
                self.rotation[1][2],
                self.rotation[2][2],
            ],
        ];
        let rt_t = mat3_mul_vec3(&rt, self.translation);
        Self {
            rotation: rt,
            translation: [
                -inv_scale * rt_t[0],
                -inv_scale * rt_t[1],
                -inv_scale * rt_t[2],
            ],
            scale: inv_scale,
        }
    }

    /// Apply conformal versor action to a 3D Euclidean point $x \mapsto \lambda R x + t$.
    #[inline]
    pub fn apply_point(&self, x: [f64; 3]) -> [f64; 3] {
        let rx = mat3_mul_vec3(&self.rotation, x);
        [
            self.scale * rx[0] + self.translation[0],
            self.scale * rx[1] + self.translation[1],
            self.scale * rx[2] + self.translation[2],
        ]
    }

    /// Exact conformal versor sandwich product $S' = \text{norm}(V S \tilde{V})$ on a dual ball.
    ///
    /// In $Cl(4,1)$:
    /// - Dilation $D_\lambda$ sends $(x, e_\infty, e_0) \mapsto (x, \lambda e_\infty, \lambda^{-1} e_0)$,
    ///   which normalizes to $(\lambda x, \lambda^2 e_\infty, 1)$.
    /// - Rotation $R$ sends $(x, e_\infty, e_0) \mapsto (Rx, e_\infty, e_0)$.
    /// - Translation $T_t$ sends $(x, e_\infty, e_0) \mapsto (x + t, e_\infty + x \cdot t + \frac{1}{2}\|t\|^2, 1)$.
    pub fn apply_ball(&self, ball: &ConformalBall) -> ConformalBall {
        let c0 = ball.center();
        let e_inf0 = ball.dual.e_inf / ball.dual.e_0;

        // 1. Rotate & dilate: x1 = lambda * R * c0, e_inf1 = lambda^2 * e_inf0.
        let rc = mat3_mul_vec3(&self.rotation, c0);
        let x1 = [self.scale * rc[0], self.scale * rc[1], self.scale * rc[2]];
        let e_inf1 = self.scale * self.scale * e_inf0;

        // 2. Translate by t: x2 = x1 + t, e_inf2 = e_inf1 + x1.t + 0.5 ||t||^2.
        let t = self.translation;
        let x2 = [x1[0] + t[0], x1[1] + t[1], x1[2] + t[2]];
        let x1_dot_t = x1[0] * t[0] + x1[1] * t[1] + x1[2] * t[2];
        let t_norm_sq = t[0] * t[0] + t[1] * t[1] + t[2] * t[2];
        let e_inf2 = e_inf1 + x1_dot_t + 0.5 * t_norm_sq;

        ConformalBall {
            dual: ConformalPoint3 {
                x: x2,
                e_inf: e_inf2,
                e_0: 1.0,
            },
        }
    }
}

#[inline]
fn mat3_mul_vec3(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn validate_vec3(field: &'static str, v: [f64; 3]) -> Result<(), SekaiError> {
    for (i, &c) in v.iter().enumerate() {
        if !c.is_finite() {
            return Err(SekaiError::InvalidField {
                field,
                reason: format!("non-finite component at axis {i}: {c}"),
            });
        }
    }
    Ok(())
}

/// Exact Constructive Solid Geometry (CSG) AST over $Cl(4,1)$ conformal balls (`ZIP-0904`).
///
/// Satisfies bit-exact De Morgan duality:
/// - `sdf(~(A U B), x) == sdf((~A) n (~B), x)` (`0.0` error)
/// - `sdf(~(A n B), x) == sdf((~A) U (~B), x)` (`0.0` error)
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CsgNode {
    Ball(ConformalBall),
    Union(Box<CsgNode>, Box<CsgNode>),
    Intersect(Box<CsgNode>, Box<CsgNode>),
    Diff(Box<CsgNode>, Box<CsgNode>),
    Complement(Box<CsgNode>),
    /// Polynomial smooth union `smin_k(a, b)` with smoothing radius `k > 0`.
    SmoothUnion {
        a: Box<CsgNode>,
        b: Box<CsgNode>,
        k: f64,
    },
}

impl CsgNode {
    pub fn ball(center: [f64; 3], radius: f64) -> Result<Self, SekaiError> {
        Ok(Self::Ball(ConformalBall::new(center, radius)?))
    }

    pub fn union(a: Self, b: Self) -> Self {
        Self::Union(Box::new(a), Box::new(b))
    }

    pub fn intersect(a: Self, b: Self) -> Self {
        Self::Intersect(Box::new(a), Box::new(b))
    }

    pub fn diff(a: Self, b: Self) -> Self {
        Self::Diff(Box::new(a), Box::new(b))
    }

    pub fn complement(a: Self) -> Self {
        Self::Complement(Box::new(a))
    }

    pub fn smooth_union(a: Self, b: Self, k: f64) -> Result<Self, SekaiError> {
        if !k.is_finite() || k <= 0.0 {
            return Err(SekaiError::InvalidField {
                field: "k",
                reason: format!("smooth union radius k must be finite and > 0, got {k}"),
            });
        }
        Ok(Self::SmoothUnion {
            a: Box::new(a),
            b: Box::new(b),
            k,
        })
    }

    /// Evaluate the exact signed distance field at 3D point `x` (`<= 0.0` inside, `> 0.0` outside).
    pub fn sdf(&self, x: [f64; 3]) -> f64 {
        match self {
            Self::Ball(b) => b.sdf(x),
            Self::Union(a, b) => a.sdf(x).min(b.sdf(x)),
            Self::Intersect(a, b) => a.sdf(x).max(b.sdf(x)),
            Self::Diff(a, b) => a.sdf(x).max(-b.sdf(x)),
            Self::Complement(a) => -a.sdf(x),
            Self::SmoothUnion { a, b, k } => {
                let da = a.sdf(x);
                let db = b.sdf(x);
                let h = (*k - (da - db).abs()).max(0.0) / *k;
                da.min(db) - 0.25 * h * h * *k
            }
        }
    }

    /// Containment predicate (`sdf(x) <= 0.0`).
    #[inline]
    pub fn contains(&self, x: [f64; 3]) -> bool {
        self.sdf(x) <= 0.0
    }

    /// Apply a conformal versor scene transform directly to every dual ball in the CSG AST
    /// (and scale smooth-union blending radii by `transform.scale`), preserving exact
    /// signed-distance scaling `transformed.sdf(T(x)) == T.scale * self.sdf(x)`.
    pub fn transform(&self, transform: &WorldTransform) -> Self {
        match self {
            Self::Ball(b) => Self::Ball(transform.apply_ball(b)),
            Self::Union(a, b) => Self::union(a.transform(transform), b.transform(transform)),
            Self::Intersect(a, b) => {
                Self::intersect(a.transform(transform), b.transform(transform))
            }
            Self::Diff(a, b) => Self::diff(a.transform(transform), b.transform(transform)),
            Self::Complement(a) => Self::complement(a.transform(transform)),
            Self::SmoothUnion { a, b, k } => Self::SmoothUnion {
                a: Box::new(a.transform(transform)),
                b: Box::new(b.transform(transform)),
                k: *k * transform.scale,
            },
        }
    }

    /// Finite-difference unit outward surface normal at `x` (useful for inelastic boundary
    /// reflection in physics stepping).
    pub fn gradient_normal(&self, x: [f64; 3]) -> [f64; 3] {
        let h = 1e-5;
        let gx = self.sdf([x[0] + h, x[1], x[2]]) - self.sdf([x[0] - h, x[1], x[2]]);
        let gy = self.sdf([x[0], x[1] + h, x[2]]) - self.sdf([x[0], x[1] - h, x[2]]);
        let gz = self.sdf([x[0], x[1], x[2] + h]) - self.sdf([x[0], x[1], x[2] - h]);
        let norm = (gx * gx + gy * gy + gz * gz).sqrt();
        if norm <= EPS {
            [1.0, 0.0, 0.0]
        } else {
            [gx / norm, gy / norm, gz / norm]
        }
    }
}

/// Configuration for [`BlindSpotScanner`] over a 3D axis-aligned bounding box.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlindSpotScanConfig {
    pub bounds_min: [f64; 3],
    pub bounds_max: [f64; 3],
    pub resolution: [usize; 3],
    /// SDF threshold above which a point is flagged as an uncovered blind spot (`>= 0.0`).
    pub clearance_threshold: f64,
    /// Minimum radius of a synthesized bridge ball.
    pub min_bridge_radius: f64,
    /// Maximum radius of a synthesized bridge ball.
    pub max_bridge_radius: f64,
    /// Extra overlap margin added to each bridge ball so it seals smoothly against neighbors.
    pub bridge_margin: f64,
    /// Maximum number of bridge balls to synthesize.
    pub max_bridges: usize,
}

impl BlindSpotScanConfig {
    pub fn validate(&self) -> Result<(), SekaiError> {
        validate_vec3("bounds_min", self.bounds_min)?;
        validate_vec3("bounds_max", self.bounds_max)?;
        for i in 0..3 {
            if self.bounds_max[i] <= self.bounds_min[i] {
                return Err(SekaiError::InvalidField {
                    field: "bounds",
                    reason: format!(
                        "bounds_max[{i}] ({}) must be > bounds_min[{i}] ({})",
                        self.bounds_max[i], self.bounds_min[i]
                    ),
                });
            }
            if self.resolution[i] < 2 {
                return Err(SekaiError::InvalidField {
                    field: "resolution",
                    reason: format!("resolution[{i}] must be >= 2, got {}", self.resolution[i]),
                });
            }
        }
        if !self.clearance_threshold.is_finite() || self.clearance_threshold < 0.0 {
            return Err(SekaiError::InvalidField {
                field: "clearance_threshold",
                reason: "must be finite and >= 0".into(),
            });
        }
        if !self.min_bridge_radius.is_finite()
            || !self.max_bridge_radius.is_finite()
            || self.min_bridge_radius <= 0.0
            || self.max_bridge_radius < self.min_bridge_radius
        {
            return Err(SekaiError::InvalidField {
                field: "bridge_radius",
                reason: "must satisfy 0 < min_bridge_radius <= max_bridge_radius".into(),
            });
        }
        if !self.bridge_margin.is_finite() || self.bridge_margin < 0.0 {
            return Err(SekaiError::InvalidField {
                field: "bridge_margin",
                reason: "must be finite and >= 0".into(),
            });
        }
        Ok(())
    }
}

/// Result of scanning a 3D region for uncovered spatial/semantic blind spots and synthesizing
/// conformal bridge balls to close them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlindSpotReport {
    pub total_samples: usize,
    pub uncovered_before: usize,
    pub uncovered_after: usize,
    pub max_blind_depth_before: f64,
    pub max_blind_depth_after: f64,
    pub deepest_blind_spot: Option<[f64; 3]>,
    pub bridge_balls: Vec<ConformalBall>,
    pub patched_scene: CsgNode,
}

/// Scans a 3D world region against a [`CsgNode`] scene for uncovered blind spots and greedily
/// synthesizes [`ConformalBall`] bridges centered at the deepest uncovered cavities.
#[derive(Debug, Clone)]
pub struct BlindSpotScanner {
    config: BlindSpotScanConfig,
}

impl BlindSpotScanner {
    pub fn new(config: BlindSpotScanConfig) -> Result<Self, SekaiError> {
        config.validate()?;
        Ok(Self { config })
    }

    pub fn scan_and_bridge(&self, scene: &CsgNode) -> Result<BlindSpotReport, SekaiError> {
        let [nx, ny, nz] = self.config.resolution;
        let dx = (self.config.bounds_max[0] - self.config.bounds_min[0]) / ((nx - 1) as f64);
        let dy = (self.config.bounds_max[1] - self.config.bounds_min[1]) / ((ny - 1) as f64);
        let dz = (self.config.bounds_max[2] - self.config.bounds_min[2]) / ((nz - 1) as f64);
        let cell_diag = (dx * dx + dy * dy + dz * dz).sqrt();

        let mut samples = Vec::with_capacity(nx * ny * nz);
        for ix in 0..nx {
            let x = self.config.bounds_min[0] + (ix as f64) * dx;
            for iy in 0..ny {
                let y = self.config.bounds_min[1] + (iy as f64) * dy;
                for iz in 0..nz {
                    let z = self.config.bounds_min[2] + (iz as f64) * dz;
                    samples.push([x, y, z]);
                }
            }
        }

        let mut patched = scene.clone();
        let (uncovered_before, max_blind_depth_before, deepest_blind_spot) =
            measure_blind_spots(&patched, &samples, self.config.clearance_threshold);

        let mut bridge_balls = Vec::new();
        for _ in 0..self.config.max_bridges {
            let (uncovered, max_depth, deepest) =
                measure_blind_spots(&patched, &samples, self.config.clearance_threshold);
            if uncovered == 0 {
                break;
            }
            let Some(center) = deepest else {
                break;
            };
            let raw_radius = max_depth.max(cell_diag) + self.config.bridge_margin;
            let radius =
                raw_radius.clamp(self.config.min_bridge_radius, self.config.max_bridge_radius);
            let bridge = ConformalBall::new(center, radius)?;
            patched = CsgNode::union(patched, CsgNode::Ball(bridge));
            bridge_balls.push(bridge);
        }

        let (uncovered_after, max_blind_depth_after, _) =
            measure_blind_spots(&patched, &samples, self.config.clearance_threshold);

        Ok(BlindSpotReport {
            total_samples: samples.len(),
            uncovered_before,
            uncovered_after,
            max_blind_depth_before,
            max_blind_depth_after,
            deepest_blind_spot,
            bridge_balls,
            patched_scene: patched,
        })
    }
}

fn measure_blind_spots(
    scene: &CsgNode,
    samples: &[[f64; 3]],
    threshold: f64,
) -> (usize, f64, Option<[f64; 3]>) {
    let mut uncovered = 0usize;
    let mut max_depth = 0.0f64;
    let mut deepest = None;
    for &p in samples {
        let d = scene.sdf(p);
        if d > threshold {
            uncovered += 1;
            if d > max_depth {
                max_depth = d;
                deepest = Some(p);
            }
        }
    }
    (uncovered, max_depth, deepest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_demorgan_duality_zero_error_and_versor_transform() {
        let a = CsgNode::ball([-1.0, 0.25, 0.0], 1.5).unwrap();
        let b = CsgNode::ball([0.8, -0.4, 0.5], 1.2).unwrap();

        let lhs1 = CsgNode::complement(CsgNode::union(a.clone(), b.clone()));
        let rhs1 = CsgNode::intersect(
            CsgNode::complement(a.clone()),
            CsgNode::complement(b.clone()),
        );

        let lhs2 = CsgNode::complement(CsgNode::intersect(a.clone(), b.clone()));
        let rhs2 = CsgNode::union(
            CsgNode::complement(a.clone()),
            CsgNode::complement(b.clone()),
        );

        let probe_points = [
            [0.0, 0.0, 0.0],
            [-1.0, 0.25, 0.0],
            [0.8, -0.4, 0.5],
            [3.2, -2.7, 1.9],
            [-0.1, 0.1, 0.2],
        ];
        for p in probe_points {
            assert_eq!(lhs1.sdf(p) - rhs1.sdf(p), 0.0);
            assert_eq!(lhs2.sdf(p) - rhs2.sdf(p), 0.0);
        }

        // Conformal versor transform (scale + rotation + translation) scales SDF identically
        // and preserves containment.
        let scene = CsgNode::smooth_union(a, b, 0.35).unwrap();
        let t = WorldTransform::from_translation([2.0, -1.5, 0.75])
            .unwrap()
            .compose(&WorldTransform::from_axis_angle([0.0, 1.0, 0.0], 0.9).unwrap())
            .compose(&WorldTransform::from_scale(2.25).unwrap());
        let transformed = scene.transform(&t);

        for p in probe_points {
            let p_prime = t.apply_point(p);
            let expected = t.scale * scene.sdf(p);
            let actual = transformed.sdf(p_prime);
            assert!((actual - expected).abs() < 1e-11);
            assert_eq!(scene.contains(p), transformed.contains(p_prime));
        }
    }
}
