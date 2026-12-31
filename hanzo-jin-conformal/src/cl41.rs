// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact 32-component Clifford algebra $Cl(4,1)$ conformal geometry (`ZIP-0904`, `HIP-1518`).
//!
//! Basis generators:
//! - $e_1, e_2, e_3, e_+$ with $e_i^2 = +1$ (bits 0, 1, 2, 3)
//! - $e_-$ with $e_-^2 = -1$ (bit 4)
//!
//! Null conformal basis:
//! - $e_\infty = e_- + e_+$ ($e_\infty^2 = 0$)
//! - $e_0 = \frac{1}{2}(e_- - e_+)$ ($e_0^2 = 0$)
//! - $e_\infty \cdot e_0 = -1$
//!
//! Horosphere embedding of $x \in \mathbb{R}^3$:
//! $$P(x) = x + \frac{1}{2}\|x\|^2 e_\infty + e_0$$
//! satisfying $P(x) \cdot P(x) = 0$ and $P(x) \cdot P(y) = -\frac{1}{2}\|x - y\|^2$.

use serde::{Deserialize, Serialize};
use zen8_witness::Cl41GradeEnergies;

use crate::JinError;

/// Dimension of $Cl(4,1)$: $2^5 = 32$ basis blades across grades $0\dots 5$.
pub const CL41_DIM: usize = 32;

const BIT_E1: usize = 1 << 0;
const BIT_E2: usize = 1 << 1;
const BIT_E3: usize = 1 << 2;
const BIT_EP: usize = 1 << 3; // e_+ (+1)
const BIT_EM: usize = 1 << 4; // e_- (-1)

const EPS: f64 = 1e-12;

/// Compute `(result_blade, sign)` for the geometric product of two $Cl(4,1)$ basis blades.
#[inline]
const fn basis_mul(a: usize, b: usize) -> (usize, f64) {
    let mut swaps: u32 = 0;
    let mut j = 0usize;
    while j < 5 {
        if ((b >> j) & 1) != 0 {
            let higher_mask = !((1usize << (j + 1)) - 1);
            swaps += (a & higher_mask).count_ones();
        }
        j += 1;
    }
    let mut neg = (swaps & 1) != 0;
    // Only bit 4 (e_-) squares to -1; bits 0..=3 square to +1.
    if ((a & b) & BIT_EM) != 0 {
        neg = !neg;
    }
    (a ^ b, if neg { -1.0 } else { 1.0 })
}

/// Reverse sign $(-1)^{k(k-1)/2}$ for a basis blade of grade $k$.
#[inline]
const fn reverse_sign(blade: usize) -> f64 {
    let k = blade.count_ones();
    if ((k * k.saturating_sub(1)) / 2) & 1 == 1 {
        -1.0
    } else {
        1.0
    }
}

/// Exact 32-component multivector in the conformal Clifford algebra $Cl(4,1)$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Cl41Multivector {
    pub coeffs: [f64; CL41_DIM],
}

impl Cl41Multivector {
    #[inline]
    pub const fn zero() -> Self {
        Self {
            coeffs: [0.0; CL41_DIM],
        }
    }

    #[inline]
    pub fn scalar(s: f64) -> Self {
        let mut coeffs = [0.0; CL41_DIM];
        coeffs[0] = s;
        Self { coeffs }
    }

    #[inline]
    pub fn basis(blade: usize) -> Self {
        let mut coeffs = [0.0; CL41_DIM];
        coeffs[blade & 31] = 1.0;
        Self { coeffs }
    }

    /// Null point at infinity $e_\infty = e_- + e_+$.
    #[inline]
    pub fn e_inf() -> Self {
        let mut coeffs = [0.0; CL41_DIM];
        coeffs[BIT_EP] = 1.0;
        coeffs[BIT_EM] = 1.0;
        Self { coeffs }
    }

    /// Null origin $e_0 = \frac{1}{2}(e_- - e_+)$.
    #[inline]
    pub fn e_origin() -> Self {
        let mut coeffs = [0.0; CL41_DIM];
        coeffs[BIT_EP] = -0.5;
        coeffs[BIT_EM] = 0.5;
        Self { coeffs }
    }

    /// Embed a 3D Euclidean vector $x = (x_1, x_2, x_3)$ as a grade-1 vector in $Cl(4,1)$.
    #[inline]
    pub fn from_vec3(v: [f64; 3]) -> Self {
        let mut coeffs = [0.0; CL41_DIM];
        coeffs[BIT_E1] = v[0];
        coeffs[BIT_E2] = v[1];
        coeffs[BIT_E3] = v[2];
        Self { coeffs }
    }

    /// Scalar (grade-0) component.
    #[inline]
    pub fn scalar_part(&self) -> f64 {
        self.coeffs[0]
    }

    /// Add two multivectors.
    pub fn add(&self, rhs: &Self) -> Self {
        let mut out = [0.0; CL41_DIM];
        for (dst, (&a, &b)) in out
            .iter_mut()
            .zip(self.coeffs.iter().zip(rhs.coeffs.iter()))
        {
            *dst = a + b;
        }
        Self { coeffs: out }
    }

    /// Subtract two multivectors.
    pub fn sub(&self, rhs: &Self) -> Self {
        let mut out = [0.0; CL41_DIM];
        for (dst, (&a, &b)) in out
            .iter_mut()
            .zip(self.coeffs.iter().zip(rhs.coeffs.iter()))
        {
            *dst = a - b;
        }
        Self { coeffs: out }
    }

    /// Scale all blade coefficients by `s`.
    pub fn scale(&self, s: f64) -> Self {
        let mut out = [0.0; CL41_DIM];
        for (dst, &a) in out.iter_mut().zip(self.coeffs.iter()) {
            *dst = a * s;
        }
        Self { coeffs: out }
    }

    /// Exact Clifford geometric product $A B$ in $Cl(4,1)$.
    pub fn geometric_product(&self, rhs: &Self) -> Self {
        let mut out = [0.0; CL41_DIM];
        for (i, &a) in self.coeffs.iter().enumerate() {
            if a == 0.0 {
                continue;
            }
            for (j, &b) in rhs.coeffs.iter().enumerate() {
                if b == 0.0 {
                    continue;
                }
                let (blade, sign) = basis_mul(i, j);
                out[blade] += sign * a * b;
            }
        }
        Self { coeffs: out }
    }

    /// Outer (wedge) product $A \wedge B$ retaining only terms with disjoint basis blades.
    pub fn wedge(&self, rhs: &Self) -> Self {
        let mut out = [0.0; CL41_DIM];
        for (i, &a) in self.coeffs.iter().enumerate() {
            if a == 0.0 {
                continue;
            }
            for (j, &b) in rhs.coeffs.iter().enumerate() {
                if b == 0.0 || (i & j) != 0 {
                    continue;
                }
                let (blade, sign) = basis_mul(i, j);
                out[blade] += sign * a * b;
            }
        }
        Self { coeffs: out }
    }

    /// Reversion $\tilde{A}$ negating grades $k \equiv 2, 3 \pmod 4$.
    pub fn reverse(&self) -> Self {
        let mut out = [0.0; CL41_DIM];
        for (i, &c) in self.coeffs.iter().enumerate() {
            out[i] = c * reverse_sign(i);
        }
        Self { coeffs: out }
    }

    /// Scalar product $\langle A B \rangle_0$.
    /// For grade-1 vectors $u, v$, this equals the exact $Cl(4,1)$ inner product $u \cdot v$.
    pub fn scalar_product(&self, rhs: &Self) -> f64 {
        let mut acc = 0.0;
        for (i, &a) in self.coeffs.iter().enumerate() {
            if a == 0.0 {
                continue;
            }
            let b = rhs.coeffs[i];
            if b == 0.0 {
                continue;
            }
            let (_, sign) = basis_mul(i, i);
            acc += sign * a * b;
        }
        acc
    }

    /// Project onto a single grade `k in 0..=5`.
    pub fn grade_project(&self, grade: u32) -> Self {
        let mut out = [0.0; CL41_DIM];
        for (i, &c) in self.coeffs.iter().enumerate() {
            if i.count_ones() == grade {
                out[i] = c;
            }
        }
        Self { coeffs: out }
    }

    /// Euclidean L2 norm over the 32 blade coefficients (for numerical residual checks).
    pub fn coeff_l2_norm(&self) -> f64 {
        self.coeffs.iter().map(|c| c * c).sum::<f64>().sqrt()
    }

    /// Convert to `zen8_witness::Cl41GradeEnergies` (squared energy across grades 0..=5).
    pub fn to_grade_energies(&self) -> Cl41GradeEnergies {
        let mut grades = [0.0f64; 6];
        for (i, &c) in self.coeffs.iter().enumerate() {
            grades[i.count_ones() as usize] += c * c;
        }
        Cl41GradeEnergies::from_array(grades)
    }

    /// Verify all coefficients are finite.
    pub fn validate_finite(&self, field: &'static str) -> Result<(), JinError> {
        for (i, &c) in self.coeffs.iter().enumerate() {
            if !c.is_finite() {
                return Err(JinError::InvalidField {
                    field,
                    reason: format!("non-finite Cl(4,1) coefficient at blade {i}: {c}"),
                });
            }
        }
        Ok(())
    }
}

/// Normalized null point on the $Cl(4,1)$ conformal horosphere:
/// $$P(x) = x + \frac{1}{2}\|x\|^2 e_\infty + e_0.$$
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConformalPoint {
    mv: Cl41Multivector,
}

impl ConformalPoint {
    /// Lift a 3D Euclidean point $x \in \mathbb{R}^3$ onto the $Cl(4,1)$ conformal horosphere.
    pub fn from_euclidean(x: [f64; 3]) -> Result<Self, JinError> {
        for (idx, &v) in x.iter().enumerate() {
            if !v.is_finite() {
                return Err(JinError::InvalidField {
                    field: "euclidean_point",
                    reason: format!("non-finite coordinate at axis {idx}: {v}"),
                });
            }
        }
        let norm_sq = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
        let mv = Cl41Multivector::from_vec3(x)
            .add(&Cl41Multivector::e_inf().scale(0.5 * norm_sq))
            .add(&Cl41Multivector::e_origin());
        Ok(Self { mv })
    }

    /// Normalize a grade-1 conformal null multivector into a canonical horosphere point
    /// with $e_0$ weight $w = -P \cdot e_\infty = 1$.
    pub fn from_grade1_normalized(mv: &Cl41Multivector) -> Result<Self, JinError> {
        mv.validate_finite("conformal_point")?;
        let g1 = mv.grade_project(1);
        let weight = -g1.scalar_product(&Cl41Multivector::e_inf());
        if !weight.is_finite() || weight.abs() <= EPS {
            return Err(JinError::DegenerateConformalWeight(weight));
        }
        let scaled = g1.scale(1.0 / weight);
        // Extract Euclidean coordinates and re-embed cleanly on the null cone while verifying
        // null residual.
        let x = [
            scaled.coeffs[BIT_E1],
            scaled.coeffs[BIT_E2],
            scaled.coeffs[BIT_E3],
        ];
        Self::from_euclidean(x)
    }

    /// Conformal origin $P(0) = e_0$.
    pub fn origin() -> Self {
        Self {
            mv: Cl41Multivector::e_origin(),
        }
    }

    /// Recover the underlying Euclidean coordinates $x \in \mathbb{R}^3$.
    #[inline]
    pub fn to_euclidean(&self) -> [f64; 3] {
        [
            self.mv.coeffs[BIT_E1],
            self.mv.coeffs[BIT_E2],
            self.mv.coeffs[BIT_E3],
        ]
    }

    /// Access the full 32-component $Cl(4,1)$ multivector.
    #[inline]
    pub fn as_multivector(&self) -> &Cl41Multivector {
        &self.mv
    }

    /// Exact $Cl(4,1)$ conformal inner product $P(x) \cdot P(y) = -\frac{1}{2}\|x - y\|^2$.
    #[inline]
    pub fn inner_product(&self, other: &Self) -> f64 {
        self.mv.scalar_product(&other.mv)
    }

    /// Exact $Cl(4,1)$ conformal squared distance $-2 (P(x) \cdot P(y)) = \|x - y\|^2$.
    #[inline]
    pub fn conformal_distance_sq(&self, other: &Self) -> f64 {
        (-2.0 * self.inner_product(other)).max(0.0)
    }

    /// Numerically stable Euclidean distance $\|x - y\|_2$ (mathematically equal to
    /// $\sqrt{-2 (P(x) \cdot P(y))}$ without catastrophic cancellation when $x \approx y$).
    #[inline]
    pub fn euclidean_distance(&self, other: &Self) -> f64 {
        let a = self.to_euclidean();
        let b = other.to_euclidean();
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let dz = a[2] - b[2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    }

    /// Null-cone residual $|P(x) \cdot P(x)|$ (0.0 for exact conformal points).
    #[inline]
    pub fn null_residual(&self) -> f64 {
        self.mv.scalar_product(&self.mv).abs()
    }

    /// Projective weight $-P(x) \cdot e_\infty$ (1.0 for normalized points).
    #[inline]
    pub fn projective_weight(&self) -> f64 {
        -self.mv.scalar_product(&Cl41Multivector::e_inf())
    }
}

/// Even-grade unit conformal versor $V \in Cl^+(4,1)$ satisfying $V \tilde{V} = 1$.
///
/// Acts via the sandwich product $x \mapsto V x \tilde{V}$, preserving the $Cl(4,1)$ inner
/// product $(V A \tilde{V}) \cdot (V B \tilde{V}) = A \cdot B$ across translations, rotations,
/// dilations, and arbitrary compositions thereof.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConformalRotor {
    mv: Cl41Multivector,
}

impl ConformalRotor {
    /// Identity rotor $V = 1$.
    #[inline]
    pub fn identity() -> Self {
        Self {
            mv: Cl41Multivector::scalar(1.0),
        }
    }

    /// Pure translation rotor $T_t = 1 - \frac{1}{2} t \wedge e_\infty$ mapping $P(x) \mapsto P(x + t)$.
    pub fn translation(t: [f64; 3]) -> Result<Self, JinError> {
        for (i, &c) in t.iter().enumerate() {
            if !c.is_finite() {
                return Err(JinError::InvalidField {
                    field: "translation",
                    reason: format!("non-finite component at axis {i}: {c}"),
                });
            }
        }
        let tv = Cl41Multivector::from_vec3(t);
        let bi = tv.wedge(&Cl41Multivector::e_inf());
        let mv = Cl41Multivector::scalar(1.0).sub(&bi.scale(0.5));
        Ok(Self { mv })
    }

    /// Pure 3D spatial rotation rotor $R = \cos(\theta/2) - \sin(\theta/2) B$ about `axis`
    /// by `angle_rad` radians (right-hand rule).
    pub fn rotation_axis_angle(axis: [f64; 3], angle_rad: f64) -> Result<Self, JinError> {
        if !angle_rad.is_finite() {
            return Err(JinError::InvalidField {
                field: "angle_rad",
                reason: format!("non-finite rotation angle {angle_rad}"),
            });
        }
        for (i, &c) in axis.iter().enumerate() {
            if !c.is_finite() {
                return Err(JinError::InvalidField {
                    field: "axis",
                    reason: format!("non-finite axis component at {i}: {c}"),
                });
            }
        }
        let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        if norm <= EPS {
            return Err(JinError::InvalidField {
                field: "axis",
                reason: "rotation axis must be non-zero".into(),
            });
        }
        let ux = axis[0] / norm;
        let uy = axis[1] / norm;
        let uz = axis[2] / norm;

        // Unit bivector dual to u in Cl(3,0):
        // B = ux * (e2 ^ e3) + uy * (e3 ^ e1) + uz * (e1 ^ e2).
        // Notice e3 ^ e1 = - e1 ^ e3, so coeff[BIT_E1 | BIT_E3] = -uy.
        let mut b = Cl41Multivector::zero();
        b.coeffs[BIT_E2 | BIT_E3] = ux;
        b.coeffs[BIT_E1 | BIT_E3] = -uy;
        b.coeffs[BIT_E1 | BIT_E2] = uz;

        let half = 0.5 * angle_rad;
        let mv = Cl41Multivector::scalar(half.cos()).sub(&b.scale(half.sin()));
        Ok(Self { mv })
    }

    /// Uniform dilation rotor $D_\lambda = \cosh(\gamma/2) - \sinh(\gamma/2)(e_\infty \wedge e_0)$
    /// with $\gamma = \ln \lambda$, $\lambda > 0$.
    ///
    /// Satisfies $D_\lambda P(x) \tilde{D}_\lambda = \lambda^{-1} P(\lambda x)$, preserving exact
    /// unnormalized inner products and scaling normalized Euclidean distances by $\lambda$.
    pub fn dilation(scale: f64) -> Result<Self, JinError> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(JinError::InvalidField {
                field: "scale",
                reason: format!("dilation scale must be finite and > 0, got {scale}"),
            });
        }
        let half_gamma = 0.5 * scale.ln();
        let e_plane = Cl41Multivector::e_inf().wedge(&Cl41Multivector::e_origin());
        let mv = Cl41Multivector::scalar(half_gamma.cosh()).sub(&e_plane.scale(half_gamma.sinh()));
        Ok(Self { mv })
    }

    /// Compose two conformal rotors: `self.compose(&other)` applies `other` first, then `self`.
    pub fn compose(&self, other: &Self) -> Self {
        Self {
            mv: self.mv.geometric_product(&other.mv),
        }
    }

    /// Exact inverse rotor $\tilde{V}$ (since $V \tilde{V} = 1$).
    pub fn inverse(&self) -> Self {
        Self {
            mv: self.mv.reverse(),
        }
    }

    /// Access the underlying 32-component $Cl(4,1)$ multivector.
    #[inline]
    pub fn as_multivector(&self) -> &Cl41Multivector {
        &self.mv
    }

    /// Exact versor sandwich product $V X \tilde{V}$.
    pub fn sandwich(&self, x: &Cl41Multivector) -> Cl41Multivector {
        self.mv
            .geometric_product(x)
            .geometric_product(&self.mv.reverse())
    }

    /// Apply $V P(x) \tilde{V}$ without projective renormalization.
    /// Preserves the $Cl(4,1)$ inner product identically:
    /// `apply_point_raw(a).scalar_product(&apply_point_raw(b)) == a.inner_product(b)`.
    pub fn apply_point_raw(&self, p: &ConformalPoint) -> Cl41Multivector {
        self.sandwich(p.as_multivector())
    }

    /// Apply $V P(x) \tilde{V}$ and normalize onto the horosphere ($e_0$ weight = 1).
    pub fn apply_point(&self, p: &ConformalPoint) -> Result<ConformalPoint, JinError> {
        let raw = self.apply_point_raw(p);
        ConformalPoint::from_grade1_normalized(&raw)
    }

    /// Uniform dilation scale factor induced on normalized Euclidean distances.
    /// Computed from $V e_\infty \tilde{V} = \lambda e_\infty$ via $-(V e_\infty \tilde{V}) \cdot e_0 = \lambda$.
    pub fn dilation_factor(&self) -> f64 {
        let mapped_inf = self.sandwich(&Cl41Multivector::e_inf());
        -mapped_inf.scalar_product(&Cl41Multivector::e_origin())
    }

    /// Unit-versor error $\|V \tilde{V} - 1\|_2$.
    pub fn unit_norm_error(&self) -> f64 {
        let prod = self.mv.geometric_product(&self.mv.reverse());
        prod.sub(&Cl41Multivector::scalar(1.0)).coeff_l2_norm()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_basis_and_horosphere_inner_product() {
        let e_inf = Cl41Multivector::e_inf();
        let e_0 = Cl41Multivector::e_origin();
        assert!(e_inf.scalar_product(&e_inf).abs() < 1e-12);
        assert!(e_0.scalar_product(&e_0).abs() < 1e-12);
        assert!((e_inf.scalar_product(&e_0) + 1.0).abs() < 1e-12);

        let a = ConformalPoint::from_euclidean([1.5, -2.0, 0.75]).unwrap();
        let b = ConformalPoint::from_euclidean([-0.5, 3.25, 4.0]).unwrap();
        assert!(a.null_residual() < 1e-12);
        assert!(b.null_residual() < 1e-12);

        let dx: f64 = 1.5 - (-0.5);
        let dy: f64 = -2.0 - 3.25;
        let dz: f64 = 0.75 - 4.0;
        let expected_dist = (dx * dx + dy * dy + dz * dz).sqrt();
        assert!((a.euclidean_distance(&b) - expected_dist).abs() < 1e-12);
        assert!((a.inner_product(&b) + 0.5 * expected_dist * expected_dist).abs() < 1e-12);
    }

    #[test]
    fn conformal_rotors_preserve_inner_products_and_transform_exact() {
        let t = ConformalRotor::translation([2.5, -1.25, 3.0]).unwrap();
        let r = ConformalRotor::rotation_axis_angle([0.0, 0.0, 1.0], std::f64::consts::FRAC_PI_2)
            .unwrap();
        let d = ConformalRotor::dilation(2.5).unwrap();
        let v = t.compose(&r).compose(&d);

        assert!(v.unit_norm_error() < 1e-12);
        assert!((v.dilation_factor() - 2.5).abs() < 1e-12);

        let p1 = ConformalPoint::from_euclidean([1.0, 0.0, -0.5]).unwrap();
        let p2 = ConformalPoint::from_euclidean([-2.0, 1.5, 0.25]).unwrap();

        // Unnormalized sandwich product preserves exact Cl(4,1) inner product!
        let raw1 = v.apply_point_raw(&p1);
        let raw2 = v.apply_point_raw(&p2);
        assert!((raw1.scalar_product(&raw2) - p1.inner_product(&p2)).abs() < 1e-11);

        // Normalized Euclidean coordinates: scale by 2.5, rotate +90deg around Z, translate.
        // p1 = (1, 0, -0.5) -> d: (2.5, 0, -1.25) -> r: (0, 2.5, -1.25) -> t: (2.5, 1.25, 1.75)
        let q1 = v.apply_point(&p1).unwrap();
        let q2 = v.apply_point(&p2).unwrap();
        let e1 = q1.to_euclidean();
        assert!((e1[0] - 2.5).abs() < 1e-11);
        assert!((e1[1] - 1.25).abs() < 1e-11);
        assert!((e1[2] - 1.75).abs() < 1e-11);

        // Normalized distances scale by exact dilation factor 2.5.
        assert!((q1.euclidean_distance(&q2) - 2.5 * p1.euclidean_distance(&p2)).abs() < 1e-11);

        // Exact inverse recovers original point.
        let back = v.inverse().apply_point(&q1).unwrap();
        assert!(back.euclidean_distance(&p1) < 1e-11);
    }
}
