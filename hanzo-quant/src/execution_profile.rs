//! Canonical, versioned deterministic AI execution profiles (Issue #65).
//!
//! Defines exact integer arithmetic, fixed-point quantization scales, rounding,
//! overflow handling, canonical serialization, and explicit rejection of
//! unsupported floating-point operations.

use std::fmt;

/// Version of the canonical execution profile specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProfileVersion {
    V1,
}

/// Deterministic rounding mode for fixed-point scaling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RoundingMode {
    /// IEEE-style round-to-nearest, ties to even.
    RoundHalfToEven,
}

/// Overflow handling policy for integer accumulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OverflowPolicy {
    /// Clamp to `i32::MIN..=i32::MAX` / `i8::MIN..=i8::MAX`.
    Saturating,
    /// Return `ProfileError::Overflow` on arithmetic overflow.
    Checked,
}

/// Operators explicitly eligible under a deterministic execution profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SupportedOp {
    Int8MatMul,
    QuantizeSymmetricI8,
}

/// Errors returned when an operation violates the deterministic profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProfileError {
    /// Floating-point operations are explicitly excluded, never silently treated as deterministic.
    UnsupportedFloatOp(String),
    /// Arithmetic overflow occurred under `OverflowPolicy::Checked`.
    Overflow,
    /// Matrix or vector dimensions do not match.
    DimensionMismatch { expected: usize, actual: usize },
    /// Quantization scale must be strictly positive.
    InvalidScale(i32),
}

impl fmt::Display for ProfileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedFloatOp(op) => {
                write!(f, "unsupported floating-point operation in deterministic profile: {op}")
            }
            Self::Overflow => write!(f, "integer overflow under checked overflow policy"),
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
            Self::InvalidScale(s) => write!(f, "invalid fixed-point scale (must be > 0): {s}"),
        }
    }
}

impl std::error::Error for ProfileError {}

/// Canonical, versioned execution profile for deterministic CPU/GPU parity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExecutionProfile {
    pub version: ProfileVersion,
    pub rounding: RoundingMode,
    pub overflow: OverflowPolicy,
}

impl Default for ExecutionProfile {
    fn default() -> Self {
        Self {
            version: ProfileVersion::V1,
            rounding: RoundingMode::RoundHalfToEven,
            overflow: OverflowPolicy::Checked,
        }
    }
}

/// Explicitly rejects floating-point operations so they are never silently
/// treated as deterministic.
pub fn reject_float_op(op_name: &str) -> Result<(), ProfileError> {
    Err(ProfileError::UnsupportedFloatOp(op_name.to_string()))
}

/// Canonical row-major `i8` matrix multiplication `(m x k) * (k x n) -> (m x n)`
/// with `i32` accumulation and deterministic operation ordering.
pub fn int8_matmul(
    a: &[i8],
    b: &[i8],
    m: usize,
    k: usize,
    n: usize,
    profile: &ExecutionProfile,
) -> Result<Vec<i32>, ProfileError> {
    if a.len() != m * k {
        return Err(ProfileError::DimensionMismatch {
            expected: m * k,
            actual: a.len(),
        });
    }
    if b.len() != k * n {
        return Err(ProfileError::DimensionMismatch {
            expected: k * n,
            actual: b.len(),
        });
    }

    let mut out = vec![0i32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc: i32 = 0;
            for idx in 0..k {
                let prod = i32::from(a[row * k + idx]) * i32::from(b[idx * n + col]);
                acc = match profile.overflow {
                    OverflowPolicy::Saturating => acc.saturating_add(prod),
                    OverflowPolicy::Checked => acc.checked_add(prod).ok_or(ProfileError::Overflow)?,
                };
            }
            out[row * n + col] = acc;
        }
    }
    Ok(out)
}

/// Quantizes `i32` values to `i8` using an exact Q16.16 fixed-point divisor
/// (`scale_q16 > 0`) and `RoundingMode::RoundHalfToEven`.
pub fn quantize_symmetric_i8(
    input: &[i32],
    scale_q16: i32,
    profile: &ExecutionProfile,
) -> Result<Vec<i8>, ProfileError> {
    if scale_q16 <= 0 {
        return Err(ProfileError::InvalidScale(scale_q16));
    }

    let mut out = Vec::with_capacity(input.len());
    let divisor = i64::from(scale_q16);

    for &val in input {
        let scaled = i64::from(val) << 16;
        let quot = scaled / divisor;
        let rem = (scaled % divisor).abs();
        let half = divisor / 2;

        let rounded = if rem > half || (rem == half && divisor % 2 == 0 && (quot & 1) != 0) {
            if scaled >= 0 {
                quot + 1
            } else {
                quot - 1
            }
        } else {
            quot
        };

        let clamped = match profile.overflow {
            OverflowPolicy::Saturating => rounded.clamp(i64::from(i8::MIN), i64::from(i8::MAX)) as i8,
            OverflowPolicy::Checked => {
                i8::try_from(rounded).map_err(|_| ProfileError::Overflow)?
            }
        };
        out.push(clamped);
    }

    Ok(out)
}

/// Serializes `i32` outputs into canonical little-endian bytes for
/// cross-backend output commitments.
pub fn canonical_serialize_i32(data: &[i32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_int8_matmul_canonical() {
        let profile = ExecutionProfile::default();
        let a = vec![1i8, 2, 3, 4];
        let b = vec![5i8, 6, 7, 8];
        let c = int8_matmul(&a, &b, 2, 2, 2, &profile).unwrap();
        assert_eq!(c, vec![19, 22, 43, 50]);
        assert_eq!(
            canonical_serialize_i32(&c),
            [19i32, 22, 43, 50]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>()
        );
    }

    #[test]
    fn test_quantize_symmetric_i8_round_half_to_even() {
        let profile = ExecutionProfile::default();
        // scale_q16 = 2 << 16 (divide by 2)
        let input = vec![1, 2, 3, 5, -3];
        let q = quantize_symmetric_i8(&input, 2 << 16, &profile).unwrap();
        // 1/2 -> 0 (even), 2/2 -> 1, 3/2 -> 2 (even), 5/2 -> 2 (even), -3/2 -> -2 (even)
        assert_eq!(q, vec![0, 1, 2, 2, -2]);
    }

    #[test]
    fn test_reject_float_op() {
        let err = reject_float_op("f32_softmax").unwrap_err();
        assert_eq!(
            err,
            ProfileError::UnsupportedFloatOp("f32_softmax".to_string())
        );
    }
}
