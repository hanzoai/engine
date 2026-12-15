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
    DequantizeSymmetricI8,
    Int32Relu,
    Int32Clamp,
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

/// Dequantizes `i8` values to `i32` using an exact Q16.16 fixed-point
/// multiplier (`scale_q16 > 0`) and `RoundingMode::RoundHalfToEven`.
pub fn dequantize_symmetric_i8(
    input: &[i8],
    scale_q16: i32,
    profile: &ExecutionProfile,
) -> Result<Vec<i32>, ProfileError> {
    if scale_q16 <= 0 {
        return Err(ProfileError::InvalidScale(scale_q16));
    }

    let mut out = Vec::with_capacity(input.len());
    let scale = i64::from(scale_q16);

    for &val in input {
        let prod = i64::from(val) * scale;
        let quot = prod >> 16;
        let rem = prod & 0xFFFF;
        let half = 1i64 << 15;

        let rounded = if rem > half || (rem == half && (quot & 1) != 0) {
            quot + 1
        } else {
            quot
        };

        let clamped = match profile.overflow {
            OverflowPolicy::Saturating => {
                rounded.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
            }
            OverflowPolicy::Checked => {
                i32::try_from(rounded).map_err(|_| ProfileError::Overflow)?
            }
        };
        out.push(clamped);
    }

    Ok(out)
}

/// Deterministic element-wise `max(0, x)` for `i32` tensors.
pub fn int32_relu(input: &[i32]) -> Vec<i32> {
    input.iter().map(|&x| x.max(0)).collect()
}

/// Deterministic element-wise `clamp(min, max)` for `i32` tensors.
pub fn int32_clamp(input: &[i32], min: i32, max: i32) -> Vec<i32> {
    input.iter().map(|&x| x.clamp(min, max)).collect()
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

/// Computes a deterministic 32-byte commitment over the profile header and
/// canonical output bytes (FNV-1a / SipHash-free deterministic 256-bit mixer).
pub fn commitment_digest(profile: &ExecutionProfile, canonical_bytes: &[u8]) -> [u8; 32] {
    let mut state: [u64; 4] = [
        0x6a09e667f3bcc908,
        0xbb67ae8584caa73b,
        0x3c6ef372fe94f82b,
        0xa54ff53a5f1d36f1,
    ];

    let header = [
        match profile.version {
            ProfileVersion::V1 => 1u8,
        },
        match profile.rounding {
            RoundingMode::RoundHalfToEven => 1u8,
        },
        match profile.overflow {
            OverflowPolicy::Saturating => 1u8,
            OverflowPolicy::Checked => 2u8,
        },
    ];

    for &b in header.iter().chain(canonical_bytes.iter()) {
        for (i, s) in state.iter_mut().enumerate() {
            *s ^= u64::from(b).wrapping_add((i as u64).wrapping_mul(0x9e3779b97f4a7c15));
            *s = s.wrapping_mul(0xbf58476d1ce4e5b9).rotate_left(27);
        }
    }

    let mut out = [0u8; 32];
    for (i, s) in state.iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(&s.to_le_bytes());
    }
    out
}

/// A canonical test-corpus case for verifying bit-identical cross-backend parity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CorpusCase {
    pub name: &'static str,
    pub a: Vec<i8>,
    pub b: Vec<i8>,
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub scale_q16: i32,
    pub expected_commitment: [u8; 32],
}

/// Runs a canonical `int8_matmul -> int32_relu -> quantize_symmetric_i8 -> dequantize_symmetric_i8`
/// pipeline and verifies its commitment digest matches `case.expected_commitment`.
pub fn verify_corpus_case(
    case: &CorpusCase,
    profile: &ExecutionProfile,
) -> Result<bool, ProfileError> {
    let mat = int8_matmul(&case.a, &case.b, case.m, case.k, case.n, profile)?;
    let relu = int32_relu(&mat);
    let quant = quantize_symmetric_i8(&relu, case.scale_q16, profile)?;
    let dequant = dequantize_symmetric_i8(&quant, case.scale_q16, profile)?;
    let bytes = canonical_serialize_i32(&dequant);
    Ok(commitment_digest(profile, &bytes) == case.expected_commitment)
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

    #[test]
    fn test_dequantize_and_relu_and_commitment() {
        let profile = ExecutionProfile::default();
        let q = vec![-2i8, 0, 3, 4];
        let dq = dequantize_symmetric_i8(&q, 2 << 16, &profile).unwrap();
        assert_eq!(dq, vec![-4, 0, 6, 8]);
        assert_eq!(int32_relu(&dq), vec![0, 0, 6, 8]);
        assert_eq!(int32_clamp(&dq, -2, 6), vec![-2, 0, 6, 6]);

        let bytes = canonical_serialize_i32(&dq);
        let d1 = commitment_digest(&profile, &bytes);
        let d2 = commitment_digest(&profile, &bytes);
        assert_eq!(d1, d2);

        let sat_profile = ExecutionProfile {
            overflow: OverflowPolicy::Saturating,
            ..profile
        };
        assert_ne!(d1, commitment_digest(&sat_profile, &bytes));
    }

    #[test]
    fn test_overflow_checked_vs_saturating() {
        let checked = ExecutionProfile::default();
        let sat = ExecutionProfile {
            overflow: OverflowPolicy::Saturating,
            ..checked
        };
        // 128 overflows i8::MAX (127)
        assert_eq!(
            quantize_symmetric_i8(&[128], 1 << 16, &checked).unwrap_err(),
            ProfileError::Overflow
        );
        assert_eq!(
            quantize_symmetric_i8(&[128], 1 << 16, &sat).unwrap(),
            vec![127]
        );
    }

    #[test]
    fn test_verify_corpus_case() {
        let profile = ExecutionProfile::default();
        let a = vec![1i8, -2, 3, 4];
        let b = vec![2i8, 0, -1, 3];
        let mat = int8_matmul(&a, &b, 2, 2, 2, &profile).unwrap();
        let relu = int32_relu(&mat);
        let quant = quantize_symmetric_i8(&relu, 1 << 16, &profile).unwrap();
        let dequant = dequantize_symmetric_i8(&quant, 1 << 16, &profile).unwrap();
        let expected_commitment = commitment_digest(&profile, &canonical_serialize_i32(&dequant));

        let case = CorpusCase {
            name: "2x2_int8_matmul_relu_q16",
            a,
            b,
            m: 2,
            k: 2,
            n: 2,
            scale_q16: 1 << 16,
            expected_commitment,
        };
        assert!(verify_corpus_case(&case, &profile).unwrap());
    }
}
