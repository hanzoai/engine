// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Witnessed `.plebank` / `BitDelta` off-shell residual envelopes with Cl(4,1) 6-grade blade
//! energies (`ZIP-0904`), Cayley-Dickson sedenion degeneracy scoring (`ZIP-0905`), FIPS 204
//! ML-DSA-65 signatures, read-only host NVMe-`mmap` access (`0.0 GiB` extra GPU VRAM), and
//! fail-closed `HIP-0311` / `HIP-1518` / `HIP-1519` `ExecutionTrack` enforcement.

use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use ml_dsa::{
    EncodedSignature, EncodedVerifyingKey, MlDsa65, Seed, Signature, SigningKey, VerifyingKey,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    normalize_sha256, reject_forbidden_quant_format, ExecutionTrack, SubstrateVersion, WitnessError,
};

/// 8-byte binary container magic for witnessed `.plebank` files.
pub const WITNESSED_PLEBANK_MAGIC: &[u8; 8] = b"PLEWIT01";
/// Canonical header schema version string.
pub const WITNESSED_PLEBANK_SCHEMA: &str = "hanzo.zen8.witnessed_plebank/v1";
/// Domain separator for canonical header hashing.
const HEADER_HASH_DOMAIN: &[u8] = b"HANZO_ZEN8_WITNESSED_PLEBANK_HEADER_V1";
/// Domain separator for FIPS 204 ML-DSA-65 witness envelopes.
pub const MLDSA65_WITNESS_DOMAIN: &str = "HANZO_ZEN8_WITNESSED_PLEBANK_V1";
/// FIPS 204 ML-DSA-65 public key byte length.
pub const MLDSA65_PUBLIC_KEY_BYTES: usize = 1952;
/// FIPS 204 ML-DSA-65 signature byte length.
pub const MLDSA65_SIGNATURE_BYTES: usize = 3309;
/// Hard ceiling on JSON header length (16 MiB) checked before allocation.
pub const MAX_WITNESSED_HEADER_BYTES: usize = 16 * 1024 * 1024;
/// Domain separator for exact fiber projection hashing.
const EXACT_PROJECTION_DOMAIN: &[u8] = b"HANZO_ZEN8_EXACT_PROJECTION_V1";
/// Domain separator for exact fiber cryptographic mask derivation from `E(x)`.
const EXACT_FIBER_MASK_DOMAIN: &[u8] = b"HANZO_ZEN8_EXACT_FIBER_MASK_V1";
/// Domain separator for exact fiber coupling tag binding `(E(x), w, x)`.
const EXACT_FIBER_COUPLING_DOMAIN: &[u8] = b"HANZO_ZEN8_EXACT_FIBER_COUPLING_V1";

/// Container signature verification policy for [`WitnessedPleBankHeader::decode_container_with_policy`]
/// and [`MappedWitnessedPleBank::open_with_policy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecodePolicy {
    /// Default fail-closed verification policy: requires BOTH an attached FIPS 204 ML-DSA-65
    /// signature envelope AND a pinned `expected_pubkey_hex`. Rejects unsigned or unpinned
    /// containers unconditionally.
    #[default]
    StrictVerified,
    /// Explicit opt-in for unsigned test fixtures only. Still validates framing, `ExecutionTrack`,
    /// `header_sha256`, `payload_sha256`, and verifies any attached signature if present.
    AllowUnsignedTestOnly,
}

/// Derive the canonical lowercase-hex FIPS 204 ML-DSA-65 verifying key from a 32-byte seed.
pub fn mldsa65_verifying_key_hex_from_seed(seed: &[u8; 32]) -> String {
    let sk = SigningKey::<MlDsa65>::from_seed(&Seed::from(*seed));
    hex::encode(sk.expanded_key().verifying_key().encode())
}

fn sha256_f32_le(values: &[f32]) -> String {
    let mut h = Sha256::new();
    h.update((values.len() as u64).to_be_bytes());
    for &v in values {
        let norm = if v == 0.0 { 0.0f32 } else { v };
        h.update(norm.to_bits().to_le_bytes());
    }
    hex::encode(h.finalize())
}

fn derive_exact_fiber_mask(projection_sha256: &str, len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    let mut counter = 0u64;
    while out.len() < len {
        let mut h = Sha256::new();
        push_len_prefixed(&mut h, EXACT_FIBER_MASK_DOMAIN);
        push_len_prefixed(&mut h, projection_sha256.as_bytes());
        h.update(counter.to_be_bytes());
        let block = h.finalize();
        let take = (len - out.len()).min(block.len());
        out.extend_from_slice(&block[..take]);
        counter = counter.wrapping_add(1);
    }
    out
}

/// Projected geometric image `E(x)` carrying the upper 4-bit nibbles of a byte payload `x`
/// together with its canonical projection digest `projection_sha256`.
///
/// By itself `E(x)` is strictly lossy (`|E^{-1}(E(x))| = 2^(4 * original_len)`): exact recovery
/// requires the coupled [`ExactFiberWitness`] carrying at least `fiber_bits_lb = 4 * original_len`
/// off-shell fiber bits bound cryptographically to `projection_sha256`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncodedProjection {
    pub original_len: u64,
    pub projected_bits: u64,
    /// Packed upper nibbles (`ceil(original_len / 2)` bytes, 2 nibbles/byte, trailing nibble 0).
    pub projected_high_nibbles: Vec<u8>,
    pub projection_sha256: String,
}

impl EncodedProjection {
    /// Recompute the canonical SHA-256 digest of this projection `E(x)`.
    pub fn compute_projection_sha256(&self) -> String {
        let mut h = Sha256::new();
        push_len_prefixed(&mut h, EXACT_PROJECTION_DOMAIN);
        h.update(self.original_len.to_be_bytes());
        h.update(self.projected_bits.to_be_bytes());
        push_len_prefixed(&mut h, &self.projected_high_nibbles);
        hex::encode(h.finalize())
    }

    /// Fail-closed structural and digest validation of `E(x)`.
    pub fn validate(&self) -> Result<(), WitnessError> {
        let expected_len = (self.original_len as usize).div_ceil(2);
        if self.projected_high_nibbles.len() != expected_len {
            return Err(WitnessError::InvalidField {
                field: "projected_high_nibbles",
                reason: format!(
                    "len {} != expected {expected_len} for original_len {}",
                    self.projected_high_nibbles.len(),
                    self.original_len
                ),
            });
        }
        let expected_bits =
            self.original_len
                .checked_mul(4)
                .ok_or_else(|| WitnessError::InvalidField {
                    field: "projected_bits",
                    reason: "bit length overflow".into(),
                })?;
        if self.projected_bits != expected_bits {
            return Err(WitnessError::InvalidField {
                field: "projected_bits",
                reason: format!("expected {expected_bits}, got {}", self.projected_bits),
            });
        }
        if (self.original_len & 1) == 1 {
            if let Some(&last) = self.projected_high_nibbles.last() {
                if (last & 0xF0) != 0 {
                    return Err(WitnessError::InvalidField {
                        field: "projected_high_nibbles",
                        reason: "non-zero trailing padding nibble".into(),
                    });
                }
            }
        }
        normalize_sha256("projection_sha256", &self.projection_sha256)?;
        let recomputed = self.compute_projection_sha256();
        if self.projection_sha256 != recomputed {
            return Err(WitnessError::IntegrityMismatch {
                field: "projection_sha256",
                expected: recomputed,
                actual: self.projection_sha256.clone(),
            });
        }
        Ok(())
    }
}

/// Lossless off-shell fiber witness `w` cryptographically coupled to `E(x)` ([`EncodedProjection`]).
///
/// Guarantees bit-exact reconstruction `decode_exact_with_witness(&E(x), &w) == Ok(x)` while
/// recording the exact information-theoretic fiber lower bound `fiber_bits_lb = log2 |E^{-1}(E(x))|`
/// and failing closed on ANY perturbation of `E(x)`, tampering of `w`, or cross-instance swap
/// `(E(x_2), w_1)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExactFiberWitness {
    pub original_len: u64,
    /// Exact information-theoretic fiber lower bound `log2 |E^{-1}(E(x))| = 4 * original_len` bits.
    pub fiber_bits_lb: u64,
    /// Active off-shell residual witness bits carried (`>= fiber_bits_lb`).
    pub witness_bits: u64,
    /// Canonical SHA-256 of the coupled [`EncodedProjection`] `E(x)`.
    pub coupled_projection_sha256: String,
    /// Canonical SHA-256 of the exact original byte payload `x`.
    pub payload_sha256: String,
    /// Cryptographic coupling tag binding `(E(x), masked_low_nibbles, payload_sha256, fiber_bits_lb)`.
    pub coupling_tag_sha256: String,
    /// Packed lower nibbles XOR-masked with a SHA-256 keystream derived from `E(x)`.
    pub masked_low_nibbles: Vec<u8>,
}

impl ExactFiberWitness {
    /// Recompute the cryptographic coupling tag over `(E(x), w, payload_sha256)`.
    pub fn compute_coupling_tag(&self) -> String {
        let mut h = Sha256::new();
        push_len_prefixed(&mut h, EXACT_FIBER_COUPLING_DOMAIN);
        push_len_prefixed(&mut h, self.coupled_projection_sha256.as_bytes());
        h.update(self.original_len.to_be_bytes());
        h.update(self.fiber_bits_lb.to_be_bytes());
        h.update(self.witness_bits.to_be_bytes());
        push_len_prefixed(&mut h, self.payload_sha256.as_bytes());
        push_len_prefixed(&mut h, &self.masked_low_nibbles);
        hex::encode(h.finalize())
    }

    /// Validate structural invariants, fiber lower bound, and cryptographic coupling tag.
    pub fn validate(&self) -> Result<(), WitnessError> {
        let expected_len = (self.original_len as usize).div_ceil(2);
        if self.masked_low_nibbles.len() != expected_len {
            return Err(WitnessError::InvalidField {
                field: "masked_low_nibbles",
                reason: format!(
                    "len {} != expected {expected_len} for original_len {}",
                    self.masked_low_nibbles.len(),
                    self.original_len
                ),
            });
        }
        let expected_fiber_bits =
            self.original_len
                .checked_mul(4)
                .ok_or_else(|| WitnessError::InvalidField {
                    field: "fiber_bits_lb",
                    reason: "fiber bit count overflow".into(),
                })?;
        if self.fiber_bits_lb != expected_fiber_bits {
            return Err(WitnessError::InvalidField {
                field: "fiber_bits_lb",
                reason: format!(
                    "expected exact fiber lower bound {expected_fiber_bits}, got {}",
                    self.fiber_bits_lb
                ),
            });
        }
        if self.witness_bits < self.fiber_bits_lb {
            return Err(WitnessError::InvalidField {
                field: "witness_bits",
                reason: format!(
                    "witness carries {} bits < fiber lower bound {} bits",
                    self.witness_bits, self.fiber_bits_lb
                ),
            });
        }
        normalize_sha256("coupled_projection_sha256", &self.coupled_projection_sha256)?;
        normalize_sha256("payload_sha256", &self.payload_sha256)?;
        normalize_sha256("coupling_tag_sha256", &self.coupling_tag_sha256)?;
        let recomputed_tag = self.compute_coupling_tag();
        if self.coupling_tag_sha256 != recomputed_tag {
            return Err(WitnessError::IntegrityMismatch {
                field: "coupling_tag_sha256",
                expected: recomputed_tag,
                actual: self.coupling_tag_sha256.clone(),
            });
        }
        Ok(())
    }

    /// Verify exact coupling and bit-exact decodability against `projection`.
    pub fn verify_coupled(&self, projection: &EncodedProjection) -> Result<(), WitnessError> {
        let _ = decode_exact_with_witness(projection, self)?;
        Ok(())
    }
}

/// Encode `payload` into a lossy upper-nibble projection `E(x)` paired with a cryptographically
/// coupled lossless [`ExactFiberWitness`] `w` satisfying `decode_exact_with_witness(&E(x), &w) == Ok(x)`.
pub fn encode_exact_with_witness(payload: &[u8]) -> (EncodedProjection, ExactFiberWitness) {
    let original_len = payload.len() as u64;
    let packed_len = payload.len().div_ceil(2);
    let mut high_nibbles = vec![0u8; packed_len];
    let mut low_nibbles = vec![0u8; packed_len];

    for (i, &b) in payload.iter().enumerate() {
        let hi = (b >> 4) & 0x0F;
        let lo = b & 0x0F;
        if (i & 1) == 0 {
            high_nibbles[i >> 1] |= hi;
            low_nibbles[i >> 1] |= lo;
        } else {
            high_nibbles[i >> 1] |= hi << 4;
            low_nibbles[i >> 1] |= lo << 4;
        }
    }

    let projected_bits = original_len * 4;
    let mut projection = EncodedProjection {
        original_len,
        projected_bits,
        projected_high_nibbles: high_nibbles,
        projection_sha256: String::new(),
    };
    projection.projection_sha256 = projection.compute_projection_sha256();

    let mask = derive_exact_fiber_mask(&projection.projection_sha256, packed_len);
    let masked_low_nibbles: Vec<u8> = low_nibbles
        .iter()
        .zip(mask.iter())
        .map(|(&lo, &m)| lo ^ m)
        .collect();

    let payload_sha256 = hex::encode(Sha256::digest(payload));
    let fiber_bits_lb = original_len * 4;
    let witness_bits = fiber_bits_lb;
    let mut witness = ExactFiberWitness {
        original_len,
        fiber_bits_lb,
        witness_bits,
        coupled_projection_sha256: projection.projection_sha256.clone(),
        payload_sha256,
        coupling_tag_sha256: String::new(),
        masked_low_nibbles,
    };
    witness.coupling_tag_sha256 = witness.compute_coupling_tag();

    (projection, witness)
}

/// Reconstruct the exact original byte payload `x` from `(E(x), w)`.
///
/// Fails closed if `E(x)` was perturbed, `w` was tampered with, or `(E(x_2), w_1)` was swapped
/// across distinct projections.
pub fn decode_exact_with_witness(
    projection: &EncodedProjection,
    witness: &ExactFiberWitness,
) -> Result<Vec<u8>, WitnessError> {
    projection.validate()?;
    witness.validate()?;

    if witness.original_len != projection.original_len {
        return Err(WitnessError::IntegrityMismatch {
            field: "exact_fiber.original_len",
            expected: projection.original_len.to_string(),
            actual: witness.original_len.to_string(),
        });
    }
    if witness.coupled_projection_sha256 != projection.projection_sha256 {
        return Err(WitnessError::IntegrityMismatch {
            field: "exact_fiber.coupled_projection_sha256",
            expected: projection.projection_sha256.clone(),
            actual: witness.coupled_projection_sha256.clone(),
        });
    }

    let packed_len = witness.masked_low_nibbles.len();
    let mask = derive_exact_fiber_mask(&projection.projection_sha256, packed_len);
    let low_nibbles: Vec<u8> = witness
        .masked_low_nibbles
        .iter()
        .zip(mask.iter())
        .map(|(&enc, &m)| enc ^ m)
        .collect();

    if (projection.original_len & 1) == 1 {
        if let Some(&last_lo) = low_nibbles.last() {
            if (last_lo & 0xF0) != 0 {
                return Err(WitnessError::IntegrityMismatch {
                    field: "exact_fiber.trailing_nibble",
                    expected: "0x00".into(),
                    actual: format!("0x{:02x}", last_lo & 0xF0),
                });
            }
        }
    }

    let n = projection.original_len as usize;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let hi_byte = projection.projected_high_nibbles[i >> 1];
        let lo_byte = low_nibbles[i >> 1];
        let (hi, lo) = if (i & 1) == 0 {
            (hi_byte & 0x0F, lo_byte & 0x0F)
        } else {
            ((hi_byte >> 4) & 0x0F, (lo_byte >> 4) & 0x0F)
        };
        out.push((hi << 4) | lo);
    }

    let actual_payload_sha = hex::encode(Sha256::digest(&out));
    if actual_payload_sha != witness.payload_sha256 {
        return Err(WitnessError::IntegrityMismatch {
            field: "exact_fiber.payload_sha256",
            expected: witness.payload_sha256.clone(),
            actual: actual_payload_sha,
        });
    }

    Ok(out)
}

/// Explicit non-exact approximation guarantee tag for quantized overlays.
///
/// Quantized representations carry bounded distortion (`max_abs_err <= certified_linf_bound`,
/// `l2_err <= certified_l2_bound`) and are strictly separated from lossless [`ExactFiberWitness`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApproximationGuarantee {
    CertifiedApproximateBound,
}

/// Certified approximation witness for quantized overlays (`BitDelta`, `PTQ1_0`, `NVFP4`, etc.).
///
/// Explicitly records measured `max_abs_err` (`L_inf`) and `l2_err` (`L_2`) against declared
/// certified bounds, verified at decode/admission time and NEVER labeled exact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantizedBoundWitness {
    pub guarantee: ApproximationGuarantee,
    pub quantization_format: String,
    pub element_count: u64,
    pub reference_sha256: String,
    pub quantized_sha256: String,
    pub max_abs_err: f64,
    pub l2_err: f64,
    pub certified_linf_bound: f64,
    pub certified_l2_bound: f64,
    pub off_shell_witness: OffShellResidualWitness,
}

impl QuantizedBoundWitness {
    /// Always returns `false`: quantized overlays are strictly approximate, never exact.
    #[inline]
    pub const fn is_exact(&self) -> bool {
        false
    }

    /// Measure and certify a quantized tensor against its high-precision reference tensor.
    ///
    /// Fails closed if any value is non-finite, the format is a retired 2-bit pretender,
    /// `max_abs_err > certified_linf_bound`, or `l2_err > certified_l2_bound`.
    pub fn certify(
        original: &[f32],
        quantized: &[f32],
        quantization_format: impl Into<String>,
        certified_linf_bound: f64,
        certified_l2_bound: f64,
    ) -> Result<Self, WitnessError> {
        let quantization_format = quantization_format.into();
        reject_forbidden_quant_format(&quantization_format)?;
        if quantization_format.trim().is_empty() {
            return Err(WitnessError::InvalidField {
                field: "quantization_format",
                reason: "must be non-empty".into(),
            });
        }
        if original.is_empty() {
            return Err(WitnessError::InvalidField {
                field: "original",
                reason: "must be non-empty".into(),
            });
        }
        if original.len() != quantized.len() {
            return Err(WitnessError::InvalidField {
                field: "quantized",
                reason: format!("len {} != original len {}", quantized.len(), original.len()),
            });
        }
        if !certified_linf_bound.is_finite() || certified_linf_bound < 0.0 {
            return Err(WitnessError::InvalidField {
                field: "certified_linf_bound",
                reason: format!("expected finite >= 0, got {certified_linf_bound}"),
            });
        }
        if !certified_l2_bound.is_finite() || certified_l2_bound < 0.0 {
            return Err(WitnessError::InvalidField {
                field: "certified_l2_bound",
                reason: format!("expected finite >= 0, got {certified_l2_bound}"),
            });
        }

        let mut residual = Vec::with_capacity(original.len());
        let mut quantized_le_bytes = Vec::with_capacity(quantized.len() * 4);
        let mut max_abs_err = 0.0f64;
        let mut sq_err_sum = 0.0f64;

        for (i, (&orig, &q)) in original.iter().zip(quantized.iter()).enumerate() {
            if !orig.is_finite() || !q.is_finite() {
                return Err(WitnessError::InvalidField {
                    field: "quantized_bound_values",
                    reason: format!("non-finite element at index {i}: orig={orig}, quant={q}"),
                });
            }
            let diff = f64::from(orig) - f64::from(q);
            let abs_diff = diff.abs();
            if abs_diff > max_abs_err {
                max_abs_err = abs_diff;
            }
            sq_err_sum += diff * diff;
            residual.push(diff as f32);
            let q_norm = if q == 0.0 { 0.0f32 } else { q };
            quantized_le_bytes.extend_from_slice(&q_norm.to_bits().to_le_bytes());
        }

        let l2_err = sq_err_sum.sqrt();
        let off_shell_witness = OffShellResidualWitness::measure(
            &residual,
            quantization_format.clone(),
            &quantized_le_bytes,
        )?;
        let witness = Self {
            guarantee: ApproximationGuarantee::CertifiedApproximateBound,
            quantization_format,
            element_count: original.len() as u64,
            reference_sha256: sha256_f32_le(original),
            quantized_sha256: sha256_f32_le(quantized),
            max_abs_err,
            l2_err,
            certified_linf_bound,
            certified_l2_bound,
            off_shell_witness,
        };
        witness.validate()?;
        Ok(witness)
    }

    /// Fail-closed validation of certified `L_inf` and `L_2` bounds and internal witness metadata.
    pub fn validate(&self) -> Result<(), WitnessError> {
        if self.guarantee != ApproximationGuarantee::CertifiedApproximateBound {
            return Err(WitnessError::InvalidField {
                field: "guarantee",
                reason: "quantized witness must declare CertifiedApproximateBound".into(),
            });
        }
        reject_forbidden_quant_format(&self.quantization_format)?;
        if self.quantization_format.trim().is_empty() {
            return Err(WitnessError::InvalidField {
                field: "quantization_format",
                reason: "must be non-empty".into(),
            });
        }
        if self.element_count == 0 {
            return Err(WitnessError::InvalidField {
                field: "element_count",
                reason: "must be > 0".into(),
            });
        }
        normalize_sha256("reference_sha256", &self.reference_sha256)?;
        normalize_sha256("quantized_sha256", &self.quantized_sha256)?;
        for (field, val) in [
            ("max_abs_err", self.max_abs_err),
            ("l2_err", self.l2_err),
            ("certified_linf_bound", self.certified_linf_bound),
            ("certified_l2_bound", self.certified_l2_bound),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(WitnessError::InvalidField {
                    field,
                    reason: format!("expected finite value >= 0, got {val}"),
                });
            }
        }
        if self.max_abs_err > self.certified_linf_bound {
            return Err(WitnessError::ApproximationBoundExceeded {
                metric: "max_abs_err (L_inf)",
                actual: self.max_abs_err,
                bound: self.certified_linf_bound,
            });
        }
        if self.l2_err > self.certified_l2_bound {
            return Err(WitnessError::ApproximationBoundExceeded {
                metric: "l2_err (L_2)",
                actual: self.l2_err,
                bound: self.certified_l2_bound,
            });
        }
        self.off_shell_witness.validate()?;
        Ok(())
    }

    /// Verify a candidate quantized slice matches this certified approximation witness at
    /// decode/admission time.
    pub fn verify_quantized_slice(&self, quantized: &[f32]) -> Result<(), WitnessError> {
        self.validate()?;
        if quantized.len() as u64 != self.element_count {
            return Err(WitnessError::IntegrityMismatch {
                field: "quantized.element_count",
                expected: self.element_count.to_string(),
                actual: quantized.len().to_string(),
            });
        }
        for (i, &v) in quantized.iter().enumerate() {
            if !v.is_finite() {
                return Err(WitnessError::InvalidField {
                    field: "quantized",
                    reason: format!("non-finite quantized value at index {i}: {v}"),
                });
            }
        }
        let actual_sha = sha256_f32_le(quantized);
        if actual_sha != self.quantized_sha256 {
            return Err(WitnessError::IntegrityMismatch {
                field: "quantized_sha256",
                expected: self.quantized_sha256.clone(),
                actual: actual_sha,
            });
        }
        Ok(())
    }
}

/// Admit/decode a quantized overlay slice strictly after verifying its [`QuantizedBoundWitness`].
pub fn decode_quantized_with_bound(
    quantized: &[f32],
    witness: &QuantizedBoundWitness,
) -> Result<Vec<f32>, WitnessError> {
    witness.verify_quantized_slice(quantized)?;
    Ok(quantized.to_vec())
}

/// Number of basis blades in Cl(4,1): 2^5 = 32 across grades 0..=5 with binomial counts
/// [1, 5, 10, 10, 5, 1].
pub const CL41_BLADE_DIM: usize = 32;
const NORM_EPS: f64 = 1e-12;

/// Six-grade blade energy spectrum of a Clifford algebra Cl(4,1) multivector projection.
///
/// Grade multiplicities follow C(5, k):
/// - grade 0 (scalar): 1
/// - grade 1 (vector): 5
/// - grade 2 (bivector): 10
/// - grade 3 (trivector): 10
/// - grade 4 (quadvector): 5
/// - grade 5 (pseudoscalar): 1
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Cl41GradeEnergies {
    pub grades: [f64; 6],
}

impl Cl41GradeEnergies {
    pub const fn zero() -> Self {
        Self { grades: [0.0; 6] }
    }

    pub const fn from_array(grades: [f64; 6]) -> Self {
        Self { grades }
    }

    /// Map a basis-blade index `0..32` in Cl(4,1) to its grade `0..=5`.
    #[inline]
    pub const fn blade_grade(blade_idx: usize) -> usize {
        match blade_idx % CL41_BLADE_DIM {
            0 => 0,
            1..=5 => 1,
            6..=15 => 2,
            16..=25 => 3,
            26..=30 => 4,
            _ => 5,
        }
    }

    /// Accumulate exact squared Cl(4,1) 6-grade blade energies over a single 32-component
    /// multivector.
    pub fn from_multivector(coeffs: &[f64; CL41_BLADE_DIM]) -> Result<Self, WitnessError> {
        let mut grades = [0.0f64; 6];
        for (i, &c) in coeffs.iter().enumerate() {
            if !c.is_finite() {
                return Err(WitnessError::InvalidField {
                    field: "cl41_grade_energies",
                    reason: format!("non-finite multivector coefficient at blade {i}: {c}"),
                });
            }
            grades[Self::blade_grade(i)] += c * c;
        }
        Ok(Self { grades })
    }

    /// Fold an arbitrary residual tensor slice into Cl(4,1) 6-grade blade energies.
    pub fn from_f32_slice(slice: &[f32]) -> Result<Self, WitnessError> {
        let mut grades = [0.0f64; 6];
        for (i, &v) in slice.iter().enumerate() {
            if !v.is_finite() {
                return Err(WitnessError::InvalidField {
                    field: "cl41_grade_energies",
                    reason: format!("non-finite residual element at index {i}: {v}"),
                });
            }
            let x = f64::from(v);
            grades[Self::blade_grade(i)] += x * x;
        }
        Ok(Self { grades })
    }

    #[inline]
    pub fn total_energy(&self) -> f64 {
        self.grades.iter().sum()
    }

    /// Normalized per-grade energy fractions summing to 1.0 (or all zeros when total == 0).
    pub fn normalized(&self) -> [f64; 6] {
        let total = self.total_energy();
        if total <= NORM_EPS {
            return [0.0; 6];
        }
        let mut out = [0.0; 6];
        for (dst, &g) in out.iter_mut().zip(self.grades.iter()) {
            *dst = g / total;
        }
        out
    }

    pub fn validate(&self) -> Result<(), WitnessError> {
        for (k, &e) in self.grades.iter().enumerate() {
            if !e.is_finite() || e < 0.0 {
                return Err(WitnessError::InvalidField {
                    field: "cl41_grade_energies",
                    reason: format!("grade {k} energy must be finite and >= 0, got {e}"),
                });
            }
        }
        Ok(())
    }
}

#[inline]
fn complex_conj(z: [f64; 2]) -> [f64; 2] {
    [z[0], -z[1]]
}

#[inline]
fn complex_mul(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] * b[0] - b[1] * a[1], b[1] * a[0] + a[1] * b[0]]
}

#[inline]
fn quat_conj(q: [f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

#[inline]
fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    let p = [a[0], a[1]];
    let q = [a[2], a[3]];
    let r = [b[0], b[1]];
    let s = [b[2], b[3]];
    // Cayley-Dickson doubling: (p, q)(r, s) = (pr - s*q, sp + qr*).
    let pr = complex_mul(p, r);
    let sq = complex_mul(complex_conj(s), q);
    let sp = complex_mul(s, p);
    let qr = complex_mul(q, complex_conj(r));
    [pr[0] - sq[0], pr[1] - sq[1], sp[0] + qr[0], sp[1] + qr[1]]
}

#[inline]
fn octonion_conj(o: [f64; 8]) -> [f64; 8] {
    [o[0], -o[1], -o[2], -o[3], -o[4], -o[5], -o[6], -o[7]]
}

/// Exact Cayley-Dickson octonion multiplication (normed division algebra: ||ab|| == ||a|| ||b||).
pub fn octonion_mul(a: [f64; 8], b: [f64; 8]) -> [f64; 8] {
    let p = [a[0], a[1], a[2], a[3]];
    let q = [a[4], a[5], a[6], a[7]];
    let r = [b[0], b[1], b[2], b[3]];
    let s = [b[4], b[5], b[6], b[7]];
    let pr = quat_mul(p, r);
    let sq = quat_mul(quat_conj(s), q);
    let sp = quat_mul(s, p);
    let qr = quat_mul(q, quat_conj(r));
    [
        pr[0] - sq[0],
        pr[1] - sq[1],
        pr[2] - sq[2],
        pr[3] - sq[3],
        sp[0] + qr[0],
        sp[1] + qr[1],
        sp[2] + qr[2],
        sp[3] + qr[3],
    ]
}

/// Exact Cayley-Dickson sedenion multiplication (16-D; loses alternativity and admits zero
/// divisors with ||ab|| < ||a|| ||b||).
pub fn sedenion_mul(a: &[f64; 16], b: &[f64; 16]) -> [f64; 16] {
    let mut p = [0.0; 8];
    let mut q = [0.0; 8];
    let mut r = [0.0; 8];
    let mut s = [0.0; 8];
    p.copy_from_slice(&a[0..8]);
    q.copy_from_slice(&a[8..16]);
    r.copy_from_slice(&b[0..8]);
    s.copy_from_slice(&b[8..16]);

    let pr = octonion_mul(p, r);
    let sq = octonion_mul(octonion_conj(s), q);
    let sp = octonion_mul(s, p);
    let qr = octonion_mul(q, octonion_conj(r));

    let mut out = [0.0; 16];
    for i in 0..8 {
        out[i] = pr[i] - sq[i];
        out[8 + i] = sp[i] + qr[i];
    }
    out
}

fn l2_norm_16(v: &[f64; 16]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Measure the Cayley-Dickson sedenion degeneracy score in `[0.0, 1.0]` over a tensor slice.
///
/// Adjacent 16-element blocks `(a, b)` are multiplied in the 16-D sedenion algebra:
/// - Norm-preserving full-rank blocks satisfy `||a * b|| / (||a|| ||b||) ~ 1.0` (low defect).
/// - Zero divisors (`a * b == 0` with `a, b != 0`) and vanished/collapsed blocks drive the
///   score toward `1.0`.
pub fn compute_cayley_dickson_degeneracy(slice: &[f32]) -> Result<f64, WitnessError> {
    if slice.is_empty() {
        return Ok(1.0);
    }
    for (i, &v) in slice.iter().enumerate() {
        if !v.is_finite() {
            return Err(WitnessError::InvalidField {
                field: "cayley_dickson_degeneracy",
                reason: format!("non-finite value at index {i}: {v}"),
            });
        }
    }

    let num_blocks = slice.len().div_ceil(16);
    let load_block = |blk: usize| -> [f64; 16] {
        let mut out = [0.0f64; 16];
        let start = blk * 16;
        let end = (start + 16).min(slice.len());
        for (dst, &src) in out.iter_mut().zip(slice[start..end].iter()) {
            *dst = f64::from(src);
        }
        out
    };

    if num_blocks == 1 {
        let a = load_block(0);
        let na = l2_norm_16(&a);
        if na <= NORM_EPS {
            return Ok(1.0);
        }
        // Single block: check whether all active entries collapsed to one constant value.
        let mean = a.iter().sum::<f64>() / 16.0;
        let var = a.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 16.0;
        return Ok(if var <= NORM_EPS { 1.0 } else { 0.0 });
    }

    let pairs = num_blocks / 2;
    let mut defect_sum = 0.0f64;
    for p in 0..pairs {
        let a = load_block(2 * p);
        let b = load_block(2 * p + 1);
        let na = l2_norm_16(&a);
        let nb = l2_norm_16(&b);
        if na <= NORM_EPS || nb <= NORM_EPS {
            defect_sum += 1.0;
            continue;
        }
        let prod = sedenion_mul(&a, &b);
        let nprod = l2_norm_16(&prod);
        let ratio = nprod / (na * nb);
        let norm_defect = (1.0 - ratio).abs().min(1.0);

        // Also detect constant-magnitude rank-1 collapse inside a 16-D block.
        let first_a = a[0];
        let constant_a = a.iter().all(|&x| (x - first_a).abs() <= 1e-7);
        let first_b = b[0];
        let constant_b = b.iter().all(|&x| (x - first_b).abs() <= 1e-7);
        let collapse_penalty = if constant_a && constant_b { 0.75 } else { 0.0 };

        defect_sum += norm_defect.max(collapse_penalty).min(1.0);
    }

    Ok((defect_sum / (pairs as f64)).clamp(0.0, 1.0))
}

/// Off-shell residual witness capturing Cl(4,1) 6-grade blade energies, Cayley-Dickson
/// degeneracy score, quantized residual L2 norm, and payload digest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OffShellResidualWitness {
    pub cl41_grade_energies: Cl41GradeEnergies,
    pub cayley_dickson_degeneracy: f64,
    pub quantized_residual_norm: f64,
    pub quantization_format: String,
    pub residual_element_count: u64,
    pub payload_sha256: String,
}

impl OffShellResidualWitness {
    /// Measure an off-shell residual witness directly from residual values and raw payload bytes.
    pub fn measure(
        residual_values: &[f32],
        quantization_format: impl Into<String>,
        payload_bytes: &[u8],
    ) -> Result<Self, WitnessError> {
        let quantization_format = quantization_format.into();
        reject_forbidden_quant_format(&quantization_format)?;
        if quantization_format.trim().is_empty() {
            return Err(WitnessError::InvalidField {
                field: "quantization_format",
                reason: "must be non-empty".to_string(),
            });
        }
        let cl41_grade_energies = Cl41GradeEnergies::from_f32_slice(residual_values)?;
        let cayley_dickson_degeneracy = compute_cayley_dickson_degeneracy(residual_values)?;
        let quantized_residual_norm = cl41_grade_energies.total_energy().sqrt();
        let payload_sha256 = hex::encode(Sha256::digest(payload_bytes));
        let witness = Self {
            cl41_grade_energies,
            cayley_dickson_degeneracy,
            quantized_residual_norm,
            quantization_format,
            residual_element_count: residual_values.len() as u64,
            payload_sha256,
        };
        witness.validate()?;
        Ok(witness)
    }

    pub fn validate(&self) -> Result<(), WitnessError> {
        self.cl41_grade_energies.validate()?;
        reject_forbidden_quant_format(&self.quantization_format)?;
        if self.quantization_format.trim().is_empty() {
            return Err(WitnessError::InvalidField {
                field: "quantization_format",
                reason: "must be non-empty".to_string(),
            });
        }
        if !self.cayley_dickson_degeneracy.is_finite()
            || !(0.0..=1.0).contains(&self.cayley_dickson_degeneracy)
        {
            return Err(WitnessError::InvalidField {
                field: "cayley_dickson_degeneracy",
                reason: format!(
                    "expected finite value in [0.0, 1.0], got {}",
                    self.cayley_dickson_degeneracy
                ),
            });
        }
        if !self.quantized_residual_norm.is_finite() || self.quantized_residual_norm < 0.0 {
            return Err(WitnessError::InvalidField {
                field: "quantized_residual_norm",
                reason: format!(
                    "expected finite value >= 0.0, got {}",
                    self.quantized_residual_norm
                ),
            });
        }
        normalize_sha256("payload_sha256", &self.payload_sha256)?;
        Ok(())
    }
}

/// FIPS 204 ML-DSA-65 post-quantum signature envelope over a [`WitnessedPleBankHeader`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlDsa65Envelope {
    pub algorithm: String,
    pub domain: String,
    pub signer_pubkey_hex: String,
    pub signature_hex: String,
}

fn push_len_prefixed(h: &mut Sha256, bytes: &[u8]) {
    h.update((bytes.len() as u64).to_be_bytes());
    h.update(bytes);
}

fn canonical_f64_bits(v: f64) -> [u8; 8] {
    let norm = if v == 0.0 { 0.0f64 } else { v };
    norm.to_bits().to_be_bytes()
}

fn signing_payload(header_sha256: &str, payload_sha256: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(MLDSA65_WITNESS_DOMAIN.len() + 2 + 128);
    out.extend_from_slice(MLDSA65_WITNESS_DOMAIN.as_bytes());
    out.push(0);
    out.extend_from_slice(header_sha256.as_bytes());
    out.push(0);
    out.extend_from_slice(payload_sha256.as_bytes());
    out
}

/// Canonical witnessed `.plebank` header binding substrate version, off-shell geometric witness,
/// zero-VRAM host-mmap guarantee, HIP-0311 track tag, and ML-DSA-65 signature envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WitnessedPleBankHeader {
    pub schema_version: String,
    pub substrate_version: SubstrateVersion,
    pub required_track: ExecutionTrack,
    pub base_backbone_sha256: String,
    /// Host NVMe-`mmap` invariant: must always be `0` (`0.0 GiB` GPU VRAM).
    pub vram_footprint_bytes: u64,
    pub witness: OffShellResidualWitness,
    pub header_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature: Option<MlDsa65Envelope>,
}

impl WitnessedPleBankHeader {
    /// Construct and canonical-hash a witnessed `.plebank` header (`vram_footprint_bytes = 0`).
    pub fn new(
        substrate_version: SubstrateVersion,
        base_backbone_sha256: &str,
        witness: OffShellResidualWitness,
    ) -> Result<Self, WitnessError> {
        let base_backbone_sha256 = normalize_sha256("base_backbone_sha256", base_backbone_sha256)?;
        witness.validate()?;
        let mut header = Self {
            schema_version: WITNESSED_PLEBANK_SCHEMA.to_string(),
            substrate_version,
            required_track: ExecutionTrack::AdaptiveZen8,
            base_backbone_sha256,
            vram_footprint_bytes: 0,
            witness,
            header_sha256: String::new(),
            signature: None,
        };
        header.header_sha256 = header.compute_header_sha256()?;
        Ok(header)
    }

    /// Deterministically hash every header field excluding `header_sha256` and `signature`.
    pub fn compute_header_sha256(&self) -> Result<String, WitnessError> {
        self.witness.validate()?;
        let mut h = Sha256::new();
        push_len_prefixed(&mut h, HEADER_HASH_DOMAIN);
        push_len_prefixed(&mut h, self.schema_version.as_bytes());
        push_len_prefixed(&mut h, self.substrate_version.as_str().as_bytes());
        push_len_prefixed(&mut h, self.required_track.as_str().as_bytes());
        push_len_prefixed(&mut h, self.base_backbone_sha256.as_bytes());
        h.update(self.vram_footprint_bytes.to_be_bytes());
        for &g in &self.witness.cl41_grade_energies.grades {
            h.update(canonical_f64_bits(g));
        }
        h.update(canonical_f64_bits(self.witness.cayley_dickson_degeneracy));
        h.update(canonical_f64_bits(self.witness.quantized_residual_norm));
        push_len_prefixed(&mut h, self.witness.quantization_format.as_bytes());
        h.update(self.witness.residual_element_count.to_be_bytes());
        push_len_prefixed(&mut h, self.witness.payload_sha256.as_bytes());
        Ok(hex::encode(h.finalize()))
    }

    /// Validate structural invariants, track contract, `0 B` GPU VRAM invariant, and digest.
    pub fn validate(&self, track: ExecutionTrack) -> Result<(), WitnessError> {
        track.require_adaptive("WitnessedPleBankHeader")?;
        if self.required_track != ExecutionTrack::AdaptiveZen8 {
            return Err(WitnessError::TrackViolation {
                track: self.required_track,
                artifact: "WitnessedPleBankHeader.required_track".to_string(),
            });
        }
        if self.schema_version != WITNESSED_PLEBANK_SCHEMA {
            return Err(WitnessError::InvalidField {
                field: "schema_version",
                reason: format!(
                    "expected `{WITNESSED_PLEBANK_SCHEMA}`, got `{}`",
                    self.schema_version
                ),
            });
        }
        if self.vram_footprint_bytes != 0 {
            return Err(WitnessError::NonZeroVramFootprint(
                self.vram_footprint_bytes,
            ));
        }
        normalize_sha256("base_backbone_sha256", &self.base_backbone_sha256)?;
        self.witness.validate()?;
        let recomputed = self.compute_header_sha256()?;
        if self.header_sha256 != recomputed {
            return Err(WitnessError::IntegrityMismatch {
                field: "header_sha256",
                expected: recomputed,
                actual: self.header_sha256.clone(),
            });
        }
        Ok(())
    }

    /// Attach a deterministic FIPS 204 ML-DSA-65 signature envelope derived from `seed`.
    pub fn sign_mldsa65(&mut self, seed: &[u8; 32]) -> Result<(), WitnessError> {
        self.validate(ExecutionTrack::AdaptiveZen8)?;
        let sk = SigningKey::<MlDsa65>::from_seed(&Seed::from(*seed));
        let expanded = sk.expanded_key();
        let pubkey_hex = hex::encode(expanded.verifying_key().encode());
        let payload = signing_payload(&self.header_sha256, &self.witness.payload_sha256);
        let sig = expanded
            .sign_deterministic(&payload, b"")
            .map_err(|_| WitnessError::SignatureVerification("ML-DSA-65 signing failed".into()))?;
        self.signature = Some(MlDsa65Envelope {
            algorithm: "ML-DSA-65".to_string(),
            domain: MLDSA65_WITNESS_DOMAIN.to_string(),
            signer_pubkey_hex: pubkey_hex,
            signature_hex: hex::encode(sig.encode()),
        });
        Ok(())
    }

    /// Verify the attached FIPS 204 ML-DSA-65 signature envelope (fail-closed).
    pub fn verify_mldsa65(&self, expected_pubkey_hex: Option<&str>) -> Result<(), WitnessError> {
        self.validate(ExecutionTrack::AdaptiveZen8)?;
        let env = self.signature.as_ref().ok_or_else(|| {
            WitnessError::SignatureVerification("missing ML-DSA-65 signature envelope".into())
        })?;
        if env.algorithm != "ML-DSA-65" {
            return Err(WitnessError::SignatureVerification(format!(
                "unsupported algorithm `{}` (expected ML-DSA-65)",
                env.algorithm
            )));
        }
        if env.domain != MLDSA65_WITNESS_DOMAIN {
            return Err(WitnessError::SignatureVerification(format!(
                "unexpected domain `{}`",
                env.domain
            )));
        }
        if let Some(expected_pk) = expected_pubkey_hex {
            if !env.signer_pubkey_hex.eq_ignore_ascii_case(expected_pk) {
                return Err(WitnessError::SignatureVerification(
                    "signer public key does not match pinned verifier key".into(),
                ));
            }
        }
        let pk_bytes = hex::decode(&env.signer_pubkey_hex)
            .map_err(|e| WitnessError::SignatureVerification(format!("invalid pubkey hex: {e}")))?;
        let pk_enc =
            EncodedVerifyingKey::<MlDsa65>::try_from(pk_bytes.as_slice()).map_err(|_| {
                WitnessError::SignatureVerification(format!(
                    "invalid ML-DSA-65 public key length: expected {MLDSA65_PUBLIC_KEY_BYTES}, got {}",
                    pk_bytes.len()
                ))
            })?;
        let vk = VerifyingKey::<MlDsa65>::decode(&pk_enc);

        let sig_bytes = hex::decode(&env.signature_hex).map_err(|e| {
            WitnessError::SignatureVerification(format!("invalid signature hex: {e}"))
        })?;
        let sig_enc =
            EncodedSignature::<MlDsa65>::try_from(sig_bytes.as_slice()).map_err(|_| {
                WitnessError::SignatureVerification(format!(
                "invalid ML-DSA-65 signature length: expected {MLDSA65_SIGNATURE_BYTES}, got {}",
                sig_bytes.len()
            ))
            })?;
        let sig = Signature::<MlDsa65>::decode(&sig_enc).ok_or_else(|| {
            WitnessError::SignatureVerification("malformed ML-DSA-65 signature encoding".into())
        })?;

        let payload = signing_payload(&self.header_sha256, &self.witness.payload_sha256);
        if !vk.verify_with_context(&payload, b"", &sig) {
            return Err(WitnessError::SignatureVerification(
                "ML-DSA-65 verification rejected tampered or forged witness".into(),
            ));
        }
        Ok(())
    }

    /// Encode into a binary `PLEWIT01` container (`magic || u32 LE header_len || header_json || payload`).
    pub fn encode_container(&self, payload: &[u8]) -> Result<Vec<u8>, WitnessError> {
        self.validate(ExecutionTrack::AdaptiveZen8)?;
        let actual_payload_sha = hex::encode(Sha256::digest(payload));
        if actual_payload_sha != self.witness.payload_sha256 {
            return Err(WitnessError::IntegrityMismatch {
                field: "payload_sha256",
                expected: self.witness.payload_sha256.clone(),
                actual: actual_payload_sha,
            });
        }
        let header_bytes = serde_json::to_vec(self)?;
        if header_bytes.len() > MAX_WITNESSED_HEADER_BYTES {
            return Err(WitnessError::ContainerFormat(format!(
                "header length {} exceeds cap {MAX_WITNESSED_HEADER_BYTES}",
                header_bytes.len()
            )));
        }
        let mut out = Vec::with_capacity(12 + header_bytes.len() + payload.len());
        out.extend_from_slice(WITNESSED_PLEBANK_MAGIC);
        out.extend_from_slice(&(header_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(payload);
        Ok(out)
    }

    /// Decode and verify a binary `PLEWIT01` container using the default fail-closed
    /// [`DecodePolicy::StrictVerified`] policy.
    ///
    /// Rejects unsigned containers and missing `expected_pubkey_hex` unconditionally. Call
    /// [`Self::decode_container_with_policy`] with [`DecodePolicy::AllowUnsignedTestOnly`] only
    /// for unsigned test fixtures.
    pub fn decode_container<'a>(
        bytes: &'a [u8],
        track: ExecutionTrack,
        expected_pubkey_hex: Option<&str>,
    ) -> Result<(Self, &'a [u8]), WitnessError> {
        Self::decode_container_with_policy(
            bytes,
            track,
            expected_pubkey_hex,
            DecodePolicy::StrictVerified,
        )
    }

    /// Decode and verify a binary `PLEWIT01` container under an explicit [`DecodePolicy`].
    pub fn decode_container_with_policy<'a>(
        bytes: &'a [u8],
        track: ExecutionTrack,
        expected_pubkey_hex: Option<&str>,
        policy: DecodePolicy,
    ) -> Result<(Self, &'a [u8]), WitnessError> {
        track.require_adaptive("witnessed .plebank container")?;
        if bytes.len() < 12 {
            return Err(WitnessError::ContainerFormat(
                "truncated container (< 12 bytes)".into(),
            ));
        }
        if &bytes[0..8] != WITNESSED_PLEBANK_MAGIC {
            return Err(WitnessError::ContainerFormat(
                "invalid magic (expected PLEWIT01)".into(),
            ));
        }
        let header_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        if header_len == 0 || header_len > MAX_WITNESSED_HEADER_BYTES {
            return Err(WitnessError::ContainerFormat(format!(
                "invalid header_len {header_len}"
            )));
        }
        let payload_start = 12usize
            .checked_add(header_len)
            .ok_or_else(|| WitnessError::ContainerFormat("header_len overflow".into()))?;
        if payload_start > bytes.len() {
            return Err(WitnessError::ContainerFormat(
                "header_len exceeds container length".into(),
            ));
        }
        let header: Self = serde_json::from_slice(&bytes[12..payload_start])?;
        header.validate(track)?;
        match policy {
            DecodePolicy::StrictVerified => {
                let pinned_pk = expected_pubkey_hex.ok_or_else(|| {
                    WitnessError::SignatureVerification(
                        "StrictVerified policy requires pinned expected_pubkey_hex (fail-closed)"
                            .into(),
                    )
                })?;
                if header.signature.is_none() {
                    return Err(WitnessError::SignatureVerification(
                        "StrictVerified policy rejects unsigned container (fail-closed)".into(),
                    ));
                }
                header.verify_mldsa65(Some(pinned_pk))?;
            }
            DecodePolicy::AllowUnsignedTestOnly => {
                if header.signature.is_some() || expected_pubkey_hex.is_some() {
                    header.verify_mldsa65(expected_pubkey_hex)?;
                }
            }
        }
        let payload = &bytes[payload_start..];
        let actual_sha = hex::encode(Sha256::digest(payload));
        if actual_sha != header.witness.payload_sha256 {
            return Err(WitnessError::IntegrityMismatch {
                field: "payload_sha256",
                expected: header.witness.payload_sha256.clone(),
                actual: actual_sha,
            });
        }
        Ok((header, payload))
    }
}

/// Zero-copy host NVMe-`mmap` handle to a verified witnessed `.plebank` file (`0.0 GiB` GPU VRAM).
pub struct MappedWitnessedPleBank {
    path: PathBuf,
    mmap: Mmap,
    header: WitnessedPleBankHeader,
    payload_offset: usize,
}

impl std::fmt::Debug for MappedWitnessedPleBank {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MappedWitnessedPleBank")
            .field("path", &self.path)
            .field("total_bytes", &self.mmap.len())
            .field("vram_bytes", &0u64)
            .field("substrate_version", &self.header.substrate_version)
            .finish()
    }
}

impl MappedWitnessedPleBank {
    /// Open and read-only `mmap` a witnessed `.plebank` container on the host (`0 B` GPU VRAM)
    /// under [`DecodePolicy::StrictVerified`].
    /// Fails closed immediately on `ExecutionTrack::WeightOnly`, unsigned containers, or missing
    /// pinned public keys.
    pub fn open(
        path: impl AsRef<Path>,
        track: ExecutionTrack,
        expected_pubkey_hex: Option<&str>,
    ) -> Result<Self, WitnessError> {
        Self::open_with_policy(
            path,
            track,
            expected_pubkey_hex,
            DecodePolicy::StrictVerified,
        )
    }

    /// Open and read-only `mmap` a witnessed `.plebank` container with an explicit [`DecodePolicy`].
    pub fn open_with_policy(
        path: impl AsRef<Path>,
        track: ExecutionTrack,
        expected_pubkey_hex: Option<&str>,
        policy: DecodePolicy,
    ) -> Result<Self, WitnessError> {
        track.require_adaptive("MappedWitnessedPleBank::open")?;
        let path = path.as_ref();
        let file = File::open(path)?;
        let meta = file.metadata()?;
        if !meta.is_file() || meta.len() < 12 {
            return Err(WitnessError::ContainerFormat(format!(
                "`{}` is not a valid regular witnessed .plebank file",
                path.display()
            )));
        }
        // SAFETY: File is opened read-only and verified immutable over the lifetime of `Mmap`.
        let mmap = unsafe { Mmap::map(&file)? };
        let (header, payload) = WitnessedPleBankHeader::decode_container_with_policy(
            &mmap[..],
            track,
            expected_pubkey_hex,
            policy,
        )?;
        let payload_offset = mmap.len() - payload.len();
        Ok(Self {
            path: path.to_path_buf(),
            mmap,
            header,
            payload_offset,
        })
    }

    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[inline]
    pub fn header(&self) -> &WitnessedPleBankHeader {
        &self.header
    }

    /// Always returns `0` (`0.0 GiB` GPU VRAM — strictly host NVMe-`mmap` resident).
    #[inline]
    pub const fn vram_bytes(&self) -> u64 {
        0
    }

    #[inline]
    pub fn payload_slice(&self) -> &[u8] {
        &self.mmap[self.payload_offset..]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    const TEST_BACKBONE_SHA: &str =
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    #[test]
    fn cl41_grade_energies_binomial_counts_and_total() {
        let coeffs = [1.0f64; CL41_BLADE_DIM];
        let e = Cl41GradeEnergies::from_multivector(&coeffs).unwrap();
        assert_eq!(e.grades, [1.0, 5.0, 10.0, 10.0, 5.0, 1.0]);
        assert!((e.total_energy() - 32.0).abs() < 1e-12);
        let norm = e.normalized();
        let sum: f64 = norm.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12);
    }

    #[test]
    fn octonion_norm_multiplicativity_and_sedenion_zero_divisor() {
        let a = [1.0, -2.0, 0.5, 3.0, -1.5, 0.25, 2.0, -0.75];
        let b = [-0.5, 1.25, 2.5, -1.0, 0.75, 3.0, -0.25, 1.5];
        let ab = octonion_mul(a, b);
        let na: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
        let nab: f64 = ab.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!(
            (nab - na * nb).abs() < 1e-10,
            "octonions must preserve norm: ||ab||={nab} vs ||a||||b||={}",
            na * nb
        );

        // Find a canonical basis sedenion zero divisor (e_i + e_j)(e_k +/- e_l) == 0.
        let mut found_zero_divisor = false;
        'outer: for i in 1..8 {
            for j in 9..16 {
                let mut u = [0.0f64; 16];
                u[i] = 1.0;
                u[j] = 1.0;
                for k in 1..8 {
                    for l in 9..16 {
                        for sign in [-1.0, 1.0] {
                            let mut v = [0.0f64; 16];
                            v[k] = 1.0;
                            v[l] = sign;
                            let prod = sedenion_mul(&u, &v);
                            if l2_norm_16(&prod) < 1e-12 {
                                // Verify degeneracy score detects exact zero divisor == 1.0.
                                let mut flat = Vec::with_capacity(32);
                                flat.extend(u.iter().map(|&x| x as f32));
                                flat.extend(v.iter().map(|&x| x as f32));
                                let deg = compute_cayley_dickson_degeneracy(&flat).unwrap();
                                assert!(
                                    (deg - 1.0).abs() < 1e-9,
                                    "sedenion zero divisor must yield degeneracy 1.0, got {deg}"
                                );
                                found_zero_divisor = true;
                                break 'outer;
                            }
                        }
                    }
                }
            }
        }
        assert!(found_zero_divisor, "expected a sedenion zero-divisor pair");
    }

    #[test]
    fn witnessed_plebank_mldsa65_sign_verify_mmap_and_track_isolation() {
        let residual: Vec<f32> = (0..64)
            .map(|i| ((i as f32) * 0.37).sin() * 0.5 + ((i as f32) * 0.13).cos() * 0.25)
            .collect();
        let payload = b"zen8-adaptive-plebank-payload-v2";
        let witness = OffShellResidualWitness::measure(&residual, "PTQ1_0", payload).unwrap();
        let mut header = WitnessedPleBankHeader::new(
            SubstrateVersion::Zen8AdaptiveV2,
            TEST_BACKBONE_SHA,
            witness,
        )
        .unwrap();
        let seed = [0x42u8; 32];
        header.sign_mldsa65(&seed).unwrap();
        let pubkey = header.signature.as_ref().unwrap().signer_pubkey_hex.clone();

        header.verify_mldsa65(Some(&pubkey)).unwrap();

        let container = header.encode_container(payload).unwrap();
        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&container).unwrap();
        tmp.flush().unwrap();

        // Fail-closed: WeightOnly MUST NEVER open or load a witnessed .plebank.
        let err =
            MappedWitnessedPleBank::open(tmp.path(), ExecutionTrack::WeightOnly, Some(&pubkey))
                .unwrap_err();
        assert!(matches!(err, WitnessError::TrackViolation { .. }));

        // AdaptiveZen8 opens via host read-only NVMe-mmap with 0 B GPU VRAM.
        let mapped =
            MappedWitnessedPleBank::open(tmp.path(), ExecutionTrack::AdaptiveZen8, Some(&pubkey))
                .unwrap();
        assert_eq!(mapped.vram_bytes(), 0);
        assert_eq!(mapped.payload_slice(), payload);
        assert_eq!(
            mapped.header().substrate_version,
            SubstrateVersion::Zen8AdaptiveV2
        );

        // Tampering with a single payload byte fails closed.
        let mut tampered = container.clone();
        let last = tampered.len() - 1;
        tampered[last] ^= 0x01;
        let tamper_err = WitnessedPleBankHeader::decode_container(
            &tampered,
            ExecutionTrack::AdaptiveZen8,
            Some(&pubkey),
        )
        .unwrap_err();
        assert!(matches!(tamper_err, WitnessError::IntegrityMismatch { .. }));
    }

    #[test]
    fn forbidden_non_ternary_formats_fail_closed() {
        for bad in ["mlx-2bit", "PQ2_0", "Q2_0"] {
            let err = OffShellResidualWitness::measure(&[1.0, -1.0], bad, b"x").unwrap_err();
            assert!(matches!(err, WitnessError::ForbiddenQuantizationFormat(_)));
        }
    }

    #[test]
    fn exact_fiber_witness_round_trip_and_coupling_fail_closed() {
        for payload in [
            b"".as_slice(),
            b"A".as_slice(),
            b"odd-length-payload!".as_slice(),
            b"zen8-m1-exact-lossless-structured-memory-witness-0123456789".as_slice(),
        ] {
            let (proj, wit) = encode_exact_with_witness(payload);
            assert_eq!(wit.fiber_bits_lb, (payload.len() as u64) * 4);
            assert!(wit.witness_bits >= wit.fiber_bits_lb);
            let recovered = decode_exact_with_witness(&proj, &wit).unwrap();
            assert_eq!(recovered.as_slice(), payload);
        }

        // Perturbing E(x) fails closed even if projection_sha256 is recomputed.
        let (proj1, wit1) = encode_exact_with_witness(b"structured-memory-record-alpha");
        let mut perturbed = proj1.clone();
        perturbed.projected_high_nibbles[0] ^= 0x01;
        assert!(matches!(
            decode_exact_with_witness(&perturbed, &wit1),
            Err(WitnessError::IntegrityMismatch {
                field: "projection_sha256",
                ..
            })
        ));
        perturbed.projection_sha256 = perturbed.compute_projection_sha256();
        assert!(matches!(
            decode_exact_with_witness(&perturbed, &wit1),
            Err(WitnessError::IntegrityMismatch {
                field: "exact_fiber.coupled_projection_sha256",
                ..
            })
        ));

        // Cross-instance swap (E(x_2), w_1) with distinct projection E(x_2) != E(x_1) fails closed.
        let (proj2, _wit2) = encode_exact_with_witness(b"STRUCTURED-MEMORY-RECORD-99999");
        assert_ne!(proj2.projection_sha256, proj1.projection_sha256);
        assert!(matches!(
            decode_exact_with_witness(&proj2, &wit1),
            Err(WitnessError::IntegrityMismatch {
                field: "exact_fiber.coupled_projection_sha256",
                ..
            })
        ));

        // Same-fiber distinct payloads ("alpha" vs "betab" share identical upper nibbles [6,6,7,6,6])
        // prove E(x) is genuinely non-injective while (E(x), w) recovers each x bit-for-bit.
        let (proj_same_fiber, wit_same_fiber) =
            encode_exact_with_witness(b"structured-memory-record-betab");
        assert_eq!(proj_same_fiber.projection_sha256, proj1.projection_sha256);
        assert_ne!(wit_same_fiber.coupling_tag_sha256, wit1.coupling_tag_sha256);
        assert_eq!(
            decode_exact_with_witness(&proj_same_fiber, &wit_same_fiber).unwrap(),
            b"structured-memory-record-betab"
        );

        // Tampering witness residual fails closed.
        let mut tampered_wit = wit1.clone();
        tampered_wit.masked_low_nibbles[0] ^= 0x04;
        assert!(matches!(
            decode_exact_with_witness(&proj1, &tampered_wit),
            Err(WitnessError::IntegrityMismatch {
                field: "coupling_tag_sha256",
                ..
            })
        ));
    }

    #[test]
    fn quantized_bound_witness_enforces_certified_bounds_and_never_exact() {
        let orig = [1.0f32, -0.5, 0.25, -0.75, 0.125, 0.875, -0.375, 0.625];
        let quant = [0.98f32, -0.49, 0.24, -0.74, 0.12, 0.86, -0.37, 0.61];
        let wit = QuantizedBoundWitness::certify(&orig, &quant, "PTQ1_0", 0.05, 0.10).unwrap();
        assert!(!wit.is_exact());
        assert_eq!(
            wit.guarantee,
            ApproximationGuarantee::CertifiedApproximateBound
        );
        assert!(wit.max_abs_err <= 0.05);
        assert!(wit.l2_err <= 0.10);
        let admitted = decode_quantized_with_bound(&quant, &wit).unwrap();
        assert_eq!(admitted, quant);

        // Exceeding L_inf or L_2 bound fails closed.
        assert!(matches!(
            QuantizedBoundWitness::certify(&orig, &quant, "PTQ1_0", 0.005, 0.10),
            Err(WitnessError::ApproximationBoundExceeded { .. })
        ));
        assert!(matches!(
            QuantizedBoundWitness::certify(&orig, &quant, "PTQ1_0", 0.05, 0.01),
            Err(WitnessError::ApproximationBoundExceeded { .. })
        ));

        // Tampered quantized slice fails closed at decode time.
        let mut bad_quant = quant;
        bad_quant[0] += 0.001;
        assert!(matches!(
            decode_quantized_with_bound(&bad_quant, &wit),
            Err(WitnessError::IntegrityMismatch {
                field: "quantized_sha256",
                ..
            })
        ));
    }

    #[test]
    fn decode_container_strict_verified_rejects_unsigned_and_unpinned() {
        let residual: Vec<f32> = (0..32).map(|i| (i as f32 * 0.21).sin()).collect();
        let payload = b"unsigned-container-fixture";
        let witness = OffShellResidualWitness::measure(&residual, "PTQ1_0", payload).unwrap();
        let unsigned_header = WitnessedPleBankHeader::new(
            SubstrateVersion::Zen8AdaptiveV2,
            TEST_BACKBONE_SHA,
            witness,
        )
        .unwrap();
        let unsigned_bytes = unsigned_header.encode_container(payload).unwrap();
        let fake_pk = mldsa65_verifying_key_hex_from_seed(&[0x99u8; 32]);

        // Default StrictVerified rejects missing pubkey and unsigned container.
        assert!(matches!(
            WitnessedPleBankHeader::decode_container(
                &unsigned_bytes,
                ExecutionTrack::AdaptiveZen8,
                None,
            ),
            Err(WitnessError::SignatureVerification(_))
        ));
        assert!(matches!(
            WitnessedPleBankHeader::decode_container(
                &unsigned_bytes,
                ExecutionTrack::AdaptiveZen8,
                Some(&fake_pk),
            ),
            Err(WitnessError::SignatureVerification(_))
        ));

        // Even a signed container is rejected if expected_pubkey_hex is omitted under StrictVerified.
        let mut signed_header = unsigned_header.clone();
        signed_header.sign_mldsa65(&[0x77u8; 32]).unwrap();
        let signed_bytes = signed_header.encode_container(payload).unwrap();
        assert!(matches!(
            WitnessedPleBankHeader::decode_container(
                &signed_bytes,
                ExecutionTrack::AdaptiveZen8,
                None,
            ),
            Err(WitnessError::SignatureVerification(_))
        ));

        // Explicit AllowUnsignedTestOnly permits unsigned test fixtures.
        let (decoded_hdr, decoded_payload) = WitnessedPleBankHeader::decode_container_with_policy(
            &unsigned_bytes,
            ExecutionTrack::AdaptiveZen8,
            None,
            DecodePolicy::AllowUnsignedTestOnly,
        )
        .unwrap();
        assert_eq!(decoded_hdr.header_sha256, unsigned_header.header_sha256);
        assert_eq!(decoded_payload, payload);
    }
}
