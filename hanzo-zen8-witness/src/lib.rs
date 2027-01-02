// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust Zen 8 witness, epistemic BitDelta overlay, pre-eval quantization degeneracy gate,
//! and `zen7-ple2-v1 -> zen8-adaptive-v2` natural-transformation migration bridge.
//!
//! Standards alignment:
//! - Open mathematical primitives: Zoo `ZIP-0903` (Mathematical Commons), `ZIP-0904` (Conformal
//!   CSG / Cl(4,1)), `ZIP-0905` (Cayley-Dickson Witnesses), `ZIP-0906` (Simplicial Horns & Sheaf
//!   Descent), `ZIP-0907` (Bootstrap Packets), `ZIP-0908` (Epistemic Lenses & Artificial Society),
//!   and `ZIP-0909` (Natural-Transformation Substrate Evolution).
//! - Hanzo ML framework & pure-Rust engine runtime: `HIP-0311` (scientific track separation),
//!   `HIP-1518`, and `HIP-1519` (`hanzo-engine`, `hanzo-gate`, HMEM, host NVMe-`mmap` `.plebank`).
//!
//! Enforces strict `HIP-0311` separation between [`ExecutionTrack::WeightOnly`]
//! (`HMEM=OFF, PLE=OFF, TTT=OFF`) and [`ExecutionTrack::AdaptiveZen8`]
//! (`HMEM=ON, PLE=ON, TTT=ON`) with `0.0 GiB` extra GPU VRAM for host NVMe-`mmap` `.plebank`
//! artifacts and `0 GiB` duplicate expert RAM over frozen shared MoE layers `L16..=39`.

#![deny(warnings)]

pub mod contract;
pub mod degeneracy;
pub mod knowledge;
pub mod migration;
pub mod registry;
pub mod witness;

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

pub use contract::{
    CertifiedCommitReceipt, CertifiedRegistry, GateReviewer, HardGateEvidence, HardGateRecord,
    HornOutcome, TransitionClaim, HARD_GATE_NAMES,
};
pub use degeneracy::{
    DegeneracyGate, DegeneracyGateConfig, DegeneracyReason, DegeneracyVerdict, QuantizationFormat,
};
pub use knowledge::{
    Assumptions, ContradictionRecord, ContradictionWitness, DegeneracyCheckInput, EpistemicStatus,
    GateCertificate, K0VerificationReport, K0Verifier, KnowledgeGraph, KnowledgeObject,
    KnowledgeProvenanceEvent, LogicalInstitution, Proposition, ProvenanceReceipt, RootKernelPin,
    StrictK0Verifier, TypedTenGateCertificate, WitnessPayload, CANONICAL_LEAN_VERSION,
    CANONICAL_VERIFIER_POLICY_VERSION, CANONICAL_Z3_VERSION, MLDSA65_KNOWLEDGE_DOMAIN,
};
pub use migration::{
    decode_v1, decode_v2, encode_v1, map_v1_entries, map_v2_entries, migrate_plebank_v1_to_v2,
    MigrationProvenance, PleBankV1Artifact, PleBankV2Artifact, SemanticBankEntry, SemanticPayload,
};
pub use registry::{
    BackTranslationProvenance, BitDeltaSlice, CommitReceipt, DurableRegistryState,
    EpistemicBitDeltaRegistry, EpistemicOverlay, EpistemicPersona, EpistemicRegistrySnapshot,
    RegistryTransaction, RetractionReceipt, RollbackReceipt, SHARED_MOE_EXPERT_END_LAYER,
    SHARED_MOE_EXPERT_START_LAYER,
};
pub use witness::{
    compute_cayley_dickson_degeneracy, decode_exact_with_witness, decode_quantized_with_bound,
    encode_exact_with_witness, mldsa65_verifying_key_hex_from_seed, octonion_mul, sedenion_mul,
    ApproximationGuarantee, Cl41GradeEnergies, DecodePolicy, EncodedProjection, ExactFiberWitness,
    MappedWitnessedPleBank, MlDsa65Envelope, OffShellResidualWitness, QuantizedBoundWitness,
    WitnessedPleBankHeader, MAX_WITNESSED_HEADER_BYTES, MLDSA65_PUBLIC_KEY_BYTES,
    MLDSA65_SIGNATURE_BYTES, MLDSA65_WITNESS_DOMAIN, WITNESSED_PLEBANK_MAGIC,
    WITNESSED_PLEBANK_SCHEMA,
};

/// HIP-0311 execution track enforcing fail-closed separation between weight-only evaluations
/// and adaptive Zen 8 execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionTrack {
    /// `HMEM=OFF, PLE=OFF, TTT=OFF`: must never load `.plebank` or `BitDelta` overlays.
    WeightOnly,
    /// `HMEM=ON, PLE=ON, TTT=ON`: permits witnessed NVMe-`mmap` `.plebank` (`0.0 GiB` VRAM)
    /// and hot-loaded 1-bit `BitDelta` overlays.
    AdaptiveZen8,
}

impl ExecutionTrack {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WeightOnly => "weight_only",
            Self::AdaptiveZen8 => "adaptive_zen8",
        }
    }

    #[inline]
    pub const fn hmem_enabled(self) -> bool {
        matches!(self, Self::AdaptiveZen8)
    }

    #[inline]
    pub const fn ple_enabled(self) -> bool {
        matches!(self, Self::AdaptiveZen8)
    }

    #[inline]
    pub const fn ttt_enabled(self) -> bool {
        matches!(self, Self::AdaptiveZen8)
    }

    /// Fail-closed gate preventing `weight_only` runs from silently loading adaptive state.
    pub fn require_adaptive(self, artifact: &str) -> Result<(), WitnessError> {
        match self {
            Self::AdaptiveZen8 => Ok(()),
            Self::WeightOnly => Err(WitnessError::TrackViolation {
                track: self,
                artifact: artifact.to_string(),
            }),
        }
    }
}

impl fmt::Display for ExecutionTrack {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ExecutionTrack {
    type Err = WitnessError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "weight_only" | "weight-only" => Ok(Self::WeightOnly),
            "adaptive_zen8" | "adaptive-zen8" => Ok(Self::AdaptiveZen8),
            other => Err(WitnessError::InvalidField {
                field: "execution_track",
                reason: format!("unknown execution track `{other}`"),
            }),
        }
    }
}

/// Versioned `.plebank` substrate tag along the `zen7 -> zen8` evolution chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SubstrateVersion {
    #[serde(rename = "zen7-ple2-v1")]
    Zen7Ple2V1,
    #[serde(rename = "zen8-adaptive-v2")]
    Zen8AdaptiveV2,
}

impl SubstrateVersion {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Zen7Ple2V1 => "zen7-ple2-v1",
            Self::Zen8AdaptiveV2 => "zen8-adaptive-v2",
        }
    }
}

impl fmt::Display for SubstrateVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SubstrateVersion {
    type Err = WitnessError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim() {
            "zen7-ple2-v1" => Ok(Self::Zen7Ple2V1),
            "zen8-adaptive-v2" => Ok(Self::Zen8AdaptiveV2),
            other => Err(WitnessError::InvalidField {
                field: "substrate_version",
                reason: format!("unknown substrate version `{other}`"),
            }),
        }
    }
}

/// Typed fail-closed errors across witness verification, overlay mounting, degeneracy gating,
/// and substrate migration.
#[derive(Debug, thiserror::Error)]
pub enum WitnessError {
    #[error("HIP-0311 track violation: `{track}` forbids loading `{artifact}` (fail-closed)")]
    TrackViolation {
        track: ExecutionTrack,
        artifact: String,
    },
    #[error("forbidden non-ternary quantization format `{0}` (retired pretender; fail-closed)")]
    ForbiddenQuantizationFormat(String),
    #[error("non-zero GPU VRAM footprint declared ({0} bytes); .plebank must stay 0 B GPU VRAM")]
    NonZeroVramFootprint(u64),
    #[error("invalid field `{field}`: {reason}")]
    InvalidField { field: &'static str, reason: String },
    #[error("integrity mismatch on `{field}`: expected {expected}, got {actual}")]
    IntegrityMismatch {
        field: &'static str,
        expected: String,
        actual: String,
    },
    #[error("ML-DSA-65 signature verification failed: {0}")]
    SignatureVerification(String),
    #[error("container framing error: {0}")]
    ContainerFormat(String),
    #[error("layer {layer_idx} outside frozen shared MoE expert spine L{min}..=L{max}")]
    LayerOutOfRange {
        layer_idx: usize,
        min: usize,
        max: usize,
    },
    #[error("epistemic persona `{0}` is not mounted")]
    PersonaNotMounted(String),
    #[error("invalid substrate migration: expected {expected}, got {actual}")]
    InvalidSubstrateMigration {
        expected: SubstrateVersion,
        actual: SubstrateVersion,
    },
    #[error("rollback error: {0}")]
    Rollback(String),
    #[error("approximation bound exceeded on `{metric}`: actual {actual} > bound {bound}")]
    ApproximationBoundExceeded {
        metric: &'static str,
        actual: f64,
        bound: f64,
    },
    #[error("root kernel pin mismatch on `{field}`: expected `{expected}`, got `{actual}`")]
    KernelPinMismatch {
        field: &'static str,
        expected: String,
        actual: String,
    },
    #[error("mandatory gate `{gate}` rejected: {reason}")]
    GateRejected { gate: &'static str, reason: String },
    #[error("degeneracy gate rejected candidate: {reasons:?}")]
    DegeneracyRejected { reasons: Vec<String> },
    #[error("knowledge object `{0}` not found")]
    KnowledgeNotFound(String),
    #[error("knowledge object `{object_id}` is retracted or obstructed: {reason}")]
    KnowledgeRetracted { object_id: String, reason: String },
    #[error("transactional commit failed: {0}")]
    TransactionFailed(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

pub(crate) fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub(crate) fn normalize_sha256(field: &'static str, value: &str) -> Result<String, WitnessError> {
    let lower = value.trim().to_ascii_lowercase();
    if !is_valid_sha256_hex(&lower) {
        return Err(WitnessError::InvalidField {
            field,
            reason: format!("expected 64-hex SHA-256, got `{value}`"),
        });
    }
    Ok(lower)
}

/// Reject retired 2-bit non-ternary pretenders fail-closed.
pub(crate) fn reject_forbidden_quant_format(raw: &str) -> Result<(), WitnessError> {
    let norm = raw.trim().to_ascii_lowercase();
    // Retired 4-level 2-bit quantizations are not true ternary and are rejected everywhere.
    if norm == "mlx-2bit"
        || norm == "mlx_2bit"
        || norm == "pq2_0"
        || norm == "pq2-0"
        || norm == "q2_0"
        || norm == "q2-0"
    {
        return Err(WitnessError::ForbiddenQuantizationFormat(raw.to_string()));
    }
    Ok(())
}
