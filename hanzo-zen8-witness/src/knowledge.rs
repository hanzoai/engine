// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed Knowledge Object `k = (phi, Gamma, w, pi, I, v, sigma)`, non-dogmatic append-only
//! [`KnowledgeGraph`] with transitive belief retraction, [`TypedTenGateCertificate`] (runtime
//! checks distinct from the Lean admission gates in [`crate::HardGateRecord`]), and the
//! independent [`K0Verifier`] / [`StrictK0Verifier`] root verification kernel hook.
//!
//! Security boundary: a FIPS 204 ML-DSA-65 signature `sigma` proves cryptographic signer
//! authenticity and tamper-evidence ONLY — it NEVER establishes propositional truth (`phi`).
//! Admission requires independent `K_0` verification across all five pillars:
//! 1. [`RootKernelPin`] match (`lean_version`, `z3_version`, `verifier_policy_version`)
//! 2. [`TypedTenGateCertificate::all_ten_passed`] across all 10 named mandatory gates
//! 3. [`WitnessPayload`] exact reconstruction (`ExactFiberWitness` + `E(x)` coupling) or
//!    certified approximation bound (`QuantizedBoundWitness`, never labeled exact)
//! 4. FIPS 204 ML-DSA-65 `sigma` verification against the verifier's pinned public key
//! 5. [`DegeneracyGate`] pre-eval tensor sanity check

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use ml_dsa::{
    EncodedSignature, EncodedVerifyingKey, MlDsa65, Seed, Signature, SigningKey, VerifyingKey,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    decode_exact_with_witness, normalize_sha256, DegeneracyGate, DegeneracyVerdict,
    EncodedProjection, ExactFiberWitness, MlDsa65Envelope, QuantizationFormat,
    QuantizedBoundWitness, WitnessError, MLDSA65_PUBLIC_KEY_BYTES, MLDSA65_SIGNATURE_BYTES,
};

/// Canonical pinned Lean version anchored by `K_0`.
pub const CANONICAL_LEAN_VERSION: &str = "4.14.0";
/// Canonical pinned Z3 version anchored by `K_0`.
pub const CANONICAL_Z3_VERSION: &str = "5.5.0";
/// Canonical verifier policy version anchored by `K_0`.
pub const CANONICAL_VERIFIER_POLICY_VERSION: &str = "zen8-k0-policy/1.0.0";
/// Domain separator for canonical `KnowledgeObject` digests.
const KNOWLEDGE_DIGEST_DOMAIN: &[u8] = b"HANZO_ZEN8_KNOWLEDGE_OBJECT_DIGEST_V1";
/// Domain separator for FIPS 204 ML-DSA-65 signatures over `KnowledgeObject`s.
pub const MLDSA65_KNOWLEDGE_DOMAIN: &str = "HANZO_ZEN8_KNOWLEDGE_OBJECT_SIG_V1";
/// Domain separator for `TypedTenGateCertificate` digests.
const TEN_GATE_DIGEST_DOMAIN: &[u8] = b"HANZO_ZEN8_TEN_GATE_CERT_V1";
/// Domain separator for `KnowledgeGraph` state digests.
const KNOWLEDGE_GRAPH_STATE_DOMAIN: &[u8] = b"HANZO_ZEN8_KNOWLEDGE_GRAPH_STATE_V1";
/// Domain separator for `K_0` admission receipts.
const K0_RECEIPT_DOMAIN: &[u8] = b"HANZO_ZEN8_K0_ADMISSION_RECEIPT_V1";

fn push_len_prefixed(h: &mut Sha256, bytes: &[u8]) {
    h.update((bytes.len() as u64).to_be_bytes());
    h.update(bytes);
}

fn canonical_f64_bits(v: f64) -> [u8; 8] {
    let norm = if v == 0.0 { 0.0f64 } else { v };
    norm.to_bits().to_be_bytes()
}

/// Pinned immutable toolchain and policy versions for the root verification kernel `K_0`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RootKernelPin {
    pub lean_version: String,
    pub z3_version: String,
    pub verifier_policy_version: String,
}

impl RootKernelPin {
    /// Canonical `K_0` pin (`Lean 4.14.0`, `Z3 5.5.0`, `zen8-k0-policy/1.0.0`).
    pub fn canonical() -> Self {
        Self {
            lean_version: CANONICAL_LEAN_VERSION.to_string(),
            z3_version: CANONICAL_Z3_VERSION.to_string(),
            verifier_policy_version: CANONICAL_VERIFIER_POLICY_VERSION.to_string(),
        }
    }

    pub fn validate(&self) -> Result<(), WitnessError> {
        if self.lean_version.trim().is_empty() {
            return Err(WitnessError::InvalidField {
                field: "root_kernel_pin.lean_version",
                reason: "must be non-empty".into(),
            });
        }
        if self.z3_version.trim().is_empty() {
            return Err(WitnessError::InvalidField {
                field: "root_kernel_pin.z3_version",
                reason: "must be non-empty".into(),
            });
        }
        if self.verifier_policy_version.trim().is_empty() {
            return Err(WitnessError::InvalidField {
                field: "root_kernel_pin.verifier_policy_version",
                reason: "must be non-empty".into(),
            });
        }
        Ok(())
    }

    /// Fail-closed exact comparison against the verifier's pinned root kernel versions.
    pub fn validate_against(&self, expected: &Self) -> Result<(), WitnessError> {
        self.validate()?;
        expected.validate()?;
        if self.lean_version != expected.lean_version {
            return Err(WitnessError::KernelPinMismatch {
                field: "lean_version",
                expected: expected.lean_version.clone(),
                actual: self.lean_version.clone(),
            });
        }
        if self.z3_version != expected.z3_version {
            return Err(WitnessError::KernelPinMismatch {
                field: "z3_version",
                expected: expected.z3_version.clone(),
                actual: self.z3_version.clone(),
            });
        }
        if self.verifier_policy_version != expected.verifier_policy_version {
            return Err(WitnessError::KernelPinMismatch {
                field: "verifier_policy_version",
                expected: expected.verifier_policy_version.clone(),
                actual: self.verifier_policy_version.clone(),
            });
        }
        Ok(())
    }
}

impl Default for RootKernelPin {
    fn default() -> Self {
        Self::canonical()
    }
}

/// Six-state epistemic classification separating deductive verification, empirical support,
/// conditional inference, conjecture, proven obstruction, and non-dogmatic retraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EpistemicStatus {
    DeductivelyVerified,
    EmpiricallySupported,
    ConditionalInference,
    UnverifiedConjecture,
    ProvenObstruction,
    Retracted,
}

impl EpistemicStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DeductivelyVerified => "deductively_verified",
            Self::EmpiricallySupported => "empirically_supported",
            Self::ConditionalInference => "conditional_inference",
            Self::UnverifiedConjecture => "unverified_conjecture",
            Self::ProvenObstruction => "proven_obstruction",
            Self::Retracted => "retracted",
        }
    }

    /// True iff this belief is neither retracted nor a proven obstruction.
    #[inline]
    pub const fn is_admissible_active(self) -> bool {
        !matches!(self, Self::Retracted | Self::ProvenObstruction)
    }
}

/// Structured proposition `phi` carried by a [`KnowledgeObject`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Proposition {
    pub claim_id: String,
    pub statement: String,
    pub formal_expr: String,
    /// SHA-256 digest of the canonical payload bound to the witness `w`.
    pub payload_sha256: String,
}

impl Proposition {
    pub fn validate(&self) -> Result<(), WitnessError> {
        if self.claim_id.trim().is_empty() {
            return Err(WitnessError::InvalidField {
                field: "phi.claim_id",
                reason: "must be non-empty".into(),
            });
        }
        if self.statement.trim().is_empty() {
            return Err(WitnessError::InvalidField {
                field: "phi.statement",
                reason: "must be non-empty".into(),
            });
        }
        if self.formal_expr.trim().is_empty() {
            return Err(WitnessError::InvalidField {
                field: "phi.formal_expr",
                reason: "must be non-empty".into(),
            });
        }
        normalize_sha256("phi.payload_sha256", &self.payload_sha256)?;
        Ok(())
    }
}

/// Explicit assumption context `Gamma`: named premises, dependency object IDs, and artifact digests.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Assumptions {
    pub premises: Vec<String>,
    /// Upstream [`KnowledgeObject::object_id`] identifiers this belief depends on.
    pub dependency_object_ids: Vec<String>,
    /// Canonical SHA-256 digests of external assumptions/dependencies.
    pub dependency_digests: Vec<String>,
}

impl Assumptions {
    pub fn validate(&self) -> Result<(), WitnessError> {
        for dep_id in &self.dependency_object_ids {
            normalize_sha256("gamma.dependency_object_ids", dep_id)?;
        }
        for digest in &self.dependency_digests {
            normalize_sha256("gamma.dependency_digests", digest)?;
        }
        Ok(())
    }
}

/// Provenance receipt `pi` linking a [`KnowledgeObject`] to its authoring context and parent commits.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProvenanceReceipt {
    pub author_id: String,
    pub source_uri: String,
    pub parent_commit_digests: Vec<String>,
    pub created_epoch_s: u64,
    pub nonce_hex: String,
}

impl ProvenanceReceipt {
    pub fn validate(&self) -> Result<(), WitnessError> {
        if self.author_id.trim().is_empty() {
            return Err(WitnessError::InvalidField {
                field: "pi.author_id",
                reason: "must be non-empty".into(),
            });
        }
        if self.source_uri.trim().is_empty() {
            return Err(WitnessError::InvalidField {
                field: "pi.source_uri",
                reason: "must be non-empty".into(),
            });
        }
        for parent in &self.parent_commit_digests {
            normalize_sha256("pi.parent_commit_digests", parent)?;
        }
        if self.nonce_hex.trim().is_empty()
            || !self.nonce_hex.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Err(WitnessError::InvalidField {
                field: "pi.nonce_hex",
                reason: "must be non-empty hexadecimal".into(),
            });
        }
        Ok(())
    }
}

/// Logical institution identifier `I` specifying the proof/model-theory signature system.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LogicalInstitution {
    pub institution_id: String,
    pub signature_system: String,
}

impl LogicalInstitution {
    pub fn validate(&self) -> Result<(), WitnessError> {
        if self.institution_id.trim().is_empty() {
            return Err(WitnessError::InvalidField {
                field: "institution.institution_id",
                reason: "must be non-empty".into(),
            });
        }
        if self.signature_system.trim().is_empty() {
            return Err(WitnessError::InvalidField {
                field: "institution.signature_system",
                reason: "must be non-empty".into(),
            });
        }
        Ok(())
    }
}

/// Witness payload `w` carried by a [`KnowledgeObject`], strictly separating bit-exact fiber
/// reconstruction from certified bounded quantized approximation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WitnessPayload {
    ExactFiber {
        projection: EncodedProjection,
        witness: ExactFiberWitness,
    },
    QuantizedBound {
        quantized_values: Vec<f32>,
        witness: QuantizedBoundWitness,
    },
}

impl WitnessPayload {
    /// True iff this witness certifies exact lossless reconstruction (`ExactFiber`).
    /// Strictly `false` for `QuantizedBound`.
    #[inline]
    pub const fn is_exact(&self) -> bool {
        matches!(self, Self::ExactFiber { .. })
    }

    /// Canonical payload SHA-256 bound inside the witness.
    pub fn bound_payload_sha256(&self) -> &str {
        match self {
            Self::ExactFiber { witness, .. } => &witness.payload_sha256,
            Self::QuantizedBound { witness, .. } => &witness.quantized_sha256,
        }
    }

    /// Fail-closed verification of the witness payload (exact reconstruction + `E(x)` coupling
    /// OR certified `L_inf`/`L_2` approximation bounds).
    pub fn verify(&self) -> Result<(), WitnessError> {
        match self {
            Self::ExactFiber {
                projection,
                witness,
            } => {
                let _ = decode_exact_with_witness(projection, witness)?;
                Ok(())
            }
            Self::QuantizedBound {
                quantized_values,
                witness,
            } => witness.verify_quantized_slice(quantized_values),
        }
    }

    /// Deterministic SHA-256 digest of the witness payload contents.
    pub fn digest_sha256(&self) -> String {
        let mut h = Sha256::new();
        match self {
            Self::ExactFiber {
                projection,
                witness,
            } => {
                push_len_prefixed(&mut h, b"exact_fiber");
                push_len_prefixed(&mut h, projection.projection_sha256.as_bytes());
                push_len_prefixed(&mut h, witness.coupled_projection_sha256.as_bytes());
                push_len_prefixed(&mut h, witness.payload_sha256.as_bytes());
                push_len_prefixed(&mut h, witness.coupling_tag_sha256.as_bytes());
                h.update(witness.fiber_bits_lb.to_be_bytes());
                h.update(witness.witness_bits.to_be_bytes());
                push_len_prefixed(&mut h, &projection.projected_high_nibbles);
                push_len_prefixed(&mut h, &witness.masked_low_nibbles);
            }
            Self::QuantizedBound {
                quantized_values,
                witness,
            } => {
                push_len_prefixed(&mut h, b"quantized_bound");
                push_len_prefixed(&mut h, witness.quantization_format.as_bytes());
                h.update(witness.element_count.to_be_bytes());
                push_len_prefixed(&mut h, witness.reference_sha256.as_bytes());
                push_len_prefixed(&mut h, witness.quantized_sha256.as_bytes());
                h.update(canonical_f64_bits(witness.max_abs_err));
                h.update(canonical_f64_bits(witness.l2_err));
                h.update(canonical_f64_bits(witness.certified_linf_bound));
                h.update(canonical_f64_bits(witness.certified_l2_bound));
                h.update((quantized_values.len() as u64).to_be_bytes());
                for &v in quantized_values {
                    let norm = if v == 0.0 { 0.0f32 } else { v };
                    h.update(norm.to_bits().to_le_bytes());
                }
            }
        }
        hex::encode(h.finalize())
    }
}

/// Typed Knowledge Object `k = (phi, Gamma, w, pi, I, v, sigma)`.
///
/// # Epistemic Security Boundary
///
/// The attached FIPS 204 ML-DSA-65 signature `sigma` proves **cryptographic signer authenticity
/// and tamper-evidence ONLY** — it NEVER proves propositional truth (`phi`). Propositional
/// admission MUST be independently verified by a [`K0Verifier`] checking [`RootKernelPin`],
/// [`TypedTenGateCertificate`], [`WitnessPayload`], `sigma`, and [`DegeneracyGate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KnowledgeObject {
    /// Canonical SHA-256 identity computed deterministically over `(phi, gamma, w, pi, institution, verifier_version, status)`.
    pub object_id: String,
    /// Proposition / structured claim `phi`.
    pub phi: Proposition,
    /// Explicit assumptions and dependency digests `Gamma`.
    pub gamma: Assumptions,
    /// Witness payload `w` (`ExactFiber` or `QuantizedBound`).
    pub w: WitnessPayload,
    /// Provenance receipt and parent commit digests `pi`.
    pub pi: ProvenanceReceipt,
    /// Logical institution identifier `I`.
    pub institution: LogicalInstitution,
    /// Pinned root verification kernel version `v`.
    pub verifier_version: RootKernelPin,
    /// Epistemic status classification.
    pub status: EpistemicStatus,
    /// FIPS 204 ML-DSA-65 signature `sigma` over canonical digest (authenticity != truth).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma: Option<MlDsa65Envelope>,
}

fn knowledge_signing_payload(object_id: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(MLDSA65_KNOWLEDGE_DOMAIN.len() + 1 + object_id.len());
    out.extend_from_slice(MLDSA65_KNOWLEDGE_DOMAIN.as_bytes());
    out.push(0);
    out.extend_from_slice(object_id.as_bytes());
    out
}

impl KnowledgeObject {
    /// Construct a new typed [`KnowledgeObject`], validating all sub-fields and computing its
    /// canonical `object_id` SHA-256 digest.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        phi: Proposition,
        gamma: Assumptions,
        w: WitnessPayload,
        pi: ProvenanceReceipt,
        institution: LogicalInstitution,
        verifier_version: RootKernelPin,
        status: EpistemicStatus,
    ) -> Result<Self, WitnessError> {
        let mut obj = Self {
            object_id: String::new(),
            phi,
            gamma,
            w,
            pi,
            institution,
            verifier_version,
            status,
            sigma: None,
        };
        obj.validate_unsigned_fields()?;
        obj.object_id = obj.compute_canonical_digest_sha256()?;
        Ok(obj)
    }

    /// Validate structural invariants of all unsigned fields (`phi`, `gamma`, `w`, `pi`,
    /// `institution`, `verifier_version`) and verify `phi.payload_sha256` binds to `w`.
    pub fn validate_unsigned_fields(&self) -> Result<(), WitnessError> {
        self.phi.validate()?;
        self.gamma.validate()?;
        self.w.verify()?;
        self.pi.validate()?;
        self.institution.validate()?;
        self.verifier_version.validate()?;

        let expected_payload_sha = self.w.bound_payload_sha256();
        if self.phi.payload_sha256 != expected_payload_sha {
            return Err(WitnessError::IntegrityMismatch {
                field: "phi.payload_sha256",
                expected: expected_payload_sha.to_string(),
                actual: self.phi.payload_sha256.clone(),
            });
        }
        Ok(())
    }

    /// Deterministically hash `(phi, gamma, w, pi, institution, verifier_version, status)`
    /// excluding `object_id` and `sigma`.
    pub fn compute_canonical_digest_sha256(&self) -> Result<String, WitnessError> {
        let mut h = Sha256::new();
        push_len_prefixed(&mut h, KNOWLEDGE_DIGEST_DOMAIN);
        push_len_prefixed(&mut h, self.phi.claim_id.as_bytes());
        push_len_prefixed(&mut h, self.phi.statement.as_bytes());
        push_len_prefixed(&mut h, self.phi.formal_expr.as_bytes());
        push_len_prefixed(&mut h, self.phi.payload_sha256.as_bytes());

        h.update((self.gamma.premises.len() as u64).to_be_bytes());
        for p in &self.gamma.premises {
            push_len_prefixed(&mut h, p.as_bytes());
        }
        h.update((self.gamma.dependency_object_ids.len() as u64).to_be_bytes());
        for id in &self.gamma.dependency_object_ids {
            push_len_prefixed(&mut h, id.as_bytes());
        }
        h.update((self.gamma.dependency_digests.len() as u64).to_be_bytes());
        for d in &self.gamma.dependency_digests {
            push_len_prefixed(&mut h, d.as_bytes());
        }

        push_len_prefixed(&mut h, self.w.digest_sha256().as_bytes());

        push_len_prefixed(&mut h, self.pi.author_id.as_bytes());
        push_len_prefixed(&mut h, self.pi.source_uri.as_bytes());
        h.update((self.pi.parent_commit_digests.len() as u64).to_be_bytes());
        for c in &self.pi.parent_commit_digests {
            push_len_prefixed(&mut h, c.as_bytes());
        }
        h.update(self.pi.created_epoch_s.to_be_bytes());
        push_len_prefixed(&mut h, self.pi.nonce_hex.as_bytes());

        push_len_prefixed(&mut h, self.institution.institution_id.as_bytes());
        push_len_prefixed(&mut h, self.institution.signature_system.as_bytes());

        push_len_prefixed(&mut h, self.verifier_version.lean_version.as_bytes());
        push_len_prefixed(&mut h, self.verifier_version.z3_version.as_bytes());
        push_len_prefixed(
            &mut h,
            self.verifier_version.verifier_policy_version.as_bytes(),
        );
        push_len_prefixed(&mut h, self.status.as_str().as_bytes());

        Ok(hex::encode(h.finalize()))
    }

    /// Sign the canonical `object_id` digest with deterministic FIPS 204 ML-DSA-65.
    ///
    /// Note: attaching `sigma` proves cryptographic authorship/integrity ONLY; it does NOT
    /// establish propositional truth.
    pub fn sign_mldsa65(&mut self, seed: &[u8; 32]) -> Result<(), WitnessError> {
        self.validate_unsigned_fields()?;
        let recomputed = self.compute_canonical_digest_sha256()?;
        if self.object_id != recomputed {
            return Err(WitnessError::IntegrityMismatch {
                field: "object_id",
                expected: recomputed,
                actual: self.object_id.clone(),
            });
        }
        let sk = SigningKey::<MlDsa65>::from_seed(&Seed::from(*seed));
        let expanded = sk.expanded_key();
        let pubkey_hex = hex::encode(expanded.verifying_key().encode());
        let msg = knowledge_signing_payload(&self.object_id);
        let sig = expanded
            .sign_deterministic(&msg, b"")
            .map_err(|_| WitnessError::SignatureVerification("ML-DSA-65 signing failed".into()))?;
        self.sigma = Some(MlDsa65Envelope {
            algorithm: "ML-DSA-65".to_string(),
            domain: MLDSA65_KNOWLEDGE_DOMAIN.to_string(),
            signer_pubkey_hex: pubkey_hex,
            signature_hex: hex::encode(sig.encode()),
        });
        Ok(())
    }

    /// Verify cryptographic signer authenticity (`sigma`) against a pinned verifying key.
    ///
    /// **WARNING:** This verifies cryptographic authenticity and tamper-evidence ONLY — it NEVER
    /// verifies propositional truth (`phi`). Use [`StrictK0Verifier::verify_knowledge_admission`]
    /// for full admission verification.
    pub fn verify_signature_authenticity_only(
        &self,
        expected_pubkey_hex: &str,
    ) -> Result<(), WitnessError> {
        let recomputed = self.compute_canonical_digest_sha256()?;
        if self.object_id != recomputed {
            return Err(WitnessError::IntegrityMismatch {
                field: "object_id",
                expected: recomputed,
                actual: self.object_id.clone(),
            });
        }
        let env = self.sigma.as_ref().ok_or_else(|| {
            WitnessError::SignatureVerification(
                "missing ML-DSA-65 signature envelope `sigma`".into(),
            )
        })?;
        if env.algorithm != "ML-DSA-65" {
            return Err(WitnessError::SignatureVerification(format!(
                "unsupported algorithm `{}` (expected ML-DSA-65)",
                env.algorithm
            )));
        }
        if env.domain != MLDSA65_KNOWLEDGE_DOMAIN {
            return Err(WitnessError::SignatureVerification(format!(
                "unexpected signature domain `{}`",
                env.domain
            )));
        }
        if !env
            .signer_pubkey_hex
            .eq_ignore_ascii_case(expected_pubkey_hex)
        {
            return Err(WitnessError::SignatureVerification(
                "knowledge object signer public key does not match pinned verifier key".into(),
            ));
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

        let msg = knowledge_signing_payload(&self.object_id);
        if !vk.verify_with_context(&msg, b"", &sig) {
            return Err(WitnessError::SignatureVerification(
                "ML-DSA-65 verification rejected tampered or forged knowledge object".into(),
            ));
        }
        Ok(())
    }
}

/// Evidence witness justifying retraction of an admitted knowledge object upon discovery of a
/// contradiction or counterexample.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContradictionWitness {
    pub witness_id: String,
    pub reason: String,
    pub evidence_sha256: String,
    pub counterexample_payload: Vec<u8>,
}

impl ContradictionWitness {
    pub fn new(
        witness_id: impl Into<String>,
        reason: impl Into<String>,
        counterexample_payload: Vec<u8>,
    ) -> Result<Self, WitnessError> {
        let evidence_sha256 = hex::encode(Sha256::digest(&counterexample_payload));
        let witness = Self {
            witness_id: witness_id.into(),
            reason: reason.into(),
            evidence_sha256,
            counterexample_payload,
        };
        witness.validate()?;
        Ok(witness)
    }

    pub fn validate(&self) -> Result<(), WitnessError> {
        if self.witness_id.trim().is_empty() {
            return Err(WitnessError::InvalidField {
                field: "contradiction.witness_id",
                reason: "must be non-empty".into(),
            });
        }
        if self.reason.trim().is_empty() {
            return Err(WitnessError::InvalidField {
                field: "contradiction.reason",
                reason: "must be non-empty".into(),
            });
        }
        normalize_sha256("contradiction.evidence_sha256", &self.evidence_sha256)?;
        let actual = hex::encode(Sha256::digest(&self.counterexample_payload));
        if actual != self.evidence_sha256 {
            return Err(WitnessError::IntegrityMismatch {
                field: "contradiction.evidence_sha256",
                expected: self.evidence_sha256.clone(),
                actual,
            });
        }
        Ok(())
    }
}

/// Immutable audit record stored when a belief is retracted (directly or transitively).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContradictionRecord {
    pub retracted_object_id: String,
    pub root_retracted_id: String,
    pub transitive: bool,
    pub contradiction: ContradictionWitness,
}

/// Monotonic append-only provenance event recorded by [`KnowledgeGraph`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum KnowledgeProvenanceEvent {
    Admitted {
        sequence: u64,
        object_id: String,
        status: EpistemicStatus,
        dependency_count: usize,
    },
    Retracted {
        sequence: u64,
        object_id: String,
        root_retracted_id: String,
        contradiction_witness_id: String,
        contradiction_evidence_sha256: String,
        reason: String,
        transitive: bool,
    },
}

/// Monotonic append-only epistemic knowledge graph supporting non-dogmatic belief retraction.
///
/// Objects are NEVER deleted from historical provenance; `retract(object_id, contradiction_witness)`
/// preserves the complete historical record while transitioning `object_id` AND all transitively
/// dependent beliefs to [`EpistemicStatus::Retracted`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct KnowledgeGraph {
    objects: BTreeMap<String, KnowledgeObject>,
    active_status: BTreeMap<String, EpistemicStatus>,
    dependents: BTreeMap<String, BTreeSet<String>>,
    retractions: BTreeMap<String, ContradictionRecord>,
    provenance_events: Vec<KnowledgeProvenanceEvent>,
}

impl KnowledgeGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.objects.len()
    }

    pub fn is_empty(&self) -> bool {
        self.objects.is_empty()
    }

    /// Retrieve an admitted object's immutable historical record (preserved even after retraction).
    pub fn get_object(&self, object_id: &str) -> Option<&KnowledgeObject> {
        self.objects.get(object_id)
    }

    /// Retrieve the current active [`EpistemicStatus`] of `object_id`.
    pub fn status_of(&self, object_id: &str) -> Option<EpistemicStatus> {
        self.active_status.get(object_id).copied()
    }

    /// Retrieve the contradiction record for a retracted object, if retracted.
    pub fn retraction_of(&self, object_id: &str) -> Option<&ContradictionRecord> {
        self.retractions.get(object_id)
    }

    /// Append-only provenance log of all admissions and retractions.
    pub fn provenance_events(&self) -> &[KnowledgeProvenanceEvent] {
        &self.provenance_events
    }

    /// All stored object IDs in deterministic sorted order.
    pub fn object_ids(&self) -> Vec<String> {
        self.objects.keys().cloned().collect()
    }

    /// Admit a verified [`KnowledgeObject`] into the append-only graph.
    ///
    /// Fails closed if `object_id` does not match its canonical digest, if it already exists,
    /// if its status is `Retracted` or `ProvenObstruction`, or if any declared dependency in
    /// `gamma.dependency_object_ids` is missing or retracted.
    pub fn admit(&mut self, obj: KnowledgeObject) -> Result<String, WitnessError> {
        obj.validate_unsigned_fields()?;
        let recomputed = obj.compute_canonical_digest_sha256()?;
        if obj.object_id != recomputed {
            return Err(WitnessError::IntegrityMismatch {
                field: "object_id",
                expected: recomputed,
                actual: obj.object_id.clone(),
            });
        }
        if !obj.status.is_admissible_active() {
            return Err(WitnessError::KnowledgeRetracted {
                object_id: obj.object_id.clone(),
                reason: format!("cannot admit object with status `{}`", obj.status.as_str()),
            });
        }
        if self.objects.contains_key(&obj.object_id) {
            return Err(WitnessError::InvalidField {
                field: "object_id",
                reason: format!("knowledge object `{}` is already admitted", obj.object_id),
            });
        }

        for dep_id in &obj.gamma.dependency_object_ids {
            let dep_status = self
                .active_status
                .get(dep_id)
                .copied()
                .ok_or_else(|| WitnessError::KnowledgeNotFound(dep_id.clone()))?;
            if !dep_status.is_admissible_active() {
                return Err(WitnessError::KnowledgeRetracted {
                    object_id: dep_id.clone(),
                    reason: format!(
                        "dependency `{dep_id}` has non-active status `{}`",
                        dep_status.as_str()
                    ),
                });
            }
        }

        let id = obj.object_id.clone();
        let status = obj.status;
        let dep_count = obj.gamma.dependency_object_ids.len();
        for dep_id in &obj.gamma.dependency_object_ids {
            self.dependents
                .entry(dep_id.clone())
                .or_default()
                .insert(id.clone());
        }
        self.objects.insert(id.clone(), obj);
        self.active_status.insert(id.clone(), status);
        self.provenance_events
            .push(KnowledgeProvenanceEvent::Admitted {
                sequence: self.provenance_events.len() as u64,
                object_id: id.clone(),
                status,
                dependency_count: dep_count,
            });
        Ok(id)
    }

    /// Retract `object_id` with a validated [`ContradictionWitness`].
    ///
    /// Preserves the full historical [`KnowledgeObject`] record and append-only provenance log
    /// while transitioning `object_id` AND every transitively dependent belief to
    /// [`EpistemicStatus::Retracted`]. Returns all object IDs retracted by this operation.
    pub fn retract(
        &mut self,
        object_id: &str,
        contradiction_witness: ContradictionWitness,
    ) -> Result<Vec<String>, WitnessError> {
        contradiction_witness.validate()?;
        if !self.objects.contains_key(object_id) {
            return Err(WitnessError::KnowledgeNotFound(object_id.to_string()));
        }

        let mut queue = VecDeque::new();
        let mut visited = BTreeSet::new();
        queue.push_back((object_id.to_string(), false));
        visited.insert(object_id.to_string());

        let mut retracted_ids = Vec::new();
        while let Some((curr_id, transitive)) = queue.pop_front() {
            self.active_status
                .insert(curr_id.clone(), EpistemicStatus::Retracted);
            self.retractions.insert(
                curr_id.clone(),
                ContradictionRecord {
                    retracted_object_id: curr_id.clone(),
                    root_retracted_id: object_id.to_string(),
                    transitive,
                    contradiction: contradiction_witness.clone(),
                },
            );
            self.provenance_events
                .push(KnowledgeProvenanceEvent::Retracted {
                    sequence: self.provenance_events.len() as u64,
                    object_id: curr_id.clone(),
                    root_retracted_id: object_id.to_string(),
                    contradiction_witness_id: contradiction_witness.witness_id.clone(),
                    contradiction_evidence_sha256: contradiction_witness.evidence_sha256.clone(),
                    reason: contradiction_witness.reason.clone(),
                    transitive,
                });
            retracted_ids.push(curr_id.clone());

            if let Some(children) = self.dependents.get(&curr_id) {
                for child in children {
                    if visited.insert(child.clone()) {
                        queue.push_back((child.clone(), true));
                    }
                }
            }
        }

        Ok(retracted_ids)
    }

    /// Canonical deterministic SHA-256 digest of the entire knowledge graph state (objects,
    /// active epistemic statuses, and append-only provenance history).
    pub fn state_digest_sha256(&self) -> String {
        let mut h = Sha256::new();
        push_len_prefixed(&mut h, KNOWLEDGE_GRAPH_STATE_DOMAIN);
        h.update((self.objects.len() as u64).to_be_bytes());
        for (id, obj) in &self.objects {
            push_len_prefixed(&mut h, id.as_bytes());
            let st = self
                .active_status
                .get(id)
                .copied()
                .unwrap_or(obj.status)
                .as_str();
            push_len_prefixed(&mut h, st.as_bytes());
            push_len_prefixed(&mut h, obj.w.digest_sha256().as_bytes());
        }
        h.update((self.provenance_events.len() as u64).to_be_bytes());
        for ev in &self.provenance_events {
            match ev {
                KnowledgeProvenanceEvent::Admitted {
                    sequence,
                    object_id,
                    status,
                    dependency_count,
                } => {
                    push_len_prefixed(&mut h, b"admitted");
                    h.update(sequence.to_be_bytes());
                    push_len_prefixed(&mut h, object_id.as_bytes());
                    push_len_prefixed(&mut h, status.as_str().as_bytes());
                    h.update((*dependency_count as u64).to_be_bytes());
                }
                KnowledgeProvenanceEvent::Retracted {
                    sequence,
                    object_id,
                    root_retracted_id,
                    contradiction_witness_id,
                    contradiction_evidence_sha256,
                    reason,
                    transitive,
                } => {
                    push_len_prefixed(&mut h, b"retracted");
                    h.update(sequence.to_be_bytes());
                    push_len_prefixed(&mut h, object_id.as_bytes());
                    push_len_prefixed(&mut h, root_retracted_id.as_bytes());
                    push_len_prefixed(&mut h, contradiction_witness_id.as_bytes());
                    push_len_prefixed(&mut h, contradiction_evidence_sha256.as_bytes());
                    push_len_prefixed(&mut h, reason.as_bytes());
                    h.update([u8::from(*transitive)]);
                }
            }
        }
        hex::encode(h.finalize())
    }
}

/// Evidence certificate for one named mandatory gate inside [`TypedTenGateCertificate`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GateCertificate {
    pub passed: bool,
    pub evidence_sha256: String,
    pub summary: String,
}

impl GateCertificate {
    pub fn passed(evidence_sha256: impl Into<String>, summary: impl Into<String>) -> Self {
        Self {
            passed: true,
            evidence_sha256: evidence_sha256.into(),
            summary: summary.into(),
        }
    }

    pub fn failed(evidence_sha256: impl Into<String>, summary: impl Into<String>) -> Self {
        Self {
            passed: false,
            evidence_sha256: evidence_sha256.into(),
            summary: summary.into(),
        }
    }

    pub fn validate(&self, gate: &'static str) -> Result<(), WitnessError> {
        normalize_sha256("gate.evidence_sha256", &self.evidence_sha256).map_err(|e| {
            WitnessError::GateRejected {
                gate,
                reason: e.to_string(),
            }
        })?;
        if self.summary.trim().is_empty() {
            return Err(WitnessError::GateRejected {
                gate,
                reason: "summary must be non-empty".into(),
            });
        }
        if !self.passed {
            return Err(WitnessError::GateRejected {
                gate,
                reason: self.summary.clone(),
            });
        }
        Ok(())
    }
}

/// Engine-specific runtime checks. The field numbers are local to this type. They must
/// never be cast positionally into [`crate::HardGateRecord`]. [`crate::CertifiedRegistry`]
/// requires both sets of checks and independent approval of the transition.
///
/// All 10 mandatory gates are statically typed named fields — there is NO `Vec<bool>` and
/// therefore NO empty-list vacuous-pass bypass.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TypedTenGateCertificate {
    /// Gate 1: Immutable root verification kernel `K_0` version & policy pin.
    pub g1_root_kernel_pin: GateCertificate,
    /// Gate 2: Witness exact fiber reconstruction (`ExactFiberWitness`) or certified
    /// approximation bound (`QuantizedBoundWitness`).
    pub g2_witness_reconstruction: GateCertificate,
    /// Gate 3: FIPS 204 ML-DSA-65 cryptographic signature authenticity against pinned pubkey.
    pub g3_mldsa65_authenticity: GateCertificate,
    /// Gate 4: HIP-0311 execution track separation & `0 B` GPU VRAM `.plebank` invariant.
    pub g4_track_isolation: GateCertificate,
    /// Gate 5: Pre-eval `DegeneracyGate` (Cl(4,1) Witt null cone, Cayley-Dickson, spectral rank).
    pub g5_degeneracy_gate: GateCertificate,
    /// Gate 6: Append-only provenance receipt & parent commit lineage integrity.
    pub g6_provenance_lineage: GateCertificate,
    /// Gate 7: Epistemic consistency & contradiction-free dependency closure.
    pub g7_epistemic_consistency: GateCertificate,
    /// Gate 8: Frozen shared MoE backbone (`L16..=39`, `0 GiB` duplicate expert RAM).
    pub g8_shared_backbone_invariance: GateCertificate,
    /// Gate 9: Verifier refinement soundness (`V_{t+1} <= V_t` under `K_0`).
    pub g9_refinement_soundness: GateCertificate,
    /// Gate 10: Atomic commit & verified `state_root_sha256` rollback readiness.
    pub g10_atomic_rollback_readiness: GateCertificate,
}

impl TypedTenGateCertificate {
    /// Fixed-length `[(&'static str, &GateCertificate); 10]` view of all 10 mandatory gates.
    pub fn gates(&self) -> [(&'static str, &GateCertificate); 10] {
        [
            ("g1_root_kernel_pin", &self.g1_root_kernel_pin),
            ("g2_witness_reconstruction", &self.g2_witness_reconstruction),
            ("g3_mldsa65_authenticity", &self.g3_mldsa65_authenticity),
            ("g4_track_isolation", &self.g4_track_isolation),
            ("g5_degeneracy_gate", &self.g5_degeneracy_gate),
            ("g6_provenance_lineage", &self.g6_provenance_lineage),
            ("g7_epistemic_consistency", &self.g7_epistemic_consistency),
            (
                "g8_shared_backbone_invariance",
                &self.g8_shared_backbone_invariance,
            ),
            ("g9_refinement_soundness", &self.g9_refinement_soundness),
            (
                "g10_atomic_rollback_readiness",
                &self.g10_atomic_rollback_readiness,
            ),
        ]
    }

    /// True iff ALL 10 mandatory gates passed with valid SHA-256 evidence digests and summaries.
    pub fn all_ten_passed(&self) -> bool {
        self.verify_all_ten().is_ok()
    }

    /// Fail-closed check across all 10 named mandatory gates.
    pub fn verify_all_ten(&self) -> Result<(), WitnessError> {
        for (name, gate) in self.gates() {
            gate.validate(name)?;
        }
        Ok(())
    }

    /// Canonical SHA-256 digest over all 10 mandatory gates in fixed order.
    pub fn digest_sha256(&self) -> String {
        let mut h = Sha256::new();
        push_len_prefixed(&mut h, TEN_GATE_DIGEST_DOMAIN);
        for (name, gate) in self.gates() {
            push_len_prefixed(&mut h, name.as_bytes());
            h.update([u8::from(gate.passed)]);
            push_len_prefixed(&mut h, gate.evidence_sha256.as_bytes());
            push_len_prefixed(&mut h, gate.summary.as_bytes());
        }
        hex::encode(h.finalize())
    }
}

/// Tensor slice input evaluated independently by `K_0`'s [`DegeneracyGate`].
#[derive(Debug, Clone)]
pub struct DegeneracyCheckInput<'a> {
    pub matrix: &'a [f32],
    pub rows: usize,
    pub cols: usize,
    pub format: QuantizationFormat,
    pub bf16_reference: Option<&'a [f32]>,
}

/// Machine-verifiable receipt produced by [`K0Verifier::verify_knowledge_admission`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct K0VerificationReport {
    pub object_id: String,
    pub kernel_pin: RootKernelPin,
    pub ten_gate_digest_sha256: String,
    pub witness_is_exact: bool,
    pub degeneracy_verdict: DegeneracyVerdict,
    pub verified_signer_pubkey_hex: String,
    pub admission_receipt_sha256: String,
}

/// Independent Root Verification Kernel (`K_0`) trait governing knowledge admission.
pub trait K0Verifier {
    fn root_kernel_pin(&self) -> &RootKernelPin;
    fn verify_knowledge_admission(
        &self,
        object: &KnowledgeObject,
        gates: &TypedTenGateCertificate,
        degeneracy_input: &DegeneracyCheckInput<'_>,
    ) -> Result<K0VerificationReport, WitnessError>;
}

/// Strict fail-closed implementation of the root verification kernel [`K0Verifier`].
///
/// Independently enforces:
/// - (a) [`RootKernelPin`] exact match (`lean_version`, `z3_version`, `verifier_policy_version`)
/// - (b) [`TypedTenGateCertificate::all_ten_passed`]
/// - (c) [`WitnessPayload`] exact fiber reconstruction + `E(x)` coupling OR certified quantized
///   bound verification
/// - (d) FIPS 204 ML-DSA-65 `sigma` authenticity verification against the pinned pubkey
/// - (e) [`DegeneracyGate`] pre-eval tensor sanity verification
#[derive(Debug, Clone)]
pub struct StrictK0Verifier {
    pinned_kernel: RootKernelPin,
    pinned_pubkey_hex: String,
    degeneracy_gate: DegeneracyGate,
}

impl StrictK0Verifier {
    pub fn new(
        pinned_kernel: RootKernelPin,
        pinned_pubkey_hex: impl Into<String>,
        degeneracy_gate: DegeneracyGate,
    ) -> Result<Self, WitnessError> {
        pinned_kernel.validate()?;
        let pinned_pubkey_hex = pinned_pubkey_hex.into().trim().to_ascii_lowercase();
        let pk_bytes = hex::decode(&pinned_pubkey_hex).map_err(|e| {
            WitnessError::SignatureVerification(format!("invalid pinned pubkey hex: {e}"))
        })?;
        if pk_bytes.len() != MLDSA65_PUBLIC_KEY_BYTES {
            return Err(WitnessError::SignatureVerification(format!(
                "invalid pinned ML-DSA-65 public key length: expected {MLDSA65_PUBLIC_KEY_BYTES}, got {}",
                pk_bytes.len()
            )));
        }
        Ok(Self {
            pinned_kernel,
            pinned_pubkey_hex,
            degeneracy_gate,
        })
    }

    #[inline]
    pub fn pinned_pubkey_hex(&self) -> &str {
        &self.pinned_pubkey_hex
    }

    #[inline]
    pub fn degeneracy_gate(&self) -> &DegeneracyGate {
        &self.degeneracy_gate
    }
}

impl K0Verifier for StrictK0Verifier {
    fn root_kernel_pin(&self) -> &RootKernelPin {
        &self.pinned_kernel
    }

    fn verify_knowledge_admission(
        &self,
        object: &KnowledgeObject,
        gates: &TypedTenGateCertificate,
        degeneracy_input: &DegeneracyCheckInput<'_>,
    ) -> Result<K0VerificationReport, WitnessError> {
        // (a) RootKernelPin exact match.
        object
            .verifier_version
            .validate_against(&self.pinned_kernel)?;

        // (b) TypedTenGateCertificate: all 10 mandatory named gates must pass.
        gates.verify_all_ten()?;
        if !gates.all_ten_passed() {
            return Err(WitnessError::GateRejected {
                gate: "ten_gate_product",
                reason: "not all 10 mandatory gates passed".into(),
            });
        }

        // Reject retracted or proven-obstruction objects from admission.
        if !object.status.is_admissible_active() {
            return Err(WitnessError::KnowledgeRetracted {
                object_id: object.object_id.clone(),
                reason: format!(
                    "object status `{}` is not admissible",
                    object.status.as_str()
                ),
            });
        }

        // (c) Witness verification + E(x)-coupling check (or certified quantized bound check)
        //     and canonical digest integrity.
        object.validate_unsigned_fields()?;
        let recomputed_id = object.compute_canonical_digest_sha256()?;
        if object.object_id != recomputed_id {
            return Err(WitnessError::IntegrityMismatch {
                field: "object_id",
                expected: recomputed_id,
                actual: object.object_id.clone(),
            });
        }

        // (d) ML-DSA-65 `sigma` authenticity verification against pinned verifying key.
        //     Authenticity is necessary for admission, never sufficient for propositional truth.
        object.verify_signature_authenticity_only(&self.pinned_pubkey_hex)?;

        // (e) Independent DegeneracyGate verification.
        let degeneracy_verdict = self.degeneracy_gate.analyze_matrix_slice(
            degeneracy_input.matrix,
            degeneracy_input.rows,
            degeneracy_input.cols,
            degeneracy_input.format,
            degeneracy_input.bf16_reference,
        );
        if !degeneracy_verdict.passed {
            let reasons = degeneracy_verdict
                .reasons
                .iter()
                .map(|r| format!("{r:?}"))
                .collect();
            return Err(WitnessError::DegeneracyRejected { reasons });
        }

        let ten_gate_digest_sha256 = gates.digest_sha256();
        let mut h = Sha256::new();
        push_len_prefixed(&mut h, K0_RECEIPT_DOMAIN);
        push_len_prefixed(&mut h, object.object_id.as_bytes());
        push_len_prefixed(&mut h, self.pinned_kernel.lean_version.as_bytes());
        push_len_prefixed(&mut h, self.pinned_kernel.z3_version.as_bytes());
        push_len_prefixed(
            &mut h,
            self.pinned_kernel.verifier_policy_version.as_bytes(),
        );
        push_len_prefixed(&mut h, ten_gate_digest_sha256.as_bytes());
        push_len_prefixed(&mut h, self.pinned_pubkey_hex.as_bytes());
        h.update([u8::from(object.w.is_exact())]);
        let admission_receipt_sha256 = hex::encode(h.finalize());

        Ok(K0VerificationReport {
            object_id: object.object_id.clone(),
            kernel_pin: self.pinned_kernel.clone(),
            ten_gate_digest_sha256,
            witness_is_exact: object.w.is_exact(),
            degeneracy_verdict,
            verified_signer_pubkey_hex: self.pinned_pubkey_hex.clone(),
            admission_receipt_sha256,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{encode_exact_with_witness, mldsa65_verifying_key_hex_from_seed};

    const SAMPLE_DIGEST: &str = "1111111111111111111111111111111111111111111111111111111111111111";

    fn healthy_matrix(rows: usize, cols: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                let angle = std::f64::consts::PI * ((r as f64) + 0.5) * ((c as f64) + 0.5)
                    / (cols.max(rows) as f64);
                out.push(
                    (angle.cos() * 0.75 + (angle * 1.7 + (r as f64) * 0.31).sin() * 0.25) as f32,
                );
            }
        }
        out
    }

    fn all_passing_ten_gates() -> TypedTenGateCertificate {
        let g = |label: &str| GateCertificate::passed(SAMPLE_DIGEST, label);
        TypedTenGateCertificate {
            g1_root_kernel_pin: g("lean 4.14.0 + z3 5.5.0 pinned"),
            g2_witness_reconstruction: g("exact fiber reconstruction verified"),
            g3_mldsa65_authenticity: g("ml-dsa-65 verified"),
            g4_track_isolation: g("adaptive_zen8 0B VRAM"),
            g5_degeneracy_gate: g("cl41+sedenion+rank ok"),
            g6_provenance_lineage: g("append-only provenance ok"),
            g7_epistemic_consistency: g("no retracted dependencies"),
            g8_shared_backbone_invariance: g("L16..=39 frozen backbone"),
            g9_refinement_soundness: g("verifier refinement sound"),
            g10_atomic_rollback_readiness: g("snapshot root ready"),
        }
    }

    fn build_signed_object(
        claim_id: &str,
        payload: &[u8],
        deps: Vec<String>,
        seed: &[u8; 32],
    ) -> KnowledgeObject {
        let (projection, witness) = encode_exact_with_witness(payload);
        let payload_sha256 = witness.payload_sha256.clone();
        let mut obj = KnowledgeObject::new(
            Proposition {
                claim_id: claim_id.into(),
                statement: format!("Verified claim {claim_id}"),
                formal_expr: format!("Theorem({claim_id})"),
                payload_sha256,
            },
            Assumptions {
                premises: vec!["ZIP-0903".into()],
                dependency_object_ids: deps,
                dependency_digests: vec![SAMPLE_DIGEST.into()],
            },
            WitnessPayload::ExactFiber {
                projection,
                witness,
            },
            ProvenanceReceipt {
                author_id: "hanzo-zen8-runtime".into(),
                source_uri: "factory://hanzoai/engine".into(),
                parent_commit_digests: vec![SAMPLE_DIGEST.into()],
                created_epoch_s: 1_798_848_000,
                nonce_hex: "00aa11bb".into(),
            },
            LogicalInstitution {
                institution_id: "lean4.14-z3.5.5-cl41".into(),
                signature_system: "CIC+SMT-QF_LRA".into(),
            },
            RootKernelPin::canonical(),
            EpistemicStatus::DeductivelyVerified,
        )
        .unwrap();
        obj.sign_mldsa65(seed).unwrap();
        obj
    }

    #[test]
    fn strict_k0_verifier_admits_valid_and_rejects_pin_gate_sig_and_degeneracy_faults() {
        let seed = [0x44u8; 32];
        let pubkey = mldsa65_verifying_key_hex_from_seed(&seed);
        let verifier = StrictK0Verifier::new(
            RootKernelPin::canonical(),
            pubkey,
            DegeneracyGate::default(),
        )
        .unwrap();

        let obj = build_signed_object("claim-alpha", b"exact-claim-payload", vec![], &seed);
        let gates = all_passing_ten_gates();
        let mat = healthy_matrix(16, 32);
        let deg_in = DegeneracyCheckInput {
            matrix: &mat,
            rows: 16,
            cols: 32,
            format: QuantizationFormat::Ptq1_0,
            bf16_reference: Some(&mat),
        };

        let report = verifier
            .verify_knowledge_admission(&obj, &gates, &deg_in)
            .unwrap();
        assert!(report.witness_is_exact);
        assert_eq!(report.object_id, obj.object_id);

        // (a) Lean version mismatch fails closed.
        let mut wrong_lean = obj.clone();
        wrong_lean.verifier_version.lean_version = "4.13.0".into();
        assert!(matches!(
            verifier.verify_knowledge_admission(&wrong_lean, &gates, &deg_in),
            Err(WitnessError::KernelPinMismatch {
                field: "lean_version",
                ..
            })
        ));

        // (b) Any 1 of the 10 gates false fails closed.
        let mut bad_gates = gates.clone();
        bad_gates.g9_refinement_soundness = GateCertificate::failed(SAMPLE_DIGEST, "failed g9");
        assert!(!bad_gates.all_ten_passed());
        assert!(matches!(
            verifier.verify_knowledge_admission(&obj, &bad_gates, &deg_in),
            Err(WitnessError::GateRejected {
                gate: "g9_refinement_soundness",
                ..
            })
        ));

        // (d) Tampered signature fails closed.
        let mut bad_sig = obj.clone();
        let sig_hex = &mut bad_sig.sigma.as_mut().unwrap().signature_hex;
        let replacement = if sig_hex.starts_with('0') { "1" } else { "0" };
        sig_hex.replace_range(0..1, replacement);
        assert!(matches!(
            verifier.verify_knowledge_admission(&bad_sig, &gates, &deg_in),
            Err(WitnessError::SignatureVerification(_))
        ));

        // (e) Collapsed tensor fails DegeneracyGate.
        let dead = vec![0.0f32; 16 * 32];
        let bad_deg = DegeneracyCheckInput {
            matrix: &dead,
            rows: 16,
            cols: 32,
            format: QuantizationFormat::Ptq1_0,
            bf16_reference: Some(&mat),
        };
        assert!(matches!(
            verifier.verify_knowledge_admission(&obj, &gates, &bad_deg),
            Err(WitnessError::DegeneracyRejected { .. })
        ));
    }

    #[test]
    fn knowledge_graph_preserves_provenance_and_transitively_retracts_dependents() {
        let seed = [0x55u8; 32];
        let mut graph = KnowledgeGraph::new();

        let root_obj = build_signed_object("axiom-root", b"root-premise", vec![], &seed);
        let root_id = graph.admit(root_obj).unwrap();

        let mid_obj = build_signed_object("lemma-mid", b"mid-lemma", vec![root_id.clone()], &seed);
        let mid_id = graph.admit(mid_obj).unwrap();

        let leaf_obj = build_signed_object(
            "corollary-leaf",
            b"leaf-corollary",
            vec![mid_id.clone()],
            &seed,
        );
        let leaf_id = graph.admit(leaf_obj).unwrap();

        let independent_obj = build_signed_object("independent", b"unrelated-claim", vec![], &seed);
        let indep_id = graph.admit(independent_obj).unwrap();

        let contra = ContradictionWitness::new(
            "contra-001",
            "counterexample refutes axiom-root",
            b"x = 0 violates invariant".to_vec(),
        )
        .unwrap();
        let retracted = graph.retract(&root_id, contra).unwrap();
        assert_eq!(retracted.len(), 3);
        assert!(retracted.contains(&root_id));
        assert!(retracted.contains(&mid_id));
        assert!(retracted.contains(&leaf_id));

        // Transitive dependents retracted; independent belief stays active.
        assert_eq!(graph.status_of(&root_id), Some(EpistemicStatus::Retracted));
        assert_eq!(graph.status_of(&mid_id), Some(EpistemicStatus::Retracted));
        assert_eq!(graph.status_of(&leaf_id), Some(EpistemicStatus::Retracted));
        assert_eq!(
            graph.status_of(&indep_id),
            Some(EpistemicStatus::DeductivelyVerified)
        );

        // Full historical objects and monotonic append-only log are preserved.
        assert!(graph.get_object(&root_id).is_some());
        assert!(graph.get_object(&mid_id).is_some());
        assert!(graph.get_object(&leaf_id).is_some());
        assert_eq!(graph.provenance_events().len(), 4 + 3);
        assert!(graph.retraction_of(&leaf_id).unwrap().transitive);
        assert!(!graph.retraction_of(&root_id).unwrap().transitive);
    }
}
