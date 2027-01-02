// Copyright (C) 2027, Hanzo AI, Inc.
// SPDX-License-Identifier: Apache-2.0

//! Formal transition admission for Satori. The caller installs the reviewer and
//! root verifier once. Untrusted proposal data contains neither authority.
//! This interface checks evidence binding and control flow. Soundness of the
//! installed proof checker and agreement of its predicates with Lean are trust
//! assumptions, not consequences of hashing, signatures, or a positive receipt.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    CommitReceipt, DegeneracyCheckInput, EpistemicBitDeltaRegistry, EpistemicOverlay,
    EpistemicStatus, ExecutionTrack, K0Verifier, KnowledgeGraph, KnowledgeObject,
    RegistryTransaction, RollbackReceipt, RootKernelPin, StrictK0Verifier, TypedTenGateCertificate,
    WitnessError,
};

// One ordered product shared by the evidence and the projection to Lean Booleans.
// qualityScore and efficiencyScore are intentionally absent from this projection:
// hard_gate_score_invariance shows they cannot affect acceptance.
macro_rules! hard_gates {
    ($($field:ident),+ $(,)?) => {
        pub const HARD_GATE_NAMES: [&str; 10] = [$(stringify!($field)),+];

        #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
        #[serde(deny_unknown_fields)]
        pub struct HardGateRecord<T = bool> {
            $(pub $field: T),+
        }

        impl<T> HardGateRecord<T> {
            pub fn entries(&self) -> [(&'static str, &T); 10] {
                [$( (stringify!($field), &self.$field) ),+]
            }

            fn try_map<U, E>(&self, mut f: impl FnMut(&'static str, &T) -> Result<U, E>)
                -> Result<HardGateRecord<U>, E> {
                Ok(HardGateRecord {
                    $($field: f(stringify!($field), &self.$field)?),+
                })
            }
        }
    };
}

hard_gates! {
    g1_formal_kernel,
    g2_axiom_allowlist,
    g3_offshell_reconstruction,
    g4_degeneracy_bound,
    g5_horn_classification,
    g6_sheaf_descent,
    g7_capability_non_regression,
    g8_invariant_preservation,
    g9_provenance_integrity,
    g10_rollback_verified,
}

impl HardGateRecord {
    pub fn all_ten_pass(&self) -> bool {
        self.entries().into_iter().all(|(_, passed)| *passed)
    }
}

/// Serialized proposal evidence, never a decision.
pub type HardGateEvidence = HardGateRecord<Vec<u8>>;

/// Mirrors Satori.CertifiedEvolution.classifyHornSearch on verified inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HornOutcome {
    VerifiedFiller,
    UniqueFillerProven,
    MultipleFillers,
    ProvenObstruction,
    Unresolved,
}

impl HornOutcome {
    pub const fn classify(count: usize, uniqueness: bool, obstruction: bool) -> Self {
        match count {
            0 if obstruction => Self::ProvenObstruction,
            0 => Self::Unresolved,
            1 if uniqueness => Self::UniqueFillerProven,
            1 => Self::VerifiedFiller,
            _ => Self::MultipleFillers,
        }
    }

    pub const fn permits_direct_commit(self) -> bool {
        matches!(self, Self::UniqueFillerProven)
    }
}

/// Finite projection of Lean's promoteMemory and SMT's promote-status. These
/// labels are distinct from the graph's signed EpistemicStatus. This projection
/// neither changes graph state nor verifies a signature or a proposition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryStatus {
    Learned,
    Observed,
    Inferred,
    Conjecture,
    Verified,
    Contradiction,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryBinding<T> {
    pub content: T,
    pub context: T,
    pub dependencies: T,
    pub schema: T,
    pub verifier: T,
}

pub struct PromotionCertificate<T> {
    pub binding: MemoryBinding<T>,
    pub signature_valid: bool,
}

impl MemoryStatus {
    pub fn promote<T: Eq>(
        self,
        memory: &MemoryBinding<T>,
        certificate: Option<&PromotionCertificate<T>>,
    ) -> Self {
        match certificate {
            Some(c) if self != Self::Contradiction && c.signature_valid && &c.binding == memory => {
                Self::Verified
            }
            _ => self,
        }
    }
}

fn degeneracy_policy_digest(verifier: &StrictK0Verifier) -> Result<String, WitnessError> {
    let cfg = verifier.degeneracy_gate().config();
    let mut h = Sha256::new();
    h.update(b"HANZO_ZEN8_DEGENERACY_POLICY_V1");
    for limit in [
        cfg.max_witt_null_cone_ratio,
        cfg.max_cayley_dickson_degeneracy,
        cfg.min_effective_rank_ratio,
        cfg.max_zero_fraction,
        cfg.max_relative_quant_drift,
        cfg.min_ple_energy_ratio,
        cfg.max_ple_activation_drift,
    ] {
        if !limit.is_finite() || limit < 0.0 {
            return Err(WitnessError::InvalidField {
                field: "degeneracy_policy",
                reason: "limits must be finite and nonnegative".into(),
            });
        }
        h.update(limit.to_be_bytes());
    }
    if cfg.max_witt_null_cone_ratio > 1.0
        || cfg.max_cayley_dickson_degeneracy > 1.0
        || cfg.min_effective_rank_ratio == 0.0
        || cfg.min_effective_rank_ratio > 1.0
        || cfg.max_zero_fraction > 1.0
    {
        return Err(WitnessError::InvalidField {
            field: "degeneracy_policy",
            reason: "invalid ratio threshold".into(),
        });
    }
    Ok(hex::encode(h.finalize()))
}

/// Reconstructed by the engine from the shadow transaction and trusted verifier.
/// No claim fields are accepted from the proposal.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TransitionClaim {
    pub parent_root: String,
    pub proposed_root: String,
    pub inputs_sha256: String,
    pub runtime_checks_sha256: String,
    pub degeneracy_policy_sha256: String,
    pub kernel: RootKernelPin,
    pub signer_pubkey_hex: String,
}

impl TransitionClaim {
    /// A single transport digest for review of the candidate and all ten raw
    /// evidence objects. Names and lengths are included to disambiguate fields.
    pub fn evidence_digest(&self, evidence: &HardGateEvidence) -> String {
        let mut h = Sha256::new();
        h.update(b"HANZO_ZEN8_ADMISSION_V1");
        let mut append = |bytes: &[u8]| {
            h.update((bytes.len() as u64).to_be_bytes());
            h.update(bytes);
        };
        for value in [
            &self.parent_root,
            &self.proposed_root,
            &self.inputs_sha256,
            &self.runtime_checks_sha256,
            &self.degeneracy_policy_sha256,
            &self.kernel.lean_version,
            &self.kernel.z3_version,
            &self.kernel.verifier_policy_version,
            &self.signer_pubkey_hex,
        ] {
            append(value.as_bytes());
        }
        for (gate, bytes) in evidence.entries() {
            append(gate.as_bytes());
            append(bytes);
        }
        hex::encode(h.finalize())
    }

    fn review(
        &self,
        evidence: &HardGateEvidence,
        reviewer: &impl GateReviewer,
        graph: &KnowledgeGraph,
        admitted: &[String],
    ) -> Result<String, WitnessError> {
        let checked = evidence.try_map(|name, bytes| {
            if bytes.is_empty() {
                return Err(WitnessError::GateRejected {
                    gate: name,
                    reason: "missing proof evidence".into(),
                });
            }
            reviewer.check(self, name, bytes)
        })?;
        if !checked.all_ten_pass() {
            let failed = checked.entries().into_iter().find(|(_, passed)| !**passed);
            return Err(WitnessError::GateRejected {
                gate: failed.map_or("hard_gates", |(name, _)| name),
                reason: "independent evidence check failed".into(),
            });
        }
        for id in admitted {
            let object = graph
                .get_object(id)
                .ok_or_else(|| WitnessError::KnowledgeNotFound(id.clone()))?;
            if object.status == EpistemicStatus::DeductivelyVerified
                && !reviewer.check_deduction(self, object, graph, &evidence.g1_formal_kernel)?
            {
                return Err(WitnessError::GateRejected {
                    gate: "g1_formal_kernel",
                    reason: format!("deductive proof required for {id}"),
                });
            }
        }
        let digest = self.evidence_digest(evidence);
        reviewer.approve(self, &digest)?;
        Ok(digest)
    }
}

/// Trusted service installed by the registry owner. Implementations must check
/// the actual proof or measurement for each named predicate against the claim,
/// and separately authorize the recomputed digest. There is no permissive default.
pub trait GateReviewer {
    fn check(
        &self,
        claim: &TransitionClaim,
        gate: &'static str,
        evidence: &[u8],
    ) -> Result<bool, WitnessError>;

    /// Verify the claimed theorem, its assumptions and dependencies in the
    /// prepared graph using the g1 evidence. A signed label and even a positive
    /// generic gate review cannot substitute for a proof of this object.
    fn check_deduction(
        &self,
        _claim: &TransitionClaim,
        _object: &KnowledgeObject,
        _graph: &KnowledgeGraph,
        _kernel_evidence: &[u8],
    ) -> Result<bool, WitnessError> {
        Ok(false)
    }

    fn approve(&self, claim: &TransitionClaim, evidence_sha256: &str) -> Result<(), WitnessError>;
}

/// A local record of the checked transition. External consumers must independently
/// verify the underlying evidence and authorization.
#[derive(Debug, Serialize)]
pub struct CertifiedCommitReceipt {
    pub runtime: CommitReceipt,
    pub claim: TransitionClaim,
    pub evidence_sha256: String,
}

/// The certified API owns its mutable registry. Runtime-only commits cannot be
/// submitted through this interface. Legacy registries retain their original API.
pub struct CertifiedRegistry<R> {
    registry: EpistemicBitDeltaRegistry,
    verifier: StrictK0Verifier,
    degeneracy_policy_sha256: String,
    reviewer: R,
}

impl<R: GateReviewer> CertifiedRegistry<R> {
    pub fn new(
        backbone_sha256: &str,
        verifier: StrictK0Verifier,
        reviewer: R,
    ) -> Result<Self, WitnessError> {
        let registry = EpistemicBitDeltaRegistry::new(
            ExecutionTrack::AdaptiveZen8,
            backbone_sha256,
            Some(verifier.pinned_pubkey_hex().to_owned()),
        )?;
        Ok(Self {
            registry,
            degeneracy_policy_sha256: degeneracy_policy_digest(&verifier)?,
            verifier,
            reviewer,
        })
    }

    pub fn with_durable_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.registry.set_durable_path(Some(path.into()));
        self
    }

    pub fn state_root_sha256(&self) -> String {
        self.registry.state_root_sha256()
    }

    pub fn knowledge_graph(&self) -> &crate::KnowledgeGraph {
        self.registry.knowledge_graph()
    }

    /// Restoration is limited to snapshots captured internally before a commit.
    pub fn rollback_to(&mut self, snapshot_id: u64) -> Result<RollbackReceipt, WitnessError> {
        self.registry.rollback_branch(snapshot_id)
    }

    pub fn begin_tx(&mut self) -> CertifiedTransaction<'_, R> {
        CertifiedTransaction {
            tx: self.registry.begin_tx(),
            verifier: &self.verifier,
            degeneracy_policy_sha256: &self.degeneracy_policy_sha256,
            reviewer: &self.reviewer,
        }
    }
}

pub struct CertifiedTransaction<'a, R> {
    tx: RegistryTransaction<'a>,
    verifier: &'a StrictK0Verifier,
    degeneracy_policy_sha256: &'a str,
    reviewer: &'a R,
}

impl<R: GateReviewer> CertifiedTransaction<'_, R> {
    pub fn stage_knowledge(
        &mut self,
        object: KnowledgeObject,
        sample: DegeneracyCheckInput<'_>,
    ) -> &mut Self {
        self.tx.stage_knowledge(
            object,
            sample.matrix.to_vec(),
            sample.rows,
            sample.cols,
            sample.format,
            sample.bf16_reference.map(<[f32]>::to_vec),
        );
        self
    }

    pub fn stage_overlay(&mut self, overlay: EpistemicOverlay) -> &mut Self {
        self.tx.stage_overlay(overlay);
        self
    }

    /// Evidence is requested for the actual transition after preparation. The
    /// supplier cannot replace the verifier or reviewer. All checks precede the
    /// existing persistence and swap code, even for overlay-only transactions.
    pub fn commit(
        self,
        runtime: &TypedTenGateCertificate,
        supply: impl FnOnce(&TransitionClaim) -> Result<HardGateEvidence, WitnessError>,
    ) -> Result<CertifiedCommitReceipt, WitnessError> {
        let Self {
            tx,
            verifier,
            degeneracy_policy_sha256,
            reviewer,
        } = self;
        let inputs_sha256 = tx.inputs_sha256()?;
        let (runtime, (claim, evidence_sha256)) =
            tx.commit_checked(verifier, runtime, |parent, proposed, graph, admitted| {
                let claim = TransitionClaim {
                    parent_root: parent.into(),
                    proposed_root: proposed.into(),
                    inputs_sha256,
                    runtime_checks_sha256: runtime.digest_sha256(),
                    degeneracy_policy_sha256: degeneracy_policy_sha256.into(),
                    kernel: verifier.root_kernel_pin().clone(),
                    signer_pubkey_hex: verifier.pinned_pubkey_hex().to_owned(),
                };
                let evidence = supply(&claim)?;
                let digest = claim.review(&evidence, reviewer, graph, admitted)?;
                Ok((claim, digest))
            })?;
        Ok(CertifiedCommitReceipt {
            runtime,
            claim,
            evidence_sha256,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_1024_gate_vectors_follow_the_lean_product() {
        for mask in 0u16..1024 {
            let mut fields = serde_json::Map::new();
            for (index, name) in HARD_GATE_NAMES.iter().enumerate() {
                fields.insert(name.to_string(), (mask & (1 << index) != 0).into());
            }
            let record: HardGateRecord = serde_json::from_value(fields.into()).unwrap();
            assert_eq!(record.all_ten_pass(), mask == 1023);
        }
        let mut fields = serde_json::Map::new();
        for name in HARD_GATE_NAMES {
            fields.insert(name.to_string(), true.into());
        }
        fields.insert("extra".into(), true.into());
        assert!(serde_json::from_value::<HardGateRecord>(fields.clone().into()).is_err());
        fields.remove("extra");
        for name in HARD_GATE_NAMES {
            let mut incomplete = fields.clone();
            incomplete.remove(name);
            assert!(serde_json::from_value::<HardGateRecord>(incomplete.into()).is_err());
        }
    }

    #[test]
    fn five_horn_results_separate_uniqueness_and_obstruction() {
        use HornOutcome::*;
        for unique in [false, true] {
            for obstruction in [false, true] {
                assert_eq!(
                    HornOutcome::classify(0, unique, obstruction),
                    if obstruction {
                        ProvenObstruction
                    } else {
                        Unresolved
                    }
                );
                assert_eq!(
                    HornOutcome::classify(1, unique, obstruction),
                    if unique {
                        UniqueFillerProven
                    } else {
                        VerifiedFiller
                    }
                );
                for n in [2, 3, usize::MAX] {
                    assert_eq!(
                        HornOutcome::classify(n, unique, obstruction),
                        MultipleFillers
                    );
                }
            }
        }
        assert!(UniqueFillerProven.permits_direct_commit());
        for other in [
            VerifiedFiller,
            MultipleFillers,
            ProvenObstruction,
            Unresolved,
        ] {
            assert!(!other.permits_direct_commit());
        }
    }
}
