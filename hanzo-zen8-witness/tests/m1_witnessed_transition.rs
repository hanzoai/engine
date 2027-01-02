// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Zen 8 M1 End-to-End Integration Test:
//! Complete, reproducible witnessed knowledge transition on the `hanzo-zen8-witness` Rust runtime:
//! 1. Real invertible exact fiber reconstruction `decode(E(x), w) == x` bit-for-bit, with
//!    fail-closed rejection of perturbed `E(x)` and cross-instance swaps `(E(x_2), w_1)`, plus
//!    strict separation from certified approximate `QuantizedBoundWitness` and hardened
//!    `DecodePolicy::StrictVerified` container decoding.
//! 2. Typed Knowledge Object `k = (phi, Gamma, w, pi, I, v, sigma)` signed with real FIPS 204
//!    ML-DSA-65, paired with `TypedTenGateCertificate`, and verified via independent
//!    `StrictK0Verifier`.
//! 3. Fail-closed admission rejection when ANY 1 of the 10 mandatory gates is false, when `Lean`
//!    version mismatches `RootKernelPin`, or when `sigma` is tampered.
//! 4. Atomic two-phase transactional commit (`R_t -> R_{t+1}`) with durable file write + rename +
//!    fsync, deterministic `state_root_sha256` advancement, non-dogmatic contradiction retraction
//!    preserving full provenance while transitively retracting dependent beliefs, and atomic
//!    `rollback_to(snapshot_id)` recovering exact `R_t` `state_root_sha256`.

use tempfile::tempdir;
use zen8_witness::{
    decode_exact_with_witness, decode_quantized_with_bound, encode_exact_with_witness,
    mldsa65_verifying_key_hex_from_seed, ApproximationGuarantee, Assumptions,
    BackTranslationProvenance, BitDeltaSlice, ContradictionWitness, DecodePolicy,
    DegeneracyCheckInput, DegeneracyGate, EpistemicBitDeltaRegistry, EpistemicOverlay,
    EpistemicPersona, EpistemicStatus, ExecutionTrack, GateCertificate, K0Verifier,
    KnowledgeObject, LogicalInstitution, OffShellResidualWitness, Proposition, ProvenanceReceipt,
    QuantizationFormat, QuantizedBoundWitness, RootKernelPin, StrictK0Verifier, SubstrateVersion,
    TypedTenGateCertificate, WitnessError, WitnessPayload, WitnessedPleBankHeader,
};

const BACKBONE_SHA: &str = "e1e2e3e4e5e6e7e8e9eaebecedeeeff0f1f2f3f4f5f6f7f8f9fafbfcfdfeff00";
const PARENT_COMMIT_SHA: &str = "b71ae5b913f83e4b3de44962b84a823aed6293a3000000000000000000000000";

fn healthy_ptq_matrix(rows: usize, cols: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let angle = std::f64::consts::PI * ((r as f64) + 0.5) * ((c as f64) + 0.5)
                / (cols.max(rows) as f64);
            out.push((angle.cos() * 0.80 + (angle * 1.3 + (r as f64) * 0.27).sin() * 0.20) as f32);
        }
    }
    out
}

fn build_all_ten_gates(evidence_sha: &str) -> TypedTenGateCertificate {
    TypedTenGateCertificate {
        g1_root_kernel_pin: GateCertificate::passed(
            evidence_sha,
            "Lean 4.14.0 + Z3 5.5.0 + zen8-k0-policy/1.0.0 pinned",
        ),
        g2_witness_reconstruction: GateCertificate::passed(
            evidence_sha,
            "ExactFiberWitness decode(E(x), w) == x bit-exact verified",
        ),
        g3_mldsa65_authenticity: GateCertificate::passed(
            evidence_sha,
            "FIPS 204 ML-DSA-65 signature verified against pinned key",
        ),
        g4_track_isolation: GateCertificate::passed(
            evidence_sha,
            "HIP-0311 adaptive_zen8 track enforced with 0 B GPU VRAM",
        ),
        g5_degeneracy_gate: GateCertificate::passed(
            evidence_sha,
            "Cl(4,1) Witt null cone, sedenion degeneracy, and spectral rank passed",
        ),
        g6_provenance_lineage: GateCertificate::passed(
            evidence_sha,
            "Append-only provenance receipt bound to parent commit digest",
        ),
        g7_epistemic_consistency: GateCertificate::passed(
            evidence_sha,
            "All dependencies active and contradiction-free",
        ),
        g8_shared_backbone_invariance: GateCertificate::passed(
            evidence_sha,
            "Frozen shared MoE backbone L16..=39 verified (0 GiB duplicate RAM)",
        ),
        g9_refinement_soundness: GateCertificate::passed(
            evidence_sha,
            "K_0 verifier refinement soundness preserved",
        ),
        g10_atomic_rollback_readiness: GateCertificate::passed(
            evidence_sha,
            "Pre-commit state_root_sha256 snapshot ready for atomic rollback",
        ),
    }
}

fn build_signed_overlay(
    persona: EpistemicPersona,
    layer: usize,
    seed: &[u8; 32],
) -> EpistemicOverlay {
    let delta: Vec<f32> = (0..4 * 16)
        .map(|i| {
            let sign = if i % 3 == 0 { -1.0 } else { 1.0 };
            sign * (0.30 + (i % 5) as f32 * 0.04)
        })
        .collect();
    let slice = BitDeltaSlice::encode_from_f32(
        layer,
        format!("layers.{layer}.mlp.shared_expert.down_proj"),
        &delta,
        4,
        16,
        1.0,
    )
    .unwrap();
    let payload = format!("m1-plebank-{}-L{layer}", persona.as_str()).into_bytes();
    let witness = OffShellResidualWitness::measure(&delta, "BitDelta-1bit", &payload).unwrap();
    let mut header =
        WitnessedPleBankHeader::new(SubstrateVersion::Zen8AdaptiveV2, BACKBONE_SHA, witness)
            .unwrap();
    header.sign_mldsa65(seed).unwrap();
    let digest = header.header_sha256.clone();

    EpistemicOverlay {
        overlay_id: format!("m1-overlay-{}", persona.as_str()),
        persona,
        plebank_header: header,
        bitdelta_slices: vec![slice],
        provenance: BackTranslationProvenance {
            overlay_id: format!("m1-overlay-{}", persona.as_str()),
            persona,
            source_substrate: SubstrateVersion::Zen7Ple2V1,
            target_substrate: SubstrateVersion::Zen8AdaptiveV2,
            source_digest_sha256: digest.clone(),
            forward_digest_sha256: digest.clone(),
            back_translated_digest_sha256: digest,
            round_trip_l2_error: 0.0,
            sequence_number: 0,
            parent_snapshot_id: None,
        },
    }
}

fn build_knowledge(
    claim_id: &str,
    payload: &[u8],
    deps: Vec<String>,
    seed: &[u8; 32],
    nonce: &str,
) -> KnowledgeObject {
    let (projection, witness) = encode_exact_with_witness(payload);
    let payload_sha = witness.payload_sha256.clone();
    let mut obj = KnowledgeObject::new(
        Proposition {
            claim_id: claim_id.into(),
            statement: format!("Zen 8 M1 verified proposition `{claim_id}`"),
            formal_expr: format!("Satori.CertifiedEvolution.{claim_id}"),
            payload_sha256: payload_sha,
        },
        Assumptions {
            premises: vec![
                "ZIP-0905:ExactFiberRetraction".into(),
                "HIP-1518:StrictK0Admission".into(),
            ],
            dependency_object_ids: deps,
            dependency_digests: vec![BACKBONE_SHA.into()],
        },
        WitnessPayload::ExactFiber {
            projection,
            witness,
        },
        ProvenanceReceipt {
            author_id: "zen8-m1-runtime".into(),
            source_uri: "git@git.hanzo.zt:hanzoai/engine.git".into(),
            parent_commit_digests: vec![PARENT_COMMIT_SHA.into()],
            created_epoch_s: 1_798_850_000,
            nonce_hex: nonce.into(),
        },
        LogicalInstitution {
            institution_id: "zen8.lean414.z355.cl41".into(),
            signature_system: "CIC-Lean4.14.0+Z3-5.5.0".into(),
        },
        RootKernelPin::canonical(),
        EpistemicStatus::DeductivelyVerified,
    )
    .unwrap();
    obj.sign_mldsa65(seed).unwrap();
    obj
}

#[test]
fn m1_end_to_end_witnessed_knowledge_transition_and_atomic_rollback() {
    let signer_seed = [0xA7u8; 32];
    let pinned_pubkey = mldsa65_verifying_key_hex_from_seed(&signer_seed);

    // =========================================================================
    // PHASE 1: Exact Fiber Reconstruction + Approximation Separation + Hardened Container Decode
    // =========================================================================
    let payload_primary = b"zen8-m1-structured-memory::theorem_retraction(E(x), w) == x";
    let (proj_1, wit_1) = encode_exact_with_witness(payload_primary);
    assert_eq!(wit_1.fiber_bits_lb, (payload_primary.len() as u64) * 4);
    assert!(wit_1.witness_bits >= wit_1.fiber_bits_lb);

    // Bit-exact reconstruction decode(E(x), w) == x.
    let reconstructed = decode_exact_with_witness(&proj_1, &wit_1).unwrap();
    assert_eq!(reconstructed.as_slice(), payload_primary);

    // Perturbing E(x) fails closed (both raw bit-flip and forged projection_sha256).
    let mut perturbed_proj = proj_1.clone();
    perturbed_proj.projected_high_nibbles[0] ^= 0x10;
    assert!(matches!(
        decode_exact_with_witness(&perturbed_proj, &wit_1),
        Err(WitnessError::IntegrityMismatch {
            field: "projection_sha256",
            ..
        })
    ));
    perturbed_proj.projection_sha256 = perturbed_proj.compute_projection_sha256();
    assert!(matches!(
        decode_exact_with_witness(&perturbed_proj, &wit_1),
        Err(WitnessError::IntegrityMismatch {
            field: "exact_fiber.coupled_projection_sha256",
            ..
        })
    ));

    // Cross-instance swap (E(x_2), w_1) with same length & distinct projection fails closed.
    let payload_other = b"ZEN8-M1-DIFFERENT-MEMORY::INDEPENDENT_INSTANCE_RECORD_BETA!";
    assert_eq!(payload_other.len(), payload_primary.len());
    let (proj_2, _wit_2) = encode_exact_with_witness(payload_other);
    assert_ne!(proj_2.projection_sha256, proj_1.projection_sha256);
    assert!(matches!(
        decode_exact_with_witness(&proj_2, &wit_1),
        Err(WitnessError::IntegrityMismatch {
            field: "exact_fiber.coupled_projection_sha256",
            ..
        })
    ));

    // Cross-instance swap with mismatched length also fails closed.
    let (proj_short, _wit_short) = encode_exact_with_witness(b"short-instance");
    assert!(matches!(
        decode_exact_with_witness(&proj_short, &wit_1),
        Err(WitnessError::IntegrityMismatch {
            field: "exact_fiber.original_len",
            ..
        })
    ));

    // QuantizedBoundWitness enforces explicit certified approximation bounds and is NEVER exact.
    let orig_weights = [0.75f32, -0.50, 0.25, -0.125, 0.625, -0.875, 0.375, -0.25];
    let quant_weights = [0.74f32, -0.49, 0.24, -0.120, 0.620, -0.865, 0.370, -0.245];
    let q_wit = QuantizedBoundWitness::certify(&orig_weights, &quant_weights, "PTQ1_0", 0.02, 0.05)
        .unwrap();
    assert!(!q_wit.is_exact());
    assert_eq!(
        q_wit.guarantee,
        ApproximationGuarantee::CertifiedApproximateBound
    );
    assert!(q_wit.max_abs_err <= q_wit.certified_linf_bound);
    assert!(q_wit.l2_err <= q_wit.certified_l2_bound);
    assert_eq!(
        decode_quantized_with_bound(&quant_weights, &q_wit).unwrap(),
        quant_weights
    );

    // Hardened WitnessedPleBankHeader::decode_container rejects unsigned containers by default.
    let raw_wit =
        OffShellResidualWitness::measure(&orig_weights, "PTQ1_0", payload_primary).unwrap();
    let unsigned_hdr =
        WitnessedPleBankHeader::new(SubstrateVersion::Zen8AdaptiveV2, BACKBONE_SHA, raw_wit)
            .unwrap();
    let unsigned_container = unsigned_hdr.encode_container(payload_primary).unwrap();
    assert!(matches!(
        WitnessedPleBankHeader::decode_container(
            &unsigned_container,
            ExecutionTrack::AdaptiveZen8,
            Some(&pinned_pubkey),
        ),
        Err(WitnessError::SignatureVerification(_))
    ));
    let (decoded_unsigned, decoded_bytes) = WitnessedPleBankHeader::decode_container_with_policy(
        &unsigned_container,
        ExecutionTrack::AdaptiveZen8,
        None,
        DecodePolicy::AllowUnsignedTestOnly,
    )
    .unwrap();
    assert_eq!(decoded_unsigned.header_sha256, unsigned_hdr.header_sha256);
    assert_eq!(decoded_bytes, payload_primary);

    // =========================================================================
    // PHASE 2 & 3: Typed KnowledgeObject + ML-DSA-65 + 10-Gate Cert + StrictK0Verifier Rejection Checks
    // =========================================================================
    let verifier = StrictK0Verifier::new(
        RootKernelPin::canonical(),
        pinned_pubkey.clone(),
        DegeneracyGate::default(),
    )
    .unwrap();

    let k_root = build_knowledge(
        "m1_exact_fiber_lemma",
        payload_primary,
        vec![],
        &signer_seed,
        "a1b2c3d4",
    );
    let ten_gates = build_all_ten_gates(&k_root.object_id);
    assert!(ten_gates.all_ten_passed());

    let healthy_mat = healthy_ptq_matrix(16, 32);
    let deg_in = DegeneracyCheckInput {
        matrix: &healthy_mat,
        rows: 16,
        cols: 32,
        format: QuantizationFormat::Ptq1_0,
        bf16_reference: Some(&healthy_mat),
    };

    // Valid admission passes all 5 K_0 pillars.
    let k0_report = verifier
        .verify_knowledge_admission(&k_root, &ten_gates, &deg_in)
        .unwrap();
    assert!(k0_report.witness_is_exact);
    assert!(k0_report.degeneracy_verdict.passed);
    assert_eq!(k0_report.kernel_pin, RootKernelPin::canonical());

    // Reject if ANY 1 of the 10 mandatory gates is false (exhaustively test all 10 gates!).
    for idx in 0..10 {
        let mut g = ten_gates.clone();
        match idx {
            0 => g.g1_root_kernel_pin.passed = false,
            1 => g.g2_witness_reconstruction.passed = false,
            2 => g.g3_mldsa65_authenticity.passed = false,
            3 => g.g4_track_isolation.passed = false,
            4 => g.g5_degeneracy_gate.passed = false,
            5 => g.g6_provenance_lineage.passed = false,
            6 => g.g7_epistemic_consistency.passed = false,
            7 => g.g8_shared_backbone_invariance.passed = false,
            8 => g.g9_refinement_soundness.passed = false,
            9 => g.g10_atomic_rollback_readiness.passed = false,
            _ => unreachable!(),
        }
        assert!(
            !g.all_ten_passed(),
            "gate index {idx} failure must fail all_ten_passed()"
        );
        assert!(
            matches!(
                verifier.verify_knowledge_admission(&k_root, &g, &deg_in),
                Err(WitnessError::GateRejected { .. })
            ),
            "K_0 must reject when gate index {idx} is false"
        );
    }

    // Reject if Lean version mismatches RootKernelPin (even with valid signature re-signed).
    let mut wrong_lean = k_root.clone();
    wrong_lean.verifier_version.lean_version = "4.12.0".into();
    wrong_lean.object_id = wrong_lean.compute_canonical_digest_sha256().unwrap();
    wrong_lean.sign_mldsa65(&signer_seed).unwrap();
    assert!(matches!(
        verifier.verify_knowledge_admission(&wrong_lean, &ten_gates, &deg_in),
        Err(WitnessError::KernelPinMismatch {
            field: "lean_version",
            ..
        })
    ));

    // Reject if ML-DSA-65 `sigma` is tampered.
    let mut tampered_sigma = k_root.clone();
    {
        let sig = &mut tampered_sigma.sigma.as_mut().unwrap().signature_hex;
        let flip = if sig.ends_with('0') { "f" } else { "0" };
        let last = sig.len() - 1;
        sig.replace_range(last..sig.len(), flip);
    }
    assert!(matches!(
        verifier.verify_knowledge_admission(&tampered_sigma, &ten_gates, &deg_in),
        Err(WitnessError::SignatureVerification(_))
    ));

    // =========================================================================
    // PHASE 4: Atomic Two-Phase Commit (R_t -> R_{t+1}), Contradiction Retraction, & Verified Rollback
    // =========================================================================
    let tmp_dir = tempdir().unwrap();
    let durable_file = tmp_dir.path().join("zen8_m1_registry_state.json");

    let mut registry = EpistemicBitDeltaRegistry::new(
        ExecutionTrack::AdaptiveZen8,
        BACKBONE_SHA,
        Some(pinned_pubkey.clone()),
    )
    .unwrap()
    .with_durable_path(durable_file.clone());

    // Capture baseline safe state R_t.
    let snap_rt = registry.snapshot();
    let root_rt = registry.state_root_sha256();
    assert_eq!(snap_rt.state_root_sha256, root_rt);

    // Failed transaction (tampered sigma) MUST leave R_t bit-identically untouched!
    {
        let mut bad_tx = registry.begin_tx();
        bad_tx.stage_knowledge(
            tampered_sigma.clone(),
            healthy_mat.clone(),
            16,
            32,
            QuantizationFormat::Ptq1_0,
            Some(healthy_mat.clone()),
        );
        bad_tx.stage_overlay(build_signed_overlay(
            EpistemicPersona::Formalist,
            24,
            &signer_seed,
        ));
        let err = bad_tx.commit_with_k0(&verifier, &ten_gates).unwrap_err();
        assert!(matches!(err, WitnessError::SignatureVerification(_)));
    }
    assert_eq!(registry.state_root_sha256(), root_rt);
    assert!(registry.knowledge_graph().is_empty());
    assert!(registry.mounted_personas().is_empty());
    assert!(!durable_file.exists());

    // Atomic commit R_t -> R_{t+1} with root knowledge + dependent belief + epistemic overlay.
    let k_dependent = build_knowledge(
        "m1_dependent_corollary",
        b"corollary derived from m1_exact_fiber_lemma",
        vec![k_root.object_id.clone()],
        &signer_seed,
        "e5f60708",
    );
    let formalist_overlay = build_signed_overlay(EpistemicPersona::Formalist, 24, &signer_seed);

    let commit_receipt = {
        let mut tx = registry.begin_tx();
        tx.stage_knowledge(
            k_root.clone(),
            healthy_mat.clone(),
            16,
            32,
            QuantizationFormat::Ptq1_0,
            Some(healthy_mat.clone()),
        );
        tx.stage_knowledge(
            k_dependent.clone(),
            healthy_mat.clone(),
            16,
            32,
            QuantizationFormat::Ptq1_0,
            Some(healthy_mat.clone()),
        );
        tx.stage_overlay(formalist_overlay);
        tx.commit_with_k0(&verifier, &ten_gates).unwrap()
    };

    assert_eq!(commit_receipt.prev_state_root_sha256, root_rt);
    assert_ne!(commit_receipt.new_state_root_sha256, root_rt);
    assert_eq!(
        registry.state_root_sha256(),
        commit_receipt.new_state_root_sha256
    );
    assert_eq!(commit_receipt.admitted_knowledge_ids.len(), 2);
    assert_eq!(
        commit_receipt.mounted_personas,
        vec![EpistemicPersona::Formalist]
    );
    assert_eq!(commit_receipt.k0_reports.len(), 2);

    // Durable atomic file on disk matches committed state_root_sha256 bit-for-bit.
    let persisted = EpistemicBitDeltaRegistry::load_durable_state(&durable_file).unwrap();
    assert_eq!(
        persisted.state_root_sha256,
        commit_receipt.new_state_root_sha256
    );
    assert_eq!(persisted.knowledge_graph.len(), 2);

    // Retract root belief on newly discovered contradiction: preserves provenance while
    // transitively retracting dependent belief!
    let contradiction = ContradictionWitness::new(
        "m1-contradiction-001",
        "discovered counterexample invalidating m1_exact_fiber_lemma",
        b"counterexample_witness_payload_v1".to_vec(),
    )
    .unwrap();
    let retract_receipt = registry
        .retract_knowledge(&k_root.object_id, contradiction)
        .unwrap();
    assert_eq!(retract_receipt.retracted_object_ids.len(), 2);
    assert!(retract_receipt
        .retracted_object_ids
        .contains(&k_root.object_id));
    assert!(retract_receipt
        .retracted_object_ids
        .contains(&k_dependent.object_id));
    assert_ne!(
        retract_receipt.new_state_root_sha256,
        commit_receipt.new_state_root_sha256
    );

    // Full historical objects and monotonic provenance log remain intact after retraction.
    assert!(registry
        .knowledge_graph()
        .get_object(&k_root.object_id)
        .is_some());
    assert!(registry
        .knowledge_graph()
        .get_object(&k_dependent.object_id)
        .is_some());
    assert_eq!(
        registry.knowledge_graph().status_of(&k_root.object_id),
        Some(EpistemicStatus::Retracted)
    );
    assert_eq!(
        registry.knowledge_graph().status_of(&k_dependent.object_id),
        Some(EpistemicStatus::Retracted)
    );
    assert_eq!(registry.knowledge_graph().provenance_events().len(), 4);

    // Atomic rollback to pre-commit snapshot recovers exact R_t state_root_sha256!
    let rollback_receipt = registry
        .rollback_to(commit_receipt.pre_commit_snapshot_id)
        .unwrap();
    assert!(rollback_receipt.exact_root_verified);
    assert_eq!(rollback_receipt.restored_state_root_sha256, root_rt);
    assert_eq!(registry.state_root_sha256(), root_rt);
    assert!(registry.knowledge_graph().is_empty());
    assert!(registry.mounted_personas().is_empty());

    // Durable on-disk state also reflects the exact rolled-back R_t state_root_sha256!
    let persisted_after_rollback =
        EpistemicBitDeltaRegistry::load_durable_state(&durable_file).unwrap();
    assert_eq!(persisted_after_rollback.state_root_sha256, root_rt);

    println!(
        "M1_RECEIPT root_rt={} root_rt1={} root_retracted={} root_restored={} k0_receipt={} root_obj={} dep_obj={} fiber_bits_lb={} q_linf={:.6} q_l2={:.6}",
        root_rt,
        commit_receipt.new_state_root_sha256,
        retract_receipt.new_state_root_sha256,
        rollback_receipt.restored_state_root_sha256,
        k0_report.admission_receipt_sha256,
        k_root.object_id,
        k_dependent.object_id,
        wit_1.fiber_bits_lb,
        q_wit.max_abs_err,
        q_wit.l2_err
    );
}

#[test]
fn certified_commit_requires_bound_evidence_and_independent_approval_before_writing() {
    use zen8_witness::{
        CertifiedRegistry, DegeneracyGateConfig, GateReviewer, HardGateEvidence, KnowledgeGraph,
        TransitionClaim, HARD_GATE_NAMES,
    };

    // A finite test fixture only. Check every named predicate's candidate and
    // allow the final approval only for the independently reconstructed bundle.
    fn evidence(claim: &TransitionClaim) -> HardGateEvidence {
        let mut fields = serde_json::Map::new();
        for gate in HARD_GATE_NAMES {
            let bytes = format!("{gate}:{}", claim.proposed_root).into_bytes();
            fields.insert(gate.into(), serde_json::json!(bytes));
        }
        serde_json::from_value(fields.into()).unwrap()
    }
    enum Reviewer {
        Reject,
        Current,
        Pinned(String),
    }
    struct MissingProofChecker;
    impl GateReviewer for MissingProofChecker {
        fn check(
            &self,
            _: &TransitionClaim,
            _: &'static str,
            _: &[u8],
        ) -> Result<bool, WitnessError> {
            Ok(true)
        }
        fn approve(&self, _: &TransitionClaim, _: &str) -> Result<(), WitnessError> {
            panic!("a signed deductive label without a proof must be rejected before approval")
        }
    }
    impl GateReviewer for Reviewer {
        fn check(
            &self,
            claim: &TransitionClaim,
            gate: &'static str,
            bytes: &[u8],
        ) -> Result<bool, WitnessError> {
            Ok(bytes == format!("{gate}:{}", claim.proposed_root).as_bytes())
        }

        fn check_deduction(
            &self,
            claim: &TransitionClaim,
            object: &KnowledgeObject,
            graph: &KnowledgeGraph,
            kernel_evidence: &[u8],
        ) -> Result<bool, WitnessError> {
            // The test oracle only recognizes the one fixture proposition.
            Ok(graph.get_object(&object.object_id) == Some(object)
                && object.phi.claim_id == "sample"
                && kernel_evidence == evidence(claim).g1_formal_kernel)
        }

        fn approve(&self, claim: &TransitionClaim, digest: &str) -> Result<(), WitnessError> {
            let approved = match self {
                Self::Reject => false,
                Self::Current => true,
                Self::Pinned(expected) => digest == expected,
            };
            if !approved || digest != claim.evidence_digest(&evidence(claim)) {
                return Err(WitnessError::TransactionFailed("approval refused".into()));
            }
            Ok(())
        }
    }

    let seed = [0x61u8; 32];
    let verifier = StrictK0Verifier::new(
        RootKernelPin::canonical(),
        mldsa65_verifying_key_hex_from_seed(&seed),
        DegeneracyGate::default(),
    )
    .unwrap();
    let dir = tempdir().unwrap();
    let path = dir.path().join("certified.json");
    let mut reg = CertifiedRegistry::new(BACKBONE_SHA, verifier.clone(), Reviewer::Current)
        .unwrap()
        .with_durable_path(&path);
    let mut denied = CertifiedRegistry::new(BACKBONE_SHA, verifier.clone(), Reviewer::Reject)
        .unwrap()
        .with_durable_path(&path);
    let old_root = reg.state_root_sha256();
    let overlay = build_signed_overlay(EpistemicPersona::Coder, 24, &seed);
    let gates = build_all_ten_gates(BACKBONE_SHA);
    let mut tx = denied.begin_tx();
    tx.stage_overlay(overlay.clone());
    assert!(tx.commit(&gates, |c| Ok(evidence(c))).is_err());
    assert_eq!(denied.state_root_sha256(), old_root);
    assert!(!path.exists());

    for name in HARD_GATE_NAMES {
        for empty in [false, true] {
            let mut tx = reg.begin_tx();
            tx.stage_overlay(overlay.clone());
            let result = tx.commit(&gates, |c| {
                let mut body = serde_json::to_value(evidence(c))?;
                body[name] = if empty {
                    serde_json::json!([])
                } else {
                    serde_json::json!([1])
                };
                Ok(serde_json::from_value(body)?)
            });
            assert!(matches!(result, Err(WitnessError::GateRejected { gate, .. }) if gate == name));
            assert_eq!(reg.state_root_sha256(), old_root);
            assert!(!path.exists());
        }
    }

    let mut runtime_fault = gates.clone();
    runtime_fault.g4_track_isolation.passed = false;
    let mut tx = reg.begin_tx();
    tx.stage_overlay(overlay.clone());
    assert!(tx
        .commit(&runtime_fault, |_| panic!("must reject before review"))
        .is_err());
    assert_eq!(reg.state_root_sha256(), old_root);
    assert!(!path.exists());

    let mut tx = reg.begin_tx();
    tx.stage_overlay(overlay.clone());
    let receipt = tx.commit(&gates, |c| Ok(evidence(c))).unwrap();
    assert_eq!(receipt.claim.parent_root, old_root);
    assert_eq!(receipt.claim.proposed_root, reg.state_root_sha256());
    assert_eq!(
        receipt.runtime.new_state_root_sha256,
        reg.state_root_sha256()
    );
    let first = std::fs::read(&path).unwrap();
    let mut tx = reg.begin_tx();
    tx.stage_overlay(overlay.clone());
    assert!(tx.commit(&gates, |_| Ok(evidence(&receipt.claim))).is_err());
    assert_eq!(reg.state_root_sha256(), receipt.claim.proposed_root);
    assert_eq!(std::fs::read(&path).unwrap(), first);
    let mut tx = reg.begin_tx();
    tx.stage_overlay(overlay);
    let later = tx.commit(&gates, |c| Ok(evidence(c))).unwrap();
    reg.rollback_to(receipt.runtime.pre_commit_snapshot_id)
        .unwrap();
    for id in [
        receipt.runtime.pre_commit_snapshot_id,
        later.runtime.pre_commit_snapshot_id,
    ] {
        assert!(reg.rollback_to(id).is_err());
    }
    assert_eq!(reg.state_root_sha256(), old_root);

    // A tensor sample and the runtime certificate are checked but not retained
    // in the graph. Both must affect authorization even with identical roots.
    let obj = build_knowledge("sample", b"tensor", vec![], &seed, "a1b2c3d4");
    let matrix = healthy_ptq_matrix(16, 32);
    let sample = DegeneracyCheckInput {
        matrix: &matrix,
        rows: 16,
        cols: 32,
        format: QuantizationFormat::Ptq1_0,
        bf16_reference: Some(&matrix),
    };
    let mut no_proofs =
        CertifiedRegistry::new(BACKBONE_SHA, verifier.clone(), MissingProofChecker).unwrap();
    let mut tx = no_proofs.begin_tx();
    tx.stage_knowledge(obj.clone(), sample.clone());
    assert!(matches!(
        tx.commit(&gates, |c| Ok(evidence(c))),
        Err(WitnessError::GateRejected {
            gate: "g1_formal_kernel",
            ..
        })
    ));
    assert_eq!(no_proofs.state_root_sha256(), old_root);

    // Every claimed deduction must have its own positive proof check.
    let mut tx = reg.begin_tx();
    tx.stage_knowledge(obj.clone(), sample.clone());
    tx.stage_knowledge(
        build_knowledge("other", b"other", vec![], &seed, "a1b2c3d4"),
        sample.clone(),
    );
    assert!(matches!(
        tx.commit(&gates, |c| Ok(evidence(c))),
        Err(WitnessError::GateRejected {
            gate: "g1_formal_kernel",
            ..
        })
    ));
    assert_eq!(reg.state_root_sha256(), old_root);

    let mut tx = reg.begin_tx();
    tx.stage_knowledge(obj.clone(), sample.clone());
    let approved = tx.commit(&gates, |c| Ok(evidence(c))).unwrap();
    let with_limit = |limit| {
        let config = DegeneracyGateConfig {
            max_relative_quant_drift: limit,
            ..Default::default()
        };
        let changed = StrictK0Verifier::new(
            RootKernelPin::canonical(),
            mldsa65_verifying_key_hex_from_seed(&seed),
            DegeneracyGate::new(config),
        )
        .unwrap();
        CertifiedRegistry::new(
            BACKBONE_SHA,
            changed,
            Reviewer::Pinned(approved.evidence_sha256.clone()),
        )
    };
    for invalid in [f64::NAN, f64::INFINITY, -1.0] {
        assert!(with_limit(invalid).is_err());
    }
    let mut different_policy = with_limit(0.36).unwrap();
    let mut tx = different_policy.begin_tx();
    tx.stage_knowledge(obj.clone(), sample.clone());
    let result = tx.commit(&gates, |c| {
        assert_ne!(
            c.degeneracy_policy_sha256,
            approved.claim.degeneracy_policy_sha256
        );
        assert_eq!(c.proposed_root, approved.claim.proposed_root);
        Ok(evidence(c))
    });
    assert!(matches!(result, Err(WitnessError::TransactionFailed(s)) if s == "approval refused"));
    let mut pinned = CertifiedRegistry::new(
        BACKBONE_SHA,
        verifier,
        Reviewer::Pinned(approved.evidence_sha256),
    )
    .unwrap();
    // The signature still verifies when hex is uppercased, but the reviewed
    // envelope bytes differ. Reusing its old authorization must fail.
    let mut recoded = obj.clone();
    recoded
        .sigma
        .as_mut()
        .unwrap()
        .signature_hex
        .make_ascii_uppercase();
    let mut tx = pinned.begin_tx();
    tx.stage_knowledge(recoded, sample.clone());
    let result = tx.commit(&gates, |c| {
        assert_ne!(c.inputs_sha256, approved.claim.inputs_sha256);
        assert_eq!(c.proposed_root, approved.claim.proposed_root);
        Ok(evidence(c))
    });
    assert!(matches!(result, Err(WitnessError::TransactionFailed(s)) if s == "approval refused"));
    let mut changed_matrix = matrix.clone();
    changed_matrix[0] += 0.0001;
    let changed_sample = DegeneracyCheckInput {
        matrix: &changed_matrix,
        ..sample.clone()
    };
    let changed_runtime = build_all_ten_gates(PARENT_COMMIT_SHA);
    for (input, runtime) in [(changed_sample, &gates), (sample.clone(), &changed_runtime)] {
        let mut tx = pinned.begin_tx();
        tx.stage_knowledge(obj.clone(), input);
        let result = tx.commit(runtime, |c| {
            assert_eq!(c.parent_root, approved.claim.parent_root);
            assert_eq!(c.proposed_root, approved.claim.proposed_root);
            Ok(evidence(c))
        });
        assert!(
            matches!(result, Err(WitnessError::TransactionFailed(s)) if s == "approval refused")
        );
        assert_eq!(pinned.state_root_sha256(), old_root);
    }
    let mut tx = pinned.begin_tx();
    tx.stage_knowledge(obj, sample);
    tx.commit(&gates, |c| Ok(evidence(c))).unwrap();
    assert_eq!(pinned.state_root_sha256(), approved.claim.proposed_root);
}
