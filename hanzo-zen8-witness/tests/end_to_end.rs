// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end integration tests for `zen8_witness` covering `ZIP-0903..0909` mathematical
//! primitives and `HIP-0311` / `HIP-1518` / `HIP-1519` pure-Rust engine invariants.

use std::io::Write;
use tempfile::NamedTempFile;
use zen8_witness::{
    decode_v2, encode_v1, migrate_plebank_v1_to_v2, BackTranslationProvenance, BitDeltaSlice,
    DegeneracyGate, DegeneracyReason, EpistemicBitDeltaRegistry, EpistemicOverlay,
    EpistemicPersona, ExecutionTrack, MappedWitnessedPleBank, QuantizationFormat,
    SemanticBankEntry, SemanticPayload, SubstrateVersion, WitnessError,
    SHARED_MOE_EXPERT_END_LAYER, SHARED_MOE_EXPERT_START_LAYER,
};

const CANONICAL_BACKBONE_SHA: &str =
    "c0ffee0123456789abcdef0123456789abcdef0123456789abcdef0123456789";

#[test]
fn full_zen7_to_zen8_witnessed_mmap_and_epistemic_bitdelta_lifecycle() {
    let seed_v1 = [0x31u8; 32];
    let seed_v2 = [0x82u8; 32];

    // 1. Construct a Zen 7 Layer-2 PLE semantic payload and encode to zen7-ple2-v1 (E_v1).
    let semantic_x = SemanticPayload {
        entries: vec![
            SemanticBankEntry {
                token_ngram_id: 100_001,
                key: "zip0904.conformal.csg".into(),
                residual: (0..32)
                    .map(|i| ((i as f32) * 0.29).cos() * 0.75 + ((i as f32) * 0.11).sin() * 0.15)
                    .collect(),
                scale: 1.0,
            },
            SemanticBankEntry {
                token_ngram_id: 100_002,
                key: "zip0905.cayley_dickson.witness".into(),
                residual: (0..32)
                    .map(|i| ((i as f32) * 0.53).sin() * 0.65 - ((i as f32) * 0.19).cos() * 0.20)
                    .collect(),
                scale: 0.5,
            },
        ],
    };

    let v1 = encode_v1(&semantic_x, CANONICAL_BACKBONE_SHA, Some(&seed_v1)).unwrap();
    let v1_pubkey = v1
        .header
        .signature
        .as_ref()
        .unwrap()
        .signer_pubkey_hex
        .clone();

    // 2. Natural-transformation migration zen7-ple2-v1 -> zen8-adaptive-v2 (ZIP-0909).
    let v2 = migrate_plebank_v1_to_v2(
        &v1,
        ExecutionTrack::AdaptiveZen8,
        Some(&v1_pubkey),
        Some(&seed_v2),
    )
    .unwrap();
    assert_eq!(
        v2.header.substrate_version,
        SubstrateVersion::Zen8AdaptiveV2
    );
    assert_eq!(v2.header.vram_footprint_bytes, 0);
    assert!(v2.migration.lossless_bit_exact);

    let v2_pubkey = v2
        .header
        .signature
        .as_ref()
        .unwrap()
        .signer_pubkey_hex
        .clone();

    // Verify D_v2(eta(E_v1(x))) == x bit-for-bit.
    let recovered = decode_v2(&v2, ExecutionTrack::AdaptiveZen8, Some(&v2_pubkey)).unwrap();
    assert!(recovered.bit_eq(&semantic_x));

    // 3. Persist witnessed .plebank container and map host-side via NVMe-mmap (0 B GPU VRAM).
    let container_bytes = v2.header.encode_container(&v2.payload_bytes).unwrap();
    let mut plebank_file = NamedTempFile::new().unwrap();
    plebank_file.write_all(&container_bytes).unwrap();
    plebank_file.flush().unwrap();

    // Strict HIP-0311 separation: WeightOnly fails closed before touching adaptive state.
    assert!(matches!(
        MappedWitnessedPleBank::open(
            plebank_file.path(),
            ExecutionTrack::WeightOnly,
            Some(&v2_pubkey)
        ),
        Err(WitnessError::TrackViolation {
            track: ExecutionTrack::WeightOnly,
            ..
        })
    ));

    let mapped = MappedWitnessedPleBank::open(
        plebank_file.path(),
        ExecutionTrack::AdaptiveZen8,
        Some(&v2_pubkey),
    )
    .unwrap();
    assert_eq!(mapped.vram_bytes(), 0);
    assert_eq!(mapped.payload_slice(), v2.payload_bytes.as_slice());

    // 4. Pre-eval DegeneracyGate catches collapsed PTQ1_0 and passes healthy weights in < 10 ms.
    let gate = DegeneracyGate::default();
    let healthy_weights: Vec<f32> = (0..16 * 32)
        .map(|i| {
            let r = (i / 32) as f64;
            let c = (i % 32) as f64;
            ((std::f64::consts::PI * (r + 0.5) * (c + 0.5) / 32.0).cos() * 0.8
                + (r * 0.37 + c * 0.19).sin() * 0.2) as f32
        })
        .collect();
    let healthy_verdict = gate.analyze_matrix_slice(
        &healthy_weights,
        16,
        32,
        QuantizationFormat::Ptq1_0,
        Some(&healthy_weights),
    );
    assert!(healthy_verdict.passed);

    let dead_ptq = vec![0.0f32; 16 * 32];
    let dead_verdict = gate.analyze_matrix_slice(
        &dead_ptq,
        16,
        32,
        QuantizationFormat::Ptq1_0,
        Some(&healthy_weights),
    );
    assert!(!dead_verdict.passed);
    assert!(dead_verdict
        .reasons
        .iter()
        .any(|r| matches!(r, DegeneracyReason::AllZeroTensor)));

    // 5. Hot-mount EpistemicBitDelta overlays over frozen shared MoE layers L16..=39.
    let mut registry = EpistemicBitDeltaRegistry::new(
        ExecutionTrack::AdaptiveZen8,
        CANONICAL_BACKBONE_SHA,
        Some(v2_pubkey.clone()),
    )
    .unwrap();

    let snap0 = registry.snapshot();
    for (idx, persona) in EpistemicPersona::all().into_iter().enumerate() {
        let layer = SHARED_MOE_EXPERT_START_LAYER + idx * 6;
        assert!(layer <= SHARED_MOE_EXPERT_END_LAYER);
        let delta: Vec<f32> = (0..4 * 16)
            .map(|k| if (k + idx) % 3 == 0 { -0.35 } else { 0.35 })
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
        let overlay = EpistemicOverlay {
            overlay_id: format!("zen8-epistemic-{}", persona.as_str()),
            persona,
            plebank_header: mapped.header().clone(),
            bitdelta_slices: vec![slice],
            provenance: BackTranslationProvenance {
                overlay_id: format!("zen8-epistemic-{}", persona.as_str()),
                persona,
                source_substrate: SubstrateVersion::Zen7Ple2V1,
                target_substrate: SubstrateVersion::Zen8AdaptiveV2,
                source_digest_sha256: v1.header.witness.payload_sha256.clone(),
                forward_digest_sha256: v2.header.witness.payload_sha256.clone(),
                back_translated_digest_sha256: v1.header.witness.payload_sha256.clone(),
                round_trip_l2_error: 0.0,
                sequence_number: 0,
                parent_snapshot_id: Some(snap0.snapshot_id),
            },
        };
        registry.mount(overlay).unwrap();
    }

    assert_eq!(registry.mounted_personas().len(), 4);
    assert_eq!(registry.duplicate_expert_ram_bytes(), 0);
    assert_eq!(registry.plebank_vram_bytes(), 0);

    registry.switch_persona(EpistemicPersona::Cyber).unwrap();
    let x = [1.0f32; 16];
    let y_base = [0.0f32; 4];
    let y_cyber = registry
        .apply_active_layer_residual(28, "layers.28.mlp.shared_expert.down_proj", &x, &y_base)
        .unwrap();
    assert_eq!(y_cyber.len(), 4);
    assert_ne!(y_cyber, y_base);

    // Roll back to pre-mount snapshot restores bit-exact empty state.
    registry.rollback(&snap0).unwrap();
    assert!(registry.mounted_personas().is_empty());
    assert_eq!(registry.active_persona(), None);
}
