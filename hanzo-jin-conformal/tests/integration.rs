// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use jin_conformal::{
    ConformalPoint, ConformalRotor, CrossModalAligner, HornFillOutcome, JinError,
    ModalEdgeConstraint, ModalHorn2, Modality, ModalityFrame, ObstructionKind,
    OffShellModalWitness,
};

fn l2_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

#[test]
fn cross_modal_aligner_exact_decode_and_genuine_e_coupling() {
    let mut aligner = CrossModalAligner::new();

    let v_vision = ConformalRotor::translation([1.2, -0.4, 0.8])
        .unwrap()
        .compose(&ConformalRotor::rotation_axis_angle([0.0, 1.0, 0.0], 0.7).unwrap())
        .compose(&ConformalRotor::dilation(1.25).unwrap());
    let v_audio = ConformalRotor::translation([-0.5, 0.9, -0.3])
        .unwrap()
        .compose(&ConformalRotor::rotation_axis_angle([1.0, 0.0, 0.0], -0.45).unwrap())
        .compose(&ConformalRotor::dilation(0.8).unwrap());
    let v_text = ConformalRotor::translation([0.3, 0.2, -1.1])
        .unwrap()
        .compose(&ConformalRotor::rotation_axis_angle([0.0, 0.0, 1.0], 1.1).unwrap());
    let v_action = ConformalRotor::dilation(1.5).unwrap();

    aligner.register_frame(ModalityFrame::deterministic(Modality::Vision, 16, v_vision).unwrap());
    aligner.register_frame(ModalityFrame::deterministic(Modality::Audio, 12, v_audio).unwrap());
    aligner.register_frame(ModalityFrame::deterministic(Modality::Text, 24, v_text).unwrap());
    aligner.register_frame(ModalityFrame::deterministic(Modality::Action, 8, v_action).unwrap());

    let inputs: [(Modality, Vec<f64>); 4] = [
        (
            Modality::Vision,
            (0..16)
                .map(|i| ((i as f64) * 0.37).sin() * 2.5 + 0.4)
                .collect(),
        ),
        (
            Modality::Audio,
            (0..12)
                .map(|i| ((i as f64) * 0.51).cos() * 1.8 - 0.3)
                .collect(),
        ),
        (
            Modality::Text,
            (0..24)
                .map(|i| ((i as f64) * 0.23 + 0.2).sin() * 3.1)
                .collect(),
        ),
        (
            Modality::Action,
            (0..8).map(|i| (i as f64 - 3.5) * 0.65).collect(),
        ),
    ];

    for (modality, x) in &inputs {
        let code = aligner.encode(*modality, x).unwrap();
        assert!(code.conformal_point.null_residual() < 1e-12);
        assert!(code.witness.zen8_witness.validate().is_ok());

        // Exact witness-assisted reconstruction: D(E(x), W(x)) == x to < 1e-6.
        let decoded = aligner
            .decode(*modality, &code.conformal_point, &code.witness)
            .unwrap();
        let recon_err = l2_diff(x, &decoded);
        assert!(
            recon_err < 1e-6,
            "modality {modality}: reconstruction error {recon_err:.3e} >= 1e-6"
        );

        // Adversarial E(x)-coupling test: replacing E(x) with the zero/origin conformal point
        // MUST degrade reconstruction because W(x) contains zero on-shell projection!
        let zeroed_decode = aligner
            .decode(*modality, &ConformalPoint::origin(), &code.witness)
            .unwrap();
        let zeroed_err = l2_diff(x, &zeroed_decode);
        assert!(
            zeroed_err > 1e-2,
            "modality {modality}: zeroing E(x) must materially degrade decode (err = {zeroed_err:.3e})"
        );
    }

    // Adversarial leakage test: smuggling on-shell components inside OffShellModalWitness must fail.
    let raw_x = &inputs[0].1;
    let leaky_witness = OffShellModalWitness::measure(Modality::Vision, raw_x.clone()).unwrap();
    let code = aligner.encode(Modality::Vision, raw_x).unwrap();
    let err = aligner
        .decode(Modality::Vision, &code.conformal_point, &leaky_witness)
        .unwrap_err();
    assert!(matches!(err, JinError::OnShellLeakage(_)));
}

#[test]
fn modal_horn2_synthesizes_missing_vision_and_detects_honest_obstruction() {
    let r_ab = ConformalRotor::translation([0.5, -0.25, 0.75])
        .unwrap()
        .compose(&ConformalRotor::rotation_axis_angle([0.0, 0.0, 1.0], 0.4).unwrap());
    let r_bc = ConformalRotor::translation([-0.2, 0.6, 0.1])
        .unwrap()
        .compose(&ConformalRotor::dilation(1.2).unwrap());
    let r_ac_coherent = r_bc.compose(&r_ab);

    let p_audio = ConformalPoint::from_euclidean([1.0, -0.5, 0.25]).unwrap();
    let p_text = r_ab.apply_point(&p_audio).unwrap();

    let edge_ab = ModalEdgeConstraint::new(Modality::Audio, Modality::Text, r_ab, 1e-4).unwrap();
    let edge_bc = ModalEdgeConstraint::new(Modality::Text, Modality::Vision, r_bc, 1e-4).unwrap();
    let edge_ac_ok =
        ModalEdgeConstraint::new(Modality::Audio, Modality::Vision, r_ac_coherent, 1e-4).unwrap();

    // 1. Coherent missing-vertex horn synthesizes Vision embedding cleanly.
    let horn =
        ModalHorn2::missing_vertex(edge_ab, edge_bc, p_audio, p_text, Some(edge_ac_ok)).unwrap();
    let outcome = horn.fill().unwrap();
    match outcome {
        HornFillOutcome::Filled(filler) => {
            let expected_vision = r_bc.apply_point(&p_text).unwrap();
            assert!(filler.point_c.euclidean_distance(&expected_vision) < 1e-9);
            assert!(filler.cocycle_holonomy_defect < 1e-9);
            assert!(filler.closing_ac_residual < 1e-9);
        }
        HornFillOutcome::Obstructed(obs) => panic!("expected coherent filler, got {obs:?}"),
    }

    // 2. Incompatible A->C transport violates cocycle holonomy -> honest obstruction!
    let r_ac_broken = ConformalRotor::translation([4.0, -3.0, 2.0]).unwrap();
    let edge_ac_bad =
        ModalEdgeConstraint::new(Modality::Audio, Modality::Vision, r_ac_broken, 1e-2).unwrap();
    let obstructed_horn =
        ModalHorn2::missing_vertex(edge_ab, edge_bc, p_audio, p_text, Some(edge_ac_bad)).unwrap();
    match obstructed_horn.fill().unwrap() {
        HornFillOutcome::Obstructed(obs) => {
            assert_eq!(obs.kind, ObstructionKind::CocycleHolonomyObstruction);
            assert_eq!(obs.offending_edge, (Modality::Audio, Modality::Vision));
            assert!(obs.measured_defect > obs.tolerance);
        }
        HornFillOutcome::Filled(f) => panic!("must not hallucinate filler: {f:?}"),
    }

    // 3. Missing-face horn with all 3 points present: compatible vs triangle-violating.
    let p_vision_ok = r_bc.apply_point(&p_text).unwrap();
    let face_horn_ok =
        ModalHorn2::missing_face(edge_ab, edge_bc, p_audio, p_text, p_vision_ok, None, 1e-3)
            .unwrap();
    assert!(face_horn_ok.fill().unwrap().is_filled());

    // Perturb p_vision far outside the closing face bound while keeping edge_bc wide ->
    // closing face A->C triangle bound is honestly obstructed!
    let edge_bc_wide =
        ModalEdgeConstraint::new(Modality::Text, Modality::Vision, r_bc, 5.0).unwrap();
    let p_vision_shifted = ConformalPoint::from_euclidean([
        p_vision_ok.to_euclidean()[0] + 2.5,
        p_vision_ok.to_euclidean()[1],
        p_vision_ok.to_euclidean()[2],
    ])
    .unwrap();
    let face_horn_bad = ModalHorn2::missing_face(
        edge_ab,
        edge_bc_wide,
        p_audio,
        p_text,
        p_vision_shifted,
        None,
        0.5,
    )
    .unwrap();
    match face_horn_bad.fill().unwrap() {
        HornFillOutcome::Obstructed(obs) => {
            assert_eq!(obs.kind, ObstructionKind::TriangleBoundViolation);
            assert!(obs.measured_defect > obs.tolerance);
        }
        HornFillOutcome::Filled(f) => panic!("must obstruct triangle-violating face: {f:?}"),
    }

    // 4. Horn edge A->B violation itself must fail honestly with HornEdgeViolation.
    let p_text_corrupted = ConformalPoint::from_euclidean([9.0, -4.0, 2.0]).unwrap();
    let bad_edge_horn =
        ModalHorn2::missing_vertex(edge_ab, edge_bc, p_audio, p_text_corrupted, None).unwrap();
    match bad_edge_horn.fill().unwrap() {
        HornFillOutcome::Obstructed(obs) => {
            assert_eq!(obs.kind, ObstructionKind::HornEdgeViolation);
            assert_eq!(obs.offending_edge, (Modality::Audio, Modality::Text));
        }
        HornFillOutcome::Filled(f) => panic!("must obstruct broken horn edge: {f:?}"),
    }
}

#[test]
fn cl41_conformal_distance_and_grade_energies_consistency() {
    let p = ConformalPoint::from_euclidean([1.25, -0.75, 2.5]).unwrap();
    let q = ConformalPoint::from_euclidean([-0.5, 1.5, -1.0]).unwrap();
    let d = p.euclidean_distance(&q);
    assert!((p.conformal_distance_sq(&q) - d * d).abs() < 1e-12);
    let energies = p.as_multivector().to_grade_energies();
    assert!(energies.validate().is_ok());
    // ConformalPoint is purely grade-1.
    assert!(energies.grades[1] > 0.0);
    assert_eq!(energies.grades[0], 0.0);
    assert_eq!(energies.grades[2], 0.0);
}
