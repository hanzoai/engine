// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use sekai_world::{
    BaseWorldRules, BlindSpotScanConfig, BlindSpotScanner, CsgNode, EpistemicLens, SekaiAgent,
    SekaiError, SekaiWorld, WorldEntityState, WorldPhysicsConfig, WorldTickState, WorldTransform,
};

#[test]
fn csg_conformal_balls_demorgan_duality_and_blind_spot_bridging() {
    // Two separate covered chambers leaving an uncovered blind-spot gap around the origin.
    let left_chamber = CsgNode::ball([-2.2, 0.0, 0.0], 1.4).unwrap();
    let right_chamber = CsgNode::ball([2.2, 0.0, 0.0], 1.4).unwrap();
    let scene = CsgNode::union(left_chamber.clone(), right_chamber.clone());

    // Verify exact De Morgan duality (0.0 error) on composite scenes including Diff & Complement.
    let carved = CsgNode::diff(scene.clone(), CsgNode::ball([2.2, 0.0, 0.0], 0.4).unwrap());
    let dm_lhs = CsgNode::complement(CsgNode::union(carved.clone(), right_chamber.clone()));
    let dm_rhs = CsgNode::intersect(
        CsgNode::complement(carved.clone()),
        CsgNode::complement(right_chamber.clone()),
    );
    for x in [-2.5, -1.0, 0.0, 1.5, 2.2, 3.0] {
        let p = [x, 0.25, -0.15];
        assert_eq!(dm_lhs.sdf(p) - dm_rhs.sdf(p), 0.0);
    }

    // Verify conformal versor transform preserves exact containment and scaled SDF.
    let xf = WorldTransform::from_translation([0.5, -1.0, 2.0])
        .unwrap()
        .compose(&WorldTransform::from_axis_angle([0.0, 0.0, 1.0], 0.6).unwrap())
        .compose(&WorldTransform::from_scale(1.5).unwrap());
    let scene_xf = scene.transform(&xf);
    for p in [[-2.2, 0.0, 0.0], [0.0, 0.0, 0.0], [2.2, 0.0, 0.0]] {
        let tp = xf.apply_point(p);
        assert!((scene_xf.sdf(tp) - 1.5 * scene.sdf(p)).abs() < 1e-11);
        assert_eq!(scene.contains(p), scene_xf.contains(tp));
    }

    // Scan the corridor between chambers: must detect uncovered blind spots and synthesize
    // conformal bridge balls closing the region completely.
    let scan_cfg = BlindSpotScanConfig {
        bounds_min: [-1.5, -0.5, -0.5],
        bounds_max: [1.5, 0.5, 0.5],
        resolution: [9, 5, 5],
        clearance_threshold: 0.0,
        min_bridge_radius: 0.6,
        max_bridge_radius: 1.5,
        bridge_margin: 0.35,
        max_bridges: 16,
    };
    let scanner = BlindSpotScanner::new(scan_cfg).unwrap();
    let report = scanner.scan_and_bridge(&scene).unwrap();
    assert!(report.uncovered_before > 0);
    assert_eq!(report.uncovered_after, 0);
    assert!(!report.bridge_balls.is_empty());
    assert!(report.patched_scene.contains([0.0, 0.0, 0.0]));
}

#[test]
fn off_shell_physics_witness_enables_exact_reversible_replay_and_detects_tampering() {
    let chamber = CsgNode::ball([0.0, 0.0, 0.0], 1.5).unwrap();
    let scan_cfg = BlindSpotScanConfig {
        bounds_min: [-1.0, -1.0, -1.0],
        bounds_max: [1.0, 1.0, 1.0],
        resolution: [5, 5, 5],
        clearance_threshold: 0.0,
        min_bridge_radius: 0.4,
        max_bridge_radius: 1.5,
        bridge_margin: 0.2,
        max_bridges: 4,
    };
    let physics_cfg = WorldPhysicsConfig {
        dt: 0.25,
        linear_damping: 0.1,
        speed_cap: 3.0,
        boundary_restitution: 0.4,
        energy_dissipation_rate: 0.05,
        boundary_collision_loss: 2.0,
    };
    // Entity starts at high speed (triggers speed cap) and hits boundary (inelastic collision).
    let initial = WorldTickState {
        tick: 0,
        entities: vec![WorldEntityState {
            id: "probe-alpha".into(),
            position: [1.1, 0.0, 0.0],
            velocity: [6.0, 0.4, 0.0],
            energy: 5.0,
        }],
    };
    let mut world = SekaiWorld::new(
        chamber,
        scan_cfg,
        physics_cfg,
        initial.clone(),
        BaseWorldRules::default(),
    )
    .unwrap();

    let mut ground_truth = vec![initial];
    for _ in 0..4 {
        world.step().unwrap();
        ground_truth.push(world.state.clone());
    }

    // Naive inverse step WITHOUT off-shell witness cannot recover pre-step state after
    // speed clamping + inelastic collision!
    let naive_prev =
        sekai_world::witness::nominal_inverse_step(&ground_truth[1], &physics_cfg).unwrap();
    let naive_err = naive_prev.l2_distance(&ground_truth[0]).unwrap();
    assert!(
        naive_err > 1.0,
        "non-conservative step must defeat naive inverse (err = {naive_err:.3e})"
    );

    // Witnessed backward replay recovers EVERY tick exactly to < 1e-12!
    let replayed = world
        .replay_log
        .replay_backward(&world.state, &physics_cfg)
        .unwrap();
    assert_eq!(replayed.len(), ground_truth.len());
    for (rec, truth) in replayed.iter().zip(ground_truth.iter()) {
        assert_eq!(rec.tick, truth.tick);
        assert!(rec.l2_distance(truth).unwrap() < 1e-12);
        assert_eq!(rec.canonical_sha256(), truth.canonical_sha256());
    }

    // Tampering with post-state must fail closed on causal audit.
    let mut tampered = world.state.clone();
    tampered.entities[0].energy += 0.25;
    let err = world
        .replay_log
        .replay_backward(&tampered, &physics_cfg)
        .unwrap_err();
    assert!(matches!(err, SekaiError::IntegrityMismatch { .. }));
}

#[test]
fn epistemic_world_society_derives_emergent_discovery_unreachable_by_any_single_agent() {
    // Two chambers with an uncovered cavity at x = 0.0; probe tries to cross from left chamber
    // into the cavity, hitting the unseen boundary and losing non-conservative energy.
    let left_chamber = CsgNode::ball([-2.0, 0.0, 0.0], 1.2).unwrap();
    let right_chamber = CsgNode::ball([2.0, 0.0, 0.0], 1.2).unwrap();
    let geometry = CsgNode::union(left_chamber, right_chamber);

    let scan_cfg = BlindSpotScanConfig {
        bounds_min: [-1.2, -0.4, -0.4],
        bounds_max: [1.2, 0.4, 0.4],
        resolution: [7, 3, 3],
        clearance_threshold: 0.0,
        min_bridge_radius: 0.5,
        max_bridge_radius: 1.4,
        bridge_margin: 0.25,
        max_bridges: 6,
    };
    let physics_cfg = WorldPhysicsConfig {
        dt: 0.2,
        linear_damping: 0.05,
        speed_cap: 5.0,
        boundary_restitution: 0.3,
        energy_dissipation_rate: 0.02,
        boundary_collision_loss: 2.25,
    };
    let initial = WorldTickState {
        tick: 0,
        entities: vec![WorldEntityState {
            id: "scout-1".into(),
            position: [-0.95, 0.0, 0.0],
            velocity: [3.0, 0.0, 0.0],
            energy: 6.0,
        }],
    };
    let rules = BaseWorldRules::default();
    let mut world = SekaiWorld::new(geometry, scan_cfg, physics_cfg, initial, rules).unwrap();
    world.step().unwrap();
    let rules_digest_initial = world.base_rules_sha256();

    // 1. Prove NO single agent alone AND NO 3-agent strict subset can derive the emergent discovery!
    for lens in EpistemicLens::all() {
        let mut solo = vec![SekaiAgent::new(format!("solo-{lens}"), lens)];
        let solo_report = world.run_epistemic_society(&mut solo, 4).unwrap();
        assert!(
            solo_report.emergent_discoveries.is_empty(),
            "solo agent `{lens}` must NOT derive emergent discovery alone"
        );
        assert_eq!(solo_report.base_rules_sha256_after, rules_digest_initial);

        let mut subset_without: Vec<SekaiAgent> = EpistemicLens::all()
            .into_iter()
            .filter(|&l| l != lens)
            .map(|l| SekaiAgent::new(format!("sub-{l}"), l))
            .collect();
        let sub_report = world.run_epistemic_society(&mut subset_without, 4).unwrap();
        assert!(
            sub_report.emergent_discoveries.is_empty(),
            "3-agent subset missing `{lens}` must NOT derive emergent discovery"
        );
        assert_eq!(sub_report.base_rules_sha256_after, rules_digest_initial);
    }

    // 2. Composed 4-lens society exchanges lossless back-translated hypotheses and derives
    //    `hidden_causal_boundary` without mutating base rules!
    let mut society = vec![
        SekaiAgent::new("agent-geometer", EpistemicLens::Geometer),
        SekaiAgent::new("agent-empiricist", EpistemicLens::Empiricist),
        SekaiAgent::new("agent-obstructionist", EpistemicLens::Obstructionist),
        SekaiAgent::new("agent-formalist", EpistemicLens::Formalist),
    ];
    let report = world.run_epistemic_society(&mut society, 4).unwrap();

    assert_eq!(report.base_rules_sha256_before, rules_digest_initial);
    assert_eq!(report.base_rules_sha256_after, rules_digest_initial);
    assert!(!report.exchanged_messages.is_empty());
    assert!(report
        .exchanged_messages
        .iter()
        .all(|m| m.provenance.is_lossless_round_trip()));
    assert_eq!(report.emergent_discoveries.len(), 1);

    let discovery = &report.emergent_discoveries[0];
    assert_eq!(discovery.kind, "hidden_causal_boundary");
    assert_eq!(discovery.contributing_lenses.len(), 4);
    assert!(discovery.energy_deficit > world.rules().max_conservative_energy_deficit);
    assert!(discovery.cavity_depth >= world.rules().min_significant_cavity_depth);
}
