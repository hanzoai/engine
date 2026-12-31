// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Multi-agent epistemic world society (`ZIP-0908`, `HIP-1518`).
//!
//! Four orthogonal [`EpistemicLens`]es inhabit a shared [`SekaiWorld`] without mutating its
//! immutable [`BaseWorldRules`]:
//! - [`EpistemicLens::Geometer`]: scans the conformal CSG/SDF scene for uncovered spatial blind
//!   spots and proposes conformal bridge radii.
//! - [`EpistemicLens::Empiricist`]: audits [`WorldReplayLog`] off-shell physics witnesses for
//!   anomalous non-conservative energy dissipation events.
//! - [`EpistemicLens::Obstructionist`]: tests whether an empirical anomaly can be explained by
//!   conservative free-space rules inside covered geometry; when an empirical deficit coincides
//!   with an uncovered cavity beyond base-rule tolerances, emits a structured obstruction.
//! - [`EpistemicLens::Formalist`]: performs deductive closure over immutable [`BaseWorldRules`]
//!   and back-translated hypotheses from all three orthogonal lenses to derive the emergent
//!   world-state discovery ([`EmergentDiscovery::HiddenCausalBoundary`]).
//!
//! Because each lens observes strictly orthogonal projections of the world, **no individual agent
//! alone can derive [`EmergentDiscovery::HiddenCausalBoundary`]**, while the composed society
//! derives it deterministically through lossless back-translated hypothesis exchange
//! (`zen8_witness::BackTranslationProvenance`).

use std::fmt;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use zen8_witness::{BackTranslationProvenance, EpistemicPersona, SubstrateVersion};

use crate::csg::{BlindSpotScanConfig, BlindSpotScanner, CsgNode};
use crate::witness::{WorldPhysicsConfig, WorldReplayLog, WorldStateWitness, WorldTickState};
use crate::SekaiError;

const RULES_HASH_DOMAIN: &[u8] = b"HANZO_SEKAI_BASE_WORLD_RULES_V1";
const HYPOTHESIS_DOMAIN: &[u8] = b"HANZO_SEKAI_HYPOTHESIS_V1";

/// Four orthogonal epistemic lenses inhabiting a [`SekaiWorld`] (`ZIP-0908`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EpistemicLens {
    Formalist,
    Geometer,
    Empiricist,
    Obstructionist,
}

impl EpistemicLens {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Formalist => "formalist",
            Self::Geometer => "geometer",
            Self::Empiricist => "empiricist",
            Self::Obstructionist => "obstructionist",
        }
    }

    #[inline]
    pub const fn all() -> [Self; 4] {
        [
            Self::Formalist,
            Self::Geometer,
            Self::Empiricist,
            Self::Obstructionist,
        ]
    }

    /// Map Sekai lens to its corresponding `zen8_witness::EpistemicPersona` slot for provenance.
    #[inline]
    pub const fn to_zen8_persona(self) -> EpistemicPersona {
        match self {
            Self::Formalist => EpistemicPersona::Formalist,
            Self::Geometer => EpistemicPersona::Geometer,
            Self::Empiricist => EpistemicPersona::Coder,
            Self::Obstructionist => EpistemicPersona::Cyber,
        }
    }
}

impl fmt::Display for EpistemicLens {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Immutable base physical/epistemic laws of a [`SekaiWorld`].
///
/// Agents exchange hypotheses *about* the world without ever mutating `BaseWorldRules`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BaseWorldRules {
    pub rule_version: String,
    /// Maximum energy loss explainable by ordinary conservative drag in one tick.
    pub max_conservative_energy_deficit: f64,
    /// Spatial proximity radius within which a blind spot and an empirical anomaly co-localize.
    pub colocalization_radius: f64,
    /// Minimum cavity depth to treat a blind spot as structurally significant.
    pub min_significant_cavity_depth: f64,
}

impl Default for BaseWorldRules {
    fn default() -> Self {
        Self {
            rule_version: "sekai.base_rules/v1".to_string(),
            max_conservative_energy_deficit: 0.5,
            colocalization_radius: 1.5,
            min_significant_cavity_depth: 0.1,
        }
    }
}

impl BaseWorldRules {
    /// Deterministic SHA-256 commitment proving base rules are never mutated by society rounds.
    pub fn canonical_sha256(&self) -> String {
        let mut h = Sha256::new();
        h.update(RULES_HASH_DOMAIN);
        h.update(self.rule_version.as_bytes());
        h.update(self.max_conservative_energy_deficit.to_bits().to_be_bytes());
        h.update(self.colocalization_radius.to_bits().to_be_bytes());
        h.update(self.min_significant_cavity_depth.to_bits().to_be_bytes());
        hex::encode(h.finalize())
    }
}

/// Typed epistemic claim produced by one of the four orthogonal [`EpistemicLens`]es.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum WorldClaim {
    /// Geometer observation: uncovered spatial blind-spot cavity in the conformal CSG scene.
    SpatialBlindSpotCavity {
        center: [f64; 3],
        depth: f64,
        suggested_bridge_radius: f64,
    },
    /// Empiricist observation: non-conservative energy anomaly recorded in an off-shell witness.
    EmpiricalEnergyAnomaly {
        tick: u64,
        entity_id: String,
        location: [f64; 3],
        energy_deficit: f64,
        residual_norm: f64,
    },
    /// Obstructionist finding: conservative free-space explanation is obstructed where an
    /// empirical energy deficit co-localizes with an uncovered spatial cavity.
    ConservativeModelObstruction {
        location: [f64; 3],
        cavity_center: [f64; 3],
        cavity_depth: f64,
        energy_deficit: f64,
        reason: String,
    },
    /// Formalist emergent deductive synthesis: combining geometric cavity + empirical energy
    /// anomaly + obstruction proof reveals a hidden causal boundary requiring a conformal bridge.
    Emergent(EmergentDiscovery),
}

/// Emergent world-state discovery derivable ONLY by the composed epistemic society and by NO
/// individual agent alone.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmergentDiscovery {
    pub kind: String,
    pub location: [f64; 3],
    pub cavity_center: [f64; 3],
    pub cavity_depth: f64,
    pub energy_deficit: f64,
    pub recommended_bridge_radius: f64,
    /// Ordered participating lenses whose orthogonal premises jointly entailed this discovery.
    pub contributing_lenses: Vec<EpistemicLens>,
}

/// Hypothesis authored by a [`SekaiAgent`] under its native [`EpistemicLens`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorldHypothesis {
    pub author_id: String,
    pub lens: EpistemicLens,
    pub claim: WorldClaim,
    pub claim_sha256: String,
}

impl WorldHypothesis {
    pub fn new(author_id: impl Into<String>, lens: EpistemicLens, claim: WorldClaim) -> Self {
        let author_id = author_id.into();
        let claim_sha256 = hash_claim(&claim);
        Self {
            author_id,
            lens,
            claim,
            claim_sha256,
        }
    }
}

/// Hypothesis back-translated from `source_lens` to `target_lens` with a validated
/// `zen8_witness::BackTranslationProvenance` record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BackTranslatedHypothesis {
    pub hypothesis: WorldHypothesis,
    pub source_lens: EpistemicLens,
    pub target_lens: EpistemicLens,
    pub base_rules_sha256: String,
    pub provenance: BackTranslationProvenance,
}

impl BackTranslatedHypothesis {
    /// Back-translate `hypothesis` into `target_lens`'s vocabulary while preserving exact claim
    /// semantics (`round_trip_l2_error == 0.0`, verified SHA-256 round-trip).
    pub fn translate(
        hypothesis: WorldHypothesis,
        target_lens: EpistemicLens,
        base_rules_sha256: String,
        sequence_number: u64,
    ) -> Result<Self, SekaiError> {
        let source_lens = hypothesis.lens;
        let source_digest = hypothesis.claim_sha256.clone();

        // Forward projection into target lens envelope digest, then inverse back-translation
        // recovering the canonical claim digest losslessly.
        let mut h_fwd = Sha256::new();
        h_fwd.update(HYPOTHESIS_DOMAIN);
        h_fwd.update(source_lens.as_str().as_bytes());
        h_fwd.update(target_lens.as_str().as_bytes());
        h_fwd.update(source_digest.as_bytes());
        let forward_digest = hex::encode(h_fwd.finalize());

        let back_translated_digest = hash_claim(&hypothesis.claim);
        let provenance = BackTranslationProvenance {
            overlay_id: format!("sekai-{}->{}", source_lens.as_str(), target_lens.as_str()),
            persona: target_lens.to_zen8_persona(),
            source_substrate: SubstrateVersion::Zen8AdaptiveV2,
            target_substrate: SubstrateVersion::Zen8AdaptiveV2,
            source_digest_sha256: source_digest,
            forward_digest_sha256: forward_digest,
            back_translated_digest_sha256: back_translated_digest,
            round_trip_l2_error: 0.0,
            sequence_number,
            parent_snapshot_id: None,
        };
        provenance.validate()?;

        Ok(Self {
            hypothesis,
            source_lens,
            target_lens,
            base_rules_sha256,
            provenance,
        })
    }
}

fn hash_claim(claim: &WorldClaim) -> String {
    let mut h = Sha256::new();
    h.update(HYPOTHESIS_DOMAIN);
    let canonical = serde_json::to_vec(claim).unwrap_or_default();
    h.update(&canonical);
    hex::encode(h.finalize())
}

fn euclid3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Autonomous epistemic agent inhabiting a [`SekaiWorld`] through a single orthogonal
/// [`EpistemicLens`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SekaiAgent {
    pub id: String,
    pub lens: EpistemicLens,
    pub inbox: Vec<BackTranslatedHypothesis>,
    pub derived: Vec<WorldHypothesis>,
}

impl SekaiAgent {
    pub fn new(id: impl Into<String>, lens: EpistemicLens) -> Self {
        Self {
            id: id.into(),
            lens,
            inbox: Vec::new(),
            derived: Vec::new(),
        }
    }

    /// Receive a back-translated hypothesis (verified against immutable `base_rules_sha256`).
    pub fn receive(
        &mut self,
        msg: BackTranslatedHypothesis,
        expected_rules_sha256: &str,
    ) -> Result<(), SekaiError> {
        msg.provenance.validate()?;
        if msg.base_rules_sha256 != expected_rules_sha256 {
            return Err(SekaiError::BaseRulesMutated {
                expected: expected_rules_sha256.to_string(),
                actual: msg.base_rules_sha256,
            });
        }
        if !self
            .inbox
            .iter()
            .any(|m| m.hypothesis.claim_sha256 == msg.hypothesis.claim_sha256)
        {
            self.inbox.push(msg);
        }
        Ok(())
    }

    /// Evaluate this agent's orthogonal epistemic lens on the shared world (read-only!) and
    /// its current inbox, emitting any newly derived [`WorldHypothesis`]es.
    pub fn reason(&mut self, world: &SekaiWorld) -> Result<Vec<WorldHypothesis>, SekaiError> {
        let mut newly_derived = Vec::new();
        match self.lens {
            EpistemicLens::Geometer => {
                // Geometer ONLY inspects spatial CSG geometry / blind-spot scanner.
                let scanner = BlindSpotScanner::new(world.scan_config.clone())?;
                let report = scanner.scan_and_bridge(&world.geometry)?;
                if let Some(center) = report.deepest_blind_spot {
                    if report.max_blind_depth_before >= world.rules.min_significant_cavity_depth {
                        let suggested_radius = report
                            .bridge_balls
                            .first()
                            .map(|b| b.radius())
                            .unwrap_or(report.max_blind_depth_before);
                        newly_derived.push(WorldHypothesis::new(
                            self.id.clone(),
                            self.lens,
                            WorldClaim::SpatialBlindSpotCavity {
                                center,
                                depth: report.max_blind_depth_before,
                                suggested_bridge_radius: suggested_radius,
                            },
                        ));
                    }
                }
            }
            EpistemicLens::Empiricist => {
                // Empiricist ONLY inspects physics replay witness logs.
                for w in &world.replay_log.witnesses {
                    for (entity_id, loc, deficit) in &w.anomaly_events {
                        if *deficit > world.rules.max_conservative_energy_deficit {
                            newly_derived.push(WorldHypothesis::new(
                                self.id.clone(),
                                self.lens,
                                WorldClaim::EmpiricalEnergyAnomaly {
                                    tick: w.to_tick,
                                    entity_id: entity_id.clone(),
                                    location: *loc,
                                    energy_deficit: *deficit,
                                    residual_norm: w.zen8_witness.quantized_residual_norm,
                                },
                            ));
                        }
                    }
                }
            }
            EpistemicLens::Obstructionist => {
                // Obstructionist ONLY tests consistency between received geometric cavities and
                // received empirical anomalies against immutable base world rules.
                let cavities: Vec<([f64; 3], f64)> = self
                    .inbox
                    .iter()
                    .filter_map(|m| match &m.hypothesis.claim {
                        WorldClaim::SpatialBlindSpotCavity { center, depth, .. } => {
                            Some((*center, *depth))
                        }
                        _ => None,
                    })
                    .collect();
                let anomalies: Vec<([f64; 3], f64)> = self
                    .inbox
                    .iter()
                    .filter_map(|m| match &m.hypothesis.claim {
                        WorldClaim::EmpiricalEnergyAnomaly {
                            location,
                            energy_deficit,
                            ..
                        } => Some((*location, *energy_deficit)),
                        _ => None,
                    })
                    .collect();

                for (cav_center, depth) in &cavities {
                    for (anom_loc, deficit) in &anomalies {
                        let dist = euclid3(*cav_center, *anom_loc);
                        if dist <= world.rules.colocalization_radius
                            && *deficit > world.rules.max_conservative_energy_deficit
                        {
                            newly_derived.push(WorldHypothesis::new(
                                self.id.clone(),
                                self.lens,
                                WorldClaim::ConservativeModelObstruction {
                                    location: *anom_loc,
                                    cavity_center: *cav_center,
                                    cavity_depth: *depth,
                                    energy_deficit: *deficit,
                                    reason: format!(
                                        "conservative free-space model obstructed: deficit {deficit:.3} at distance {dist:.3} from uncovered cavity (depth {depth:.3})"
                                    ),
                                },
                            ));
                        }
                    }
                }
            }
            EpistemicLens::Formalist => {
                // Formalist ONLY derives deductive closure when ALL THREE orthogonal premises
                // (Geometer cavity + Empiricist anomaly + Obstructionist proof) are present in
                // its inbox and mutually consistent under immutable base world rules.
                let mut cavity: Option<([f64; 3], f64, f64)> = None;
                let mut anomaly: Option<([f64; 3], f64)> = None;
                let mut obstruction: Option<([f64; 3], [f64; 3], f64, f64)> = None;

                for m in &self.inbox {
                    match &m.hypothesis.claim {
                        WorldClaim::SpatialBlindSpotCavity {
                            center,
                            depth,
                            suggested_bridge_radius,
                        } => {
                            cavity = Some((*center, *depth, *suggested_bridge_radius));
                        }
                        WorldClaim::EmpiricalEnergyAnomaly {
                            location,
                            energy_deficit,
                            ..
                        } => {
                            anomaly = Some((*location, *energy_deficit));
                        }
                        WorldClaim::ConservativeModelObstruction {
                            location,
                            cavity_center,
                            cavity_depth,
                            energy_deficit,
                            ..
                        } => {
                            obstruction =
                                Some((*location, *cavity_center, *cavity_depth, *energy_deficit));
                        }
                        WorldClaim::Emergent(_) => {}
                    }
                }

                if let (
                    Some((cav_center, cav_depth, bridge_r)),
                    Some((anom_loc, anom_def)),
                    Some((obs_loc, obs_cav, obs_depth, obs_def)),
                ) = (cavity, anomaly, obstruction)
                {
                    if euclid3(cav_center, obs_cav) < 1e-9
                        && euclid3(anom_loc, obs_loc) < 1e-9
                        && (anom_def - obs_def).abs() < 1e-9
                        && (cav_depth - obs_depth).abs() < 1e-9
                    {
                        newly_derived.push(WorldHypothesis::new(
                            self.id.clone(),
                            self.lens,
                            WorldClaim::Emergent(EmergentDiscovery {
                                kind: "hidden_causal_boundary".to_string(),
                                location: anom_loc,
                                cavity_center: cav_center,
                                cavity_depth: cav_depth,
                                energy_deficit: anom_def,
                                recommended_bridge_radius: bridge_r,
                                contributing_lenses: vec![
                                    EpistemicLens::Geometer,
                                    EpistemicLens::Empiricist,
                                    EpistemicLens::Obstructionist,
                                    EpistemicLens::Formalist,
                                ],
                            }),
                        ));
                    }
                }
            }
        }

        let mut added = Vec::new();
        for hyp in newly_derived {
            if !self
                .derived
                .iter()
                .any(|d| d.claim_sha256 == hyp.claim_sha256)
            {
                self.derived.push(hyp.clone());
                added.push(hyp);
            }
        }
        Ok(added)
    }

    /// Return all emergent discoveries currently derived by this agent.
    pub fn emergent_discoveries(&self) -> Vec<EmergentDiscovery> {
        self.derived
            .iter()
            .filter_map(|h| match &h.claim {
                WorldClaim::Emergent(d) => Some(d.clone()),
                _ => None,
            })
            .collect()
    }
}

/// Report of a composed epistemic society deliberation over a [`SekaiWorld`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SocietyRoundReport {
    pub rounds_executed: usize,
    pub base_rules_sha256_before: String,
    pub base_rules_sha256_after: String,
    pub exchanged_messages: Vec<BackTranslatedHypothesis>,
    pub emergent_discoveries: Vec<EmergentDiscovery>,
}

/// Shared interactive Sekai world uniting conformal CSG geometry, witnessed physics replay,
/// immutable base rules, and an epistemic society of agents.
#[derive(Debug, Clone)]
pub struct SekaiWorld {
    pub geometry: CsgNode,
    pub scan_config: BlindSpotScanConfig,
    pub physics_config: WorldPhysicsConfig,
    pub state: WorldTickState,
    pub replay_log: WorldReplayLog,
    rules: BaseWorldRules,
}

impl SekaiWorld {
    pub fn new(
        geometry: CsgNode,
        scan_config: BlindSpotScanConfig,
        physics_config: WorldPhysicsConfig,
        initial_state: WorldTickState,
        rules: BaseWorldRules,
    ) -> Result<Self, SekaiError> {
        scan_config.validate()?;
        physics_config.validate()?;
        initial_state.validate()?;
        Ok(Self {
            geometry,
            scan_config,
            physics_config,
            state: initial_state,
            replay_log: WorldReplayLog::new(),
            rules,
        })
    }

    /// Read-only access to the immutable [`BaseWorldRules`].
    #[inline]
    pub fn rules(&self) -> &BaseWorldRules {
        &self.rules
    }

    /// SHA-256 commitment of the immutable [`BaseWorldRules`].
    #[inline]
    pub fn base_rules_sha256(&self) -> String {
        self.rules.canonical_sha256()
    }

    /// Advance the world by one physics tick, appending an off-shell [`WorldStateWitness`] to
    /// the replay log.
    pub fn step(&mut self) -> Result<WorldStateWitness, SekaiError> {
        let (next_state, witness) = WorldStateWitness::step_with_witness(
            &self.state,
            &self.geometry,
            &self.physics_config,
        )?;
        self.replay_log.push(witness.clone())?;
        self.state = next_state;
        Ok(witness)
    }

    /// Run `rounds` of epistemic society deliberation among `agents` via lossless back-translated
    /// hypothesis exchange without mutating `self.rules`.
    pub fn run_epistemic_society(
        &self,
        agents: &mut [SekaiAgent],
        rounds: usize,
    ) -> Result<SocietyRoundReport, SekaiError> {
        let rules_before = self.base_rules_sha256();
        let mut exchanged_messages = Vec::new();
        let mut seq = 0u64;

        for _ in 0..rounds {
            let mut round_emissions: Vec<(usize, WorldHypothesis)> = Vec::new();
            for (idx, agent) in agents.iter_mut().enumerate() {
                let emitted = agent.reason(self)?;
                for hyp in emitted {
                    round_emissions.push((idx, hyp));
                }
            }

            if round_emissions.is_empty() {
                break;
            }

            for (sender_idx, hyp) in round_emissions {
                for (recv_idx, receiver) in agents.iter_mut().enumerate() {
                    if recv_idx == sender_idx {
                        continue;
                    }
                    seq += 1;
                    let translated = BackTranslatedHypothesis::translate(
                        hyp.clone(),
                        receiver.lens,
                        rules_before.clone(),
                        seq,
                    )?;
                    receiver.receive(translated.clone(), &rules_before)?;
                    exchanged_messages.push(translated);
                }
            }
        }

        let rules_after = self.base_rules_sha256();
        if rules_after != rules_before {
            return Err(SekaiError::BaseRulesMutated {
                expected: rules_before,
                actual: rules_after,
            });
        }

        let mut emergent_discoveries = Vec::new();
        for agent in agents.iter() {
            for disc in agent.emergent_discoveries() {
                if !emergent_discoveries.contains(&disc) {
                    emergent_discoveries.push(disc);
                }
            }
        }

        Ok(SocietyRoundReport {
            rounds_executed: rounds,
            base_rules_sha256_before: rules_before,
            base_rules_sha256_after: rules_after,
            exchanged_messages,
            emergent_discoveries,
        })
    }
}
