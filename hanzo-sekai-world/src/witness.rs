// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Off-shell physics/state residual witnesses for reversible world replay and causal auditing
//! (`ZIP-0905`, `HIP-1518`).
//!
//! Discrete world simulation ticks $s_{t+1} = F(s_t)$ are generally **non-conservative / lossy**
//! (velocity damping, speed clamping, inelastic boundary collisions against the CSG world, energy
//! dissipation floors). [`WorldStateWitness`] captures the exact off-shell residual between the
//! nominal invertible backward predictor $\tilde{F}^{-1}(s_{t+1})$ and the true pre-step state
//! $s_t$, wrapping it in `zen8_witness::OffShellResidualWitness` with SHA-256 pre/post state
//! commitments so reversible backward replay recovers $s_t$ exactly and rejects tampered traces.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use zen8_witness::OffShellResidualWitness;

use crate::csg::CsgNode;
use crate::SekaiError;

const STATE_HASH_DOMAIN: &[u8] = b"HANZO_SEKAI_WORLD_TICK_STATE_V1";
const WITNESS_PAYLOAD_DOMAIN: &[u8] = b"HANZO_SEKAI_WORLD_STATE_WITNESS_V1";
const FLOATS_PER_ENTITY: usize = 7; // pos(3) + vel(3) + energy(1)

/// Physical state of a single simulated entity in a [`SekaiWorld`](crate::SekaiWorld).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorldEntityState {
    pub id: String,
    pub position: [f64; 3],
    pub velocity: [f64; 3],
    pub energy: f64,
}

impl WorldEntityState {
    pub fn validate(&self) -> Result<(), SekaiError> {
        if self.id.trim().is_empty() {
            return Err(SekaiError::InvalidField {
                field: "entity.id",
                reason: "must be non-empty".into(),
            });
        }
        for (i, &c) in self.position.iter().enumerate() {
            if !c.is_finite() {
                return Err(SekaiError::InvalidField {
                    field: "entity.position",
                    reason: format!("non-finite coordinate at axis {i}: {c}"),
                });
            }
        }
        for (i, &c) in self.velocity.iter().enumerate() {
            if !c.is_finite() {
                return Err(SekaiError::InvalidField {
                    field: "entity.velocity",
                    reason: format!("non-finite velocity at axis {i}: {c}"),
                });
            }
        }
        if !self.energy.is_finite() || self.energy < 0.0 {
            return Err(SekaiError::InvalidField {
                field: "entity.energy",
                reason: format!("energy must be finite and >= 0, got {}", self.energy),
            });
        }
        Ok(())
    }

    #[inline]
    pub fn speed(&self) -> f64 {
        (self.velocity[0] * self.velocity[0]
            + self.velocity[1] * self.velocity[1]
            + self.velocity[2] * self.velocity[2])
            .sqrt()
    }
}

/// Complete discrete world state at a simulation tick.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorldTickState {
    pub tick: u64,
    pub entities: Vec<WorldEntityState>,
}

impl WorldTickState {
    pub fn validate(&self) -> Result<(), SekaiError> {
        for entity in &self.entities {
            entity.validate()?;
        }
        Ok(())
    }

    /// Total scalar energy across all entities.
    pub fn total_energy(&self) -> f64 {
        self.entities.iter().map(|e| e.energy).sum()
    }

    /// Canonical SHA-256 digest over quantized micro-precision state representation so
    /// exact IEEE-754 reconstruction matches deterministically across platforms.
    pub fn canonical_sha256(&self) -> String {
        let mut h = Sha256::new();
        h.update(STATE_HASH_DOMAIN);
        h.update(self.tick.to_be_bytes());
        h.update((self.entities.len() as u64).to_be_bytes());
        for e in &self.entities {
            h.update((e.id.len() as u64).to_be_bytes());
            h.update(e.id.as_bytes());
            for &v in e
                .position
                .iter()
                .chain(e.velocity.iter())
                .chain(std::iter::once(&e.energy))
            {
                // Round to 1e-11 grid for canonical commitment stability across fused ops.
                let quant = (v * 1e11).round() as i64;
                h.update(quant.to_be_bytes());
            }
        }
        hex::encode(h.finalize())
    }

    /// L2 distance across all positions, velocities, and energies against another state.
    pub fn l2_distance(&self, other: &Self) -> Result<f64, SekaiError> {
        if self.entities.len() != other.entities.len() {
            return Err(SekaiError::EntityCountMismatch {
                expected: self.entities.len(),
                actual: other.entities.len(),
            });
        }
        let mut acc = 0.0f64;
        for (a, b) in self.entities.iter().zip(other.entities.iter()) {
            for i in 0..3 {
                let dp = a.position[i] - b.position[i];
                let dv = a.velocity[i] - b.velocity[i];
                acc += dp * dp + dv * dv;
            }
            let de = a.energy - b.energy;
            acc += de * de;
        }
        Ok(acc.sqrt())
    }
}

/// Non-conservative physics step parameters for discrete world ticks.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WorldPhysicsConfig {
    /// Timestep duration `dt > 0`.
    pub dt: f64,
    /// Linear drag damping in `[0, 1)`.
    pub linear_damping: f64,
    /// Hard maximum speed clamp (`> 0`).
    pub speed_cap: f64,
    /// Inelastic restitution coefficient in `[0, 1]` when reflecting off a CSG boundary.
    pub boundary_restitution: f64,
    /// Fractional baseline energy dissipation per tick in `[0, 1)`.
    pub energy_dissipation_rate: f64,
    /// Additional non-conservative energy lost upon inelastic CSG boundary collision.
    pub boundary_collision_loss: f64,
}

impl Default for WorldPhysicsConfig {
    fn default() -> Self {
        Self {
            dt: 0.1,
            linear_damping: 0.08,
            speed_cap: 5.0,
            boundary_restitution: 0.45,
            energy_dissipation_rate: 0.02,
            boundary_collision_loss: 1.75,
        }
    }
}

impl WorldPhysicsConfig {
    pub fn validate(&self) -> Result<(), SekaiError> {
        if !self.dt.is_finite() || self.dt <= 0.0 {
            return Err(SekaiError::InvalidField {
                field: "dt",
                reason: format!("dt must be finite and > 0, got {}", self.dt),
            });
        }
        if !self.linear_damping.is_finite() || !(0.0..1.0).contains(&self.linear_damping) {
            return Err(SekaiError::InvalidField {
                field: "linear_damping",
                reason: "must be in [0, 1)".into(),
            });
        }
        if !self.speed_cap.is_finite() || self.speed_cap <= 0.0 {
            return Err(SekaiError::InvalidField {
                field: "speed_cap",
                reason: "must be finite and > 0".into(),
            });
        }
        if !self.boundary_restitution.is_finite()
            || !(0.0..=1.0).contains(&self.boundary_restitution)
        {
            return Err(SekaiError::InvalidField {
                field: "boundary_restitution",
                reason: "must be in [0, 1]".into(),
            });
        }
        if !self.energy_dissipation_rate.is_finite()
            || !(0.0..1.0).contains(&self.energy_dissipation_rate)
        {
            return Err(SekaiError::InvalidField {
                field: "energy_dissipation_rate",
                reason: "must be in [0, 1)".into(),
            });
        }
        if !self.boundary_collision_loss.is_finite() || self.boundary_collision_loss < 0.0 {
            return Err(SekaiError::InvalidField {
                field: "boundary_collision_loss",
                reason: "must be finite and >= 0".into(),
            });
        }
        Ok(())
    }
}

/// Nominal invertible backward predictor $\tilde{F}^{-1}(s_{t+1})$ assuming conservative free-space
/// motion with linear drag only (ignoring speed caps, boundary collisions, and energy floors).
pub fn nominal_inverse_step(
    post: &WorldTickState,
    cfg: &WorldPhysicsConfig,
) -> Result<WorldTickState, SekaiError> {
    cfg.validate()?;
    post.validate()?;
    if post.tick == 0 {
        return Err(SekaiError::TickMismatch {
            expected: 1,
            actual: 0,
        });
    }
    let inv_damp = 1.0 / (1.0 - cfg.linear_damping);
    let inv_energy = 1.0 / (1.0 - cfg.energy_dissipation_rate);
    let entities = post
        .entities
        .iter()
        .map(|e| {
            let pre_pos = [
                e.position[0] - e.velocity[0] * cfg.dt,
                e.position[1] - e.velocity[1] * cfg.dt,
                e.position[2] - e.velocity[2] * cfg.dt,
            ];
            let pre_vel = [
                e.velocity[0] * inv_damp,
                e.velocity[1] * inv_damp,
                e.velocity[2] * inv_damp,
            ];
            let pre_energy = e.energy * inv_energy;
            WorldEntityState {
                id: e.id.clone(),
                position: pre_pos,
                velocity: pre_vel,
                energy: pre_energy,
            }
        })
        .collect();
    Ok(WorldTickState {
        tick: post.tick - 1,
        entities,
    })
}

/// Off-shell residual witness recording non-conservative state loss between tick `from_tick`
/// and `to_tick = from_tick + 1` so exact reversible replay and causal auditing hold.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorldStateWitness {
    pub from_tick: u64,
    pub to_tick: u64,
    pub pre_state_sha256: String,
    pub post_state_sha256: String,
    /// Net non-conservative energy change `E_post - E_pre` (negative when energy is dissipated).
    pub energy_delta: f64,
    /// Locations where inelastic boundary collisions or blind-spot clamps occurred during this tick.
    pub anomaly_events: Vec<(String, [f64; 3], f64)>,
    /// Exact off-shell residual vector $r_t = s_t - \tilde{F}^{-1}(s_{t+1})$ (`7 * num_entities`).
    pub off_shell_residuals: Vec<f64>,
    /// Shared `hanzo-zen8-witness` geometric witness (Cl(4,1) 6-grade energies, Cayley-Dickson
    /// degeneracy, residual L2 norm, and payload SHA-256).
    pub zen8_witness: OffShellResidualWitness,
}

impl WorldStateWitness {
    /// Advance `pre` by one discrete non-conservative physics tick inside `geometry`, returning
    /// `(post_state, witness)`.
    pub fn step_with_witness(
        pre: &WorldTickState,
        geometry: &CsgNode,
        cfg: &WorldPhysicsConfig,
    ) -> Result<(WorldTickState, Self), SekaiError> {
        cfg.validate()?;
        pre.validate()?;

        let mut post_entities = Vec::with_capacity(pre.entities.len());
        let mut anomaly_events = Vec::new();

        for e in &pre.entities {
            // 1. Linear velocity damping.
            let mut vx = e.velocity[0] * (1.0 - cfg.linear_damping);
            let mut vy = e.velocity[1] * (1.0 - cfg.linear_damping);
            let mut vz = e.velocity[2] * (1.0 - cfg.linear_damping);

            // 2. Non-invertible speed cap.
            let spd = (vx * vx + vy * vy + vz * vz).sqrt();
            if spd > cfg.speed_cap {
                let s = cfg.speed_cap / spd;
                vx *= s;
                vy *= s;
                vz *= s;
            }

            // 3. Candidate position update.
            let mut px = e.position[0] + vx * cfg.dt;
            let mut py = e.position[1] + vy * cfg.dt;
            let mut pz = e.position[2] + vz * cfg.dt;
            let mut energy = e.energy * (1.0 - cfg.energy_dissipation_rate);

            // 4. Non-conservative inelastic collision against uncovered CSG boundary (`sdf > 0`).
            let sdf_val = geometry.sdf([px, py, pz]);
            if sdf_val > 0.0 {
                let normal = geometry.gradient_normal([px, py, pz]);
                // Push back onto the covered surface and reflect velocity inelastically.
                px -= normal[0] * sdf_val;
                py -= normal[1] * sdf_val;
                pz -= normal[2] * sdf_val;
                let v_dot_n = vx * normal[0] + vy * normal[1] + vz * normal[2];
                if v_dot_n > 0.0 {
                    let bounce = 1.0 + cfg.boundary_restitution;
                    vx -= bounce * v_dot_n * normal[0];
                    vy -= bounce * v_dot_n * normal[1];
                    vz -= bounce * v_dot_n * normal[2];
                }
                let pre_col_energy = energy;
                energy = (energy - cfg.boundary_collision_loss).max(0.0);
                let deficit = (pre_col_energy - energy) + (e.energy - pre_col_energy);
                anomaly_events.push((e.id.clone(), [px, py, pz], deficit));
            }

            post_entities.push(WorldEntityState {
                id: e.id.clone(),
                position: [px, py, pz],
                velocity: [vx, vy, vz],
                energy,
            });
        }

        let post = WorldTickState {
            tick: pre.tick + 1,
            entities: post_entities,
        };
        let nominal_pre = nominal_inverse_step(&post, cfg)?;

        let mut off_shell_residuals = Vec::with_capacity(pre.entities.len() * FLOATS_PER_ENTITY);
        for (actual, est) in pre.entities.iter().zip(nominal_pre.entities.iter()) {
            for i in 0..3 {
                off_shell_residuals.push(actual.position[i] - est.position[i]);
            }
            for i in 0..3 {
                off_shell_residuals.push(actual.velocity[i] - est.velocity[i]);
            }
            off_shell_residuals.push(actual.energy - est.energy);
        }

        let pre_state_sha256 = pre.canonical_sha256();
        let post_state_sha256 = post.canonical_sha256();
        let payload_bytes = encode_residual_payload(
            pre.tick,
            post.tick,
            &pre_state_sha256,
            &post_state_sha256,
            &off_shell_residuals,
        );
        let residual_f32: Vec<f32> = off_shell_residuals.iter().map(|&v| v as f32).collect();
        let zen8_witness =
            OffShellResidualWitness::measure(&residual_f32, "fp64_world_offshell", &payload_bytes)?;

        let witness = Self {
            from_tick: pre.tick,
            to_tick: post.tick,
            pre_state_sha256,
            post_state_sha256,
            energy_delta: post.total_energy() - pre.total_energy(),
            anomaly_events,
            off_shell_residuals,
            zen8_witness,
        };
        Ok((post, witness))
    }

    /// Reconstruct the exact pre-step [`WorldTickState`] from `post` + this witness,
    /// fail-closed if `post` or the witness digest has been tampered with.
    pub fn reconstruct_pre_state(
        &self,
        post: &WorldTickState,
        cfg: &WorldPhysicsConfig,
    ) -> Result<WorldTickState, SekaiError> {
        if post.tick != self.to_tick {
            return Err(SekaiError::TickMismatch {
                expected: self.to_tick,
                actual: post.tick,
            });
        }
        self.zen8_witness.validate()?;

        let actual_post_sha = post.canonical_sha256();
        if actual_post_sha != self.post_state_sha256 {
            return Err(SekaiError::IntegrityMismatch {
                field: "post_state_sha256",
                expected: self.post_state_sha256.clone(),
                actual: actual_post_sha,
            });
        }

        let expected_len = post.entities.len() * FLOATS_PER_ENTITY;
        if self.off_shell_residuals.len() != expected_len {
            return Err(SekaiError::InvalidField {
                field: "off_shell_residuals",
                reason: format!(
                    "len {} != expected {expected_len}",
                    self.off_shell_residuals.len()
                ),
            });
        }

        let payload_bytes = encode_residual_payload(
            self.from_tick,
            self.to_tick,
            &self.pre_state_sha256,
            &self.post_state_sha256,
            &self.off_shell_residuals,
        );
        let payload_sha = hex::encode(Sha256::digest(&payload_bytes));
        if payload_sha != self.zen8_witness.payload_sha256 {
            return Err(SekaiError::IntegrityMismatch {
                field: "zen8_witness.payload_sha256",
                expected: self.zen8_witness.payload_sha256.clone(),
                actual: payload_sha,
            });
        }

        let nominal = nominal_inverse_step(post, cfg)?;
        let mut recovered_entities = Vec::with_capacity(nominal.entities.len());
        for (idx, est) in nominal.entities.iter().enumerate() {
            let base = idx * FLOATS_PER_ENTITY;
            let r = &self.off_shell_residuals[base..base + FLOATS_PER_ENTITY];
            recovered_entities.push(WorldEntityState {
                id: est.id.clone(),
                position: [
                    est.position[0] + r[0],
                    est.position[1] + r[1],
                    est.position[2] + r[2],
                ],
                velocity: [
                    est.velocity[0] + r[3],
                    est.velocity[1] + r[4],
                    est.velocity[2] + r[5],
                ],
                energy: (est.energy + r[6]).max(0.0),
            });
        }
        let recovered = WorldTickState {
            tick: self.from_tick,
            entities: recovered_entities,
        };
        let recovered_sha = recovered.canonical_sha256();
        if recovered_sha != self.pre_state_sha256 {
            return Err(SekaiError::IntegrityMismatch {
                field: "pre_state_sha256",
                expected: self.pre_state_sha256.clone(),
                actual: recovered_sha,
            });
        }
        Ok(recovered)
    }
}

fn encode_residual_payload(
    from_tick: u64,
    to_tick: u64,
    pre_sha: &str,
    post_sha: &str,
    residuals: &[f64],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(WITNESS_PAYLOAD_DOMAIN.len() + 144 + residuals.len() * 8);
    out.extend_from_slice(WITNESS_PAYLOAD_DOMAIN);
    out.extend_from_slice(&from_tick.to_be_bytes());
    out.extend_from_slice(&to_tick.to_be_bytes());
    out.extend_from_slice(pre_sha.as_bytes());
    out.extend_from_slice(post_sha.as_bytes());
    for &r in residuals {
        let norm = if r == 0.0 { 0.0f64 } else { r };
        out.extend_from_slice(&norm.to_bits().to_be_bytes());
    }
    out
}

/// Append-only causal replay log of [`WorldStateWitness`] transitions supporting exact backward
/// replay to any earlier tick.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct WorldReplayLog {
    pub witnesses: Vec<WorldStateWitness>,
}

impl WorldReplayLog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, witness: WorldStateWitness) -> Result<(), SekaiError> {
        if let Some(last) = self.witnesses.last() {
            if witness.from_tick != last.to_tick {
                return Err(SekaiError::TickMismatch {
                    expected: last.to_tick,
                    actual: witness.from_tick,
                });
            }
            if witness.pre_state_sha256 != last.post_state_sha256 {
                return Err(SekaiError::IntegrityMismatch {
                    field: "causal_chain.pre_state_sha256",
                    expected: last.post_state_sha256.clone(),
                    actual: witness.pre_state_sha256,
                });
            }
        }
        self.witnesses.push(witness);
        Ok(())
    }

    /// Reconstruct the complete trajectory backward from `final_state` to the initial tick,
    /// returning states ordered `[tick_0, tick_1, ..., tick_N]`.
    pub fn replay_backward(
        &self,
        final_state: &WorldTickState,
        cfg: &WorldPhysicsConfig,
    ) -> Result<Vec<WorldTickState>, SekaiError> {
        let mut states_rev = Vec::with_capacity(self.witnesses.len() + 1);
        let mut current = final_state.clone();
        states_rev.push(current.clone());
        for witness in self.witnesses.iter().rev() {
            current = witness.reconstruct_pre_state(&current, cfg)?;
            states_rev.push(current.clone());
        }
        states_rev.reverse();
        Ok(states_rev)
    }
}
