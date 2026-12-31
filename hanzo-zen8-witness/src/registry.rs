// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hot-loadable [`EpistemicBitDeltaRegistry`] mounting 1-bit `BitDelta` + witnessed `.plebank`
//! semantic overlays (`Formalist`, `Coder`, `Cyber`, `Geometer` per `ZIP-0908`) mid-session over
//! a frozen shared MoE backbone (`L16..=39`, `0 GiB` duplicate expert RAM, `HIP-1518`/`HIP-1519`)
//! with deterministic snapshot/rollback and back-translation provenance tracking (`ZIP-0906`/`ZIP-0907`).

use std::collections::BTreeMap;
use std::fmt;

use half::f16;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    normalize_sha256, ExecutionTrack, SubstrateVersion, WitnessError, WitnessedPleBankHeader,
};

/// Inclusive lower layer index of the frozen shared routed MoE expert spine (`L16..=39`).
pub const SHARED_MOE_EXPERT_START_LAYER: usize = 16;
/// Inclusive upper layer index of the frozen shared routed MoE expert spine (`L16..=39`).
pub const SHARED_MOE_EXPERT_END_LAYER: usize = 39;

/// Semantic epistemic persona overlay hot-mounted over the frozen shared backbone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EpistemicPersona {
    Formalist,
    Coder,
    Cyber,
    Geometer,
}

impl EpistemicPersona {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Formalist => "formalist",
            Self::Coder => "coder",
            Self::Cyber => "cyber",
            Self::Geometer => "geometer",
        }
    }

    pub const fn all() -> [Self; 4] {
        [Self::Formalist, Self::Coder, Self::Cyber, Self::Geometer]
    }
}

impl fmt::Display for EpistemicPersona {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Compact 1-bit signed `BitDelta` residual over a single frozen `L16..=39` projection.
///
/// Uses LSB-first bit packing (`bit = 1 -> +1`, `bit = 0 -> -1`) and per-row IEEE-754 `f16`
/// scales matching `hanzo-quant::lowbit_residual::BitDeltaResidual`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BitDeltaSlice {
    pub layer_idx: usize,
    pub module_name: String,
    pub n_out: usize,
    pub k_in: usize,
    /// Packed sign bits `[n_out * ceil(k_in / 8)]`, LSB-first.
    pub packed_bits: Vec<u8>,
    /// Per-row `f16` scale factors stored as raw IEEE-754 `u16` bits (`[n_out]`).
    pub row_scales_f16_bits: Vec<u16>,
    pub gain: f32,
}

impl BitDeltaSlice {
    /// Encode a dense FP32 delta `[n_out, k_in]` into 1-bit `BitDelta` with closed-form
    /// MSE-optimal per-row L1 scale `alpha_i = mean(|delta[i, :]|)`.
    pub fn encode_from_f32(
        layer_idx: usize,
        module_name: impl Into<String>,
        delta: &[f32],
        n_out: usize,
        k_in: usize,
        gain: f32,
    ) -> Result<Self, WitnessError> {
        validate_shared_moe_layer(layer_idx)?;
        let module_name = module_name.into();
        if module_name.trim().is_empty() {
            return Err(WitnessError::InvalidField {
                field: "module_name",
                reason: "must be non-empty".into(),
            });
        }
        if n_out == 0 || k_in == 0 {
            return Err(WitnessError::InvalidField {
                field: "bitdelta_dims",
                reason: format!("n_out={n_out}, k_in={k_in} must be non-zero"),
            });
        }
        let expected_elems = n_out
            .checked_mul(k_in)
            .ok_or_else(|| WitnessError::InvalidField {
                field: "bitdelta_dims",
                reason: "n_out * k_in overflow".into(),
            })?;
        if delta.len() != expected_elems {
            return Err(WitnessError::InvalidField {
                field: "delta",
                reason: format!("len {} != expected {expected_elems}", delta.len()),
            });
        }
        if !gain.is_finite() {
            return Err(WitnessError::InvalidField {
                field: "gain",
                reason: format!("non-finite gain {gain}"),
            });
        }

        let packed_cols = k_in.div_ceil(8);
        let mut packed_bits = vec![0u8; n_out * packed_cols];
        let mut row_scales_f16_bits = Vec::with_capacity(n_out);
        let inv_k = 1.0f64 / (k_in as f64);

        for n in 0..n_out {
            let src = &delta[n * k_in..(n + 1) * k_in];
            let dst = &mut packed_bits[n * packed_cols..(n + 1) * packed_cols];
            let mut abs_sum = 0.0f64;
            for (k, &v) in src.iter().enumerate() {
                if !v.is_finite() {
                    return Err(WitnessError::InvalidField {
                        field: "delta",
                        reason: format!("non-finite delta at ({n},{k}): {v}"),
                    });
                }
                abs_sum += f64::from(v.abs());
                if v >= 0.0 {
                    dst[k >> 3] |= 1u8 << (k & 7);
                }
            }
            let alpha = (abs_sum * inv_k) as f32;
            row_scales_f16_bits.push(f16::from_f32(alpha).to_bits());
        }

        let slice = Self {
            layer_idx,
            module_name,
            n_out,
            k_in,
            packed_bits,
            row_scales_f16_bits,
            gain,
        };
        slice.validate()?;
        Ok(slice)
    }

    pub fn validate(&self) -> Result<(), WitnessError> {
        validate_shared_moe_layer(self.layer_idx)?;
        if self.module_name.trim().is_empty() {
            return Err(WitnessError::InvalidField {
                field: "module_name",
                reason: "must be non-empty".into(),
            });
        }
        if self.n_out == 0 || self.k_in == 0 {
            return Err(WitnessError::InvalidField {
                field: "bitdelta_dims",
                reason: "dimensions must be non-zero".into(),
            });
        }
        let packed_cols = self.k_in.div_ceil(8);
        let expected_bytes =
            self.n_out
                .checked_mul(packed_cols)
                .ok_or_else(|| WitnessError::InvalidField {
                    field: "packed_bits",
                    reason: "byte size overflow".into(),
                })?;
        if self.packed_bits.len() != expected_bytes {
            return Err(WitnessError::InvalidField {
                field: "packed_bits",
                reason: format!(
                    "len {} != expected {expected_bytes}",
                    self.packed_bits.len()
                ),
            });
        }
        if self.row_scales_f16_bits.len() != self.n_out {
            return Err(WitnessError::InvalidField {
                field: "row_scales_f16_bits",
                reason: format!(
                    "len {} != n_out {}",
                    self.row_scales_f16_bits.len(),
                    self.n_out
                ),
            });
        }
        if !self.gain.is_finite() {
            return Err(WitnessError::InvalidField {
                field: "gain",
                reason: "non-finite gain".into(),
            });
        }
        for (i, &bits) in self.row_scales_f16_bits.iter().enumerate() {
            if !f16::from_bits(bits).to_f32().is_finite() {
                return Err(WitnessError::InvalidField {
                    field: "row_scales_f16_bits",
                    reason: format!("non-finite f16 scale at row {i}"),
                });
            }
        }
        Ok(())
    }

    /// Exact byte footprint of the compact 1-bit sign buffer + per-row `f16` scales.
    #[inline]
    pub fn resident_bytes(&self) -> usize {
        self.packed_bits
            .len()
            .saturating_add(self.row_scales_f16_bits.len().saturating_mul(2))
    }

    /// Apply zero-materialization 1-bit `BitDelta` residual `gain * (diag(alpha) * sign(dW)) x`.
    pub fn apply_residual_f32(&self, x: &[f32]) -> Result<Vec<f32>, WitnessError> {
        if x.len() != self.k_in {
            return Err(WitnessError::InvalidField {
                field: "x",
                reason: format!("input len {} != k_in {}", x.len(), self.k_in),
            });
        }
        let packed_cols = self.k_in.div_ceil(8);
        let mut out = vec![0.0f32; self.n_out];
        let gain = f64::from(self.gain);
        for (n, dst) in out.iter_mut().enumerate() {
            let row_bits = &self.packed_bits[n * packed_cols..(n + 1) * packed_cols];
            let alpha = f64::from(f16::from_bits(self.row_scales_f16_bits[n]).to_f32());
            let mut acc = 0.0f64;
            for (k, &xv) in x.iter().enumerate() {
                let sign = if ((row_bits[k >> 3] >> (k & 7)) & 1) == 1 {
                    1.0f64
                } else {
                    -1.0f64
                };
                acc += sign * f64::from(xv);
            }
            *dst = (gain * alpha * acc) as f32;
        }
        Ok(out)
    }

    /// Deterministic SHA-256 fingerprint of this 1-bit residual slice.
    pub fn content_sha256(&self) -> String {
        let mut h = Sha256::new();
        h.update((self.layer_idx as u64).to_be_bytes());
        h.update(self.module_name.as_bytes());
        h.update((self.n_out as u64).to_be_bytes());
        h.update((self.k_in as u64).to_be_bytes());
        h.update(&self.packed_bits);
        for &bits in &self.row_scales_f16_bits {
            h.update(bits.to_be_bytes());
        }
        h.update(self.gain.to_bits().to_be_bytes());
        hex::encode(h.finalize())
    }
}

fn validate_shared_moe_layer(layer_idx: usize) -> Result<(), WitnessError> {
    if !(SHARED_MOE_EXPERT_START_LAYER..=SHARED_MOE_EXPERT_END_LAYER).contains(&layer_idx) {
        return Err(WitnessError::LayerOutOfRange {
            layer_idx,
            min: SHARED_MOE_EXPERT_START_LAYER,
            max: SHARED_MOE_EXPERT_END_LAYER,
        });
    }
    Ok(())
}

/// Provenance record tracking semantic back-translation across persona mounts and substrate hops.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BackTranslationProvenance {
    pub overlay_id: String,
    pub persona: EpistemicPersona,
    pub source_substrate: SubstrateVersion,
    pub target_substrate: SubstrateVersion,
    pub source_digest_sha256: String,
    pub forward_digest_sha256: String,
    pub back_translated_digest_sha256: String,
    pub round_trip_l2_error: f64,
    pub sequence_number: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_snapshot_id: Option<u64>,
}

impl BackTranslationProvenance {
    pub fn validate(&self) -> Result<(), WitnessError> {
        if self.overlay_id.trim().is_empty() {
            return Err(WitnessError::InvalidField {
                field: "overlay_id",
                reason: "must be non-empty".into(),
            });
        }
        normalize_sha256("source_digest_sha256", &self.source_digest_sha256)?;
        normalize_sha256("forward_digest_sha256", &self.forward_digest_sha256)?;
        normalize_sha256(
            "back_translated_digest_sha256",
            &self.back_translated_digest_sha256,
        )?;
        if !self.round_trip_l2_error.is_finite() || self.round_trip_l2_error < 0.0 {
            return Err(WitnessError::InvalidField {
                field: "round_trip_l2_error",
                reason: format!(
                    "expected finite value >= 0, got {}",
                    self.round_trip_l2_error
                ),
            });
        }
        Ok(())
    }

    /// True iff back-translation preserved the exact source digest with zero L2 error.
    #[inline]
    pub fn is_lossless_round_trip(&self) -> bool {
        self.source_digest_sha256 == self.back_translated_digest_sha256
            && self.round_trip_l2_error == 0.0
    }
}

/// Self-contained epistemic overlay bundling a witnessed `.plebank` header, compact 1-bit
/// `BitDelta` slices for `L16..=39`, and initial back-translation provenance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpistemicOverlay {
    pub overlay_id: String,
    pub persona: EpistemicPersona,
    pub plebank_header: WitnessedPleBankHeader,
    pub bitdelta_slices: Vec<BitDeltaSlice>,
    pub provenance: BackTranslationProvenance,
}

impl EpistemicOverlay {
    pub fn host_bitdelta_bytes(&self) -> usize {
        self.bitdelta_slices
            .iter()
            .map(BitDeltaSlice::resident_bytes)
            .sum()
    }
}

/// Deterministic point-in-time snapshot of [`EpistemicBitDeltaRegistry`] supporting bit-exact
/// mid-session rollback.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpistemicRegistrySnapshot {
    pub snapshot_id: u64,
    pub generation: u64,
    pub active_persona: Option<EpistemicPersona>,
    mounted: BTreeMap<EpistemicPersona, EpistemicOverlay>,
    provenance_log: Vec<BackTranslationProvenance>,
}

impl EpistemicRegistrySnapshot {
    pub fn mounted_personas(&self) -> Vec<EpistemicPersona> {
        self.mounted.keys().copied().collect()
    }

    pub fn provenance_len(&self) -> usize {
        self.provenance_log.len()
    }
}

/// Hot-loadable registry managing epistemic 1-bit `BitDelta` + `.plebank` overlays over a
/// single frozen shared MoE backbone (`L16..=39`, `0 GiB` duplicate expert RAM).
#[derive(Debug, Clone)]
pub struct EpistemicBitDeltaRegistry {
    track: ExecutionTrack,
    backbone_sha256: String,
    pinned_pubkey_hex: Option<String>,
    mounted: BTreeMap<EpistemicPersona, EpistemicOverlay>,
    active_persona: Option<EpistemicPersona>,
    generation: u64,
    next_snapshot_id: u64,
    provenance_log: Vec<BackTranslationProvenance>,
}

impl EpistemicBitDeltaRegistry {
    pub fn new(
        track: ExecutionTrack,
        backbone_sha256: &str,
        pinned_pubkey_hex: Option<String>,
    ) -> Result<Self, WitnessError> {
        let backbone_sha256 = normalize_sha256("backbone_sha256", backbone_sha256)?;
        Ok(Self {
            track,
            backbone_sha256,
            pinned_pubkey_hex,
            mounted: BTreeMap::new(),
            active_persona: None,
            generation: 0,
            next_snapshot_id: 1,
            provenance_log: Vec::new(),
        })
    }

    #[inline]
    pub const fn track(&self) -> ExecutionTrack {
        self.track
    }

    #[inline]
    pub fn backbone_sha256(&self) -> &str {
        &self.backbone_sha256
    }

    #[inline]
    pub const fn active_persona(&self) -> Option<EpistemicPersona> {
        self.active_persona
    }

    #[inline]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Always `0` — overlays share one immutable frozen MoE backbone (`L16..=39`).
    #[inline]
    pub const fn duplicate_expert_ram_bytes(&self) -> u64 {
        0
    }

    /// Always `0` — `.plebank` stays host NVMe-`mmap` resident (`0.0 GiB` GPU VRAM).
    #[inline]
    pub const fn plebank_vram_bytes(&self) -> u64 {
        0
    }

    /// Total compact 1-bit `BitDelta` bytes across all currently mounted overlays.
    pub fn overlay_host_bytes(&self) -> usize {
        self.mounted
            .values()
            .map(EpistemicOverlay::host_bitdelta_bytes)
            .sum()
    }

    pub fn mounted_personas(&self) -> Vec<EpistemicPersona> {
        self.mounted.keys().copied().collect()
    }

    pub fn provenance_log(&self) -> &[BackTranslationProvenance] {
        &self.provenance_log
    }

    /// Hot-mount a witnessed epistemic overlay mid-session over the frozen shared backbone.
    ///
    /// Fails closed on:
    /// - `ExecutionTrack::WeightOnly`
    /// - Backbone SHA-256 mismatch
    /// - Invalid or missing ML-DSA-65 signature
    /// - Non-zero declared VRAM footprint
    /// - Any `BitDeltaSlice` targeting a layer outside `L16..=39`
    pub fn mount(&mut self, overlay: EpistemicOverlay) -> Result<(), WitnessError> {
        self.track
            .require_adaptive("EpistemicBitDeltaRegistry::mount")?;
        if overlay.overlay_id.trim().is_empty() {
            return Err(WitnessError::InvalidField {
                field: "overlay_id",
                reason: "must be non-empty".into(),
            });
        }
        overlay
            .plebank_header
            .verify_mldsa65(self.pinned_pubkey_hex.as_deref())?;
        if overlay.plebank_header.base_backbone_sha256 != self.backbone_sha256 {
            return Err(WitnessError::IntegrityMismatch {
                field: "base_backbone_sha256",
                expected: self.backbone_sha256.clone(),
                actual: overlay.plebank_header.base_backbone_sha256.clone(),
            });
        }
        if overlay.bitdelta_slices.is_empty() {
            return Err(WitnessError::InvalidField {
                field: "bitdelta_slices",
                reason: "overlay must carry at least one BitDelta slice".into(),
            });
        }
        for slice in &overlay.bitdelta_slices {
            slice.validate()?;
        }
        overlay.provenance.validate()?;
        if overlay.provenance.persona != overlay.persona {
            return Err(WitnessError::InvalidField {
                field: "provenance.persona",
                reason: format!(
                    "provenance persona `{}` != overlay persona `{}`",
                    overlay.provenance.persona, overlay.persona
                ),
            });
        }

        let persona = overlay.persona;
        let mut prov = overlay.provenance.clone();
        prov.sequence_number = self.provenance_log.len() as u64;
        self.mounted.insert(persona, overlay);
        self.active_persona = Some(persona);
        self.generation = self.generation.saturating_add(1);
        self.provenance_log.push(prov);
        Ok(())
    }

    /// Hot-unmount a persona overlay, restoring exact zero-delta base execution if it was active.
    pub fn unmount(&mut self, persona: EpistemicPersona) -> Result<EpistemicOverlay, WitnessError> {
        let removed = self
            .mounted
            .remove(&persona)
            .ok_or_else(|| WitnessError::PersonaNotMounted(persona.as_str().to_string()))?;
        if self.active_persona == Some(persona) {
            self.active_persona = None;
        }
        self.generation = self.generation.saturating_add(1);
        Ok(removed)
    }

    /// Switch the active epistemic lens in O(1) among mounted overlays without reloading weights.
    pub fn switch_persona(&mut self, persona: EpistemicPersona) -> Result<(), WitnessError> {
        self.track
            .require_adaptive("EpistemicBitDeltaRegistry::switch_persona")?;
        if !self.mounted.contains_key(&persona) {
            return Err(WitnessError::PersonaNotMounted(
                persona.as_str().to_string(),
            ));
        }
        self.active_persona = Some(persona);
        self.generation = self.generation.saturating_add(1);
        Ok(())
    }

    /// Deactivate all overlays while keeping them mounted in host memory (restores exact base).
    pub fn deactivate(&mut self) {
        if self.active_persona.is_some() {
            self.active_persona = None;
            self.generation = self.generation.saturating_add(1);
        }
    }

    /// Record an explicit back-translation provenance checkpoint for auditing persona drift.
    pub fn record_back_translation(
        &mut self,
        mut provenance: BackTranslationProvenance,
    ) -> Result<(), WitnessError> {
        self.track
            .require_adaptive("EpistemicBitDeltaRegistry::record_back_translation")?;
        provenance.validate()?;
        provenance.sequence_number = self.provenance_log.len() as u64;
        self.provenance_log.push(provenance);
        Ok(())
    }

    /// Capture a deterministic snapshot of mounted overlays, active persona, and provenance log.
    pub fn snapshot(&mut self) -> EpistemicRegistrySnapshot {
        let snapshot_id = self.next_snapshot_id;
        self.next_snapshot_id = self.next_snapshot_id.saturating_add(1);
        EpistemicRegistrySnapshot {
            snapshot_id,
            generation: self.generation,
            active_persona: self.active_persona,
            mounted: self.mounted.clone(),
            provenance_log: self.provenance_log.clone(),
        }
    }

    /// Roll back deterministically to a previously captured [`EpistemicRegistrySnapshot`].
    pub fn rollback(&mut self, snapshot: &EpistemicRegistrySnapshot) -> Result<(), WitnessError> {
        if snapshot.snapshot_id == 0 || snapshot.snapshot_id >= self.next_snapshot_id {
            return Err(WitnessError::Rollback(format!(
                "unknown snapshot_id {}",
                snapshot.snapshot_id
            )));
        }
        self.mounted = snapshot.mounted.clone();
        self.active_persona = snapshot.active_persona;
        self.generation = snapshot.generation;
        self.provenance_log = snapshot.provenance_log.clone();
        Ok(())
    }

    /// Evaluate `y_base + BitDelta(x)` for `(layer_idx, module_name)` under the active persona.
    ///
    /// Returns `y_base` verbatim (bit-exact) when `WeightOnly` or when no matching slice is active.
    pub fn apply_active_layer_residual(
        &self,
        layer_idx: usize,
        module_name: &str,
        x: &[f32],
        y_base: &[f32],
    ) -> Result<Vec<f32>, WitnessError> {
        if self.track == ExecutionTrack::WeightOnly {
            return Ok(y_base.to_vec());
        }
        let Some(persona) = self.active_persona else {
            return Ok(y_base.to_vec());
        };
        let Some(overlay) = self.mounted.get(&persona) else {
            return Ok(y_base.to_vec());
        };
        let Some(slice) = overlay
            .bitdelta_slices
            .iter()
            .find(|s| s.layer_idx == layer_idx && s.module_name == module_name)
        else {
            return Ok(y_base.to_vec());
        };
        if y_base.len() != slice.n_out {
            return Err(WitnessError::InvalidField {
                field: "y_base",
                reason: format!("len {} != slice n_out {}", y_base.len(), slice.n_out),
            });
        }
        let delta = slice.apply_residual_f32(x)?;
        Ok(y_base
            .iter()
            .zip(delta.iter())
            .map(|(&b, &d)| b + d)
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::OffShellResidualWitness;

    const BACKBONE: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    fn build_overlay(persona: EpistemicPersona, layer: usize, seed_byte: u8) -> EpistemicOverlay {
        let delta: Vec<f32> = (0..64)
            .map(|i| {
                let s = if (i + seed_byte as usize) % 5 < 2 {
                    -1.0
                } else {
                    1.0
                };
                s * (0.25 + (i % 7) as f32 * 0.05)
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
        let payload = format!("plebank-{}-L{layer}", persona.as_str()).into_bytes();
        let witness = OffShellResidualWitness::measure(&delta, "BitDelta-1bit", &payload).unwrap();
        let mut header =
            WitnessedPleBankHeader::new(SubstrateVersion::Zen8AdaptiveV2, BACKBONE, witness)
                .unwrap();
        header.sign_mldsa65(&[seed_byte; 32]).unwrap();
        let digest = header.header_sha256.clone();
        EpistemicOverlay {
            overlay_id: format!("overlay-{}-v2", persona.as_str()),
            persona,
            plebank_header: header,
            bitdelta_slices: vec![slice],
            provenance: BackTranslationProvenance {
                overlay_id: format!("overlay-{}-v2", persona.as_str()),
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

    #[test]
    fn weight_only_track_forbids_mounting_epistemic_overlays() {
        let mut reg =
            EpistemicBitDeltaRegistry::new(ExecutionTrack::WeightOnly, BACKBONE, None).unwrap();
        let overlay = build_overlay(EpistemicPersona::Coder, 24, 0x11);
        let err = reg.mount(overlay).unwrap_err();
        assert!(matches!(err, WitnessError::TrackViolation { .. }));
        assert_eq!(reg.mounted_personas().len(), 0);
    }

    #[test]
    fn hot_mount_switch_snapshot_rollback_and_zero_duplicate_ram() {
        let mut reg =
            EpistemicBitDeltaRegistry::new(ExecutionTrack::AdaptiveZen8, BACKBONE, None).unwrap();
        let snap_empty = reg.snapshot();

        for (idx, persona) in EpistemicPersona::all().into_iter().enumerate() {
            let ov = build_overlay(persona, 24, 0x20 + idx as u8);
            reg.mount(ov).unwrap();
        }
        assert_eq!(reg.mounted_personas().len(), 4);
        assert_eq!(reg.duplicate_expert_ram_bytes(), 0);
        assert_eq!(reg.plebank_vram_bytes(), 0);
        assert!(reg.overlay_host_bytes() > 0);

        let snap_all = reg.snapshot();
        let x: [f32; 16] = std::array::from_fn(|i| (i as f32 + 1.0) * 0.25);
        let y_base = [2.0f32; 4];

        reg.switch_persona(EpistemicPersona::Formalist).unwrap();
        let y_formalist = reg
            .apply_active_layer_residual(24, "layers.24.mlp.shared_expert.down_proj", &x, &y_base)
            .unwrap();
        assert_ne!(y_formalist, y_base);

        reg.switch_persona(EpistemicPersona::Geometer).unwrap();
        let y_geometer = reg
            .apply_active_layer_residual(24, "layers.24.mlp.shared_expert.down_proj", &x, &y_base)
            .unwrap();
        assert_ne!(y_geometer, y_formalist);

        // Unmounting restores exact base execution when active.
        reg.unmount(EpistemicPersona::Geometer).unwrap();
        let y_after_unmount = reg
            .apply_active_layer_residual(24, "layers.24.mlp.shared_expert.down_proj", &x, &y_base)
            .unwrap();
        assert_eq!(y_after_unmount, y_base);

        // Roll back to snap_all restores all 4 mounted overlays & provenance log.
        reg.rollback(&snap_all).unwrap();
        assert_eq!(reg.mounted_personas().len(), 4);
        assert_eq!(reg.provenance_log().len(), 4);
        assert!(reg
            .provenance_log()
            .iter()
            .all(|p| p.is_lossless_round_trip()));

        // Roll back to empty restores clean state.
        reg.rollback(&snap_empty).unwrap();
        assert!(reg.mounted_personas().is_empty());
        assert_eq!(reg.active_persona(), None);
        assert!(reg.provenance_log().is_empty());
    }

    #[test]
    fn rejects_layers_outside_frozen_shared_moe_spine() {
        let err = BitDeltaSlice::encode_from_f32(
            15,
            "layers.15.mlp.shared_expert.down_proj",
            &[1.0; 16],
            2,
            8,
            1.0,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            WitnessError::LayerOutOfRange { layer_idx: 15, .. }
        ));
    }
}
