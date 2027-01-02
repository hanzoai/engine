// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hot-loadable [`EpistemicBitDeltaRegistry`] mounting 1-bit `BitDelta` + witnessed `.plebank`
//! semantic overlays (`Formalist`, `Coder`, `Cyber`, `Geometer` per `ZIP-0908`) mid-session over
//! a frozen shared MoE backbone (`L16..=39`, `0 GiB` duplicate expert RAM, `HIP-1518`/`HIP-1519`)
//! with deterministic snapshot/rollback and back-translation provenance tracking (`ZIP-0906`/`ZIP-0907`).

use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use half::f16;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    normalize_sha256, ContradictionWitness, DegeneracyCheckInput, ExecutionTrack,
    K0VerificationReport, K0Verifier, KnowledgeGraph, KnowledgeObject, QuantizationFormat,
    SubstrateVersion, TypedTenGateCertificate, WitnessError, WitnessedPleBankHeader,
};

/// Domain separator for canonical registry `state_root_sha256` computation (`alpha(R_t) = X_t`).
const REGISTRY_STATE_ROOT_DOMAIN: &[u8] = b"HANZO_ZEN8_REGISTRY_STATE_ROOT_V1";
/// Schema version for durable on-disk registry snapshots.
const DURABLE_STATE_SCHEMA_VERSION: &str = "1.0.0";

fn push_len_prefixed(h: &mut Sha256, bytes: &[u8]) {
    h.update((bytes.len() as u64).to_be_bytes());
    h.update(bytes);
}

#[allow(clippy::too_many_arguments)]
fn compute_state_root_sha256(
    track: ExecutionTrack,
    backbone_sha256: &str,
    generation: u64,
    active_persona: Option<EpistemicPersona>,
    mounted: &BTreeMap<EpistemicPersona, EpistemicOverlay>,
    provenance_log: &[BackTranslationProvenance],
    knowledge_graph: &KnowledgeGraph,
) -> String {
    let mut h = Sha256::new();
    push_len_prefixed(&mut h, REGISTRY_STATE_ROOT_DOMAIN);
    push_len_prefixed(&mut h, track.as_str().as_bytes());
    push_len_prefixed(&mut h, backbone_sha256.as_bytes());
    h.update(generation.to_be_bytes());
    match active_persona {
        Some(p) => {
            h.update([1u8]);
            push_len_prefixed(&mut h, p.as_str().as_bytes());
        }
        None => h.update([0u8]),
    }

    h.update((mounted.len() as u64).to_be_bytes());
    for (persona, overlay) in mounted {
        push_len_prefixed(&mut h, persona.as_str().as_bytes());
        push_len_prefixed(&mut h, overlay.overlay_id.as_bytes());
        push_len_prefixed(&mut h, overlay.plebank_header.header_sha256.as_bytes());
        h.update((overlay.bitdelta_slices.len() as u64).to_be_bytes());
        for slice in &overlay.bitdelta_slices {
            push_len_prefixed(&mut h, slice.content_sha256().as_bytes());
        }
    }

    h.update((provenance_log.len() as u64).to_be_bytes());
    for p in provenance_log {
        push_len_prefixed(&mut h, p.overlay_id.as_bytes());
        push_len_prefixed(&mut h, p.persona.as_str().as_bytes());
        push_len_prefixed(&mut h, p.source_digest_sha256.as_bytes());
        push_len_prefixed(&mut h, p.forward_digest_sha256.as_bytes());
        push_len_prefixed(&mut h, p.back_translated_digest_sha256.as_bytes());
        let l2 = if p.round_trip_l2_error == 0.0 {
            0.0f64
        } else {
            p.round_trip_l2_error
        };
        h.update(l2.to_bits().to_be_bytes());
        h.update(p.sequence_number.to_be_bytes());
    }

    push_len_prefixed(&mut h, knowledge_graph.state_digest_sha256().as_bytes());
    hex::encode(h.finalize())
}

fn atomic_write_durable_json(
    path: &Path,
    state: &DurableRegistryState,
) -> Result<(), WitnessError> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("registry-state.json");
    let tmp_name = format!(
        ".{file_name}.tmp.{}.{}",
        std::process::id(),
        state.generation
    );
    let tmp_path = parent.join(tmp_name);
    let encoded = serde_json::to_vec_pretty(state)?;

    let write_result = (|| -> Result<(), WitnessError> {
        let mut tmp_file = File::create(&tmp_path)?;
        tmp_file.write_all(&encoded)?;
        tmp_file.sync_all()?;
        drop(tmp_file);
        fs::rename(&tmp_path, path)?;
        if let Ok(dir) = File::open(parent) {
            dir.sync_all()?;
        }
        Ok(())
    })();

    if write_result.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_result
}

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
/// mid-session rollback verified by `state_root_sha256`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpistemicRegistrySnapshot {
    pub snapshot_id: u64,
    pub generation: u64,
    pub state_root_sha256: String,
    pub active_persona: Option<EpistemicPersona>,
    mounted: BTreeMap<EpistemicPersona, EpistemicOverlay>,
    provenance_log: Vec<BackTranslationProvenance>,
    knowledge_graph: KnowledgeGraph,
}

impl EpistemicRegistrySnapshot {
    pub fn mounted_personas(&self) -> Vec<EpistemicPersona> {
        self.mounted.keys().copied().collect()
    }

    pub fn provenance_len(&self) -> usize {
        self.provenance_log.len()
    }

    pub fn knowledge_len(&self) -> usize {
        self.knowledge_graph.len()
    }
}

/// Durable on-disk representation of committed registry state persisted via atomic temp-write +
/// `fsync` + `rename` + parent-dir `fsync`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DurableRegistryState {
    pub schema_version: String,
    pub track: ExecutionTrack,
    pub backbone_sha256: String,
    pub generation: u64,
    pub state_root_sha256: String,
    pub active_persona: Option<EpistemicPersona>,
    pub mounted: BTreeMap<EpistemicPersona, EpistemicOverlay>,
    pub provenance_log: Vec<BackTranslationProvenance>,
    pub knowledge_graph: KnowledgeGraph,
}

/// Receipt emitted upon successful two-phase atomic commit (`R_t -> R_{t+1}`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommitReceipt {
    pub pre_commit_snapshot_id: u64,
    pub prev_state_root_sha256: String,
    pub new_state_root_sha256: String,
    pub generation: u64,
    pub admitted_knowledge_ids: Vec<String>,
    pub mounted_personas: Vec<EpistemicPersona>,
    pub k0_reports: Vec<K0VerificationReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub durable_path: Option<PathBuf>,
}

/// Receipt emitted upon verified atomic rollback to a prior snapshot `R_t`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RollbackReceipt {
    pub snapshot_id: u64,
    pub from_state_root_sha256: String,
    pub restored_state_root_sha256: String,
    pub generation: u64,
    pub exact_root_verified: bool,
}

/// Receipt emitted upon retracting a belief and its transitive dependents.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetractionReceipt {
    pub root_object_id: String,
    pub retracted_object_ids: Vec<String>,
    pub prev_state_root_sha256: String,
    pub new_state_root_sha256: String,
    pub generation: u64,
}

#[derive(Debug, Clone)]
struct StagedKnowledge {
    object: KnowledgeObject,
    matrix: Vec<f32>,
    rows: usize,
    cols: usize,
    format: QuantizationFormat,
    bf16_reference: Option<Vec<f32>>,
}

/// Atomic two-phase transaction over [`EpistemicBitDeltaRegistry`].
///
/// Staged knowledge objects and epistemic overlays are verified completely in Phase 1 against
/// an independent [`K0Verifier`] and [`TypedTenGateCertificate`] on a shadow state before any
/// durable write or in-memory state swap occurs. Dropping without committing aborts with zero
/// side effects.
#[derive(Debug)]
pub struct RegistryTransaction<'a> {
    registry: &'a mut EpistemicBitDeltaRegistry,
    base_state_root_sha256: String,
    staged_knowledge: Vec<StagedKnowledge>,
    staged_overlays: Vec<EpistemicOverlay>,
}

impl<'a> RegistryTransaction<'a> {
    #[inline]
    pub fn base_state_root_sha256(&self) -> &str {
        &self.base_state_root_sha256
    }

    #[inline]
    pub fn staged_knowledge_count(&self) -> usize {
        self.staged_knowledge.len()
    }

    #[inline]
    pub fn staged_overlay_count(&self) -> usize {
        self.staged_overlays.len()
    }

    /// Stage a typed [`KnowledgeObject`] with its pre-eval [`DegeneracyGate`] tensor sample.
    pub fn stage_knowledge(
        &mut self,
        object: KnowledgeObject,
        matrix: Vec<f32>,
        rows: usize,
        cols: usize,
        format: QuantizationFormat,
        bf16_reference: Option<Vec<f32>>,
    ) -> &mut Self {
        self.staged_knowledge.push(StagedKnowledge {
            object,
            matrix,
            rows,
            cols,
            format,
            bf16_reference,
        });
        self
    }

    /// Stage an [`EpistemicOverlay`] for atomic hot-mounting in this transaction.
    pub fn stage_overlay(&mut self, overlay: EpistemicOverlay) -> &mut Self {
        self.staged_overlays.push(overlay);
        self
    }

    /// Execute a runtime-only commit verified by `verifier` (`K_0`) and `gates`.
    /// For formal admission use [`crate::CertifiedRegistry`] which also checks the
    /// ten Lean predicates against evidence for the actual prepared transition.
    ///
    /// - **Phase 1 (Prepare & Verify):** Validates `ExecutionTrack`, all 10 mandatory gates,
    ///   independent `K_0` verification of every staged [`KnowledgeObject`], overlay signatures,
    ///   backbone match, `L16..=39` bounds, and dependency closure on a shadow clone. Computes
    ///   canonical `state_root_sha256` and, if configured, performs
    ///   atomic temp-write + `fsync` + `rename` + parent-dir `fsync`.
    /// - **Phase 2 (Atomic Swap):** Captures a pre-commit snapshot for `rollback_to`, atomically
    ///   swaps shadow state into the registry, and verifies `state_root_sha256` equality.
    pub fn commit_with_k0<V: K0Verifier>(
        self,
        verifier: &V,
        gates: &TypedTenGateCertificate,
    ) -> Result<CommitReceipt, WitnessError> {
        self.commit_checked(verifier, gates, |_, _, _, _| Ok(()))
            .map(|(receipt, ())| receipt)
    }

    /// Bind the pre-evaluation inputs which do not all survive in the final state
    /// (e.g. two overlay updates to the same persona and the original tensor values).
    pub(crate) fn inputs_sha256(&self) -> Result<String, WitnessError> {
        let mut h = Sha256::new();
        push_len_prefixed(&mut h, b"HANZO_ZEN8_STAGED_INPUTS_V1");
        h.update((self.staged_knowledge.len() as u64).to_be_bytes());
        for staged in &self.staged_knowledge {
            push_len_prefixed(&mut h, staged.object.object_id.as_bytes());
            // The signed semantic ID deliberately excludes the signature envelope.
            push_len_prefixed(&mut h, &serde_json::to_vec(&staged.object.sigma)?);
            h.update((staged.rows as u64).to_be_bytes());
            h.update((staged.cols as u64).to_be_bytes());
            push_len_prefixed(&mut h, staged.format.as_str().as_bytes());
            for values in [Some(&staged.matrix), staged.bf16_reference.as_ref()] {
                h.update([u8::from(values.is_some())]);
                if let Some(values) = values {
                    h.update((values.len() as u64).to_be_bytes());
                    for value in values {
                        h.update(value.to_be_bytes());
                    }
                }
            }
        }
        push_len_prefixed(&mut h, &serde_json::to_vec(&self.staged_overlays)?);
        Ok(hex::encode(h.finalize()))
    }

    pub(crate) fn commit_checked<V: K0Verifier, T>(
        self,
        verifier: &V,
        gates: &TypedTenGateCertificate,
        check: impl FnOnce(&str, &str, &KnowledgeGraph, &[String]) -> Result<T, WitnessError>,
    ) -> Result<(CommitReceipt, T), WitnessError> {
        self.registry
            .track
            .require_adaptive("RegistryTransaction::commit_with_k0")?;
        if self.staged_knowledge.is_empty() && self.staged_overlays.is_empty() {
            return Err(WitnessError::TransactionFailed(
                "cannot commit empty transaction (stage at least one knowledge object or overlay)"
                    .into(),
            ));
        }

        // Phase 1a: Enforce all 10 mandatory named gates fail-closed.
        gates.verify_all_ten()?;

        // Phase 1b: Independently verify every staged knowledge object through K_0.
        let mut k0_reports = Vec::with_capacity(self.staged_knowledge.len());
        for staged in &self.staged_knowledge {
            let deg_in = DegeneracyCheckInput {
                matrix: &staged.matrix,
                rows: staged.rows,
                cols: staged.cols,
                format: staged.format,
                bf16_reference: staged.bf16_reference.as_deref(),
            };
            let report = verifier.verify_knowledge_admission(&staged.object, gates, &deg_in)?;
            k0_reports.push(report);
        }

        // Phase 1c: Apply all staged mutations onto an isolated shadow state.
        let mut shadow_mounted = self.registry.mounted.clone();
        let mut shadow_active = self.registry.active_persona;
        let mut shadow_gen = self.registry.generation;
        let mut shadow_prov = self.registry.provenance_log.clone();
        let mut shadow_kg = self.registry.knowledge_graph.clone();

        let mut admitted_knowledge_ids = Vec::with_capacity(self.staged_knowledge.len());
        for staged in self.staged_knowledge {
            let id = shadow_kg.admit(staged.object)?;
            admitted_knowledge_ids.push(id);
            shadow_gen = shadow_gen.saturating_add(1);
        }

        let mut mounted_personas = Vec::with_capacity(self.staged_overlays.len());
        for overlay in self.staged_overlays {
            validate_overlay_for_registry(
                &overlay,
                &self.registry.backbone_sha256,
                self.registry.pinned_pubkey_hex.as_deref(),
            )?;
            let persona = overlay.persona;
            let mut prov = overlay.provenance.clone();
            prov.sequence_number = shadow_prov.len() as u64;
            shadow_mounted.insert(persona, overlay);
            shadow_active = Some(persona);
            shadow_gen = shadow_gen.saturating_add(1);
            shadow_prov.push(prov);
            mounted_personas.push(persona);
        }

        let new_state_root_sha256 = compute_state_root_sha256(
            self.registry.track,
            &self.registry.backbone_sha256,
            shadow_gen,
            shadow_active,
            &shadow_mounted,
            &shadow_prov,
            &shadow_kg,
        );

        // The reviewer sees the actual prepared roots, before any disk or registry mutation.
        let approval = check(
            &self.base_state_root_sha256,
            &new_state_root_sha256,
            &shadow_kg,
            &admitted_knowledge_ids,
        )?;

        // Phase 1d: Optional durable atomic persistence (write tmp -> fsync -> rename -> dir fsync)
        // BEFORE mutating in-memory state.
        let durable_path = self.registry.durable_state_path.clone();
        if let Some(ref path) = durable_path {
            let durable = DurableRegistryState {
                schema_version: DURABLE_STATE_SCHEMA_VERSION.to_string(),
                track: self.registry.track,
                backbone_sha256: self.registry.backbone_sha256.clone(),
                generation: shadow_gen,
                state_root_sha256: new_state_root_sha256.clone(),
                active_persona: shadow_active,
                mounted: shadow_mounted.clone(),
                provenance_log: shadow_prov.clone(),
                knowledge_graph: shadow_kg.clone(),
            };
            atomic_write_durable_json(path, &durable)?;
        }

        // Phase 2: Capture pre-commit snapshot for verified rollback and atomically swap state.
        let pre_snap = self.registry.snapshot();
        self.registry.mounted = shadow_mounted;
        self.registry.active_persona = shadow_active;
        self.registry.generation = shadow_gen;
        self.registry.provenance_log = shadow_prov;
        self.registry.knowledge_graph = shadow_kg;

        let committed_root = self.registry.state_root_sha256();
        if committed_root != new_state_root_sha256 {
            return Err(WitnessError::IntegrityMismatch {
                field: "state_root_sha256",
                expected: new_state_root_sha256,
                actual: committed_root,
            });
        }

        Ok((
            CommitReceipt {
                pre_commit_snapshot_id: pre_snap.snapshot_id,
                prev_state_root_sha256: self.base_state_root_sha256,
                new_state_root_sha256: committed_root,
                generation: self.registry.generation,
                admitted_knowledge_ids,
                mounted_personas,
                k0_reports,
                durable_path,
            },
            approval,
        ))
    }
}

fn validate_overlay_for_registry(
    overlay: &EpistemicOverlay,
    backbone_sha256: &str,
    pinned_pubkey_hex: Option<&str>,
) -> Result<(), WitnessError> {
    if overlay.overlay_id.trim().is_empty() {
        return Err(WitnessError::InvalidField {
            field: "overlay_id",
            reason: "must be non-empty".into(),
        });
    }
    overlay.plebank_header.verify_mldsa65(pinned_pubkey_hex)?;
    if overlay.plebank_header.base_backbone_sha256 != backbone_sha256 {
        return Err(WitnessError::IntegrityMismatch {
            field: "base_backbone_sha256",
            expected: backbone_sha256.to_string(),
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
    Ok(())
}

/// Hot-loadable registry managing epistemic 1-bit `BitDelta` + `.plebank` overlays and the
/// append-only [`KnowledgeGraph`] over a single frozen shared MoE backbone (`L16..=39`, `0 GiB`
/// duplicate expert RAM).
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
    knowledge_graph: KnowledgeGraph,
    snapshots: BTreeMap<u64, EpistemicRegistrySnapshot>,
    durable_state_path: Option<PathBuf>,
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
            knowledge_graph: KnowledgeGraph::new(),
            snapshots: BTreeMap::new(),
            durable_state_path: None,
        })
    }

    /// Configure an optional durable state file persisted via atomic write + `fsync` + `rename`
    /// on every committed transaction, retraction, or verified rollback.
    pub fn with_durable_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.durable_state_path = Some(path.into());
        self
    }

    pub fn set_durable_path(&mut self, path: Option<PathBuf>) {
        self.durable_state_path = path;
    }

    #[inline]
    pub fn durable_path(&self) -> Option<&Path> {
        self.durable_state_path.as_deref()
    }

    /// Load and verify a durable registry snapshot written to disk.
    pub fn load_durable_state(
        path: impl AsRef<Path>,
    ) -> Result<DurableRegistryState, WitnessError> {
        let bytes = fs::read(path.as_ref())?;
        let state: DurableRegistryState = serde_json::from_slice(&bytes)?;
        let recomputed = compute_state_root_sha256(
            state.track,
            &state.backbone_sha256,
            state.generation,
            state.active_persona,
            &state.mounted,
            &state.provenance_log,
            &state.knowledge_graph,
        );
        if state.state_root_sha256 != recomputed {
            return Err(WitnessError::IntegrityMismatch {
                field: "durable.state_root_sha256",
                expected: recomputed,
                actual: state.state_root_sha256,
            });
        }
        Ok(state)
    }

    #[inline]
    pub fn knowledge_graph(&self) -> &KnowledgeGraph {
        &self.knowledge_graph
    }

    /// Canonical deterministic SHA-256 state root `alpha(R_t) = X_t` binding track, backbone,
    /// generation, mounted overlays, provenance log, and the append-only [`KnowledgeGraph`].
    pub fn state_root_sha256(&self) -> String {
        compute_state_root_sha256(
            self.track,
            &self.backbone_sha256,
            self.generation,
            self.active_persona,
            &self.mounted,
            &self.provenance_log,
            &self.knowledge_graph,
        )
    }

    /// Begin an atomic two-phase [`RegistryTransaction`] (`R_t -> R_{t+1}`).
    pub fn begin_tx(&mut self) -> RegistryTransaction<'_> {
        let base_state_root_sha256 = self.state_root_sha256();
        RegistryTransaction {
            registry: self,
            base_state_root_sha256,
            staged_knowledge: Vec::new(),
            staged_overlays: Vec::new(),
        }
    }

    /// Non-dogmatic belief retraction inside the registry: preserves full append-only provenance
    /// while retracting `object_id` and all transitively dependent beliefs, advancing
    /// `state_root_sha256` atomically.
    pub fn retract_knowledge(
        &mut self,
        object_id: &str,
        contradiction_witness: ContradictionWitness,
    ) -> Result<RetractionReceipt, WitnessError> {
        self.track
            .require_adaptive("EpistemicBitDeltaRegistry::retract_knowledge")?;
        let prev_state_root_sha256 = self.state_root_sha256();
        let mut shadow_kg = self.knowledge_graph.clone();
        let retracted_object_ids = shadow_kg.retract(object_id, contradiction_witness)?;
        let next_gen = self.generation.saturating_add(1);
        let new_state_root_sha256 = compute_state_root_sha256(
            self.track,
            &self.backbone_sha256,
            next_gen,
            self.active_persona,
            &self.mounted,
            &self.provenance_log,
            &shadow_kg,
        );

        if let Some(ref path) = self.durable_state_path {
            let durable = DurableRegistryState {
                schema_version: DURABLE_STATE_SCHEMA_VERSION.to_string(),
                track: self.track,
                backbone_sha256: self.backbone_sha256.clone(),
                generation: next_gen,
                state_root_sha256: new_state_root_sha256.clone(),
                active_persona: self.active_persona,
                mounted: self.mounted.clone(),
                provenance_log: self.provenance_log.clone(),
                knowledge_graph: shadow_kg.clone(),
            };
            atomic_write_durable_json(path, &durable)?;
        }

        self.knowledge_graph = shadow_kg;
        self.generation = next_gen;

        Ok(RetractionReceipt {
            root_object_id: object_id.to_string(),
            retracted_object_ids,
            prev_state_root_sha256,
            new_state_root_sha256,
            generation: self.generation,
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
        validate_overlay_for_registry(
            &overlay,
            &self.backbone_sha256,
            self.pinned_pubkey_hex.as_deref(),
        )?;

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

    /// Capture a deterministic snapshot of mounted overlays, active persona, provenance log,
    /// and [`KnowledgeGraph`], storing it internally for [`Self::rollback_to`].
    pub fn snapshot(&mut self) -> EpistemicRegistrySnapshot {
        let snapshot_id = self.next_snapshot_id;
        self.next_snapshot_id = self.next_snapshot_id.saturating_add(1);
        let snap = EpistemicRegistrySnapshot {
            snapshot_id,
            generation: self.generation,
            state_root_sha256: self.state_root_sha256(),
            active_persona: self.active_persona,
            mounted: self.mounted.clone(),
            provenance_log: self.provenance_log.clone(),
            knowledge_graph: self.knowledge_graph.clone(),
        };
        self.snapshots.insert(snapshot_id, snap.clone());
        snap
    }

    /// The certified path permits only backwards restoration within the current
    /// history. Consume the restored checkpoint and discard its descendants
    /// only after restoration (including durable persistence) succeeds.
    pub(crate) fn rollback_branch(&mut self, id: u64) -> Result<RollbackReceipt, WitnessError> {
        let receipt = self.rollback_to(id)?;
        self.snapshots.split_off(&id);
        Ok(receipt)
    }

    /// Roll back deterministically to a previously captured [`EpistemicRegistrySnapshot`],
    /// verifying exact `state_root_sha256` equality with the captured safe state.
    pub fn rollback(&mut self, snapshot: &EpistemicRegistrySnapshot) -> Result<(), WitnessError> {
        if snapshot.snapshot_id == 0 || snapshot.snapshot_id >= self.next_snapshot_id {
            return Err(WitnessError::Rollback(format!(
                "unknown snapshot_id {}",
                snapshot.snapshot_id
            )));
        }
        let expected_root = compute_state_root_sha256(
            self.track,
            &self.backbone_sha256,
            snapshot.generation,
            snapshot.active_persona,
            &snapshot.mounted,
            &snapshot.provenance_log,
            &snapshot.knowledge_graph,
        );
        if expected_root != snapshot.state_root_sha256 {
            return Err(WitnessError::IntegrityMismatch {
                field: "snapshot.state_root_sha256",
                expected: snapshot.state_root_sha256.clone(),
                actual: expected_root,
            });
        }

        if let Some(ref path) = self.durable_state_path {
            let durable = DurableRegistryState {
                schema_version: DURABLE_STATE_SCHEMA_VERSION.to_string(),
                track: self.track,
                backbone_sha256: self.backbone_sha256.clone(),
                generation: snapshot.generation,
                state_root_sha256: snapshot.state_root_sha256.clone(),
                active_persona: snapshot.active_persona,
                mounted: snapshot.mounted.clone(),
                provenance_log: snapshot.provenance_log.clone(),
                knowledge_graph: snapshot.knowledge_graph.clone(),
            };
            atomic_write_durable_json(path, &durable)?;
        }

        self.mounted = snapshot.mounted.clone();
        self.active_persona = snapshot.active_persona;
        self.generation = snapshot.generation;
        self.provenance_log = snapshot.provenance_log.clone();
        self.knowledge_graph = snapshot.knowledge_graph.clone();

        let actual_root = self.state_root_sha256();
        if actual_root != snapshot.state_root_sha256 {
            return Err(WitnessError::IntegrityMismatch {
                field: "rollback.state_root_sha256",
                expected: snapshot.state_root_sha256.clone(),
                actual: actual_root,
            });
        }
        Ok(())
    }

    /// Execute verified atomic rollback by `snapshot_id`, checking exact `state_root_sha256`
    /// equality with the prior safe state and atomically updating durable storage if configured.
    pub fn rollback_to(&mut self, snapshot_id: u64) -> Result<RollbackReceipt, WitnessError> {
        let snap =
            self.snapshots.get(&snapshot_id).cloned().ok_or_else(|| {
                WitnessError::Rollback(format!("unknown snapshot_id {snapshot_id}"))
            })?;
        let from_state_root_sha256 = self.state_root_sha256();
        self.rollback(&snap)?;
        let restored_state_root_sha256 = self.state_root_sha256();
        if restored_state_root_sha256 != snap.state_root_sha256 {
            return Err(WitnessError::IntegrityMismatch {
                field: "rollback_to.state_root_sha256",
                expected: snap.state_root_sha256,
                actual: restored_state_root_sha256,
            });
        }
        Ok(RollbackReceipt {
            snapshot_id,
            from_state_root_sha256,
            restored_state_root_sha256,
            generation: self.generation,
            exact_root_verified: true,
        })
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

    #[test]
    fn atomic_tx_commit_durable_persistence_and_verified_rollback_to() {
        use crate::{
            encode_exact_with_witness, mldsa65_verifying_key_hex_from_seed, Assumptions,
            DegeneracyGate, EpistemicStatus, GateCertificate, LogicalInstitution, Proposition,
            ProvenanceReceipt, RootKernelPin, StrictK0Verifier, WitnessPayload,
        };

        let seed = [0x61u8; 32];
        let pubkey = mldsa65_verifying_key_hex_from_seed(&seed);
        let verifier = StrictK0Verifier::new(
            RootKernelPin::canonical(),
            pubkey.clone(),
            DegeneracyGate::default(),
        )
        .unwrap();

        let dir = tempfile::tempdir().unwrap();
        let state_path = dir.path().join("registry_tx_state.json");
        let mut reg =
            EpistemicBitDeltaRegistry::new(ExecutionTrack::AdaptiveZen8, BACKBONE, Some(pubkey))
                .unwrap()
                .with_durable_path(state_path.clone());

        let r0 = reg.state_root_sha256();
        let (proj, wit) = encode_exact_with_witness(b"registry-tx-knowledge-payload");
        let mut obj = KnowledgeObject::new(
            Proposition {
                claim_id: "tx-claim-1".into(),
                statement: "Registry transactional knowledge admission".into(),
                formal_expr: "Admissible(R_t, R_{t+1})".into(),
                payload_sha256: wit.payload_sha256.clone(),
            },
            Assumptions::default(),
            WitnessPayload::ExactFiber {
                projection: proj,
                witness: wit,
            },
            ProvenanceReceipt {
                author_id: "registry-unit-test".into(),
                source_uri: "factory://hanzoai/engine".into(),
                parent_commit_digests: vec![BACKBONE.into()],
                created_epoch_s: 1_798_850_000,
                nonce_hex: "cafe".into(),
            },
            LogicalInstitution {
                institution_id: "lean4.14".into(),
                signature_system: "CIC".into(),
            },
            RootKernelPin::canonical(),
            EpistemicStatus::DeductivelyVerified,
        )
        .unwrap();
        obj.sign_mldsa65(&seed).unwrap();

        let g = |s: &str| GateCertificate::passed(&obj.object_id, s);
        let gates = TypedTenGateCertificate {
            g1_root_kernel_pin: g("g1"),
            g2_witness_reconstruction: g("g2"),
            g3_mldsa65_authenticity: g("g3"),
            g4_track_isolation: g("g4"),
            g5_degeneracy_gate: g("g5"),
            g6_provenance_lineage: g("g6"),
            g7_epistemic_consistency: g("g7"),
            g8_shared_backbone_invariance: g("g8"),
            g9_refinement_soundness: g("g9"),
            g10_atomic_rollback_readiness: g("g10"),
        };

        let mat: Vec<f32> = (0..16 * 32)
            .map(|i| {
                let r = (i / 32) as f64;
                let c = (i % 32) as f64;
                ((std::f64::consts::PI * (r + 0.5) * (c + 0.5) / 32.0).cos() * 0.8
                    + (r * 0.31 + c * 0.17).sin() * 0.2) as f32
            })
            .collect();
        let overlay = build_overlay(EpistemicPersona::Coder, 24, 0x61);

        let receipt = {
            let mut tx = reg.begin_tx();
            tx.stage_knowledge(
                obj.clone(),
                mat.clone(),
                16,
                32,
                QuantizationFormat::Ptq1_0,
                Some(mat),
            );
            tx.stage_overlay(overlay);
            tx.commit_with_k0(&verifier, &gates).unwrap()
        };
        assert_eq!(receipt.prev_state_root_sha256, r0);
        assert_ne!(receipt.new_state_root_sha256, r0);
        assert_eq!(reg.state_root_sha256(), receipt.new_state_root_sha256);

        let loaded = EpistemicBitDeltaRegistry::load_durable_state(&state_path).unwrap();
        assert_eq!(loaded.state_root_sha256, receipt.new_state_root_sha256);

        let rb = reg.rollback_to(receipt.pre_commit_snapshot_id).unwrap();
        assert!(rb.exact_root_verified);
        assert_eq!(rb.restored_state_root_sha256, r0);
        assert_eq!(reg.state_root_sha256(), r0);
    }
}
