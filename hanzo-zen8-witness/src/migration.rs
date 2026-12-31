// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Natural-transformation `.plebank` migration bridge (`migrate_plebank_v1_to_v2`).
//!
//! Implements the `ZIP-0909` (`substrate_chain_evolution`) upgrade path
//! (`zen7-ple2-v1` -> `zen8-adaptive-v2`) for `hanzo-engine` (`HIP-1518`/`HIP-1519`) as a
//! bit-exact natural transformation `eta: F_v1 => F_v2` satisfying:
//! - **Zero-loss round-trip:** `D_v2(eta(E_v1(x))) == x` (exact IEEE-754 `f32` bit preservation).
//! - **Naturality square:** for any entry morphism `f: X -> Y`,
//!   `D_v2(F_v2(f)(eta(E_v1(x)))) == D_v2(eta(F_v1(f)(E_v1(x)))) == f(x)`.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    ExecutionTrack, OffShellResidualWitness, SubstrateVersion, WitnessError, WitnessedPleBankHeader,
};

/// Single semantic entry stored in a `.plebank` residual bank.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemanticBankEntry {
    pub token_ngram_id: u64,
    pub key: String,
    pub residual: Vec<f32>,
    pub scale: f32,
}

impl SemanticBankEntry {
    /// Bit-exact equality over every `f32` lane (distinguishing bit patterns after canonicalization).
    pub fn bit_eq(&self, other: &Self) -> bool {
        self.token_ngram_id == other.token_ngram_id
            && self.key == other.key
            && self.scale.to_bits() == other.scale.to_bits()
            && self.residual.len() == other.residual.len()
            && self
                .residual
                .iter()
                .zip(other.residual.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
    }

    fn validate(&self) -> Result<(), WitnessError> {
        if self.key.is_empty() {
            return Err(WitnessError::InvalidField {
                field: "entry.key",
                reason: "must be non-empty".into(),
            });
        }
        if !self.scale.is_finite() {
            return Err(WitnessError::InvalidField {
                field: "entry.scale",
                reason: format!("non-finite scale {}", self.scale),
            });
        }
        for (i, &v) in self.residual.iter().enumerate() {
            if !v.is_finite() {
                return Err(WitnessError::InvalidField {
                    field: "entry.residual",
                    reason: format!("non-finite residual at index {i}: {v}"),
                });
            }
        }
        Ok(())
    }
}

/// Ordered semantic payload carried across substrates (`x` in `D_v2(eta(E_v1(x))) == x`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemanticPayload {
    pub entries: Vec<SemanticBankEntry>,
}

impl SemanticPayload {
    pub fn bit_eq(&self, other: &Self) -> bool {
        self.entries.len() == other.entries.len()
            && self
                .entries
                .iter()
                .zip(other.entries.iter())
                .all(|(a, b)| a.bit_eq(b))
    }

    pub fn validate(&self) -> Result<(), WitnessError> {
        for entry in &self.entries {
            entry.validate()?;
        }
        Ok(())
    }

    fn flatten_residuals(&self) -> Vec<f32> {
        let cap: usize = self.entries.iter().map(|e| e.residual.len()).sum();
        let mut flat = Vec::with_capacity(cap);
        for entry in &self.entries {
            flat.extend_from_slice(&entry.residual);
        }
        flat
    }
}

/// Deterministic binary wire format storing exact IEEE-754 `f32` bit patterns with zero
/// decimal-rounding drift.
fn encode_entries_binary(payload: &SemanticPayload) -> Result<Vec<u8>, WitnessError> {
    payload.validate()?;
    let mut out = Vec::new();
    out.extend_from_slice(b"PLEENT01");
    out.extend_from_slice(&(payload.entries.len() as u64).to_le_bytes());
    for entry in &payload.entries {
        out.extend_from_slice(&entry.token_ngram_id.to_le_bytes());
        let key_bytes = entry.key.as_bytes();
        out.extend_from_slice(&(key_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(key_bytes);
        out.extend_from_slice(&entry.scale.to_bits().to_le_bytes());
        out.extend_from_slice(&(entry.residual.len() as u32).to_le_bytes());
        for &v in &entry.residual {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    Ok(out)
}

fn decode_entries_binary(bytes: &[u8]) -> Result<SemanticPayload, WitnessError> {
    if bytes.len() < 16 || &bytes[0..8] != b"PLEENT01" {
        return Err(WitnessError::ContainerFormat(
            "invalid semantic entry payload framing".into(),
        ));
    }
    let mut cursor = 8usize;
    fn take<'a>(buf: &'a [u8], cur: &mut usize, n: usize) -> Result<&'a [u8], WitnessError> {
        let end = cur
            .checked_add(n)
            .ok_or_else(|| WitnessError::ContainerFormat("payload offset overflow".into()))?;
        if end > buf.len() {
            return Err(WitnessError::ContainerFormat(
                "unexpected EOF decoding semantic entries".into(),
            ));
        }
        let slice = &buf[*cur..end];
        *cur = end;
        Ok(slice)
    }

    let count = u64::from_le_bytes(take(bytes, &mut cursor, 8)?.try_into().unwrap()) as usize;
    let mut entries = Vec::with_capacity(count.min(1024));
    for _ in 0..count {
        let token_ngram_id = u64::from_le_bytes(take(bytes, &mut cursor, 8)?.try_into().unwrap());
        let key_len = u32::from_le_bytes(take(bytes, &mut cursor, 4)?.try_into().unwrap()) as usize;
        let key = std::str::from_utf8(take(bytes, &mut cursor, key_len)?)
            .map_err(|e| WitnessError::ContainerFormat(format!("invalid UTF-8 key: {e}")))?
            .to_string();
        let scale = f32::from_bits(u32::from_le_bytes(
            take(bytes, &mut cursor, 4)?.try_into().unwrap(),
        ));
        let res_len = u32::from_le_bytes(take(bytes, &mut cursor, 4)?.try_into().unwrap()) as usize;
        let mut residual = Vec::with_capacity(res_len);
        for _ in 0..res_len {
            let bits = u32::from_le_bytes(take(bytes, &mut cursor, 4)?.try_into().unwrap());
            residual.push(f32::from_bits(bits));
        }
        let entry = SemanticBankEntry {
            token_ngram_id,
            key,
            residual,
            scale,
        };
        entry.validate()?;
        entries.push(entry);
    }
    if cursor != bytes.len() {
        return Err(WitnessError::ContainerFormat(
            "trailing unparsed bytes in semantic entry payload".into(),
        ));
    }
    Ok(SemanticPayload { entries })
}

/// Encoded `zen7-ple2-v1` `.plebank` artifact (`E_v1(x)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PleBankV1Artifact {
    pub header: WitnessedPleBankHeader,
    pub payload_bytes: Vec<u8>,
}

/// Audit metadata binding a `zen7-ple2-v1 -> zen8-adaptive-v2` natural-transformation upgrade.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MigrationProvenance {
    pub source_substrate: SubstrateVersion,
    pub target_substrate: SubstrateVersion,
    pub source_header_sha256: String,
    pub source_payload_sha256: String,
    pub target_payload_sha256: String,
    pub preserved_entry_count: usize,
    pub lossless_bit_exact: bool,
}

/// Upgraded `zen8-adaptive-v2` `.plebank` artifact (`eta(E_v1(x))`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PleBankV2Artifact {
    pub header: WitnessedPleBankHeader,
    pub migration: MigrationProvenance,
    pub payload_bytes: Vec<u8>,
}

/// `E_v1`: encode a [`SemanticPayload`] into a witnessed `zen7-ple2-v1` `.plebank` artifact.
pub fn encode_v1(
    payload: &SemanticPayload,
    base_backbone_sha256: &str,
    signing_seed: Option<&[u8; 32]>,
) -> Result<PleBankV1Artifact, WitnessError> {
    let payload_bytes = encode_entries_binary(payload)?;
    let flat = payload.flatten_residuals();
    let witness = OffShellResidualWitness::measure(&flat, "BF16", &payload_bytes)?;
    let mut header =
        WitnessedPleBankHeader::new(SubstrateVersion::Zen7Ple2V1, base_backbone_sha256, witness)?;
    if let Some(seed) = signing_seed {
        header.sign_mldsa65(seed)?;
    }
    Ok(PleBankV1Artifact {
        header,
        payload_bytes,
    })
}

/// `D_v1`: decode a `zen7-ple2-v1` `.plebank` artifact back to its [`SemanticPayload`].
pub fn decode_v1(
    artifact: &PleBankV1Artifact,
    track: ExecutionTrack,
    expected_pubkey_hex: Option<&str>,
) -> Result<SemanticPayload, WitnessError> {
    track.require_adaptive("decode_v1")?;
    if artifact.header.substrate_version != SubstrateVersion::Zen7Ple2V1 {
        return Err(WitnessError::InvalidSubstrateMigration {
            expected: SubstrateVersion::Zen7Ple2V1,
            actual: artifact.header.substrate_version,
        });
    }
    artifact.header.validate(track)?;
    if artifact.header.signature.is_some() || expected_pubkey_hex.is_some() {
        artifact.header.verify_mldsa65(expected_pubkey_hex)?;
    }
    let actual_sha = hex::encode(Sha256::digest(&artifact.payload_bytes));
    if actual_sha != artifact.header.witness.payload_sha256 {
        return Err(WitnessError::IntegrityMismatch {
            field: "payload_sha256",
            expected: artifact.header.witness.payload_sha256.clone(),
            actual: actual_sha,
        });
    }
    decode_entries_binary(&artifact.payload_bytes)
}

/// Natural transformation `eta: F_v1 => F_v2` implementing `substrate_chain_evolution`
/// (`zen7-ple2-v1` -> `zen8-adaptive-v2`) with bit-exact zero-loss preservation.
pub fn migrate_plebank_v1_to_v2(
    v1: &PleBankV1Artifact,
    track: ExecutionTrack,
    expected_v1_pubkey_hex: Option<&str>,
    v2_signing_seed: Option<&[u8; 32]>,
) -> Result<PleBankV2Artifact, WitnessError> {
    track.require_adaptive("migrate_plebank_v1_to_v2")?;
    if v1.header.substrate_version != SubstrateVersion::Zen7Ple2V1 {
        return Err(WitnessError::InvalidSubstrateMigration {
            expected: SubstrateVersion::Zen7Ple2V1,
            actual: v1.header.substrate_version,
        });
    }

    // Verify source integrity, signature, and exact semantic decodability before migrating.
    let decoded = decode_v1(v1, track, expected_v1_pubkey_hex)?;

    // Isometric embedding preserves exact IEEE-754 bit patterns of every entry.
    let v2_payload_bytes = encode_entries_binary(&decoded)?;
    let flat = decoded.flatten_residuals();
    let v2_witness = OffShellResidualWitness::measure(
        &flat,
        v1.header.witness.quantization_format.clone(),
        &v2_payload_bytes,
    )?;
    let mut v2_header = WitnessedPleBankHeader::new(
        SubstrateVersion::Zen8AdaptiveV2,
        &v1.header.base_backbone_sha256,
        v2_witness,
    )?;
    if let Some(seed) = v2_signing_seed {
        v2_header.sign_mldsa65(seed)?;
    }

    // Self-check zero-loss invariant before returning.
    let round_tripped = decode_entries_binary(&v2_payload_bytes)?;
    let lossless = decoded.bit_eq(&round_tripped);
    if !lossless {
        return Err(WitnessError::IntegrityMismatch {
            field: "migration_round_trip",
            expected: "bit-exact semantic payload".into(),
            actual: "drift detected".into(),
        });
    }

    let migration = MigrationProvenance {
        source_substrate: SubstrateVersion::Zen7Ple2V1,
        target_substrate: SubstrateVersion::Zen8AdaptiveV2,
        source_header_sha256: v1.header.header_sha256.clone(),
        source_payload_sha256: v1.header.witness.payload_sha256.clone(),
        target_payload_sha256: v2_header.witness.payload_sha256.clone(),
        preserved_entry_count: decoded.entries.len(),
        lossless_bit_exact: true,
    };

    Ok(PleBankV2Artifact {
        header: v2_header,
        migration,
        payload_bytes: v2_payload_bytes,
    })
}

/// `D_v2`: decode a `zen8-adaptive-v2` `.plebank` artifact back to its [`SemanticPayload`].
pub fn decode_v2(
    artifact: &PleBankV2Artifact,
    track: ExecutionTrack,
    expected_pubkey_hex: Option<&str>,
) -> Result<SemanticPayload, WitnessError> {
    track.require_adaptive("decode_v2")?;
    if artifact.header.substrate_version != SubstrateVersion::Zen8AdaptiveV2 {
        return Err(WitnessError::InvalidSubstrateMigration {
            expected: SubstrateVersion::Zen8AdaptiveV2,
            actual: artifact.header.substrate_version,
        });
    }
    artifact.header.validate(track)?;
    if artifact.header.signature.is_some() || expected_pubkey_hex.is_some() {
        artifact.header.verify_mldsa65(expected_pubkey_hex)?;
    }
    let actual_sha = hex::encode(Sha256::digest(&artifact.payload_bytes));
    if actual_sha != artifact.header.witness.payload_sha256 {
        return Err(WitnessError::IntegrityMismatch {
            field: "payload_sha256",
            expected: artifact.header.witness.payload_sha256.clone(),
            actual: actual_sha,
        });
    }
    decode_entries_binary(&artifact.payload_bytes)
}

/// Functor action `F_v1(f)` mapping an entry-level morphism `f` over a `zen7-ple2-v1` artifact.
pub fn map_v1_entries<F>(
    v1: &PleBankV1Artifact,
    track: ExecutionTrack,
    expected_pubkey_hex: Option<&str>,
    signing_seed: Option<&[u8; 32]>,
    f: F,
) -> Result<PleBankV1Artifact, WitnessError>
where
    F: Fn(&SemanticBankEntry) -> SemanticBankEntry,
{
    let decoded = decode_v1(v1, track, expected_pubkey_hex)?;
    let mapped = SemanticPayload {
        entries: decoded.entries.iter().map(f).collect(),
    };
    encode_v1(&mapped, &v1.header.base_backbone_sha256, signing_seed)
}

/// Functor action `F_v2(f)` mapping an entry-level morphism `f` over a `zen8-adaptive-v2` artifact.
pub fn map_v2_entries<F>(
    v2: &PleBankV2Artifact,
    track: ExecutionTrack,
    expected_pubkey_hex: Option<&str>,
    signing_seed: Option<&[u8; 32]>,
    f: F,
) -> Result<PleBankV2Artifact, WitnessError>
where
    F: Fn(&SemanticBankEntry) -> SemanticBankEntry,
{
    let decoded = decode_v2(v2, track, expected_pubkey_hex)?;
    let mapped = SemanticPayload {
        entries: decoded.entries.iter().map(f).collect(),
    };
    let payload_bytes = encode_entries_binary(&mapped)?;
    let flat = mapped.flatten_residuals();
    let witness = OffShellResidualWitness::measure(
        &flat,
        v2.header.witness.quantization_format.clone(),
        &payload_bytes,
    )?;
    let mut header = WitnessedPleBankHeader::new(
        SubstrateVersion::Zen8AdaptiveV2,
        &v2.header.base_backbone_sha256,
        witness,
    )?;
    if let Some(seed) = signing_seed {
        header.sign_mldsa65(seed)?;
    }
    let mut migration = v2.migration.clone();
    migration.target_payload_sha256 = header.witness.payload_sha256.clone();
    migration.preserved_entry_count = mapped.entries.len();
    Ok(PleBankV2Artifact {
        header,
        migration,
        payload_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const BACKBONE: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    fn sample_payload() -> SemanticPayload {
        SemanticPayload {
            entries: vec![
                SemanticBankEntry {
                    token_ngram_id: 9001,
                    key: "formalist.cl41.anchor".into(),
                    residual: vec![
                        1.0,
                        -0.5,
                        0.25,
                        -0.125,
                        std::f32::consts::PI,
                        0.0,
                        -1e-6,
                        42.0,
                    ],
                    scale: 0.875,
                },
                SemanticBankEntry {
                    token_ngram_id: 9002,
                    key: "geometer.witt.residual".into(),
                    residual: (0..32).map(|i| ((i as f32) * 0.41).sin() * 0.5).collect(),
                    scale: 1.0,
                },
            ],
        }
    }

    #[test]
    fn zero_loss_round_trip_d_v2_of_eta_of_e_v1_equals_x() {
        let x = sample_payload();
        let v1_seed = [0x11u8; 32];
        let v2_seed = [0x22u8; 32];

        let e_v1 = encode_v1(&x, BACKBONE, Some(&v1_seed)).unwrap();
        let v1_pk = e_v1
            .header
            .signature
            .as_ref()
            .unwrap()
            .signer_pubkey_hex
            .clone();

        let eta_v2 = migrate_plebank_v1_to_v2(
            &e_v1,
            ExecutionTrack::AdaptiveZen8,
            Some(&v1_pk),
            Some(&v2_seed),
        )
        .unwrap();
        assert_eq!(
            eta_v2.header.substrate_version,
            SubstrateVersion::Zen8AdaptiveV2
        );
        assert_eq!(eta_v2.header.vram_footprint_bytes, 0);
        assert!(eta_v2.migration.lossless_bit_exact);

        let v2_pk = eta_v2
            .header
            .signature
            .as_ref()
            .unwrap()
            .signer_pubkey_hex
            .clone();

        // D_v2(eta(E_v1(x))) == x (bit-exact IEEE-754 equality).
        let recovered = decode_v2(&eta_v2, ExecutionTrack::AdaptiveZen8, Some(&v2_pk)).unwrap();
        assert!(
            recovered.bit_eq(&x),
            "D_v2(eta(E_v1(x))) must be bit-exact to x"
        );
    }

    #[test]
    fn naturality_square_commutes_for_entry_morphisms() {
        let x = sample_payload();
        let e_v1 = encode_v1(&x, BACKBONE, None).unwrap();

        // Arbitrary semantic morphism f: scale every residual lane by 0.5 and tag key.
        let morphism = |entry: &SemanticBankEntry| SemanticBankEntry {
            token_ngram_id: entry.token_ngram_id + 100,
            key: format!("lifted::{}", entry.key),
            residual: entry.residual.iter().map(|&v| v * 0.5).collect(),
            scale: entry.scale * 2.0,
        };

        // Path 1: migrate first (eta), then apply F_v2(f).
        let eta_then_f = map_v2_entries(
            &migrate_plebank_v1_to_v2(&e_v1, ExecutionTrack::AdaptiveZen8, None, None).unwrap(),
            ExecutionTrack::AdaptiveZen8,
            None,
            None,
            morphism,
        )
        .unwrap();

        // Path 2: apply F_v1(f) first, then migrate (eta).
        let f_then_eta = migrate_plebank_v1_to_v2(
            &map_v1_entries(&e_v1, ExecutionTrack::AdaptiveZen8, None, None, morphism).unwrap(),
            ExecutionTrack::AdaptiveZen8,
            None,
            None,
        )
        .unwrap();

        let lhs = decode_v2(&eta_then_f, ExecutionTrack::AdaptiveZen8, None).unwrap();
        let rhs = decode_v2(&f_then_eta, ExecutionTrack::AdaptiveZen8, None).unwrap();
        assert!(
            lhs.bit_eq(&rhs),
            "naturality square F_v2(f) o eta == eta o F_v1(f) must commute bit-exactly"
        );
        assert_eq!(eta_then_f.payload_bytes, f_then_eta.payload_bytes);
        assert_eq!(
            eta_then_f.header.witness.cl41_grade_energies,
            f_then_eta.header.witness.cl41_grade_energies
        );
    }

    #[test]
    fn migration_fails_closed_on_weight_only_and_wrong_source_substrate() {
        let x = sample_payload();
        let e_v1 = encode_v1(&x, BACKBONE, None).unwrap();

        // WeightOnly track rejected fail-closed.
        let err =
            migrate_plebank_v1_to_v2(&e_v1, ExecutionTrack::WeightOnly, None, None).unwrap_err();
        assert!(matches!(err, WitnessError::TrackViolation { .. }));

        // Already-v2 header presented as v1 fails closed.
        let mut fake_v2_as_v1 = e_v1;
        fake_v2_as_v1.header.substrate_version = SubstrateVersion::Zen8AdaptiveV2;
        let err2 =
            migrate_plebank_v1_to_v2(&fake_v2_as_v1, ExecutionTrack::AdaptiveZen8, None, None)
                .unwrap_err();
        assert!(matches!(
            err2,
            WitnessError::InvalidSubstrateMigration {
                expected: SubstrateVersion::Zen7Ple2V1,
                actual: SubstrateVersion::Zen8AdaptiveV2
            }
        ));
    }
}
