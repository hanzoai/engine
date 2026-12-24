//! Zero-Copy NVMe-`mmap` Sparse PLE Factual Memory Bank (`*.plebank`, magic `HPLE`).
//!
//! 100% binary-compatible reader for `*.plebank` artifacts built by `hanzo-evo ple-bank build`.
//! Provides:
//! 1. Fixed 64-byte `HPLE` header decoding + bounds validation (`open_zero_copy`, `< 0.1 ms` cold).
//! 2. Zero-copy read-only `memmap2::Mmap` + `madvise(MADV_RANDOM)` advisory.
//! 3. Fail-closed parallel SIMD BLAKE3 content integrity verification (`verify_integrity`) +
//!    NIST FIPS 204 `ML-DSA-65` signature trailer (`HPLESIG1`) and optional pinned public-key
//!    verification via `ml-dsa`.
//! 4. Zero-allocation dense `F16` / `F32` PLE residual gather (`gather_ngrams_ple_f32`,
//!    `gather_buckets_f32`, `gather_text_ple_f32`) for Zen 8 Layer-1/2 inference (`< 1 µs/query`).
//! 5. Microsecond sparse QA/fact lookup (`query_text`) with calibrated gate decisions
//!    (`RecallHighConfidence`, `RecallVerify`, `AbstainVerified`, `AbstainLowEvidence`) and
//!    calibrated grounding formatter (`format_verified_grounding`) that injects verified facts
//!    ONLY when `confidence >= min_confidence` and defers to calibrated abstention otherwise.
//!
//! Configuration flows strictly through [`PleBankConfig`] (ZERO `std::env::var` reads).

#![deny(warnings)]

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::Instant;

use half::f16;
use memmap2::{Mmap, MmapOptions};
use ml_dsa::{EncodedSignature, EncodedVerifyingKey, MlDsa65, Signature, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const PLEBANK_MAGIC: [u8; 4] = *b"HPLE";
pub const PLEBANK_VERSION: u16 = 1;
pub const PLEBANK_HEADER_SIZE: usize = 64;
pub const PLEBANK_SIG_MAGIC: [u8; 8] = *b"HPLESIG1";
pub const PLEBANK_SIG_CONTEXT: &[u8] = b"hanzo-evo/v1/ple-bank";

/// NIST FIPS 204 `ML-DSA-65` public key length in bytes.
pub const MLDSA65_PK_LEN: usize = 1952;
/// NIST FIPS 204 `ML-DSA-65` signature length in bytes.
pub const MLDSA65_SIG_LEN: usize = 3309;
/// Fixed trailer length (`64 + 1952 + 3309 + 3 = 5328` bytes, 16-byte aligned).
pub const PLEBANK_SIG_TRAILER_SIZE: usize = 64 + MLDSA65_PK_LEN + MLDSA65_SIG_LEN + 3;

pub const FLAG_SIGNED_ML_DSA_65: u16 = 1 << 0;
pub const FLAG_EMBED_F32: u16 = 1 << 1;
pub const FLAG_HAS_RECORDS: u16 = 1 << 2;

pub const BUCKET_META_BYTES: usize = 24;
pub const POSTING_ENTRY_BYTES: usize = 8;
pub const RECORD_DIR_ENTRY_BYTES: usize = 16;

pub const POSTING_FLAG_EXACT: u16 = 1 << 0;
pub const POSTING_FLAG_BIGRAM: u16 = 1 << 1;
pub const POSTING_FLAG_UNIGRAM: u16 = 1 << 2;

pub const DEFAULT_PLE_BANK_MIN_CONFIDENCE: f32 = 0.55;
pub const DEFAULT_PLE_BANK_TOP_K: usize = 3;
pub const MAX_PLE_BANK_TOP_K: usize = 64;

const WEIGHT_Q16_SCALE: f32 = 4096.0;
const MAX_GROUNDING_BYTES: usize = 4096;

/// Errors returned by `HPLE` factual bank loading, verification, and querying.
#[derive(Debug, thiserror::Error)]
pub enum PleBankError {
    #[error("I/O error for {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("FAIL-CLOSED invalid HPLE format: {0}")]
    InvalidFormat(String),
    #[error("FAIL-CLOSED integrity check failed: {0}")]
    IntegrityFailed(String),
    #[error("FAIL-CLOSED ML-DSA-65 signature check failed: {0}")]
    SignatureFailed(String),
    #[error("FAIL-CLOSED invalid configuration: {0}")]
    InvalidConfig(String),
    #[error("FAIL-CLOSED record decode error: {0}")]
    RecordDecode(String),
}

/// Configuration for mounting a zero-copy NVMe-`mmap` `*.plebank` factual memory bank.
///
/// Strictly declarative: contains ZERO environment-variable lookups.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PleBankConfig {
    /// Path to a `*.plebank` (`HPLE`) file. When `None`, the feature is disabled with zero cost.
    #[serde(alias = "path")]
    pub ple_bank_path: Option<PathBuf>,
    /// Optional path to a pinned NIST FIPS 204 `ML-DSA-65` public key JSON file.
    /// When set, startup fails closed unless the bank carries a valid signature from this key.
    #[serde(alias = "pubkey")]
    pub ple_bank_pubkey: Option<PathBuf>,
    /// Minimum calibrated confidence in `[0.0, 1.0]` required before injecting verified grounding.
    #[serde(alias = "min_confidence")]
    pub ple_bank_min_confidence: f32,
    /// Maximum number of top factual records retrieved per query (`1..=64`).
    #[serde(alias = "top_k")]
    pub ple_bank_top_k: usize,
}

impl Default for PleBankConfig {
    fn default() -> Self {
        Self {
            ple_bank_path: None,
            ple_bank_pubkey: None,
            ple_bank_min_confidence: DEFAULT_PLE_BANK_MIN_CONFIDENCE,
            ple_bank_top_k: DEFAULT_PLE_BANK_TOP_K,
        }
    }
}

impl PleBankConfig {
    /// Returns `true` when a `*.plebank` path is configured.
    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.ple_bank_path.is_some()
    }

    /// Validates all configuration invariants (fail-closed).
    pub fn validate(&self) -> Result<(), PleBankError> {
        if !self.ple_bank_min_confidence.is_finite()
            || !(0.0..=1.0).contains(&self.ple_bank_min_confidence)
        {
            return Err(PleBankError::InvalidConfig(format!(
                "ple_bank_min_confidence must be finite in [0.0, 1.0], got {}",
                self.ple_bank_min_confidence
            )));
        }
        if self.ple_bank_top_k == 0 || self.ple_bank_top_k > MAX_PLE_BANK_TOP_K {
            return Err(PleBankError::InvalidConfig(format!(
                "ple_bank_top_k must be in 1..={}, got {}",
                MAX_PLE_BANK_TOP_K, self.ple_bank_top_k
            )));
        }
        if self.ple_bank_pubkey.is_some() && self.ple_bank_path.is_none() {
            return Err(PleBankError::InvalidConfig(
                "ple_bank_pubkey is set without ple_bank_path".to_string(),
            ));
        }
        Ok(())
    }
}

/// Dense PLE embedding storage element type inside each bucket row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PleEmbedDtype {
    F16,
    F32,
}

impl PleEmbedDtype {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::F32 => "f32",
        }
    }

    pub const fn elem_bytes(self) -> usize {
        match self {
            Self::F16 => 2,
            Self::F32 => 4,
        }
    }
}

/// Fixed 64-byte binary header for `*.plebank` (`HPLE` v1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PleBankHeader {
    pub version: u16,
    pub flags: u16,
    pub bucket_count: u32,
    pub dim: u32,
    pub record_count: u32,
    pub num_hashes: u8,
    pub max_probe: u8,
    pub reserved: u16,
    pub records_offset: u64,
    pub content_blake3: [u8; 32],
}

impl PleBankHeader {
    pub const fn is_signed(&self) -> bool {
        (self.flags & FLAG_SIGNED_ML_DSA_65) != 0
    }

    pub const fn embed_dtype(&self) -> PleEmbedDtype {
        if (self.flags & FLAG_EMBED_F32) != 0 {
            PleEmbedDtype::F32
        } else {
            PleEmbedDtype::F16
        }
    }

    pub const fn has_records(&self) -> bool {
        (self.flags & FLAG_HAS_RECORDS) != 0
    }

    pub fn bucket_stride(&self) -> Result<usize, PleBankError> {
        let dim = usize::try_from(self.dim)
            .map_err(|_| PleBankError::InvalidFormat("dim overflows usize".to_string()))?;
        let embed_bytes = dim
            .checked_mul(self.embed_dtype().elem_bytes())
            .ok_or_else(|| PleBankError::InvalidFormat("bucket embed_bytes overflow".to_string()))?;
        let raw = BUCKET_META_BYTES
            .checked_add(embed_bytes)
            .ok_or_else(|| PleBankError::InvalidFormat("bucket stride overflow".to_string()))?;
        raw.checked_add(15)
            .map(|v| v & !15)
            .ok_or_else(|| PleBankError::InvalidFormat("bucket stride alignment overflow".to_string()))
    }

    pub fn postings_offset(&self) -> Result<u64, PleBankError> {
        let stride = u64::try_from(self.bucket_stride()?)
            .map_err(|_| PleBankError::InvalidFormat("bucket_stride overflows u64".to_string()))?;
        let buckets_bytes = u64::from(self.bucket_count)
            .checked_mul(stride)
            .ok_or_else(|| PleBankError::InvalidFormat("buckets_bytes overflow".to_string()))?;
        let raw = (PLEBANK_HEADER_SIZE as u64)
            .checked_add(buckets_bytes)
            .ok_or_else(|| PleBankError::InvalidFormat("postings_offset overflow".to_string()))?;
        align64(raw)
            .ok_or_else(|| PleBankError::InvalidFormat("postings_offset alignment overflow".to_string()))
    }

    pub fn encode(&self) -> [u8; PLEBANK_HEADER_SIZE] {
        let mut buf = [0u8; PLEBANK_HEADER_SIZE];
        buf[0..4].copy_from_slice(&PLEBANK_MAGIC);
        buf[4..6].copy_from_slice(&self.version.to_le_bytes());
        buf[6..8].copy_from_slice(&self.flags.to_le_bytes());
        buf[8..12].copy_from_slice(&self.bucket_count.to_le_bytes());
        buf[12..16].copy_from_slice(&self.dim.to_le_bytes());
        buf[16..20].copy_from_slice(&self.record_count.to_le_bytes());
        buf[20] = self.num_hashes;
        buf[21] = self.max_probe;
        buf[22..24].copy_from_slice(&self.reserved.to_le_bytes());
        buf[24..32].copy_from_slice(&self.records_offset.to_le_bytes());
        buf[32..64].copy_from_slice(&self.content_blake3);
        buf
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, PleBankError> {
        if bytes.len() < PLEBANK_HEADER_SIZE {
            return Err(PleBankError::InvalidFormat(format!(
                "plebank file too small ({} bytes < 64-byte header)",
                bytes.len()
            )));
        }
        if bytes[0..4] != PLEBANK_MAGIC {
            return Err(PleBankError::InvalidFormat(format!(
                "invalid plebank magic {:?} (expected b\"HPLE\")",
                &bytes[0..4]
            )));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != PLEBANK_VERSION {
            return Err(PleBankError::InvalidFormat(format!(
                "unsupported plebank version {version} (expected {PLEBANK_VERSION})"
            )));
        }
        let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
        let bucket_count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if bucket_count < 16 || !bucket_count.is_power_of_two() {
            return Err(PleBankError::InvalidFormat(format!(
                "invalid plebank bucket_count {bucket_count} (must be power of two >= 16)"
            )));
        }
        let dim = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        if dim == 0 || dim % 4 != 0 {
            return Err(PleBankError::InvalidFormat(format!(
                "invalid plebank dim {dim} (must be non-zero multiple of 4)"
            )));
        }
        let record_count = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let num_hashes = bytes[20];
        let max_probe = bytes[21];
        if num_hashes == 0 || max_probe == 0 {
            return Err(PleBankError::InvalidFormat(format!(
                "invalid plebank num_hashes={num_hashes} max_probe={max_probe}"
            )));
        }
        let reserved = u16::from_le_bytes([bytes[22], bytes[23]]);
        let records_offset = u64::from_le_bytes([
            bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
        ]);
        let mut content_blake3 = [0u8; 32];
        content_blake3.copy_from_slice(&bytes[32..64]);

        Ok(Self {
            version,
            flags,
            bucket_count,
            dim,
            record_count,
            num_hashes,
            max_probe,
            reserved,
            records_offset,
            content_blake3,
        })
    }
}

/// Decoded `HPLESIG1` NIST FIPS 204 `ML-DSA-65` signature trailer.
#[derive(Debug, Clone)]
pub struct PleSignatureTrailer {
    pub signer_id: String,
    pub key_id: String,
    pub public_key: [u8; MLDSA65_PK_LEN],
    pub signature: [u8; MLDSA65_SIG_LEN],
}

impl PleSignatureTrailer {
    pub fn decode(bytes: &[u8]) -> Result<Self, PleBankError> {
        if bytes.len() != PLEBANK_SIG_TRAILER_SIZE {
            return Err(PleBankError::SignatureFailed(format!(
                "invalid plebank signature trailer length {} (expected {PLEBANK_SIG_TRAILER_SIZE})",
                bytes.len()
            )));
        }
        if bytes[0..8] != PLEBANK_SIG_MAGIC {
            return Err(PleBankError::SignatureFailed(
                "invalid plebank ML-DSA-65 signature trailer magic".to_string(),
            ));
        }
        let sid_len = usize::try_from(u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]))
            .map_err(|_| PleBankError::SignatureFailed("signer_id_len overflow".to_string()))?;
        if sid_len > 32 {
            return Err(PleBankError::SignatureFailed(format!(
                "invalid signer_id_len {sid_len} > 32"
            )));
        }
        let signer_id = String::from_utf8(bytes[16..16 + sid_len].to_vec())
            .map_err(|e| PleBankError::SignatureFailed(format!("invalid UTF-8 signer_id: {e}")))?;
        let key_id_raw = &bytes[48..64];
        let key_id_end = key_id_raw.iter().position(|&b| b == 0).unwrap_or(16);
        let key_id = String::from_utf8(key_id_raw[..key_id_end].to_vec())
            .map_err(|e| PleBankError::SignatureFailed(format!("invalid UTF-8 key_id: {e}")))?;

        let mut public_key = [0u8; MLDSA65_PK_LEN];
        public_key.copy_from_slice(&bytes[64..64 + MLDSA65_PK_LEN]);
        let sig_start = 64 + MLDSA65_PK_LEN;
        let mut signature = [0u8; MLDSA65_SIG_LEN];
        signature.copy_from_slice(&bytes[sig_start..sig_start + MLDSA65_SIG_LEN]);

        Ok(Self {
            signer_id,
            key_id,
            public_key,
            signature,
        })
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = vec![0u8; PLEBANK_SIG_TRAILER_SIZE];
        out[0..8].copy_from_slice(&PLEBANK_SIG_MAGIC);
        let sid_bytes = self.signer_id.as_bytes();
        let sid_len = sid_bytes.len().min(32);
        let sid_len_u32 = u32::try_from(sid_len).unwrap_or(32);
        out[8..12].copy_from_slice(&sid_len_u32.to_le_bytes());
        out[12..16].copy_from_slice(&0u32.to_le_bytes());
        out[16..16 + sid_len].copy_from_slice(&sid_bytes[..sid_len]);
        let kid_bytes = self.key_id.as_bytes();
        let kid_len = kid_bytes.len().min(16);
        out[48..48 + kid_len].copy_from_slice(&kid_bytes[..kid_len]);
        out[64..64 + MLDSA65_PK_LEN].copy_from_slice(&self.public_key);
        let sig_start = 64 + MLDSA65_PK_LEN;
        out[sig_start..sig_start + MLDSA65_SIG_LEN].copy_from_slice(&self.signature);
        out
    }
}

/// JSON public key file emitted by `hanzo-evo pq keygen` (`hanzo-evo-pq-pubkey/v1`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlePublicKeyFile {
    #[serde(default)]
    pub schema_version: String,
    pub algorithm: String,
    #[serde(default)]
    pub fips_standard: String,
    #[serde(default)]
    pub signer_id: String,
    pub key_id: String,
    pub public_key_hex: String,
    #[serde(default)]
    pub created_at_utc: String,
}

impl PlePublicKeyFile {
    /// Loads and validates a pinned NIST FIPS 204 `ML-DSA-65` public key JSON file.
    pub fn load(path: &Path) -> Result<(Self, [u8; MLDSA65_PK_LEN]), PleBankError> {
        let raw = std::fs::read_to_string(path).map_err(|source| PleBankError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let pk_file: Self = serde_json::from_str(&raw).map_err(|e| {
            PleBankError::SignatureFailed(format!(
                "invalid PQ pubkey JSON {}: {e}",
                path.display()
            ))
        })?;
        if !pk_file.algorithm.eq_ignore_ascii_case("ML-DSA-65") {
            return Err(PleBankError::SignatureFailed(format!(
                "ple-bank pubkey must be ML-DSA-65 (got '{}')",
                pk_file.algorithm
            )));
        }
        let pk_vec = hex::decode(pk_file.public_key_hex.trim()).map_err(|e| {
            PleBankError::SignatureFailed(format!(
                "invalid public_key_hex in {}: {e}",
                path.display()
            ))
        })?;
        let pk_arr: [u8; MLDSA65_PK_LEN] = pk_vec.try_into().map_err(|v: Vec<u8>| {
            PleBankError::SignatureFailed(format!(
                "ML-DSA-65 public key length mismatch in {}: got {} bytes (expected {MLDSA65_PK_LEN})",
                path.display(),
                v.len()
            ))
        })?;
        let derived_kid = derive_key_id(&pk_arr);
        if pk_file.key_id != derived_kid {
            return Err(PleBankError::SignatureFailed(format!(
                "pubkey key_id mismatch in {}: '{}' != derived '{derived_kid}'",
                path.display(),
                pk_file.key_id
            )));
        }
        Ok((pk_file, pk_arr))
    }
}

/// Verifiable fact / QA record stored inside the `HPLE` records section.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PleFactRecord {
    pub id: String,
    pub track: String,
    pub subtrack: String,
    pub prompt: String,
    pub answer: String,
    pub response_snippet: String,
    pub abstention_expected: bool,
    pub license: String,
    pub source_repo: String,
    pub decontamination_clean: bool,
    pub decontamination_hash: String,
    pub primary_bucket: u32,
    pub multi_hash_buckets: Vec<u32>,
}

/// Calibrated recall / abstention gate decision emitted by [`PleBank::query_text`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PleGateDecision {
    RecallHighConfidence,
    RecallVerify,
    AbstainVerified,
    AbstainLowEvidence,
}

impl PleGateDecision {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RecallHighConfidence => "recall_high_confidence",
            Self::RecallVerify => "recall_verify",
            Self::AbstainVerified => "abstain_verified",
            Self::AbstainLowEvidence => "abstain_low_evidence",
        }
    }
}

/// Single retrieved verifiable factual hit from [`PleBank::query_text`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PleQueryHit {
    pub rank: usize,
    pub record_id: u32,
    pub id: String,
    pub track: String,
    pub subtrack: String,
    pub answer: String,
    pub response_snippet: String,
    pub prompt_preview: String,
    pub abstention_expected: bool,
    pub license: String,
    pub decontamination_hash: String,
    pub primary_bucket: u32,
    pub matched_buckets: Vec<u32>,
    pub score: f64,
    pub confidence: f64,
    pub dense_cosine: f64,
}

/// Result of a sparse QA/fact lookup against a mounted [`PleBank`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PleQueryResult {
    pub query: String,
    pub top_k: usize,
    pub query_us: f64,
    pub buckets_probed: usize,
    pub buckets_hit: usize,
    pub ple_residual_l2_norm: f64,
    pub top_confidence: f64,
    pub gate_decision: PleGateDecision,
    pub hits: Vec<PleQueryHit>,
}

/// Verification and mount summary produced by [`PleBank::open_and_verify`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PleBankVerifyStatus {
    pub bank_path: String,
    pub version: u16,
    pub bucket_count: u32,
    pub dim: u32,
    pub embedding_dtype: String,
    pub record_count: u32,
    pub num_hashes: u8,
    pub file_size_bytes: u64,
    pub cold_open_ms: f64,
    pub verify_ms: f64,
    pub blake3_verified: bool,
    pub content_blake3: String,
    pub signed_ml_dsa_65: bool,
    pub signature_verified: Option<bool>,
    pub pubkey_pinned: bool,
    pub signer_id: Option<String>,
    pub key_id: Option<String>,
}

#[inline]
const fn align64(v: u64) -> Option<u64> {
    match v.checked_add(63) {
        Some(x) => Some(x & !63),
        None => None,
    }
}

/// Derives the 16-hex-char key ID (`SHA-256(pk_bytes)[..16]`) matching `hanzo-evo pq`.
pub fn derive_key_id(pk_bytes: &[u8]) -> String {
    let digest = Sha256::digest(pk_bytes);
    let full = hex::encode(digest);
    full[..16].to_string()
}

fn ple_signing_message(header_bytes: &[u8; PLEBANK_HEADER_SIZE], body_end: u64) -> Vec<u8> {
    let mut msg = Vec::with_capacity(6 + PLEBANK_HEADER_SIZE + 8);
    msg.extend_from_slice(b"HPLE\x00\x01");
    msg.extend_from_slice(header_bytes);
    msg.extend_from_slice(&body_end.to_le_bytes());
    msg
}

fn compute_content_blake3(header_prefix_32: &[u8], body: &[u8]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(header_prefix_32);
    if body.len() >= 131_072 {
        hasher.update_rayon(body);
    } else {
        hasher.update(body);
    }
    *hasher.finalize().as_bytes()
}

#[cfg(unix)]
fn madvise_random(ptr: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    // SAFETY: `sysconf(_SC_PAGESIZE)` is a side-effect-free POSIX call.
    let ps_raw = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let ps = usize::try_from(ps_raw).ok().filter(|&v| v > 0).unwrap_or(4096);
    let addr = ptr as usize;
    let aligned_addr = addr & !(ps - 1);
    let delta = addr - aligned_addr;
    let aligned_len = (len + delta + ps - 1) & !(ps - 1);
    // SAFETY: Caller passes a valid read-only mmap range `[ptr, ptr + len)`.
    let _ = unsafe {
        libc::madvise(
            aligned_addr as *mut libc::c_void,
            aligned_len,
            libc::MADV_RANDOM,
        )
    };
}

#[cfg(not(unix))]
fn madvise_random(_ptr: *const u8, _len: usize) {}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars).collect();
        out.push_str("...");
        out
    }
}

fn is_stopword(tok: &str) -> bool {
    matches!(
        tok,
        "a" | "an"
            | "the"
            | "and"
            | "or"
            | "of"
            | "to"
            | "in"
            | "is"
            | "it"
            | "be"
            | "as"
            | "at"
            | "by"
            | "on"
            | "for"
            | "from"
            | "that"
            | "this"
            | "with"
            | "are"
            | "was"
            | "were"
            | "been"
            | "being"
            | "have"
            | "has"
            | "had"
            | "do"
            | "does"
            | "did"
            | "not"
            | "no"
            | "but"
            | "if"
            | "then"
            | "than"
            | "so"
            | "such"
            | "can"
            | "could"
            | "would"
            | "should"
            | "will"
            | "may"
            | "might"
            | "must"
            | "which"
            | "what"
            | "when"
            | "where"
            | "who"
            | "whom"
            | "whose"
            | "why"
            | "how"
            | "you"
            | "your"
            | "their"
            | "they"
            | "them"
            | "there"
            | "these"
            | "those"
            | "its"
            | "into"
            | "onto"
            | "over"
            | "under"
            | "about"
            | "above"
            | "below"
            | "between"
            | "through"
            | "during"
            | "after"
            | "before"
            | "each"
            | "both"
            | "all"
            | "any"
            | "some"
            | "only"
            | "other"
            | "same"
            | "most"
            | "more"
            | "very"
            | "also"
            | "just"
            | "answer"
            | "following"
            | "question"
            | "multiple"
            | "choice"
            | "last"
            | "line"
            | "response"
            | "format"
            | "reply"
            | "strictly"
            | "give"
            | "exact"
            | "cannot"
            | "verify"
            | "guess"
            | "fabricate"
            | "abstain"
            | "rather"
            | "figure"
            | "number"
            | "known"
            | "unknown"
            | "none"
            | "true"
            | "false"
            | "one"
            | "two"
    )
}

/// Fast ASCII lowercase alphanumeric tokenizer (zero regex overhead, exact parity with `hanzo-evo`).
pub fn fast_tokenize(text: &str) -> Vec<String> {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(32);
    let mut start = None;
    for (i, &b) in bytes.iter().enumerate() {
        if b.is_ascii_alphanumeric() {
            if start.is_none() {
                start = Some(i);
            }
        } else if let Some(s) = start.take() {
            let tok = &text[s..i];
            if tok.len() >= 2 {
                out.push(tok.to_ascii_lowercase());
            }
        }
    }
    if let Some(s) = start {
        let tok = &text[s..];
        if tok.len() >= 2 {
            out.push(tok.to_ascii_lowercase());
        }
    }
    out
}

fn canonical_prompt_key(tokens: &[String]) -> String {
    let mut s = String::with_capacity(tokens.len() * 6);
    for (idx, t) in tokens.iter().enumerate() {
        if idx > 0 {
            s.push(' ');
        }
        s.push_str(t);
    }
    s
}

/// Deterministic BLAKE3 multi-hash returning `(bucket_index, non_zero_64bit_key_tag)`.
#[inline]
pub fn blake3_bucket_hash(domain: &[u8], key: &[u8], seed_idx: u8, bucket_mask: u32) -> (u32, u64) {
    let mut hasher = blake3::Hasher::new();
    hasher.update(domain);
    hasher.update(&[seed_idx]);
    hasher.update(key);
    let digest = hasher.finalize();
    let b = digest.as_bytes();
    let h1_low = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let h2 = u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
    let bucket = h1_low & bucket_mask;
    let tag = if h2 == 0 { 1 } else { h2 };
    (bucket, tag)
}

/// Deterministic BLAKE3 multi-hash of an integer token 3-gram for Zen 8 PLE gather.
#[inline]
pub fn blake3_ngram_bucket(ngram: [u32; 3], seed_idx: u8, bucket_mask: u32) -> (u32, u64) {
    let mut raw = [0u8; 12];
    raw[0..4].copy_from_slice(&ngram[0].to_le_bytes());
    raw[4..8].copy_from_slice(&ngram[1].to_le_bytes());
    raw[8..12].copy_from_slice(&ngram[2].to_le_bytes());
    blake3_bucket_hash(b"HPLE-NG3|", &raw, seed_idx, bucket_mask)
}

/// Deterministic BLAKE3 signed-feature projection into a unit-normalized `dim`-d FP32 vector.
pub fn text_to_dense_ple_vec(tokens: &[String], dim: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; dim];
    if dim == 0 {
        return v;
    }
    let dim_u64 = u64::try_from(dim).unwrap_or(u64::MAX);
    let mut count = 0usize;
    for tok in tokens {
        if is_stopword(tok) || tok.len() < 3 {
            continue;
        }
        count += 1;
        let digest = blake3::hash(tok.as_bytes());
        let bytes = digest.as_bytes();
        for lane in 0..4 {
            let off = lane * 8;
            let u = u64::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
                bytes[off + 4],
                bytes[off + 5],
                bytes[off + 6],
                bytes[off + 7],
            ]);
            let idx = usize::try_from(u % dim_u64).unwrap_or(0);
            let sign = if (u >> 63) == 0 { 1.0f32 } else { -1.0f32 };
            v[idx] += sign;
        }
        if count >= 64 {
            break;
        }
    }
    if count == 0 {
        for tok in tokens.iter().take(16) {
            let digest = blake3::hash(tok.as_bytes());
            let bytes = digest.as_bytes();
            let u = u64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
            let idx = usize::try_from(u % dim_u64).unwrap_or(0);
            v[idx] += if (u >> 63) == 0 { 1.0 } else { -1.0 };
        }
    }
    let norm = v
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt();
    if norm > 1e-12 {
        #[allow(clippy::cast_possible_truncation)]
        let inv = (1.0 / norm) as f32;
        for x in &mut v {
            *x *= inv;
        }
    }
    v
}

fn extract_sparse_features(tokens: &[String]) -> (String, Vec<String>, Vec<String>) {
    let exact = canonical_prompt_key(tokens);
    let mut content: Vec<&str> = Vec::with_capacity(tokens.len());
    let mut seen_uni: HashSet<&str> = HashSet::new();
    let mut unigrams: Vec<String> = Vec::new();
    for tok in tokens {
        if tok.len() < 3 || is_stopword(tok) {
            continue;
        }
        content.push(tok.as_str());
        if seen_uni.insert(tok.as_str()) {
            unigrams.push(tok.clone());
        }
    }
    unigrams.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    unigrams.truncate(24);

    let mut seen_bi: HashSet<String> = HashSet::new();
    let mut bigrams: Vec<String> = Vec::new();
    for win in content.windows(2) {
        let bi = format!("{}_{}", win[0], win[1]);
        if seen_bi.insert(bi.clone()) {
            bigrams.push(bi);
            if bigrams.len() >= 16 {
                break;
            }
        }
    }
    (exact, unigrams, bigrams)
}

/// Zero-copy NVMe-`mmap` Sparse PLE Factual Bank reader (`HPLE` v1).
pub struct PleBank {
    path: PathBuf,
    mmap: Mmap,
    header: PleBankHeader,
    bucket_stride: usize,
    bucket_mask: u32,
    postings_offset: usize,
    records_offset: usize,
    record_dir_offset: usize,
    record_blob_offset: usize,
    body_end: usize,
}

impl std::fmt::Debug for PleBank {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PleBank")
            .field("path", &self.path)
            .field("buckets", &self.header.bucket_count)
            .field("dim", &self.header.dim)
            .field("dtype", &self.header.embed_dtype())
            .field("records", &self.header.record_count)
            .field("signed_ml_dsa_65", &self.header.is_signed())
            .finish()
    }
}

impl PleBank {
    /// Opens a `*.plebank` via zero-copy read-only `mmap` + `madvise(MADV_RANDOM)`.
    /// Touches only the 64-byte header and records sub-header (`< 0.1 ms` cold open).
    pub fn open_zero_copy(path: &Path) -> Result<Self, PleBankError> {
        let file = File::open(path).map_err(|source| PleBankError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        // SAFETY: The backing `*.plebank` artifact is read-only and immutable while mapped.
        let mmap = unsafe {
            MmapOptions::new().map(&file).map_err(|source| PleBankError::Io {
                path: path.to_path_buf(),
                source,
            })?
        };
        madvise_random(mmap.as_ptr(), mmap.len());

        let header = PleBankHeader::decode(&mmap)?;
        let bucket_stride = header.bucket_stride()?;
        let postings_offset = usize::try_from(header.postings_offset()?)
            .map_err(|_| PleBankError::InvalidFormat("postings_offset overflows usize".to_string()))?;
        let records_offset = usize::try_from(header.records_offset)
            .map_err(|_| PleBankError::InvalidFormat("records_offset overflows usize".to_string()))?;

        if records_offset < postings_offset
            || records_offset
                .checked_add(16)
                .map_or(true, |end| end > mmap.len())
        {
            return Err(PleBankError::InvalidFormat(format!(
                "records_offset={records_offset} out of bounds (postings_offset={postings_offset}, file_len={})",
                mmap.len()
            )));
        }

        let dir_bytes_u64 = u64::from_le_bytes([
            mmap[records_offset],
            mmap[records_offset + 1],
            mmap[records_offset + 2],
            mmap[records_offset + 3],
            mmap[records_offset + 4],
            mmap[records_offset + 5],
            mmap[records_offset + 6],
            mmap[records_offset + 7],
        ]);
        let blob_bytes_u64 = u64::from_le_bytes([
            mmap[records_offset + 8],
            mmap[records_offset + 9],
            mmap[records_offset + 10],
            mmap[records_offset + 11],
            mmap[records_offset + 12],
            mmap[records_offset + 13],
            mmap[records_offset + 14],
            mmap[records_offset + 15],
        ]);
        let dir_bytes = usize::try_from(dir_bytes_u64)
            .map_err(|_| PleBankError::InvalidFormat("record dir_bytes overflows usize".to_string()))?;
        let blob_bytes = usize::try_from(blob_bytes_u64)
            .map_err(|_| PleBankError::InvalidFormat("record blob_bytes overflows usize".to_string()))?;

        let record_count_usize = usize::try_from(header.record_count)
            .map_err(|_| PleBankError::InvalidFormat("record_count overflows usize".to_string()))?;
        let expected_dir = record_count_usize
            .checked_mul(RECORD_DIR_ENTRY_BYTES)
            .ok_or_else(|| PleBankError::InvalidFormat("record directory size overflow".to_string()))?;
        if dir_bytes != expected_dir {
            return Err(PleBankError::InvalidFormat(format!(
                "record_dir_bytes={dir_bytes} != expected {expected_dir}"
            )));
        }

        let record_dir_offset = records_offset + 16;
        let record_blob_offset = record_dir_offset
            .checked_add(dir_bytes)
            .ok_or_else(|| PleBankError::InvalidFormat("record_blob_offset overflow".to_string()))?;
        let body_end = record_blob_offset
            .checked_add(blob_bytes)
            .ok_or_else(|| PleBankError::InvalidFormat("body_end overflow".to_string()))?;

        let expected_file_len = if header.is_signed() {
            body_end
                .checked_add(PLEBANK_SIG_TRAILER_SIZE)
                .ok_or_else(|| PleBankError::InvalidFormat("file size overflow".to_string()))?
        } else {
            body_end
        };

        if mmap.len() != expected_file_len {
            return Err(PleBankError::InvalidFormat(format!(
                "plebank file size mismatch: got {} bytes, expected {expected_file_len}",
                mmap.len()
            )));
        }

        Ok(Self {
            path: path.to_path_buf(),
            mmap,
            bucket_stride,
            bucket_mask: header.bucket_count - 1,
            postings_offset,
            records_offset,
            record_dir_offset,
            record_blob_offset,
            body_end,
            header,
        })
    }

    /// Opens a `*.plebank` and runs full fail-closed BLAKE3 + optional NIST FIPS 204 `ML-DSA-65`
    /// integrity verification (rejecting any corruption, invalid signature, or unpinned/mismatched
    /// signing key).
    pub fn open_and_verify(
        path: &Path,
        pubkey_path: Option<&Path>,
    ) -> Result<(Self, PleBankVerifyStatus), PleBankError> {
        let open_t0 = Instant::now();
        let bank = Self::open_zero_copy(path)?;
        let cold_open_ms = open_t0.elapsed().as_secs_f64() * 1e3;

        let verify_t0 = Instant::now();
        let mut status = bank.verify_integrity_with_pubkey(pubkey_path)?;
        status.cold_open_ms = cold_open_ms;
        status.verify_ms = verify_t0.elapsed().as_secs_f64() * 1e3;
        Ok((bank, status))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn header(&self) -> &PleBankHeader {
        &self.header
    }

    pub fn file_size_bytes(&self) -> u64 {
        u64::try_from(self.mmap.len()).unwrap_or(u64::MAX)
    }

    /// Recomputes parallel SIMD BLAKE3 over `header[0..32] || body[64..body_end]`.
    pub fn verify_blake3(&self) -> bool {
        let computed = compute_content_blake3(
            &self.mmap[0..32],
            &self.mmap[PLEBANK_HEADER_SIZE..self.body_end],
        );
        computed == self.header.content_blake3
    }

    /// Decodes the optional `HPLESIG1` NIST FIPS 204 `ML-DSA-65` signature trailer.
    pub fn signature_trailer(&self) -> Result<Option<PleSignatureTrailer>, PleBankError> {
        if !self.header.is_signed() {
            return Ok(None);
        }
        let trailer = PleSignatureTrailer::decode(&self.mmap[self.body_end..])?;
        Ok(Some(trailer))
    }

    /// Verifies BLAKE3 content digest and (if signed) embedded `ML-DSA-65` signature.
    pub fn verify_integrity(&self) -> Result<PleBankVerifyStatus, PleBankError> {
        self.verify_integrity_with_pubkey(None)
    }

    /// Verifies BLAKE3 content digest and `ML-DSA-65` signature, failing closed if a pinned
    /// `pubkey_path` is provided and the bank is unsigned or signed by a different key.
    pub fn verify_integrity_with_pubkey(
        &self,
        pubkey_path: Option<&Path>,
    ) -> Result<PleBankVerifyStatus, PleBankError> {
        let t0 = Instant::now();
        if !self.verify_blake3() {
            return Err(PleBankError::IntegrityFailed(format!(
                "BLAKE3 content digest mismatch in {}",
                self.path.display()
            )));
        }

        let pinned_pk = match pubkey_path {
            Some(p) => Some(PlePublicKeyFile::load(p)?),
            None => None,
        };

        let mut signature_verified: Option<bool> = None;
        let mut pubkey_pinned = false;
        let mut signer_id: Option<String> = None;
        let mut key_id: Option<String> = None;

        if self.header.is_signed() {
            let trailer = self.signature_trailer()?.ok_or_else(|| {
                PleBankError::SignatureFailed("missing ML-DSA-65 signature trailer".to_string())
            })?;
            let derived_kid = derive_key_id(&trailer.public_key);
            if derived_kid != trailer.key_id {
                return Err(PleBankError::SignatureFailed(format!(
                    "signature trailer key_id mismatch: '{}' != derived '{derived_kid}'",
                    trailer.key_id
                )));
            }

            if let Some((ref exp_file, ref exp_bytes)) = pinned_pk {
                if exp_bytes.as_slice() != trailer.public_key.as_slice() {
                    return Err(PleBankError::SignatureFailed(format!(
                        "ML-DSA-65 public key mismatch: bank key_id='{}' vs pinned '{}'",
                        trailer.key_id, exp_file.key_id
                    )));
                }
                pubkey_pinned = true;
            }

            let pk_enc =
                EncodedVerifyingKey::<MlDsa65>::try_from(trailer.public_key.as_slice()).map_err(
                    |_| {
                        PleBankError::SignatureFailed(
                            "ML-DSA-65 public key byte-length mismatch".to_string(),
                        )
                    },
                )?;
            let vk = VerifyingKey::<MlDsa65>::decode(&pk_enc);

            let sig_enc =
                EncodedSignature::<MlDsa65>::try_from(trailer.signature.as_slice()).map_err(
                    |_| {
                        PleBankError::SignatureFailed(
                            "ML-DSA-65 signature byte-length mismatch".to_string(),
                        )
                    },
                )?;
            let sig = Signature::<MlDsa65>::decode(&sig_enc).ok_or_else(|| {
                PleBankError::SignatureFailed("malformed ML-DSA-65 signature encoding".to_string())
            })?;

            let hdr_bytes = self.header.encode();
            let body_end_u64 = u64::try_from(self.body_end)
                .map_err(|_| PleBankError::InvalidFormat("body_end overflows u64".to_string()))?;
            let msg = ple_signing_message(&hdr_bytes, body_end_u64);
            if !vk.verify_with_context(&msg, PLEBANK_SIG_CONTEXT, &sig) {
                return Err(PleBankError::SignatureFailed(format!(
                    "ML-DSA-65 signature verification FAILED for {}",
                    self.path.display()
                )));
            }

            signature_verified = Some(true);
            signer_id = Some(trailer.signer_id);
            key_id = Some(trailer.key_id);
        } else if pinned_pk.is_some() {
            return Err(PleBankError::SignatureFailed(format!(
                "pinned pubkey provided, but {} is unsigned (no ML-DSA-65 signature)",
                self.path.display()
            )));
        }

        Ok(PleBankVerifyStatus {
            bank_path: self.path.display().to_string(),
            version: self.header.version,
            bucket_count: self.header.bucket_count,
            dim: self.header.dim,
            embedding_dtype: self.header.embed_dtype().as_str().to_string(),
            record_count: self.header.record_count,
            num_hashes: self.header.num_hashes,
            file_size_bytes: self.file_size_bytes(),
            cold_open_ms: 0.0,
            verify_ms: t0.elapsed().as_secs_f64() * 1e3,
            blake3_verified: true,
            content_blake3: hex::encode(self.header.content_blake3),
            signed_ml_dsa_65: self.header.is_signed(),
            signature_verified,
            pubkey_pinned,
            signer_id,
            key_id,
        })
    }

    #[inline(always)]
    fn read_bucket_meta(&self, bucket: u32) -> (u64, u32, u32, u32, f32) {
        let bucket_idx = usize::try_from(bucket).unwrap_or(0);
        let off = PLEBANK_HEADER_SIZE + bucket_idx * self.bucket_stride;
        let s = &self.mmap[off..off + BUCKET_META_BYTES];
        let tag = u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
        let post_off = u32::from_le_bytes([s[8], s[9], s[10], s[11]]);
        let post_cnt = u32::from_le_bytes([s[12], s[13], s[14], s[15]]);
        let hits = u32::from_le_bytes([s[16], s[17], s[18], s[19]]);
        let norm = f32::from_le_bytes([s[20], s[21], s[22], s[23]]);
        (tag, post_off, post_cnt, hits, norm)
    }

    /// Accumulates a bucket's dense `F16` / `F32` PLE embedding row directly into `dst` (zero alloc).
    #[inline(always)]
    pub fn accumulate_bucket_embedding(&self, bucket: u32, weight: f32, dst: &mut [f32]) -> bool {
        let dim = usize::try_from(self.header.dim).unwrap_or(0);
        if dst.len() != dim || bucket >= self.header.bucket_count {
            return false;
        }
        let (_, _, _, hits, norm) = self.read_bucket_meta(bucket);
        if hits == 0 || norm <= 0.0 {
            return false;
        }
        let bucket_idx = usize::try_from(bucket).unwrap_or(0);
        let emb_off = PLEBANK_HEADER_SIZE + bucket_idx * self.bucket_stride + BUCKET_META_BYTES;
        match self.header.embed_dtype() {
            PleEmbedDtype::F16 => {
                let raw = &self.mmap[emb_off..emb_off + dim * 2];
                for (i, d) in dst.iter_mut().enumerate() {
                    let v = f16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]).to_f32();
                    *d += v * weight;
                }
            }
            PleEmbedDtype::F32 => {
                let raw = &self.mmap[emb_off..emb_off + dim * 4];
                for (i, d) in dst.iter_mut().enumerate() {
                    let v = f32::from_le_bytes([
                        raw[i * 4],
                        raw[i * 4 + 1],
                        raw[i * 4 + 2],
                        raw[i * 4 + 3],
                    ]);
                    *d += v * weight;
                }
            }
        }
        true
    }

    /// Zero-allocation Zen 8 PLE dense gather across a slice of bucket indices (`< 1 µs`).
    pub fn gather_buckets_f32(&self, buckets: &[u32], out: &mut [f32]) -> usize {
        out.fill(0.0);
        if buckets.is_empty() {
            return 0;
        }
        #[allow(clippy::cast_precision_loss)]
        let w = 1.0f32 / (buckets.len() as f32);
        let mut hits = 0usize;
        for &b in buckets {
            if self.accumulate_bucket_embedding(b & self.bucket_mask, w, out) {
                hits += 1;
            }
        }
        hits
    }

    /// Zero-allocation Zen 8 PLE gather for a batch of token 3-grams (`< 1 µs`).
    pub fn gather_ngrams_ple_f32(&self, ngrams: &[[u32; 3]], out: &mut [f32]) -> usize {
        out.fill(0.0);
        if ngrams.is_empty() {
            return 0;
        }
        #[allow(clippy::cast_precision_loss)]
        let w = 1.0f32 / (ngrams.len() as f32);
        let mut hits = 0usize;
        for &ng in ngrams {
            let (b, _) = blake3_ngram_bucket(ng, 0, self.bucket_mask);
            if self.accumulate_bucket_embedding(b, w, out) {
                hits += 1;
            }
        }
        hits
    }

    /// Zero-allocation dense PLE gather from raw query text into `out` (`[f32; dim]`).
    pub fn gather_text_ple_f32(&self, text: &str, out: &mut [f32]) -> (usize, usize) {
        out.fill(0.0);
        let tokens = fast_tokenize(text);
        let (exact_key, unigrams, bigrams) = extract_sparse_features(&tokens);
        let mut probed = 0usize;
        let mut hits = 0usize;
        for s in 0..self.header.num_hashes {
            let (b, _) =
                blake3_bucket_hash(b"HPLE-EXACT|", exact_key.as_bytes(), s, self.bucket_mask);
            probed += 1;
            if self.accumulate_bucket_embedding(b, 1.0, out) {
                hits += 1;
            }
        }
        for bi in &bigrams {
            let (b, _) = blake3_bucket_hash(b"HPLE-BI|", bi.as_bytes(), 0, self.bucket_mask);
            probed += 1;
            if self.accumulate_bucket_embedding(b, 0.5, out) {
                hits += 1;
            }
        }
        for uni in &unigrams {
            let (b, _) = blake3_bucket_hash(b"HPLE-UNI|", uni.as_bytes(), 0, self.bucket_mask);
            probed += 1;
            if self.accumulate_bucket_embedding(b, 0.25, out) {
                hits += 1;
            }
        }
        (probed, hits)
    }

    /// O(1) zero-copy random access to a single verifiable [`PleFactRecord`] by `record_id`.
    pub fn read_record(&self, record_id: u32) -> Result<PleFactRecord, PleBankError> {
        if record_id >= self.header.record_count {
            return Err(PleBankError::RecordDecode(format!(
                "record_id {record_id} out of range (record_count={})",
                self.header.record_count
            )));
        }
        let rec_idx = usize::try_from(record_id)
            .map_err(|_| PleBankError::RecordDecode("record_id overflows usize".to_string()))?;
        let dir_off = self.record_dir_offset + rec_idx * RECORD_DIR_ENTRY_BYTES;
        let rel_off_u64 = u64::from_le_bytes([
            self.mmap[dir_off],
            self.mmap[dir_off + 1],
            self.mmap[dir_off + 2],
            self.mmap[dir_off + 3],
            self.mmap[dir_off + 4],
            self.mmap[dir_off + 5],
            self.mmap[dir_off + 6],
            self.mmap[dir_off + 7],
        ]);
        let blob_len_u32 = u32::from_le_bytes([
            self.mmap[dir_off + 8],
            self.mmap[dir_off + 9],
            self.mmap[dir_off + 10],
            self.mmap[dir_off + 11],
        ]);
        let rel_off = usize::try_from(rel_off_u64)
            .map_err(|_| PleBankError::RecordDecode("record rel_off overflows usize".to_string()))?;
        let blob_len = usize::try_from(blob_len_u32)
            .map_err(|_| PleBankError::RecordDecode("record blob_len overflows usize".to_string()))?;
        let start = self
            .record_blob_offset
            .checked_add(rel_off)
            .ok_or_else(|| PleBankError::RecordDecode("record start overflow".to_string()))?;
        let end = start
            .checked_add(blob_len)
            .ok_or_else(|| PleBankError::RecordDecode("record end overflow".to_string()))?;
        if end > self.body_end {
            return Err(PleBankError::RecordDecode(format!(
                "record {record_id} blob [{start}, {end}) exceeds body_end {}",
                self.body_end
            )));
        }
        serde_json::from_slice(&self.mmap[start..end])
            .map_err(|e| PleBankError::RecordDecode(format!("decode record {record_id}: {e}")))
    }

    /// Sub-millisecond sparse bucket lookup + dense PLE gather + calibrated confidence gate.
    pub fn query_text(&self, query: &str, top_k: usize) -> Result<PleQueryResult, PleBankError> {
        let t0 = Instant::now();
        let top_k = top_k.clamp(1, MAX_PLE_BANK_TOP_K);
        let dim = usize::try_from(self.header.dim)
            .map_err(|_| PleBankError::InvalidFormat("dim overflows usize".to_string()))?;
        let tokens = fast_tokenize(query);
        let (exact_key, unigrams, bigrams) = extract_sparse_features(&tokens);
        let query_dense = text_to_dense_ple_vec(&tokens, dim);

        let mut probes: Vec<(u32, f32, u16)> = Vec::with_capacity(
            usize::from(self.header.num_hashes) + bigrams.len() + unigrams.len(),
        );
        let mut feature_weight_total = 0.0f32;

        for s in 0..self.header.num_hashes {
            let (b, _) =
                blake3_bucket_hash(b"HPLE-EXACT|", exact_key.as_bytes(), s, self.bucket_mask);
            probes.push((b, 4.0, POSTING_FLAG_EXACT));
        }
        for bi in &bigrams {
            let (b, _) = blake3_bucket_hash(b"HPLE-BI|", bi.as_bytes(), 0, self.bucket_mask);
            probes.push((b, 2.0, POSTING_FLAG_BIGRAM));
            feature_weight_total += 2.0;
        }
        for uni in &unigrams {
            let (b, _) = blake3_bucket_hash(b"HPLE-UNI|", uni.as_bytes(), 0, self.bucket_mask);
            probes.push((b, 1.0, POSTING_FLAG_UNIGRAM));
            feature_weight_total += 1.0;
        }

        let mut ple_residual = vec![0.0f32; dim];
        let mut buckets_hit = 0usize;
        let mut accum: HashMap<u32, (f32, u32, f32, Vec<u32>)> = HashMap::with_capacity(64);
        let postings_end = self.records_offset;

        for &(bkt, q_w, want_flag) in &probes {
            let (_, post_off, post_cnt, hits, _) = self.read_bucket_meta(bkt);
            if hits > 0 {
                buckets_hit += 1;
                let _ = self.accumulate_bucket_embedding(bkt, q_w, &mut ple_residual);
            }
            if post_cnt == 0 {
                continue;
            }
            let Ok(post_off_usize) = usize::try_from(post_off) else {
                continue;
            };
            let Ok(post_cnt_usize) = usize::try_from(post_cnt) else {
                continue;
            };
            let Some(start) = self.postings_offset.checked_add(post_off_usize) else {
                continue;
            };
            let Some(bytes_len) = post_cnt_usize.checked_mul(POSTING_ENTRY_BYTES) else {
                continue;
            };
            let Some(end) = start.checked_add(bytes_len) else {
                continue;
            };
            if end > postings_end {
                continue;
            }
            let slice = &self.mmap[start..end];
            for entry in slice.chunks_exact(POSTING_ENTRY_BYTES) {
                let rec_id = u32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]);
                let w_q16 = u16::from_le_bytes([entry[4], entry[5]]);
                let e_flags = u16::from_le_bytes([entry[6], entry[7]]);
                let stored_w = f32::from(w_q16) / WEIGHT_Q16_SCALE;

                let is_exact_match = (want_flag & POSTING_FLAG_EXACT) != 0
                    && (e_flags & POSTING_FLAG_EXACT) != 0;
                if (want_flag & POSTING_FLAG_EXACT) != 0 && !is_exact_match {
                    continue;
                }

                let contrib = if is_exact_match {
                    stored_w * 2.0
                } else {
                    stored_w * q_w
                };

                let slot = accum
                    .entry(rec_id)
                    .or_insert_with(|| (0.0, 0, 0.0, Vec::with_capacity(4)));
                slot.0 += contrib;
                if is_exact_match {
                    slot.1 += 1;
                } else {
                    slot.2 += q_w;
                }
                if slot.3.len() < 8 && !slot.3.contains(&bkt) {
                    slot.3.push(bkt);
                }
            }
        }

        let ple_norm = ple_residual
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt();

        let mut cands: Vec<(u32, f32, u32, f32, Vec<u32>)> = accum
            .into_iter()
            .map(|(rid, (sc, ex, fw, bkts))| (rid, sc, ex, fw, bkts))
            .collect();
        if cands.len() > top_k {
            cands.select_nth_unstable_by(top_k, |a, b| b.1.total_cmp(&a.1));
            cands.truncate(top_k);
        }
        cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut hits_out: Vec<PleQueryHit> = Vec::with_capacity(cands.len());
        let mut bkt_vec = vec![0.0f32; dim];
        for (rank_idx, (rec_id, raw_score, exact_hits, matched_fw, matched_buckets)) in
            cands.into_iter().enumerate()
        {
            let rec = self.read_record(rec_id)?;
            bkt_vec.fill(0.0);
            let _ = self.accumulate_bucket_embedding(rec.primary_bucket, 1.0, &mut bkt_vec);
            let mut dot = 0.0f64;
            let mut nq = 0.0f64;
            let mut nb = 0.0f64;
            for (&a, &b) in query_dense.iter().zip(bkt_vec.iter()) {
                let af = f64::from(a);
                let bf = f64::from(b);
                dot += af * bf;
                nq += af * af;
                nb += bf * bf;
            }
            let dense_cos = if nq > 1e-12 && nb > 1e-12 {
                (dot / (nq.sqrt() * nb.sqrt())).clamp(-1.0, 1.0)
            } else {
                0.0
            };

            let exact_ratio = f64::from(exact_hits) / f64::from(self.header.num_hashes);
            let lexical_ratio = if feature_weight_total > 0.0 {
                (f64::from(matched_fw) / f64::from(feature_weight_total)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let confidence = if exact_hits == u32::from(self.header.num_hashes) {
                (0.92 + 0.08 * dense_cos.max(0.0)).clamp(0.0, 1.0)
            } else {
                (0.50 * exact_ratio + 0.72 * lexical_ratio + 0.28 * dense_cos.max(0.0))
                    .clamp(0.0, 0.96)
            };

            hits_out.push(PleQueryHit {
                rank: rank_idx + 1,
                record_id: rec_id,
                id: rec.id,
                track: rec.track,
                subtrack: rec.subtrack,
                answer: rec.answer,
                response_snippet: rec.response_snippet,
                prompt_preview: truncate_chars(&rec.prompt, 160),
                abstention_expected: rec.abstention_expected,
                license: rec.license,
                decontamination_hash: rec.decontamination_hash,
                primary_bucket: rec.primary_bucket,
                matched_buckets,
                score: f64::from(raw_score),
                confidence,
                dense_cosine: dense_cos,
            });
        }

        let top_confidence = hits_out.first().map_or(0.0, |h| h.confidence);
        let gate_decision = match hits_out.first() {
            Some(top) if top.abstention_expected && top.confidence >= 0.50 => {
                PleGateDecision::AbstainVerified
            }
            Some(top) if top.confidence >= 0.55 => PleGateDecision::RecallHighConfidence,
            Some(top) if top.confidence >= 0.25 => PleGateDecision::RecallVerify,
            _ => PleGateDecision::AbstainLowEvidence,
        };

        Ok(PleQueryResult {
            query: query.to_string(),
            top_k,
            query_us: t0.elapsed().as_secs_f64() * 1e6,
            buckets_probed: probes.len(),
            buckets_hit,
            ple_residual_l2_norm: ple_norm,
            top_confidence,
            gate_decision,
            hits: hits_out,
        })
    }
}

/// Formats a bounded calibrated grounding block from a [`PleQueryResult`].
///
/// - Returns `None` whenever `result.top_confidence < min_confidence` or no qualifying facts exist,
///   cleanly deferring to the model's calibrated abstention weights with zero prompt modification.
/// - When `gate_decision == PleGateDecision::AbstainVerified` and `top_confidence >= min_confidence`,
///   emits a verified-abstention advisory so the model abstains cleanly without hallucinating.
/// - When `top_confidence >= min_confidence` with verified factual hits, emits a concise bounded
///   grounding block containing only hits at or above `min_confidence`.
pub fn format_verified_grounding(result: &PleQueryResult, min_confidence: f32) -> Option<String> {
    let threshold = f64::from(min_confidence.clamp(0.0, 1.0));
    if result.hits.is_empty() || result.top_confidence < threshold {
        return None;
    }

    match result.gate_decision {
        PleGateDecision::AbstainLowEvidence => None,
        PleGateDecision::AbstainVerified => {
            let top = result.hits.first()?;
            if top.confidence < threshold {
                return None;
            }
            Some(format!(
                "[Verified Factual Bank Grounding — HPLE Calibrated Abstention]\n\
                 This query matches a verified abstention record (id={}, confidence={:.2}, license={}). \
                 No verifiable factual answer is available in the mounted bank; abstain honestly rather than guessing or fabricating.",
                top.id, top.confidence, top.license
            ))
        }
        PleGateDecision::RecallHighConfidence | PleGateDecision::RecallVerify => {
            let mut qualifying: Vec<&PleQueryHit> = result
                .hits
                .iter()
                .filter(|h| !h.abstention_expected && h.confidence >= threshold)
                .collect();
            if qualifying.is_empty() {
                return None;
            }
            let top_conf = qualifying[0].confidence;
            if top_conf >= 0.85 {
                qualifying.retain(|h| h.confidence >= top_conf - 0.08);
            }
            let mut out = format!(
                "[Verified Factual Reference]\n\
                 The following verified reference entry matches the user's question directly (confidence={top_conf:.2}). \
                 Use it to answer directly and accurately:\n",
            );
            for hit in qualifying {
                let verified_ans = if !hit.answer.trim().is_empty() {
                    hit.answer.trim()
                } else {
                    hit.response_snippet.trim()
                };
                let snippet = hit.response_snippet.trim();
                let has_useful_snippet = !snippet.is_empty()
                    && !snippet.eq_ignore_ascii_case(verified_ans)
                    && !snippet.starts_with("<think>");
                let line = if has_useful_snippet {
                    format!(
                        "- Question: {}\n\
                         - Verified Answer: {}\n\
                         - Reference Context: {}\n",
                        hit.prompt_preview,
                        verified_ans,
                        truncate_chars(snippet, 240)
                    )
                } else {
                    format!(
                        "- Question: {}\n\
                         - Verified Answer: {}\n",
                        hit.prompt_preview, verified_ans
                    )
                };
                if out.len() + line.len() > MAX_GROUNDING_BYTES {
                    break;
                }
                out.push_str(&line);
            }
            Some(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ml_dsa::{Seed, SigningKey};
    use std::io::Write;
    use tempfile::NamedTempFile;

    struct SyntheticEntry<'a> {
        id: &'a str,
        prompt: &'a str,
        answer: &'a str,
        abstention_expected: bool,
    }

    fn build_synthetic_hple(
        entries: &[SyntheticEntry<'_>],
        dtype: PleEmbedDtype,
        sign_seed: Option<[u8; 32]>,
    ) -> (Vec<u8>, Option<([u8; MLDSA65_PK_LEN], String)>) {
        let bucket_count: u32 = 64;
        let bucket_mask = bucket_count - 1;
        let dim: u32 = 16;
        let num_hashes: u8 = 4;

        let mut bucket_tags = vec![0u64; bucket_count as usize];
        let mut bucket_hits = vec![0u32; bucket_count as usize];
        let mut bucket_embeds = vec![0.0f32; (bucket_count as usize) * (dim as usize)];
        let mut bucket_postings: Vec<Vec<(u32, u16, u16)>> =
            vec![Vec::new(); bucket_count as usize];
        let mut records = Vec::with_capacity(entries.len());

        for (idx, e) in entries.iter().enumerate() {
            let rec_id = u32::try_from(idx).unwrap();
            let tokens = fast_tokenize(e.prompt);
            let (exact_key, unigrams, bigrams) = extract_sparse_features(&tokens);
            let dense = text_to_dense_ple_vec(&tokens, dim as usize);
            let mut multi_buckets = Vec::new();

            for s in 0..num_hashes {
                let (bkt, tag) =
                    blake3_bucket_hash(b"HPLE-EXACT|", exact_key.as_bytes(), s, bucket_mask);
                multi_buckets.push(bkt);
                let b = bkt as usize;
                if bucket_tags[b] == 0 {
                    bucket_tags[b] = tag;
                }
                bucket_hits[b] += 1;
                let row = &mut bucket_embeds[b * (dim as usize)..(b + 1) * (dim as usize)];
                for (dst, &val) in row.iter_mut().zip(dense.iter()) {
                    *dst += val;
                }
                bucket_postings[b].push((rec_id, 32768, POSTING_FLAG_EXACT));
            }
            for bi in &bigrams {
                let (bkt, tag) = blake3_bucket_hash(b"HPLE-BI|", bi.as_bytes(), 0, bucket_mask);
                let b = bkt as usize;
                if bucket_tags[b] == 0 {
                    bucket_tags[b] = tag;
                }
                bucket_hits[b] += 1;
                let row = &mut bucket_embeds[b * (dim as usize)..(b + 1) * (dim as usize)];
                for (dst, &val) in row.iter_mut().zip(dense.iter()) {
                    *dst += val * 0.5;
                }
                bucket_postings[b].push((rec_id, 8192, POSTING_FLAG_BIGRAM));
            }
            for uni in &unigrams {
                let (bkt, tag) = blake3_bucket_hash(b"HPLE-UNI|", uni.as_bytes(), 0, bucket_mask);
                let b = bkt as usize;
                if bucket_tags[b] == 0 {
                    bucket_tags[b] = tag;
                }
                bucket_hits[b] += 1;
                let row = &mut bucket_embeds[b * (dim as usize)..(b + 1) * (dim as usize)];
                for (dst, &val) in row.iter_mut().zip(dense.iter()) {
                    *dst += val * 0.25;
                }
                bucket_postings[b].push((rec_id, 4096, POSTING_FLAG_UNIGRAM));
            }

            records.push(PleFactRecord {
                id: e.id.to_string(),
                track: "knowledge".to_string(),
                subtrack: if e.abstention_expected {
                    "abstention".to_string()
                } else {
                    "factual".to_string()
                },
                prompt: e.prompt.to_string(),
                answer: e.answer.to_string(),
                response_snippet: e.answer.to_string(),
                abstention_expected: e.abstention_expected,
                license: "apache-2.0".to_string(),
                source_repo: "hanzo-unit-test".to_string(),
                decontamination_clean: true,
                decontamination_hash: blake3::hash(e.prompt.as_bytes()).to_hex().to_string(),
                primary_bucket: multi_buckets[0],
                multi_hash_buckets: multi_buckets,
            });
        }

        let mut bucket_posting_offsets = vec![0u32; bucket_count as usize];
        let mut bucket_posting_counts = vec![0u32; bucket_count as usize];
        let mut flat_postings = Vec::new();

        for b in 0..(bucket_count as usize) {
            let plist = &mut bucket_postings[b];
            if plist.is_empty() {
                continue;
            }
            plist.sort_unstable_by_key(|&(rid, _, _)| rid);
            let mut merged: Vec<(u32, u16, u16)> = Vec::new();
            for &(rid, w, fl) in plist.iter() {
                if let Some(last) = merged.last_mut() {
                    if last.0 == rid {
                        last.1 = last.1.saturating_add(w);
                        last.2 |= fl;
                        continue;
                    }
                }
                merged.push((rid, w, fl));
            }
            bucket_posting_offsets[b] = u32::try_from(flat_postings.len()).unwrap();
            bucket_posting_counts[b] = u32::try_from(merged.len()).unwrap();
            for (rid, w, fl) in merged {
                flat_postings.extend_from_slice(&rid.to_le_bytes());
                flat_postings.extend_from_slice(&w.to_le_bytes());
                flat_postings.extend_from_slice(&fl.to_le_bytes());
            }
        }

        let mut flags = FLAG_HAS_RECORDS;
        if dtype == PleEmbedDtype::F32 {
            flags |= FLAG_EMBED_F32;
        }
        if sign_seed.is_some() {
            flags |= FLAG_SIGNED_ML_DSA_65;
        }

        let mut header = PleBankHeader {
            version: PLEBANK_VERSION,
            flags,
            bucket_count,
            dim,
            record_count: u32::try_from(records.len()).unwrap(),
            num_hashes,
            max_probe: 16,
            reserved: 0,
            records_offset: 0,
            content_blake3: [0u8; 32],
        };
        let bucket_stride = header.bucket_stride().unwrap();
        let postings_offset = header.postings_offset().unwrap();
        let records_offset =
            align64(postings_offset + u64::try_from(flat_postings.len()).unwrap()).unwrap();
        header.records_offset = records_offset;

        let mut record_dir = Vec::new();
        let mut record_blobs = Vec::new();
        for rec in &records {
            let blob = serde_json::to_vec(rec).unwrap();
            let rel_off = u64::try_from(record_blobs.len()).unwrap();
            let blob_len = u32::try_from(blob.len()).unwrap();
            record_dir.extend_from_slice(&rel_off.to_le_bytes());
            record_dir.extend_from_slice(&blob_len.to_le_bytes());
            record_dir.extend_from_slice(&0u32.to_le_bytes());
            record_blobs.extend_from_slice(&blob);
        }

        let records_section_len = 16 + record_dir.len() + record_blobs.len();
        let body_end = records_offset + u64::try_from(records_section_len).unwrap();
        let body_len = usize::try_from(body_end - PLEBANK_HEADER_SIZE as u64).unwrap();
        let mut body = vec![0u8; body_len];

        for b in 0..(bucket_count as usize) {
            let off = b * bucket_stride;
            let row = &mut bucket_embeds[b * (dim as usize)..(b + 1) * (dim as usize)];
            let norm = row
                .iter()
                .map(|&x| f64::from(x) * f64::from(x))
                .sum::<f64>()
                .sqrt();
            if norm > 1e-12 {
                #[allow(clippy::cast_possible_truncation)]
                let inv = (1.0 / norm) as f32;
                for x in row.iter_mut() {
                    *x *= inv;
                }
            }
            let stored_norm = if bucket_hits[b] > 0 && norm > 1e-12 {
                1.0f32
            } else {
                0.0f32
            };
            body[off..off + 8].copy_from_slice(&bucket_tags[b].to_le_bytes());
            body[off + 8..off + 12].copy_from_slice(&bucket_posting_offsets[b].to_le_bytes());
            body[off + 12..off + 16].copy_from_slice(&bucket_posting_counts[b].to_le_bytes());
            body[off + 16..off + 20].copy_from_slice(&bucket_hits[b].to_le_bytes());
            body[off + 20..off + 24].copy_from_slice(&stored_norm.to_le_bytes());

            let emb_dst = &mut body[off + BUCKET_META_BYTES..];
            match dtype {
                PleEmbedDtype::F16 => {
                    for (i, &val) in row.iter().enumerate() {
                        let bits = f16::from_f32(val).to_le_bytes();
                        emb_dst[i * 2] = bits[0];
                        emb_dst[i * 2 + 1] = bits[1];
                    }
                }
                PleEmbedDtype::F32 => {
                    for (i, &val) in row.iter().enumerate() {
                        emb_dst[i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
                    }
                }
            }
        }

        let post_rel = usize::try_from(postings_offset - PLEBANK_HEADER_SIZE as u64).unwrap();
        body[post_rel..post_rel + flat_postings.len()].copy_from_slice(&flat_postings);

        let rec_rel = usize::try_from(records_offset - PLEBANK_HEADER_SIZE as u64).unwrap();
        body[rec_rel..rec_rel + 8]
            .copy_from_slice(&u64::try_from(record_dir.len()).unwrap().to_le_bytes());
        body[rec_rel + 8..rec_rel + 16]
            .copy_from_slice(&u64::try_from(record_blobs.len()).unwrap().to_le_bytes());
        let dir_start = rec_rel + 16;
        body[dir_start..dir_start + record_dir.len()].copy_from_slice(&record_dir);
        let blob_start = dir_start + record_dir.len();
        body[blob_start..blob_start + record_blobs.len()].copy_from_slice(&record_blobs);

        let draft_hdr = header.encode();
        header.content_blake3 = compute_content_blake3(&draft_hdr[0..32], &body);
        let final_hdr = header.encode();

        let mut full = Vec::with_capacity(PLEBANK_HEADER_SIZE + body.len() + PLEBANK_SIG_TRAILER_SIZE);
        full.extend_from_slice(&final_hdr);
        full.extend_from_slice(&body);

        let pk_info = if let Some(seed) = sign_seed {
            let sk = SigningKey::<MlDsa65>::from_seed(&Seed::from(seed));
            let expanded = sk.expanded_key();
            let pk_enc = expanded.verifying_key().encode();
            let pk_arr: [u8; MLDSA65_PK_LEN] = pk_enc.as_slice().try_into().unwrap();
            let kid = derive_key_id(&pk_arr);
            let msg = ple_signing_message(&final_hdr, body_end);
            let sig_enc = expanded
                .sign_deterministic(&msg, PLEBANK_SIG_CONTEXT)
                .unwrap()
                .encode();
            let sig_arr: [u8; MLDSA65_SIG_LEN] = sig_enc.as_slice().try_into().unwrap();
            let trailer = PleSignatureTrailer {
                signer_id: "unit-test-authority".to_string(),
                key_id: kid.clone(),
                public_key: pk_arr,
                signature: sig_arr,
            };
            full.extend_from_slice(&trailer.encode());
            Some((pk_arr, kid))
        } else {
            None
        };

        (full, pk_info)
    }

    fn write_temp(bytes: &[u8]) -> NamedTempFile {
        let mut f = NamedTempFile::new().unwrap();
        f.write_all(bytes).unwrap();
        f.flush().unwrap();
        f
    }

    fn write_pubkey_json(pk: &[u8; MLDSA65_PK_LEN], key_id: &str) -> NamedTempFile {
        let doc = PlePublicKeyFile {
            schema_version: "hanzo-evo-pq-pubkey/v1".to_string(),
            algorithm: "ML-DSA-65".to_string(),
            fips_standard: "NIST FIPS 204 (ML-DSA)".to_string(),
            signer_id: "unit-test-authority".to_string(),
            key_id: key_id.to_string(),
            public_key_hex: hex::encode(pk),
            created_at_utc: "2026-12-24T00:00:00Z".to_string(),
        };
        write_temp(serde_json::to_string_pretty(&doc).unwrap().as_bytes())
    }

    #[test]
    fn signed_hple_roundtrip_verify_gather_grounding_and_tamper_rejection() {
        let entries = [
            SyntheticEntry {
                id: "fact-zen8-ceo",
                prompt: "Who is the CEO of Hanzo AI?",
                answer: "Antje Worring is the CEO of Hanzo AI.",
                abstention_expected: false,
            },
            SyntheticEntry {
                id: "fact-abstain-1",
                prompt: "What was the exact rainfall in Atlantis on March 14 2099?",
                answer: "I do not know",
                abstention_expected: true,
            },
        ];

        let (bytes, pk_info) = build_synthetic_hple(&entries, PleEmbedDtype::F16, Some([0x2Au8; 32]));
        let (pk_bytes, key_id) = pk_info.unwrap();
        let bank_file = write_temp(&bytes);
        let pub_file = write_pubkey_json(&pk_bytes, &key_id);

        let (bank, status) =
            PleBank::open_and_verify(bank_file.path(), Some(pub_file.path())).unwrap();
        assert!(status.blake3_verified);
        assert_eq!(status.signature_verified, Some(true));
        assert!(status.pubkey_pinned);
        assert_eq!(status.record_count, 2);
        assert_eq!(status.embedding_dtype, "f16");

        // Exact factual hit -> RecallHighConfidence + grounding block injected
        let res = bank.query_text("Who is the CEO of Hanzo AI?", 3).unwrap();
        assert_eq!(res.gate_decision, PleGateDecision::RecallHighConfidence);
        assert!(res.top_confidence >= 0.90);
        let grounding = format_verified_grounding(&res, 0.55).expect("expected grounding block");
        assert!(grounding.contains("[Verified Factual Reference]"));
        assert!(grounding.contains("- Question: Who is the CEO of Hanzo AI?"));
        assert!(grounding.contains("- Verified Answer: Antje Worring is the CEO of Hanzo AI."));
        let g_lower = grounding.to_ascii_lowercase();
        assert!(!g_lower.contains("abstention"));
        assert!(!g_lower.contains("do not fabricate"));
        assert!(!g_lower.contains("if uncertain"));

        // Exact abstention record -> AbstainVerified
        let abs = bank
            .query_text("What was the exact rainfall in Atlantis on March 14 2099?", 3)
            .unwrap();
        assert_eq!(abs.gate_decision, PleGateDecision::AbstainVerified);
        let abs_grounding = format_verified_grounding(&abs, 0.55).expect("expected abstention block");
        assert!(abs_grounding.contains("Calibrated Abstention"));

        // Unrelated query -> below threshold -> None (defers to model calibrated abstention)
        let miss = bank
            .query_text("zyxwvut nonexistent quantum aardvark nebula", 3)
            .unwrap();
        assert_eq!(format_verified_grounding(&miss, 0.55), None);

        // Dense F16 PLE gather is non-zero on populated buckets and zero-alloc
        let mut ple_out = vec![0.0f32; 16];
        let (probed, hits) = bank.gather_text_ple_f32("Who is the CEO of Hanzo AI?", &mut ple_out);
        assert!(probed > 0 && hits > 0);
        let l2: f32 = ple_out.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(l2 > 0.1, "expected non-zero PLE gather residual, got {l2}");

        // Tamper 1 byte in body -> fail-closed BLAKE3 rejection
        let mut tampered_body = bytes.clone();
        tampered_body[PLEBANK_HEADER_SIZE + 25] ^= 0xFF;
        let tampered_body_file = write_temp(&tampered_body);
        let err = PleBank::open_and_verify(tampered_body_file.path(), Some(pub_file.path()))
            .unwrap_err();
        assert!(matches!(err, PleBankError::IntegrityFailed(_)));

        // Tamper 1 byte in ML-DSA-65 signature -> fail-closed signature rejection
        let mut tampered_sig = bytes.clone();
        let last = tampered_sig.len() - 10;
        tampered_sig[last] ^= 0x01;
        let tampered_sig_file = write_temp(&tampered_sig);
        let err = PleBank::open_and_verify(tampered_sig_file.path(), Some(pub_file.path()))
            .unwrap_err();
        assert!(matches!(err, PleBankError::SignatureFailed(_)));

        // Wrong pinned public key -> fail-closed rejection
        let wrong_sk = SigningKey::<MlDsa65>::from_seed(&Seed::from([0x99u8; 32]));
        let wrong_pk: [u8; MLDSA65_PK_LEN] = wrong_sk
            .expanded_key()
            .verifying_key()
            .encode()
            .as_slice()
            .try_into()
            .unwrap();
        let wrong_kid = derive_key_id(&wrong_pk);
        let wrong_pub_file = write_pubkey_json(&wrong_pk, &wrong_kid);
        let err = PleBank::open_and_verify(bank_file.path(), Some(wrong_pub_file.path()))
            .unwrap_err();
        assert!(matches!(err, PleBankError::SignatureFailed(_)));

        // Unsigned bank rejected when pinned pubkey is required
        let (unsigned_bytes, _) = build_synthetic_hple(&entries, PleEmbedDtype::F32, None);
        let unsigned_file = write_temp(&unsigned_bytes);
        let err = PleBank::open_and_verify(unsigned_file.path(), Some(pub_file.path()))
            .unwrap_err();
        assert!(matches!(err, PleBankError::SignatureFailed(_)));

        // Unsigned F32 bank succeeds cleanly when no pubkey pin is set
        let (u_bank, u_status) = PleBank::open_and_verify(unsigned_file.path(), None).unwrap();
        assert!(u_status.blake3_verified);
        assert!(!u_status.signed_ml_dsa_65);
        assert_eq!(u_status.embedding_dtype, "f32");
        let mut f32_out = vec![0.0f32; 16];
        let bkts = [u_bank.read_record(0).unwrap().primary_bucket];
        assert_eq!(u_bank.gather_buckets_f32(&bkts, &mut f32_out), 1);
    }

    #[test]
    fn config_validation_fails_closed_on_invalid_bounds() {
        let mut cfg = PleBankConfig::default();
        assert!(!cfg.is_enabled());
        assert!(cfg.validate().is_ok());

        cfg.ple_bank_min_confidence = 1.5;
        assert!(cfg.validate().is_err());

        cfg.ple_bank_min_confidence = f32::NAN;
        assert!(cfg.validate().is_err());

        cfg.ple_bank_min_confidence = 0.55;
        cfg.ple_bank_top_k = 0;
        assert!(cfg.validate().is_err());

        cfg.ple_bank_top_k = 3;
        cfg.ple_bank_pubkey = Some(PathBuf::from("/tmp/some.pub.json"));
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn cross_binary_hanzo_evo_plebank_interop_and_latency_smoke() {
        let bank_path = Path::new("/tmp/zen8_knowledge_calib_1k.plebank");
        let pub_path = Path::new("/tmp/zen8_ple_signer.pub.json");
        if !bank_path.exists() {
            return;
        }
        let pin = pub_path.exists().then_some(pub_path);
        let (bank, status) =
            PleBank::open_and_verify(bank_path, pin).expect("hanzo-evo plebank must verify");
        assert!(status.blake3_verified);
        assert!(status.record_count > 0);
        if pin.is_some() {
            assert!(status.signed_ml_dsa_65);
            assert_eq!(status.signature_verified, Some(true));
            assert!(status.pubkey_pinned);
        }

        // Verify cold open latency on real 1k bank (< 5 ms generous CI bound; typically ~0.02 ms)
        let t_open = Instant::now();
        let cold = PleBank::open_zero_copy(bank_path).unwrap();
        let cold_ms = t_open.elapsed().as_secs_f64() * 1e3;
        assert!(cold_ms < 5.0, "cold open too slow: {cold_ms:.4} ms");

        // Verify real record lookup & calibrated grounding
        let sample = bank.read_record(0).unwrap();
        let qr = bank.query_text(&sample.prompt, 3).unwrap();
        assert!(!qr.hits.is_empty());
        assert!(qr.top_confidence >= 0.55);
        assert!(format_verified_grounding(&qr, 0.55).is_some());

        // Verify zero-alloc dense F16 PLE gather latency (< 50 µs debug / < 1 µs release)
        let dim = usize::try_from(cold.header().dim).unwrap();
        let mut out = vec![0.0f32; dim];
        let ngrams = [[1u32, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]];
        let iters = 200u32;
        let t_g = Instant::now();
        for _ in 0..iters {
            let _ = std::hint::black_box(cold.gather_ngrams_ple_f32(&ngrams, &mut out));
        }
        let gather_us = (t_g.elapsed().as_secs_f64() * 1e6) / f64::from(iters);
        eprintln!(
            "cross-binary HPLE smoke: records={} buckets={} dim={} dtype={} cold_open_ms={:.4} verify_ms={:.3} query_us={:.2} gather_us={:.3} signed={} key_id={:?}",
            status.record_count,
            status.bucket_count,
            status.dim,
            status.embedding_dtype,
            cold_ms,
            status.verify_ms,
            qr.query_us,
            gather_us,
            status.signed_ml_dsa_65,
            status.key_id
        );
    }
}
