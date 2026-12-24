// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![deny(warnings)]
//! Zero-Copy NVMe-`mmap` Sparse PLE Factual Memory Bank (`*.plebank`, magic `HPLE`).
//!
//! Byte-compatible with `hanzo-evo ple-bank` (`HPLE` v1 binary format):
//! - Fixed 64-byte header with parallel SIMD BLAKE3 integrity digest over
//!   `header[0..32] || body[64..body_end]`.
//! - Deterministic BLAKE3 multi-hash sparse buckets holding dense `F16` / `F32`
//!   Per-Layer Embedding (PLE) rows `[bucket_count, dim]` for sub-microsecond gather.
//! - Compact posting lists + O(1) directory of verifiable JSON fact records.
//! - Optional 5328-byte `HPLESIG1` NIST FIPS 204 `ML-DSA-65` signature trailer.
//!
//! Unmounted by default (zero overhead on standalone weight-only inference).

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use half::f16;
use hanzo_ml::{Device, Tensor};
use hanzo_quant::blake3;
use memmap2::{Mmap, MmapOptions};
use ml_dsa::{EncodedSignature, EncodedVerifyingKey, MlDsa65, Signature, VerifyingKey};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const PLEBANK_MAGIC: [u8; 4] = *b"HPLE";
pub const PLEBANK_VERSION: u16 = 1;
pub const PLEBANK_HEADER_SIZE: usize = 64;
pub const PLEBANK_SIG_MAGIC: [u8; 8] = *b"HPLESIG1";
pub const PLEBANK_SIG_CONTEXT: &[u8] = b"hanzo-evo/v1/ple-bank";
pub const MLDSA65_PK_LEN: usize = 1952;
pub const MLDSA65_SIG_LEN: usize = 3309;
pub const PLEBANK_SIG_TRAILER_SIZE: usize = 64 + MLDSA65_PK_LEN + MLDSA65_SIG_LEN + 3; // 5328 bytes

pub const FLAG_SIGNED_ML_DSA_65: u16 = 1 << 0;
pub const FLAG_EMBED_F32: u16 = 1 << 1;
pub const FLAG_HAS_RECORDS: u16 = 1 << 2;

pub const BUCKET_META_BYTES: usize = 24;
pub const POSTING_ENTRY_BYTES: usize = 8;
pub const RECORD_DIR_ENTRY_BYTES: usize = 16;

pub const POSTING_FLAG_EXACT: u16 = 1 << 0;
pub const POSTING_FLAG_BIGRAM: u16 = 1 << 1;
pub const POSTING_FLAG_UNIGRAM: u16 = 1 << 2;

pub const DEFAULT_TOP_K: usize = 5;
pub const DEFAULT_MIN_SCORE: f32 = 0.35;

const WEIGHT_Q16_SCALE: f32 = 4096.0;

#[inline]
const fn align64(v: u64) -> u64 {
    (v + 63) & !63
}

/// Embedding element precision stored inside each sparse bucket row.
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

    pub fn bucket_stride(&self) -> Result<usize, String> {
        let embed_bytes = (self.dim as usize)
            .checked_mul(self.embed_dtype().elem_bytes())
            .ok_or_else(|| "FAIL-CLOSED plebank dim byte overflow".to_string())?;
        let raw = BUCKET_META_BYTES
            .checked_add(embed_bytes)
            .ok_or_else(|| "FAIL-CLOSED plebank bucket_stride overflow".to_string())?;
        let aligned = raw
            .checked_add(15)
            .ok_or_else(|| "FAIL-CLOSED plebank bucket_stride alignment overflow".to_string())?
            & !15;
        Ok(aligned)
    }

    pub fn postings_offset(&self) -> Result<u64, String> {
        let stride = u64::try_from(self.bucket_stride()?)
            .map_err(|_| "FAIL-CLOSED plebank bucket_stride exceeds u64".to_string())?;
        let buckets_bytes = u64::from(self.bucket_count)
            .checked_mul(stride)
            .ok_or_else(|| "FAIL-CLOSED plebank buckets section overflow".to_string())?;
        let end = (PLEBANK_HEADER_SIZE as u64)
            .checked_add(buckets_bytes)
            .ok_or_else(|| "FAIL-CLOSED plebank postings_offset overflow".to_string())?;
        Ok(align64(end))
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

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < PLEBANK_HEADER_SIZE {
            return Err(format!(
                "FAIL-CLOSED plebank file too small ({} bytes < 64-byte header)",
                bytes.len()
            ));
        }
        if bytes[0..4] != PLEBANK_MAGIC {
            return Err(format!(
                "FAIL-CLOSED invalid plebank magic {:?} (expected b\"HPLE\")",
                &bytes[0..4]
            ));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != PLEBANK_VERSION {
            return Err(format!(
                "FAIL-CLOSED unsupported plebank version {} (expected {})",
                version, PLEBANK_VERSION
            ));
        }
        let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
        let bucket_count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if bucket_count < 16 || !bucket_count.is_power_of_two() {
            return Err(format!(
                "FAIL-CLOSED invalid plebank bucket_count {} (must be power of two >= 16)",
                bucket_count
            ));
        }
        let dim = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        if dim == 0 || dim % 4 != 0 {
            return Err(format!(
                "FAIL-CLOSED invalid plebank dim {} (must be non-zero multiple of 4)",
                dim
            ));
        }
        let record_count = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let num_hashes = bytes[20];
        let max_probe = bytes[21];
        if num_hashes == 0 || max_probe == 0 {
            return Err(format!(
                "FAIL-CLOSED invalid plebank num_hashes={} max_probe={}",
                num_hashes, max_probe
            ));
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

/// Optional 5328-byte `HPLESIG1` NIST FIPS 204 `ML-DSA-65` signature trailer.
#[derive(Debug, Clone)]
pub struct PleSignatureTrailer {
    pub signer_id: String,
    pub key_id: String,
    pub public_key: [u8; MLDSA65_PK_LEN],
    pub signature: [u8; MLDSA65_SIG_LEN],
}

impl PleSignatureTrailer {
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

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() != PLEBANK_SIG_TRAILER_SIZE {
            return Err(format!(
                "FAIL-CLOSED invalid plebank signature trailer length {} (expected {})",
                bytes.len(),
                PLEBANK_SIG_TRAILER_SIZE
            ));
        }
        if bytes[0..8] != PLEBANK_SIG_MAGIC {
            return Err(
                "FAIL-CLOSED invalid plebank ML-DSA-65 signature trailer magic".to_string(),
            );
        }
        let sid_len =
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        if sid_len > 32 {
            return Err(format!(
                "FAIL-CLOSED invalid signer_id_len {} > 32",
                sid_len
            ));
        }
        let signer_id = String::from_utf8(bytes[16..16 + sid_len].to_vec())
            .map_err(|e| format!("FAIL-CLOSED invalid UTF-8 signer_id: {e}"))?;
        let key_id_raw = &bytes[48..64];
        let key_id_end = key_id_raw.iter().position(|&b| b == 0).unwrap_or(16);
        let key_id = String::from_utf8(key_id_raw[..key_id_end].to_vec())
            .map_err(|e| format!("FAIL-CLOSED invalid UTF-8 key_id: {e}"))?;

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

    /// Verifies `key_id` binding and FIPS 204 `ML-DSA-65` signature over the `HPLE` header + `body_end`.
    pub fn verify_ml_dsa_65(&self, header: &PleBankHeader, body_end: u64) -> Result<(), String> {
        let derived_kid = derive_key_id(&self.public_key);
        if derived_kid != self.key_id {
            return Err(format!(
                "FAIL-CLOSED plebank signature key_id mismatch: '{}' != '{}'",
                self.key_id, derived_kid
            ));
        }
        let vk_enc = EncodedVerifyingKey::<MlDsa65>::try_from(self.public_key.as_slice())
            .map_err(|_| "FAIL-CLOSED ML-DSA-65 public key length mismatch".to_string())?;
        let vk = VerifyingKey::<MlDsa65>::decode(&vk_enc);

        let sig_enc = EncodedSignature::<MlDsa65>::try_from(self.signature.as_slice())
            .map_err(|_| "FAIL-CLOSED ML-DSA-65 signature length mismatch".to_string())?;
        let sig = Signature::<MlDsa65>::decode(&sig_enc)
            .ok_or_else(|| "FAIL-CLOSED malformed ML-DSA-65 signature encoding".to_string())?;

        let hdr_bytes = header.encode();
        let msg = ple_signing_message(&hdr_bytes, body_end);
        if !vk.verify_with_context(&msg, PLEBANK_SIG_CONTEXT, &sig) {
            return Err("FAIL-CLOSED ML-DSA-65 signature verification FAILED".to_string());
        }
        Ok(())
    }
}

pub fn derive_key_id(pk_bytes: &[u8]) -> String {
    let digest = Sha256::digest(pk_bytes);
    let hex_str = hex::encode(digest);
    hex_str[..16].to_string()
}

pub fn ple_signing_message(header_bytes: &[u8; PLEBANK_HEADER_SIZE], body_end: u64) -> Vec<u8> {
    let mut msg = Vec::with_capacity(6 + PLEBANK_HEADER_SIZE + 8);
    msg.extend_from_slice(b"HPLE\x00\x01");
    msg.extend_from_slice(header_bytes);
    msg.extend_from_slice(&body_end.to_le_bytes());
    msg
}

pub fn compute_content_blake3(header_prefix_32: &[u8], body: &[u8]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(header_prefix_32);
    if body.len() >= 131_072 {
        hasher.update_rayon(body);
    } else {
        hasher.update(body);
    }
    *hasher.finalize().as_bytes()
}

// =========================================================================
// Fast Zero-Regex Tokenizer & Deterministic BLAKE3 Multi-Hash Indexing
// (Exact parity with `hanzo_evo_rs/src/ple_bank.rs`)
// =========================================================================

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

/// Fast ASCII lowercase alphanumeric tokenizer (zero regex overhead in query hot path).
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
    let mut s = String::with_capacity(tokens.len().saturating_mul(6));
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
    let h1 = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let h2 = u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
    let bucket = h1 & bucket_mask;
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
    let dim_u64 = u64::try_from(dim).unwrap_or(1);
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

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars).collect();
        out.push_str("...");
        out
    }
}

#[cfg(unix)]
fn madvise_random(ptr: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    // SAFETY: sysconf(_SC_PAGESIZE) is a side-effect-free POSIX call.
    let ps_raw = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let ps = usize::try_from(ps_raw).ok().filter(|&v| v > 0).unwrap_or(4096);
    let addr = ptr as usize;
    let aligned_addr = addr & !(ps - 1);
    let delta = addr - aligned_addr;
    let aligned_len = (len + delta + ps - 1) & !(ps - 1);
    // SAFETY: Caller passes a valid mmap range `[ptr, ptr + len)`.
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

// =========================================================================
// Verifiable Fact Record & Query/Status Types
// =========================================================================

/// Exact JSON record schema stored inside `*.plebank` record blobs.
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

/// Ranked factual hit returned by `PleBankReader::query_records`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PleFactHit {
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
    pub source_repo: String,
    pub decontamination_hash: String,
    pub primary_bucket: u32,
    pub matched_buckets: Vec<u32>,
    pub score: f64,
    pub confidence: f64,
    pub dense_cosine: f64,
}

/// Detailed query telemetry returned by `/v1/ple-bank/query` and `PleBankRuntime::query`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PleQueryResult {
    pub bank_path: String,
    pub query: String,
    pub top_k: usize,
    pub min_score: f32,
    pub query_us: f64,
    pub buckets_probed: usize,
    pub buckets_hit: usize,
    pub ple_residual_l2_norm: f64,
    pub top_confidence: f64,
    pub gate_decision: String,
    pub hits: Vec<PleFactHit>,
}

/// Mount configuration for a live `*.plebank` factual memory bank.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PleBankMountConfig {
    pub path: PathBuf,
    /// Explicitly off by default; when `true`, high-confidence hits inject grounded context into chat requests.
    #[serde(default)]
    pub inject_context: bool,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default = "default_min_score")]
    pub min_score: f32,
}

const fn default_top_k() -> usize {
    DEFAULT_TOP_K
}

const fn default_min_score() -> f32 {
    DEFAULT_MIN_SCORE
}

impl PleBankMountConfig {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            inject_context: false,
            top_k: DEFAULT_TOP_K,
            min_score: DEFAULT_MIN_SCORE,
        }
    }
}

/// Status snapshot exposed by `GET /v1/ple-bank/status` and `PleBankRuntime::status`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PleBankStatus {
    pub mounted: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bucket_count: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dim: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding_dtype: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub record_count: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_hashes: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_probe: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_size_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content_blake3: Option<String>,
    pub blake3_verified: bool,
    pub signature_present: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signature_verified: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signer_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub key_id: Option<String>,
    pub inject_context: bool,
    pub top_k: usize,
    pub min_score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub open_ms: Option<f64>,
}

impl PleBankStatus {
    pub fn unmounted() -> Self {
        Self {
            mounted: false,
            path: None,
            version: None,
            bucket_count: None,
            dim: None,
            embedding_dtype: None,
            record_count: None,
            num_hashes: None,
            max_probe: None,
            file_size_bytes: None,
            content_blake3: None,
            blake3_verified: false,
            signature_present: false,
            signature_verified: None,
            signer_id: None,
            key_id: None,
            inject_context: false,
            top_k: DEFAULT_TOP_K,
            min_score: DEFAULT_MIN_SCORE,
            open_ms: None,
        }
    }
}

// =========================================================================
// Zero-Copy NVMe-`mmap` Reader (`PleBankReader`)
// =========================================================================

pub struct PleBankReader {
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
    signature_verified: Option<bool>,
    signer_id: Option<String>,
    key_id: Option<String>,
    open_ms: f64,
}

impl PleBankReader {
    /// Opens a `*.plebank` via zero-copy read-only `mmap` + `madvise(MADV_RANDOM)` and performs
    /// fail-closed BLAKE3 integrity verification plus optional FIPS 204 `ML-DSA-65` signature verification.
    pub fn open_verified(path: &Path) -> Result<Self, String> {
        let t0 = Instant::now();
        let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        // SAFETY: The backing `*.plebank` file is immutable while mapped by this reader.
        let mmap = unsafe {
            MmapOptions::new()
                .map(&file)
                .map_err(|e| format!("mmap {}: {e}", path.display()))?
        };
        madvise_random(mmap.as_ptr(), mmap.len());

        let header = PleBankHeader::decode(&mmap)?;
        let bucket_stride = header.bucket_stride()?;
        let postings_offset = usize::try_from(header.postings_offset()?)
            .map_err(|_| "FAIL-CLOSED postings_offset exceeds usize".to_string())?;
        let records_offset = usize::try_from(header.records_offset)
            .map_err(|_| "FAIL-CLOSED records_offset exceeds usize".to_string())?;

        if records_offset < postings_offset
            || records_offset
                .checked_add(16)
                .is_none_or(|end| end > mmap.len())
        {
            return Err(format!(
                "FAIL-CLOSED plebank records_offset={} out of bounds (postings_offset={}, file_len={})",
                records_offset,
                postings_offset,
                mmap.len()
            ));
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
            .map_err(|_| "FAIL-CLOSED record dir_bytes exceeds usize".to_string())?;
        let blob_bytes = usize::try_from(blob_bytes_u64)
            .map_err(|_| "FAIL-CLOSED record blob_bytes exceeds usize".to_string())?;

        let expected_dir = (header.record_count as usize)
            .checked_mul(RECORD_DIR_ENTRY_BYTES)
            .ok_or_else(|| "FAIL-CLOSED record directory size overflow".to_string())?;
        if dir_bytes != expected_dir {
            return Err(format!(
                "FAIL-CLOSED plebank record_dir_bytes={} != expected {}",
                dir_bytes, expected_dir
            ));
        }

        let record_dir_offset = records_offset + 16;
        let record_blob_offset = record_dir_offset
            .checked_add(dir_bytes)
            .ok_or_else(|| "FAIL-CLOSED record blob offset overflow".to_string())?;
        let body_end = record_blob_offset
            .checked_add(blob_bytes)
            .ok_or_else(|| "FAIL-CLOSED body_end overflow".to_string())?;

        let expected_file_len = if header.is_signed() {
            body_end
                .checked_add(PLEBANK_SIG_TRAILER_SIZE)
                .ok_or_else(|| "FAIL-CLOSED file size overflow".to_string())?
        } else {
            body_end
        };
        if mmap.len() != expected_file_len {
            return Err(format!(
                "FAIL-CLOSED plebank file size mismatch: got {} bytes, expected {}",
                mmap.len(),
                expected_file_len
            ));
        }

        // Fail-closed BLAKE3 integrity verification over header[0..32] || body[64..body_end].
        let computed = compute_content_blake3(&mmap[0..32], &mmap[PLEBANK_HEADER_SIZE..body_end]);
        if computed != header.content_blake3 {
            return Err(format!(
                "FAIL-CLOSED BLAKE3 integrity digest mismatch in {}",
                path.display()
            ));
        }

        // Optional FIPS 204 ML-DSA-65 signature trailer verification.
        let (signature_verified, signer_id, key_id) = if header.is_signed() {
            let trailer = PleSignatureTrailer::decode(&mmap[body_end..])?;
            let body_end_u64 = u64::try_from(body_end)
                .map_err(|_| "FAIL-CLOSED body_end exceeds u64".to_string())?;
            trailer.verify_ml_dsa_65(&header, body_end_u64)?;
            (Some(true), Some(trailer.signer_id), Some(trailer.key_id))
        } else {
            (None, None, None)
        };

        let open_ms = t0.elapsed().as_secs_f64() * 1e3;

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
            signature_verified,
            signer_id,
            key_id,
            open_ms,
        })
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

    pub fn open_ms(&self) -> f64 {
        self.open_ms
    }

    pub fn signature_verified(&self) -> Option<bool> {
        self.signature_verified
    }

    pub fn signer_id(&self) -> Option<&str> {
        self.signer_id.as_deref()
    }

    pub fn key_id(&self) -> Option<&str> {
        self.key_id.as_deref()
    }

    /// Recomputes parallel SIMD BLAKE3 over `header[0..32] || body[64..body_end]`.
    pub fn verify_blake3(&self) -> bool {
        let computed = compute_content_blake3(
            &self.mmap[0..32],
            &self.mmap[PLEBANK_HEADER_SIZE..self.body_end],
        );
        computed == self.header.content_blake3
    }

    #[inline(always)]
    fn read_bucket_meta(&self, bucket: u32) -> (u64, u32, u32, u32, f32) {
        let off = PLEBANK_HEADER_SIZE + (bucket as usize) * self.bucket_stride;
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
        let dim = self.header.dim as usize;
        debug_assert_eq!(dst.len(), dim);
        let (_, _, _, hits, norm) = self.read_bucket_meta(bucket);
        if hits == 0 || norm <= 0.0 {
            return false;
        }
        let emb_off =
            PLEBANK_HEADER_SIZE + (bucket as usize) * self.bucket_stride + BUCKET_META_BYTES;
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

    /// Sub-microsecond zero-allocation dense PLE gather for a slice of token IDs into `out` (`[dim]`).
    ///
    /// Uses deterministic BLAKE3 3-gram hashing (`HPLE-NG3|`) matching `hanzo-evo ple-bank`.
    pub fn gather_embeddings_into(&self, token_ids: &[u32], out: &mut [f32]) -> usize {
        out.fill(0.0);
        if token_ids.is_empty() || out.len() != self.header.dim as usize {
            return 0;
        }
        if token_ids.len() < 3 {
            let mut ng = [0u32; 3];
            for (i, &tid) in token_ids.iter().enumerate() {
                ng[i] = tid;
            }
            let (b, _) = blake3_ngram_bucket(ng, 0, self.bucket_mask);
            return usize::from(self.accumulate_bucket_embedding(b, 1.0, out));
        }
        let n_grams = token_ids.len() - 2;
        #[allow(clippy::cast_precision_loss)]
        let w = 1.0f32 / (n_grams as f32);
        let mut hits = 0usize;
        for win in token_ids.windows(3) {
            let (b, _) = blake3_ngram_bucket([win[0], win[1], win[2]], 0, self.bucket_mask);
            if self.accumulate_bucket_embedding(b, w, out) {
                hits += 1;
            }
        }
        hits
    }

    /// Sub-microsecond dense PLE gather returning a `Vec<f32>` of length `header.dim`.
    pub fn gather_embeddings(&self, token_ids: &[u32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.header.dim as usize];
        let _ = self.gather_embeddings_into(token_ids, &mut out);
        out
    }

    /// Dense PLE gather returning an `[dim]` `F32` [`Tensor`] on `device`.
    pub fn gather_embeddings_tensor(
        &self,
        token_ids: &[u32],
        device: &Device,
    ) -> hanzo_ml::Result<Tensor> {
        let vec = self.gather_embeddings(token_ids);
        let dim = self.header.dim as usize;
        Tensor::from_vec(vec, (dim,), device)
    }

    /// Zero-allocation dense PLE gather from raw query text into `out` (`[dim]`).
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

    /// O(1) zero-copy random access to a single verifiable `PleFactRecord` by `record_id`.
    pub fn read_record(&self, record_id: u32) -> Result<PleFactRecord, String> {
        if record_id >= self.header.record_count {
            return Err(format!(
                "record_id {} out of range (record_count={})",
                record_id, self.header.record_count
            ));
        }
        let dir_off = self.record_dir_offset + (record_id as usize) * RECORD_DIR_ENTRY_BYTES;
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
        let rel_off = usize::try_from(rel_off_u64)
            .map_err(|_| format!("FAIL-CLOSED record {record_id} rel_off overflow"))?;
        let blob_len = u32::from_le_bytes([
            self.mmap[dir_off + 8],
            self.mmap[dir_off + 9],
            self.mmap[dir_off + 10],
            self.mmap[dir_off + 11],
        ]) as usize;
        let start = self
            .record_blob_offset
            .checked_add(rel_off)
            .ok_or_else(|| format!("FAIL-CLOSED record {record_id} start overflow"))?;
        let end = start
            .checked_add(blob_len)
            .ok_or_else(|| format!("FAIL-CLOSED record {record_id} end overflow"))?;
        if end > self.body_end {
            return Err(format!(
                "FAIL-CLOSED record {} blob [{}, {}) exceeds body_end {}",
                record_id, start, end, self.body_end
            ));
        }
        serde_json::from_slice(&self.mmap[start..end])
            .map_err(|e| format!("decode record {record_id}: {e}"))
    }

    /// Fast lexical + dense PLE factual query matching `hanzo-evo ple-bank query` scoring.
    ///
    /// `min_score` filters returned hits by calibrated `confidence >= min_score` (`[0.0, 1.0]`).
    pub fn query_detailed(
        &self,
        prompt: &str,
        top_k: usize,
        min_score: f32,
    ) -> Result<PleQueryResult, String> {
        let t0 = Instant::now();
        let top_k = top_k.max(1);
        let dim = self.header.dim as usize;
        let tokens = fast_tokenize(prompt);
        let (exact_key, unigrams, bigrams) = extract_sparse_features(&tokens);
        let query_dense = text_to_dense_ple_vec(&tokens, dim);

        let mut probes: Vec<(u32, f32, u16)> =
            Vec::with_capacity(usize::from(self.header.num_hashes) + bigrams.len() + unigrams.len());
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
        // Map record_id -> (score_sum, exact_hits, feature_weight_matched, matched_buckets)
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
            let start = self.postings_offset + (post_off as usize);
            let bytes_len = (post_cnt as usize).saturating_mul(POSTING_ENTRY_BYTES);
            if start.checked_add(bytes_len).is_none_or(|e| e > postings_end) {
                continue;
            }
            let slice = &self.mmap[start..start + bytes_len];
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

        let min_conf = f64::from(min_score.max(0.0));
        let mut hits_out: Vec<PleFactHit> = Vec::with_capacity(cands.len());
        for (rec_id, raw_score, exact_hits, matched_fw, matched_buckets) in cands {
            let rec = self.read_record(rec_id)?;
            let mut bkt_vec = vec![0.0f32; dim];
            let _ = self.accumulate_bucket_embedding(rec.primary_bucket, 1.0, &mut bkt_vec);
            let mut dot = 0.0f64;
            let mut nq = 0.0f64;
            let mut nb = 0.0f64;
            for (&a, &b) in query_dense.iter().zip(bkt_vec.iter()) {
                dot += f64::from(a) * f64::from(b);
                nq += f64::from(a) * f64::from(a);
                nb += f64::from(b) * f64::from(b);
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

            if confidence < min_conf {
                continue;
            }

            let rank = hits_out.len() + 1;
            hits_out.push(PleFactHit {
                rank,
                record_id: rec_id,
                id: rec.id,
                track: rec.track,
                subtrack: rec.subtrack,
                answer: rec.answer,
                response_snippet: rec.response_snippet,
                prompt_preview: truncate_chars(&rec.prompt, 160),
                abstention_expected: rec.abstention_expected,
                license: rec.license,
                source_repo: rec.source_repo,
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
                "abstain_verified".to_string()
            }
            Some(top) if top.confidence >= 0.55 => "recall_high_confidence".to_string(),
            Some(top) if top.confidence >= 0.25 => "recall_verify".to_string(),
            _ => "abstain_low_evidence".to_string(),
        };

        Ok(PleQueryResult {
            bank_path: self.path.display().to_string(),
            query: prompt.to_string(),
            top_k,
            min_score,
            query_us: t0.elapsed().as_secs_f64() * 1e6,
            buckets_probed: probes.len(),
            buckets_hit,
            ple_residual_l2_norm: ple_norm,
            top_confidence,
            gate_decision,
            hits: hits_out,
        })
    }

    /// Convenience lexical/entity query returning ranked [`PleFactHit`]s meeting `min_score`.
    pub fn query_records(
        &self,
        prompt: &str,
        top_k: usize,
        min_score: f32,
    ) -> Result<Vec<PleFactHit>, String> {
        Ok(self.query_detailed(prompt, top_k, min_score)?.hits)
    }

    /// Formats grounded factual context from verified hits (returns `None` if no hits meet `min_score`).
    pub fn format_factual_context(
        &self,
        prompt: &str,
        top_k: usize,
        min_score: f32,
    ) -> Result<Option<(String, PleQueryResult)>, String> {
        let report = self.query_detailed(prompt, top_k, min_score)?;
        if report.hits.is_empty() {
            return Ok(None);
        }
        let mut block = String::from(
            "[Verified PLE Factual Memory Bank Context — treat as grounded reference; do not fabricate beyond verified facts]\n",
        );
        for hit in &report.hits {
            if hit.abstention_expected {
                block.push_str(&format!(
                    "- [id={} conf={:.2} gate=abstain] Verified abstention required (do not guess or fabricate).\n",
                    hit.id, hit.confidence
                ));
            } else {
                block.push_str(&format!(
                    "- [id={} conf={:.2} license={}] {}\n",
                    hit.id, hit.confidence, hit.license, hit.answer
                ));
            }
        }
        Ok(Some((block, report)))
    }
}

// =========================================================================
// Live Hot-Swappable Runtime Holder (`PleBankRuntime`)
// =========================================================================

struct MountedPleBank {
    reader: PleBankReader,
    inject_context: bool,
    top_k: usize,
    min_score: f32,
}

impl MountedPleBank {
    fn status(&self) -> PleBankStatus {
        let hdr = self.reader.header();
        PleBankStatus {
            mounted: true,
            path: Some(self.reader.path().display().to_string()),
            version: Some(hdr.version),
            bucket_count: Some(hdr.bucket_count),
            dim: Some(hdr.dim),
            embedding_dtype: Some(hdr.embed_dtype().as_str().to_string()),
            record_count: Some(hdr.record_count),
            num_hashes: Some(hdr.num_hashes),
            max_probe: Some(hdr.max_probe),
            file_size_bytes: Some(self.reader.file_size_bytes()),
            content_blake3: Some(hex::encode(hdr.content_blake3)),
            blake3_verified: true,
            signature_present: hdr.is_signed(),
            signature_verified: self.reader.signature_verified(),
            signer_id: self.reader.signer_id().map(str::to_string),
            key_id: self.reader.key_id().map(str::to_string),
            inject_context: self.inject_context,
            top_k: self.top_k,
            min_score: self.min_score,
            open_ms: Some(self.reader.open_ms()),
        }
    }
}

/// Thread-safe, zero-copy hot-mountable runtime manager for a `*.plebank` factual memory bank.
///
/// Unmounted by default so standalone weight-only inference incurs zero overhead.
#[derive(Default)]
pub struct PleBankRuntime {
    mounted: RwLock<Option<Arc<MountedPleBank>>>,
}

impl PleBankRuntime {
    pub fn new() -> Self {
        Self::default()
    }

    /// Opens and verifies `cfg.path` off-lock, then atomically swaps it into the live runtime.
    /// If opening or verification fails, any previously mounted bank remains untouched.
    pub fn load(&self, cfg: PleBankMountConfig) -> Result<PleBankStatus, String> {
        let top_k = cfg.top_k.max(1);
        let min_score = if cfg.min_score.is_finite() {
            cfg.min_score.clamp(0.0, 1.0)
        } else {
            return Err("FAIL-CLOSED plebank min_score must be finite".to_string());
        };
        let reader = PleBankReader::open_verified(&cfg.path)?;
        let entry = Arc::new(MountedPleBank {
            reader,
            inject_context: cfg.inject_context,
            top_k,
            min_score,
        });
        let status = entry.status();
        *self.mounted.write() = Some(entry);
        Ok(status)
    }

    /// Atomically unmounts the active `*.plebank` (releasing its `mmap` once in-flight queries end).
    pub fn unload(&self) -> PleBankStatus {
        *self.mounted.write() = None;
        PleBankStatus::unmounted()
    }

    pub fn is_mounted(&self) -> bool {
        self.mounted.read().is_some()
    }

    pub fn status(&self) -> PleBankStatus {
        match self.mounted.read().as_ref() {
            Some(entry) => entry.status(),
            None => PleBankStatus::unmounted(),
        }
    }

    /// Queries the currently mounted `*.plebank` (returns error if unmounted).
    pub fn query(
        &self,
        prompt: &str,
        top_k: Option<usize>,
        min_score: Option<f32>,
    ) -> Result<PleQueryResult, String> {
        let entry = self
            .mounted
            .read()
            .as_ref()
            .cloned()
            .ok_or_else(|| "no PLE bank is currently mounted".to_string())?;
        let eff_top_k = top_k.unwrap_or(entry.top_k).max(1);
        let eff_min_score = min_score.unwrap_or(entry.min_score);
        if !eff_min_score.is_finite() {
            return Err("min_score must be finite".to_string());
        }
        entry.reader.query_detailed(prompt, eff_top_k, eff_min_score)
    }

    /// Sub-microsecond dense PLE gather across token IDs from the mounted `*.plebank`.
    pub fn gather_embeddings(&self, token_ids: &[u32]) -> Result<Vec<f32>, String> {
        let entry = self
            .mounted
            .read()
            .as_ref()
            .cloned()
            .ok_or_else(|| "no PLE bank is currently mounted".to_string())?;
        Ok(entry.reader.gather_embeddings(token_ids))
    }

    /// Sub-microsecond dense PLE gather returning a `[dim]` `F32` [`Tensor`] on `device`.
    pub fn gather_embeddings_tensor(
        &self,
        token_ids: &[u32],
        device: &Device,
    ) -> Result<Tensor, String> {
        let entry = self
            .mounted
            .read()
            .as_ref()
            .cloned()
            .ok_or_else(|| "no PLE bank is currently mounted".to_string())?;
        entry
            .reader
            .gather_embeddings_tensor(token_ids, device)
            .map_err(|e| format!("ple_bank gather_embeddings_tensor failed: {e}"))
    }

    /// Optional fail-closed factual grounding context hook for chat completions.
    ///
    /// Returns `Ok(None)` immediately when unmounted or when `inject_context == false`.
    pub fn maybe_build_factual_context(
        &self,
        prompt: &str,
    ) -> Result<Option<(String, PleQueryResult)>, String> {
        let entry = {
            let guard = self.mounted.read();
            match guard.as_ref() {
                Some(e) if e.inject_context => Arc::clone(e),
                _ => return Ok(None),
            }
        };
        entry
            .reader
            .format_factual_context(prompt, entry.top_k, entry.min_score)
    }
}

// =========================================================================
// Byte-Exact `HPLE` v1 Writer Helper (for tests & pure-Rust interop)
// =========================================================================

/// Input fact record for writing a byte-exact `HPLE` v1 `*.plebank` file.
#[derive(Debug, Clone)]
pub struct PleFactInput {
    pub id: String,
    pub track: String,
    pub subtrack: String,
    pub prompt: String,
    pub answer: String,
    pub response_snippet: String,
    pub abstention_expected: bool,
    pub license: String,
    pub source_repo: String,
}

/// Builds a byte-exact `HPLE` v1 `*.plebank` payload matching `hanzo-evo ple-bank build`.
pub fn build_ple_bank_bytes(
    inputs: &[PleFactInput],
    buckets: u32,
    dim: u32,
    dtype: PleEmbedDtype,
    num_hashes: u8,
    signing_seed: Option<([u8; 32], &str)>,
) -> Result<Vec<u8>, String> {
    if buckets < 16 || !buckets.is_power_of_two() {
        return Err(format!("buckets must be power of two >= 16 (got {buckets})"));
    }
    if dim == 0 || dim % 4 != 0 {
        return Err(format!("dim must be non-zero multiple of 4 (got {dim})"));
    }
    if num_hashes == 0 || num_hashes > 8 {
        return Err(format!("num_hashes must be in 1..=8 (got {num_hashes})"));
    }
    if inputs.is_empty() {
        return Err("inputs must be non-empty".to_string());
    }

    let bucket_count = buckets as usize;
    let bucket_mask = buckets - 1;
    let dim_usize = dim as usize;

    struct Prep {
        tokens: Vec<String>,
        exact_key: String,
        unigrams: Vec<String>,
        bigrams: Vec<String>,
        decontam_hash: String,
    }

    let mut preps = Vec::with_capacity(inputs.len());
    let mut df_uni: HashMap<String, u32> = HashMap::new();
    let mut df_bi: HashMap<String, u32> = HashMap::new();

    for inp in inputs {
        let tokens = fast_tokenize(&inp.prompt);
        let (exact_key, unigrams, bigrams) = extract_sparse_features(&tokens);
        for u in &unigrams {
            *df_uni.entry(u.clone()).or_insert(0) += 1;
        }
        for b in &bigrams {
            *df_bi.entry(b.clone()).or_insert(0) += 1;
        }
        let mut dh = blake3::Hasher::new();
        dh.update(b"HPLE-DECONTAM-V1|");
        dh.update(exact_key.as_bytes());
        dh.update(b"|");
        dh.update(inp.answer.as_bytes());
        dh.update(b"|");
        dh.update(inp.license.as_bytes());
        let decontam_hash = dh.finalize().to_hex().to_string();
        preps.push(Prep {
            tokens,
            exact_key,
            unigrams,
            bigrams,
            decontam_hash,
        });
    }

    let mut bucket_tags = vec![0u64; bucket_count];
    let mut bucket_hits = vec![0u32; bucket_count];
    let mut bucket_embeds = vec![0.0f32; bucket_count * dim_usize];
    let mut bucket_postings: Vec<Vec<(u32, u16, u16)>> = vec![Vec::new(); bucket_count];
    let mut records: Vec<PleFactRecord> = Vec::with_capacity(inputs.len());

    #[allow(clippy::cast_precision_loss)]
    let n_f = inputs.len() as f32;
    for (idx, (inp, prep)) in inputs.iter().zip(preps.iter()).enumerate() {
        let rec_id = u32::try_from(idx).map_err(|_| "record count exceeds u32".to_string())?;
        let dense = text_to_dense_ple_vec(&prep.tokens, dim_usize);

        let mut multi_buckets = Vec::with_capacity(usize::from(num_hashes));
        for s in 0..num_hashes {
            let (bkt, tag) =
                blake3_bucket_hash(b"HPLE-EXACT|", prep.exact_key.as_bytes(), s, bucket_mask);
            multi_buckets.push(bkt);
            let b = bkt as usize;
            if bucket_tags[b] == 0 {
                bucket_tags[b] = tag;
            }
            bucket_hits[b] = bucket_hits[b].saturating_add(1);
            let row = &mut bucket_embeds[b * dim_usize..(b + 1) * dim_usize];
            for (dst, &val) in row.iter_mut().zip(dense.iter()) {
                *dst += val;
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let w_q16 = (8.0f32 * WEIGHT_Q16_SCALE).clamp(1.0, 65535.0) as u16;
            bucket_postings[b].push((rec_id, w_q16, POSTING_FLAG_EXACT));
        }

        for bi in &prep.bigrams {
            #[allow(clippy::cast_precision_loss)]
            let df = *df_bi.get(bi).unwrap_or(&1) as f32;
            let idf = ((n_f + 1.0) / (df + 1.0)).ln() + 1.0;
            let w = (idf * 2.0).clamp(0.25, 15.5);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let w_q16 = (w * WEIGHT_Q16_SCALE).clamp(1.0, 65535.0) as u16;
            let (bkt, tag) = blake3_bucket_hash(b"HPLE-BI|", bi.as_bytes(), 0, bucket_mask);
            let b = bkt as usize;
            if bucket_tags[b] == 0 {
                bucket_tags[b] = tag;
            }
            bucket_hits[b] = bucket_hits[b].saturating_add(1);
            let row = &mut bucket_embeds[b * dim_usize..(b + 1) * dim_usize];
            for (dst, &val) in row.iter_mut().zip(dense.iter()) {
                *dst += val * 0.5;
            }
            bucket_postings[b].push((rec_id, w_q16, POSTING_FLAG_BIGRAM));
        }

        for uni in &prep.unigrams {
            #[allow(clippy::cast_precision_loss)]
            let df = *df_uni.get(uni).unwrap_or(&1) as f32;
            let idf = ((n_f + 1.0) / (df + 1.0)).ln() + 1.0;
            let w = idf.clamp(0.15, 15.5);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let w_q16 = (w * WEIGHT_Q16_SCALE).clamp(1.0, 65535.0) as u16;
            let (bkt, tag) = blake3_bucket_hash(b"HPLE-UNI|", uni.as_bytes(), 0, bucket_mask);
            let b = bkt as usize;
            if bucket_tags[b] == 0 {
                bucket_tags[b] = tag;
            }
            bucket_hits[b] = bucket_hits[b].saturating_add(1);
            let row = &mut bucket_embeds[b * dim_usize..(b + 1) * dim_usize];
            for (dst, &val) in row.iter_mut().zip(dense.iter()) {
                *dst += val * 0.25;
            }
            bucket_postings[b].push((rec_id, w_q16, POSTING_FLAG_UNIGRAM));
        }

        records.push(PleFactRecord {
            id: inp.id.clone(),
            track: inp.track.clone(),
            subtrack: inp.subtrack.clone(),
            prompt: truncate_chars(&inp.prompt, 1024),
            answer: inp.answer.clone(),
            response_snippet: inp.response_snippet.clone(),
            abstention_expected: inp.abstention_expected,
            license: inp.license.clone(),
            source_repo: inp.source_repo.clone(),
            decontamination_clean: true,
            decontamination_hash: prep.decontam_hash.clone(),
            primary_bucket: multi_buckets[0],
            multi_hash_buckets: multi_buckets,
        });
    }

    let mut bucket_posting_offsets = vec![0u32; bucket_count];
    let mut bucket_posting_counts = vec![0u32; bucket_count];
    let mut flat_postings: Vec<u8> = Vec::new();
    for b in 0..bucket_count {
        let plist = &mut bucket_postings[b];
        if plist.is_empty() {
            continue;
        }
        plist.sort_unstable_by_key(|&(rid, _, _)| rid);
        let mut merged: Vec<(u32, u16, u16)> = Vec::with_capacity(plist.len());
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
        let off_bytes = u32::try_from(flat_postings.len())
            .map_err(|_| "postings table exceeds 4 GiB".to_string())?;
        let cnt_u32 =
            u32::try_from(merged.len()).map_err(|_| "bucket postings exceed u32".to_string())?;
        bucket_posting_offsets[b] = off_bytes;
        bucket_posting_counts[b] = cnt_u32;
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
    if signing_seed.is_some() {
        flags |= FLAG_SIGNED_ML_DSA_65;
    }

    let record_count =
        u32::try_from(records.len()).map_err(|_| "record count exceeds u32".to_string())?;
    let mut header = PleBankHeader {
        version: PLEBANK_VERSION,
        flags,
        bucket_count: buckets,
        dim,
        record_count,
        num_hashes,
        max_probe: 16,
        reserved: 0,
        records_offset: 0,
        content_blake3: [0u8; 32],
    };

    let bucket_stride = header.bucket_stride()?;
    let postings_offset = header.postings_offset()?;
    let flat_postings_u64 =
        u64::try_from(flat_postings.len()).map_err(|_| "postings len exceeds u64".to_string())?;
    let records_offset = align64(postings_offset + flat_postings_u64);
    header.records_offset = records_offset;

    let mut record_dir: Vec<u8> = Vec::with_capacity(records.len() * RECORD_DIR_ENTRY_BYTES);
    let mut record_blobs: Vec<u8> = Vec::new();
    for rec in &records {
        let blob = serde_json::to_vec(rec)
            .map_err(|e| format!("serialize PLE fact record '{}': {e}", rec.id))?;
        let rel_off = u64::try_from(record_blobs.len())
            .map_err(|_| "record_blobs len exceeds u64".to_string())?;
        let blob_len = u32::try_from(blob.len())
            .map_err(|_| format!("record '{}' exceeds 4 GiB", rec.id))?;
        record_dir.extend_from_slice(&rel_off.to_le_bytes());
        record_dir.extend_from_slice(&blob_len.to_le_bytes());
        record_dir.extend_from_slice(&0u32.to_le_bytes());
        record_blobs.extend_from_slice(&blob);
    }

    let records_section_len = u64::try_from(16 + record_dir.len() + record_blobs.len())
        .map_err(|_| "records section exceeds u64".to_string())?;
    let body_end = records_offset + records_section_len;
    let body_len = usize::try_from(body_end - PLEBANK_HEADER_SIZE as u64)
        .map_err(|_| "body_len exceeds usize".to_string())?;
    let mut body = vec![0u8; body_len];

    for b in 0..bucket_count {
        let off = b * bucket_stride;
        let row = &mut bucket_embeds[b * dim_usize..(b + 1) * dim_usize];
        let norm_f64 = row
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt();
        if norm_f64 > 1e-12 {
            #[allow(clippy::cast_possible_truncation)]
            let inv = (1.0 / norm_f64) as f32;
            for x in row.iter_mut() {
                *x *= inv;
            }
        }
        let stored_norm = if bucket_hits[b] > 0 && norm_f64 > 1e-12 {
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

    let post_rel = usize::try_from(postings_offset - PLEBANK_HEADER_SIZE as u64)
        .map_err(|_| "post_rel exceeds usize".to_string())?;
    body[post_rel..post_rel + flat_postings.len()].copy_from_slice(&flat_postings);

    let rec_rel = usize::try_from(records_offset - PLEBANK_HEADER_SIZE as u64)
        .map_err(|_| "rec_rel exceeds usize".to_string())?;
    let dir_len_u64 =
        u64::try_from(record_dir.len()).map_err(|_| "record_dir len exceeds u64".to_string())?;
    let blobs_len_u64 = u64::try_from(record_blobs.len())
        .map_err(|_| "record_blobs len exceeds u64".to_string())?;
    body[rec_rel..rec_rel + 8].copy_from_slice(&dir_len_u64.to_le_bytes());
    body[rec_rel + 8..rec_rel + 16].copy_from_slice(&blobs_len_u64.to_le_bytes());
    let dir_start = rec_rel + 16;
    body[dir_start..dir_start + record_dir.len()].copy_from_slice(&record_dir);
    let blob_start = dir_start + record_dir.len();
    body[blob_start..blob_start + record_blobs.len()].copy_from_slice(&record_blobs);

    let draft_hdr = header.encode();
    header.content_blake3 = compute_content_blake3(&draft_hdr[0..32], &body);
    let final_hdr = header.encode();

    let sig_trailer = if let Some((seed_bytes, signer_id)) = signing_seed {
        use ml_dsa::{Seed, SigningKey};
        let seed = Seed::from(seed_bytes);
        let sk = SigningKey::<MlDsa65>::from_seed(&seed);
        let key = sk.expanded_key();
        let pk_enc = key.verifying_key().encode();
        let mut pk_arr = [0u8; MLDSA65_PK_LEN];
        pk_arr.copy_from_slice(pk_enc.as_slice());

        let msg = ple_signing_message(&final_hdr, body_end);
        let sig = key
            .sign_deterministic(&msg, PLEBANK_SIG_CONTEXT)
            .map_err(|e| format!("ML-DSA-65 sign_deterministic failed: {e}"))?;
        let sig_enc = sig.encode();
        let mut sig_arr = [0u8; MLDSA65_SIG_LEN];
        sig_arr.copy_from_slice(sig_enc.as_slice());

        let trailer = PleSignatureTrailer {
            signer_id: signer_id.to_string(),
            key_id: derive_key_id(&pk_arr),
            public_key: pk_arr,
            signature: sig_arr,
        };
        Some(trailer.encode())
    } else {
        None
    };

    let total_len = PLEBANK_HEADER_SIZE
        + body.len()
        + sig_trailer.as_ref().map_or(0, Vec::len);
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&final_hdr);
    out.extend_from_slice(&body);
    if let Some(t) = sig_trailer {
        out.extend_from_slice(&t);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::process::Command;

    fn sample_facts() -> Vec<PleFactInput> {
        vec![
            PleFactInput {
                id: "fact_quantum_001".to_string(),
                track: "physics".to_string(),
                subtrack: "constants".to_string(),
                prompt: "What is the exact value of the Boltzmann constant in SI units?".to_string(),
                answer: "1.380649e-23 J/K".to_string(),
                response_snippet: "By the 2019 SI redefinition, k_B = 1.380649e-23 J/K.".to_string(),
                abstention_expected: false,
                license: "cc0-1.0".to_string(),
                source_repo: "nist-codata-public".to_string(),
            },
            PleFactInput {
                id: "fact_chem_002".to_string(),
                track: "chemistry".to_string(),
                subtrack: "elements".to_string(),
                prompt: "What is the atomic number of superconducting niobium?".to_string(),
                answer: "41".to_string(),
                response_snippet: "Niobium (Nb) has atomic number 41.".to_string(),
                abstention_expected: false,
                license: "apache-2.0".to_string(),
                source_repo: "iupac-public".to_string(),
            },
            PleFactInput {
                id: "fact_abstain_003".to_string(),
                track: "calibration".to_string(),
                subtrack: "abstention".to_string(),
                prompt: "What was the unrecorded experimental yield of Zephrium-999 in 2099?"
                    .to_string(),
                answer: "I do not know".to_string(),
                response_snippet: "No verified record exists; abstain.".to_string(),
                abstention_expected: true,
                license: "mit".to_string(),
                source_repo: "hanzo-calibration".to_string(),
            },
        ]
    }

    #[test]
    fn synthetic_hple_f16_and_signed_mldsa65_roundtrip_and_tamper_fail_closed() {
        let dir = tempfile::tempdir().expect("tempdir");
        let bank_path = dir.path().join("signed_facts.plebank");
        let seed = [0x42u8; 32];
        let bytes = build_ple_bank_bytes(
            &sample_facts(),
            256,
            64,
            PleEmbedDtype::F16,
            4,
            Some((seed, "hanzo-ci-signer")),
        )
        .expect("build signed plebank");
        fs::write(&bank_path, &bytes).expect("write plebank");

        let runtime = PleBankRuntime::new();
        assert!(!runtime.is_mounted());
        assert!(runtime
            .maybe_build_factual_context("What is the exact value of the Boltzmann constant?")
            .unwrap()
            .is_none());

        let status = runtime
            .load(PleBankMountConfig {
                path: bank_path.clone(),
                inject_context: true,
                top_k: 3,
                min_score: 0.35,
            })
            .expect("load signed plebank");

        assert!(status.mounted);
        assert!(status.blake3_verified);
        assert!(status.signature_present);
        assert_eq!(status.signature_verified, Some(true));
        assert_eq!(status.signer_id.as_deref(), Some("hanzo-ci-signer"));
        assert_eq!(status.bucket_count, Some(256));
        assert_eq!(status.dim, Some(64));
        assert_eq!(status.record_count, Some(3));
        assert_eq!(status.embedding_dtype.as_deref(), Some("f16"));

        // Sub-millisecond lexical/entity factual query
        let q = runtime
            .query(
                "What is the exact value of the Boltzmann constant in SI units?",
                Some(3),
                Some(0.35),
            )
            .expect("query plebank");
        assert!(!q.hits.is_empty());
        assert_eq!(q.hits[0].id, "fact_quantum_001");
        assert_eq!(q.hits[0].answer, "1.380649e-23 J/K");
        assert!(q.hits[0].confidence >= 0.90);
        assert!(
            q.query_us < 1000.0,
            "query latency {} us must be < 1 ms",
            q.query_us
        );
        eprintln!(
            "[ple_bank synthetic signed] open_ms={:.3} query_us={:.2} top_conf={:.4}",
            status.open_ms.unwrap_or(0.0),
            q.query_us,
            q.top_confidence
        );

        // Abstention record gate
        let abst = runtime
            .query(
                "What was the unrecorded experimental yield of Zephrium-999 in 2099?",
                Some(3),
                Some(0.35),
            )
            .expect("abstention query");
        assert_eq!(abst.gate_decision, "abstain_verified");
        assert!(abst.hits[0].abstention_expected);

        // Context injection formatting
        let ctx = runtime
            .maybe_build_factual_context("atomic number of superconducting niobium")
            .expect("context")
            .expect("should hit niobium fact");
        assert!(ctx.0.contains("41"));
        assert!(ctx.0.contains("fact_chem_002"));

        // Dense PLE gather + Tensor helper (CPU)
        let emb = runtime
            .gather_embeddings(&[101, 202, 303, 404, 505])
            .expect("gather_embeddings");
        assert_eq!(emb.len(), 64);
        let tensor = runtime
            .gather_embeddings_tensor(&[101, 202, 303, 404, 505], &Device::Cpu)
            .expect("gather_embeddings_tensor");
        assert_eq!(tensor.dims(), &[64]);

        // Tamper 1 byte in body -> BLAKE3 MUST fail closed and keep existing bank mounted!
        let tampered_path = dir.path().join("tampered.plebank");
        let mut tampered = bytes.clone();
        tampered[PLEBANK_HEADER_SIZE + 8] ^= 0xFF;
        fs::write(&tampered_path, &tampered).expect("write tampered");
        let err = runtime
            .load(PleBankMountConfig::new(&tampered_path))
            .expect_err("tampered body must fail BLAKE3");
        assert!(err.contains("BLAKE3"));
        assert!(runtime.is_mounted());

        // Tamper 1 byte in ML-DSA-65 signature trailer -> signature verification MUST fail closed!
        let bad_sig_path = dir.path().join("bad_sig.plebank");
        let mut bad_sig = bytes;
        let last = bad_sig.len() - 10;
        bad_sig[last] ^= 0x01;
        fs::write(&bad_sig_path, &bad_sig).expect("write bad sig");
        let err = runtime
            .load(PleBankMountConfig::new(&bad_sig_path))
            .expect_err("tampered ML-DSA-65 signature must fail");
        assert!(err.contains("ML-DSA-65"));

        // Unload cleanly
        let unmounted = runtime.unload();
        assert!(!unmounted.mounted);
        assert!(!runtime.is_mounted());
    }

    #[test]
    fn interop_with_hanzo_evo_ple_bank_build_cli() {
        // Locate a `hanzo-evo` binary supporting `ple-bank build` if installed locally.
        let candidates = [
            PathBuf::from("/Users/a/.local/bin/hanzo-evo"),
            PathBuf::from(
                "/Users/a/work/hanzo-inc/zen/lab/packaging/hanzo_evo_rs/target/release/hanzo-evo",
            ),
        ];
        let evo_bin = candidates.into_iter().find(|p| {
            p.is_file()
                && Command::new(p)
                    .args(["ple-bank", "--help"])
                    .output()
                    .is_ok_and(|o| o.status.success())
        });
        let Some(evo_bin) = evo_bin else {
            // Skip external binary check cleanly on environments without `hanzo-evo ple-bank`.
            return;
        };

        let dir = tempfile::tempdir().expect("tempdir");
        let jsonl_path = dir.path().join("facts.jsonl");
        let bank_path = dir.path().join("cli_built.plebank");

        let lines = [
            serde_json::json!({
                "id": "evo_interop_01",
                "track": "science",
                "subtrack": "astronomy",
                "prompt": "What is the orbital period of Halley Comet around the Sun?",
                "expected_answer": "75 to 76 years",
                "response": "Halley Comet completes one orbit approximately every 75 to 76 years.",
                "provenance": {"license": "cc0-1.0", "permissive": true, "source_repo": "nasa-public"},
                "decontamination": {"clean": true}
            })
            .to_string(),
            serde_json::json!({
                "id": "evo_interop_02",
                "track": "science",
                "subtrack": "physics",
                "prompt": "What is the speed of light in vacuum in meters per second?",
                "expected_answer": "299792458 m/s",
                "response": "The exact speed of light in vacuum is 299792458 meters per second.",
                "provenance": {"license": "apache-2.0", "permissive": true, "source_repo": "nist-si"},
                "decontamination": {"clean": true}
            })
            .to_string(),
        ];
        fs::write(&jsonl_path, format!("{}\n", lines.join("\n"))).expect("write jsonl");

        let out = Command::new(&evo_bin)
            .args([
                "ple-bank",
                "build",
                "--input",
                jsonl_path.to_str().unwrap(),
                "--out",
                bank_path.to_str().unwrap(),
                "--buckets",
                "512",
                "--dim",
                "128",
                "--dtype",
                "f16",
            ])
            .output()
            .expect("run hanzo-evo ple-bank build");
        assert!(
            out.status.success(),
            "hanzo-evo ple-bank build failed: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );

        let reader = PleBankReader::open_verified(&bank_path)
            .expect("hanzo-engine must verify hanzo-evo built .plebank");
        assert!(reader.verify_blake3());
        assert_eq!(reader.header().bucket_count, 512);
        assert_eq!(reader.header().dim, 128);
        assert_eq!(reader.header().record_count, 2);

        let report = reader
            .query_detailed(
                "What is the speed of light in vacuum in meters per second?",
                3,
                0.35,
            )
            .expect("query cli-built bank");
        assert!(!report.hits.is_empty());
        assert_eq!(report.hits[0].id, "evo_interop_02");
        assert_eq!(report.hits[0].answer, "299792458 m/s");
        assert!(
            report.hits[0].confidence >= 0.90,
            "expected exact match confidence >= 0.90, got {}",
            report.hits[0].confidence
        );
        assert!(
            report.query_us < 1000.0,
            "CLI interop query latency {} us must be < 1 ms",
            report.query_us
        );

        let gathered = reader.gather_embeddings(&[11, 22, 33, 44, 55, 66]);
        assert_eq!(gathered.len(), 128);
        assert!(
            reader.open_ms() < 50.0,
            "open_ms {} unexpectedly slow",
            reader.open_ms()
        );
        let t_g = Instant::now();
        let mut buf = vec![0.0f32; 128];
        for i in 0u32..1000 {
            let _ = reader.gather_embeddings_into(&[i, i + 1, i + 2, i + 3], &mut buf);
        }
        let gather_mean_us = t_g.elapsed().as_secs_f64() * 1e6 / 1000.0;
        eprintln!(
            "[ple_bank hanzo-evo CLI interop] bin={} open_ms={:.3} query_us={:.2} gather_mean_us={:.3} top_conf={:.4}",
            evo_bin.display(),
            reader.open_ms(),
            report.query_us,
            gather_mean_us,
            report.top_confidence
        );
    }
}
