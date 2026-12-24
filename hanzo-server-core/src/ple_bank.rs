//! Server-side runtime, HTTP status endpoint (`GET /v1/ple-bank/status`), and calibrated
//! chat-completion grounding hook for zero-copy NVMe-`mmap` `HPLE` factual memory banks.
//!
//! When no `*.plebank` is configured (`PleBankExtension(None)`), every code path is a strict
//! zero-overhead no-op with zero behavior change.

#![deny(warnings)]

use std::sync::Arc;

use anyhow::Result;
use axum::{response::IntoResponse, Extension, Json};
use either::Either;
use hanzo_engine::{
    format_verified_grounding, PleBank, PleBankConfig, PleBankError, PleBankVerifyStatus,
    PleQueryResult,
};
use serde::{Deserialize, Serialize};
use tracing::{debug, info, warn};

use crate::openai::{Message, MessageContent};

/// Mounted bank metadata and verification status surfaced via `GET /v1/ple-bank/status`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PleBankMountStatus {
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
    pub min_confidence: f32,
    pub top_k: usize,
}

impl PleBankMountStatus {
    fn from_verify(v: PleBankVerifyStatus, cfg: &PleBankConfig) -> Self {
        Self {
            bank_path: v.bank_path,
            version: v.version,
            bucket_count: v.bucket_count,
            dim: v.dim,
            embedding_dtype: v.embedding_dtype,
            record_count: v.record_count,
            num_hashes: v.num_hashes,
            file_size_bytes: v.file_size_bytes,
            cold_open_ms: v.cold_open_ms,
            verify_ms: v.verify_ms,
            blake3_verified: v.blake3_verified,
            content_blake3: v.content_blake3,
            signed_ml_dsa_65: v.signed_ml_dsa_65,
            signature_verified: v.signature_verified,
            pubkey_pinned: v.pubkey_pinned,
            signer_id: v.signer_id,
            key_id: v.key_id,
            min_confidence: cfg.ple_bank_min_confidence,
            top_k: cfg.ple_bank_top_k,
        }
    }
}

/// JSON payload returned by `GET /v1/ple-bank/status`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PleBankStatusResponse {
    pub mounted: bool,
    pub status: Option<PleBankMountStatus>,
}

/// Mounted, verified NVMe-`mmap` `HPLE` factual bank runtime shared across HTTP handlers and
/// Zen 8 engine layers.
#[derive(Debug)]
pub struct PleBankRuntime {
    bank: Arc<PleBank>,
    config: PleBankConfig,
    status: PleBankMountStatus,
}

impl PleBankRuntime {
    /// Opens and cryptographically verifies a `*.plebank` artifact from [`PleBankConfig`].
    ///
    /// Fails closed on invalid config, missing/corrupt file, BLAKE3 digest mismatch, invalid
    /// `ML-DSA-65` signature, or unpinned/mismatched signing key.
    pub fn mount(config: PleBankConfig) -> Result<Self> {
        config.validate()?;
        let path = config
            .ple_bank_path
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("ple_bank_path is not configured"))?;

        let (bank, verify) = PleBank::open_and_verify(path, config.ple_bank_pubkey.as_deref())?;
        let status = PleBankMountStatus::from_verify(verify, &config);

        info!(
            path = %status.bank_path,
            records = status.record_count,
            buckets = status.bucket_count,
            dim = status.dim,
            dtype = %status.embedding_dtype,
            file_size_bytes = status.file_size_bytes,
            cold_open_ms = format!("{:.4}", status.cold_open_ms),
            verify_ms = format!("{:.3}", status.verify_ms),
            signed_ml_dsa_65 = status.signed_ml_dsa_65,
            pubkey_pinned = status.pubkey_pinned,
            min_confidence = status.min_confidence,
            top_k = status.top_k,
            "Mounted verified HPLE NVMe-mmap factual bank"
        );

        Ok(Self {
            bank: Arc::new(bank),
            config,
            status,
        })
    }

    /// Returns a cheap clone of the underlying `Arc<PleBank>` mmap handle.
    pub fn bank(&self) -> Arc<PleBank> {
        Arc::clone(&self.bank)
    }

    /// Returns the verification & mount status snapshot.
    pub fn status(&self) -> &PleBankMountStatus {
        &self.status
    }

    /// Returns the active declarative configuration.
    pub fn config(&self) -> &PleBankConfig {
        &self.config
    }

    /// Queries the mounted bank and formats a calibrated grounding block ONLY when
    /// `top_confidence >= min_confidence`.
    pub fn ground_query(
        &self,
        query: &str,
    ) -> Result<Option<(String, PleQueryResult)>, PleBankError> {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        let result = self.bank.query_text(trimmed, self.config.ple_bank_top_k)?;
        let grounding = format_verified_grounding(&result, self.config.ple_bank_min_confidence);
        Ok(grounding.map(|block| (block, result)))
    }
}

/// Axum [`Extension`] wrapper holding the optional mounted [`PleBankRuntime`].
#[derive(Clone, Default, Debug)]
pub struct PleBankExtension(pub Option<Arc<PleBankRuntime>>);

/// `GET /v1/ple-bank/status` — reports whether an `HPLE` NVMe-`mmap` factual bank is mounted
/// along with its cryptographic verification and index statistics.
pub async fn ple_bank_status(
    ple_bank: Option<Extension<PleBankExtension>>,
) -> impl IntoResponse {
    let status = ple_bank
        .and_then(|ext| ext.0 .0)
        .map(|rt| rt.status().clone());
    Json(PleBankStatusResponse {
        mounted: status.is_some(),
        status,
    })
}

fn extract_latest_user_text(messages: &Either<Vec<Message>, String>) -> Option<String> {
    match messages {
        Either::Right(raw) => {
            let trimmed = raw.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_string())
        }
        Either::Left(msgs) => msgs
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .and_then(|m| m.content.as_deref())
            .and_then(|content| match content {
                Either::Left(text) => {
                    let trimmed = text.trim();
                    (!trimmed.is_empty()).then(|| trimmed.to_string())
                }
                Either::Right(parts) => {
                    let mut joined = String::new();
                    for part in parts {
                        if let Some(t) = part.get("text").and_then(|inner| inner.as_ref().left()) {
                            let s = t.trim();
                            if !s.is_empty() {
                                if !joined.is_empty() {
                                    joined.push(' ');
                                }
                                joined.push_str(s);
                            }
                        }
                    }
                    (!joined.is_empty()).then_some(joined)
                }
            }),
    }
}

/// Runs the calibrated `HPLE` factual lookup against the latest user turn and injects a verified
/// system grounding block ONLY when `top_confidence >= min_confidence`.
///
/// When confidence is below `min_confidence` (or query has no evidence), leaves `messages`
/// completely untouched so the model's calibrated abstention weights govern the reply.
pub(crate) fn attach_ple_bank_grounding(
    runtime: &PleBankRuntime,
    messages: &mut Either<Vec<Message>, String>,
) -> Option<PleQueryResult> {
    let query_text = extract_latest_user_text(messages)?;
    match runtime.ground_query(&query_text) {
        Ok(Some((grounding, result))) => {
            debug!(
                gate = result.gate_decision.as_str(),
                top_confidence = result.top_confidence,
                query_us = result.query_us,
                hits = result.hits.len(),
                "Injecting HPLE verified factual grounding"
            );
            match messages {
                Either::Left(msgs) => {
                    if let Some(first) = msgs.first_mut() {
                        if first.role == "system" {
                            if let Some(Either::Left(existing)) = first.content.as_deref() {
                                let merged = format!("{existing}\n\n{grounding}");
                                first.content = Some(MessageContent::from_text(merged));
                                return Some(result);
                            }
                        }
                    }
                    msgs.insert(
                        0,
                        Message {
                            content: Some(MessageContent::from_text(grounding)),
                            role: "system".to_string(),
                            name: None,
                            tool_calls: None,
                            tool_call_id: None,
                            reasoning_content: None,
                        },
                    );
                }
                Either::Right(raw) => {
                    *raw = format!("{grounding}\n\n{raw}");
                }
            }
            Some(result)
        }
        Ok(None) => None,
        Err(err) => {
            warn!(error = %err, "HPLE factual bank lookup error; deferring to model");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::response::IntoResponse;
    use std::path::Path;

    #[tokio::test]
    async fn status_endpoint_reports_unmounted_when_disabled() {
        let resp = ple_bank_status(Some(Extension(PleBankExtension::default())))
            .await
            .into_response();
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024)
            .await
            .unwrap();
        let parsed: PleBankStatusResponse = serde_json::from_slice(&bytes).unwrap();
        assert!(!parsed.mounted);
        assert!(parsed.status.is_none());
    }

    #[tokio::test]
    async fn mounted_real_plebank_status_and_calibrated_chat_grounding() {
        let bank_path = Path::new("/tmp/zen8_knowledge_calib_1k.plebank");
        let pub_path = Path::new("/tmp/zen8_ple_signer.pub.json");
        if !bank_path.exists() {
            return;
        }
        let cfg = PleBankConfig {
            ple_bank_path: Some(bank_path.to_path_buf()),
            ple_bank_pubkey: pub_path.exists().then(|| pub_path.to_path_buf()),
            ple_bank_min_confidence: 0.55,
            ple_bank_top_k: 3,
        };
        let rt = Arc::new(PleBankRuntime::mount(cfg).expect("real plebank must mount"));

        // Status endpoint reflects mounted bank & verification flags
        let resp = ple_bank_status(Some(Extension(PleBankExtension(Some(Arc::clone(&rt))))))
            .await
            .into_response();
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024)
            .await
            .unwrap();
        let parsed: PleBankStatusResponse = serde_json::from_slice(&bytes).unwrap();
        assert!(parsed.mounted);
        let st = parsed.status.unwrap();
        assert!(st.blake3_verified);
        assert!(st.record_count > 0);
        if pub_path.exists() {
            assert!(st.signed_ml_dsa_65);
            assert!(st.pubkey_pinned);
            assert_eq!(st.signature_verified, Some(true));
        }

        // High-confidence query injects a leading system grounding message
        let sample = rt.bank().read_record(0).unwrap();
        let mut msgs = Either::Left(vec![Message {
            content: Some(MessageContent::from_text(sample.prompt.clone())),
            role: "user".to_string(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }]);
        let qr = attach_ple_bank_grounding(&rt, &mut msgs).expect("sample record should ground");
        assert!(qr.top_confidence >= 0.55);
        let Either::Left(updated) = &msgs else {
            panic!("expected chat messages");
        };
        assert_eq!(updated.len(), 2);
        assert_eq!(updated[0].role, "system");
        let sys_text = updated[0]
            .content
            .as_deref()
            .and_then(|c| c.as_ref().left())
            .unwrap();
        assert!(sys_text.contains("[Verified Factual Reference]"));
        assert!(sys_text.contains("- Verified Answer:"));
        assert!(!sys_text.to_ascii_lowercase().contains("abstention"));
        assert!(!sys_text.to_ascii_lowercase().contains("do not fabricate"));

        // Low-evidence unrelated query leaves messages completely untouched
        let mut miss_msgs = Either::Left(vec![Message {
            content: Some(MessageContent::from_text(
                "zzqxjkvp nonexistent hyperspace unicorn".to_string(),
            )),
            role: "user".to_string(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }]);
        assert!(attach_ple_bank_grounding(&rt, &mut miss_msgs).is_none());
        let Either::Left(unchanged) = &miss_msgs else {
            panic!("expected chat messages");
        };
        assert_eq!(unchanged.len(), 1);
        assert_eq!(unchanged[0].role, "user");
    }
}
