//! Internal HTTP endpoints for `HZHS` v1 Disaggregated Prefill/Decode handoff and
//! live Break-Even Policy inspection:
//!
//! - `POST /v1/internal/disagg/prefill`: prefill-only -> exports `HZHS` v1 binary or base64 JSON
//!   envelope with `X-Hanzo-HZHS-SHA256`, `X-Hanzo-Prompt-Tokens`, `X-Hanzo-Contract-Digest`.
//! - `POST /v1/internal/disagg/decode`: verifies integrity (`400 Bad Request`) & contract
//!   compatibility (`409 Conflict`), hydrates state, and returns non-streaming JSON or SSE stream.
//! - `GET /v1/internal/disagg/policy`: exposes local [`DisaggBreakEvenPolicy`] and break-even
//!   prompt thresholds across `1 / 10 / 25 / 100 / 200 Gbps`.

use std::convert::Infallible;
use std::sync::{Arc, Mutex};

use axum::{
    body::Bytes,
    extract::Query,
    http::{header, HeaderMap, HeaderName, HeaderValue, StatusCode},
    response::{
        sse::{Event, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Extension, Json, Router,
};
use base64::Engine as _;
use futures::stream;
use hanzo_engine::cluster::{
    DisaggBreakEvenPolicy, DisaggContractBinding, DisaggDecision, DisaggError, DisaggRuntimeEngine,
    DisaggWorkloadProfile, HzhsExportResult, HzhsHydrationResult, LinkBreakEvenThreshold,
    TenantScope, DEFAULT_DISAGG_MAX_PAYLOAD_BYTES,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::route_registry::{DISAGG_DECODE_ROUTE, DISAGG_POLICY_ROUTE, DISAGG_PREFILL_ROUTE};

pub const HEADER_HZHS_SHA256: &str = "x-hanzo-hzhs-sha256";
pub const HEADER_PROMPT_TOKENS: &str = "x-hanzo-prompt-tokens";
pub const HEADER_CONTRACT_DIGEST: &str = "x-hanzo-contract-digest";
pub const HEADER_REQUEST_ID: &str = "x-request-id";

/// Sampling parameters forwarded to a disaggregated decode worker.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct DisaggSamplingParams {
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub stop: Vec<String>,
}

/// Minimal chat message entry accepted by `POST /v1/internal/disagg/prefill`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DisaggChatMessage {
    pub role: String,
    pub content: String,
}

/// Request payload for `POST /v1/internal/disagg/prefill`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DisaggPrefillRequest {
    pub model: String,
    pub checkpoint_sha256: String,
    pub request_id: String,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub messages: Option<Vec<DisaggChatMessage>>,
    #[serde(default)]
    pub prompt_tokens: Option<Vec<u32>>,
    #[serde(default)]
    pub tokenizer_sha256: Option<String>,
    #[serde(default)]
    pub weight_revision: Option<String>,
    #[serde(default)]
    pub ple_sha256: Option<String>,
    #[serde(default)]
    pub ple_overlay_sha256: Option<String>,
    #[serde(default)]
    pub ple_overlay_rev: Option<u32>,
    #[serde(default)]
    pub mounted_bank_ids: Vec<String>,
    #[serde(default)]
    pub adapter_sha256: Option<String>,
    #[serde(default)]
    pub switch_linear_sku: Option<String>,
    #[serde(default)]
    pub adapter_rank: Option<u32>,
    #[serde(default)]
    pub tenant_org: Option<String>,
    #[serde(default)]
    pub tenant_project: Option<String>,
    #[serde(default)]
    pub memory_namespaces: Vec<String>,
    #[serde(default)]
    pub loop_pass_count: Option<u32>,
    #[serde(default)]
    pub rollback_epoch: Option<u64>,
    /// `"binary"` for raw `application/octet-stream`, or `"json"` for base64 JSON envelope.
    #[serde(default)]
    pub response_format: Option<String>,
}

/// Base64 JSON envelope returned by `POST /v1/internal/disagg/prefill` when binary is not requested.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DisaggPrefillJsonResponse {
    pub request_id: String,
    pub model: String,
    pub prompt_tokens: usize,
    pub hzhs_sha256: String,
    pub contract_digest: String,
    pub wire_bytes_len: usize,
    pub hzhs_base64: String,
}

/// JSON request payload for `POST /v1/internal/disagg/decode`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DisaggDecodeJsonRequest {
    pub hzhs_base64: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub request_id: Option<String>,
    #[serde(default)]
    pub stream: bool,
    #[serde(flatten)]
    pub sampling: DisaggSamplingParams,
}

/// Optional query parameters for binary `POST /v1/internal/disagg/decode` requests.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct DisaggDecodeQuery {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub request_id: Option<String>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub stream: Option<bool>,
}

/// Hydration diagnostics attached to a disaggregated decode completion response.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DisaggHydrationMeta {
    pub hydrated_prompt_tokens: usize,
    pub accepted_token_cursor: u64,
    pub hzhs_sha256: String,
    pub contract_digest: String,
    pub recurrent_slot_idx: Option<usize>,
    pub restored_kv_layers: usize,
    pub restored_gdn_layers: usize,
    pub restored_conv1d_layers: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DisaggDecodeChoice {
    pub index: usize,
    pub text: String,
    pub finish_reason: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DisaggUsage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

/// Non-streaming JSON response returned by `POST /v1/internal/disagg/decode`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DisaggDecodeResponse {
    pub id: String,
    pub object: String,
    pub model: String,
    pub choices: Vec<DisaggDecodeChoice>,
    pub usage: DisaggUsage,
    pub disagg: DisaggHydrationMeta,
}

/// Output produced by [`DisaggRuntime::hydrate_and_decode`].
#[derive(Clone, Debug)]
pub struct DisaggDecodeOutput {
    pub model: String,
    pub request_id: String,
    pub completion_chunks: Vec<String>,
    pub completion_tokens: usize,
    pub finish_reason: String,
    pub hydration: HzhsHydrationResult,
}

/// Query parameters accepted by `GET /v1/internal/disagg/policy`.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct DisaggPolicyQuery {
    #[serde(default)]
    pub fixed_recurrent_bytes: Option<u64>,
    #[serde(default)]
    pub kv_bytes_per_tok: Option<u64>,
    #[serde(default)]
    pub prefill_speedup_ratio: Option<f64>,
    #[serde(default)]
    pub prompt_tokens: Option<u64>,
    #[serde(default)]
    pub nic_link_gbps: Option<f64>,
    #[serde(default)]
    pub prefix_cache_hit_ratio: Option<f64>,
}

/// Response payload for `GET /v1/internal/disagg/policy`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DisaggPolicyResponse {
    pub policy: DisaggBreakEvenPolicy,
    pub workload_profile: DisaggWorkloadProfile,
    pub thresholds: Vec<LinkBreakEvenThreshold>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evaluation: Option<DisaggDecision>,
}

/// Runtime backend implementing prefill snapshot export and decode state hydration.
pub trait DisaggRuntime: Send + Sync {
    fn prefill_to_hzhs(
        &self,
        req: &DisaggPrefillRequest,
        prompt_tokens: &[u32],
    ) -> Result<HzhsExportResult, DisaggError>;

    fn hydrate_and_decode(
        &self,
        wire_bytes: &[u8],
        model: Option<&str>,
        request_id: &str,
        sampling: &DisaggSamplingParams,
        max_payload_bytes: usize,
    ) -> Result<DisaggDecodeOutput, DisaggError>;
}

type DecodeContinuationFn =
    Arc<dyn Fn(&HzhsHydrationResult, &DisaggSamplingParams) -> Vec<String> + Send + Sync>;

/// In-process disaggregated runtime backed by a real [`DisaggRuntimeEngine`]
/// (PagedAttention [`CacheEngine`] + [`KVCacheManager`] + [`HybridCache`]).
pub struct LocalDisaggRuntime {
    model_id: String,
    engine: Mutex<DisaggRuntimeEngine>,
    decode_fn: DecodeContinuationFn,
}

impl LocalDisaggRuntime {
    pub fn new(model_id: impl Into<String>, engine: DisaggRuntimeEngine) -> Self {
        let default_decode: DecodeContinuationFn = Arc::new(|hydrated, sampling| {
            let max_toks = sampling.max_tokens.unwrap_or(4).clamp(1, 32);
            (0..max_toks)
                .map(|step| {
                    let pos = hydrated.accepted_token_cursor.saturating_add(step as u64);
                    if step == 0 {
                        format!("tok@{pos}")
                    } else {
                        format!(" tok@{pos}")
                    }
                })
                .collect()
        });
        Self {
            model_id: model_id.into(),
            engine: Mutex::new(engine),
            decode_fn: default_decode,
        }
    }

    pub fn with_decode_fn<F>(mut self, f: F) -> Self
    where
        F: Fn(&HzhsHydrationResult, &DisaggSamplingParams) -> Vec<String> + Send + Sync + 'static,
    {
        self.decode_fn = Arc::new(f);
        self
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }
}

impl DisaggRuntime for LocalDisaggRuntime {
    fn prefill_to_hzhs(
        &self,
        req: &DisaggPrefillRequest,
        prompt_tokens: &[u32],
    ) -> Result<HzhsExportResult, DisaggError> {
        if !req.model.is_empty() && req.model != "default" && req.model != self.model_id {
            return Err(DisaggError::Unsupported {
                reason: format!(
                    "model `{}` does not expose a hybrid/paged disagg runtime on this node (loaded: `{}`)",
                    req.model, self.model_id
                ),
            });
        }
        let mut guard = self
            .engine
            .lock()
            .expect("LocalDisaggRuntime engine mutex poisoned");
        let local = &guard.contract;
        if req.checkpoint_sha256 != local.checkpoint_sha256 {
            return Err(DisaggError::DisaggContractMismatch {
                reason: format!(
                    "requested checkpoint_sha256={} does not match loaded checkpoint={}",
                    req.checkpoint_sha256, local.checkpoint_sha256
                ),
            });
        }
        let tenant_scope = if let Some(org) = req.tenant_org.clone() {
            TenantScope::new(
                org,
                req.tenant_project.clone(),
                req.memory_namespaces.clone(),
            )
        } else {
            local.tenant_scope.clone()
        };
        let binding = DisaggContractBinding {
            checkpoint_sha256: req.checkpoint_sha256.clone(),
            tokenizer_sha256: req
                .tokenizer_sha256
                .clone()
                .unwrap_or_else(|| local.tokenizer_sha256.clone()),
            weight_revision: req
                .weight_revision
                .clone()
                .unwrap_or_else(|| local.weight_revision.clone()),
            ple_sha256: req
                .ple_sha256
                .clone()
                .unwrap_or_else(|| local.ple_sha256.clone()),
            ple_overlay_sha256: req
                .ple_overlay_sha256
                .clone()
                .or_else(|| local.ple_overlay_sha256.clone()),
            ple_overlay_rev: req.ple_overlay_rev.unwrap_or(local.ple_overlay_rev),
            mounted_bank_ids: if req.mounted_bank_ids.is_empty() {
                local.mounted_bank_ids.clone()
            } else {
                req.mounted_bank_ids.clone()
            },
            adapter_sha256: req
                .adapter_sha256
                .clone()
                .or_else(|| local.adapter_sha256.clone()),
            switch_linear_sku: req
                .switch_linear_sku
                .clone()
                .or_else(|| local.switch_linear_sku.clone()),
            adapter_rank: req.adapter_rank.or(local.adapter_rank),
            tenant_scope,
            loop_pass_count: req.loop_pass_count.unwrap_or(local.loop_pass_count),
            draft_checkpoint_id: req.request_id.clone(),
            rollback_epoch: req.rollback_epoch.unwrap_or(1),
        };
        guard.prefill_and_export(prompt_tokens, &binding)
    }

    fn hydrate_and_decode(
        &self,
        wire_bytes: &[u8],
        model: Option<&str>,
        request_id: &str,
        sampling: &DisaggSamplingParams,
        max_payload_bytes: usize,
    ) -> Result<DisaggDecodeOutput, DisaggError> {
        if let Some(m) = model.filter(|m| !m.is_empty() && *m != "default") {
            if m != self.model_id {
                return Err(DisaggError::Unsupported {
                    reason: format!(
                        "model `{m}` does not expose a hybrid/paged disagg runtime on this node (loaded: `{}`)",
                        self.model_id
                    ),
                });
            }
        }
        let mut guard = self
            .engine
            .lock()
            .expect("LocalDisaggRuntime engine mutex poisoned");
        let (req_id, _blocks, hydrated) = guard.hydrate_from_hzhs(wire_bytes, max_payload_bytes)?;
        let chunks = (self.decode_fn)(&hydrated, sampling);
        let completion_tokens = chunks.len();
        guard.release_hydrated(req_id, hydrated.recurrent_slot_idx);

        Ok(DisaggDecodeOutput {
            model: self.model_id.clone(),
            request_id: request_id.to_string(),
            completion_chunks: chunks,
            completion_tokens,
            finish_reason: "stop".to_string(),
            hydration: hydrated,
        })
    }
}

/// Axum extension holding the node's disaggregated prefill/decode policy and optional runtime.
#[derive(Clone)]
pub struct DisaggExtension {
    pub policy: DisaggBreakEvenPolicy,
    pub profile: DisaggWorkloadProfile,
    pub runtime: Option<Arc<dyn DisaggRuntime>>,
    pub max_payload_bytes: usize,
}

impl Default for DisaggExtension {
    fn default() -> Self {
        Self {
            policy: DisaggBreakEvenPolicy::default(),
            profile: DisaggWorkloadProfile::default(),
            runtime: None,
            max_payload_bytes: DEFAULT_DISAGG_MAX_PAYLOAD_BYTES,
        }
    }
}

impl DisaggExtension {
    pub fn with_runtime(runtime: Arc<dyn DisaggRuntime>) -> Self {
        Self {
            runtime: Some(runtime),
            ..Self::default()
        }
    }

    pub fn with_policy(mut self, policy: DisaggBreakEvenPolicy) -> Self {
        self.policy = policy;
        self
    }

    pub fn with_profile(mut self, profile: DisaggWorkloadProfile) -> Self {
        self.profile = profile;
        self
    }

    pub fn with_max_payload_bytes(mut self, max_payload_bytes: usize) -> Self {
        self.max_payload_bytes = max_payload_bytes;
        self
    }
}

fn error_response(status: StatusCode, code: &str, message: impl Into<String>) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "code": code,
                "message": message.into(),
            }
        })),
    )
        .into_response()
}

fn disagg_error_to_http(err: &DisaggError) -> Response {
    let status = match err {
        DisaggError::DisaggContractMismatch { .. } => StatusCode::CONFLICT,
        DisaggError::DisaggIntegrityError { .. } => StatusCode::BAD_REQUEST,
        DisaggError::Unsupported { .. } => StatusCode::UNPROCESSABLE_ENTITY,
        DisaggError::StateIo { .. } => StatusCode::SERVICE_UNAVAILABLE,
    };
    error_response(status, err.code(), err.to_string())
}

fn attach_hzhs_headers(
    headers: &mut HeaderMap,
    hzhs_sha256: &str,
    prompt_tokens: usize,
    contract_digest: &str,
    request_id: &str,
) {
    if let Ok(v) = HeaderValue::from_str(hzhs_sha256) {
        headers.insert(HeaderName::from_static(HEADER_HZHS_SHA256), v);
    }
    if let Ok(v) = HeaderValue::from_str(&prompt_tokens.to_string()) {
        headers.insert(HeaderName::from_static(HEADER_PROMPT_TOKENS), v);
    }
    if let Ok(v) = HeaderValue::from_str(contract_digest) {
        headers.insert(HeaderName::from_static(HEADER_CONTRACT_DIGEST), v);
    }
    if let Ok(v) = HeaderValue::from_str(request_id) {
        headers.insert(HeaderName::from_static(HEADER_REQUEST_ID), v);
    }
}

/// Deterministic fallback tokenization when a caller provides `prompt` or `messages` text
/// instead of pre-tokenized `prompt_tokens`.
fn resolve_prompt_tokens(req: &DisaggPrefillRequest) -> Result<Vec<u32>, String> {
    if let Some(tokens) = &req.prompt_tokens {
        if tokens.is_empty() {
            return Err("prompt_tokens must be non-empty".to_string());
        }
        return Ok(tokens.clone());
    }
    let mut text = String::new();
    if let Some(prompt) = &req.prompt {
        text.push_str(prompt);
    } else if let Some(messages) = &req.messages {
        for msg in messages {
            if !text.is_empty() {
                text.push('\n');
            }
            text.push_str(&msg.role);
            text.push_str(": ");
            text.push_str(&msg.content);
        }
    }
    if text.trim().is_empty() {
        return Err("one of `prompt_tokens`, `prompt`, or `messages` must be provided".to_string());
    }
    let mut tokens = Vec::new();
    for chunk in text.as_bytes().chunks(4) {
        let mut word = [0u8; 4];
        word[..chunk.len()].copy_from_slice(chunk);
        tokens.push(u32::from_le_bytes(word));
    }
    Ok(tokens)
}

/// `POST /v1/internal/disagg/prefill`: run prefill-only and export a verified `HZHS` v1 envelope.
pub async fn disagg_prefill(
    Extension(ext): Extension<DisaggExtension>,
    headers: HeaderMap,
    Json(req): Json<DisaggPrefillRequest>,
) -> Response {
    if req.request_id.trim().is_empty() {
        return error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "request_id must be non-empty",
        );
    }
    let prompt_tokens = match resolve_prompt_tokens(&req) {
        Ok(toks) => toks,
        Err(msg) => return error_response(StatusCode::BAD_REQUEST, "invalid_request", msg),
    };
    let Some(runtime) = ext.runtime.as_ref() else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "disagg_runtime_unavailable",
            "this node does not expose a hybrid/paged disaggregated prefill runtime",
        );
    };

    let exported = match runtime.prefill_to_hzhs(&req, &prompt_tokens) {
        Ok(res) => res,
        Err(err) => return disagg_error_to_http(&err),
    };

    let wants_binary = req
        .response_format
        .as_deref()
        .is_some_and(|f| f.eq_ignore_ascii_case("binary"))
        || headers
            .get(header::ACCEPT)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.contains("application/octet-stream"));

    let mut resp_headers = HeaderMap::new();
    attach_hzhs_headers(
        &mut resp_headers,
        &exported.payload_sha256,
        exported.prompt_tokens,
        &exported.contract_digest,
        &req.request_id,
    );

    if wants_binary {
        resp_headers.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/octet-stream"),
        );
        (StatusCode::OK, resp_headers, exported.wire_bytes).into_response()
    } else {
        let hzhs_base64 = base64::engine::general_purpose::STANDARD.encode(&exported.wire_bytes);
        let body = DisaggPrefillJsonResponse {
            request_id: req.request_id,
            model: req.model,
            prompt_tokens: exported.prompt_tokens,
            hzhs_sha256: exported.payload_sha256,
            contract_digest: exported.contract_digest,
            wire_bytes_len: exported.wire_bytes.len(),
            hzhs_base64,
        };
        (StatusCode::OK, resp_headers, Json(body)).into_response()
    }
}

/// `POST /v1/internal/disagg/decode`: strictly verify `HZHS` v1 integrity & contract match,
/// hydrate state, and return completion (non-streaming JSON or SSE streaming).
pub async fn disagg_decode(
    Extension(ext): Extension<DisaggExtension>,
    headers: HeaderMap,
    Query(query): Query<DisaggDecodeQuery>,
    body: Bytes,
) -> Response {
    let is_binary = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.contains("application/octet-stream"));

    let (wire_bytes, model, request_id, sampling, is_stream) = if is_binary {
        if body.is_empty() {
            return error_response(
                StatusCode::BAD_REQUEST,
                "disagg_integrity_error",
                "empty binary HZHS payload",
            );
        }
        let req_id = query
            .request_id
            .or_else(|| {
                headers
                    .get(HEADER_REQUEST_ID)
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_string)
            })
            .unwrap_or_else(|| format!("disagg-{}", uuid::Uuid::new_v4()));
        let sampling = DisaggSamplingParams {
            max_tokens: query.max_tokens,
            temperature: query.temperature,
            top_p: query.top_p,
            stop: Vec::new(),
        };
        (
            body.to_vec(),
            query.model,
            req_id,
            sampling,
            query.stream.unwrap_or(false),
        )
    } else {
        let parsed: DisaggDecodeJsonRequest = match serde_json::from_slice(&body) {
            Ok(p) => p,
            Err(err) => {
                return error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request",
                    format!("malformed disagg decode JSON request: {err}"),
                );
            }
        };
        let wire = match base64::engine::general_purpose::STANDARD.decode(&parsed.hzhs_base64) {
            Ok(bytes) => bytes,
            Err(err) => {
                return error_response(
                    StatusCode::BAD_REQUEST,
                    "disagg_integrity_error",
                    format!("invalid base64 in hzhs_base64: {err}"),
                );
            }
        };
        let req_id = parsed
            .request_id
            .unwrap_or_else(|| format!("disagg-{}", uuid::Uuid::new_v4()));
        (wire, parsed.model, req_id, parsed.sampling, parsed.stream)
    };

    let Some(runtime) = ext.runtime.as_ref() else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "disagg_runtime_unavailable",
            "this node does not expose a hybrid/paged disaggregated decode runtime",
        );
    };

    let out = match runtime.hydrate_and_decode(
        &wire_bytes,
        model.as_deref(),
        &request_id,
        &sampling,
        ext.max_payload_bytes,
    ) {
        Ok(o) => o,
        Err(err) => return disagg_error_to_http(&err),
    };

    let mut resp_headers = HeaderMap::new();
    attach_hzhs_headers(
        &mut resp_headers,
        &out.hydration.payload_sha256,
        out.hydration.prompt_len,
        &out.hydration.contract_digest,
        &out.request_id,
    );

    if is_stream {
        let model_name = out.model.clone();
        let req_id = out.request_id.clone();
        let total = out.completion_chunks.len();
        let mut events: Vec<Result<Event, Infallible>> = Vec::with_capacity(total + 1);
        for (idx, chunk) in out.completion_chunks.into_iter().enumerate() {
            let finish = if idx + 1 == total {
                Some(out.finish_reason.clone())
            } else {
                None
            };
            let payload = json!({
                "id": req_id,
                "object": "text_completion",
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "text": chunk,
                    "finish_reason": finish,
                }],
            });
            events.push(Ok(Event::default().data(payload.to_string())));
        }
        events.push(Ok(Event::default().data("[DONE]")));
        let sse = Sse::new(stream::iter(events));
        (resp_headers, sse).into_response()
    } else {
        let text: String = out.completion_chunks.concat();
        let prompt_tokens = out.hydration.prompt_len;
        let completion_tokens = out.completion_tokens;
        let response = DisaggDecodeResponse {
            id: out.request_id,
            object: "text_completion".to_string(),
            model: out.model,
            choices: vec![DisaggDecodeChoice {
                index: 0,
                text,
                finish_reason: out.finish_reason,
            }],
            usage: DisaggUsage {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens.saturating_add(completion_tokens),
            },
            disagg: DisaggHydrationMeta {
                hydrated_prompt_tokens: prompt_tokens,
                accepted_token_cursor: out.hydration.accepted_token_cursor,
                hzhs_sha256: out.hydration.payload_sha256,
                contract_digest: out.hydration.contract_digest,
                recurrent_slot_idx: out.hydration.recurrent_slot_idx,
                restored_kv_layers: out.hydration.restored_kv_layers,
                restored_gdn_layers: out.hydration.restored_gdn_layers,
                restored_conv1d_layers: out.hydration.restored_conv1d_layers,
            },
        };
        (StatusCode::OK, resp_headers, Json(response)).into_response()
    }
}

/// `GET /v1/internal/disagg/policy`: expose local [`DisaggBreakEvenPolicy`] and break-even
/// prompt thresholds across `1 / 10 / 25 / 100 / 200 Gbps`.
pub async fn disagg_policy(
    Extension(ext): Extension<DisaggExtension>,
    Query(query): Query<DisaggPolicyQuery>,
) -> Response {
    let profile = DisaggWorkloadProfile {
        fixed_recurrent_bytes: query
            .fixed_recurrent_bytes
            .unwrap_or(ext.profile.fixed_recurrent_bytes),
        kv_bytes_per_tok: query
            .kv_bytes_per_tok
            .unwrap_or(ext.profile.kv_bytes_per_tok),
        prefill_speedup_ratio: query
            .prefill_speedup_ratio
            .unwrap_or(ext.profile.prefill_speedup_ratio),
    };
    let thresholds = ext.policy.threshold_table(
        profile.fixed_recurrent_bytes,
        profile.kv_bytes_per_tok,
        profile.prefill_speedup_ratio,
    );
    let evaluation = match (query.prompt_tokens, query.nic_link_gbps) {
        (Some(prompt_tokens), Some(nic_link_gbps)) => Some(ext.policy.evaluate(
            prompt_tokens,
            nic_link_gbps,
            query.prefix_cache_hit_ratio.unwrap_or(0.0),
            profile.fixed_recurrent_bytes,
            profile.kv_bytes_per_tok,
            profile.prefill_speedup_ratio,
        )),
        _ => None,
    };

    (
        StatusCode::OK,
        Json(DisaggPolicyResponse {
            policy: ext.policy,
            workload_profile: profile,
            thresholds,
            evaluation,
        }),
    )
        .into_response()
}

/// Builds a standalone Axum router exposing the `/v1/internal/disagg/{prefill,decode,policy}`
/// routes with the given [`DisaggExtension`].
pub fn disagg_router(ext: DisaggExtension) -> Router {
    Router::new()
        .route(DISAGG_PREFILL_ROUTE.path, post(disagg_prefill))
        .route(DISAGG_DECODE_ROUTE.path, post(disagg_decode))
        .route(DISAGG_POLICY_ROUTE.path, get(disagg_policy))
        .layer(Extension(ext))
}

#[cfg(test)]
#[path = "disagg_tests.rs"]
mod tests;
