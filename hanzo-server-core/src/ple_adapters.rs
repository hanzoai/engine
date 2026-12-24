// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![deny(warnings)]
//! Live hot-mount HTTP endpoints for:
//! - Zero-Copy NVMe-`mmap` Sparse PLE Factual Memory Bank (`*.plebank`, magic `HPLE`):
//!   - `GET  /v1/ple-bank/status`
//!   - `POST /v1/ple-bank/load`
//!   - `POST /v1/ple-bank/unload`
//!   - `POST /v1/ple-bank/query`
//! - Hot-Mountable 1-Bit `BitDelta` / `CompressedDeltaBundle` Overlays:
//!   - `GET  /v1/adapters/status`
//!   - `POST /v1/adapters/load`
//!   - `POST /v1/adapters/unload`

use std::path::{Path, PathBuf};

use axum::{extract::State, http::StatusCode, response::IntoResponse, Json};
use either::Either;
use hanzo_engine::{
    AdapterLoadRequest, AdapterRuntime, PleBankMountConfig, PleBankRuntime,
    ple_bank::{DEFAULT_MIN_SCORE, DEFAULT_TOP_K},
};
use indexmap::IndexMap;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::types::ExtractedState;

#[derive(Debug, Deserialize)]
pub struct PleBankLoadRequest {
    pub path: String,
    #[serde(default)]
    pub inject_context: bool,
    #[serde(default = "default_ple_top_k")]
    pub top_k: usize,
    #[serde(default = "default_ple_min_score")]
    pub min_score: f32,
}

const fn default_ple_top_k() -> usize {
    DEFAULT_TOP_K
}

const fn default_ple_min_score() -> f32 {
    DEFAULT_MIN_SCORE
}

#[derive(Debug, Deserialize)]
pub struct PleBankQueryRequest {
    pub query: String,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub min_score: Option<f32>,
}

#[derive(Debug, Deserialize)]
pub struct AdapterLoadHttpRequest {
    pub path: String,
    #[serde(default)]
    pub sku: Option<String>,
    #[serde(default, alias = "model_id")]
    pub model: Option<String>,
    #[serde(default = "default_true")]
    pub set_default: bool,
}

const fn default_true() -> bool {
    true
}

#[derive(Debug, Default, Deserialize)]
pub struct AdapterUnloadHttpRequest {
    #[serde(default, alias = "model_id")]
    pub model: Option<String>,
}

fn error_json(status: StatusCode, code: &str, message: impl Into<String>) -> (StatusCode, Json<Value>) {
    (
        status,
        Json(json!({
            "error": {
                "message": message.into(),
                "type": "invalid_request_error",
                "code": code
            }
        })),
    )
}

fn validate_ple_bank_path(raw: &str) -> Result<PathBuf, (StatusCode, Json<Value>)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(error_json(
            StatusCode::BAD_REQUEST,
            "invalid_path",
            "path must be a non-empty .plebank file path",
        ));
    }
    let path = Path::new(trimmed);
    let has_ext = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("plebank"));
    if !has_ext {
        return Err(error_json(
            StatusCode::BAD_REQUEST,
            "invalid_extension",
            format!(
                "refusing to load '{}': file must have .plebank extension",
                path.display()
            ),
        ));
    }
    let canon = std::fs::canonicalize(path).map_err(|e| {
        error_json(
            StatusCode::BAD_REQUEST,
            "path_not_found",
            format!("cannot resolve .plebank path '{}': {e}", path.display()),
        )
    })?;
    if !canon.is_file() {
        return Err(error_json(
            StatusCode::BAD_REQUEST,
            "not_a_file",
            format!("'{}' is not a regular file", canon.display()),
        ));
    }
    Ok(canon)
}

pub(crate) fn handle_ple_bank_status(rt: &PleBankRuntime) -> (StatusCode, Json<Value>) {
    (StatusCode::OK, Json(json!(rt.status())))
}

pub(crate) fn handle_ple_bank_load(
    rt: &PleBankRuntime,
    req: PleBankLoadRequest,
) -> (StatusCode, Json<Value>) {
    let canon = match validate_ple_bank_path(&req.path) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let cfg = PleBankMountConfig {
        path: canon,
        inject_context: req.inject_context,
        top_k: req.top_k,
        min_score: req.min_score,
    };
    match rt.load(cfg) {
        Ok(status) => (StatusCode::OK, Json(json!(status))),
        Err(err) => error_json(StatusCode::BAD_REQUEST, "ple_bank_load_failed", err),
    }
}

pub(crate) fn handle_ple_bank_unload(rt: &PleBankRuntime) -> (StatusCode, Json<Value>) {
    (StatusCode::OK, Json(json!(rt.unload())))
}

pub(crate) fn handle_ple_bank_query(
    rt: &PleBankRuntime,
    req: PleBankQueryRequest,
) -> (StatusCode, Json<Value>) {
    if req.query.trim().is_empty() {
        return error_json(
            StatusCode::BAD_REQUEST,
            "empty_query",
            "query must be non-empty",
        );
    }
    match rt.query(&req.query, req.top_k, req.min_score) {
        Ok(report) => (StatusCode::OK, Json(json!(report))),
        Err(err) => error_json(StatusCode::BAD_REQUEST, "ple_bank_query_failed", err),
    }
}

pub(crate) fn handle_adapters_status(rt: &AdapterRuntime) -> (StatusCode, Json<Value>) {
    (StatusCode::OK, Json(json!(rt.status())))
}

/// `GET /v1/ple-bank/status` — inspect active `*.plebank` factual memory bank mount state.
pub async fn ple_bank_status(State(state): ExtractedState) -> impl IntoResponse {
    handle_ple_bank_status(state.ple_bank())
}

/// `POST /v1/ple-bank/load` — zero-copy `mmap` load + fail-closed BLAKE3 / ML-DSA-65 verification.
pub async fn ple_bank_load(
    State(state): ExtractedState,
    Json(req): Json<PleBankLoadRequest>,
) -> impl IntoResponse {
    handle_ple_bank_load(state.ple_bank(), req)
}

/// `POST /v1/ple-bank/unload` — atomically unmount any active `*.plebank`.
pub async fn ple_bank_unload(State(state): ExtractedState) -> impl IntoResponse {
    handle_ple_bank_unload(state.ple_bank())
}

/// `POST /v1/ple-bank/query` — sub-millisecond factual query against the mounted `*.plebank`.
pub async fn ple_bank_query(
    State(state): ExtractedState,
    Json(req): Json<PleBankQueryRequest>,
) -> impl IntoResponse {
    handle_ple_bank_query(state.ple_bank(), req)
}

/// `GET /v1/adapters/status` — inspect active 1-bit `BitDelta` / `CompressedDeltaBundle` overlay.
pub async fn adapters_status(State(state): ExtractedState) -> impl IntoResponse {
    handle_adapters_status(state.adapter_runtime())
}

/// `POST /v1/adapters/load` — validate 0 routed experts touched, parse `CompressedDeltaBundle`,
/// and hot-mount onto live pipeline & registered `LowBitResidualLinear` layers with zero base reload.
pub async fn adapters_load(
    State(state): ExtractedState,
    Json(req): Json<AdapterLoadHttpRequest>,
) -> impl IntoResponse {
    let trimmed = req.path.trim();
    if trimmed.is_empty() {
        return error_json(
            StatusCode::BAD_REQUEST,
            "invalid_path",
            "path must be a non-empty .safetensors BitDelta/CompressedDeltaBundle path",
        );
    }
    let load_req = AdapterLoadRequest {
        path: PathBuf::from(trimmed),
        sku: req.sku,
        model_id: req.model,
        set_default: req.set_default,
    };
    match state.load_bitdelta_adapter(load_req).await {
        Ok(status) => (StatusCode::OK, Json(json!(status))),
        Err(err) => error_json(StatusCode::BAD_REQUEST, "adapter_load_failed", err),
    }
}

/// `POST /v1/adapters/unload` — unmount active `BitDelta` / `CompressedDeltaBundle` overlay,
/// restoring bit-exact `0.0` residual base execution.
pub async fn adapters_unload(
    State(state): ExtractedState,
    body: Option<Json<AdapterUnloadHttpRequest>>,
) -> impl IntoResponse {
    let model = body.and_then(|Json(b)| b.model);
    match state.unload_bitdelta_adapter(model.as_deref()).await {
        Ok(status) => (StatusCode::OK, Json(json!(status))),
        Err(err) => error_json(StatusCode::INTERNAL_SERVER_ERROR, "adapter_unload_failed", err),
    }
}

/// Optional fail-closed factual grounding injection hook for `/v1/chat/completions`.
///
/// Explicitly a zero-cost no-op when unmounted or when `inject_context == false`.
pub(crate) fn maybe_inject_ple_factual_context(
    ple_bank: &PleBankRuntime,
    messages: &mut Vec<IndexMap<String, Either<String, Vec<IndexMap<String, Value>>>>>,
) -> Result<(), String> {
    if !ple_bank.is_mounted() {
        return Ok(());
    }
    let latest_user_prompt = extract_latest_user_prompt(messages);
    let Some(prompt) = latest_user_prompt else {
        return Ok(());
    };
    let Some((context_block, _report)) = ple_bank.maybe_build_factual_context(&prompt)? else {
        return Ok(());
    };

    if let Some(first) = messages.first_mut() {
        let is_system = matches!(first.get("role"), Some(Either::Left(r)) if r == "system");
        if is_system {
            if let Some(Either::Left(existing)) = first.get_mut("content") {
                if !existing.is_empty() {
                    existing.push_str("\n\n");
                }
                existing.push_str(&context_block);
                return Ok(());
            }
        }
    }

    let mut sys_msg: IndexMap<String, Either<String, Vec<IndexMap<String, Value>>>> =
        IndexMap::new();
    sys_msg.insert("role".to_string(), Either::Left("system".to_string()));
    sys_msg.insert("content".to_string(), Either::Left(context_block));
    messages.insert(0, sys_msg);
    Ok(())
}

fn extract_latest_user_prompt(
    messages: &[IndexMap<String, Either<String, Vec<IndexMap<String, Value>>>>],
) -> Option<String> {
    for msg in messages.iter().rev() {
        let is_user = matches!(msg.get("role"), Some(Either::Left(r)) if r == "user");
        if !is_user {
            continue;
        }
        match msg.get("content") {
            Some(Either::Left(text)) if !text.trim().is_empty() => return Some(text.clone()),
            Some(Either::Right(parts)) => {
                let mut combined = String::new();
                for part in parts {
                    if let Some(Value::String(t)) = part.get("text") {
                        if !combined.is_empty() {
                            combined.push(' ');
                        }
                        combined.push_str(t);
                    }
                }
                if !combined.trim().is_empty() {
                    return Some(combined);
                }
            }
            _ => {}
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use axum::{
        routing::{get, post},
        Router,
    };
    use hanzo_engine::adapter_runtime::serialize_bitdelta_safetensors_bytes;
    use hanzo_engine::ple_bank::{build_ple_bank_bytes, PleEmbedDtype, PleFactInput};
    use hanzo_ml::quantized::GgmlDType;
    use hanzo_ml::{DType, Device, Tensor};
    use hanzo_quant::LowBitResidualLinear;
    use serde_json::Value;

    use super::*;

    #[derive(Clone)]
    struct TestRuntimeState {
        ple: Arc<PleBankRuntime>,
        adapters: Arc<AdapterRuntime>,
    }

    fn test_router(state: TestRuntimeState) -> Router {
        Router::new()
            .route(
                "/v1/ple-bank/status",
                get(|State(st): State<TestRuntimeState>| async move {
                    handle_ple_bank_status(&st.ple)
                }),
            )
            .route(
                "/v1/ple-bank/load",
                post(
                    |State(st): State<TestRuntimeState>, Json(req): Json<PleBankLoadRequest>| async move {
                        handle_ple_bank_load(&st.ple, req)
                    },
                ),
            )
            .route(
                "/v1/ple-bank/unload",
                post(|State(st): State<TestRuntimeState>| async move {
                    handle_ple_bank_unload(&st.ple)
                }),
            )
            .route(
                "/v1/ple-bank/query",
                post(
                    |State(st): State<TestRuntimeState>, Json(req): Json<PleBankQueryRequest>| async move {
                        handle_ple_bank_query(&st.ple, req)
                    },
                ),
            )
            .route(
                "/v1/adapters/status",
                get(|State(st): State<TestRuntimeState>| async move {
                    handle_adapters_status(&st.adapters)
                }),
            )
            .route(
                "/v1/adapters/load",
                post(
                    |State(st): State<TestRuntimeState>,
                     Json(req): Json<AdapterLoadHttpRequest>| async move {
                        match st.adapters.load_validated(
                            Path::new(req.path.trim()),
                            req.sku,
                            &Device::Cpu,
                            false,
                            None,
                        ) {
                            Ok(status) => (StatusCode::OK, Json(json!(status))),
                            Err(err) => {
                                error_json(StatusCode::BAD_REQUEST, "adapter_load_failed", err)
                            }
                        }
                    },
                ),
            )
            .route(
                "/v1/adapters/unload",
                post(|State(st): State<TestRuntimeState>| async move {
                    match st.adapters.unload() {
                        Ok(status) => (StatusCode::OK, Json(json!(status))),
                        Err(err) => error_json(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "adapter_unload_failed",
                            err,
                        ),
                    }
                }),
            )
            .with_state(state)
    }

    fn write_bitdelta_safetensors(
        path: &Path,
        module_name: &str,
        delta: &[f32],
        n_out: usize,
        k_in: usize,
    ) {
        let bytes = serialize_bitdelta_safetensors_bytes(module_name, delta, n_out, k_in).unwrap();
        std::fs::write(path, bytes).unwrap();
    }

    #[tokio::test]
    async fn http_roundtrip_ple_bank_and_bitdelta_adapters() {
        let dir = tempfile::tempdir().expect("tempdir");

        // 1. Build signed HPLE .plebank fixture
        let bank_path = dir.path().join("http_facts.plebank");
        let facts = vec![PleFactInput {
            id: "http_fact_01".to_string(),
            track: "science".to_string(),
            subtrack: "physics".to_string(),
            prompt: "What is the Planck constant exact SI value?".to_string(),
            answer: "6.62607015e-34 J*s".to_string(),
            response_snippet: "Exact SI value h = 6.62607015e-34 J*s.".to_string(),
            abstention_expected: false,
            license: "cc0-1.0".to_string(),
            source_repo: "nist-si".to_string(),
        }];
        let bank_bytes = build_ple_bank_bytes(
            &facts,
            128,
            64,
            PleEmbedDtype::F16,
            4,
            Some(([0x19u8; 32], "http-test-signer")),
        )
        .unwrap();
        std::fs::write(&bank_path, bank_bytes).unwrap();

        // 2. Build BitDelta bundle fixture + register a CPU LowBitResidualLinear
        let n_out = 16usize;
        let k_in = 32usize;
        let module_name = "model.layers.0.linear_attn.out_proj";
        let base_w_vec: Vec<f32> = (0..n_out * k_in)
            .map(|i| (((i * 7 + 1) % 19) as f32 - 9.0) * 0.02)
            .collect();
        let base_w = Tensor::from_vec(base_w_vec, (n_out, k_in), &Device::Cpu).unwrap();
        let (linear, _) = LowBitResidualLinear::from_weight(
            &base_w,
            GgmlDType::Q8_0,
            0,
            0,
            0,
            0.0,
            None,
            &Device::Cpu,
        )
        .unwrap();
        let linear = Arc::new(linear);
        let x = Tensor::from_vec(
            (0..2 * k_in).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect(),
            (2, k_in),
            &Device::Cpu,
        )
        .unwrap();
        let y_base = linear
            .forward(&x)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        let mut delta = vec![0.0f32; n_out * k_in];
        for r in 0..n_out {
            let alpha = 0.04f32;
            for c in 0..k_in {
                delta[r * k_in + c] = if (r + c) % 2 == 0 { alpha } else { -alpha };
            }
        }
        let bd_path = dir.path().join("http_bitdelta.safetensors");
        write_bitdelta_safetensors(&bd_path, module_name, &delta, n_out, k_in);

        let state = TestRuntimeState {
            ple: Arc::new(PleBankRuntime::new()),
            adapters: Arc::new(AdapterRuntime::new()),
        };
        state
            .adapters
            .register_residual_layer(module_name, Arc::clone(&linear));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = test_router(state.clone());
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let base_url = format!("http://{addr}");
        let client = reqwest::Client::new();

        // PLE bank status -> load -> status -> query -> context injection -> unload
        let st0: Value = client
            .get(format!("{base_url}/v1/ple-bank/status"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(st0["mounted"], false);

        let load_resp: Value = client
            .post(format!("{base_url}/v1/ple-bank/load"))
            .json(&json!({
                "path": bank_path.to_str().unwrap(),
                "inject_context": true,
                "top_k": 3,
                "min_score": 0.35
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(load_resp["mounted"], true);
        assert_eq!(load_resp["blake3_verified"], true);
        assert_eq!(load_resp["signature_verified"], true);

        let query_resp: Value = client
            .post(format!("{base_url}/v1/ple-bank/query"))
            .json(&json!({
                "query": "What is the Planck constant exact SI value?",
                "top_k": 3
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(query_resp["hits"][0]["id"], "http_fact_01");
        assert_eq!(query_resp["hits"][0]["answer"], "6.62607015e-34 J*s");
        assert!(query_resp["query_us"].as_f64().unwrap() < 1000.0);

        // Verify optional factual context injection hook
        let mut msgs = vec![{
            let mut m = IndexMap::new();
            m.insert("role".to_string(), Either::Left("user".to_string()));
            m.insert(
                "content".to_string(),
                Either::Left("What is the Planck constant exact SI value?".to_string()),
            );
            m
        }];
        maybe_inject_ple_factual_context(&state.ple, &mut msgs).unwrap();
        assert_eq!(msgs.len(), 2);
        assert!(matches!(msgs[0].get("role"), Some(Either::Left(r)) if r == "system"));
        assert!(matches!(msgs[0].get("content"), Some(Either::Left(c)) if c.contains("6.62607015e-34")));

        let unload_resp: Value = client
            .post(format!("{base_url}/v1/ple-bank/unload"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(unload_resp["mounted"], false);

        // BitDelta adapter status -> load -> verify forward -> unload -> verify bit-exact 0.0 restore
        let ad0: Value = client
            .get(format!("{base_url}/v1/adapters/status"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(ad0["loaded"], false);

        let ad_load: Value = client
            .post(format!("{base_url}/v1/adapters/load"))
            .json(&json!({
                "path": bd_path.to_str().unwrap(),
                "sku": "http-bd-test"
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(ad_load["loaded"], true);
        assert_eq!(ad_load["bitdelta_module_count"], 1);
        assert_eq!(ad_load["routed_experts_touched"], 0);
        assert_eq!(ad_load["mounted_residual_layers"], 1);

        let y_mounted = linear
            .forward(&x)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let shift = y_mounted
            .iter()
            .zip(y_base.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(shift > 1e-2, "mounted BitDelta must shift output");

        let ad_unload: Value = client
            .post(format!("{base_url}/v1/adapters/unload"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(ad_unload["loaded"], false);

        let y_restored = linear
            .forward(&x)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let restore_diff = y_restored
            .iter()
            .zip(y_base.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(restore_diff, 0.0, "BitDelta unload must restore exact 0.0 base");

        server_task.abort();
    }
}
