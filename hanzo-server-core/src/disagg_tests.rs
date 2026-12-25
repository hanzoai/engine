use std::sync::Arc;

use axum::http::StatusCode;
use hanzo_engine::cluster::{
    DisaggContractBinding, DisaggRuntimeEngine, LocalEngineContract, StateDType, TenantScope,
    HZHS_HEADER_BYTES,
};
use hanzo_engine::PagedCacheType;
use hanzo_ml::DType;
use serde_json::{json, Value};
use tokio::net::TcpListener;

use super::*;

fn hex_sha(ch: char) -> String {
    std::iter::repeat_n(ch, 64).collect()
}

fn test_binding() -> DisaggContractBinding {
    DisaggContractBinding {
        checkpoint_sha256: hex_sha('a'),
        tokenizer_sha256: hex_sha('b'),
        weight_revision: "zen7-35b-a3b-r1".to_string(),
        ple_sha256: hex_sha('c'),
        ple_overlay_sha256: Some(hex_sha('d')),
        ple_overlay_rev: 2,
        mounted_bank_ids: vec!["bank-alpha".to_string()],
        adapter_sha256: Some(hex_sha('e')),
        switch_linear_sku: Some("zen7-coder".to_string()),
        adapter_rank: Some(32),
        tenant_scope: TenantScope::new(
            "org-hanzo",
            Some("proj-disagg".to_string()),
            vec!["ns.core".to_string()],
        ),
        loop_pass_count: 1,
        draft_checkpoint_id: "disagg-http-test".to_string(),
        rollback_epoch: 1,
    }
}

fn make_runtime(model_id: &str, contract: LocalEngineContract) -> Arc<dyn DisaggRuntime> {
    let engine = DisaggRuntimeEngine::new_hybrid_cpu(
        16,
        8,
        2,
        16,
        2,
        2,
        DType::BF16,
        PagedCacheType::Auto,
        contract,
    )
    .expect("build CPU DisaggRuntimeEngine");
    Arc::new(LocalDisaggRuntime::new(model_id, engine))
}

async fn spawn_disagg_app(ext: DisaggExtension) -> String {
    let app = disagg_router(ext);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn get_disagg_policy_exposes_thresholds_at_1_10_25_100_200_gbps_and_live_eval() {
    let base = spawn_disagg_app(DisaggExtension::default()).await;
    let client = reqwest::Client::builder().no_proxy().build().unwrap();

    let resp = client
        .get(format!(
            "{base}/v1/internal/disagg/policy?prompt_tokens=16384&nic_link_gbps=10&prefix_cache_hit_ratio=0.0"
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let body: DisaggPolicyResponse = resp.json().await.unwrap();
    assert_eq!(body.policy.local_prefix_hit_floor, 0.25);
    assert_eq!(body.policy.min_net_gain_ms, 250.0);
    assert_eq!(body.thresholds.len(), 5);
    let links: Vec<f64> = body.thresholds.iter().map(|t| t.nic_link_gbps).collect();
    assert_eq!(links, vec![1.0, 10.0, 25.0, 100.0, 200.0]);
    assert!(body.thresholds[0].break_even_prompt_tokens.is_none());
    assert!(body.thresholds[1].break_even_prompt_tokens.is_some());
    assert!(matches!(
        body.evaluation,
        Some(DisaggDecision::Disaggregate { .. })
    ));

    // Warm local prefix cache hit (>= 0.25) -> KeepLocal.
    let warm = client
        .get(format!(
            "{base}/v1/internal/disagg/policy?prompt_tokens=16384&nic_link_gbps=200&prefix_cache_hit_ratio=0.5"
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(warm.status(), StatusCode::OK);
    let warm_body: DisaggPolicyResponse = warm.json().await.unwrap();
    assert!(matches!(
        warm_body.evaluation,
        Some(DisaggDecision::KeepLocal(_))
    ));
}

#[tokio::test]
async fn prefill_and_decode_round_trip_binary_and_json_and_sse() {
    let binding = test_binding();
    let contract = LocalEngineContract::from_binding(&binding, vec![StateDType::BF16]);

    let prefill_base = spawn_disagg_app(DisaggExtension::with_runtime(make_runtime(
        "zen7-35b-a3b",
        contract.clone(),
    )))
    .await;
    let decode_base = spawn_disagg_app(DisaggExtension::with_runtime(make_runtime(
        "zen7-35b-a3b",
        contract,
    )))
    .await;
    let client = reqwest::Client::builder().no_proxy().build().unwrap();

    // 1. Binary prefill -> raw HZHS v1 octet-stream + verification headers.
    let prefill_resp = client
        .post(format!("{prefill_base}/v1/internal/disagg/prefill"))
        .header("accept", "application/octet-stream")
        .json(&json!({
            "model": "zen7-35b-a3b",
            "checkpoint_sha256": binding.checkpoint_sha256,
            "request_id": "req-bin-1",
            "prompt_tokens": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(prefill_resp.status(), StatusCode::OK);
    assert_eq!(
        prefill_resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok()),
        Some("application/octet-stream")
    );
    let hdr_sha = prefill_resp
        .headers()
        .get(HEADER_HZHS_SHA256)
        .and_then(|v| v.to_str().ok())
        .unwrap()
        .to_string();
    let hdr_tokens = prefill_resp
        .headers()
        .get(HEADER_PROMPT_TOKENS)
        .and_then(|v| v.to_str().ok())
        .unwrap()
        .to_string();
    let hdr_contract = prefill_resp
        .headers()
        .get(HEADER_CONTRACT_DIGEST)
        .and_then(|v| v.to_str().ok())
        .unwrap()
        .to_string();
    assert_eq!(hdr_sha.len(), 64);
    assert_eq!(hdr_tokens, "10");
    assert_eq!(hdr_contract.len(), 64);
    let wire_bytes = prefill_resp.bytes().await.unwrap();
    assert_eq!(&wire_bytes[0..4], b"HZHS");

    // 2. Binary decode -> non-streaming JSON completion with matching hydration receipt.
    let decode_resp = client
        .post(format!(
            "{decode_base}/v1/internal/disagg/decode?model=zen7-35b-a3b&request_id=req-bin-1&max_tokens=3"
        ))
        .header("content-type", "application/octet-stream")
        .body(wire_bytes.clone())
        .send()
        .await
        .unwrap();
    assert_eq!(decode_resp.status(), StatusCode::OK);
    let decoded: DisaggDecodeResponse = decode_resp.json().await.unwrap();
    assert_eq!(decoded.id, "req-bin-1");
    assert_eq!(decoded.usage.prompt_tokens, 10);
    assert_eq!(decoded.usage.completion_tokens, 3);
    assert_eq!(decoded.disagg.hydrated_prompt_tokens, 10);
    assert_eq!(decoded.disagg.accepted_token_cursor, 10);
    assert_eq!(decoded.disagg.hzhs_sha256, hdr_sha);
    assert_eq!(decoded.disagg.contract_digest, hdr_contract);
    assert_eq!(decoded.disagg.restored_kv_layers, 2);
    assert_eq!(decoded.disagg.restored_gdn_layers, 2);
    assert_eq!(decoded.disagg.restored_conv1d_layers, 2);
    assert!(decoded.choices[0].text.contains("tok@10"));

    // 3. Base64 JSON prefill -> SSE streaming decode.
    let prefill_json = client
        .post(format!("{prefill_base}/v1/internal/disagg/prefill"))
        .json(&json!({
            "model": "zen7-35b-a3b",
            "checkpoint_sha256": binding.checkpoint_sha256,
            "request_id": "req-sse-2",
            "messages": [{"role": "user", "content": "disaggregated prefill test"}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(prefill_json.status(), StatusCode::OK);
    let env: DisaggPrefillJsonResponse = prefill_json.json().await.unwrap();
    assert!(env.prompt_tokens > 0);
    assert_eq!(env.hzhs_sha256.len(), 64);

    let sse_resp = client
        .post(format!("{decode_base}/v1/internal/disagg/decode"))
        .json(&json!({
            "hzhs_base64": env.hzhs_base64,
            "model": "zen7-35b-a3b",
            "request_id": "req-sse-2",
            "max_tokens": 2,
            "stream": true,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let ct = sse_resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(ct.contains("text/event-stream"), "expected SSE, got {ct}");
    let sse_text = sse_resp.text().await.unwrap();
    assert!(sse_text.contains("text_completion"));
    assert!(sse_text.contains("[DONE]"));
}

#[tokio::test]
async fn decode_fails_closed_with_409_on_contract_mismatch_and_400_on_corrupt_or_oversized() {
    let binding = test_binding();
    let prefill_contract = LocalEngineContract::from_binding(&binding, vec![StateDType::BF16]);
    let prefill_base = spawn_disagg_app(DisaggExtension::with_runtime(make_runtime(
        "zen7-35b-a3b",
        prefill_contract.clone(),
    )))
    .await;

    // Decode node with DIFFERENT checkpoint_sha256 -> 409 Conflict.
    let mut mismatched_contract = prefill_contract.clone();
    mismatched_contract.checkpoint_sha256 = hex_sha('f');
    let mismatch_decode_base = spawn_disagg_app(DisaggExtension::with_runtime(make_runtime(
        "zen7-35b-a3b",
        mismatched_contract,
    )))
    .await;

    // Decode node with matching contract and small max_payload_bytes for anti-OOM test.
    let tight_decode_base = spawn_disagg_app(
        DisaggExtension::with_runtime(make_runtime("zen7-35b-a3b", prefill_contract))
            .with_max_payload_bytes(64),
    )
    .await;

    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let prefill_resp = client
        .post(format!("{prefill_base}/v1/internal/disagg/prefill"))
        .header("accept", "application/octet-stream")
        .json(&json!({
            "model": "zen7-35b-a3b",
            "checkpoint_sha256": binding.checkpoint_sha256,
            "request_id": "req-mismatch-1",
            "prompt_tokens": [1, 2, 3, 4, 5, 6, 7, 8],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(prefill_resp.status(), StatusCode::OK);
    let wire = prefill_resp.bytes().await.unwrap();

    // 1. Checkpoint mismatch -> 409 Conflict
    let conflict = client
        .post(format!("{mismatch_decode_base}/v1/internal/disagg/decode"))
        .header("content-type", "application/octet-stream")
        .body(wire.clone())
        .send()
        .await
        .unwrap();
    assert_eq!(conflict.status(), StatusCode::CONFLICT);
    let conflict_body: Value = conflict.json().await.unwrap();
    assert_eq!(conflict_body["error"]["code"], "disagg_contract_mismatch");

    // 2. Corrupted payload SHA-256 -> 400 Bad Request
    let mut bad = wire.to_vec();
    let last = bad.len() - 1;
    bad[last] ^= 0x55;
    let corrupt_resp = client
        .post(format!("{mismatch_decode_base}/v1/internal/disagg/decode"))
        .header("content-type", "application/octet-stream")
        .body(bad)
        .send()
        .await
        .unwrap();
    assert_eq!(corrupt_resp.status(), StatusCode::BAD_REQUEST);
    let corrupt_body: Value = corrupt_resp.json().await.unwrap();
    assert_eq!(corrupt_body["error"]["code"], "disagg_integrity_error");

    // 3. Oversized payload exceeding anti-OOM limit -> 400 Bad Request
    assert!(wire.len() > HZHS_HEADER_BYTES + 64);
    let oversized_resp = client
        .post(format!("{tight_decode_base}/v1/internal/disagg/decode"))
        .json(&json!({
            "hzhs_base64": base64::engine::general_purpose::STANDARD.encode(&wire),
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(oversized_resp.status(), StatusCode::BAD_REQUEST);
    let oversized_body: Value = oversized_resp.json().await.unwrap();
    assert_eq!(oversized_body["error"]["code"], "disagg_integrity_error");

    // 4. PLE digest mismatch -> 409 Conflict
    let mut wrong_ple = LocalEngineContract::from_binding(&binding, vec![StateDType::BF16]);
    wrong_ple.ple_sha256 = hex_sha('9');
    let ple_decode_base = spawn_disagg_app(DisaggExtension::with_runtime(make_runtime(
        "zen7-35b-a3b",
        wrong_ple,
    )))
    .await;
    let ple_conflict = client
        .post(format!("{ple_decode_base}/v1/internal/disagg/decode"))
        .header("content-type", "application/octet-stream")
        .body(wire.clone())
        .send()
        .await
        .unwrap();
    assert_eq!(ple_conflict.status(), StatusCode::CONFLICT);
    let ple_body: Value = ple_conflict.json().await.unwrap();
    assert_eq!(ple_body["error"]["code"], "disagg_contract_mismatch");

    // 5. Adapter digest mismatch -> 409 Conflict
    let mut wrong_adapter = LocalEngineContract::from_binding(&binding, vec![StateDType::BF16]);
    wrong_adapter.adapter_sha256 = Some(hex_sha('8'));
    let adapter_decode_base = spawn_disagg_app(DisaggExtension::with_runtime(make_runtime(
        "zen7-35b-a3b",
        wrong_adapter,
    )))
    .await;
    let adapter_conflict = client
        .post(format!("{adapter_decode_base}/v1/internal/disagg/decode"))
        .header("content-type", "application/octet-stream")
        .body(wire)
        .send()
        .await
        .unwrap();
    assert_eq!(adapter_conflict.status(), StatusCode::CONFLICT);
    let adapter_body: Value = adapter_conflict.json().await.unwrap();
    assert_eq!(adapter_body["error"]["code"], "disagg_contract_mismatch");
}

#[tokio::test]
async fn unconfigured_runtime_returns_503_and_wrong_model_returns_422() {
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let binding = test_binding();

    // No disagg runtime configured -> 503 Service Unavailable.
    let unconfigured = spawn_disagg_app(DisaggExtension::default()).await;
    let r503 = client
        .post(format!("{unconfigured}/v1/internal/disagg/prefill"))
        .json(&json!({
            "model": "zen7-35b-a3b",
            "checkpoint_sha256": binding.checkpoint_sha256,
            "request_id": "req-503",
            "prompt": "hello world",
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r503.status(), StatusCode::SERVICE_UNAVAILABLE);

    // Configured for zen7-35b-a3b, asked for unsupported model -> 422 Unprocessable Entity.
    let contract = LocalEngineContract::from_binding(&binding, vec![StateDType::BF16]);
    let configured = spawn_disagg_app(DisaggExtension::with_runtime(make_runtime(
        "zen7-35b-a3b",
        contract,
    )))
    .await;
    let r422 = client
        .post(format!("{configured}/v1/internal/disagg/prefill"))
        .json(&json!({
            "model": "other-dense-model",
            "checkpoint_sha256": binding.checkpoint_sha256,
            "request_id": "req-422",
            "prompt": "hello world",
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r422.status(), StatusCode::UNPROCESSABLE_ENTITY);
}
