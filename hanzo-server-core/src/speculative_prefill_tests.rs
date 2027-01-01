//! Pure-Rust HTTP (`tower::ServiceExt::oneshot`) tests and 50-turn full-duplex voice
//! speculative KV-prefill SOTA benchmark for `/v1/chat/prefill` and `PrefillTelemetryLayer`.

use std::sync::Arc;
use std::time::Instant;

use axum::{body::Body, http::{self, HeaderMap, Request as HttpRequest, StatusCode}, routing::post, Extension, Router};
use hanzo_engine::{Function, Tool, ToolType};
use http_body_util::BodyExt;
use serde_json::{json, Map, Value};
use tokio::sync::Notify;
use tower::ServiceExt;

use super::*;
use crate::openai::MessageContent;
use crate::route_registry::CHAT_COMPLETIONS_ROUTE;

fn make_12_tools() -> Vec<Tool> {
    [
        ("web_search", "Search live web results and return structured snippets", "query"),
        ("calendar_create", "Create a calendar event with attendees and time", "title"),
        ("calendar_list", "List upcoming calendar events in a date window", "date_range"),
        ("email_send", "Draft and transmit an outbound email message", "recipient"),
        ("email_search", "Search indexed mailbox threads by sender or topic", "filter"),
        ("slack_post", "Post a concise status update into a workspace channel", "channel"),
        ("files_read", "Read UTF-8 file contents from authorized workspace paths", "path"),
        ("files_write", "Write verified edits into a workspace file safely", "path"),
        ("git_status", "Inspect repository branch status and staged changes", "repo"),
        ("terminal_run", "Execute an approved non-destructive shell command", "command"),
        ("browser_open", "Navigate local browser tab to a documentation URL", "url"),
        ("memory_recall", "Query grounded session and workspace memory entries", "topic"),
    ]
    .into_iter()
    .map(|(name, desc, arg)| {
        let mut params = Map::new();
        params.insert("type".into(), json!("object"));
        params.insert("properties".into(), json!({ arg: { "type": "string", "description": format!("Primary {arg} parameter for {name}") } }));
        params.insert("required".into(), json!([arg]));
        Tool {
            tp: ToolType::Function,
            function: Function { name: name.into(), description: Some(desc.into()), parameters: Some(params), strict: Some(true) },
        }
    })
    .collect()
}

fn build_exact_1394_token_prefix() -> (String, Vec<Tool>) {
    let tools = make_12_tools();
    let mut sys = String::from(
        "You are Hanzo Zen 7 full-duplex voice assistant running locally for Hanzo AI in San Francisco. \
         Respond crisply for spoken TTS delivery, respect tool schemas strictly, never fabricate citations.",
    );
    let probe = |s: &str| {
        let req = SpeculativePrefillRequest {
            model: "zen7-35b-a3b".into(),
            messages: Either::Left(vec![
                Message { content: Some(MessageContent::from_text(s.to_owned())), role: "system".into(), name: None, tool_calls: None, tool_call_id: None, reasoning_content: None },
                Message { content: Some(MessageContent::from_text(String::new())), role: "user".into(), name: None, tool_calls: None, tool_call_id: None, reasoning_content: None },
            ]),
            tools: Some(tools.clone()), session_id: None, interim_seq: None,
            enable_thinking: Some(false), preserve_thinking: None, cache_salt: None,
        };
        format_and_tokenize_prompt(&req, false).1.len()
    };
    let mut idx = 0usize;
    while probe(&sys) < 1394 { sys.push_str(&format!(" rule{idx}")); idx += 1; }
    assert_eq!(probe(&sys), 1394, "system + 12-tool prefix must tokenize to exact 1,394 tokens");
    (sys, tools)
}

fn chat_body(sys: &str, tools: &[Tool], user_text: &str, interim_seq: Option<u64>) -> String {
    let mut obj = json!({
        "model": "zen7-35b-a3b",
        "messages": [{ "role": "system", "content": sys }, { "role": "user", "content": user_text }],
        "tools": tools, "temperature": 0.2, "max_tokens": 128, "stream": true
    });
    if let Some(seq) = interim_seq { obj["interim_seq"] = json!(seq); }
    obj.to_string()
}

fn build_test_app(coord: Arc<SpeculativePrefillCoordinator>) -> Router {
    speculative_prefill_router(Arc::clone(&coord))
        .route(
            CHAT_COMPLETIONS_ROUTE.path,
            post(|| async { (StatusCode::OK, Json(json!({ "object": "chat.completion", "ok": true }))) })
                .layer(PrefillTelemetryLayer),
        )
        .layer(Extension(SpeculativePrefillExtension::new(coord)))
}

async fn send_http(app: Router, method: &str, uri: &str, sid: Option<&str>, body: Option<String>) -> (StatusCode, HeaderMap, String) {
    let mut b = HttpRequest::builder().method(method).uri(uri);
    if let Some(s) = sid { b = b.header(HEADER_VOICE_SESSION_ID, s); }
    let req = match body {
        Some(raw) => b.header(http::header::CONTENT_TYPE, "application/json").body(Body::from(raw)).unwrap(),
        None => b.body(Body::empty()).unwrap(),
    };
    let resp = app.oneshot(req).await.unwrap();
    let (status, headers) = (resp.status(), resp.headers().clone());
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, String::from_utf8(bytes.to_vec()).unwrap())
}

fn hdr<'a>(h: &'a HeaderMap, k: &str) -> &'a str { h.get(k).unwrap_or_else(|| panic!("missing `{k}`")).to_str().unwrap() }

fn pct(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() { 0.0 } else { sorted[((((sorted.len() - 1) as f64) * p).round() as usize).min(sorted.len() - 1)] }
}

#[tokio::test]
async fn speculative_prefill_validation_concurrent_superseding_and_lru() {
    let (entered, hold) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
    let (eh, hh) = (Arc::clone(&entered), Arc::clone(&hold));
    let coord = Arc::new(SpeculativePrefillCoordinator::with_capacity(3).with_warm_hook(Arc::new(move |ev| {
        let (e, h) = (Arc::clone(&eh), Arc::clone(&hh));
        Box::pin(async move { if ev.session_id == "race-sess" && ev.interim_seq == 1 { e.notify_one(); h.notified().await; } })
    })));
    let app = build_test_app(Arc::clone(&coord));

    let minimal = json!({ "model": "zen7", "messages": [{ "role": "user", "content": "hi" }] }).to_string();
    assert_eq!(send_http(app.clone(), "POST", "/v1/chat/prefill", None, Some(minimal.clone())).await.0, StatusCode::BAD_REQUEST);
    assert_eq!(send_http(app.clone(), "POST", "/v1/chat/prefill", Some("bad id"), Some(minimal)).await.0, StatusCode::BAD_REQUEST);

    // Deterministic event-driven concurrent in-flight superseding (zero sleeps).
    let r1 = json!({ "model": "zen7", "interim_seq": 1, "messages": [{ "role": "user", "content": "check my cal" }] }).to_string();
    let r2 = json!({ "model": "zen7", "interim_seq": 2, "messages": [{ "role": "user", "content": "check my calendar for today" }] }).to_string();
    let app1 = app.clone();
    let t1 = tokio::spawn(async move { send_http(app1, "POST", "/v1/chat/prefill", Some("race-sess"), Some(r1)).await });
    entered.notified().await;
    let (st2, hdr2, raw2) = send_http(app.clone(), "POST", "/v1/chat/prefill", Some("race-sess"), Some(r2)).await;
    let (st1, hdr1, raw1) = t1.await.unwrap();
    assert_eq!((st1, hdr(&hdr1, HEADER_DECODE_STEPS)), (StatusCode::CONFLICT, "0"));
    let rej1: SpeculativePrefillRejected = serde_json::from_str(&raw1).unwrap();
    assert!(rej1.superseded && rej1.status == "superseded" && rej1.decode_steps == 0);
    assert_eq!((st2, hdr(&hdr2, HEADER_DECODE_STEPS)), (StatusCode::OK, "0"));
    let ok2: SpeculativePrefillResponse = serde_json::from_str(&raw2).unwrap();
    assert!(ok2.superseded_previous && ok2.decode_steps == 0 && ok2.interim_seq == 2);
    assert_eq!(coord.stats().superseded_in_flight, 1);

    // Bounded LRU eviction (cap = 3) + volatile zeroization.
    let lru_body = |seq| json!({ "model": "zen7", "interim_seq": seq, "messages": [{ "role": "user", "content": "a b c d e f g h i j k l m n o p q r" }] }).to_string();
    for s in ["s1", "s2", "race-sess", "s3"] {
        assert_eq!(send_http(app.clone(), "POST", "/v1/chat/prefill", Some(s), Some(lru_body(if s == "race-sess" { 3 } else { 1 }))).await.0, StatusCode::OK);
    }
    assert_eq!((coord.stats().active_sessions, coord.stats().evicted_sessions), (3, 1));
    let (_, _, del_s1) = send_http(app.clone(), "DELETE", "/v1/chat/prefill/s1", None, None).await;
    assert!(!serde_json::from_str::<DeletePrefillSessionResponse>(&del_s1).unwrap().zeroized);

    // Non-voice /v1/chat/completions emits zero speculative headers; cold voice session emits false.
    let (st_plain, hdr_plain, _) = send_http(app.clone(), "POST", "/v1/chat/completions", None, Some(lru_body(1))).await;
    assert_eq!(st_plain, StatusCode::OK);
    assert!(hdr_plain.get(HEADER_SPECULATIVE_HIT).is_none());
    let (st_cold, hdr_cold, _) = send_http(app, "POST", "/v1/chat/completions", Some("never-warmed"), Some(lru_body(1))).await;
    assert_eq!((st_cold, hdr(&hdr_cold, HEADER_SPECULATIVE_HIT), hdr(&hdr_cold, HEADER_KV_HIT_RATIO)), (StatusCode::OK, "false", "0.0000"));
}

#[tokio::test]
async fn speculative_prefill_50_turn_sota_benchmark() {
    let (sys, tools) = build_exact_1394_token_prefix();
    let coord = Arc::new(SpeculativePrefillCoordinator::default());
    let app = build_test_app(Arc::clone(&coord));
    let sid = "voice-zen7-live-0";
    let topics = ["calendar review", "deploy checklist", "latency audit", "shader kernel", "benchmark suite",
        "release notes", "prefix cache", "memory bank", "speech pipeline", "router metrics"];
    let (mut total_reqs, mut interim_ok, mut stale_sent, mut stale_rej) = (0usize, 0usize, 0usize, 0usize);
    let (mut ratios, mut deltas, mut colds, mut lat_ms) = (Vec::with_capacity(50), Vec::with_capacity(50), Vec::with_capacity(50), Vec::with_capacity(280));

    for turn in 0..50usize {
        let topic = topics[turn % topics.len()];
        let pad = if turn % 3 == 0 { "with full metrics" } else { "for team review" };
        let interims = [
            format!("Please check turn {turn} on the {topic}"),
            format!("Please check turn {turn} on the {topic} and summarize recent status updates across nodes"),
            format!("Please check turn {turn} on the {topic} and summarize recent status updates across nodes then draft a clear brief"),
            format!("Please check turn {turn} on the {topic} and summarize recent status updates across nodes then draft a clear brief {pad} before noon"),
        ];
        for (i, text) in interims.iter().enumerate() {
            let body = chat_body(&sys, &tools, text, Some((i + 1) as u64));
            let t0 = Instant::now();
            let (st, h, raw) = send_http(app.clone(), "POST", "/v1/chat/prefill", Some(sid), Some(body)).await;
            lat_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            total_reqs += 1;
            assert_eq!((st, hdr(&h, HEADER_DECODE_STEPS)), (StatusCode::OK, "0"));
            let res: SpeculativePrefillResponse = serde_json::from_str(&raw).unwrap();
            assert_eq!((res.object.as_str(), res.decode_steps, res.superseded_previous), ("chat.prefill", 0, i > 0));
            interim_ok += 1;
        }
        if turn % 2 == 1 {
            stale_sent += 1;
            let body = chat_body(&sys, &tools, &interims[1], Some(2));
            let t0 = Instant::now();
            let (st, h, raw) = send_http(app.clone(), "POST", "/v1/chat/prefill", Some(sid), Some(body)).await;
            lat_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            total_reqs += 1;
            assert_eq!((st, hdr(&h, HEADER_DECODE_STEPS)), (StatusCode::CONFLICT, "0"));
            let rej: SpeculativePrefillRejected = serde_json::from_str(&raw).unwrap();
            assert!(rej.superseded && rej.status == "stale_rejected" && rej.decode_steps == 0);
            stale_rej += 1;
        }
        let commit_body = chat_body(&sys, &tools, &format!("{} today.", interims[3]), None);
        let t0 = Instant::now();
        let (st, h, _) = send_http(app.clone(), "POST", "/v1/chat/completions", Some(sid), Some(commit_body)).await;
        lat_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        total_reqs += 1;
        assert_eq!((st, hdr(&h, HEADER_SPECULATIVE_HIT)), (StatusCode::OK, "true"));
        let (ratio, cached, delta): (f64, usize, usize) = (
            hdr(&h, HEADER_KV_HIT_RATIO).parse().unwrap(),
            hdr(&h, HEADER_CACHED_TOKENS).parse().unwrap(),
            hdr(&h, HEADER_DELTA_TOKENS).parse().unwrap(),
        );
        ratios.push(ratio); deltas.push(delta as f64); colds.push((cached + delta) as f64);
    }

    // 10 deterministic concurrent in-flight superseding proofs (zero sleeps).
    let (entered, hold) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
    let (eh, hh) = (Arc::clone(&entered), Arc::clone(&hold));
    let race_coord = Arc::new(SpeculativePrefillCoordinator::default().with_warm_hook(Arc::new(move |ev| {
        let (e, h) = (Arc::clone(&eh), Arc::clone(&hh));
        Box::pin(async move { if ev.interim_seq % 2 == 1 { e.notify_one(); h.notified().await; } })
    })));
    let race_app = build_test_app(Arc::clone(&race_coord));
    let mut race_superseded = 0usize;
    for r in 0..10u64 {
        let (b1, b2) = (chat_body(&sys, &tools, "concurrent partial one", Some(r * 2 + 1)), chat_body(&sys, &tools, "concurrent partial one two three", Some(r * 2 + 2)));
        let ra = race_app.clone();
        let j1 = tokio::spawn(async move { send_http(ra, "POST", "/v1/chat/prefill", Some("race-bench"), Some(b1)).await });
        entered.notified().await;
        let (st2, _, raw2) = send_http(race_app.clone(), "POST", "/v1/chat/prefill", Some("race-bench"), Some(b2)).await;
        assert_eq!((j1.await.unwrap().0, st2), (StatusCode::CONFLICT, StatusCode::OK));
        assert!(serde_json::from_str::<SpeculativePrefillResponse>(&raw2).unwrap().superseded_previous);
        total_reqs += 2; race_superseded += 1;
    }

    // Session DELETE volatile zeroization proof (`delete1_zeroized = true`, `delete2_zeroized = false`).
    let (st_d1, _, raw_d1) = send_http(app.clone(), "DELETE", &format!("/v1/chat/prefill/{sid}"), None, None).await;
    let (st_d2, _, raw_d2) = send_http(app, "DELETE", &format!("/v1/chat/prefill/{sid}"), None, None).await;
    total_reqs += 2;
    assert_eq!((st_d1, st_d2), (StatusCode::OK, StatusCode::OK));
    let del1: DeletePrefillSessionResponse = serde_json::from_str(&raw_d1).unwrap();
    let del2: DeletePrefillSessionResponse = serde_json::from_str(&raw_d2).unwrap();
    assert!(del1.zeroized && !del2.zeroized);

    let mean_ratio = ratios.iter().sum::<f64>() / ratios.len() as f64;
    ratios.sort_by(|a, b| a.total_cmp(b));
    let p95_ratio = pct(&ratios, 0.05);
    let mean_delta = deltas.iter().sum::<f64>() / deltas.len() as f64;
    deltas.sort_by(|a, b| a.total_cmp(b));
    let (p95_delta, mean_cold) = (pct(&deltas, 0.95), colds.iter().sum::<f64>() / colds.len() as f64);
    lat_ms.sort_by(|a, b| a.total_cmp(b));
    let (p50_ms, p95_ms) = (pct(&lat_ms, 0.50), pct(&lat_ms, 0.95));
    let (tot_rej, tot_stale) = (stale_rej + race_superseded, stale_sent + 10);

    println!("\n=== Wave 13B: Zero-Decode Speculative KV-Prefill 50-Turn SOTA Benchmark ===");
    println!("+----------------------------------------------+---------------------------------------------------+");
    println!("| {:<44} | {:<49} |", "Metric", "Measured Result");
    println!("+----------------------------------------------+---------------------------------------------------+");
    println!("| {:<44} | {:<49} |", "Total HTTP Requests (oneshot)", format!("{total_reqs} (200 interims, 50 commits, 35 stale/race, 2 del)"));
    println!("| {:<44} | {:<49} |", "Stale/Out-of-Order & Concurrent Superseded", format!("{tot_rej}/{tot_stale} (100.0% — {stale_rej} stale + {race_superseded} in-flight)"));
    println!("| {:<44} | {:<49} |", "Final-Commit KV Hit Ratio (Mean / P95-floor)", format!("{:.2}% / {:.2}% (target >= 98.5%)", mean_ratio * 100.0, p95_ratio * 100.0));
    println!("| {:<44} | {:<49} |", "Commit Delta Tokens (Mean / P95 vs Cold)", format!("{mean_delta:.1} / {p95_delta:.0} tok vs {mean_cold:.0} cold (<= 20)"));
    println!("| {:<44} | {:<49} |", "Decode Steps Saved (Zero-Decode Prefill)", format!("100.0% (0 vs {interim_ok} wasted under max_tokens=1)"));
    println!("| {:<44} | {:<49} |", "HTTP Handler Overhead (P50 / P95)", format!("{p50_ms:.3} ms / {p95_ms:.3} ms (target < 1.0 ms)"));
    println!("| {:<44} | {:<49} |", "DELETE Session Volatile Zeroization", format!("delete1_zeroized={} delete2_zeroized={}", del1.zeroized, del2.zeroized));
    println!("+----------------------------------------------+---------------------------------------------------+");

    assert_eq!((interim_ok, tot_rej, coord.stats().decode_steps_executed + race_coord.stats().decode_steps_executed), (200, tot_stale, 0));
    assert!(mean_ratio >= 0.985 && p95_ratio >= 0.985, "mean={mean_ratio:.4} p95_floor={p95_ratio:.4}");
    assert!(mean_delta <= 20.0 && p95_delta <= 20.0, "mean_delta={mean_delta:.1} p95_delta={p95_delta:.1}");
    assert!(p50_ms < 1.0 && p95_ms < 1.0, "p50_ms={p50_ms:.3} p95_ms={p95_ms:.3}");
}
