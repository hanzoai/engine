//! Native ZAP listener for Hanzo Engine — direct in-process dispatch.
//!
//! Accepts ZAP-HTTP binary protocol frames (`[u32 BE len][ZAP\0 v1/v2 frame]`)
//! and dispatches inference requests directly into the in-process `axum::Router`
//! via `tower::ServiceExt::oneshot`, completely eliminating the legacy
//! loopback `127.0.0.1` HTTP hop.
//!
//! Flow: router/node --ZAP:{zap_port}--> zap_server --oneshot (in-process)--> axum Router

use axum::body::{to_bytes, Body};
use axum::http::{HeaderName, HeaderValue, Method, Request};
use axum::Router;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpListener;
use tower::ServiceExt;
use tracing::{error, info, warn};

const MAGIC: &[u8; 4] = b"ZAP\0";
const HEADER: usize = 16;
const VERSION_1: u16 = 1;
const VERSION_2: u16 = 2;
const FRAME_REQUEST: u16 = 0x01;
const FRAME_RESPONSE: u16 = 0x02;
const SLOTS: usize = 48;
const REQ_METHOD: usize = 0;
const REQ_TARGET: usize = 8;
const REQ_HEADERS: usize = 24;
const REQ_BODY: usize = 32;
const RESP_STATUS: usize = 0;
const RESP_REASON: usize = 8;
const RESP_PROTO: usize = 16;
const RESP_HEADERS: usize = 24;
const RESP_BODY: usize = 32;
const MAX_FRAME: u32 = 64 << 20;
const MAX_RESPONSE_BYTES: usize = 64 << 20;

#[derive(Debug)]
struct ZapRequest {
    method: String,
    target: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

/// Normalize shorthand ZAP RPC method targets into canonical `/v1/*` routes.
fn canonical_target(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.starts_with('/') {
        return trimmed.to_string();
    }
    match trimmed {
        "chat.completions" => "/v1/chat/completions".to_string(),
        "completions" => "/v1/completions".to_string(),
        "messages" => "/v1/messages".to_string(),
        "models" => "/v1/models".to_string(),
        "embeddings" => "/v1/embeddings".to_string(),
        "health" => "/health".to_string(),
        other => format!("/{other}"),
    }
}

/// Dispatch one decoded ZAP request directly into the in-process `axum::Router`
/// using `tower::ServiceExt::oneshot` (zero TCP loopback socket round-trip).
pub async fn dispatch_in_process(
    app: &Router,
    method: &str,
    target: &str,
    headers: &[(String, String)],
    body: Vec<u8>,
) -> (u16, Vec<(String, String)>, Vec<u8>) {
    let target = canonical_target(target);
    let parsed_method = match Method::from_bytes(method.trim().as_bytes()) {
        Ok(m) => m,
        Err(_) => {
            return (
                400,
                vec![("content-type".into(), "application/json".into())],
                format!(r#"{{"error":"invalid HTTP method: {method}"}}"#).into_bytes(),
            );
        }
    };

    let mut builder = Request::builder().method(parsed_method).uri(&target);
    let mut has_content_type = false;
    for (k, v) in headers {
        if k.eq_ignore_ascii_case("content-type") {
            has_content_type = true;
        }
        if let (Ok(name), Ok(val)) = (
            HeaderName::from_bytes(k.as_bytes()),
            HeaderValue::from_str(v),
        ) {
            builder = builder.header(name, val);
        }
    }
    if !body.is_empty() && !has_content_type {
        builder = builder.header("content-type", "application/json");
    }

    let req = match builder.body(Body::from(body)) {
        Ok(r) => r,
        Err(e) => {
            return (
                400,
                vec![("content-type".into(), "application/json".into())],
                format!(r#"{{"error":"invalid request: {e}"}}"#).into_bytes(),
            );
        }
    };

    let resp = match app.clone().oneshot(req).await {
        Ok(r) => r,
        Err(infallible) => match infallible {},
    };

    let status = resp.status().as_u16();
    let resp_headers: Vec<(String, String)> = resp
        .headers()
        .iter()
        .filter_map(|(k, v)| Some((k.as_str().to_string(), v.to_str().ok()?.to_string())))
        .collect();
    let resp_body = match to_bytes(resp.into_body(), MAX_RESPONSE_BYTES).await {
        Ok(b) => b.to_vec(),
        Err(e) => {
            warn!("ZAP in-process response body read error: {e}");
            return (
                502,
                vec![("content-type".into(), "application/json".into())],
                format!(r#"{{"error":"response body error: {e}"}}"#).into_bytes(),
            );
        }
    };

    (status, resp_headers, resp_body)
}

/// Bind `listen_addr` and serve native ZAP requests directly against `app` in-process.
pub async fn start_zap_server(listen_addr: &str, app: Router) -> anyhow::Result<()> {
    let listener = TcpListener::bind(listen_addr).await?;
    info!(
        "Engine native ZAP server listening on {} (direct in-process dispatch)",
        listener.local_addr()?
    );
    serve_zap_listener(listener, app).await
}

/// Serve native ZAP connections on an already-bound listener against `app` in-process.
pub async fn serve_zap_listener(listener: TcpListener, app: Router) -> anyhow::Result<()> {
    loop {
        let (stream, peer) = match listener.accept().await {
            Ok(pair) => pair,
            Err(e) => {
                error!("ZAP accept error: {e}");
                continue;
            }
        };
        let _ = stream.set_nodelay(true);
        let app = app.clone();
        tokio::spawn(async move {
            if let Err(e) = handle_connection(stream, app).await {
                warn!("ZAP connection {peer} closed: {e}");
            }
        });
    }
}

async fn handle_connection<S: AsyncRead + AsyncWrite + Unpin>(
    mut stream: S,
    app: Router,
) -> Result<(), String> {
    while let Some(frame) = read_frame(&mut stream).await? {
        let req = decode_request(&frame)?;
        let (status, headers, body) =
            dispatch_in_process(&app, &req.method, &req.target, &req.headers, req.body).await;
        let resp_frame = encode_response(status, &headers, &body);
        write_frame(&mut stream, &resp_frame).await?;
    }
    Ok(())
}

async fn read_frame<R: AsyncRead + Unpin>(conn: &mut R) -> Result<Option<Vec<u8>>, String> {
    let mut prefix = [0u8; 4];
    match conn.read_exact(&mut prefix).await {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(format!("read frame length: {e}")),
    }
    let n = u32::from_be_bytes(prefix);
    if n < HEADER as u32 || n > MAX_FRAME {
        return Err(format!("invalid ZAP frame length {n}"));
    }
    let mut buf = vec![0u8; n as usize];
    conn.read_exact(&mut buf)
        .await
        .map_err(|e| format!("read frame body: {e}"))?;
    Ok(Some(buf))
}

async fn write_frame<W: AsyncWrite + Unpin>(conn: &mut W, frame: &[u8]) -> Result<(), String> {
    conn.write_all(&(frame.len() as u32).to_be_bytes())
        .await
        .map_err(|e| format!("write frame length: {e}"))?;
    conn.write_all(frame)
        .await
        .map_err(|e| format!("write frame body: {e}"))?;
    conn.flush()
        .await
        .map_err(|e| format!("flush frame: {e}"))?;
    Ok(())
}

fn read_var(f: &[u8], size: usize, slot: usize) -> Result<&[u8], String> {
    if slot + 8 > size {
        return Err("slot past frame".into());
    }
    let rel = u32::from_le_bytes(f[slot..slot + 4].try_into().unwrap()) as usize;
    if rel == 0 {
        return Ok(&[]);
    }
    let len = u32::from_le_bytes(f[slot + 4..slot + 8].try_into().unwrap()) as usize;
    let start = slot.checked_add(rel).ok_or("slot offset overflow")?;
    let end = start.checked_add(len).ok_or("slot length overflow")?;
    if start < HEADER || end > size {
        return Err("field runs past frame".into());
    }
    Ok(&f[start..end])
}

fn decode_headers(raw: &[u8]) -> Result<Vec<(String, String)>, String> {
    if raw.is_empty() {
        return Ok(Vec::new());
    }
    if raw.len() < 4 {
        return Err("truncated header count".into());
    }
    let count = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
    let mut off = 4usize;
    let mut out = Vec::with_capacity(count.min(128));
    for _ in 0..count {
        if off + 4 > raw.len() {
            return Err("truncated header key len".into());
        }
        let klen = u32::from_le_bytes(raw[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        if off + klen + 4 > raw.len() {
            return Err("truncated header key".into());
        }
        let key = String::from_utf8_lossy(&raw[off..off + klen]).into_owned();
        off += klen;
        let vlen = u32::from_le_bytes(raw[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        if off + vlen > raw.len() {
            return Err("truncated header value".into());
        }
        let val = String::from_utf8_lossy(&raw[off..off + vlen]).into_owned();
        off += vlen;
        out.push((key, val));
    }
    Ok(out)
}

fn decode_request(f: &[u8]) -> Result<ZapRequest, String> {
    if f.len() < HEADER || &f[0..4] != MAGIC {
        return Err("not a ZAP frame".into());
    }
    let version = u16::from_le_bytes([f[4], f[5]]);
    if version != VERSION_1 && version != VERSION_2 {
        return Err(format!("unsupported ZAP version {version}"));
    }
    let ftype = u16::from_le_bytes([f[6], f[7]]) >> 8;
    if ftype != FRAME_REQUEST {
        return Err(format!("expected ZAP request frame, got {ftype:#04x}"));
    }
    let root = u32::from_le_bytes(f[8..12].try_into().unwrap()) as usize;
    let size = u32::from_le_bytes(f[12..16].try_into().unwrap()) as usize;
    if size < HEADER || size > f.len() || root < HEADER || root + SLOTS > size {
        return Err("malformed ZAP request geometry".into());
    }
    let method = String::from_utf8_lossy(read_var(f, size, root + REQ_METHOD)?).into_owned();
    let target = String::from_utf8_lossy(read_var(f, size, root + REQ_TARGET)?).into_owned();
    let headers = decode_headers(read_var(f, size, root + REQ_HEADERS)?)?;
    let body = read_var(f, size, root + REQ_BODY)?.to_vec();
    Ok(ZapRequest {
        method,
        target,
        headers,
        body,
    })
}

fn put_var(f: &mut Vec<u8>, slot: usize, data: &[u8]) {
    if data.is_empty() {
        return;
    }
    let start = f.len();
    f.extend_from_slice(data);
    let rel = (start - slot) as u32;
    let len = data.len() as u32;
    f[slot..slot + 4].copy_from_slice(&rel.to_le_bytes());
    f[slot + 4..slot + 8].copy_from_slice(&len.to_le_bytes());
}

fn encode_response(status: u16, headers: &[(String, String)], body: &[u8]) -> Vec<u8> {
    let mut f = Vec::with_capacity(HEADER + SLOTS + body.len() + 64);
    f.extend_from_slice(MAGIC);
    f.extend_from_slice(&VERSION_2.to_le_bytes());
    f.extend_from_slice(&(FRAME_RESPONSE << 8).to_le_bytes());
    f.extend_from_slice(&(HEADER as u32).to_le_bytes());
    f.extend_from_slice(&0u32.to_le_bytes());

    let obj = f.len();
    f.resize(obj + SLOTS, 0);
    f[obj + RESP_STATUS..obj + RESP_STATUS + 2].copy_from_slice(&status.to_le_bytes());

    let reason = axum::http::StatusCode::from_u16(status)
        .ok()
        .and_then(|s| s.canonical_reason())
        .unwrap_or("OK");
    put_var(&mut f, obj + RESP_REASON, reason.as_bytes());
    put_var(&mut f, obj + RESP_PROTO, b"HTTP/1.1");

    if !headers.is_empty() {
        let start = f.len();
        f.extend_from_slice(&(headers.len() as u32).to_le_bytes());
        for (k, v) in headers {
            f.extend_from_slice(&(k.len() as u32).to_le_bytes());
            f.extend_from_slice(k.as_bytes());
            f.extend_from_slice(&(v.len() as u32).to_le_bytes());
            f.extend_from_slice(v.as_bytes());
        }
        let rel = (start - (obj + RESP_HEADERS)) as u32;
        let len = (f.len() - start) as u32;
        f[obj + RESP_HEADERS..obj + RESP_HEADERS + 4].copy_from_slice(&rel.to_le_bytes());
        f[obj + RESP_HEADERS + 4..obj + RESP_HEADERS + 8].copy_from_slice(&len.to_le_bytes());
    }

    put_var(&mut f, obj + RESP_BODY, body);
    let size = f.len() as u32;
    f[12..16].copy_from_slice(&size.to_le_bytes());
    f
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderMap;
    use axum::routing::{get, post};
    use axum::Json;
    use serde_json::{json, Value};

    fn encode_test_request(
        method: &str,
        target: &str,
        headers: &[(&str, &str)],
        body: &[u8],
    ) -> Vec<u8> {
        let mut f = Vec::new();
        f.extend_from_slice(MAGIC);
        f.extend_from_slice(&VERSION_2.to_le_bytes());
        f.extend_from_slice(&(FRAME_REQUEST << 8).to_le_bytes());
        f.extend_from_slice(&(HEADER as u32).to_le_bytes());
        f.extend_from_slice(&0u32.to_le_bytes());
        let obj = f.len();
        f.resize(obj + SLOTS, 0);
        put_var(&mut f, obj + REQ_METHOD, method.as_bytes());
        put_var(&mut f, obj + REQ_TARGET, target.as_bytes());
        put_var(&mut f, obj + 16, b"HTTP/1.1");
        if !headers.is_empty() {
            let start = f.len();
            f.extend_from_slice(&(headers.len() as u32).to_le_bytes());
            for (k, v) in headers {
                f.extend_from_slice(&(k.len() as u32).to_le_bytes());
                f.extend_from_slice(k.as_bytes());
                f.extend_from_slice(&(v.len() as u32).to_le_bytes());
                f.extend_from_slice(v.as_bytes());
            }
            let rel = (start - (obj + REQ_HEADERS)) as u32;
            let len = (f.len() - start) as u32;
            f[obj + REQ_HEADERS..obj + REQ_HEADERS + 4].copy_from_slice(&rel.to_le_bytes());
            f[obj + REQ_HEADERS + 4..obj + REQ_HEADERS + 8].copy_from_slice(&len.to_le_bytes());
        }
        put_var(&mut f, obj + REQ_BODY, body);
        let size = f.len() as u32;
        f[12..16].copy_from_slice(&size.to_le_bytes());
        f
    }

    fn decode_test_response(f: &[u8]) -> (u16, Vec<(String, String)>, Vec<u8>) {
        assert_eq!(&f[0..4], MAGIC);
        let root = u32::from_le_bytes(f[8..12].try_into().unwrap()) as usize;
        let size = u32::from_le_bytes(f[12..16].try_into().unwrap()) as usize;
        let status = u16::from_le_bytes([f[root], f[root + 1]]);
        let hdrs = decode_headers(read_var(f, size, root + RESP_HEADERS).unwrap()).unwrap();
        let body = read_var(f, size, root + RESP_BODY).unwrap().to_vec();
        (status, hdrs, body)
    }

    #[tokio::test]
    async fn zap_server_dispatches_directly_in_process_without_http_loopback() {
        let app = Router::new()
            .route(
                "/v1/models",
                get(|| async { Json(json!({ "object": "list", "data": [{ "id": "zen7" }] })) }),
            )
            .route(
                "/v1/chat/completions",
                post(|headers: HeaderMap, Json(body): Json<Value>| async move {
                    let auth = headers
                        .get("authorization")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("")
                        .to_string();
                    Json(json!({
                        "model": body["model"],
                        "auth_seen": auth,
                        "in_process": true
                    }))
                }),
            );

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = serve_zap_listener(listener, app).await;
        });

        let mut client = tokio::net::TcpStream::connect(addr).await.unwrap();

        // 1. Shorthand "models" -> GET /v1/models in-process
        let req1 = encode_test_request("GET", "models", &[], b"");
        write_frame(&mut client, &req1).await.unwrap();
        let resp1 = read_frame(&mut client).await.unwrap().unwrap();
        let (st1, _h1, b1) = decode_test_response(&resp1);
        assert_eq!(st1, 200);
        let j1: Value = serde_json::from_slice(&b1).unwrap();
        assert_eq!(j1["data"][0]["id"], "zen7");

        // 2. Full path POST /v1/chat/completions with Authorization header
        let req2 = encode_test_request(
            "POST",
            "/v1/chat/completions",
            &[("Authorization", "Bearer sk-zap")],
            br#"{"model":"zen7-35b"}"#,
        );
        write_frame(&mut client, &req2).await.unwrap();
        let resp2 = read_frame(&mut client).await.unwrap().unwrap();
        let (st2, _h2, b2) = decode_test_response(&resp2);
        assert_eq!(st2, 200);
        let j2: Value = serde_json::from_slice(&b2).unwrap();
        assert_eq!(j2["model"], "zen7-35b");
        assert_eq!(j2["auth_seen"], "Bearer sk-zap");
        assert_eq!(j2["in_process"], true);

        // 3. Unknown route returns 404 directly from axum Router
        let req3 = encode_test_request("GET", "/v1/does-not-exist", &[], b"");
        write_frame(&mut client, &req3).await.unwrap();
        let resp3 = read_frame(&mut client).await.unwrap().unwrap();
        let (st3, _, _) = decode_test_response(&resp3);
        assert_eq!(st3, 404);

        handle.abort();
    }
}
