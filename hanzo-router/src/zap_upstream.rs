//! Live native ZAP-HTTP upstream client for `hanzo-router` proxy replicas.
//!
//! Supports `zap://` / `zap+tcp://` (local/internal mesh TCP), `zap+pq://` /
//! `zaps://` / `zap+tls://` (TLS 1.3 via `rustls` + `webpki-roots`, ALPN `zap/2`),
//! and (on Unix) `zap+unix://` / `unix://` replica URLs.

use std::sync::{Arc, OnceLock};
use std::time::Duration;

use axum::body::Bytes;
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpStream;

const MAGIC: &[u8; 4] = b"ZAP\0";
const HEADER: usize = 16;
const VERSION_1: u16 = 1;
const VERSION_2: u16 = 2;
const FRAME_REQUEST: u16 = 0x01;
const FRAME_RESPONSE: u16 = 0x02;
const SLOTS: usize = 48;
const REQ_METHOD: usize = 0;
const REQ_TARGET: usize = 8;
const REQ_PROTO: usize = 16;
const REQ_HEADERS: usize = 24;
const REQ_BODY: usize = 32;
const RESP_STATUS: usize = 0;
const RESP_HEADERS: usize = 24;
const RESP_BODY: usize = 32;
const MAX_FRAME: u32 = 64 << 20;
const DEFAULT_ZAP_PORT: u16 = 9999;
const DEFAULT_ZAP_TLS_PORT: u16 = 9651;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ZapTarget {
    Tcp { host: String, port: u16 },
    Tls { host: String, port: u16, sni: String },
    #[cfg(unix)]
    Unix(std::path::PathBuf),
}

pub(crate) struct ZapUpstreamResponse {
    pub status: StatusCode,
    pub headers: HeaderMap,
    pub body: Bytes,
}

/// True when `url` is a ZAP replica URL (`zap://`, `zap+pq://`, `zaps://`,
/// `zap+tls://`, `zap+tcp://`, or `zap+unix://`).
pub(crate) fn is_zap_url(url: &str) -> bool {
    let lower = url.trim().to_ascii_lowercase();
    lower.starts_with("zap://")
        || lower.starts_with("zap+pq://")
        || lower.starts_with("zaps://")
        || lower.starts_with("zap+tls://")
        || lower.starts_with("zap+tcp://")
        || lower.starts_with("zap+unix://")
}

fn parse_host_port(authority: &str, default_port: u16) -> Result<(String, u16), String> {
    let authority = authority.split('/').next().unwrap_or(authority).trim();
    if authority.is_empty() {
        return Err("ZAP replica URL missing host".into());
    }
    if let Some(rest) = authority.strip_prefix('[') {
        let (host, after) = rest
            .split_once(']')
            .ok_or_else(|| format!("malformed IPv6 host in `{authority}`"))?;
        let port = if let Some(p) = after.strip_prefix(':') {
            p.parse::<u16>()
                .map_err(|_| format!("invalid port `{p}` in ZAP replica URL"))?
        } else if after.is_empty() {
            default_port
        } else {
            return Err(format!("unexpected authority suffix `{after}`"));
        };
        if host.is_empty() {
            return Err("empty IPv6 host in ZAP replica URL".into());
        }
        return Ok((host.to_string(), port));
    }
    if let Some((host, port_str)) = authority.rsplit_once(':') {
        if !host.contains(':') {
            let port = port_str
                .parse::<u16>()
                .map_err(|_| format!("invalid port `{port_str}` in ZAP replica URL"))?;
            if host.is_empty() {
                return Err("empty host in ZAP replica URL".into());
            }
            return Ok((host.to_string(), port));
        }
    }
    Ok((authority.to_string(), default_port))
}

pub(crate) fn parse_target(url: &str) -> Result<ZapTarget, String> {
    let s = url.trim();
    let lower = s.to_ascii_lowercase();
    if lower.starts_with("zap+pq://")
        || lower.starts_with("zaps://")
        || lower.starts_with("zap+tls://")
    {
        let rest = s.split_once("://").map(|(_, r)| r).unwrap_or_default();
        let (host, port) = parse_host_port(rest, DEFAULT_ZAP_TLS_PORT)?;
        let sni = host.clone();
        return Ok(ZapTarget::Tls { host, port, sni });
    }
    if lower.starts_with("zap://") || lower.starts_with("zap+tcp://") {
        let rest = s.split_once("://").map(|(_, r)| r).unwrap_or_default();
        let (host, port) = parse_host_port(rest, DEFAULT_ZAP_PORT)?;
        return Ok(ZapTarget::Tcp { host, port });
    }
    if lower.starts_with("zap+unix://") {
        let path = s.split_once("://").map(|(_, r)| r).unwrap_or_default();
        if path.is_empty() {
            return Err("zap+unix:// URL missing socket path".into());
        }
        #[cfg(unix)]
        return Ok(ZapTarget::Unix(std::path::PathBuf::from(path)));
        #[cfg(not(unix))]
        return Err("zap+unix:// is not supported on this platform".into());
    }
    Err(format!("unsupported ZAP replica URL `{s}`"))
}

fn tls_client_config() -> Result<Arc<rustls::ClientConfig>, String> {
    static CONFIG: OnceLock<Arc<rustls::ClientConfig>> = OnceLock::new();
    if let Some(cfg) = CONFIG.get() {
        return Ok(Arc::clone(cfg));
    }
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let roots = rustls::RootCertStore {
        roots: webpki_roots::TLS_SERVER_ROOTS.to_vec(),
    };
    let mut cfg = rustls::ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|e| format!("configuring TLS 1.3 for ZAP upstream: {e}"))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    cfg.alpn_protocols = vec![b"zap/2".to_vec(), b"zap/1".to_vec()];
    let arc = Arc::new(cfg);
    let _ = CONFIG.set(Arc::clone(&arc));
    Ok(arc)
}

/// Send one request to a `zap://` or `zap+pq://` upstream replica.
pub(crate) async fn send_zap_request(
    base_url: &str,
    method: &Method,
    path_q: &str,
    headers: &HeaderMap,
    body: &[u8],
    timeout: Option<Duration>,
) -> Result<ZapUpstreamResponse, String> {
    let target = parse_target(base_url)?;
    let hdr_pairs: Vec<(String, String)> = headers
        .iter()
        .filter_map(|(k, v)| Some((k.as_str().to_string(), v.to_str().ok()?.to_string())))
        .collect();
    let frame = encode_request(method.as_str(), path_q, &hdr_pairs, body);

    let fut = async move {
        let reply = match target {
            ZapTarget::Tcp { host, port } => {
                let mut stream = TcpStream::connect((host.as_str(), port))
                    .await
                    .map_err(|e| format!("connect zap://{host}:{port}: {e}"))?;
                let _ = stream.set_nodelay(true);
                exchange_frame(&mut stream, &frame).await?
            }
            ZapTarget::Tls { host, port, sni } => {
                let tcp = TcpStream::connect((host.as_str(), port))
                    .await
                    .map_err(|e| format!("connect zap+pq://{host}:{port}: {e}"))?;
                let _ = tcp.set_nodelay(true);
                let server_name = rustls::pki_types::ServerName::try_from(sni.clone())
                    .map_err(|_| format!("invalid TLS server name `{sni}`"))?;
                let connector = tokio_rustls::TlsConnector::from(tls_client_config()?);
                let mut tls = connector
                    .connect(server_name, tcp)
                    .await
                    .map_err(|e| format!("TLS handshake zap+pq://{host}:{port}: {e}"))?;
                exchange_frame(&mut tls, &frame).await?
            }
            #[cfg(unix)]
            ZapTarget::Unix(path) => {
                let mut stream = tokio::net::UnixStream::connect(&path)
                    .await
                    .map_err(|e| format!("connect unix://{}: {e}", path.display()))?;
                exchange_frame(&mut stream, &frame).await?
            }
        };
        decode_response(&reply)
    };

    match timeout {
        Some(dur) => tokio::time::timeout(dur, fut)
            .await
            .map_err(|_| format!("ZAP upstream request to {base_url} timed out"))?,
        None => fut.await,
    }
}

async fn exchange_frame<S: AsyncRead + AsyncWrite + Unpin>(
    stream: &mut S,
    frame: &[u8],
) -> Result<Vec<u8>, String> {
    stream
        .write_all(&(frame.len() as u32).to_be_bytes())
        .await
        .map_err(|e| format!("write ZAP length: {e}"))?;
    stream
        .write_all(frame)
        .await
        .map_err(|e| format!("write ZAP frame: {e}"))?;
    stream
        .flush()
        .await
        .map_err(|e| format!("flush ZAP frame: {e}"))?;

    let mut pfx = [0u8; 4];
    stream
        .read_exact(&mut pfx)
        .await
        .map_err(|e| format!("read ZAP reply length: {e}"))?;
    let n = u32::from_be_bytes(pfx);
    if n < HEADER as u32 || n > MAX_FRAME {
        return Err(format!("invalid ZAP reply frame length {n}"));
    }
    let mut buf = vec![0u8; n as usize];
    stream
        .read_exact(&mut buf)
        .await
        .map_err(|e| format!("read ZAP reply body: {e}"))?;
    Ok(buf)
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

fn encode_request(
    method: &str,
    target: &str,
    headers: &[(String, String)],
    body: &[u8],
) -> Vec<u8> {
    let mut f = Vec::with_capacity(HEADER + SLOTS + target.len() + body.len() + 64);
    f.extend_from_slice(MAGIC);
    f.extend_from_slice(&VERSION_2.to_le_bytes());
    f.extend_from_slice(&(FRAME_REQUEST << 8).to_le_bytes());
    f.extend_from_slice(&(HEADER as u32).to_le_bytes());
    f.extend_from_slice(&0u32.to_le_bytes());

    let obj = f.len();
    f.resize(obj + SLOTS, 0);

    put_var(&mut f, obj + REQ_METHOD, method.as_bytes());
    put_var(&mut f, obj + REQ_TARGET, target.as_bytes());
    put_var(&mut f, obj + REQ_PROTO, b"HTTP/1.1");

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

fn decode_headers(raw: &[u8]) -> Result<HeaderMap, String> {
    let mut out = HeaderMap::new();
    if raw.is_empty() {
        return Ok(out);
    }
    if raw.len() < 4 {
        return Err("truncated ZAP response header count".into());
    }
    let count = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
    let mut off = 4usize;
    for _ in 0..count {
        if off + 4 > raw.len() {
            return Err("truncated ZAP response header key len".into());
        }
        let klen = u32::from_le_bytes(raw[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        if off + klen + 4 > raw.len() {
            return Err("truncated ZAP response header key".into());
        }
        let kbytes = &raw[off..off + klen];
        off += klen;
        let vlen = u32::from_le_bytes(raw[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        if off + vlen > raw.len() {
            return Err("truncated ZAP response header value".into());
        }
        let vbytes = &raw[off..off + vlen];
        off += vlen;
        if let (Ok(name), Ok(val)) = (
            HeaderName::from_bytes(kbytes),
            HeaderValue::from_bytes(vbytes),
        ) {
            out.append(name, val);
        }
    }
    Ok(out)
}

fn decode_response(f: &[u8]) -> Result<ZapUpstreamResponse, String> {
    if f.len() < HEADER || &f[0..4] != MAGIC {
        return Err("not a ZAP frame".into());
    }
    let version = u16::from_le_bytes([f[4], f[5]]);
    if version != VERSION_1 && version != VERSION_2 {
        return Err(format!("unsupported ZAP version {version}"));
    }
    let ftype = u16::from_le_bytes([f[6], f[7]]) >> 8;
    if ftype != FRAME_RESPONSE {
        return Err(format!("expected ZAP response frame, got {ftype:#04x}"));
    }
    let root = u32::from_le_bytes(f[8..12].try_into().unwrap()) as usize;
    let size = u32::from_le_bytes(f[12..16].try_into().unwrap()) as usize;
    if size < HEADER || size > f.len() || root < HEADER || root + SLOTS > size {
        return Err("malformed ZAP response geometry".into());
    }
    let status_u16 = u16::from_le_bytes([f[root + RESP_STATUS], f[root + RESP_STATUS + 1]]);
    let status = StatusCode::from_u16(status_u16).unwrap_or(StatusCode::BAD_GATEWAY);
    let headers = decode_headers(read_var(f, size, root + RESP_HEADERS)?)?;
    let body = Bytes::copy_from_slice(read_var(f, size, root + RESP_BODY)?);
    Ok(ZapUpstreamResponse {
        status,
        headers,
        body,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zap_url_detection_and_target_parsing() {
        assert!(is_zap_url("zap://127.0.0.1:9999"));
        assert!(is_zap_url("zap+pq://engine.hanzo.zt:9651"));
        assert!(is_zap_url("zaps://engine.hanzo.ai"));
        assert!(!is_zap_url("http://127.0.0.1:1234"));
        assert!(!is_zap_url("https://api.hanzo.ai"));

        assert_eq!(
            parse_target("zap://127.0.0.1:9999").unwrap(),
            ZapTarget::Tcp {
                host: "127.0.0.1".into(),
                port: 9999
            }
        );
        assert_eq!(
            parse_target("zap+pq://engine.hanzo.zt").unwrap(),
            ZapTarget::Tls {
                host: "engine.hanzo.zt".into(),
                port: DEFAULT_ZAP_TLS_PORT,
                sni: "engine.hanzo.zt".into()
            }
        );
        assert!(parse_target("zap://").is_err());
    }
}
