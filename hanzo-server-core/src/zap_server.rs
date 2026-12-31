// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

//! 100% Pure Native Zero-Copy Binary Post-Quantum ZAP Listener (`:36901`) and
//! Native Binary WebSocket Streaming (`/v1/ws`) for Hanzo Engine.
//!
//! Wire protocol is byte-for-byte identical to:
//! - `lux.network/zap` binary message format (`ZAP\0`, version 2),
//! - `hanzoai/node` (`daemon/src/chain_native_zap.rs`: `MsgTypeOpRequest = 0x82`,
//!   `MsgTypeOpResponse = 0x83`, binary KV headers), and
//! - `hanzoai/cloud` (`sdk/zt/zap_transport.go`: `MsgTypeStreamFrame = 0x84`,
//!   `EdgeFlagStreaming`, `StreamFlag*`, `[be32 frame_len][ZAP v2 msg]` over
//!   persistent pooled Strict Pure-PQ mTLS 1.3 connections).
//!
//! Security & transport invariants:
//! - Strict Pure-PQ TLS 1.3 (`NamedGroup::MLKEM1024` key exchange ONLY + FIPS 204
//!   `ML-DSA-65`/`ML-DSA-87` server & mTLS client certificates).
//! - NIST P-256 (`SECP256R1`), classical `X25519`, hybrid `X25519MLKEM768`,
//!   unauthenticated clients, classical server keys, and legacy plaintext ZAP-HTTP
//!   are rejected fail-closed.
//! - ZERO HTTP on the ZAP TCP wire, ZERO `zap-proto.io/http`, ZERO ALPN negotiation.
//! - Direct in-process dispatch into the Axum `Router` (`tower::ServiceExt::oneshot`)
//!   with zero-buffered incremental chunk streaming (`http_body_util::BodyExt::frame`).
//! - Native binary WebSocket endpoint `/v1/ws` carrying raw binary ZAP `0x82`/`0x83`/`0x84`
//!   frames over `Message::Binary` (zero UTF-8 SSE serialization).

use axum::body::{to_bytes, Body, Bytes, HttpBody};
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, Request};
use axum::response::IntoResponse;
use axum::routing::get;
use axum::Router;
use http_body_util::BodyExt;
use rustls::crypto::{CryptoProvider, WebPkiSupportedAlgorithms};
use rustls::server::WebPkiClientVerifier;
use rustls::{NamedGroup, ProtocolVersion, RootCertStore, ServerConfig, SignatureScheme};
use rustls_pki_types::pem::PemObject;
use rustls_pki_types::{CertificateDer, PrivateKeyDer};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;
use tokio_rustls::{TlsAcceptor, TlsConnector};
use tower::ServiceExt;
use tracing::{error, info, warn};

/// Default TCP port for the Pure-PQ native binary ZAP inference listener.
pub const DEFAULT_ENGINE_ZAP_PORT: u16 = 36901;

/// Default bind address when Pure-PQ mTLS certificates are present.
pub const DEFAULT_ENGINE_ZAP_ADDR: &str = "0.0.0.0:36901";

/// ZAP binary message magic (`"ZAP\0"`).
pub const ZAP_MAGIC: [u8; 4] = *b"ZAP\0";

/// ZAP binary header length in bytes.
pub const ZAP_HEADER_SIZE: usize = 16;

/// Supported ZAP wire format versions (`Version1` accepted for read, `Version2` emitted).
pub const ZAP_VERSION_1: u16 = 1;
pub const ZAP_VERSION_2: u16 = 2;

/// Typed binary ZAP operation message types (upper byte of 16-bit ZAP header flags).
pub const MSG_TYPE_OP_REQUEST: u16 = 0x82;
pub const MSG_TYPE_OP_RESPONSE: u16 = 0x83;
pub const MSG_TYPE_STREAM_FRAME: u16 = 0x84;

/// Edge decision flags carried natively in `OpRequest.edge_flags` / `OpResponse.edge_flags`.
pub const EDGE_FLAG_RATE_LIMIT_CHARGED: u32 = 1 << 0;
pub const EDGE_FLAG_BILLING_DECIDED: u32 = 1 << 1;
pub const EDGE_FLAG_STREAMING: u32 = 1 << 2;

/// Incremental binary streaming chunk flags in `StreamFrame.flags` (`0x84`).
pub const STREAM_FLAG_DATA: u32 = 1 << 0;
pub const STREAM_FLAG_END: u32 = 1 << 1;
pub const STREAM_FLAG_CANCEL: u32 = 1 << 2;
pub const STREAM_FLAG_SSE: u32 = 1 << 3;

/// Maximum framed ZAP message length (64 MiB, matching `DefaultMaxZAPFrameSize`).
pub const MAX_FRAME_SIZE: usize = 64 << 20;

/// Maximum payload bytes carried in a single outbound `StreamFrame` (`0x84`).
const MAX_STREAM_CHUNK_SIZE: usize = 16 << 20;

/// Maximum concurrent client connections accepted on the engine ZAP listener.
const MAX_CONCURRENT_CONNS: usize = 1024;

/// Per-connection idle timeout waiting for the next request frame on a persistent TLS stream.
const IDLE_READ_TIMEOUT: Duration = Duration::from_secs(300);

/// TLS handshake timeout for new connections.
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

// Fixed aligned offsets for `OpRequest` root object (64 bytes).
const OP_REQ_IS_ADMIN: usize = 0; // bool   (1)
const OP_REQ_EDGE_FLAGS: usize = 4; // uint32 (4)
const OP_REQ_PERMISSIONS: usize = 8; // int64  (8)
const OP_REQ_OP_ID: usize = 16; // text   (8: relOffset u32 + len u32)
const OP_REQ_TENANT_ID: usize = 24; // text   (8)
const OP_REQ_USER_ID: usize = 32; // text   (8)
const OP_REQ_STREAM_ID: usize = 40; // text   (8)
const OP_REQ_HEADERS: usize = 48; // bytes  (8: binary KV list)
const OP_REQ_PAYLOAD: usize = 56; // bytes  (8)
const OP_REQ_SLOT_SIZE: usize = 64;

// Fixed aligned offsets for `OpResponse` root object (24 bytes).
const OP_RESP_STATUS: usize = 0; // uint32 (4)
const OP_RESP_EDGE_FLAGS: usize = 4; // uint32 (4)
const OP_RESP_HEADERS: usize = 8; // bytes  (8: binary KV list)
const OP_RESP_PAYLOAD: usize = 16; // bytes  (8)
const OP_RESP_SLOT_SIZE: usize = 24;

// Fixed aligned offsets for `StreamFrame` root object (32 bytes).
const SF_SEQ: usize = 0; // uint64 (8)
const SF_FLAGS: usize = 8; // uint32 (4)
const SF_STREAM_ID: usize = 16; // text   (8)
const SF_DATA: usize = 24; // bytes  (8)
const SF_SLOT_SIZE: usize = 32;

// ── Zero-Copy `lux.network/zap` Binary Wire Codec ───────────────────────────────

/// Zero-copy view into a validated `lux.network/zap` binary message.
#[derive(Debug, Clone, Copy)]
pub struct ZapMessageView<'a> {
    data: &'a [u8],
    version: u16,
    flags: u16,
    root_offset: usize,
}

impl<'a> ZapMessageView<'a> {
    /// Validate header magic, version, size, and root offset without copying.
    pub fn parse(raw: &'a [u8]) -> Result<Self, String> {
        if raw.len() < ZAP_HEADER_SIZE {
            return Err(format!(
                "zap: buffer too small ({} < {ZAP_HEADER_SIZE})",
                raw.len()
            ));
        }
        if raw[0..4] != ZAP_MAGIC {
            return Err("zap: invalid magic bytes".into());
        }
        let version = u16::from_le_bytes([raw[4], raw[5]]);
        if version != ZAP_VERSION_1 && version != ZAP_VERSION_2 {
            return Err(format!("zap: unsupported version {version}"));
        }
        let flags = u16::from_le_bytes([raw[6], raw[7]]);
        let root_offset = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
        let size = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;
        if size < ZAP_HEADER_SIZE || size > raw.len() {
            return Err(format!(
                "zap: invalid declared size {size} for buffer len {}",
                raw.len()
            ));
        }
        if root_offset < ZAP_HEADER_SIZE || root_offset > size {
            return Err(format!(
                "zap: root offset {root_offset} out of bounds (size={size})"
            ));
        }
        Ok(Self {
            data: &raw[..size],
            version,
            flags,
            root_offset,
        })
    }

    pub fn version(&self) -> u16 {
        self.version
    }

    pub fn flags(&self) -> u16 {
        self.flags
    }

    /// Upper byte of flags carries the typed message kind (`0x82` / `0x83` / `0x84`).
    pub fn msg_type(&self) -> u16 {
        self.flags >> 8
    }

    pub fn root(&self) -> ZapObjectView<'a> {
        ZapObjectView {
            data: self.data,
            offset: self.root_offset,
        }
    }
}

/// Zero-copy view into a ZAP struct at `offset`.
#[derive(Debug, Clone, Copy)]
pub struct ZapObjectView<'a> {
    data: &'a [u8],
    offset: usize,
}

impl<'a> ZapObjectView<'a> {
    pub fn bool_at(&self, field_offset: usize) -> bool {
        self.u8_at(field_offset) != 0
    }

    pub fn u8_at(&self, field_offset: usize) -> u8 {
        self.offset
            .checked_add(field_offset)
            .and_then(|p| self.data.get(p).copied())
            .unwrap_or(0)
    }

    pub fn u32_at(&self, field_offset: usize) -> u32 {
        let Some(pos) = self.offset.checked_add(field_offset) else {
            return 0;
        };
        let Some(slice) = self.data.get(pos..pos + 4) else {
            return 0;
        };
        u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]])
    }

    pub fn u64_at(&self, field_offset: usize) -> u64 {
        let Some(pos) = self.offset.checked_add(field_offset) else {
            return 0;
        };
        let Some(slice) = self.data.get(pos..pos + 8) else {
            return 0;
        };
        u64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ])
    }

    pub fn i64_at(&self, field_offset: usize) -> i64 {
        let Some(pos) = self.offset.checked_add(field_offset) else {
            return 0;
        };
        let Some(slice) = self.data.get(pos..pos + 8) else {
            return 0;
        };
        i64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ])
    }

    /// Zero-copy unsigned forward-pointer byte slice matching `lux.network/zap::Object.Bytes`.
    pub fn bytes_at(&self, field_offset: usize) -> Result<&'a [u8], String> {
        let pos = self
            .offset
            .checked_add(field_offset)
            .ok_or_else(|| "zap: field offset overflow".to_string())?;
        let slot = self
            .data
            .get(pos..pos + 8)
            .ok_or_else(|| format!("zap: bytes slot at {field_offset} out of bounds"))?;
        let rel_offset = u32::from_le_bytes([slot[0], slot[1], slot[2], slot[3]]);
        if rel_offset == 0 {
            return Ok(&[]);
        }
        let length = u32::from_le_bytes([slot[4], slot[5], slot[6], slot[7]]) as usize;
        let abs_pos = pos
            .checked_add(rel_offset as usize)
            .ok_or_else(|| "zap: bytes pointer overflow".to_string())?;
        if abs_pos < ZAP_HEADER_SIZE {
            return Err("zap: bytes target aliases wire header".into());
        }
        let end = abs_pos
            .checked_add(length)
            .ok_or_else(|| "zap: bytes length overflow".to_string())?;
        self.data.get(abs_pos..end).ok_or_else(|| {
            format!(
                "zap: bytes slice {abs_pos}..{end} exceeds message size {}",
                self.data.len()
            )
        })
    }

    /// Zero-copy UTF-8 text view matching `lux.network/zap::Object.Text`.
    pub fn text_at(&self, field_offset: usize) -> Result<&'a str, String> {
        let raw = self.bytes_at(field_offset)?;
        if raw.is_empty() {
            return Ok("");
        }
        std::str::from_utf8(raw).map_err(|e| format!("zap: invalid utf-8 text field: {e}"))
    }
}

/// Zero-copy decoded view of `OpRequest` (`MsgTypeOpRequest = 0x82`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpRequestView<'a> {
    pub is_admin: bool,
    pub edge_flags: u32,
    pub permissions: i64,
    pub op_id: &'a str,
    pub tenant_id: &'a str,
    pub user_id: &'a str,
    pub stream_id: &'a str,
    pub headers_raw: &'a [u8],
    pub payload: &'a [u8],
}

impl<'a> OpRequestView<'a> {
    pub fn headers(&self) -> Result<Vec<(&'a str, &'a str)>, String> {
        decode_headers_binary(self.headers_raw)
    }
}

/// Zero-copy decoded view of `OpResponse` (`MsgTypeOpResponse = 0x83`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpResponseView<'a> {
    pub status: u32,
    pub edge_flags: u32,
    pub headers_raw: &'a [u8],
    pub payload: &'a [u8],
}

impl<'a> OpResponseView<'a> {
    pub fn headers(&self) -> Result<Vec<(&'a str, &'a str)>, String> {
        decode_headers_binary(self.headers_raw)
    }
}

/// Zero-copy decoded view of `StreamFrame` (`MsgTypeStreamFrame = 0x84`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamFrameView<'a> {
    pub seq: u64,
    pub flags: u32,
    pub stream_id: &'a str,
    pub data: &'a [u8],
}

/// Packs header key/value pairs into the compact binary KV format:
/// `[u16 LE count][u16 LE klen][key][u16 LE vlen][val]...`.
pub fn encode_headers_binary(dst: &mut Vec<u8>, pairs: &[(&str, &str)]) {
    let n = pairs.len().min(u16::MAX as usize);
    dst.extend_from_slice(&(n as u16).to_le_bytes());
    for &(k, v) in &pairs[..n] {
        let kb = k.as_bytes();
        let vb = v.as_bytes();
        let kl = kb.len().min(u16::MAX as usize);
        let vl = vb.len().min(u16::MAX as usize);
        dst.extend_from_slice(&(kl as u16).to_le_bytes());
        dst.extend_from_slice(&kb[..kl]);
        dst.extend_from_slice(&(vl as u16).to_le_bytes());
        dst.extend_from_slice(&vb[..vl]);
    }
}

/// Zero-copy unpacker matching `EncodeHeadersBinary` / `DecodeHeadersBinary`.
pub fn decode_headers_binary(src: &[u8]) -> Result<Vec<(&str, &str)>, String> {
    if src.is_empty() {
        return Ok(Vec::new());
    }
    if src.len() < 2 {
        return Err("zap: truncated binary headers count".into());
    }
    let count = u16::from_le_bytes([src[0], src[1]]) as usize;
    let mut off = 2usize;
    let mut out = Vec::with_capacity(count.min(64));
    for _ in 0..count {
        if off + 2 > src.len() {
            return Err("zap: truncated header key length".into());
        }
        let kl = u16::from_le_bytes([src[off], src[off + 1]]) as usize;
        off += 2;
        if off + kl + 2 > src.len() {
            return Err("zap: truncated header key".into());
        }
        let k = std::str::from_utf8(&src[off..off + kl])
            .map_err(|e| format!("zap: non-utf8 header key: {e}"))?;
        off += kl;
        let vl = u16::from_le_bytes([src[off], src[off + 1]]) as usize;
        off += 2;
        if off + vl > src.len() {
            return Err("zap: truncated header value".into());
        }
        let v = std::str::from_utf8(&src[off..off + vl])
            .map_err(|e| format!("zap: non-utf8 header value: {e}"))?;
        off += vl;
        out.push((k, v));
    }
    Ok(out)
}

#[inline]
fn write_var_field(buf: &mut Vec<u8>, start_pos: usize, field_offset: usize, bytes: &[u8]) {
    let field_abs = start_pos + field_offset;
    if bytes.is_empty() {
        buf[field_abs..field_abs + 4].copy_from_slice(&0u32.to_le_bytes());
        buf[field_abs + 4..field_abs + 8].copy_from_slice(&0u32.to_le_bytes());
        return;
    }
    let data_pos = buf.len();
    buf.extend_from_slice(bytes);
    let rel_offset = (data_pos - field_abs) as u32;
    buf[field_abs..field_abs + 4].copy_from_slice(&rel_offset.to_le_bytes());
    buf[field_abs + 4..field_abs + 8].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
}

#[inline]
fn finish_zap_header(buf: &mut [u8], flags: u16, root_offset: usize) {
    buf[0..4].copy_from_slice(&ZAP_MAGIC);
    buf[4..6].copy_from_slice(&ZAP_VERSION_2.to_le_bytes());
    buf[6..8].copy_from_slice(&flags.to_le_bytes());
    buf[8..12].copy_from_slice(&(root_offset as u32).to_le_bytes());
    let total_len = buf.len() as u32;
    buf[12..16].copy_from_slice(&total_len.to_le_bytes());
}

/// Encodes an `OpRequest` byte-for-byte identically to `BuildOpRequest` (`0x82 << 8`).
#[allow(clippy::too_many_arguments)]
pub fn encode_op_request(
    is_admin: bool,
    edge_flags: u32,
    permissions: i64,
    op_id: &str,
    tenant_id: &str,
    user_id: &str,
    stream_id: &str,
    headers: &[(&str, &str)],
    payload: &[u8],
) -> Vec<u8> {
    let mut hdr_bytes = Vec::with_capacity(headers.len() * 32 + 2);
    encode_headers_binary(&mut hdr_bytes, headers);

    let total_est = ZAP_HEADER_SIZE
        + OP_REQ_SLOT_SIZE
        + op_id.len()
        + tenant_id.len()
        + user_id.len()
        + stream_id.len()
        + hdr_bytes.len()
        + payload.len();
    let mut buf = Vec::with_capacity(total_est);
    buf.resize(ZAP_HEADER_SIZE + OP_REQ_SLOT_SIZE, 0);

    let root = ZAP_HEADER_SIZE;
    buf[root + OP_REQ_IS_ADMIN] = u8::from(is_admin);
    buf[root + OP_REQ_EDGE_FLAGS..root + OP_REQ_EDGE_FLAGS + 4]
        .copy_from_slice(&edge_flags.to_le_bytes());
    buf[root + OP_REQ_PERMISSIONS..root + OP_REQ_PERMISSIONS + 8]
        .copy_from_slice(&permissions.to_le_bytes());

    write_var_field(&mut buf, root, OP_REQ_OP_ID, op_id.as_bytes());
    write_var_field(&mut buf, root, OP_REQ_TENANT_ID, tenant_id.as_bytes());
    write_var_field(&mut buf, root, OP_REQ_USER_ID, user_id.as_bytes());
    write_var_field(&mut buf, root, OP_REQ_STREAM_ID, stream_id.as_bytes());
    write_var_field(&mut buf, root, OP_REQ_HEADERS, &hdr_bytes);
    write_var_field(&mut buf, root, OP_REQ_PAYLOAD, payload);

    finish_zap_header(&mut buf, MSG_TYPE_OP_REQUEST << 8, root);
    buf
}

/// Zero-copy decoder for `MsgTypeOpRequest (0x82)`.
pub fn decode_op_request(raw: &[u8]) -> Result<OpRequestView<'_>, String> {
    let msg = ZapMessageView::parse(raw)?;
    if msg.msg_type() != MSG_TYPE_OP_REQUEST {
        return Err(format!(
            "zap: expected MsgTypeOpRequest (0x{MSG_TYPE_OP_REQUEST:02x}), got 0x{:02x}",
            msg.msg_type()
        ));
    }
    let root = msg.root();
    let headers_raw = root.bytes_at(OP_REQ_HEADERS)?;
    let _ = decode_headers_binary(headers_raw)?;
    Ok(OpRequestView {
        is_admin: root.bool_at(OP_REQ_IS_ADMIN),
        edge_flags: root.u32_at(OP_REQ_EDGE_FLAGS),
        permissions: root.i64_at(OP_REQ_PERMISSIONS),
        op_id: root.text_at(OP_REQ_OP_ID)?,
        tenant_id: root.text_at(OP_REQ_TENANT_ID)?,
        user_id: root.text_at(OP_REQ_USER_ID)?,
        stream_id: root.text_at(OP_REQ_STREAM_ID)?,
        headers_raw,
        payload: root.bytes_at(OP_REQ_PAYLOAD)?,
    })
}

/// Encodes an `OpResponse` byte-for-byte identically to `BuildOpResponse` (`0x83 << 8`).
pub fn encode_op_response(
    status: u32,
    edge_flags: u32,
    headers: &[(&str, &str)],
    payload: &[u8],
) -> Vec<u8> {
    let mut out = Vec::new();
    encode_op_response_into(&mut out, status, edge_flags, headers, payload);
    out
}

/// Encodes an `OpResponse` into `buf` (cleared first) for zero-churn pooled writes.
pub fn encode_op_response_into(
    buf: &mut Vec<u8>,
    status: u32,
    edge_flags: u32,
    headers: &[(&str, &str)],
    payload: &[u8],
) {
    let status = if status == 0 { 200 } else { status };
    let mut hdr_bytes = Vec::with_capacity(headers.len() * 32 + 2);
    encode_headers_binary(&mut hdr_bytes, headers);

    buf.clear();
    buf.reserve(ZAP_HEADER_SIZE + OP_RESP_SLOT_SIZE + hdr_bytes.len() + payload.len());
    buf.resize(ZAP_HEADER_SIZE + OP_RESP_SLOT_SIZE, 0);

    let root = ZAP_HEADER_SIZE;
    buf[root + OP_RESP_STATUS..root + OP_RESP_STATUS + 4].copy_from_slice(&status.to_le_bytes());
    buf[root + OP_RESP_EDGE_FLAGS..root + OP_RESP_EDGE_FLAGS + 4]
        .copy_from_slice(&edge_flags.to_le_bytes());

    write_var_field(buf, root, OP_RESP_HEADERS, &hdr_bytes);
    write_var_field(buf, root, OP_RESP_PAYLOAD, payload);

    finish_zap_header(buf, MSG_TYPE_OP_RESPONSE << 8, root);
}

/// Zero-copy decoder for `MsgTypeOpResponse (0x83)`.
pub fn decode_op_response(raw: &[u8]) -> Result<OpResponseView<'_>, String> {
    let msg = ZapMessageView::parse(raw)?;
    if msg.msg_type() != MSG_TYPE_OP_RESPONSE {
        return Err(format!(
            "zap: expected MsgTypeOpResponse (0x{MSG_TYPE_OP_RESPONSE:02x}), got 0x{:02x}",
            msg.msg_type()
        ));
    }
    let root = msg.root();
    let headers_raw = root.bytes_at(OP_RESP_HEADERS)?;
    let _ = decode_headers_binary(headers_raw)?;
    Ok(OpResponseView {
        status: root.u32_at(OP_RESP_STATUS),
        edge_flags: root.u32_at(OP_RESP_EDGE_FLAGS),
        headers_raw,
        payload: root.bytes_at(OP_RESP_PAYLOAD)?,
    })
}

/// Encodes a `StreamFrame` byte-for-byte identically to `BuildStreamFrameBytes` (`0x84 << 8`).
pub fn encode_stream_frame(seq: u64, flags: u32, stream_id: &str, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    encode_stream_frame_into(&mut out, seq, flags, stream_id, data);
    out
}

/// Encodes a `StreamFrame` (`0x84`) directly into `buf` (cleared first) for zero-churn streaming.
pub fn encode_stream_frame_into(
    buf: &mut Vec<u8>,
    seq: u64,
    flags: u32,
    stream_id: &str,
    data: &[u8],
) {
    buf.clear();
    buf.reserve(ZAP_HEADER_SIZE + SF_SLOT_SIZE + stream_id.len() + data.len());
    buf.resize(ZAP_HEADER_SIZE + SF_SLOT_SIZE, 0);

    let root = ZAP_HEADER_SIZE;
    buf[root + SF_SEQ..root + SF_SEQ + 8].copy_from_slice(&seq.to_le_bytes());
    buf[root + SF_FLAGS..root + SF_FLAGS + 4].copy_from_slice(&flags.to_le_bytes());

    write_var_field(buf, root, SF_STREAM_ID, stream_id.as_bytes());
    write_var_field(buf, root, SF_DATA, data);

    finish_zap_header(buf, MSG_TYPE_STREAM_FRAME << 8, root);
}

/// Zero-copy decoder for `MsgTypeStreamFrame (0x84)`.
pub fn decode_stream_frame(raw: &[u8]) -> Result<StreamFrameView<'_>, String> {
    let msg = ZapMessageView::parse(raw)?;
    if msg.msg_type() != MSG_TYPE_STREAM_FRAME {
        return Err(format!(
            "zap: expected MsgTypeStreamFrame (0x{MSG_TYPE_STREAM_FRAME:02x}), got 0x{:02x}",
            msg.msg_type()
        ));
    }
    let root = msg.root();
    Ok(StreamFrameView {
        seq: root.u64_at(SF_SEQ),
        flags: root.u32_at(SF_FLAGS),
        stream_id: root.text_at(SF_STREAM_ID)?,
        data: root.bytes_at(SF_DATA)?,
    })
}

// ── Length-Prefixed Framing (`[be32 frame_len][ZAP message]`) ───────────────────

/// Reads one `[4-byte big-endian length][ZAP message]` frame into `buf`.
///
/// Returns `Ok(false)` on clean EOF at the frame boundary, `Ok(true)` when a full
/// frame was read into `buf`, or `Err` on malformed/truncated/oversized frames.
pub async fn read_zap_frame<R: AsyncRead + Unpin>(
    reader: &mut R,
    buf: &mut Vec<u8>,
) -> Result<bool, String> {
    let mut len_hdr = [0u8; 4];
    match reader.read_exact(&mut len_hdr[..1]).await {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(false),
        Err(e) => return Err(format!("zap frame header read: {e}")),
    }
    reader
        .read_exact(&mut len_hdr[1..])
        .await
        .map_err(|e| format!("zap truncated frame length: {e}"))?;

    let frame_len = u32::from_be_bytes(len_hdr) as usize;
    if frame_len == 0 {
        return Err("zap: zero-length frame".into());
    }
    if frame_len > MAX_FRAME_SIZE {
        return Err(format!(
            "zap: frame size {frame_len} exceeds MAX_FRAME_SIZE ({MAX_FRAME_SIZE})"
        ));
    }

    buf.resize(frame_len, 0);
    reader
        .read_exact(buf)
        .await
        .map_err(|e| format!("zap short frame ({frame_len} bytes): {e}"))?;
    Ok(true)
}

/// Writes one `[4-byte big-endian length][ZAP message]` frame coalesced into `wbuf`
/// so a single TLS record carries both length header and payload.
pub async fn write_zap_frame<W: AsyncWrite + Unpin>(
    writer: &mut W,
    wbuf: &mut Vec<u8>,
    msg: &[u8],
) -> Result<(), String> {
    if msg.is_empty() || msg.len() > MAX_FRAME_SIZE {
        return Err(format!("zap: invalid outbound frame length {}", msg.len()));
    }
    wbuf.clear();
    wbuf.reserve(4 + msg.len());
    wbuf.extend_from_slice(&(msg.len() as u32).to_be_bytes());
    wbuf.extend_from_slice(msg);
    writer
        .write_all(wbuf)
        .await
        .map_err(|e| format!("zap frame write: {e}"))?;
    writer
        .flush()
        .await
        .map_err(|e| format!("zap frame flush: {e}"))
}

// ── Fail-Closed Strict Pure-PQ mTLS 1.3 (ML-KEM-1024 + FIPS 204 ML-DSA) ────────

/// Strict Pure-PQ mTLS 1.3 credentials for the engine ZAP server or client.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PurePqTlsConfig {
    /// Require and verify a peer client certificate (mTLS). Default: `true`.
    pub require_client_cert: bool,
    pub cert_path: Option<PathBuf>,
    pub key_path: Option<PathBuf>,
    pub ca_path: Option<PathBuf>,
    /// Inline PEM overrides (for tests and KMS in-memory credentials).
    pub cert_pem: Option<String>,
    pub key_pem: Option<String>,
    pub ca_pem: Option<String>,
}

impl Default for PurePqTlsConfig {
    fn default() -> Self {
        Self {
            require_client_cert: true,
            cert_path: None,
            key_path: None,
            ca_path: None,
            cert_pem: None,
            key_pem: None,
            ca_pem: None,
        }
    }
}

/// Configuration for the engine Pure-PQ native binary ZAP listener.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineZapConfig {
    pub listen: SocketAddr,
    pub tls: PurePqTlsConfig,
    /// `true` when explicitly requested via `--zap-addr` or `HANZO_ZAP_ADDR`.
    pub explicit: bool,
}

fn find_first_existing(dir: &Path, names: &[&str]) -> Option<PathBuf> {
    names.iter().map(|n| dir.join(n)).find(|p| p.is_file())
}

fn discover_pq_tls_bundle(
    env: &HashMap<String, String>,
    home: Option<&Path>,
) -> Option<PurePqTlsConfig> {
    let get = |k: &str| -> Option<String> {
        env.get(k)
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    };
    let first_env =
        |keys: &[&str]| -> Option<PathBuf> { keys.iter().find_map(|k| get(k)).map(PathBuf::from) };

    let mut dirs_to_check: Vec<PathBuf> = Vec::new();
    if let Some(d) = get("HANZO_PQ_TLS_DIR") {
        dirs_to_check.push(PathBuf::from(d));
    }
    if let Some(d) = get("ZAP_TLS_DIR") {
        dirs_to_check.push(PathBuf::from(d));
    }
    dirs_to_check.push(PathBuf::from("/etc/hanzo/pq-zap-tls"));
    if let Some(h) = home {
        dirs_to_check.push(h.join("local-prod").join("pq-zap-tls"));
    }
    dirs_to_check.push(PathBuf::from("/etc/hanzo/pq-tls"));

    let cert_path = first_env(&[
        "HANZO_ENGINE_ZAP_TLS_CERT",
        "HANZO_ZAP_TLS_CERT",
        "ZAP_TLS_CERT",
        "HANZO_PQ_TLS_CERT",
    ])
    .or_else(|| {
        dirs_to_check
            .iter()
            .find_map(|d| find_first_existing(d, &["tls.crt", "server.crt", "cert.pem"]))
    })?;

    let key_path = first_env(&[
        "HANZO_ENGINE_ZAP_TLS_KEY",
        "HANZO_ZAP_TLS_KEY",
        "ZAP_TLS_KEY",
        "HANZO_PQ_TLS_KEY",
    ])
    .or_else(|| {
        dirs_to_check
            .iter()
            .find_map(|d| find_first_existing(d, &["tls.key", "server.key", "key.pem"]))
    })?;

    let ca_path = first_env(&[
        "HANZO_ENGINE_ZAP_TLS_CA",
        "HANZO_ZAP_TLS_CA",
        "ZAP_TLS_CA",
        "HANZO_PQ_TLS_CA",
    ])
    .or_else(|| {
        dirs_to_check
            .iter()
            .find_map(|d| find_first_existing(d, &["ca.crt", "ca.pem"]))
    })?;

    if cert_path.is_file() && key_path.is_file() && ca_path.is_file() {
        Some(PurePqTlsConfig {
            require_client_cert: true,
            cert_path: Some(cert_path),
            key_path: Some(key_path),
            ca_path: Some(ca_path),
            ..Default::default()
        })
    } else {
        None
    }
}

impl EngineZapConfig {
    /// Resolves CLI `--zap-addr`, `HANZO_ZAP_ADDR`, and Pure-PQ mTLS certificate discovery.
    pub fn from_cli_and_env(cli_addr: Option<&str>) -> Result<Option<Self>, String> {
        let map: HashMap<String, String> = std::env::vars().collect();
        let home = dirs::home_dir();
        Self::resolve(cli_addr, &map, home.as_deref())
    }

    /// Pure deterministic resolver for unit testing without mutating process env.
    ///
    /// Behaviour:
    /// - `0|false|no|off|none`: explicitly disabled (`Ok(None)`).
    /// - Explicit `--zap-addr` / `HANZO_ZAP_ADDR`: binds that address and fails closed if
    ///   Pure-PQ mTLS certs are missing (never falls back to plaintext).
    /// - Unset: defaults to `0.0.0.0:36901` automatically when Pure-PQ mTLS certs exist in
    ///   `HANZO_PQ_TLS_DIR`, `ZAP_TLS_DIR`, or `/etc/hanzo/pq-zap-tls`, otherwise `Ok(None)`.
    pub fn resolve(
        cli_addr: Option<&str>,
        env: &HashMap<String, String>,
        home: Option<&Path>,
    ) -> Result<Option<Self>, String> {
        let raw_addr = cli_addr
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| {
                env.get("HANZO_ZAP_ADDR")
                    .map(|v| v.trim().to_string())
                    .filter(|v| !v.is_empty())
            });

        let (listen, explicit) = match raw_addr {
            Some(ref v)
                if matches!(
                    v.to_ascii_lowercase().as_str(),
                    "0" | "false" | "no" | "off" | "none"
                ) =>
            {
                return Ok(None);
            }
            Some(v) => (
                v.parse::<SocketAddr>()
                    .map_err(|e| format!("invalid ZAP bind address {v:?}: {e}"))?,
                true,
            ),
            None => (
                DEFAULT_ENGINE_ZAP_ADDR
                    .parse::<SocketAddr>()
                    .expect("valid default engine zap addr"),
                false,
            ),
        };

        let Some(tls) = discover_pq_tls_bundle(env, home) else {
            if explicit {
                return Err(
                    "engine-zap: Pure-PQ mTLS certificates are required (set HANZO_PQ_TLS_DIR, ZAP_TLS_DIR, HANZO_ZAP_TLS_{CERT,KEY,CA}, or mount /etc/hanzo/pq-zap-tls); plaintext ZAP is forbidden"
                        .into(),
                );
            }
            return Ok(None);
        };

        Ok(Some(Self {
            listen,
            tls,
            explicit,
        }))
    }
}

fn pure_pq_mldsa_sig_algs() -> WebPkiSupportedAlgorithms {
    static CACHED: OnceLock<WebPkiSupportedAlgorithms> = OnceLock::new();
    *CACHED.get_or_init(|| {
        let base = rustls::crypto::aws_lc_rs::default_provider().signature_verification_algorithms;
        let pq_mapping: Vec<_> = base
            .mapping
            .iter()
            .copied()
            .filter(|(scheme, _)| {
                matches!(
                    *scheme,
                    SignatureScheme::ML_DSA_65 | SignatureScheme::ML_DSA_87
                )
            })
            .collect();
        let mut pq_all = Vec::new();
        for (_, algs) in &pq_mapping {
            for alg in *algs {
                pq_all.push(*alg);
            }
        }
        WebPkiSupportedAlgorithms {
            all: Box::leak(pq_all.into_boxed_slice()),
            mapping: Box::leak(pq_mapping.into_boxed_slice()),
        }
    })
}

/// `aws-lc-rs` provider restricted exclusively to `ML-KEM-1024` key exchange.
/// Classical (P-256, X25519) and hybrid (X25519MLKEM768) groups are unreachable.
pub fn mlkem1024_provider() -> CryptoProvider {
    CryptoProvider {
        cipher_suites: vec![
            rustls::crypto::aws_lc_rs::cipher_suite::TLS13_AES_256_GCM_SHA384,
            rustls::crypto::aws_lc_rs::cipher_suite::TLS13_AES_128_GCM_SHA256,
            rustls::crypto::aws_lc_rs::cipher_suite::TLS13_CHACHA20_POLY1305_SHA256,
        ],
        kx_groups: vec![rustls::crypto::aws_lc_rs::kx_group::MLKEM1024],
        ..rustls::crypto::aws_lc_rs::default_provider()
    }
}

/// Strict Pure-PQ TLS 1.3 `CryptoProvider`: `ML-KEM-1024` key exchange and
/// FIPS 204 `ML-DSA-65`/`ML-DSA-87` peer certificate signatures ONLY.
pub fn build_pure_pq_crypto_provider() -> Arc<CryptoProvider> {
    Arc::new(CryptoProvider {
        signature_verification_algorithms: pure_pq_mldsa_sig_algs(),
        ..mlkem1024_provider()
    })
}

fn load_pem_bytes(
    inline: &Option<String>,
    path: &Option<PathBuf>,
    label: &str,
) -> Result<Vec<u8>, String> {
    if let Some(pem) = inline {
        if !pem.trim().is_empty() {
            return Ok(pem.as_bytes().to_vec());
        }
    }
    let Some(p) = path else {
        return Err(format!("engine-zap TLS: missing {label}"));
    };
    std::fs::read(p).map_err(|e| format!("engine-zap TLS: read {label} {}: {e}", p.display()))
}

fn parse_certs_from_pem(
    pem_bytes: &[u8],
    label: &str,
) -> Result<Vec<CertificateDer<'static>>, String> {
    let mut out = Vec::new();
    for item in CertificateDer::pem_slice_iter(pem_bytes) {
        let cert = item.map_err(|e| format!("engine-zap TLS: parse {label} cert: {e}"))?;
        out.push(cert);
    }
    if out.is_empty() {
        return Err(format!("engine-zap TLS: no certificates found in {label}"));
    }
    Ok(out)
}

fn parse_key_from_pem(pem_bytes: &[u8], label: &str) -> Result<PrivateKeyDer<'static>, String> {
    PrivateKeyDer::from_pem_slice(pem_bytes)
        .map_err(|e| format!("engine-zap TLS: parse {label} private key: {e}"))
}

fn verify_local_key_is_mldsa(
    provider: &CryptoProvider,
    key: &PrivateKeyDer<'_>,
) -> Result<(), String> {
    let signing = provider
        .key_provider
        .load_private_key(key.clone_key())
        .map_err(|e| format!("engine-zap TLS: load private key: {e}"))?;
    let pq_schemes = [SignatureScheme::ML_DSA_65, SignatureScheme::ML_DSA_87];
    if signing.choose_scheme(&pq_schemes).is_none() {
        return Err(
            "engine-zap pure-PQ TLS requires a FIPS 204 ML-DSA-65/87 private key (classical keys are forbidden)"
                .into(),
        );
    }
    Ok(())
}

/// Builds a fail-closed Pure-PQ mTLS 1.3 `TlsAcceptor` (`ML-KEM-1024` + FIPS 204 `ML-DSA`,
/// zero ALPN, mandatory client certificate verification).
pub fn build_pure_pq_server_acceptor(cfg: &PurePqTlsConfig) -> Result<TlsAcceptor, String> {
    let provider = build_pure_pq_crypto_provider();
    if provider.kx_groups.len() != 1 || provider.kx_groups[0].name() != NamedGroup::MLKEM1024 {
        return Err("engine-zap: provider must offer ML-KEM-1024 exclusively".into());
    }
    if provider
        .signature_verification_algorithms
        .mapping
        .is_empty()
    {
        return Err("engine-zap: ML-DSA signature verification algorithms unavailable".into());
    }
    if !cfg.require_client_cert {
        return Err("engine-zap: Pure-PQ mTLS requires client certificate verification".into());
    }

    let cert_bytes = load_pem_bytes(&cfg.cert_pem, &cfg.cert_path, "server certificate")?;
    let key_bytes = load_pem_bytes(&cfg.key_pem, &cfg.key_path, "server private key")?;
    let ca_bytes = load_pem_bytes(&cfg.ca_pem, &cfg.ca_path, "client CA bundle")?;

    let certs = parse_certs_from_pem(&cert_bytes, "server")?;
    let key = parse_key_from_pem(&key_bytes, "server")?;
    verify_local_key_is_mldsa(&provider, &key)?;

    let ca_certs = parse_certs_from_pem(&ca_bytes, "CA")?;
    let mut roots = RootCertStore::empty();
    for c in ca_certs {
        roots
            .add(c)
            .map_err(|e| format!("engine-zap TLS: add CA cert: {e}"))?;
    }

    let verifier = WebPkiClientVerifier::builder_with_provider(Arc::new(roots), provider.clone())
        .build()
        .map_err(|e| format!("engine-zap TLS: build client verifier: {e}"))?;

    let server_cfg = ServerConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|e| format!("engine-zap TLS: TLS 1.3 config failed: {e}"))?
        .with_client_cert_verifier(verifier)
        .with_single_cert(certs, key)
        .map_err(|e| format!("engine-zap TLS: server cert/key rejected: {e}"))?;

    // Belt-and-suspenders: zero HTTP ALPN on pure native binary ZAP.
    debug_assert!(server_cfg.alpn_protocols.is_empty());

    Ok(TlsAcceptor::from(Arc::new(server_cfg)))
}

/// Builds a fail-closed Pure-PQ mTLS 1.3 `TlsConnector` (`ML-KEM-1024` + FIPS 204 `ML-DSA`,
/// zero ALPN).
pub fn build_pure_pq_client_connector(cfg: &PurePqTlsConfig) -> Result<TlsConnector, String> {
    let provider = build_pure_pq_crypto_provider();
    let ca_bytes = load_pem_bytes(&cfg.ca_pem, &cfg.ca_path, "CA bundle")?;
    let ca_certs = parse_certs_from_pem(&ca_bytes, "CA")?;
    let mut roots = RootCertStore::empty();
    for c in ca_certs {
        roots
            .add(c)
            .map_err(|e| format!("engine-zap client TLS: add CA cert: {e}"))?;
    }

    let builder = rustls::ClientConfig::builder_with_provider(Arc::clone(&provider))
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|e| format!("engine-zap client TLS: TLS 1.3 config failed: {e}"))?
        .with_root_certificates(roots);

    let client_cfg = if cfg.cert_pem.is_some() || cfg.cert_path.is_some() {
        let cert_bytes = load_pem_bytes(&cfg.cert_pem, &cfg.cert_path, "client certificate")?;
        let key_bytes = load_pem_bytes(&cfg.key_pem, &cfg.key_path, "client private key")?;
        let certs = parse_certs_from_pem(&cert_bytes, "client")?;
        let key = parse_key_from_pem(&key_bytes, "client")?;
        verify_local_key_is_mldsa(&provider, &key)?;
        builder
            .with_client_auth_cert(certs, key)
            .map_err(|e| format!("engine-zap client TLS: client cert/key rejected: {e}"))?
    } else {
        builder.with_no_client_auth()
    };

    Ok(TlsConnector::from(Arc::new(client_cfg)))
}

fn verify_accepted_pure_pq_tls(conn: &rustls::ServerConnection) -> Result<(), String> {
    if conn.protocol_version() != Some(ProtocolVersion::TLSv1_3) {
        return Err("engine-zap: peer did not negotiate TLS 1.3".into());
    }
    let kx = conn
        .negotiated_key_exchange_group()
        .map(|g| g.name())
        .ok_or_else(|| "engine-zap: missing negotiated key exchange group".to_string())?;
    if kx != NamedGroup::MLKEM1024 {
        return Err(format!(
            "engine-zap: forbidden key exchange group {kx:?} (only ML-KEM-1024 permitted)"
        ));
    }
    if let Some(alpn) = conn.alpn_protocol() {
        return Err(format!(
            "engine-zap: unexpected ALPN {:?} (native binary ZAP uses no ALPN)",
            String::from_utf8_lossy(alpn)
        ));
    }
    if conn.peer_certificates().is_none_or(|c| c.is_empty()) {
        return Err("engine-zap: missing verified mTLS client certificate".into());
    }
    Ok(())
}

// ── In-Process Axum Router Dispatch & Zero-Buffered Streaming ───────────────────

/// Normalize shorthand ZAP RPC targets into canonical `/v1/*` routes.
fn canonical_target(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.starts_with('/') {
        return trimmed.to_string();
    }
    match trimmed {
        "chat.completions" => "/v1/chat/completions".to_string(),
        "completions" => "/v1/completions".to_string(),
        "messages" => "/v1/messages".to_string(),
        "responses" => "/v1/responses".to_string(),
        "decisions" => "/v1/decisions".to_string(),
        "models" => "/v1/models".to_string(),
        "embeddings" => "/v1/embeddings".to_string(),
        "health" => "/health".to_string(),
        other => format!("/{other}"),
    }
}

/// Parses `OpRequest.op_id` (`"POST /v1/chat/completions"`, `"/v1/models"`, or shorthand).
pub fn parse_op_id(op_id: &str, payload: &[u8]) -> Option<(String, String)> {
    let trimmed = op_id.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some((method, rest)) = trimmed.split_once(char::is_whitespace) {
        let method = method.trim();
        let target = rest.trim();
        if method.is_empty() || target.is_empty() {
            return None;
        }
        Some((method.to_string(), canonical_target(target)))
    } else if trimmed.starts_with('/') {
        let method = if payload.is_empty() { "GET" } else { "POST" };
        Some((method.to_string(), trimmed.to_string()))
    } else {
        let target = canonical_target(trimmed);
        let method = match trimmed {
            "models" | "health" => "GET",
            _ if payload.is_empty() => "GET",
            _ => "POST",
        };
        Some((method.to_string(), target))
    }
}

fn build_http_request(
    req: &OpRequestView<'_>,
    fallback_headers: &[(String, String)],
) -> Result<Request<Body>, (u32, String)> {
    let Some((method_str, target)) = parse_op_id(req.op_id, req.payload) else {
        return Err((400, r#"{"error":"invalid or missing op_id"}"#.into()));
    };
    let parsed_method = Method::from_bytes(method_str.as_bytes()).map_err(|_| {
        (
            400,
            format!(r#"{{"error":"invalid HTTP method: {method_str}"}}"#),
        )
    })?;
    let headers = req
        .headers()
        .map_err(|e| (400, format!(r#"{{"error":"invalid headers: {e}"}}"#)))?;

    let mut builder = Request::builder().method(parsed_method).uri(&target);
    let mut has_content_type = false;
    let mut has_org_id = false;
    let mut has_user_id = false;
    let mut has_auth = false;
    let mut has_api_key = false;

    for (k, v) in &headers {
        if k.eq_ignore_ascii_case("content-type") {
            has_content_type = true;
        } else if k.eq_ignore_ascii_case("x-org-id") {
            has_org_id = true;
        } else if k.eq_ignore_ascii_case("x-user-id") {
            has_user_id = true;
        } else if k.eq_ignore_ascii_case("authorization") {
            has_auth = true;
        } else if k.eq_ignore_ascii_case("x-api-key") {
            has_api_key = true;
        }
        if let (Ok(name), Ok(val)) = (
            HeaderName::from_bytes(k.as_bytes()),
            HeaderValue::from_str(v),
        ) {
            builder = builder.header(name, val);
        }
    }

    for (k, v) in fallback_headers {
        let skip = (k.eq_ignore_ascii_case("authorization") && has_auth)
            || (k.eq_ignore_ascii_case("x-api-key") && has_api_key);
        if skip {
            continue;
        }
        if let (Ok(name), Ok(val)) = (
            HeaderName::from_bytes(k.as_bytes()),
            HeaderValue::from_str(v),
        ) {
            builder = builder.header(name, val);
        }
    }

    if !has_org_id && !req.tenant_id.is_empty() {
        if let Ok(val) = HeaderValue::from_str(req.tenant_id) {
            builder = builder.header("x-org-id", val);
        }
    }
    if !has_user_id && !req.user_id.is_empty() {
        if let Ok(val) = HeaderValue::from_str(req.user_id) {
            builder = builder.header("x-user-id", val);
        }
    }
    if !req.payload.is_empty() && !has_content_type {
        builder = builder.header("content-type", "application/json");
    }

    builder
        .body(Body::from(req.payload.to_vec()))
        .map_err(|e| (400, format!(r#"{{"error":"invalid request: {e}"}}"#)))
}

fn collect_response_headers(headers: &HeaderMap) -> Vec<(String, String)> {
    headers
        .iter()
        .filter_map(|(k, v)| Some((k.as_str().to_string(), v.to_str().ok()?.to_string())))
        .collect()
}

fn response_is_sse(headers: &[(String, String)]) -> bool {
    headers.iter().any(|(k, v)| {
        k.eq_ignore_ascii_case("content-type")
            && v.to_ascii_lowercase().starts_with("text/event-stream")
    })
}

fn should_stream_response(req_edge_flags: u32, is_sse: bool, body: &Body) -> bool {
    is_sse || body.size_hint().exact().is_none() || (req_edge_flags & EDGE_FLAG_STREAMING) != 0
}

// ── Pure-PQ Native Binary ZAP Server (`:36901`) ────────────────────────────────

/// Handle to a running Pure-PQ native binary ZAP engine server.
pub struct EngineZapHandle {
    listen_addr: SocketAddr,
    shutdown_tx: watch::Sender<bool>,
    active_conns: Arc<AtomicUsize>,
    requests_served: Arc<AtomicU64>,
}

impl EngineZapHandle {
    pub fn listen_addr(&self) -> SocketAddr {
        self.listen_addr
    }

    pub fn active_connections(&self) -> usize {
        self.active_conns.load(Ordering::Relaxed)
    }

    pub fn requests_served(&self) -> u64 {
        self.requests_served.load(Ordering::Relaxed)
    }

    pub fn stop(self) {
        let _ = self.shutdown_tx.send(true);
    }
}

impl Drop for EngineZapHandle {
    fn drop(&mut self) {
        let _ = self.shutdown_tx.send(true);
    }
}

/// Pure-PQ native binary ZAP server dispatching directly in-process into an Axum `Router`.
pub struct EngineZapServer;

impl EngineZapServer {
    /// Starts the Pure-PQ mTLS 1.3 binary ZAP listener on the current Tokio runtime.
    pub async fn serve(cfg: EngineZapConfig, app: Router) -> Result<EngineZapHandle, String> {
        let acceptor = build_pure_pq_server_acceptor(&cfg.tls)?;
        let listener = TcpListener::bind(cfg.listen)
            .await
            .map_err(|e| format!("engine-zap: bind {}: {e}", cfg.listen))?;
        let listen_addr = listener
            .local_addr()
            .map_err(|e| format!("engine-zap: local_addr: {e}"))?;

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let active_conns = Arc::new(AtomicUsize::new(0));
        let requests_served = Arc::new(AtomicU64::new(0));

        info!(
            "Engine Pure-PQ native binary ZAP server listening on {} (ML-KEM-1024 + ML-DSA mTLS 1.3, direct in-process dispatch)",
            listen_addr
        );

        tokio::spawn(accept_loop(
            listener,
            acceptor,
            app,
            shutdown_rx,
            active_conns.clone(),
            requests_served.clone(),
        ));

        Ok(EngineZapHandle {
            listen_addr,
            shutdown_tx,
            active_conns,
            requests_served,
        })
    }
}

/// Starts the Pure-PQ native binary ZAP listener and runs until shutdown.
pub async fn start_zap_server(cfg: EngineZapConfig, app: Router) -> anyhow::Result<()> {
    let acceptor = build_pure_pq_server_acceptor(&cfg.tls).map_err(anyhow::Error::msg)?;
    let listener = TcpListener::bind(cfg.listen).await?;
    let listen_addr = listener.local_addr()?;
    info!(
        "Engine Pure-PQ native binary ZAP server listening on {} (ML-KEM-1024 + ML-DSA mTLS 1.3, direct in-process dispatch)",
        listen_addr
    );
    let (_shutdown_tx, shutdown_rx) = watch::channel(false);
    let active_conns = Arc::new(AtomicUsize::new(0));
    let requests_served = Arc::new(AtomicU64::new(0));
    accept_loop(
        listener,
        acceptor,
        app,
        shutdown_rx,
        active_conns,
        requests_served,
    )
    .await;
    Ok(())
}

async fn accept_loop(
    listener: TcpListener,
    acceptor: TlsAcceptor,
    app: Router,
    mut shutdown_rx: watch::Receiver<bool>,
    active_conns: Arc<AtomicUsize>,
    requests_served: Arc<AtomicU64>,
) {
    loop {
        if *shutdown_rx.borrow() {
            break;
        }
        tokio::select! {
            _ = shutdown_rx.changed() => {
                if *shutdown_rx.borrow() {
                    break;
                }
            }
            accepted = listener.accept() => {
                let (tcp, peer) = match accepted {
                    Ok(pair) => pair,
                    Err(e) => {
                        error!("engine-zap: accept error: {e}");
                        continue;
                    }
                };
                if active_conns.load(Ordering::Relaxed) >= MAX_CONCURRENT_CONNS {
                    warn!("engine-zap: max concurrent connections reached; dropping {peer}");
                    drop(tcp);
                    continue;
                }
                let _ = tcp.set_nodelay(true);
                let acceptor = acceptor.clone();
                let app = app.clone();
                let shutdown = shutdown_rx.clone();
                let active = active_conns.clone();
                let served = requests_served.clone();
                active.fetch_add(1, Ordering::Relaxed);
                tokio::spawn(async move {
                    if let Err(e) = handle_pq_connection(tcp, acceptor, app, shutdown, served).await {
                        warn!("engine-zap: connection {peer} closed: {e}");
                    }
                    active.fetch_sub(1, Ordering::Relaxed);
                });
            }
        }
    }
}

async fn handle_pq_connection(
    tcp: TcpStream,
    acceptor: TlsAcceptor,
    app: Router,
    mut shutdown_rx: watch::Receiver<bool>,
    requests_served: Arc<AtomicU64>,
) -> Result<(), String> {
    let mut tls = tokio::time::timeout(HANDSHAKE_TIMEOUT, acceptor.accept(tcp))
        .await
        .map_err(|_| "engine-zap: TLS handshake timed out".to_string())?
        .map_err(|e| format!("engine-zap: TLS handshake rejected: {e}"))?;

    verify_accepted_pure_pq_tls(tls.get_ref().1)?;

    let mut rbuf = Vec::with_capacity(4096);
    let mut msg_buf = Vec::with_capacity(4096);
    let mut wbuf = Vec::with_capacity(4096);

    loop {
        if *shutdown_rx.borrow() {
            break;
        }

        let got_frame = tokio::select! {
            _ = shutdown_rx.changed() => {
                if *shutdown_rx.borrow() {
                    break;
                }
                continue;
            }
            res = tokio::time::timeout(IDLE_READ_TIMEOUT, read_zap_frame(&mut tls, &mut rbuf)) => {
                match res {
                    Ok(Ok(true)) => true,
                    Ok(Ok(false)) => false,
                    Ok(Err(e)) => return Err(e),
                    Err(_) => return Ok(()),
                }
            }
        };
        if !got_frame {
            break;
        }

        let req = decode_op_request(&rbuf)?;
        let stream_id = req.stream_id.to_string();
        let req_edge_flags = req.edge_flags;

        let http_req = match build_http_request(&req, &[]) {
            Ok(r) => r,
            Err((status, err_json)) => {
                encode_op_response_into(
                    &mut msg_buf,
                    status,
                    0,
                    &[("content-type", "application/json")],
                    err_json.as_bytes(),
                );
                write_zap_frame(&mut tls, &mut wbuf, &msg_buf).await?;
                requests_served.fetch_add(1, Ordering::Relaxed);
                continue;
            }
        };

        let resp = match app.clone().oneshot(http_req).await {
            Ok(r) => r,
            Err(infallible) => match infallible {},
        };

        let status = u32::from(resp.status().as_u16());
        let resp_headers = collect_response_headers(resp.headers());
        let hdr_refs: Vec<(&str, &str)> = resp_headers
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let is_sse = response_is_sse(&resp_headers);
        let mut body = resp.into_body();

        if should_stream_response(req_edge_flags, is_sse, &body) {
            encode_op_response_into(&mut msg_buf, status, EDGE_FLAG_STREAMING, &hdr_refs, &[]);
            write_zap_frame(&mut tls, &mut wbuf, &msg_buf).await?;

            let sse_bit = if is_sse { STREAM_FLAG_SSE } else { 0 };
            let mut seq: u64 = 0;

            loop {
                let next_frame = tokio::select! {
                    _ = shutdown_rx.changed() => {
                        if *shutdown_rx.borrow() {
                            encode_stream_frame_into(
                                &mut msg_buf,
                                seq,
                                STREAM_FLAG_CANCEL | STREAM_FLAG_END | sse_bit,
                                &stream_id,
                                &[],
                            );
                            let _ = write_zap_frame(&mut tls, &mut wbuf, &msg_buf).await;
                            return Ok(());
                        }
                        continue;
                    }
                    f = body.frame() => f,
                };
                match next_frame {
                    Some(Ok(frame)) => {
                        if let Ok(data) = frame.into_data() {
                            if !data.is_empty() {
                                for chunk in data.chunks(MAX_STREAM_CHUNK_SIZE) {
                                    encode_stream_frame_into(
                                        &mut msg_buf,
                                        seq,
                                        STREAM_FLAG_DATA | sse_bit,
                                        &stream_id,
                                        chunk,
                                    );
                                    write_zap_frame(&mut tls, &mut wbuf, &msg_buf).await?;
                                    seq += 1;
                                }
                            }
                        }
                    }
                    Some(Err(e)) => {
                        let msg = e.to_string();
                        encode_stream_frame_into(
                            &mut msg_buf,
                            seq,
                            STREAM_FLAG_CANCEL | STREAM_FLAG_END | sse_bit,
                            &stream_id,
                            msg.as_bytes(),
                        );
                        let _ = write_zap_frame(&mut tls, &mut wbuf, &msg_buf).await;
                        return Err(format!("engine-zap: response stream error: {e}"));
                    }
                    None => {
                        encode_stream_frame_into(
                            &mut msg_buf,
                            seq,
                            STREAM_FLAG_END | sse_bit,
                            &stream_id,
                            &[],
                        );
                        write_zap_frame(&mut tls, &mut wbuf, &msg_buf).await?;
                        break;
                    }
                }
            }
        } else {
            let body_bytes = match to_bytes(body, MAX_FRAME_SIZE).await {
                Ok(b) => b,
                Err(e) => {
                    warn!("engine-zap: unary response body read error: {e}");
                    let err_payload = format!(r#"{{"error":"response body error: {e}"}}"#);
                    encode_op_response_into(
                        &mut msg_buf,
                        502,
                        0,
                        &[("content-type", "application/json")],
                        err_payload.as_bytes(),
                    );
                    write_zap_frame(&mut tls, &mut wbuf, &msg_buf).await?;
                    requests_served.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
            };

            encode_op_response_into(&mut msg_buf, status, 0, &hdr_refs, &body_bytes);
            write_zap_frame(&mut tls, &mut wbuf, &msg_buf).await?;
        }

        requests_served.fetch_add(1, Ordering::Relaxed);
    }

    let _ = tls.shutdown().await;
    Ok(())
}

// ── Native Binary WebSocket Streaming (`/v1/ws`) ───────────────────────────────

/// Attaches the native binary WebSocket endpoint (`/v1/ws`) to an already-built
/// API `Router`, dispatching binary ZAP `OpRequest` (`0x82`) messages in-process
/// into `api_router` without self-recursion.
pub fn with_binary_ws(api_router: Router) -> Router {
    let dispatch_router = api_router.clone();
    let ws_router = Router::new()
        .route(crate::route_registry::WS_ROUTE.path, get(ws_handler))
        .with_state(dispatch_router);
    api_router.merge(ws_router)
}

/// Axum WebSocket upgrade handler for `/v1/ws`.
///
/// Accepts raw binary ZAP `OpRequest` (`0x82`) frames over `Message::Binary` and
/// streams back raw binary `OpResponse` (`0x83`) + `StreamFrame` (`0x84`) chunks
/// directly over `Message::Binary` (zero UTF-8 SSE serialization).
pub async fn ws_handler(
    ws: WebSocketUpgrade,
    headers: HeaderMap,
    State(app): State<Router>,
) -> impl IntoResponse {
    let mut upgrade_auth = Vec::new();
    for key in ["authorization", "x-api-key"] {
        if let Some(val) = headers.get(key).and_then(|v| v.to_str().ok()) {
            upgrade_auth.push((key.to_string(), val.to_string()));
        }
    }
    ws.on_upgrade(move |socket| handle_ws_connection(socket, app, upgrade_auth))
}

async fn handle_ws_connection(
    mut socket: WebSocket,
    app: Router,
    upgrade_auth: Vec<(String, String)>,
) {
    let mut msg_buf = Vec::with_capacity(4096);

    while let Some(incoming) = socket.recv().await {
        let msg = match incoming {
            Ok(m) => m,
            Err(_) => break,
        };

        match msg {
            Message::Binary(raw) => {
                if handle_ws_binary_request(&mut socket, &app, &upgrade_auth, &raw, &mut msg_buf)
                    .await
                    .is_err()
                {
                    break;
                }
            }
            Message::Text(_) => {
                encode_op_response_into(
                    &mut msg_buf,
                    415,
                    0,
                    &[("content-type", "application/json")],
                    br#"{"error":"binary ZAP OpRequest (0x82) frame required over /v1/ws"}"#,
                );
                if socket
                    .send(Message::Binary(Bytes::copy_from_slice(&msg_buf)))
                    .await
                    .is_err()
                {
                    break;
                }
            }
            Message::Ping(payload) => {
                if socket.send(Message::Pong(payload)).await.is_err() {
                    break;
                }
            }
            Message::Pong(_) => {}
            Message::Close(_) => break,
        }
    }
}

async fn handle_ws_binary_request(
    socket: &mut WebSocket,
    app: &Router,
    upgrade_auth: &[(String, String)],
    raw: &[u8],
    msg_buf: &mut Vec<u8>,
) -> Result<(), ()> {
    let req = match decode_op_request(raw) {
        Ok(r) => r,
        Err(e) => {
            let err_json = format!(r#"{{"error":"invalid ZAP OpRequest: {e}"}}"#);
            encode_op_response_into(
                msg_buf,
                400,
                0,
                &[("content-type", "application/json")],
                err_json.as_bytes(),
            );
            return socket
                .send(Message::Binary(Bytes::copy_from_slice(msg_buf)))
                .await
                .map_err(|_| ());
        }
    };

    let stream_id = req.stream_id.to_string();
    let req_edge_flags = req.edge_flags;

    let http_req = match build_http_request(&req, upgrade_auth) {
        Ok(r) => r,
        Err((status, err_json)) => {
            encode_op_response_into(
                msg_buf,
                status,
                0,
                &[("content-type", "application/json")],
                err_json.as_bytes(),
            );
            return socket
                .send(Message::Binary(Bytes::copy_from_slice(msg_buf)))
                .await
                .map_err(|_| ());
        }
    };

    let resp = match app.clone().oneshot(http_req).await {
        Ok(r) => r,
        Err(infallible) => match infallible {},
    };

    let status = u32::from(resp.status().as_u16());
    let resp_headers = collect_response_headers(resp.headers());
    let hdr_refs: Vec<(&str, &str)> = resp_headers
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let is_sse = response_is_sse(&resp_headers);
    let mut body = resp.into_body();

    if should_stream_response(req_edge_flags, is_sse, &body) {
        encode_op_response_into(msg_buf, status, EDGE_FLAG_STREAMING, &hdr_refs, &[]);
        socket
            .send(Message::Binary(Bytes::copy_from_slice(msg_buf)))
            .await
            .map_err(|_| ())?;

        let sse_bit = if is_sse { STREAM_FLAG_SSE } else { 0 };
        let mut seq: u64 = 0;

        loop {
            tokio::select! {
                client_msg = socket.recv() => {
                    match client_msg {
                        Some(Ok(Message::Binary(cancel_raw))) => {
                            if let Ok(sf) = decode_stream_frame(&cancel_raw) {
                                if (sf.flags & STREAM_FLAG_CANCEL) != 0 {
                                    encode_stream_frame_into(
                                        msg_buf,
                                        seq,
                                        STREAM_FLAG_CANCEL | STREAM_FLAG_END | sse_bit,
                                        &stream_id,
                                        &[],
                                    );
                                    let _ = socket
                                        .send(Message::Binary(Bytes::copy_from_slice(msg_buf)))
                                        .await;
                                    return Ok(());
                                }
                            }
                        }
                        Some(Ok(Message::Ping(p))) => {
                            socket.send(Message::Pong(p)).await.map_err(|_| ())?;
                        }
                        Some(Ok(Message::Pong(_))) => {}
                        Some(Ok(Message::Close(_))) | Some(Err(_)) | None => return Err(()),
                        Some(Ok(Message::Text(_))) => {}
                    }
                }
                next_frame = body.frame() => {
                    match next_frame {
                        Some(Ok(frame)) => {
                            if let Ok(data) = frame.into_data() {
                                if !data.is_empty() {
                                    for chunk in data.chunks(MAX_STREAM_CHUNK_SIZE) {
                                        encode_stream_frame_into(
                                            msg_buf,
                                            seq,
                                            STREAM_FLAG_DATA | sse_bit,
                                            &stream_id,
                                            chunk,
                                        );
                                        socket
                                            .send(Message::Binary(Bytes::copy_from_slice(msg_buf)))
                                            .await
                                            .map_err(|_| ())?;
                                        seq += 1;
                                    }
                                }
                            }
                        }
                        Some(Err(e)) => {
                            let err_msg = e.to_string();
                            encode_stream_frame_into(
                                msg_buf,
                                seq,
                                STREAM_FLAG_CANCEL | STREAM_FLAG_END | sse_bit,
                                &stream_id,
                                err_msg.as_bytes(),
                            );
                            let _ = socket
                                .send(Message::Binary(Bytes::copy_from_slice(msg_buf)))
                                .await;
                            return Err(());
                        }
                        None => {
                            encode_stream_frame_into(
                                msg_buf,
                                seq,
                                STREAM_FLAG_END | sse_bit,
                                &stream_id,
                                &[],
                            );
                            socket
                                .send(Message::Binary(Bytes::copy_from_slice(msg_buf)))
                                .await
                                .map_err(|_| ())?;
                            break;
                        }
                    }
                }
            }
        }
    } else {
        let body_bytes = match to_bytes(body, MAX_FRAME_SIZE).await {
            Ok(b) => b,
            Err(e) => {
                let err_payload = format!(r#"{{"error":"response body error: {e}"}}"#);
                encode_op_response_into(
                    msg_buf,
                    502,
                    0,
                    &[("content-type", "application/json")],
                    err_payload.as_bytes(),
                );
                return socket
                    .send(Message::Binary(Bytes::copy_from_slice(msg_buf)))
                    .await
                    .map_err(|_| ());
            }
        };

        encode_op_response_into(msg_buf, status, 0, &hdr_refs, &body_bytes);
        socket
            .send(Message::Binary(Bytes::copy_from_slice(msg_buf)))
            .await
            .map_err(|_| ())?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::StatusCode;
    use axum::response::Response;
    use axum::routing::post;
    use axum::Json;
    use base64::engine::general_purpose::STANDARD as B64;
    use base64::Engine as _;
    use futures_util::{SinkExt, StreamExt};
    use ml_dsa::{MlDsa65, Seed, SigningKey};
    use rustls_pki_types::ServerName;
    use serde_json::{json, Value};
    use sha2::{Digest, Sha256};
    use tokio::sync::mpsc;

    // Exact golden wire bytes emitted by Go `lux.network/zap` + `edge.BuildOpRequest` /
    // `edge.BuildOpResponse` / `BuildStreamFrameBytes` (identical to `hanzoai/node` `chain_native_zap.rs`).
    const GOLDEN_OP_REQ_HEX: &str = "5a4150000200008210000000e400000001000000030000002a0000000000000030000000140000003c00000005000000390000000900000000000000000000003200000037000000610000003b000000504f5354202f76312f636861696e2f432f72706368616e7a6f696e67726573732d3002000c00436f6e74656e742d5479706510006170706c69636174696f6e2f6a736f6e0c00582d526571756573742d496405007265712d317b226a736f6e727063223a22322e30222c226964223a312c226d6574686f64223a226574685f636861696e4964222c22706172616d73223a5b5d7d";
    const GOLDEN_OP_REQ_EMPTY_HEX: &str = "5a41500002000082100000006000000000000000000000000000000000000000300000000e0000000000000000000000000000000000000000000000000000001e000000020000000000000000000000474554202f76312f6865616c74680000";
    const GOLDEN_OP_RESP_HEX: &str = "5a415000020000831000000075000000c80000000000000010000000220000002a0000002b00000001000c00436f6e74656e742d5479706510006170706c69636174696f6e2f6a736f6e7b226a736f6e727063223a22322e30222c226964223a312c22726573756c74223a2230783137383731227d";
    const GOLDEN_OP_RESP_EMPTY_HEX: &str =
        "5a41500002000083100000002a000000cc00000000000000100000000200000000000000000000000000";
    const GOLDEN_STREAM_FRAME_DATA_HEX: &str = "5a4150000200008410000000380000000700000000000000090000000000000010000000030000000b00000005000000732d3168656c6c6f";
    const GOLDEN_STREAM_FRAME_END_HEX: &str = "5a4150000200008410000000330000000800000000000000020000000000000010000000030000000000000000000000732d31";

    // ── Ephemeral Pure-PQ ML-DSA-65 X.509 PKI Generator (Pure Rust, zero external tools) ──

    fn der_len(len: usize) -> Vec<u8> {
        if len < 0x80 {
            vec![len as u8]
        } else if len <= 0xFF {
            vec![0x81, len as u8]
        } else if len <= 0xFFFF {
            vec![0x82, (len >> 8) as u8, (len & 0xFF) as u8]
        } else {
            vec![
                0x83,
                ((len >> 16) & 0xFF) as u8,
                ((len >> 8) & 0xFF) as u8,
                (len & 0xFF) as u8,
            ]
        }
    }

    fn der_tlv(tag: u8, content: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(1 + 4 + content.len());
        out.push(tag);
        out.extend_from_slice(&der_len(content.len()));
        out.extend_from_slice(content);
        out
    }

    fn der_seq(parts: &[Vec<u8>]) -> Vec<u8> {
        let mut inner = Vec::new();
        for p in parts {
            inner.extend_from_slice(p);
        }
        der_tlv(0x30, &inner)
    }

    fn der_set(parts: &[Vec<u8>]) -> Vec<u8> {
        let mut inner = Vec::new();
        for p in parts {
            inner.extend_from_slice(p);
        }
        der_tlv(0x31, &inner)
    }

    fn der_int(v: u64) -> Vec<u8> {
        let bytes = v.to_be_bytes();
        let mut start = 0;
        while start < 7 && bytes[start] == 0 {
            start += 1;
        }
        let mut slice = bytes[start..].to_vec();
        if slice[0] & 0x80 != 0 {
            slice.insert(0, 0);
        }
        der_tlv(0x02, &slice)
    }

    fn der_bit_string(bytes: &[u8]) -> Vec<u8> {
        let mut content = Vec::with_capacity(1 + bytes.len());
        content.push(0);
        content.extend_from_slice(bytes);
        der_tlv(0x03, &content)
    }

    /// OID 2.16.840.1.101.3.4.3.18 (`id-ml-dsa-65`).
    fn der_mldsa65_alg_id() -> Vec<u8> {
        let oid = der_tlv(
            0x06,
            &[0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x03, 0x12],
        );
        der_seq(&[oid])
    }

    fn der_cn_name(cn: &str) -> Vec<u8> {
        let oid_cn = der_tlv(0x06, &[0x55, 0x04, 0x03]);
        let val = der_tlv(0x0C, cn.as_bytes());
        der_seq(&[der_set(&[der_seq(&[oid_cn, val])])])
    }

    fn der_validity() -> Vec<u8> {
        let nb = der_tlv(0x17, b"250101000000Z");
        let na = der_tlv(0x17, b"350101000000Z");
        der_seq(&[nb, na])
    }

    fn der_ext(oid_bytes: &[u8], critical: bool, ext_val: &[u8]) -> Vec<u8> {
        let mut parts = vec![der_tlv(0x06, oid_bytes)];
        if critical {
            parts.push(der_tlv(0x01, &[0xFF]));
        }
        parts.push(der_tlv(0x04, ext_val));
        der_seq(&parts)
    }

    fn pem_encode(label: &str, der: &[u8]) -> String {
        let b64 = B64.encode(der);
        let mut out = format!("-----BEGIN {label}-----\n");
        for chunk in b64.as_bytes().chunks(64) {
            out.push_str(std::str::from_utf8(chunk).unwrap());
            out.push('\n');
        }
        out.push_str(&format!("-----END {label}-----\n"));
        out
    }

    fn mldsa65_pkcs8_pem(seed: &[u8; 32]) -> String {
        let seed_choice = der_tlv(0x80, seed);
        let pkcs8 = der_seq(&[
            der_int(0),
            der_mldsa65_alg_id(),
            der_tlv(0x04, &seed_choice),
        ]);
        pem_encode("PRIVATE KEY", &pkcs8)
    }

    fn mldsa65_x509_pem(
        serial: u64,
        issuer_cn: &str,
        subject_cn: &str,
        subject_pub_raw: &[u8],
        signer_seed: &[u8; 32],
        is_ca: bool,
        san_dns: &[&str],
    ) -> String {
        let spki = der_seq(&[der_mldsa65_alg_id(), der_bit_string(subject_pub_raw)]);

        let mut exts = Vec::new();
        if is_ca {
            let bc = der_seq(&[der_tlv(0x01, &[0xFF])]);
            exts.push(der_ext(&[0x55, 0x1D, 0x13], true, &bc));
            let ku = der_tlv(0x03, &[0x01, 0x06]);
            exts.push(der_ext(&[0x55, 0x1D, 0x0F], true, &ku));
        } else {
            let bc = der_seq(&[]);
            exts.push(der_ext(&[0x55, 0x1D, 0x13], true, &bc));
            let ku = der_tlv(0x03, &[0x07, 0x80]);
            exts.push(der_ext(&[0x55, 0x1D, 0x0F], true, &ku));
            let eku = der_seq(&[
                der_tlv(0x06, &[0x2B, 0x06, 0x01, 0x05, 0x05, 0x07, 0x03, 0x01]),
                der_tlv(0x06, &[0x2B, 0x06, 0x01, 0x05, 0x05, 0x07, 0x03, 0x02]),
            ]);
            exts.push(der_ext(&[0x55, 0x1D, 0x25], false, &eku));
            if !san_dns.is_empty() {
                let mut names = Vec::new();
                for dns in san_dns {
                    names.push(der_tlv(0x82, dns.as_bytes()));
                }
                names.push(der_tlv(0x87, &[127, 0, 0, 1]));
                let san = der_seq(&names);
                exts.push(der_ext(&[0x55, 0x1D, 0x11], false, &san));
            }
        }

        let tbs = der_seq(&[
            der_tlv(0xA0, &der_int(2)),
            der_int(serial),
            der_mldsa65_alg_id(),
            der_cn_name(issuer_cn),
            der_validity(),
            der_cn_name(subject_cn),
            spki,
            der_tlv(0xA3, &der_seq(&exts)),
        ]);

        let sk = SigningKey::<MlDsa65>::from_seed(&Seed::from(*signer_seed));
        let sig = sk.expanded_key().sign_deterministic(&tbs, &[]).unwrap();
        let cert_der = der_seq(&[
            tbs,
            der_mldsa65_alg_id(),
            der_bit_string(sig.encode().as_slice()),
        ]);
        pem_encode("CERTIFICATE", &cert_der)
    }

    struct EphemeralPurePqPki {
        ca_cert_pem: String,
        server_cert_pem: String,
        server_key_pem: String,
        client_cert_pem: String,
        client_key_pem: String,
    }

    fn generate_ephemeral_pure_pq_pki(tag: &str) -> EphemeralPurePqPki {
        let ca_seed: [u8; 32] =
            Sha256::digest(format!("test-engine-pq-ca-{tag}").as_bytes()).into();
        let srv_seed: [u8; 32] =
            Sha256::digest(format!("test-engine-pq-server-{tag}").as_bytes()).into();
        let cli_seed: [u8; 32] =
            Sha256::digest(format!("test-engine-pq-client-{tag}").as_bytes()).into();
        let ca_cn = format!("hanzo-engine-test-ca-{tag}");

        let ca_pub = SigningKey::<MlDsa65>::from_seed(&Seed::from(ca_seed))
            .expanded_key()
            .verifying_key()
            .encode()
            .as_slice()
            .to_vec();
        let srv_pub = SigningKey::<MlDsa65>::from_seed(&Seed::from(srv_seed))
            .expanded_key()
            .verifying_key()
            .encode()
            .as_slice()
            .to_vec();
        let cli_pub = SigningKey::<MlDsa65>::from_seed(&Seed::from(cli_seed))
            .expanded_key()
            .verifying_key()
            .encode()
            .as_slice()
            .to_vec();

        EphemeralPurePqPki {
            ca_cert_pem: mldsa65_x509_pem(1, &ca_cn, &ca_cn, &ca_pub, &ca_seed, true, &[]),
            server_cert_pem: mldsa65_x509_pem(
                2,
                &ca_cn,
                "localhost",
                &srv_pub,
                &ca_seed,
                false,
                &["localhost", "engine.hanzo.zt"],
            ),
            server_key_pem: mldsa65_pkcs8_pem(&srv_seed),
            client_cert_pem: mldsa65_x509_pem(
                3,
                &ca_cn,
                "engine-zap-client",
                &cli_pub,
                &ca_seed,
                false,
                &["engine-zap-client", "localhost"],
            ),
            client_key_pem: mldsa65_pkcs8_pem(&cli_seed),
        }
    }

    fn load_ca_store(ca_pem: &str) -> RootCertStore {
        let mut roots = RootCertStore::empty();
        for item in CertificateDer::pem_slice_iter(ca_pem.as_bytes()) {
            roots.add(item.unwrap()).unwrap();
        }
        roots
    }

    fn load_cert_key(
        cert_pem: &str,
        key_pem: &str,
    ) -> (Vec<CertificateDer<'static>>, PrivateKeyDer<'static>) {
        let certs: Vec<_> = CertificateDer::pem_slice_iter(cert_pem.as_bytes())
            .map(|r| r.unwrap())
            .collect();
        let key = PrivateKeyDer::from_pem_slice(key_pem.as_bytes()).unwrap();
        (certs, key)
    }

    #[test]
    fn golden_wire_bytes_match_go_and_node_0x82_0x83_0x84() {
        let req_bytes = encode_op_request(
            true,
            0x3,
            42,
            "POST /v1/chain/C/rpc",
            "hanzo",
            "ingress-0",
            "",
            &[
                ("Content-Type", "application/json"),
                ("X-Request-Id", "req-1"),
            ],
            br#"{"jsonrpc":"2.0","id":1,"method":"eth_chainId","params":[]}"#,
        );
        assert_eq!(
            hex::encode(&req_bytes),
            GOLDEN_OP_REQ_HEX,
            "OpRequest (0x82) wire bytes must match Go & hanzoai/node byte-for-byte"
        );

        let golden = hex::decode(GOLDEN_OP_REQ_HEX).unwrap();
        let req_view = decode_op_request(&golden).unwrap();
        assert!(req_view.is_admin);
        assert_eq!(req_view.edge_flags, 0x3);
        assert_eq!(req_view.permissions, 42);
        assert_eq!(req_view.op_id, "POST /v1/chain/C/rpc");
        assert_eq!(req_view.tenant_id, "hanzo");
        assert_eq!(req_view.user_id, "ingress-0");
        assert_eq!(req_view.stream_id, "");
        assert_eq!(
            req_view.headers().unwrap(),
            vec![
                ("Content-Type", "application/json"),
                ("X-Request-Id", "req-1"),
            ]
        );
        assert_eq!(
            req_view.payload,
            br#"{"jsonrpc":"2.0","id":1,"method":"eth_chainId","params":[]}"#
        );

        let req_empty = encode_op_request(false, 0, 0, "GET /v1/health", "", "", "", &[], &[]);
        assert_eq!(hex::encode(&req_empty), GOLDEN_OP_REQ_EMPTY_HEX);

        let resp_bytes = encode_op_response(
            200,
            0,
            &[("Content-Type", "application/json")],
            br#"{"jsonrpc":"2.0","id":1,"result":"0x17871"}"#,
        );
        assert_eq!(hex::encode(&resp_bytes), GOLDEN_OP_RESP_HEX);
        let golden = hex::decode(GOLDEN_OP_RESP_HEX).unwrap();
        let resp_view = decode_op_response(&golden).unwrap();
        assert_eq!(resp_view.status, 200);
        assert_eq!(resp_view.edge_flags, 0);
        assert_eq!(
            resp_view.headers().unwrap(),
            vec![("Content-Type", "application/json")]
        );
        assert_eq!(
            resp_view.payload,
            br#"{"jsonrpc":"2.0","id":1,"result":"0x17871"}"#
        );

        let resp_empty = encode_op_response(204, 0, &[], &[]);
        assert_eq!(hex::encode(&resp_empty), GOLDEN_OP_RESP_EMPTY_HEX);

        // StreamFrame (0x84) data + end golden wire bytes matching Go `BuildStreamFrameBytes`.
        let sf_data = encode_stream_frame(7, STREAM_FLAG_DATA | STREAM_FLAG_SSE, "s-1", b"hello");
        assert_eq!(
            hex::encode(&sf_data),
            GOLDEN_STREAM_FRAME_DATA_HEX,
            "StreamFrame (0x84) data wire bytes must match Go zap_transport.go byte-for-byte"
        );
        let sf_view = decode_stream_frame(&sf_data).unwrap();
        assert_eq!(sf_view.seq, 7);
        assert_eq!(sf_view.flags, STREAM_FLAG_DATA | STREAM_FLAG_SSE);
        assert_eq!(sf_view.stream_id, "s-1");
        assert_eq!(sf_view.data, b"hello");

        let sf_end = encode_stream_frame(8, STREAM_FLAG_END, "s-1", &[]);
        assert_eq!(
            hex::encode(&sf_end),
            GOLDEN_STREAM_FRAME_END_HEX,
            "StreamFrame (0x84) terminal end wire bytes must match Go byte-for-byte"
        );
        let sf_end_view = decode_stream_frame(&sf_end).unwrap();
        assert_eq!(sf_end_view.seq, 8);
        assert_eq!(sf_end_view.flags, STREAM_FLAG_END);
        assert_eq!(sf_end_view.stream_id, "s-1");
        assert!(sf_end_view.data.is_empty());
    }

    #[test]
    fn rejects_malformed_zap_messages_and_wrong_msg_type() {
        assert!(decode_op_request(&[]).is_err());
        assert!(decode_op_request(b"HTTP/1.1 200 OK\r\n").is_err());

        let resp = encode_op_response(200, 0, &[], b"{}");
        assert!(decode_op_request(&resp).is_err());
        assert!(decode_stream_frame(&resp).is_err());

        let sf = encode_stream_frame(0, STREAM_FLAG_END, "s-1", &[]);
        assert!(decode_op_request(&sf).is_err());
        assert!(decode_op_response(&sf).is_err());

        let mut bad_ver = encode_op_request(false, 0, 0, "GET /v1/models", "", "", "", &[], &[]);
        bad_ver[4..6].copy_from_slice(&3u16.to_le_bytes());
        assert!(decode_op_request(&bad_ver).is_err());

        let mut bad_ptr = encode_op_request(false, 0, 0, "GET /v1/models", "", "", "", &[], &[]);
        let op_slot = ZAP_HEADER_SIZE + OP_REQ_OP_ID;
        bad_ptr[op_slot..op_slot + 4].copy_from_slice(&99999u32.to_le_bytes());
        assert!(decode_op_request(&bad_ptr).is_err());
    }

    #[test]
    fn config_discovery_defaults_to_36901_and_fails_closed_when_explicit_without_certs() {
        let dir = tempfile::tempdir().unwrap();
        let tls_dir = dir.path().join("pq-zap-tls");
        std::fs::create_dir_all(&tls_dir).unwrap();

        // Explicit --zap-addr or HANZO_ZAP_ADDR without certs -> MUST fail closed!
        let mut no_cert_env = HashMap::new();
        no_cert_env.insert("HANZO_ZAP_ADDR".into(), "127.0.0.1:36901".into());
        // Point explicit cert env vars at nonexistent paths so host /etc/hanzo/pq-zap-tls cannot mask the test.
        no_cert_env.insert(
            "HANZO_ZAP_TLS_CERT".into(),
            dir.path()
                .join("missing.crt")
                .to_string_lossy()
                .into_owned(),
        );
        no_cert_env.insert(
            "HANZO_ZAP_TLS_KEY".into(),
            dir.path()
                .join("missing.key")
                .to_string_lossy()
                .into_owned(),
        );
        no_cert_env.insert(
            "HANZO_ZAP_TLS_CA".into(),
            dir.path().join("missing.ca").to_string_lossy().into_owned(),
        );
        assert!(
            EngineZapConfig::resolve(None, &no_cert_env, Some(dir.path())).is_err(),
            "explicit HANZO_ZAP_ADDR without Pure-PQ certs MUST fail closed"
        );
        assert!(
            EngineZapConfig::resolve(Some("127.0.0.1:36901"), &no_cert_env, Some(dir.path()))
                .is_err(),
            "explicit --zap-addr without Pure-PQ certs MUST fail closed"
        );

        // Unset addr without certs -> cleanly skipped (never falls back to plaintext).
        no_cert_env.remove("HANZO_ZAP_ADDR");
        assert_eq!(
            EngineZapConfig::resolve(None, &no_cert_env, Some(dir.path())).unwrap(),
            None
        );

        // Populate certs in HANZO_PQ_TLS_DIR -> auto-enables default 0.0.0.0:36901.
        std::fs::write(tls_dir.join("tls.crt"), "dummy-cert").unwrap();
        std::fs::write(tls_dir.join("tls.key"), "dummy-key").unwrap();
        std::fs::write(tls_dir.join("ca.crt"), "dummy-ca").unwrap();

        let mut env_dir = HashMap::new();
        env_dir.insert(
            "HANZO_PQ_TLS_DIR".into(),
            tls_dir.to_string_lossy().into_owned(),
        );
        let cfg = EngineZapConfig::resolve(None, &env_dir, Some(dir.path()))
            .unwrap()
            .expect("auto-enabled with HANZO_PQ_TLS_DIR");
        assert_eq!(cfg.listen, "0.0.0.0:36901".parse::<SocketAddr>().unwrap());
        assert!(!cfg.explicit);
        assert!(cfg.tls.require_client_cert);
        assert_eq!(cfg.tls.cert_path, Some(tls_dir.join("tls.crt")));
        assert_eq!(cfg.tls.key_path, Some(tls_dir.join("tls.key")));
        assert_eq!(cfg.tls.ca_path, Some(tls_dir.join("ca.crt")));

        // Explicit CLI --zap-addr overrides default port and marks explicit = true.
        let cfg_cli = EngineZapConfig::resolve(Some("127.0.0.1:37000"), &env_dir, Some(dir.path()))
            .unwrap()
            .expect("explicit cli addr");
        assert_eq!(
            cfg_cli.listen,
            "127.0.0.1:37000".parse::<SocketAddr>().unwrap()
        );
        assert!(cfg_cli.explicit);

        // Explicit disable overrides present certs.
        assert_eq!(
            EngineZapConfig::resolve(Some("off"), &env_dir, Some(dir.path())).unwrap(),
            None
        );
    }

    #[test]
    fn refuses_classical_p256_server_key_at_acceptor_build_time() {
        let pki = generate_ephemeral_pure_pq_pki("p256-reject");
        let p256_pkcs8 = ring_crypto::signature::EcdsaKeyPair::generate_pkcs8(
            &ring_crypto::signature::ECDSA_P256_SHA256_ASN1_SIGNING,
            &ring_crypto::rand::SystemRandom::new(),
        )
        .unwrap();
        let p256_key_pem = pem_encode("PRIVATE KEY", p256_pkcs8.as_ref());

        let p256_tls = PurePqTlsConfig {
            require_client_cert: true,
            cert_pem: Some(pki.server_cert_pem),
            key_pem: Some(p256_key_pem),
            ca_pem: Some(pki.ca_cert_pem),
            ..Default::default()
        };
        let err = build_pure_pq_server_acceptor(&p256_tls)
            .err()
            .expect("NIST P-256 server key MUST be rejected");
        assert!(
            err.contains("ML-DSA") || err.contains("forbidden"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn pure_pq_mtls_unary_streaming_0x84_and_fail_closed_rejections() {
        let pki = generate_ephemeral_pure_pq_pki("engine-zap-v1");
        let untrusted_pki = generate_ephemeral_pure_pq_pki("engine-zap-untrusted");

        let (chunk_tx, chunk_rx) = mpsc::channel::<Bytes>(4);
        let chunk_rx = Arc::new(tokio::sync::Mutex::new(Some(chunk_rx)));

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
                    let org = headers
                        .get("x-org-id")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("")
                        .to_string();
                    Json(json!({
                        "model": body["model"],
                        "auth_seen": auth,
                        "org_seen": org,
                        "in_process": true
                    }))
                }),
            )
            .route(
                "/v1/stream",
                post(move || {
                    let rx_slot = chunk_rx.clone();
                    async move {
                        let rx = rx_slot.lock().await.take().expect("stream called once");
                        let stream = futures_util::stream::unfold(rx, |mut rx| async move {
                            rx.recv()
                                .await
                                .map(|b| (Ok::<Bytes, std::io::Error>(b), rx))
                        });
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "application/octet-stream")
                            .body(Body::from_stream(stream))
                            .unwrap()
                    }
                }),
            );

        let srv_cfg = EngineZapConfig {
            listen: "127.0.0.1:0".parse().unwrap(),
            tls: PurePqTlsConfig {
                require_client_cert: true,
                cert_pem: Some(pki.server_cert_pem.clone()),
                key_pem: Some(pki.server_key_pem.clone()),
                ca_pem: Some(pki.ca_cert_pem.clone()),
                ..Default::default()
            },
            explicit: true,
        };
        let handle = EngineZapServer::serve(srv_cfg, app)
            .await
            .expect("start Pure-PQ engine ZAP server");
        let addr = handle.listen_addr();

        // 1. Valid Pure-PQ mTLS 1.3 client (ML-KEM-1024 + ML-DSA-65 client cert, zero ALPN).
        let cli_tls = PurePqTlsConfig {
            require_client_cert: true,
            cert_pem: Some(pki.client_cert_pem.clone()),
            key_pem: Some(pki.client_key_pem.clone()),
            ca_pem: Some(pki.ca_cert_pem.clone()),
            ..Default::default()
        };
        let connector = build_pure_pq_client_connector(&cli_tls).unwrap();
        let tcp = TcpStream::connect(addr).await.unwrap();
        let mut tls_stream = connector
            .connect(ServerName::try_from("localhost").unwrap(), tcp)
            .await
            .expect("Pure-PQ ML-KEM-1024 + ML-DSA-65 mTLS handshake must succeed");

        let (_, conn) = tls_stream.get_ref();
        assert_eq!(conn.protocol_version(), Some(ProtocolVersion::TLSv1_3));
        assert_eq!(
            conn.negotiated_key_exchange_group().unwrap().name(),
            NamedGroup::MLKEM1024
        );
        assert_eq!(
            conn.alpn_protocol(),
            None,
            "native PQ ZAP must negotiate zero ALPN"
        );

        let mut wbuf = Vec::new();
        let mut rbuf = Vec::new();

        // 1a. Unary GET /v1/models
        let req1 = encode_op_request(false, 0, 0, "GET /v1/models", "hanzo", "", "", &[], &[]);
        write_zap_frame(&mut tls_stream, &mut wbuf, &req1)
            .await
            .unwrap();
        assert!(read_zap_frame(&mut tls_stream, &mut rbuf).await.unwrap());
        let resp1 = decode_op_response(&rbuf).unwrap();
        assert_eq!(resp1.status, 200);
        assert_eq!(resp1.edge_flags & EDGE_FLAG_STREAMING, 0);
        let j1: Value = serde_json::from_slice(resp1.payload).unwrap();
        assert_eq!(j1["data"][0]["id"], json!("zen7"));

        // 1b. Zero-buffered binary streaming POST /v1/stream -> OpResponse(EdgeFlagStreaming) + 0x84 chunks!
        let req_stream = encode_op_request(
            false,
            EDGE_FLAG_STREAMING,
            0,
            "POST /v1/stream",
            "hanzo",
            "",
            "s-42",
            &[],
            b"{}",
        );
        write_zap_frame(&mut tls_stream, &mut wbuf, &req_stream)
            .await
            .unwrap();

        // Server sends OpResponse(EdgeFlagStreaming) immediately before any body chunk arrives!
        assert!(read_zap_frame(&mut tls_stream, &mut rbuf).await.unwrap());
        let sresp = decode_op_response(&rbuf).unwrap();
        assert_eq!(sresp.status, 200);
        assert_ne!(sresp.edge_flags & EDGE_FLAG_STREAMING, 0);
        assert!(sresp.payload.is_empty());

        // Emit raw non-UTF-8 binary chunk #0 and verify it arrives BEFORE chunk #1 is produced!
        let raw_bin_0: &[u8] = &[0x00, 0xFF, 0xFE, 0x42];
        chunk_tx.send(Bytes::from_static(raw_bin_0)).await.unwrap();
        assert!(read_zap_frame(&mut tls_stream, &mut rbuf).await.unwrap());
        let f0 = decode_stream_frame(&rbuf).unwrap();
        assert_eq!(f0.seq, 0);
        assert_eq!(f0.stream_id, "s-42");
        assert_ne!(f0.flags & STREAM_FLAG_DATA, 0);
        assert_eq!(f0.flags & STREAM_FLAG_END, 0);
        assert_eq!(f0.data, raw_bin_0);

        // Emit chunk #1 and close stream -> verify chunk #1 + terminal END frame.
        chunk_tx.send(Bytes::from_static(b"tok-1")).await.unwrap();
        drop(chunk_tx);

        assert!(read_zap_frame(&mut tls_stream, &mut rbuf).await.unwrap());
        let f1 = decode_stream_frame(&rbuf).unwrap();
        assert_eq!(f1.seq, 1);
        assert_eq!(f1.data, b"tok-1");

        assert!(read_zap_frame(&mut tls_stream, &mut rbuf).await.unwrap());
        let f_end = decode_stream_frame(&rbuf).unwrap();
        assert_eq!(f_end.seq, 2);
        assert_ne!(f_end.flags & STREAM_FLAG_END, 0);
        assert!(f_end.data.is_empty());

        // 1c. Reuse the SAME persistent Pure-PQ connection after streaming finishes!
        let req2 = encode_op_request(
            false,
            0,
            0,
            "POST /v1/chat/completions",
            "org-pq",
            "user-1",
            "",
            &[("Authorization", "Bearer sk-pq-zap")],
            br#"{"model":"zen7-35b"}"#,
        );
        write_zap_frame(&mut tls_stream, &mut wbuf, &req2)
            .await
            .unwrap();
        assert!(read_zap_frame(&mut tls_stream, &mut rbuf).await.unwrap());
        let resp2 = decode_op_response(&rbuf).unwrap();
        assert_eq!(resp2.status, 200);
        let j2: Value = serde_json::from_slice(resp2.payload).unwrap();
        assert_eq!(j2["model"], json!("zen7-35b"));
        assert_eq!(j2["auth_seen"], json!("Bearer sk-pq-zap"));
        assert_eq!(j2["org_seen"], json!("org-pq"));

        drop(tls_stream);
        assert_eq!(handle.requests_served(), 3);

        // 2. Negative: NIST P-256, X25519, and hybrid X25519MLKEM768 MUST ALL BE REJECTED!
        let (cli_certs, cli_key) = load_cert_key(&pki.client_cert_pem, &pki.client_key_pem);
        for (label, kx_group) in [
            ("SECP256R1", rustls::crypto::aws_lc_rs::kx_group::SECP256R1),
            ("X25519", rustls::crypto::aws_lc_rs::kx_group::X25519),
            (
                "X25519MLKEM768",
                rustls::crypto::aws_lc_rs::kx_group::X25519MLKEM768,
            ),
        ] {
            let provider = Arc::new(CryptoProvider {
                kx_groups: vec![kx_group],
                ..rustls::crypto::aws_lc_rs::default_provider()
            });
            let ccfg = rustls::ClientConfig::builder_with_provider(provider)
                .with_protocol_versions(&[&rustls::version::TLS13])
                .unwrap()
                .with_root_certificates(load_ca_store(&pki.ca_cert_pem))
                .with_client_auth_cert(cli_certs.clone(), cli_key.clone_key())
                .unwrap();
            let bad_conn = TlsConnector::from(Arc::new(ccfg));
            let tcp = TcpStream::connect(addr).await.unwrap();
            assert!(
                bad_conn
                    .connect(ServerName::try_from("localhost").unwrap(), tcp)
                    .await
                    .is_err(),
                "server MUST reject non-ML-KEM-1024 client offering {label}"
            );
        }

        // 3. Negative: Unauthenticated client (no client cert) MUST fail!
        let no_auth_tls = PurePqTlsConfig {
            require_client_cert: false,
            ca_pem: Some(pki.ca_cert_pem.clone()),
            ..Default::default()
        };
        let no_auth_connector = build_pure_pq_client_connector(&no_auth_tls).unwrap();
        let tcp = TcpStream::connect(addr).await.unwrap();
        let unauth_res: Result<(), String> = async {
            let mut s = no_auth_connector
                .connect(ServerName::try_from("localhost").unwrap(), tcp)
                .await
                .map_err(|e| e.to_string())?;
            let req = encode_op_request(false, 0, 0, "GET /v1/models", "", "", "", &[], &[]);
            let mut wb = Vec::new();
            let mut rb = Vec::new();
            write_zap_frame(&mut s, &mut wb, &req).await?;
            if read_zap_frame(&mut s, &mut rb).await? {
                Ok(())
            } else {
                Err("closed by server".into())
            }
        }
        .await;
        assert!(
            unauth_res.is_err(),
            "unauthenticated client without mTLS client cert MUST be rejected"
        );

        // 4. Negative: Untrusted CA ML-DSA-65 client cert MUST fail!
        let wrong_ca_tls = PurePqTlsConfig {
            require_client_cert: true,
            cert_pem: Some(untrusted_pki.client_cert_pem.clone()),
            key_pem: Some(untrusted_pki.client_key_pem.clone()),
            ca_pem: Some(pki.ca_cert_pem.clone()),
            ..Default::default()
        };
        let wrong_ca_connector = build_pure_pq_client_connector(&wrong_ca_tls).unwrap();
        let tcp = TcpStream::connect(addr).await.unwrap();
        let untrusted_res: Result<(), String> = async {
            let mut s = wrong_ca_connector
                .connect(ServerName::try_from("localhost").unwrap(), tcp)
                .await
                .map_err(|e| e.to_string())?;
            let req = encode_op_request(false, 0, 0, "GET /v1/models", "", "", "", &[], &[]);
            let mut wb = Vec::new();
            let mut rb = Vec::new();
            write_zap_frame(&mut s, &mut wb, &req).await?;
            if read_zap_frame(&mut s, &mut rb).await? {
                Ok(())
            } else {
                Err("closed by server".into())
            }
        }
        .await;
        assert!(
            untrusted_res.is_err(),
            "client cert from untrusted CA MUST be rejected"
        );

        handle.stop();
    }

    #[tokio::test]
    async fn binary_ws_v1_ws_unary_and_streaming_round_trip() {
        let (chunk_tx, chunk_rx) = mpsc::channel::<Bytes>(4);
        let chunk_rx = Arc::new(tokio::sync::Mutex::new(Some(chunk_rx)));

        let api_router = Router::new()
            .route(
                "/v1/models",
                get(|| async { Json(json!({ "object": "list", "data": [{ "id": "zen7-ws" }] })) }),
            )
            .route(
                "/v1/stream",
                post(move || {
                    let rx_slot = chunk_rx.clone();
                    async move {
                        let rx = rx_slot.lock().await.take().expect("stream called once");
                        let stream = futures_util::stream::unfold(rx, |mut rx| async move {
                            rx.recv()
                                .await
                                .map(|b| (Ok::<Bytes, std::io::Error>(b), rx))
                        });
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "application/octet-stream")
                            .body(Body::from_stream(stream))
                            .unwrap()
                    }
                }),
            );

        let app = with_binary_ws(api_router);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let (mut ws, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/v1/ws"))
            .await
            .expect("connect to /v1/ws");

        // 1. Unary binary ZAP OpRequest (0x82) -> binary OpResponse (0x83)
        let req1 = encode_op_request(false, 0, 0, "GET /v1/models", "hanzo", "", "", &[], &[]);
        ws.send(tokio_tungstenite::tungstenite::Message::Binary(
            Bytes::from(req1),
        ))
        .await
        .unwrap();
        let resp1_msg = ws.next().await.unwrap().unwrap();
        let tokio_tungstenite::tungstenite::Message::Binary(resp1_bytes) = resp1_msg else {
            panic!("expected binary WS OpResponse frame");
        };
        let resp1 = decode_op_response(&resp1_bytes).unwrap();
        assert_eq!(resp1.status, 200);
        assert_eq!(resp1.edge_flags & EDGE_FLAG_STREAMING, 0);
        let j1: Value = serde_json::from_slice(resp1.payload).unwrap();
        assert_eq!(j1["data"][0]["id"], json!("zen7-ws"));

        // 2. Streaming binary ZAP OpRequest (0x82) -> OpResponse (0x83) + incremental StreamFrame (0x84)
        let req_stream = encode_op_request(
            false,
            EDGE_FLAG_STREAMING,
            0,
            "POST /v1/stream",
            "hanzo",
            "",
            "ws-stream-1",
            &[],
            b"{}",
        );
        ws.send(tokio_tungstenite::tungstenite::Message::Binary(
            Bytes::from(req_stream),
        ))
        .await
        .unwrap();

        let tokio_tungstenite::tungstenite::Message::Binary(head_bytes) =
            ws.next().await.unwrap().unwrap()
        else {
            panic!("expected binary OpResponse head");
        };
        let head = decode_op_response(&head_bytes).unwrap();
        assert_eq!(head.status, 200);
        assert_ne!(head.edge_flags & EDGE_FLAG_STREAMING, 0);

        // Emit raw binary chunk before EOF -> arrives immediately over WS Message::Binary
        let raw_chunk: &[u8] = &[0xDE, 0xAD, 0xBE, 0xEF];
        chunk_tx.send(Bytes::from_static(raw_chunk)).await.unwrap();
        let tokio_tungstenite::tungstenite::Message::Binary(sf0_bytes) =
            ws.next().await.unwrap().unwrap()
        else {
            panic!("expected binary StreamFrame #0");
        };
        let sf0 = decode_stream_frame(&sf0_bytes).unwrap();
        assert_eq!(sf0.seq, 0);
        assert_eq!(sf0.stream_id, "ws-stream-1");
        assert_ne!(sf0.flags & STREAM_FLAG_DATA, 0);
        assert_eq!(sf0.data, raw_chunk);

        // Close stream -> receive terminal END StreamFrame (0x84)
        drop(chunk_tx);
        let tokio_tungstenite::tungstenite::Message::Binary(end_bytes) =
            ws.next().await.unwrap().unwrap()
        else {
            panic!("expected binary StreamFrame END");
        };
        let sf_end = decode_stream_frame(&end_bytes).unwrap();
        assert_eq!(sf_end.seq, 1);
        assert_ne!(sf_end.flags & STREAM_FLAG_END, 0);
        assert!(sf_end.data.is_empty());

        // 3. Text frames are rejected with 415 binary OpResponse
        ws.send(tokio_tungstenite::tungstenite::Message::Text(
            r#"{"json":"not-allowed"}"#.into(),
        ))
        .await
        .unwrap();
        let tokio_tungstenite::tungstenite::Message::Binary(err_bytes) =
            ws.next().await.unwrap().unwrap()
        else {
            panic!("expected binary 415 OpResponse");
        };
        let err_resp = decode_op_response(&err_bytes).unwrap();
        assert_eq!(err_resp.status, 415);

        let _ = ws.close(None).await;
        server_task.abort();
    }
}
