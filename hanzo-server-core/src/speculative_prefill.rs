//! Zero-decode speculative KV-prefill (`POST /v1/chat/prefill`), single-flight interim coalescer,
//! `DELETE /v1/chat/prefill/{session_id}`, and `/v1/chat/completions` `PrefillTelemetryLayer`.
use std::collections::{HashMap, HashSet, VecDeque};
use std::convert::Infallible;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock, Weak};
use std::task::{Context, Poll};
use std::time::Instant;
use axum::{body::{to_bytes, Body}, extract::{Path, Request as AxumRequest}, http::{header::HeaderName, HeaderMap, HeaderValue, StatusCode}, response::{IntoResponse, Response}, routing::{delete, post}, Extension, Json, Router};
use either::Either;
use hanzo_engine::{Hanzo, MessageContent as EngineMessageContent, Request as EngineRequest, TokenizationRequest, Tool};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, Notify};
use tower::{Layer, Service};
use crate::{handler_core::{ErrorToResponse, JsonError}, openai::Message, route_registry::{CHAT_PREFILL_DELETE_ROUTE, CHAT_PREFILL_ROUTE}, router::DEFAULT_MAX_BODY_LIMIT, types::SharedState};

pub const HEADER_VOICE_SESSION_ID: &str = "x-hanzo-voice-session-id";
pub const HEADER_KV_HIT_RATIO: &str = "x-hanzo-kv-hit-ratio";
pub const HEADER_CACHED_TOKENS: &str = "x-hanzo-cached-tokens";
pub const HEADER_DELTA_TOKENS: &str = "x-hanzo-delta-tokens";
pub const HEADER_DECODE_STEPS: &str = "x-hanzo-decode-steps";
pub const HEADER_SPECULATIVE_HIT: &str = "x-hanzo-speculative-hit";
pub const KV_BLOCK_SIZE: usize = 16;
pub const DEFAULT_MAX_SESSIONS: usize = 64;
const MAX_SESSION_ID_LEN: usize = 128;
const MAX_RADIX_BLOCKS_PER_SESSION: usize = 4_096;
fn default_model() -> String { "default".to_string() }

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SpeculativePrefillRequest {
    #[serde(default = "default_model")] pub model: String,
    #[serde(with = "either::serde_untagged")] pub messages: Either<Vec<Message>, String>,
    #[serde(default)] pub tools: Option<Vec<Tool>>,
    #[serde(default)] pub session_id: Option<String>,
    #[serde(default)] pub interim_seq: Option<u64>,
    #[serde(default)] pub enable_thinking: Option<bool>,
    #[serde(default)] pub preserve_thinking: Option<bool>,
    #[serde(default)] pub cache_salt: Option<String>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpeculativePrefillResponse {
    pub object: String, pub session_id: String, pub model: String, pub interim_seq: u64,
    pub prompt_tokens: usize, pub cached_tokens: usize, pub delta_tokens: usize,
    pub kv_hit_ratio: f64, pub decode_steps: usize, pub superseded_previous: bool, pub prefill_ms: f64,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpeculativePrefillRejected {
    pub object: String, pub session_id: String, pub interim_seq: u64, pub latest_interim_seq: u64,
    pub status: String, pub superseded: bool, pub decode_steps: usize,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeletePrefillSessionResponse { pub session_id: String, pub zeroized: bool }
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpeculativeCommitStats {
    pub speculative_hit: bool, pub prompt_tokens: usize, pub cached_tokens: usize,
    pub delta_tokens: usize, pub kv_hit_ratio: f64,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoordinatorStats {
    pub active_sessions: usize, pub max_sessions: usize, pub total_prefills: u64,
    pub stale_rejected: u64, pub superseded_in_flight: u64, pub commits_hit: u64,
    pub commits_miss: u64, pub evicted_sessions: u64, pub zeroized_sessions: u64,
    pub decode_steps_executed: u64,
}
#[derive(Clone, Debug)]
pub struct PrefillWarmEvent {
    pub session_id: String, pub model: String, pub interim_seq: u64,
    pub prompt_tokens: usize, pub cached_tokens: usize, pub delta_tokens: usize,
}
pub type PrefillWarmHook = Arc<dyn Fn(PrefillWarmEvent) -> Pin<Box<dyn Future<Output = ()> + Send>> + Send + Sync>;

fn volatile_zero_vec<T: Copy + Default>(buf: &mut Vec<T>) {
    let z = T::default();
    // SAFETY: Exclusively borrowed initialized elements.
    for v in buf.iter_mut() { unsafe { std::ptr::write_volatile(v, z) }; }
    std::sync::atomic::compiler_fence(Ordering::SeqCst);
    buf.clear(); buf.shrink_to_fit();
}
fn volatile_zero_deque<T: Copy + Default>(buf: &mut VecDeque<T>) {
    let z = T::default();
    // SAFETY: Exclusively borrowed initialized elements.
    for v in buf.iter_mut() { unsafe { std::ptr::write_volatile(v, z) }; }
    std::sync::atomic::compiler_fence(Ordering::SeqCst);
    buf.clear(); buf.shrink_to_fit();
}
fn volatile_zero_string(s: &mut String) {
    // SAFETY: ASCII NUL (0x00) preserves UTF-8 validity before immediate clear/shrink.
    unsafe { for b in s.as_bytes_mut() { std::ptr::write_volatile(b, 0u8); } }
    std::sync::atomic::compiler_fence(Ordering::SeqCst);
    s.clear(); s.shrink_to_fit();
}

#[derive(Default)]
struct InFlightGate {
    generation: AtomicU64, max_seq_plus_one: AtomicU64,
    in_flight: AtomicUsize, has_uncommitted: AtomicBool, cancel_notify: Notify,
}
struct InFlightGuard(Arc<InFlightGate>);
impl Drop for InFlightGuard { fn drop(&mut self) { self.0.in_flight.fetch_sub(1, Ordering::AcqRel); } }

impl InFlightGate {
    fn admit(self: &Arc<Self>, interim_seq: Option<u64>) -> Result<(u64, u64, bool, InFlightGuard), u64> {
        let eff_seq = match interim_seq {
            Some(seq) => {
                let (want, mut cur) = (seq.saturating_add(1), self.max_seq_plus_one.load(Ordering::Acquire));
                loop {
                    if cur >= want { return Err(cur.saturating_sub(1)); }
                    match self.max_seq_plus_one.compare_exchange_weak(cur, want, Ordering::AcqRel, Ordering::Acquire) {
                        Ok(_) => break seq, Err(a) => cur = a,
                    }
                }
            }
            None => self.max_seq_plus_one.fetch_add(1, Ordering::AcqRel),
        };
        let my_gen = self.generation.fetch_add(1, Ordering::AcqRel) + 1;
        let prev_in = self.in_flight.fetch_add(1, Ordering::AcqRel);
        let prev_unc = self.has_uncommitted.swap(true, Ordering::AcqRel);
        if prev_in > 0 { self.cancel_notify.notify_waiters(); }
        Ok((my_gen, eff_seq, prev_in > 0 || prev_unc, InFlightGuard(Arc::clone(self))))
    }
    fn is_current(&self, g: u64) -> bool { self.generation.load(Ordering::Acquire) == g }
    fn latest_seq(&self) -> u64 { self.max_seq_plus_one.load(Ordering::Acquire).saturating_sub(1) }
    fn cancel_and_reset(&self) {
        self.max_seq_plus_one.store(0, Ordering::Release);
        self.has_uncommitted.store(false, Ordering::Release);
        self.generation.fetch_add(1, Ordering::AcqRel);
        self.cancel_notify.notify_waiters();
    }
    async fn wait_superseded(&self, g: u64) {
        loop {
            let n = self.cancel_notify.notified();
            tokio::pin!(n); n.as_mut().enable();
            if self.generation.load(Ordering::Acquire) != g { return; }
            n.await;
        }
    }
}

#[derive(Default)]
struct SessionPrefillState {
    gate: Arc<InFlightGate>, model: String, cache_salt: String, last_prompt: String,
    last_tokens: Vec<u32>, block_order: VecDeque<u64>, block_set: HashSet<u64>, last_fallback: SpeculativeCommitStats,
}
impl SessionPrefillState {
    fn count_cached(&self, hashes: &[u64]) -> usize {
        hashes.iter().take_while(|h| self.block_set.contains(h)).count() * KV_BLOCK_SIZE
    }
    fn commit_warmed(&mut self, model: &str, salt: Option<&str>, prompt: String, tokens: Vec<u32>, hashes: &[u64]) -> (usize, usize, f64) {
        let (pt, cached) = (tokens.len(), self.count_cached(hashes).min(tokens.len()));
        for &h in hashes {
            if self.block_set.insert(h) {
                if self.block_order.len() >= MAX_RADIX_BLOCKS_PER_SESSION {
                    if let Some(old) = self.block_order.pop_front() { self.block_set.remove(&old); }
                }
                self.block_order.push_back(h);
            }
        }
        volatile_zero_string(&mut self.last_prompt); volatile_zero_vec(&mut self.last_tokens);
        self.model.clear(); self.model.push_str(model);
        self.cache_salt.clear(); if let Some(s) = salt { self.cache_salt.push_str(s); }
        self.last_prompt = prompt; self.last_tokens = tokens;
        let full = hashes.len() * KV_BLOCK_SIZE;
        self.last_fallback = SpeculativeCommitStats {
            speculative_hit: full > 0, prompt_tokens: pt, cached_tokens: full,
            delta_tokens: pt.saturating_sub(full), kv_hit_ratio: ratio(full, pt),
        };
        (cached, pt.saturating_sub(cached), ratio(cached, pt))
    }
    fn zeroize(&mut self) {
        self.gate.cancel_and_reset();
        volatile_zero_string(&mut self.model); volatile_zero_string(&mut self.cache_salt);
        volatile_zero_string(&mut self.last_prompt); volatile_zero_vec(&mut self.last_tokens);
        volatile_zero_deque(&mut self.block_order);
        self.block_set.clear(); self.block_set.shrink_to_fit();
        self.last_fallback = SpeculativeCommitStats::default();
    }
}
impl Drop for SessionPrefillState { fn drop(&mut self) { self.zeroize(); } }
#[derive(Default)]
struct AtomicCounters {
    total_prefills: AtomicU64, stale_rejected: AtomicU64, superseded_in_flight: AtomicU64,
    commits_hit: AtomicU64, commits_miss: AtomicU64, evicted_sessions: AtomicU64, zeroized_sessions: AtomicU64,
}
/// Thread-safe, lock-minimal single-flight speculative KV-prefill coordinator with bounded LRU
/// eviction and volatile RAM zeroization of interim prompt text on clear/evict/drop.
pub struct SpeculativePrefillCoordinator {
    max_sessions: usize, sessions: RwLock<IndexMap<String, SessionPrefillState>>,
    warm_hook: Option<PrefillWarmHook>, counters: AtomicCounters,
}
impl Default for SpeculativePrefillCoordinator { fn default() -> Self { Self::with_capacity(DEFAULT_MAX_SESSIONS) } }
impl SpeculativePrefillCoordinator {
    pub fn new() -> Self { Self::default() }
    pub fn with_capacity(max_sessions: usize) -> Self {
        Self { max_sessions: max_sessions.max(1), sessions: RwLock::new(IndexMap::new()), warm_hook: None, counters: AtomicCounters::default() }
    }
    pub fn with_warm_hook(mut self, hook: PrefillWarmHook) -> Self { self.warm_hook = Some(hook); self }
    pub fn stats(&self) -> CoordinatorStats {
        let c = &self.counters;
        CoordinatorStats {
            active_sessions: self.sessions.read().map(|m| m.len()).unwrap_or(0), max_sessions: self.max_sessions,
            total_prefills: c.total_prefills.load(Ordering::Relaxed), stale_rejected: c.stale_rejected.load(Ordering::Relaxed),
            superseded_in_flight: c.superseded_in_flight.load(Ordering::Relaxed), commits_hit: c.commits_hit.load(Ordering::Relaxed),
            commits_miss: c.commits_miss.load(Ordering::Relaxed), evicted_sessions: c.evicted_sessions.load(Ordering::Relaxed),
            zeroized_sessions: c.zeroized_sessions.load(Ordering::Relaxed), decode_steps_executed: 0,
        }
    }
    fn touch_or_insert_gate(&self, sid: &str) -> Arc<InFlightGate> {
        if let Ok(m) = self.sessions.read() { if let Some(e) = m.get(sid) { return Arc::clone(&e.gate); } }
        let mut evicted = Vec::new();
        let gate = {
            let mut m = self.sessions.write().expect("prefill sessions lock poisoned");
            if let Some(idx) = m.get_index_of(sid) {
                let last = m.len() - 1; if idx != last { m.move_index(idx, last); }
                return Arc::clone(&m[last].gate);
            }
            while m.len() >= self.max_sessions {
                if let Some((_, ev)) = m.shift_remove_index(0) {
                    evicted.push(ev);
                    self.counters.evicted_sessions.fetch_add(1, Ordering::Relaxed);
                    self.counters.zeroized_sessions.fetch_add(1, Ordering::Relaxed);
                }
            }
            let e = SessionPrefillState::default(); let g = Arc::clone(&e.gate);
            m.insert(sid.to_owned(), e); g
        };
        for mut ev in evicted { ev.zeroize(); }
        gate
    }
    fn reject(&self, sid: &str, interim_seq: u64, latest: u64, status: &str) -> SpeculativePrefillRejected {
        (if status == "stale_rejected" { &self.counters.stale_rejected } else { &self.counters.superseded_in_flight }).fetch_add(1, Ordering::Relaxed);
        SpeculativePrefillRejected {
            object: "chat.prefill".into(), session_id: sid.to_owned(), interim_seq,
            latest_interim_seq: latest, status: status.into(), superseded: true, decode_steps: 0,
        }
    }

    pub async fn prefill(
        &self, sid: &str, req: &SpeculativePrefillRequest, hanzo: Option<&Hanzo>,
    ) -> Result<SpeculativePrefillResponse, SpeculativePrefillRejected> {
        let t0 = Instant::now();
        let gate = self.touch_or_insert_gate(sid);
        let (g, seq, superseded_previous, _guard) = match gate.admit(req.interim_seq) {
            Ok(a) => a, Err(latest) => return Err(self.reject(sid, req.interim_seq.unwrap_or(0), latest, "stale_rejected")),
        };
        let Some((prompt, tokens)) = tokenize_zero_decode(req, hanzo, &gate, g).await else {
            return Err(self.reject(sid, seq, gate.latest_seq(), "superseded"));
        };
        let hashes = compute_kv_block_hashes(&req.model, req.cache_salt.as_deref(), &tokens);
        if let Some(hook) = &self.warm_hook {
            let pv = self.sessions.read().ok().and_then(|m| m.get(sid).map(|s| s.count_cached(&hashes))).unwrap_or(0).min(tokens.len());
            let fut = hook(PrefillWarmEvent {
                session_id: sid.to_owned(), model: req.model.clone(), interim_seq: seq,
                prompt_tokens: tokens.len(), cached_tokens: pv, delta_tokens: tokens.len().saturating_sub(pv),
            });
            tokio::select! { biased; _ = gate.wait_superseded(g) => return Err(self.reject(sid, seq, gate.latest_seq(), "superseded")), _ = fut => {} }
        }
        let prompt_tokens = tokens.len();
        let (cached_tokens, delta_tokens, kv_hit_ratio) = {
            let mut m = self.sessions.write().expect("prefill sessions lock poisoned");
            let Some(idx) = gate.is_current(g).then(|| m.get_index_of(sid)).flatten() else {
                return Err(self.reject(sid, seq, gate.latest_seq(), "superseded"));
            };
            let last = m.len() - 1; if idx != last { m.move_index(idx, last); }
            m[last].commit_warmed(&req.model, req.cache_salt.as_deref(), prompt, tokens, &hashes)
        };
        self.counters.total_prefills.fetch_add(1, Ordering::Relaxed);
        Ok(SpeculativePrefillResponse {
            object: "chat.prefill".into(), session_id: sid.to_owned(), model: req.model.clone(), interim_seq: seq,
            prompt_tokens, cached_tokens, delta_tokens, kv_hit_ratio, decode_steps: 0,
            superseded_previous, prefill_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    pub fn consume_for_commit(&self, sid: &str, commit_req: Option<&SpeculativePrefillRequest>) -> SpeculativeCommitStats {
        let prepared = commit_req.map(|req| {
            let (prompt, tokens) = format_and_tokenize_prompt(req, true);
            let hashes = compute_kv_block_hashes(&req.model, req.cache_salt.as_deref(), &tokens);
            (req, prompt, tokens, hashes)
        });
        let mut m = self.sessions.write().expect("prefill sessions lock poisoned");
        let Some(idx) = m.get_index_of(sid) else {
            drop(m);
            let pt = prepared.map(|(_, _, tokens, _)| tokens.len()).unwrap_or(0);
            self.counters.commits_miss.fetch_add(1, Ordering::Relaxed);
            return SpeculativeCommitStats { speculative_hit: false, prompt_tokens: pt, cached_tokens: 0, delta_tokens: pt, kv_hit_ratio: 0.0 };
        };
        let last = m.len() - 1; if idx != last { m.move_index(idx, last); }
        let entry = &mut m[last];
        entry.gate.cancel_and_reset();
        let stats = match prepared {
            Some((req, prompt, tokens, hashes)) => {
                let pt = tokens.len();
                let (c, d, hr) = entry.commit_warmed(&req.model, req.cache_salt.as_deref(), prompt, tokens, &hashes);
                SpeculativeCommitStats { speculative_hit: c > 0, prompt_tokens: pt, cached_tokens: c, delta_tokens: d, kv_hit_ratio: hr }
            }
            None => entry.last_fallback,
        };
        drop(m);
        (if stats.speculative_hit { &self.counters.commits_hit } else { &self.counters.commits_miss }).fetch_add(1, Ordering::Relaxed);
        stats
    }

    pub fn delete_session(&self, sid: &str) -> bool {
        match self.sessions.write().ok().and_then(|mut m| m.shift_remove(sid)) {
            Some(mut e) => { e.zeroize(); self.counters.zeroized_sessions.fetch_add(1, Ordering::Relaxed); true }
            None => false,
        }
    }
}

fn ratio(c: usize, t: usize) -> f64 { if t == 0 { 0.0 } else { (c as f64 / t as f64).clamp(0.0, 1.0) } }
pub fn validate_session_id(raw: &str) -> Option<String> { let t = raw.trim(); (!t.is_empty() && t.len() <= MAX_SESSION_ID_LEN && t.bytes().all(|b| (0x21..=0x7E).contains(&b))).then(|| t.to_owned()) }
pub fn extract_voice_session_id(headers: &HeaderMap, body_sid: Option<&str>) -> Option<String> {
    headers.get(HEADER_VOICE_SESSION_ID).and_then(|v| v.to_str().ok()).and_then(validate_session_id).or_else(|| body_sid.and_then(validate_session_id))
}
/// Chain-hash full `16`-token KV blocks matching `PrefixCacher` / PagedAttention block semantics.
pub fn compute_kv_block_hashes(model: &str, cache_salt: Option<&str>, tokens: &[u32]) -> Vec<u64> {
    let mut hashes = Vec::with_capacity(tokens.len() / KV_BLOCK_SIZE);
    let mut parent = model.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)) ^ 0xFF;
    if let Some(s) = cache_salt { parent = s.bytes().fold(parent, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)); }
    for blk in tokens.chunks_exact(KV_BLOCK_SIZE) {
        let h = blk.iter().fold(parent ^ 0x9e37_79b9_7f4a_7c15u64, |acc, &tok| (acc ^ u64::from(tok)).wrapping_mul(0x0000_0100_0000_01b3));
        hashes.push(h); parent = h;
    }
    hashes
}

fn format_prompt(req: &SpeculativePrefillRequest, add_gen_prompt: bool) -> String {
    let mut prompt = String::with_capacity(4096);
    match &req.messages {
        Either::Right(raw) => prompt.push_str(raw),
        Either::Left(msgs) => {
            let mut tools_done = false;
            let emit_tools = |out: &mut String| {
                if let Some(tools) = req.tools.as_deref().filter(|t| !t.is_empty()) {
                    out.push_str("<tools>\n");
                    for t in tools {
                        out.push_str(&t.function.name); out.push(':');
                        if let Some(d) = &t.function.description { out.push_str(d); }
                        if let Some(p) = &t.function.parameters { if let Ok(s) = serde_json::to_string(p) { out.push(' '); out.push_str(&s); } }
                        out.push('\n');
                    }
                    out.push_str("</tools>\n");
                }
            };
            let last_idx = msgs.len().saturating_sub(1);
            for (idx, msg) in msgs.iter().enumerate() {
                if !tools_done && msg.role != "system" { emit_tools(&mut prompt); tools_done = true; }
                prompt.push_str("<|im_start|>"); prompt.push_str(&msg.role); prompt.push('\n');
                if let Some(text) = msg.content.as_ref().and_then(|c| c.to_text()) { prompt.push_str(&text); }
                if !(!add_gen_prompt && idx == last_idx && msg.role == "user") { prompt.push_str("<|im_end|>\n"); }
            }
            if !tools_done { emit_tools(&mut prompt); }
            if add_gen_prompt { prompt.push_str("<|im_start|>assistant\n"); }
        }
    }
    prompt
}

pub fn format_and_tokenize_prompt(req: &SpeculativePrefillRequest, add_gen_prompt: bool) -> (String, Vec<u32>) {
    let prompt = format_prompt(req, add_gen_prompt);
    let toks = tokenize_deterministic(&prompt);
    (prompt, toks)
}

fn tokenize_deterministic(text: &str) -> Vec<u32> {
    let (b, mut toks, mut i) = (text.as_bytes(), Vec::with_capacity(text.len() / 4 + 8), 0usize);
    while i < b.len() {
        if b[i..].starts_with(b"<|im_start|>") { toks.push(151_644); i += 12; }
        else if b[i..].starts_with(b"<|im_end|>") { toks.push(151_645); i += 10; }
        else if b[i].is_ascii_whitespace() { i += 1; }
        else if b[i].is_ascii_alphanumeric() || b[i] == b'_' {
            let (s, lim) = (i, (i + 8).min(b.len()));
            while i < lim && (b[i].is_ascii_alphanumeric() || b[i] == b'_') { i += 1; }
            toks.push(fnv1a_tok(&b[s..i]));
        } else {
            let s = i; i += 1;
            while i < b.len() && (b[i] & 0xC0) == 0x80 { i += 1; }
            toks.push(fnv1a_tok(&b[s..i]));
        }
    }
    toks
}
fn fnv1a_tok(piece: &[u8]) -> u32 {
    piece.iter().fold(0x811c_9dc5u32, |h, &x| (h ^ u32::from(x)).wrapping_mul(0x0100_0193)) & 0x0001_FFFF
}

async fn tokenize_zero_decode(req: &SpeculativePrefillRequest, hanzo: Option<&Hanzo>, gate: &InFlightGate, g: u64) -> Option<(String, Vec<u32>)> {
    if !gate.is_current(g) { return None; }
    let prompt = format_prompt(req, false);
    let mid = (req.model != "default").then_some(req.model.as_str());
    if let Some(sender) = hanzo.filter(|e| e.engine_alive(mid).unwrap_or(false)).and_then(|e| e.get_sender(mid).ok()) {
        let text = match &req.messages {
            Either::Right(s) => Either::Right(s.clone()),
            Either::Left(msgs) => Either::Left(msgs.iter().map(|m| {
                let mut map: IndexMap<String, EngineMessageContent> = IndexMap::with_capacity(2);
                map.insert("role".into(), Either::Left(m.role.clone()));
                map.insert("content".into(), Either::Left(m.content.as_ref().and_then(|c| c.to_text()).unwrap_or_default()));
                map
            }).collect()),
        };
        let (tx, mut rx) = mpsc::channel(1);
        let tok_req = EngineRequest::Tokenize(TokenizationRequest {
            text, tools: req.tools.clone(), add_generation_prompt: false, add_special_tokens: true,
            enable_thinking: req.enable_thinking, reasoning_effort: None, preserve_thinking: req.preserve_thinking, response: tx,
        });
        if sender.send(tok_req).await.is_ok() {
            let live = tokio::select! { biased; _ = gate.wait_superseded(g) => return None, res = rx.recv() => res };
            if let Some(Ok(toks)) = live { return Some((prompt, toks)); }
        }
    }
    gate.is_current(g).then(|| {
        let fallback = tokenize_deterministic(&prompt);
        (prompt, fallback)
    })
}

#[derive(Clone, Default)]
pub struct SpeculativePrefillExtension { coordinator: Arc<SpeculativePrefillCoordinator>, hanzo: Option<Weak<Hanzo>> }
impl SpeculativePrefillExtension {
    pub fn new(coordinator: Arc<SpeculativePrefillCoordinator>) -> Self { Self { coordinator, hanzo: None } }
    pub fn with_hanzo(coordinator: Arc<SpeculativePrefillCoordinator>, hanzo: &SharedState) -> Self { Self { coordinator, hanzo: Some(Arc::downgrade(hanzo)) } }
    pub fn coordinator(&self) -> &Arc<SpeculativePrefillCoordinator> { &self.coordinator }
}

type PrefillBindingMap = RwLock<HashMap<usize, (Weak<Hanzo>, Arc<SpeculativePrefillCoordinator>)>>;
fn server_prefill_map() -> &'static PrefillBindingMap { static MAP: OnceLock<PrefillBindingMap> = OnceLock::new(); MAP.get_or_init(|| RwLock::new(HashMap::new())) }
pub fn bind_server_speculative_prefill(hanzo: &SharedState, coordinator: Arc<SpeculativePrefillCoordinator>) {
    if let Ok(mut m) = server_prefill_map().write() { m.retain(|_, (w, _)| w.strong_count() > 0); m.insert(Arc::as_ptr(hanzo) as usize, (Arc::downgrade(hanzo), coordinator)); }
}
pub fn speculative_prefill_coordinator(hanzo: &SharedState) -> Arc<SpeculativePrefillCoordinator> {
    let key = Arc::as_ptr(hanzo) as usize;
    if let Ok(m) = server_prefill_map().read() { if let Some((_, c)) = m.get(&key).filter(|(w, _)| w.strong_count() > 0) { return Arc::clone(c); } }
    let coord = Arc::new(SpeculativePrefillCoordinator::default());
    if let Ok(mut m) = server_prefill_map().write() {
        m.retain(|_, (w, _)| w.strong_count() > 0);
        let e = m.entry(key).or_insert_with(|| (Arc::downgrade(hanzo), Arc::clone(&coord)));
        if e.0.strong_count() > 0 { return Arc::clone(&e.1); }
        *e = (Arc::downgrade(hanzo), Arc::clone(&coord));
    }
    coord
}

fn put_hdr(h: &mut HeaderMap, k: &'static str, v: &str) { if let Ok(val) = HeaderValue::from_str(v) { h.insert(HeaderName::from_static(k), val); } }
pub async fn chat_prefill(
    Extension(ext): Extension<SpeculativePrefillExtension>, headers: HeaderMap, Json(req): Json<SpeculativePrefillRequest>,
) -> Response {
    let Some(sid) = extract_voice_session_id(&headers, req.session_id.as_deref()) else {
        return JsonError::new("Valid `x-hanzo-voice-session-id` header or JSON `session_id` (1..=128 printable ASCII) is required.".into()).to_response(StatusCode::BAD_REQUEST);
    };
    let hanzo = ext.hanzo.as_ref().and_then(Weak::upgrade);
    match ext.coordinator.prefill(&sid, &req, hanzo.as_deref()).await {
        Ok(res) => {
            let mut r = (StatusCode::OK, Json(&res)).into_response();
            put_hdr(r.headers_mut(), HEADER_KV_HIT_RATIO, &format!("{:.4}", res.kv_hit_ratio));
            put_hdr(r.headers_mut(), HEADER_CACHED_TOKENS, &res.cached_tokens.to_string());
            put_hdr(r.headers_mut(), HEADER_DELTA_TOKENS, &res.delta_tokens.to_string());
            put_hdr(r.headers_mut(), HEADER_DECODE_STEPS, "0"); r
        }
        Err(rej) => { let mut r = (StatusCode::CONFLICT, Json(rej)).into_response(); put_hdr(r.headers_mut(), HEADER_DECODE_STEPS, "0"); r }
    }
}
pub async fn delete_chat_prefill(
    Path(session_id): Path<String>, Extension(ext): Extension<SpeculativePrefillExtension>,
) -> Json<DeletePrefillSessionResponse> {
    Json(DeletePrefillSessionResponse { zeroized: ext.coordinator.delete_session(&session_id), session_id })
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PrefillTelemetryLayer;
#[derive(Clone)]
pub struct PrefillTelemetryService<S> { inner: S }
impl<S> Layer<S> for PrefillTelemetryLayer {
    type Service = PrefillTelemetryService<S>;
    fn layer(&self, inner: S) -> Self::Service { PrefillTelemetryService { inner } }
}
impl<S> Service<AxumRequest> for PrefillTelemetryService<S>
where
    S: Service<AxumRequest, Response = Response, Error = Infallible> + Clone + Send + 'static,
    S::Future: Send + 'static,
{
    type Response = Response;
    type Error = Infallible;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Infallible>> + Send>>;
    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Infallible>> { self.inner.poll_ready(cx) }
    fn call(&mut self, req: AxumRequest) -> Self::Future {
        let clone = self.inner.clone();
        let mut inner = std::mem::replace(&mut self.inner, clone);
        Box::pin(async move {
            let sid = extract_voice_session_id(req.headers(), None);
            let coord = req.extensions().get::<SpeculativePrefillExtension>().map(|e| Arc::clone(e.coordinator()));
            let (Some(session_id), Some(coordinator)) = (sid, coord) else { return inner.call(req).await; };
            let (parts, body) = req.into_parts();
            let Ok(bytes) = to_bytes(body, DEFAULT_MAX_BODY_LIMIT).await else { return inner.call(AxumRequest::from_parts(parts, Body::empty())).await; };
            let stats = coordinator.consume_for_commit(&session_id, serde_json::from_slice::<SpeculativePrefillRequest>(&bytes).ok().as_ref());
            let mut resp = inner.call(AxumRequest::from_parts(parts, Body::from(bytes))).await?;
            put_hdr(resp.headers_mut(), HEADER_SPECULATIVE_HIT, if stats.speculative_hit { "true" } else { "false" });
            put_hdr(resp.headers_mut(), HEADER_KV_HIT_RATIO, &format!("{:.4}", stats.kv_hit_ratio));
            put_hdr(resp.headers_mut(), HEADER_CACHED_TOKENS, &stats.cached_tokens.to_string());
            put_hdr(resp.headers_mut(), HEADER_DELTA_TOKENS, &stats.delta_tokens.to_string());
            Ok(resp)
        })
    }
}
pub fn speculative_prefill_router(coordinator: Arc<SpeculativePrefillCoordinator>) -> Router {
    Router::new().route(CHAT_PREFILL_ROUTE.path, post(chat_prefill)).route(CHAT_PREFILL_DELETE_ROUTE.path, delete(delete_chat_prefill))
        .layer(Extension(SpeculativePrefillExtension::new(coordinator)))
}
#[cfg(test)]
#[path = "speculative_prefill_tests.rs"]
mod tests;
