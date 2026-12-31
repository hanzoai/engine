// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared zero-copy `.plebank` runtime (`Arc<PleBankRuntime>`) and HTTP status endpoint
//! (`GET /v1/ple-bank/status`).
//!
//! Design invariants:
//! - One `.plebank` artifact is opened and read-only `mmap`'d **once** per server process,
//!   producing a single `Arc<PleBankRuntime>` shared across all loaded models (`0 B` GPU VRAM,
//!   zero duplicate `mmap`, zero extra weight copies).
//! - Supports binary `.plebank` containers (`PLEBANK\0` + JSON header + binary payload), JSON /
//!   JSONL structured knowledge banks, and raw binary PLE tables.
//! - Optional prompt context injection (`inject_context = true`) retrieves up to `top_k` entries
//!   scoring `>= min_score` deterministically without mutating base model weights.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock, Weak};

use anyhow::{bail, Context, Result};
use axum::{extract::State, Extension, Json};
use either::Either;
use hanzo_engine::Hanzo;
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::openai::{ChatCompletionRequest, Message, MessageContent};
use crate::types::{ExtractedState, SharedState};

/// Binary container magic prefix for structured `.plebank` files (`PLEBANK\0`).
pub const PLEBANK_MAGIC: &[u8; 8] = b"PLEBANK\0";
/// Default number of top retrieved entries injected per prompt when `inject_context = true`.
pub const DEFAULT_PLE_TOP_K: usize = 4;
/// Maximum permitted `top_k` for PLE bank retrieval.
pub const MAX_PLE_TOP_K: usize = 64;
/// Default minimum relevance score in `[0.0, 1.0]`.
pub const DEFAULT_PLE_MIN_SCORE: f32 = 0.25;

static NEXT_MOUNT_ID: AtomicU64 = AtomicU64::new(1);

fn default_ple_top_k() -> usize {
    DEFAULT_PLE_TOP_K
}

fn default_ple_min_score() -> f32 {
    DEFAULT_PLE_MIN_SCORE
}

/// Configuration for mounting a shared `.plebank` across all models in a server process.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PleBankConfig {
    /// Path to the `.plebank` file (zero-copy `mmap`'d once and shared across all models).
    pub path: PathBuf,
    /// Inject retrieved PLE bank context into chat completion prompts when `true`.
    #[serde(default)]
    pub inject_context: bool,
    /// Maximum retrieved entries per query (`1..=64`, default `4`).
    #[serde(default = "default_ple_top_k")]
    pub top_k: usize,
    /// Minimum relevance score in `0.0..=1.0` (default `0.25`).
    #[serde(default = "default_ple_min_score")]
    pub min_score: f32,
}

impl PleBankConfig {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            inject_context: false,
            top_k: DEFAULT_PLE_TOP_K,
            min_score: DEFAULT_PLE_MIN_SCORE,
        }
    }

    pub fn with_inject_context(mut self, inject_context: bool) -> Self {
        self.inject_context = inject_context;
        self
    }

    pub fn with_top_k(mut self, top_k: usize) -> Self {
        self.top_k = top_k;
        self
    }

    pub fn with_min_score(mut self, min_score: f32) -> Self {
        self.min_score = min_score;
        self
    }

    pub fn validate(&self) -> Result<()> {
        if self.path.as_os_str().is_empty() {
            bail!("ple_bank.path must be non-empty");
        }
        if !(1..=MAX_PLE_TOP_K).contains(&self.top_k) {
            bail!(
                "ple_bank.top_k ({}) must be in 1..={MAX_PLE_TOP_K}",
                self.top_k
            );
        }
        if !self.min_score.is_finite() || !(0.0..=1.0).contains(&self.min_score) {
            bail!(
                "ple_bank.min_score ({}) must be a finite value in 0.0..=1.0",
                self.min_score
            );
        }
        Ok(())
    }
}

/// Detected container format of a `.plebank` file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PleBankFormat {
    /// Structured binary container (`PLEBANK\0` + u32 LE JSON header len + JSON + binary payload).
    BinaryContainer,
    /// Structured JSON document (`{ "entries": [...] }` or `[...]`).
    Json,
    /// Newline-delimited JSON entries.
    Jsonl,
    /// Raw binary PLE embedding table (`0 B` GPU VRAM, zero-copy host/SSD `mmap`).
    RawTable,
}

/// One retrievable knowledge/context entry inside a structured `.plebank`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PleBankEntry {
    #[serde(default)]
    pub id: String,
    #[serde(alias = "content")]
    pub text: String,
    #[serde(default)]
    pub tags: Vec<String>,
}

/// Scored hit returned by [`PleBankRuntime::query`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PleBankHit {
    pub id: String,
    pub text: String,
    pub score: f32,
}

#[derive(Deserialize)]
struct PleBankJsonEnvelope {
    #[serde(default)]
    entries: Vec<PleBankEntry>,
}

/// Single shared zero-copy `.plebank` runtime mounted ONCE across all models in a server.
pub struct PleBankRuntime {
    mount_id: u64,
    path: PathBuf,
    config: PleBankConfig,
    mmap: Mmap,
    sha256: String,
    format: PleBankFormat,
    entries: Vec<(PleBankEntry, HashSet<String>)>,
    mounted_models: RwLock<Vec<String>>,
}

impl std::fmt::Debug for PleBankRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PleBankRuntime")
            .field("mount_id", &self.mount_id)
            .field("path", &self.path)
            .field("byte_len", &self.mmap.len())
            .field("vram_bytes", &0usize)
            .field("format", &self.format)
            .field("entry_count", &self.entries.len())
            .finish()
    }
}

impl PleBankRuntime {
    /// Open and read-only `mmap` a `.plebank` file once, returning a shared `Arc<Self>`.
    pub fn open(config: PleBankConfig) -> Result<Arc<Self>> {
        config.validate()?;
        let canon = std::fs::canonicalize(&config.path).with_context(|| {
            format!(
                "cannot resolve ple_bank path '{}'",
                config.path.to_string_lossy()
            )
        })?;
        let meta = std::fs::metadata(&canon)
            .with_context(|| format!("cannot stat ple_bank '{}'", canon.display()))?;
        if !meta.is_file() {
            bail!("ple_bank '{}' is not a regular file", canon.display());
        }
        if meta.len() == 0 {
            bail!("ple_bank '{}' is empty (0 bytes)", canon.display());
        }

        let file = File::open(&canon)
            .with_context(|| format!("failed to open ple_bank '{}'", canon.display()))?;
        // SAFETY: The `.plebank` file is opened read-only and treated as an immutable
        // memory-mapped table/artifact for the lifetime of this runtime.
        let mmap = unsafe {
            Mmap::map(&file)
                .with_context(|| format!("failed to mmap ple_bank '{}'", canon.display()))?
        };

        let digest = Sha256::digest(&mmap[..]);
        let sha256 = hex::encode(digest);
        let (format, raw_entries) = parse_plebank_bytes(&mmap[..])?;
        let entries = raw_entries
            .into_iter()
            .enumerate()
            .map(|(idx, mut entry)| {
                if entry.id.trim().is_empty() {
                    entry.id = format!("entry-{idx}");
                }
                let mut tokens = tokenize_for_match(&entry.text);
                for tag in &entry.tags {
                    tokens.extend(tokenize_for_match(tag));
                }
                (entry, tokens)
            })
            .collect();

        Ok(Arc::new(Self {
            mount_id: NEXT_MOUNT_ID.fetch_add(1, Ordering::Relaxed),
            path: canon,
            config,
            mmap,
            sha256,
            format,
            entries,
            mounted_models: RwLock::new(Vec::new()),
        }))
    }

    pub fn mount_id(&self) -> u64 {
        self.mount_id
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn config(&self) -> &PleBankConfig {
        &self.config
    }

    pub fn format(&self) -> PleBankFormat {
        self.format
    }

    /// Zero-copy view over the memory-mapped `.plebank` payload.
    pub fn as_bytes(&self) -> &[u8] {
        &self.mmap[..]
    }

    pub fn byte_len(&self) -> usize {
        self.mmap.len()
    }

    /// Layer-2 PLE + `.plebank` GPU VRAM footprint — ALWAYS `0 B` (strictly host/SSD `mmap`).
    pub fn vram_bytes(&self) -> usize {
        0
    }

    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    /// Record a loaded model ID sharing this single `Arc<PleBankRuntime>`.
    pub fn register_model(&self, model_id: impl Into<String>) {
        let model_id = model_id.into();
        if let Ok(mut guard) = self.mounted_models.write() {
            if !guard.iter().any(|m| m == &model_id) {
                guard.push(model_id);
            }
        }
    }

    /// Record a batch of loaded model IDs sharing this single `Arc<PleBankRuntime>`.
    pub fn register_models(&self, model_ids: &[String]) {
        if let Ok(mut guard) = self.mounted_models.write() {
            for id in model_ids {
                if !guard.iter().any(|m| m == id) {
                    guard.push(id.clone());
                }
            }
        }
    }

    pub fn mounted_models(&self) -> Vec<String> {
        self.mounted_models
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    /// Deterministic lexical retrieval over structured `.plebank` entries bounded by
    /// `config.top_k` and `config.min_score`.
    pub fn query(&self, query_text: &str) -> Vec<PleBankHit> {
        if self.entries.is_empty() {
            return Vec::new();
        }
        let q_tokens = tokenize_for_match(query_text);
        if q_tokens.is_empty() {
            return Vec::new();
        }
        let mut hits: Vec<PleBankHit> = self
            .entries
            .iter()
            .filter_map(|(entry, e_tokens)| {
                if e_tokens.is_empty() {
                    return None;
                }
                let overlap = q_tokens.iter().filter(|t| e_tokens.contains(*t)).count();
                if overlap == 0 {
                    return None;
                }
                let score = overlap as f32 / q_tokens.len() as f32;
                (score >= self.config.min_score).then(|| PleBankHit {
                    id: entry.id.clone(),
                    text: entry.text.clone(),
                    score,
                })
            })
            .collect();
        hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.id.cmp(&b.id))
        });
        hits.truncate(self.config.top_k);
        hits
    }

    /// Format top retrieved entries as a bounded context preamble when `inject_context` is active.
    pub fn format_context_block(&self, query_text: &str) -> Option<String> {
        if !self.config.inject_context {
            return None;
        }
        let hits = self.query(query_text);
        if hits.is_empty() {
            return None;
        }
        let mut out = String::from("[PLE Bank Context]\n");
        for hit in hits {
            out.push_str(&format!("- [{}] (score={:.2}): {}\n", hit.id, hit.score, hit.text));
        }
        Some(out)
    }

    /// Build the `/v1/ple-bank/status` payload reflecting all models sharing this single mount.
    pub fn status(&self, live_models: &[String]) -> PleBankStatus {
        let mut models = self.mounted_models();
        for m in live_models {
            if !models.iter().any(|existing| existing == m) {
                models.push(m.clone());
            }
        }
        PleBankStatus {
            mounted: true,
            shared: true,
            mount_id: Some(self.mount_id),
            path: Some(self.path.to_string_lossy().to_string()),
            format: Some(self.format),
            byte_len: self.byte_len(),
            vram_bytes: self.vram_bytes(),
            sha256: Some(self.sha256.clone()),
            inject_context: self.config.inject_context,
            top_k: self.config.top_k,
            min_score: self.config.min_score,
            entry_count: self.entry_count(),
            models,
        }
    }
}

/// Per-model mount table proving every loaded model holds a clone of the **exact same**
/// `Arc<PleBankRuntime>` (`Arc::ptr_eq == true`, zero duplicate mmap).
#[derive(Clone, Debug)]
pub struct PleBankMountMap {
    runtime: Arc<PleBankRuntime>,
    per_model: HashMap<String, Arc<PleBankRuntime>>,
}

impl PleBankMountMap {
    /// Mount one `Arc<PleBankRuntime>` across all `model_ids` via `Arc::clone`.
    pub fn mount_for_models(runtime: Arc<PleBankRuntime>, model_ids: &[String]) -> Self {
        runtime.register_models(model_ids);
        let mut per_model = HashMap::with_capacity(model_ids.len());
        for id in model_ids {
            per_model.insert(id.clone(), Arc::clone(&runtime));
        }
        Self { runtime, per_model }
    }

    pub fn runtime(&self) -> Arc<PleBankRuntime> {
        Arc::clone(&self.runtime)
    }

    pub fn get(&self, model_id: &str) -> Option<Arc<PleBankRuntime>> {
        self.per_model.get(model_id).cloned()
    }

    pub fn models(&self) -> Vec<String> {
        let mut keys: Vec<String> = self.per_model.keys().cloned().collect();
        keys.sort();
        keys
    }
}

struct ServerPleBinding {
    hanzo: Weak<Hanzo>,
    mounts: PleBankMountMap,
}

fn server_ple_registry() -> &'static RwLock<HashMap<usize, ServerPleBinding>> {
    static REGISTRY: OnceLock<RwLock<HashMap<usize, ServerPleBinding>>> = OnceLock::new();
    REGISTRY.get_or_init(|| RwLock::new(HashMap::new()))
}

/// Bind ONE shared [`PleBankRuntime`] to a built [`Hanzo`] server instance and every loaded model
/// ID on it. Automatically prunes dropped server instances so the registry never leaks.
pub fn bind_server_ple_bank(
    hanzo: &SharedState,
    runtime: Arc<PleBankRuntime>,
    model_ids: &[String],
) -> PleBankMountMap {
    let mounts = PleBankMountMap::mount_for_models(runtime, model_ids);
    let key = Arc::as_ptr(hanzo) as usize;
    if let Ok(mut reg) = server_ple_registry().write() {
        reg.retain(|_, binding| binding.hanzo.strong_count() > 0);
        reg.insert(
            key,
            ServerPleBinding {
                hanzo: Arc::downgrade(hanzo),
                mounts: mounts.clone(),
            },
        );
    }
    mounts
}

/// Retrieve the single shared [`PleBankRuntime`] bound to a [`Hanzo`] server instance (if any).
pub fn get_server_ple_bank(hanzo: &SharedState) -> Option<Arc<PleBankRuntime>> {
    let key = Arc::as_ptr(hanzo) as usize;
    let reg = server_ple_registry().read().ok()?;
    let binding = reg.get(&key)?;
    (binding.hanzo.strong_count() > 0).then(|| binding.mounts.runtime())
}

/// Retrieve the [`PleBankRuntime`] bound to a specific model on `hanzo` (every model shares the
/// exact same `Arc<PleBankRuntime>`).
pub fn get_model_ple_bank(hanzo: &SharedState, model_id: &str) -> Option<Arc<PleBankRuntime>> {
    let key = Arc::as_ptr(hanzo) as usize;
    let reg = server_ple_registry().read().ok()?;
    let binding = reg.get(&key)?;
    if binding.hanzo.strong_count() == 0 {
        return None;
    }
    binding.mounts.get(model_id)
}

/// Axum router extension carrying the single shared `Arc<PleBankRuntime>`.
#[derive(Clone, Default)]
pub struct PleBankExtension(pub Option<Arc<PleBankRuntime>>);

/// JSON response payload for `GET /v1/ple-bank/status`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PleBankStatus {
    pub mounted: bool,
    pub shared: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mount_id: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<PleBankFormat>,
    pub byte_len: usize,
    pub vram_bytes: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    pub inject_context: bool,
    pub top_k: usize,
    pub min_score: f32,
    pub entry_count: usize,
    pub models: Vec<String>,
}

impl PleBankStatus {
    pub fn unmounted(models: Vec<String>) -> Self {
        Self {
            mounted: false,
            shared: false,
            mount_id: None,
            path: None,
            format: None,
            byte_len: 0,
            vram_bytes: 0,
            sha256: None,
            inject_context: false,
            top_k: 0,
            min_score: 0.0,
            entry_count: 0,
            models,
        }
    }
}

/// `GET /v1/ple-bank/status` — inspect the shared `.plebank` mount across all loaded models.
pub async fn ple_bank_status(
    State(state): ExtractedState,
    ple_ext: Option<Extension<PleBankExtension>>,
) -> Json<PleBankStatus> {
    let live_models = state.list_models().unwrap_or_default();
    let runtime = ple_ext
        .and_then(|Extension(ext)| ext.0)
        .or_else(|| get_server_ple_bank(&state));
    match runtime {
        Some(rt) => Json(rt.status(&live_models)),
        None => Json(PleBankStatus::unmounted(live_models)),
    }
}

/// Optionally prepend retrieved PLE bank context to a chat completion request when
/// `inject_context = true`.
pub(crate) fn maybe_inject_ple_context(
    runtime: &PleBankRuntime,
    request: &mut ChatCompletionRequest,
) {
    if !runtime.config().inject_context {
        return;
    }
    let query_text = match &request.messages {
        Either::Left(msgs) => msgs
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .and_then(|m| m.content.as_ref())
            .and_then(MessageContent::to_text),
        Either::Right(prompt) => Some(prompt.clone()),
    };
    let Some(query_text) = query_text else {
        return;
    };
    let Some(context_block) = runtime.format_context_block(&query_text) else {
        return;
    };

    match &mut request.messages {
        Either::Left(msgs) => {
            msgs.insert(
                0,
                Message {
                    content: Some(MessageContent::from_text(context_block)),
                    role: "system".to_string(),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                    reasoning_content: None,
                },
            );
        }
        Either::Right(prompt) => {
            *prompt = format!("{context_block}\n{prompt}");
        }
    }
}

fn parse_plebank_bytes(bytes: &[u8]) -> Result<(PleBankFormat, Vec<PleBankEntry>)> {
    if bytes.starts_with(PLEBANK_MAGIC) {
        if bytes.len() < PLEBANK_MAGIC.len() + 4 {
            bail!("truncated PLEBANK binary container header");
        }
        let header_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let header_end = 12usize
            .checked_add(header_len)
            .ok_or_else(|| anyhow::anyhow!("PLEBANK header length overflow"))?;
        if header_end > bytes.len() {
            bail!(
                "PLEBANK header length ({header_len}) exceeds file size ({})",
                bytes.len()
            );
        }
        let header_slice = &bytes[12..header_end];
        if header_slice.is_empty() {
            return Ok((PleBankFormat::BinaryContainer, Vec::new()));
        }
        let env: PleBankJsonEnvelope = serde_json::from_slice(header_slice)
            .context("invalid JSON metadata header in PLEBANK container")?;
        return Ok((PleBankFormat::BinaryContainer, env.entries));
    }

    if let Ok(text) = std::str::from_utf8(bytes) {
        let trimmed = text.trim();
        if trimmed.starts_with('{') {
            if let Ok(env) = serde_json::from_str::<PleBankJsonEnvelope>(trimmed) {
                return Ok((PleBankFormat::Json, env.entries));
            }
        } else if trimmed.starts_with('[') {
            if let Ok(entries) = serde_json::from_str::<Vec<PleBankEntry>>(trimmed) {
                return Ok((PleBankFormat::Json, entries));
            }
        }
        let mut jsonl_entries = Vec::new();
        let mut all_jsonl = true;
        for line in trimmed.lines().map(str::trim).filter(|l| !l.is_empty()) {
            if let Ok(entry) = serde_json::from_str::<PleBankEntry>(line) {
                jsonl_entries.push(entry);
            } else {
                all_jsonl = false;
                break;
            }
        }
        if all_jsonl && !jsonl_entries.is_empty() {
            return Ok((PleBankFormat::Jsonl, jsonl_entries));
        }
    }

    Ok((PleBankFormat::RawTable, Vec::new()))
}

fn tokenize_for_match(text: &str) -> HashSet<String> {
    text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .map(|w| w.to_ascii_lowercase())
        .filter(|w| w.len() >= 2)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn shared_ple_bank_mounts_once_across_zen_stack_with_arc_ptr_eq() {
        let mut tmp = tempfile::NamedTempFile::new().expect("create temp plebank");
        let payload = serde_json::json!({
            "entries": [
                { "id": "zen8-arch", "text": "Zen 8 uses looped GDN and shared zero-copy PLE bank.", "tags": ["zen8", "ple"] },
                { "id": "nano-draft", "text": "Zen 6 Nano 0.8B serves as shared speculative drafter.", "tags": ["draft", "nano"] }
            ]
        });
        tmp.write_all(payload.to_string().as_bytes()).unwrap();
        tmp.flush().unwrap();

        let cfg = PleBankConfig::new(tmp.path())
            .with_inject_context(true)
            .with_top_k(2)
            .with_min_score(0.2);
        let shared = PleBankRuntime::open(cfg).expect("open shared .plebank");
        assert_eq!(shared.vram_bytes(), 0);
        assert_eq!(shared.format(), PleBankFormat::Json);
        assert_eq!(shared.entry_count(), 2);

        let models = vec![
            "zen6-nano-0.8b".to_string(),
            "zen8-nano-4b".to_string(),
            "zen7-35b-a3b".to_string(),
            "zen8".to_string(),
        ];
        let mount_map = PleBankMountMap::mount_for_models(Arc::clone(&shared), &models);

        // Every model in the Zen stack MUST hold the exact same Arc<PleBankRuntime>.
        for id in &models {
            let model_rt = mount_map.get(id).expect("model must have shared PLE mount");
            assert!(
                Arc::ptr_eq(&shared, &model_rt),
                "model '{id}' must share the exact same Arc<PleBankRuntime> (zero duplicate mmap)"
            );
        }
        let m_zen7 = mount_map.get("zen7-35b-a3b").unwrap();
        let m_zen8 = mount_map.get("zen8").unwrap();
        assert!(Arc::ptr_eq(&m_zen7, &m_zen8));

        let status = shared.status(&models);
        assert!(status.mounted);
        assert!(status.shared);
        assert_eq!(status.vram_bytes, 0);
        assert_eq!(status.models, models);
        assert!(status.mount_id.is_some());

        // Verify deterministic retrieval, ranking, and context formatting.
        let hits = shared.query("shared speculative drafter nano");
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].id, "nano-draft");
        assert!(hits[0].score > hits[1].score);
        assert!(shared
            .format_context_block("shared speculative drafter nano")
            .unwrap()
            .contains("[PLE Bank Context]"));
    }

    #[test]
    fn binary_plebank_container_and_raw_table_open_zero_copy() {
        // Binary container: PLEBANK\0 + u32 LE header len + JSON + raw embedding bytes.
        let mut bin_file = tempfile::NamedTempFile::new().unwrap();
        let header = br#"{"entries":[{"id":"e1","text":"zero copy mmap","tags":["ple"]}]}"#;
        bin_file.write_all(PLEBANK_MAGIC).unwrap();
        bin_file
            .write_all(&(header.len() as u32).to_le_bytes())
            .unwrap();
        bin_file.write_all(header).unwrap();
        bin_file.write_all(&[0xDE, 0xAD, 0xBE, 0xEF]).unwrap();
        bin_file.flush().unwrap();

        let rt = PleBankRuntime::open(PleBankConfig::new(bin_file.path())).unwrap();
        assert_eq!(rt.format(), PleBankFormat::BinaryContainer);
        assert_eq!(rt.entry_count(), 1);
        assert_eq!(rt.vram_bytes(), 0);
        assert!(rt.as_bytes().ends_with(&[0xDE, 0xAD, 0xBE, 0xEF]));

        // Raw binary table (non-UTF8 bytes).
        let mut raw_file = tempfile::NamedTempFile::new().unwrap();
        raw_file.write_all(&[0xFF, 0x00, 0xAB, 0xCD, 0x12, 0x34]).unwrap();
        raw_file.flush().unwrap();

        let raw_rt = PleBankRuntime::open(PleBankConfig::new(raw_file.path())).unwrap();
        assert_eq!(raw_rt.format(), PleBankFormat::RawTable);
        assert_eq!(raw_rt.byte_len(), 6);
        assert_eq!(raw_rt.vram_bytes(), 0);
        assert_eq!(raw_rt.entry_count(), 0);
    }

    #[test]
    fn ple_bank_config_rejects_invalid_bounds() {
        assert!(PleBankConfig::new("").validate().is_err());
        assert!(PleBankConfig::new("/tmp/a.plebank")
            .with_top_k(0)
            .validate()
            .is_err());
        assert!(PleBankConfig::new("/tmp/a.plebank")
            .with_top_k(MAX_PLE_TOP_K + 1)
            .validate()
            .is_err());
        assert!(PleBankConfig::new("/tmp/a.plebank")
            .with_min_score(-0.1)
            .validate()
            .is_err());
        assert!(PleBankConfig::new("/tmp/a.plebank")
            .with_min_score(1.5)
            .validate()
            .is_err());
        assert!(PleBankConfig::new("/tmp/a.plebank")
            .with_min_score(f32::NAN)
            .validate()
            .is_err());
    }

    #[test]
    fn ple_bank_open_rejects_empty_missing_and_truncated_container_files() {
        // Missing file fails closed.
        assert!(PleBankRuntime::open(PleBankConfig::new("/nonexistent/missing.plebank")).is_err());

        // Empty 0-byte file fails closed.
        let empty = tempfile::NamedTempFile::new().unwrap();
        assert!(PleBankRuntime::open(PleBankConfig::new(empty.path())).is_err());

        // Truncated PLEBANK container header fails closed.
        let mut trunc = tempfile::NamedTempFile::new().unwrap();
        trunc.write_all(PLEBANK_MAGIC).unwrap();
        trunc.write_all(&999u32.to_le_bytes()).unwrap();
        trunc.write_all(b"{}").unwrap();
        trunc.flush().unwrap();
        assert!(PleBankRuntime::open(PleBankConfig::new(trunc.path())).is_err());

        // Unmounted status reports mounted=false, shared=false, vram_bytes=0.
        let unmounted = PleBankStatus::unmounted(vec!["zen7".to_string()]);
        assert!(!unmounted.mounted);
        assert!(!unmounted.shared);
        assert_eq!(unmounted.vram_bytes, 0);
        assert_eq!(unmounted.models, vec!["zen7".to_string()]);
    }
}
