//! Canonical `AutotuneProfile` JSON persistence (`~/.cache/hanzo-engine/autotune/<hw_fp>.json`)
//! and `<1 ms` zero-env-var startup default loader with strict CLI/env override precedence.

use std::collections::BTreeMap;
use std::fmt;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use super::discovery::{
    compute_hw_fingerprint, discover_hardware_identity, engine_revision_tag, BackendKind,
    HwIdentity, HwMicroProbe,
};
use crate::PagedCacheType;

pub const PROFILE_SCHEMA_VERSION: u32 = 1;
static TMP_NONCE: AtomicU64 = AtomicU64::new(1);

const GRAPH_ENV_KEYS: &[&str] = &[
    "ENGINE_CUDA_GRAPHS",
    "CUDA_GRAPHS",
    "HANZO_CUDA_GRAPHS",
    "ENGINE_ROCM_GRAPHS",
    "ROCM_GRAPHS",
    "HANZO_ROCM_GRAPHS",
    "ENGINE_METAL_GRAPHS",
    "METAL_GRAPHS",
    "HANZO_METAL_GRAPHS",
    "ENGINE_VK_GRAPHS",
    "VK_GRAPHS",
    "HANZO_VK_GRAPHS",
    "ENGINE_GRAPHS",
    "GRAPHS",
    "HANZO_GRAPHS",
    "ENGINE_PERF",
    "PERF",
    "HANZO_PERF",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphMode {
    Eager,
    CudaGraph,
    HipGraph,
    MetalCommandGraph,
    VkGraph,
}

impl GraphMode {
    pub const fn is_native_graph(self) -> bool {
        !matches!(self, Self::Eager)
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Eager => "eager",
            Self::CudaGraph => "cuda_graph",
            Self::HipGraph => "hip_graph",
            Self::MetalCommandGraph => "metal_command_graph",
            Self::VkGraph => "vk_graph",
        }
    }

    pub const fn env_key_for_backend(self, backend: BackendKind) -> Option<&'static str> {
        match backend {
            BackendKind::Cuda => Some("ENGINE_CUDA_GRAPHS"),
            BackendKind::Rocm => Some("ENGINE_ROCM_GRAPHS"),
            BackendKind::Metal => Some("ENGINE_METAL_GRAPHS"),
            BackendKind::Vulkan => Some("ENGINE_VK_GRAPHS"),
            BackendKind::Cpu => None,
        }
    }
}

impl fmt::Display for GraphMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvCacheDtype {
    Bf16,
    Fp8,
    #[serde(rename = "q8_0")]
    Q8_0,
}

impl KvCacheDtype {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
            Self::Q8_0 => "q8_0",
        }
    }

    pub const fn to_paged_cache_type(self) -> PagedCacheType {
        match self {
            Self::Bf16 => PagedCacheType::Auto,
            Self::Fp8 => PagedCacheType::F8E4M3,
            Self::Q8_0 => PagedCacheType::Int8,
        }
    }

    pub const fn bytes_scale(self) -> f64 {
        match self {
            Self::Bf16 => 1.0,
            Self::Fp8 | Self::Q8_0 => 0.5,
        }
    }
}

impl fmt::Display for KvCacheDtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ProfileKey {
    pub model_arch: String,
    pub quant_format: String,
}

impl ProfileKey {
    pub fn new(model_arch: &str, quant_format: &str) -> Self {
        Self {
            model_arch: normalize_key_part(model_arch, "default"),
            quant_format: normalize_key_part(quant_format, "auto"),
        }
    }

    pub fn canonical_key(&self) -> String {
        format!("{}::{}", self.model_arch, self.quant_format)
    }
}

fn normalize_key_part(raw: &str, fallback: &str) -> String {
    let cleaned: String = raw
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        fallback.to_string()
    } else {
        cleaned
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AutotuneSettings {
    pub graph_mode: GraphMode,
    pub graph_max_compute_per_buffer: usize,
    pub kv_cache_dtype: KvCacheDtype,
    pub paged_block_size: usize,
    pub prefill_chunk_size: usize,
    pub moe_stacked_threshold: usize,
    pub speculative_draft_k: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disagg_prompt_threshold_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub safe_pa_context_len: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AutotuneEntry {
    pub model_arch: String,
    pub quant_format: String,
    pub objective: String,
    #[serde(flatten)]
    pub settings: AutotuneSettings,
    pub parity_verified: bool,
    pub parity_token_hash: String,
    pub measured_tg_tok_s: f64,
    pub measured_pp_tok_s: f64,
    pub updated_unix_secs: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AutotuneProfile {
    pub schema_version: u32,
    pub hw_fp: String,
    pub engine_rev: String,
    pub identity: HwIdentity,
    pub probe: HwMicroProbe,
    pub entries: BTreeMap<String, AutotuneEntry>,
}

impl AutotuneProfile {
    pub fn new(hw_fp: String, identity: HwIdentity, probe: HwMicroProbe) -> Self {
        Self {
            schema_version: PROFILE_SCHEMA_VERSION,
            hw_fp,
            engine_rev: identity.engine_rev.clone(),
            identity,
            probe,
            entries: BTreeMap::new(),
        }
    }

    pub fn upsert_entry(&mut self, entry: AutotuneEntry) {
        let key = ProfileKey::new(&entry.model_arch, &entry.quant_format).canonical_key();
        self.entries.insert(key, entry);
    }

    pub fn resolve_verified_entry(
        &self,
        model_arch: &str,
        quant_format: &str,
    ) -> Option<(String, &AutotuneEntry)> {
        let keys = [
            ProfileKey::new(model_arch, quant_format).canonical_key(),
            ProfileKey::new(model_arch, "auto").canonical_key(),
            ProfileKey::new("default", quant_format).canonical_key(),
            ProfileKey::new("default", "auto").canonical_key(),
        ];
        keys.into_iter().find_map(|k| {
            let entry = self.entries.get(&k)?;
            (entry.parity_verified && !entry.parity_token_hash.is_empty()).then_some((k, entry))
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CliOverrides {
    pub graph_mode: bool,
    pub graph_max_compute_per_buffer: bool,
    pub kv_cache_dtype: bool,
    pub paged_block_size: bool,
    pub prefill_chunk_size: bool,
    pub moe_stacked_threshold: bool,
    pub speculative_draft_k: bool,
    pub disagg_prompt_threshold_tokens: bool,
    pub safe_pa_context_len: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppliedProfileReport {
    pub loaded: bool,
    pub load_elapsed_us: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profile_path: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entry_key: Option<String>,
    pub applied_settings: Vec<(String, String)>,
    pub skipped_overrides: Vec<(String, String)>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effective_settings: Option<AutotuneSettings>,
}

impl AppliedProfileReport {
    fn miss(load_elapsed_us: u64) -> Self {
        Self {
            loaded: false,
            load_elapsed_us,
            profile_path: None,
            entry_key: None,
            applied_settings: Vec::new(),
            skipped_overrides: Vec::new(),
            effective_settings: None,
        }
    }
}

pub fn default_cache_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("hanzo-engine").join("autotune");
        }
    }
    dirs::home_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join(".cache")
        .join("hanzo-engine")
        .join("autotune")
}

pub fn profile_path(cache_dir: &Path, hw_fp: &str) -> Result<PathBuf> {
    if hw_fp.is_empty()
        || !hw_fp
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        bail!("invalid hardware fingerprint for cache path: `{hw_fp}`");
    }
    Ok(cache_dir.join(format!("{hw_fp}.json")))
}

/// Atomically persist [`AutotuneProfile`] via same-directory temp file + `sync_all` + rename.
pub fn save_cached_profile(cache_dir: &Path, profile: &AutotuneProfile) -> Result<PathBuf> {
    if profile.schema_version != PROFILE_SCHEMA_VERSION {
        bail!(
            "unsupported autotune schema_version {} (expected {PROFILE_SCHEMA_VERSION})",
            profile.schema_version
        );
    }
    let final_path = profile_path(cache_dir, &profile.hw_fp)?;
    std::fs::create_dir_all(cache_dir).with_context(|| {
        format!(
            "failed to create autotune cache dir {}",
            cache_dir.display()
        )
    })?;
    let payload = serde_json::to_vec_pretty(profile)?;
    let nonce = TMP_NONCE.fetch_add(1, Ordering::Relaxed);
    let tmp_path = cache_dir.join(format!(
        ".{}.json.tmp.{}.{nonce}",
        profile.hw_fp,
        std::process::id()
    ));

    let write_res = (|| -> Result<()> {
        let mut f = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&tmp_path)?;
        f.write_all(&payload)?;
        f.write_all(b"\n")?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = std::fs::rename(&tmp_path, &final_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err)
            .with_context(|| format!("failed atomic rename -> {}", final_path.display()));
    }
    Ok(final_path)
}

/// Load a cached [`AutotuneProfile`], strictly invalidating on `schema_version`, `hw_fp`, or `engine_rev`.
pub fn load_cached_profile(
    cache_dir: &Path,
    expected_hw_fp: &str,
    expected_engine_rev: &str,
) -> Result<Option<AutotuneProfile>> {
    let path = profile_path(cache_dir, expected_hw_fp)?;
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("failed reading {}", path.display())),
    };
    let Ok(profile) = serde_json::from_slice::<AutotuneProfile>(&bytes) else {
        return Ok(None);
    };
    if profile.schema_version != PROFILE_SCHEMA_VERSION
        || profile.hw_fp != expected_hw_fp
        || profile.engine_rev != expected_engine_rev
    {
        return Ok(None);
    }
    Ok(Some(profile))
}

pub fn clear_cached_profile(cache_dir: &Path, hw_fp: &str) -> Result<bool> {
    let path = profile_path(cache_dir, hw_fp)?;
    match std::fs::remove_file(&path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e).with_context(|| format!("failed removing {}", path.display())),
    }
}

pub fn apply_cached_profile_defaults(
    hw_fp: &str,
    model_arch: &str,
    quant: &str,
) -> AppliedProfileReport {
    apply_cached_profile_defaults_with_overrides(
        &default_cache_dir(),
        hw_fp,
        &engine_revision_tag(),
        model_arch,
        quant,
        &CliOverrides::default(),
    )
}

pub fn apply_cached_profile_defaults_with_overrides(
    cache_dir: &Path,
    hw_fp: &str,
    engine_rev: &str,
    model_arch: &str,
    quant: &str,
    cli_overrides: &CliOverrides,
) -> AppliedProfileReport {
    apply_with_env_hooks(
        cache_dir,
        hw_fp,
        engine_rev,
        model_arch,
        quant,
        cli_overrides,
        |k| std::env::var_os(k).is_some_and(|v| !v.is_empty()),
        |k, v| std::env::set_var(k, v),
        |chunk| crate::set_paged_prefill_chunk_size(Some(chunk)),
    )
}

pub fn autoload_profile_for_current_host(
    force_cpu: bool,
    model_arch: &str,
    quant: &str,
    cli_overrides: &CliOverrides,
) -> (HwIdentity, String, AppliedProfileReport) {
    let identity = discover_hardware_identity(force_cpu);
    let hw_fp = compute_hw_fingerprint(&identity);
    let report = apply_cached_profile_defaults_with_overrides(
        &default_cache_dir(),
        &hw_fp,
        &identity.engine_rev,
        model_arch,
        quant,
        cli_overrides,
    );
    (identity, hw_fp, report)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_with_env_hooks<FGet, FSet, FChunk>(
    cache_dir: &Path,
    hw_fp: &str,
    engine_rev: &str,
    model_arch: &str,
    quant: &str,
    cli: &CliOverrides,
    mut env_is_set: FGet,
    mut env_set: FSet,
    mut set_chunk_hook: FChunk,
) -> AppliedProfileReport
where
    FGet: FnMut(&str) -> bool,
    FSet: FnMut(&str, &str),
    FChunk: FnMut(usize),
{
    let t0 = Instant::now();
    let elapsed_us = || u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);

    let Ok(Some(profile)) = load_cached_profile(cache_dir, hw_fp, engine_rev) else {
        return AppliedProfileReport::miss(elapsed_us());
    };
    let Some((entry_key, entry)) = profile.resolve_verified_entry(model_arch, quant) else {
        return AppliedProfileReport::miss(elapsed_us());
    };

    let s = &entry.settings;
    let backend = profile.identity.backend;
    let (mut applied, mut skipped) = (Vec::new(), Vec::new());

    let mut apply_one = |name: &str,
                         cli_set: bool,
                         check_keys: &[&str],
                         display_val: String,
                         write_pairs: &[(&str, &str)]|
     -> bool {
        if cli_set {
            skipped.push((name.to_string(), "cli".to_string()));
            return false;
        }
        if check_keys.iter().any(|k| env_is_set(k)) {
            skipped.push((name.to_string(), "env".to_string()));
            return false;
        }
        for &(k, v) in write_pairs {
            env_set(k, v);
        }
        applied.push((name.to_string(), display_val));
        true
    };

    if let Some(key) = s.graph_mode.env_key_for_backend(backend) {
        let v = if s.graph_mode.is_native_graph() {
            "1"
        } else {
            "0"
        };
        apply_one(
            "graph_mode",
            cli.graph_mode,
            GRAPH_ENV_KEYS,
            s.graph_mode.to_string(),
            &[(key, v)],
        );
    }

    let cb = s.graph_max_compute_per_buffer.to_string();
    let cb_writes: Vec<(&str, &str)> = if backend == BackendKind::Metal {
        vec![
            ("METAL_GRAPH_MAX_COMPUTE_PER_BUFFER", cb.as_str()),
            ("ENGINE_GRAPH_MAX_COMPUTE_PER_BUFFER", cb.as_str()),
        ]
    } else {
        vec![("ENGINE_GRAPH_MAX_COMPUTE_PER_BUFFER", cb.as_str())]
    };
    apply_one(
        "graph_max_compute_per_buffer",
        cli.graph_max_compute_per_buffer,
        &[
            "METAL_GRAPH_MAX_COMPUTE_PER_BUFFER",
            "ENGINE_GRAPH_MAX_COMPUTE_PER_BUFFER",
        ],
        cb.clone(),
        &cb_writes,
    );

    let mut apply_scalar = |name: &str, cli_set: bool, k1: &str, k2: &str, val: &str| -> bool {
        apply_one(name, cli_set, &[k1, k2], val.to_string(), &[(k1, val)])
    };
    apply_scalar(
        "kv_cache_dtype",
        cli.kv_cache_dtype,
        "ENGINE_KV_CACHE_DTYPE",
        "HANZO_KV_CACHE_DTYPE",
        s.kv_cache_dtype.as_str(),
    );
    apply_scalar(
        "paged_block_size",
        cli.paged_block_size,
        "ENGINE_PAGED_BLOCK_SIZE",
        "HANZO_PAGED_BLOCK_SIZE",
        &s.paged_block_size.to_string(),
    );
    if apply_scalar(
        "prefill_chunk_size",
        cli.prefill_chunk_size,
        "ENGINE_PREFILL_CHUNK_SIZE",
        "HANZO_PREFILL_CHUNK_SIZE",
        &s.prefill_chunk_size.to_string(),
    ) {
        set_chunk_hook(s.prefill_chunk_size);
    }
    apply_scalar(
        "moe_stacked_threshold",
        cli.moe_stacked_threshold,
        "ENGINE_MOE_STACKED_THRESHOLD",
        "HANZO_MOE_STACKED_THRESHOLD",
        &s.moe_stacked_threshold.to_string(),
    );
    apply_scalar(
        "speculative_draft_k",
        cli.speculative_draft_k,
        "ENGINE_SPECULATIVE_DRAFT_K",
        "HANZO_SPECULATIVE_DRAFT_K",
        &s.speculative_draft_k.to_string(),
    );
    let disagg = s
        .disagg_prompt_threshold_tokens
        .map_or_else(|| "disabled".to_string(), |t| t.to_string());
    apply_scalar(
        "disagg_prompt_threshold_tokens",
        cli.disagg_prompt_threshold_tokens,
        "ENGINE_DISAGG_PROMPT_THRESHOLD_TOKENS",
        "HANZO_DISAGG_PROMPT_THRESHOLD_TOKENS",
        &disagg,
    );
    if let Some(cap) = s.safe_pa_context_len {
        apply_scalar(
            "safe_pa_context_len",
            cli.safe_pa_context_len,
            "ENGINE_SAFE_PA_CONTEXT_LEN",
            "HANZO_SAFE_PA_CONTEXT_LEN",
            &cap.to_string(),
        );
    }

    AppliedProfileReport {
        loaded: true,
        load_elapsed_us: elapsed_us(),
        profile_path: profile_path(cache_dir, hw_fp).ok(),
        entry_key: Some(entry_key),
        applied_settings: applied,
        skipped_overrides: skipped,
        effective_settings: Some(s.clone()),
    }
}

pub(crate) fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}
