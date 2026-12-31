//! ## hanzo instance for server builder.

use std::sync::Arc;

use anyhow::{Context, Result};
use hanzo_engine::{
    get_auto_device_map_params, get_model_dtype, get_tgt_non_granular_index, paged_attn_supported,
    parse_isq_value, AddModelConfig, AutoDeviceMapParams, Builder, DefaultSchedulerMethod,
    DeviceLayerMapMetadata, DeviceMapMetadata, DeviceMapSetting, EngineConfig, Hanzo, Loader,
    LoaderBuilder, McpClientConfig, MemoryGpuConfig, ModelLoaderConfig, ModelSelected, MtpConfig,
    PagedAttentionConfig, PagedCacheType, SchedulerConfig, SearchCallback, SearchEmbeddingModel,
    TokenSource,
};
use hanzo_ml::Device;
use tracing::{debug, info, warn};

use crate::types::{LoadedPipeline, SharedState};
use std::collections::{HashMap, HashSet};

/// License gate for every embedder of the engine (node, CLI, pyo3) that goes through the server
/// builder. With `license-enforce`, a missing/invalid/expired/wrong-app license aborts the build so
/// the engine never opens its listener. Without it (dev), this is a no-op note.
#[cfg(feature = "license-enforce")]
fn enforce_license() -> Result<()> {
    match hanzo_engine::load_and_verify_license() {
        Ok(license) => {
            info!(
                "license OK: app={} holder={} exp={}",
                license.app_id, license.holder, license.exp
            );
            Ok(())
        }
        Err(e) => {
            anyhow::bail!(
                "engine license verification failed: {e}. This engine build ({}) requires a valid \
                 Hanzo-issued license token (set {} or {}). Refusing to start.",
                hanzo_engine::LICENSE_EXPECTED_APP_ID,
                hanzo_engine::license::LICENSE_TOKEN_ENV,
                hanzo_engine::license::LICENSE_FILE_ENV,
            )
        }
    }
}

#[cfg(not(feature = "license-enforce"))]
fn enforce_license() -> Result<()> {
    debug!("license enforcement disabled (dev build)");
    Ok(())
}

/// Configuration for a single model in a multi-model setup
#[derive(Clone, Debug, serde::Deserialize)]
pub struct ModelConfig {
    /// Configuration key for this model (human-friendly label)
    pub model_id: String,
    /// Optional alias used as the API model ID
    #[serde(default)]
    pub alias: Option<String>,
    /// Model selector
    pub model: ModelSelected,
    /// Model-specific chat template
    #[serde(default)]
    pub chat_template: Option<String>,
    /// Model-specific JINJA template
    #[serde(default)]
    pub jinja_explicit: Option<String>,
    /// Model-specific device layers
    #[serde(default)]
    pub num_device_layers: Option<Vec<String>>,
    /// Model-specific in-situ quantization
    #[serde(default)]
    pub in_situ_quant: Option<String>,
    /// Hugging Face revision (commit, branch or tag) to load; `main` when unset.
    #[serde(default)]
    pub revision: Option<String>,
    /// Optional `model_id` or `alias` of another model in the same multi-model config whose
    /// already-loaded pipeline is reused as this model's speculative drafter (0 duplicate VRAM).
    #[serde(default)]
    pub draft_model_id: Option<String>,
    /// Optional standalone draft model path or repo ID (auto-detects local safetensors
    /// directories as `Plain` or `.gguf` files as `GGUF`).
    #[serde(default)]
    pub draft_model_path: Option<String>,
    /// Optional speculative draft tokens proposed per target verification step (`1..=16`).
    #[serde(default)]
    pub draft_gamma: Option<usize>,
}

impl ModelConfig {
    pub fn new(model_id: String, model: ModelSelected) -> Self {
        Self {
            model_id,
            alias: None,
            model,
            chat_template: None,
            jinja_explicit: None,
            num_device_layers: None,
            in_situ_quant: None,
            revision: None,
            draft_model_id: None,
            draft_model_path: None,
            draft_gamma: None,
        }
    }

    pub fn with_chat_template(mut self, chat_template: String) -> Self {
        self.chat_template = Some(chat_template);
        self
    }

    pub fn with_alias(mut self, alias: String) -> Self {
        self.alias = Some(alias);
        self
    }

    pub fn with_jinja_explicit(mut self, jinja_explicit: String) -> Self {
        self.jinja_explicit = Some(jinja_explicit);
        self
    }

    pub fn with_num_device_layers(mut self, num_device_layers: Vec<String>) -> Self {
        self.num_device_layers = Some(num_device_layers);
        self
    }

    pub fn with_in_situ_quant(mut self, in_situ_quant: String) -> Self {
        self.in_situ_quant = Some(in_situ_quant);
        self
    }

    pub fn with_revision(mut self, revision: String) -> Self {
        self.revision = Some(revision);
        self
    }

    pub fn with_draft_model_id(mut self, draft_model_id: String) -> Self {
        self.draft_model_id = Some(draft_model_id);
        self
    }

    pub fn with_draft_model_id_optional(mut self, draft_model_id: Option<String>) -> Self {
        if let Some(id) = draft_model_id {
            self = self.with_draft_model_id(id);
        }
        self
    }

    pub fn with_draft_model_path(mut self, draft_model_path: String) -> Self {
        self.draft_model_path = Some(draft_model_path);
        self
    }

    pub fn with_draft_model_path_optional(mut self, draft_model_path: Option<String>) -> Self {
        if let Some(path) = draft_model_path {
            self = self.with_draft_model_path(path);
        }
        self
    }

    pub fn with_draft_gamma(mut self, draft_gamma: usize) -> Self {
        self.draft_gamma = Some(draft_gamma);
        self
    }

    pub fn with_draft_gamma_optional(mut self, draft_gamma: Option<usize>) -> Self {
        if let Some(gamma) = draft_gamma {
            self = self.with_draft_gamma(gamma);
        }
        self
    }
}

/// Top-level multi-model JSON configuration supporting BOTH:
/// - New object schema: `{ "ple_bank": { ... }, "default_model_id": "...", "models": [ ... ] }`
/// - Legacy array schema: `[ { "model_id": "...", "model": { ... } }, ... ]`
/// - Legacy map schema: `{ "model-a": { "Plain": { ... } }, ... }`
#[derive(Clone, Debug, serde::Deserialize)]
pub struct MultiModelConfig {
    /// Optional shared `.plebank` mounted ONCE across all models in the server (`0 B` GPU VRAM).
    #[serde(default)]
    pub ple_bank: Option<crate::ple_adapters::PleBankConfig>,
    /// Optional default model ID when requests omit `model`.
    #[serde(default)]
    pub default_model_id: Option<String>,
    /// Models to load in this server process.
    pub models: Vec<ModelConfig>,
}

/// Validate a speculative `draft_gamma` value (`1..=16`).
pub fn validate_draft_gamma(gamma: usize) -> Result<usize> {
    let min = hanzo_engine::speculative::SPECULATIVE_DRAFT_K_MIN;
    let max = hanzo_engine::speculative::SPECULATIVE_DRAFT_K_MAX;
    if !(min..=max).contains(&gamma) {
        anyhow::bail!("draft_gamma ({gamma}) must be within {min}..={max}");
    }
    Ok(gamma)
}

/// Returns `true` when `dir` is a local safetensors checkpoint directory containing
/// `config.json` and at least one `*.safetensors` file (or `model.safetensors.index.json`).
pub fn is_local_safetensors_dir(dir: &std::path::Path) -> bool {
    if !dir.is_dir() || !dir.join("config.json").is_file() {
        return false;
    }
    if dir.join("model.safetensors.index.json").is_file() {
        return true;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let p = entry.path();
        p.is_file()
            && p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
    })
}

/// Build a draft [`ModelSelected`] from a draft model ID/path and optional GGUF filename:
/// - If `draft_quantized_file` is `Some` (non-empty) -> [`ModelSelected::GGUF`] (preserves exact GGUF behavior).
/// - If `draft_model` ends with `.gguf` -> [`ModelSelected::GGUF`] (splitting parent dir + filename).
/// - If `draft_model` is a local safetensors directory (`config.json` + `*.safetensors`) -> [`ModelSelected::Plain`].
/// - Otherwise -> [`ModelSelected::GGUF`] (preserves exact legacy fallback behavior).
pub fn select_draft_model_from_path(
    draft_model: &str,
    draft_quantized_file: Option<&str>,
    max_seq_len: usize,
    max_batch_size: usize,
) -> ModelSelected {
    let explicit_file = draft_quantized_file
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if let Some(quantized_filename) = explicit_file {
        return ModelSelected::GGUF {
            tok_model_id: None,
            quantized_model_id: draft_model.to_string(),
            quantized_filename: quantized_filename.to_string(),
            dtype: hanzo_engine::ModelDType::Auto,
            topology: None,
            rope_yarn_factor: None,
            max_seq_len,
            max_batch_size,
        };
    }

    let path = std::path::Path::new(draft_model);
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        let dir = path
            .parent()
            .map(|d| {
                if d.as_os_str().is_empty() {
                    ".".to_string()
                } else {
                    d.to_string_lossy().to_string()
                }
            })
            .unwrap_or_else(|| ".".to_string());
        let file = path
            .file_name()
            .map(|f| f.to_string_lossy().to_string())
            .unwrap_or_else(|| draft_model.to_string());
        return ModelSelected::GGUF {
            tok_model_id: None,
            quantized_model_id: dir,
            quantized_filename: file,
            dtype: hanzo_engine::ModelDType::Auto,
            topology: None,
            rope_yarn_factor: None,
            max_seq_len,
            max_batch_size,
        };
    }

    if is_local_safetensors_dir(path) {
        return ModelSelected::Plain {
            model_id: draft_model.to_string(),
            tokenizer_json: None,
            arch: None,
            dtype: hanzo_engine::ModelDType::Auto,
            topology: None,
            organization: None,
            write_uqff: None,
            from_uqff: None,
            imatrix: None,
            calibration_file: None,
            max_seq_len,
            max_batch_size,
            hf_cache_path: None,
            matformer_config_path: None,
            matformer_slice_name: None,
        };
    }

    ModelSelected::GGUF {
        tok_model_id: None,
        quantized_model_id: draft_model.to_string(),
        quantized_filename: String::new(),
        dtype: hanzo_engine::ModelDType::Auto,
        topology: None,
        rope_yarn_factor: None,
        max_seq_len,
        max_batch_size,
    }
}

#[derive(Clone, serde::Deserialize)]
struct LegacyMapModelConfigParsed {
    #[serde(flatten)]
    model: ModelSelected,
    #[serde(default)]
    alias: Option<String>,
    #[serde(default)]
    chat_template: Option<String>,
    #[serde(default)]
    jinja_explicit: Option<String>,
    #[serde(default)]
    num_device_layers: Option<Vec<String>>,
    #[serde(default)]
    in_situ_quant: Option<String>,
    #[serde(default)]
    revision: Option<String>,
    #[serde(default)]
    draft_model_id: Option<String>,
    #[serde(default)]
    draft_model_path: Option<String>,
    #[serde(default)]
    draft_gamma: Option<usize>,
}

/// Parse a multi-model JSON configuration from either:
/// 1. Legacy JSON array: `[ { "model_id": ..., "model": ... }, ... ]`
/// 2. New top-level JSON object: `{ "ple_bank": { ... }, "default_model_id": ..., "models": [ ... ] }`
/// 3. Legacy map-keyed JSON object: `{ "model-a": { "Plain": ... }, ... }`
///
/// Always validates `ple_bank`, `default_model_id`, `draft_gamma`, and `draft_model_id` graphs
/// fail-closed before returning.
pub fn parse_multi_model_config_json(raw: &str) -> Result<MultiModelConfig> {
    let value: serde_json::Value =
        serde_json::from_str(raw).context("Failed to parse multi-model JSON config")?;

    let config = match &value {
        serde_json::Value::Array(_) => {
            let models: Vec<ModelConfig> = serde_json::from_value(value)
                .context("Failed to parse multi-model JSON array config")?;
            MultiModelConfig {
                ple_bank: None,
                default_model_id: None,
                models,
            }
        }
        serde_json::Value::Object(map) if map.contains_key("models") => {
            serde_json::from_value::<MultiModelConfig>(value)
                .context("Failed to parse multi-model JSON object config")?
        }
        serde_json::Value::Object(_) => {
            let map_parsed: indexmap::IndexMap<String, LegacyMapModelConfigParsed> =
                serde_json::from_value(value)
                    .context("Failed to parse legacy map-keyed multi-model JSON config")?;
            let models = map_parsed
                .into_iter()
                .map(|(model_id, parsed)| ModelConfig {
                    model_id,
                    alias: parsed.alias,
                    model: parsed.model,
                    chat_template: parsed.chat_template,
                    jinja_explicit: parsed.jinja_explicit,
                    num_device_layers: parsed.num_device_layers,
                    in_situ_quant: parsed.in_situ_quant,
                    revision: parsed.revision,
                    draft_model_id: parsed.draft_model_id,
                    draft_model_path: parsed.draft_model_path,
                    draft_gamma: parsed.draft_gamma,
                })
                .collect();
            MultiModelConfig {
                ple_bank: None,
                default_model_id: None,
                models,
            }
        }
        _ => anyhow::bail!(
            "Multi-model JSON config must be either a JSON array of model entries or an object with \"models\""
        ),
    };

    validate_multi_model_config(&config)?;
    Ok(config)
}

/// Validate a complete [`MultiModelConfig`] (models, `draft_model_id` graph, `draft_gamma`,
/// `default_model_id`, and optional `ple_bank`).
pub fn validate_multi_model_config(config: &MultiModelConfig) -> Result<()> {
    if let Some(ref ple) = config.ple_bank {
        ple.validate()?;
    }
    validate_multi_model_configs(&config.models)?;
    if let Some(ref default_id) = config.default_model_id {
        let found = config.models.iter().any(|m| {
            m.model_id == *default_id || m.alias.as_deref() == Some(default_id.as_str())
        });
        if !found {
            anyhow::bail!(
                "default_model_id '{default_id}' does not match any model_id or alias in models"
            );
        }
    }
    Ok(())
}

/// Validate a slice of [`ModelConfig`]s fail-closed:
/// - Non-empty list.
/// - No ambiguous/duplicate config IDs.
/// - Every `draft_gamma` is within `1..=16`.
/// - No model specifies both `draft_model_id` and `draft_model_path`.
/// - Every `draft_model_id` resolves to an existing non-adapter model in the same config.
/// - No self-drafting or cyclic `draft_model_id` chains.
pub fn validate_multi_model_configs(models: &[ModelConfig]) -> Result<()> {
    if models.is_empty() {
        anyhow::bail!("No models configured for multi-model mode");
    }

    let mut id_to_idx: HashMap<&str, usize> = HashMap::new();
    for (idx, m) in models.iter().enumerate() {
        if m.model_id.trim().is_empty() {
            anyhow::bail!("models[{idx}].model_id must be non-empty");
        }
        if let Some(prev) = id_to_idx.insert(m.model_id.as_str(), idx) {
            anyhow::bail!(
                "Duplicate model_id '{}' in multi-model config (indices {prev} and {idx})",
                m.model_id
            );
        }
        if let Some(ref alias) = m.alias {
            if alias != &m.model_id {
                if let Some(prev) = id_to_idx.insert(alias.as_str(), idx) {
                    anyhow::bail!(
                        "Duplicate model alias '{alias}' in multi-model config (indices {prev} and {idx})"
                    );
                }
            }
        }
    }

    // Track which entries will attach as SwitchLinear/CompressedDelta adapters onto a base model
    // rather than loading an independent pipeline.
    let base_keys: HashSet<BaseModelKey> = models
        .iter()
        .filter(|m| switch_linear_adapter_path(&m.model).is_none())
        .filter_map(|m| base_model_key(&m.model))
        .collect();
    let is_dependent_adapter = |m: &ModelConfig| -> bool {
        switch_linear_adapter_path(&m.model).is_some()
            && base_model_key(&m.model).is_some_and(|k| base_keys.contains(&k))
    };

    let mut draft_edges: Vec<Option<usize>> = vec![None; models.len()];
    for (idx, m) in models.iter().enumerate() {
        if let Some(gamma) = m.draft_gamma {
            validate_draft_gamma(gamma)?;
        }
        if m.draft_model_id.is_some() && m.draft_model_path.is_some() {
            anyhow::bail!(
                "model '{}' cannot specify both draft_model_id and draft_model_path",
                m.model_id
            );
        }
        if let Some(ref draft_id) = m.draft_model_id {
            let trimmed = draft_id.trim();
            if trimmed.is_empty() {
                anyhow::bail!("model '{}' has empty draft_model_id", m.model_id);
            }
            let Some(&target_idx) = id_to_idx.get(trimmed) else {
                anyhow::bail!(
                    "model '{}' references unknown draft_model_id '{}'",
                    m.model_id,
                    draft_id
                );
            };
            if target_idx == idx {
                anyhow::bail!(
                    "model '{}' cannot reference itself as draft_model_id '{}'",
                    m.model_id,
                    draft_id
                );
            }
            if is_dependent_adapter(&models[target_idx]) {
                anyhow::bail!(
                    "model '{}' cannot use adapter-only entry '{}' as draft_model_id; reference a standalone base model",
                    m.model_id,
                    draft_id
                );
            }
            draft_edges[idx] = Some(target_idx);
        }
    }

    // Cycle detection across draft_model_id edges (0 = unvisited, 1 = visiting, 2 = done).
    let mut state = vec![0u8; models.len()];
    for start in 0..models.len() {
        if state[start] != 0 {
            continue;
        }
        let mut cur = start;
        let mut path = Vec::new();
        while state[cur] == 0 {
            state[cur] = 1;
            path.push(cur);
            match draft_edges[cur] {
                Some(next) if state[next] == 1 => {
                    anyhow::bail!(
                        "cyclic draft_model_id dependency detected involving '{}' -> '{}'",
                        models[cur].model_id,
                        models[next].model_id
                    );
                }
                Some(next) if state[next] == 0 => {
                    cur = next;
                }
                _ => break,
            }
        }
        for node in path {
            state[node] = 2;
        }
    }

    Ok(())
}

pub mod defaults {
    use super::SearchEmbeddingModel;
    // Provides the default values used for the hanzo instance for server.
    // These defaults can be used for CLI argument fallbacks, config loading, or general initialization.

    use std::sync::Arc;

    use hanzo_engine::PagedCacheType;

    pub const DEVICE: Option<hanzo_ml::Device> = None;
    pub const SEED: Option<u64> = None;
    pub const LOG: Option<String> = None;
    pub const MODEL: Option<hanzo_engine::ModelSelected> = None;
    pub const MAX_SEQS: usize = 16;
    pub const NO_KV_CACHE: bool = false;
    pub const CHAT_TEMPLATE: Option<String> = None;
    pub const JINJA_EXPLICIT: Option<String> = None;
    pub const INTERACTIVE_MODE: bool = false;
    pub const PREFIX_CACHE_N: usize = 16;
    pub const NUM_DEVICE_LAYERS: Option<Vec<String>> = None;
    pub const IN_SITU_QUANT: Option<String> = None;
    pub const PAGED_ATTN_GPU_MEM: Option<usize> = None;
    pub const PAGED_ATTN_GPU_MEM_USAGE: Option<f32> = None;
    pub const PAGED_CTXT_LEN: Option<usize> = None;
    pub const PAGED_ATTN_BLOCK_SIZE: Option<usize> = None;
    pub const PAGED_ATTN: Option<bool> = None;
    pub const CPU: bool = false;
    pub const ENABLE_SEARCH: bool = false;
    pub const SEARCH_EMBEDDING_MODEL: Option<SearchEmbeddingModel> = None;
    pub const TOKEN_SOURCE: hanzo_engine::TokenSource = hanzo_engine::TokenSource::CacheToken;
    pub const SEARCH_CALLBACK: Option<Arc<hanzo_engine::SearchCallback>> = None;
    pub const PAGED_CACHE_TYPE: PagedCacheType = PagedCacheType::Auto;
    pub const MTP_CONFIG: Option<hanzo_engine::MtpConfig> = None;
    pub const DRAFT_MODEL: Option<hanzo_engine::ModelSelected> = None;
    pub const PROMPT_LOOKUP_NGRAM: Option<usize> = None;
    pub const SA_BYPASS_THRESHOLD: Option<usize> = None;
    pub const DFLASH: Option<(String, usize)> = None;
    /// Shortest tail n-gram prompt-lookup will match on (Hugging Face / apoorvumang parity:
    /// search down to a single token).
    pub const PROMPT_LOOKUP_NGRAM_MIN: usize = 1;
    pub const GAMMA: usize = 4;
}

/// A builder for creating a hanzo instance with configured options for the hanzo server.
///
/// ### Examples
///
/// Basic usage:
/// ```ignore
/// use hanzo_server_core::server::ServerBuilder;
///
/// let args = Args::parse();
///
/// let hanzo = ServerBuilder::new()
///        .with_model(args.model)
///        .with_max_seqs(args.max_seqs)
///        .with_no_kv_cache(args.no_kv_cache)
///        .with_token_source(args.token_source)
///        .with_interactive_mode(args.interactive_mode)
///        .with_prefix_cache_n(args.prefix_cache_n)
///        .with_paged_attn(args.paged_attn)
///        .with_cpu(args.cpu)
///        .with_enable_search(args.enable_search)
///        .with_seed_optional(args.seed)
///        .with_log_optional(args.log)
///        .with_chat_template_optional(args.chat_template)
///        .with_jinja_explicit_optional(args.jinja_explicit)
///        .with_num_device_layers_optional(args.num_device_layers)
///        .with_in_situ_quant_optional(args.in_situ_quant)
///        .with_paged_attn_gpu_mem_optional(args.paged_attn_gpu_mem)
///        .with_paged_attn_gpu_mem_usage_optional(args.paged_attn_gpu_mem_usage)
///        .with_paged_ctxt_len_optional(args.paged_ctxt_len)
///        .with_paged_attn_block_size_optional(args.paged_attn_block_size)
///        .build()
///        .await?;
/// ```
pub struct ServerBuilder {
    /// The Hanzo device to use for model execution (CPU, CUDA, Metal, etc.).
    device: Option<Device>,

    /// Integer seed to ensure reproducible random number generation.
    seed: Option<u64>,

    /// Log all responses and requests to this file
    log: Option<String>,

    /// Model selector (for single-model mode, deprecated in favor of models)
    model: Option<ModelSelected>,

    /// Optional API id override for single-model mode.
    model_id_override: Option<String>,

    /// Multiple model configurations (for multi-model mode)
    models: Vec<ModelConfig>,

    /// Default model ID to use when none is specified in requests
    default_model_id: Option<String>,

    /// Maximum running sequences at any time. If the `tgt_non_granular_index` flag is set for X-LoRA models, this will be set to 1.
    max_seqs: usize,

    /// Whether `max_seqs` was explicitly set by the caller (`--max-seqs` / `.with_max_seqs(...)`);
    /// when `false`, `AutoHardwareProfile::resolve_max_seqs` selects a safe default from device
    /// hardware and unified-memory headroom.
    max_seqs_explicit: bool,

    /// Use no KV cache.
    no_kv_cache: bool,

    /// Chat template file with a JINJA file with `messages`, `add_generation_prompt`, `bos_token`, `eos_token`, and `unk_token` as inputs.
    /// Used if the automatic deserialization fails. If this ends with `.json` (ie., it is a file) then that template is loaded.
    chat_template: Option<String>,

    /// Explicit JINJA chat template file (.jinja) to be used. If specified, this overrides all other chat templates.
    jinja_explicit: Option<String>,

    /// Source of the token for authentication.
    /// Can be in the formats: `literal:<value>`, `env:<value>`, `path:<value>`, `cache` to use a cached token, or `none` to use no token.
    /// Defaults to `cache`.
    token_source: TokenSource,

    /// Enter interactive mode instead of serving a chat server.
    interactive_mode: bool,

    /// Load the model only to write its weights in another format, and serve nobody.
    converts: bool,

    /// Number of prefix caches to hold on the device. Other caches are evicted to the CPU based on a LRU strategy.
    prefix_cache_n: usize,

    /// NOTE: This can be omitted to use automatic device mapping!
    /// Number of device layers to load and run on GPU(s). All others will be on the CPU.
    /// If one GPU is used, then this value should be an integer. Otherwise, it follows the following pattern:
    /// ORD:NUM;... Where ORD is a unique device ordinal and NUM is the number of layers for that device.
    num_device_layers: Option<Vec<String>>,

    /// In-situ quantization to apply.
    in_situ_quant: Option<String>,

    /// GPU memory to allocate for KV cache with PagedAttention in MBs.
    /// PagedAttention is supported on CUDA and Metal. It is automatically activated on CUDA but not on Metal.
    /// The priority is as follows: `pa-ctxt-len` > `pa-gpu-mem-usage` > `pa-gpu-mem`.
    paged_attn_gpu_mem: Option<usize>,

    /// Percentage of GPU memory to utilize after allocation of KV cache with PagedAttention, from 0 to 1.
    /// If this is not set and the device is CUDA, it will default to `0.9`.
    /// PagedAttention is supported on CUDA and Metal. It is automatically activated on CUDA but not on Metal.
    /// The priority is as follows: `pa-ctxt-len` > `pa-gpu-mem-usage` > `pa-gpu-mem`.
    paged_attn_gpu_mem_usage: Option<f32>,

    /// Total context length to allocate the KV cache for (total number of tokens which the KV cache can hold).
    /// PagedAttention is supported on CUDA and Metal. It is automatically activated on CUDA but not on Metal.
    /// The priority is as follows: `pa-ctxt-len` > `pa-gpu-mem-usage` > `pa-gpu-mem`.
    /// This is the default setting, and it defaults to the `max-seq-len` specified in after the model type.
    paged_ctxt_len: Option<usize>,

    /// Block size (number of tokens per block) for PagedAttention. If this is not set and the device is CUDA, it will default to 32.
    /// PagedAttention is supported on CUDA and Metal. It is automatically activated on CUDA but not on Metal.
    paged_attn_block_size: Option<usize>,

    /// Maximum prompt tokens executed per yielded paged-attention prefill step
    /// (default 4096; overrides `HANZO_PREFILL_CHUNK_SIZE` / `ENGINE_PREFILL_CHUNK_SIZE`).
    prefill_chunk_size: Option<usize>,

    /// Enables or disables PagedAttention. By default, PagedAttention is enabled on CUDA and disabled on Metal (and not supported on CPU). Use this to override the default behavior.
    paged_attn: Option<bool>,

    /// Use CPU only
    cpu: bool,

    /// Enable searching compatible with the OpenAI `web_search_options` setting. This loads the selected search embedding reranker (EmbeddingGemma by default).
    enable_search: bool,

    /// Specify which built-in search embedding model to load.
    search_embedding_model: Option<SearchEmbeddingModel>,

    /// Optional override search callback
    search_callback: Option<Arc<SearchCallback>>,

    /// Optional MCP client configuration
    mcp_client_config: Option<McpClientConfig>,

    /// PagedAttention KV cache type
    paged_cache_type: PagedCacheType,

    /// Optional MTP assistant configuration.
    mtp_config: Option<MtpConfig>,

    /// Optional draft model for classic draft+target speculative decoding.
    draft_model: Option<ModelSelected>,

    /// Optional max n-gram for prompt-lookup speculative decoding (no draft model).
    prompt_lookup_ngram: Option<usize>,
    /// Optional SA_SPEC bypass threshold for MTP/DFlash + suffix lookup.
    sa_bypass_threshold: Option<usize>,

    /// Optional DFlash 2 block-diffusion draft: `(checkpoint_dir, block_size)`, where a
    /// `block_size` of 0 drafts the checkpoint's full trained block.
    dflash: Option<(String, usize)>,

    /// Explicitly opt out of automatic Zen 7 DFlash 2 discovery (`--no-dflash`).
    no_dflash: bool,

    /// Optional Latent Sparse Attention (Paged-LSA) config.
    lsa: Option<hanzo_engine::LsaConfig>,

    /// Explicitly opt out of default-on Latent Sparse Attention (`--no-lsa`).
    no_lsa: bool,

    /// Optional Unlimited QSA Sliding Window config (opt-in; default OFF).
    qsa_sliding_window: Option<hanzo_engine::QsaSlidingWindowConfig>,

    /// Optional Zen 8 Kai-Gated Eviction-to-TTT-MLP config (opt-in; default OFF).
    zen8_ttt: Option<hanzo_engine::Zen8TttConfig>,

    /// Draft tokens proposed per target verification step.
    gamma: usize,

    /// Disable EOS token stopping (generate until max_len regardless of EOS)
    disable_eos_stop: bool,

    /// Python code execution configuration
    code_exec_config: Option<hanzo_engine::CodeExecutionConfig>,

    /// Optional shared `.plebank` configuration mounted ONCE across all models (`0 B` GPU VRAM).
    ple_bank: Option<crate::ple_adapters::PleBankConfig>,

    /// Optional pre-opened shared `Arc<PleBankRuntime>` (takes precedence over `ple_bank`).
    shared_ple_bank: Option<Arc<crate::ple_adapters::PleBankRuntime>>,
}

impl Default for ServerBuilder {
    /// Creates a new builder with default configuration.
    fn default() -> Self {
        Self {
            device: defaults::DEVICE,
            seed: defaults::SEED,
            log: defaults::LOG,
            model: defaults::MODEL,
            model_id_override: None,
            models: Vec::new(),
            default_model_id: None,
            max_seqs: defaults::MAX_SEQS,
            max_seqs_explicit: false,
            no_kv_cache: defaults::NO_KV_CACHE,
            chat_template: defaults::CHAT_TEMPLATE,
            jinja_explicit: defaults::JINJA_EXPLICIT,
            token_source: defaults::TOKEN_SOURCE,
            interactive_mode: defaults::INTERACTIVE_MODE,
            converts: false,
            prefix_cache_n: defaults::PREFIX_CACHE_N,
            num_device_layers: defaults::NUM_DEVICE_LAYERS,
            in_situ_quant: defaults::IN_SITU_QUANT,
            paged_attn_gpu_mem: defaults::PAGED_ATTN_GPU_MEM,
            paged_attn_gpu_mem_usage: defaults::PAGED_ATTN_GPU_MEM_USAGE,
            paged_ctxt_len: defaults::PAGED_CTXT_LEN,
            paged_attn_block_size: defaults::PAGED_ATTN_BLOCK_SIZE,
            prefill_chunk_size: None,
            paged_attn: defaults::PAGED_ATTN,
            cpu: defaults::CPU,
            enable_search: defaults::ENABLE_SEARCH,
            search_embedding_model: defaults::SEARCH_EMBEDDING_MODEL,
            search_callback: defaults::SEARCH_CALLBACK,
            mcp_client_config: None,
            paged_cache_type: defaults::PAGED_CACHE_TYPE,
            mtp_config: defaults::MTP_CONFIG,
            draft_model: defaults::DRAFT_MODEL,
            prompt_lookup_ngram: defaults::PROMPT_LOOKUP_NGRAM,
            sa_bypass_threshold: defaults::SA_BYPASS_THRESHOLD,
            dflash: defaults::DFLASH,
            no_dflash: false,
            lsa: None,
            no_lsa: false,
            qsa_sliding_window: None,
            zen8_ttt: None,
            gamma: defaults::GAMMA,
            disable_eos_stop: false,
            code_exec_config: None,
            ple_bank: None,
            shared_ple_bank: None,
        }
    }
}

impl ServerBuilder {
    /// Creates a new `ServerBuilder` with default settings.
    ///
    /// This is equivalent to calling `Default::default()`.
    ///
    /// ### Examples
    ///
    /// ```ignore
    /// use hanzo_server_core::server::ServerBuilder;
    ///
    /// let builder = hanzo_server_core::server::ServerBuilder::new();
    /// ```
    pub fn new() -> Self {
        Default::default()
    }

    /// Sets the Hanzo device to use for model execution.
    pub fn with_device(mut self, device: Device) -> Self {
        self.device = Some(device);
        self
    }

    /// Sets the random seed for deterministic model behavior.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Sets the random seed if provided.
    pub fn with_seed_optional(mut self, seed: Option<u64>) -> Self {
        if let Some(seed) = seed {
            self = self.with_seed(seed);
        }
        self
    }

    /// Sets the logging configuration.
    pub fn with_log(mut self, log: String) -> Self {
        self.log = Some(log);
        self
    }

    /// Sets the logging configuration if provided.
    pub fn with_log_optional(mut self, log: Option<String>) -> Self {
        if let Some(log) = log {
            self = self.with_log(log);
        }
        self
    }

    /// Sets the model to be used.
    pub fn with_model(mut self, model: ModelSelected) -> Self {
        self.model = Some(model);
        self
    }

    /// Set the API id presented to clients in single-model mode.
    pub fn with_model_id_override(mut self, id: impl Into<String>) -> Self {
        self.model_id_override = Some(id.into());
        self
    }

    /// Optional variant of [`Self::with_model_id_override`].
    pub fn with_model_id_override_optional(mut self, id: Option<String>) -> Self {
        if let Some(id) = id {
            self.model_id_override = Some(id);
        }
        self
    }

    /// Add a model to the multi-model configuration.
    pub fn with_model_config(mut self, model_config: ModelConfig) -> Self {
        self.models.push(model_config);
        self
    }

    /// Add multiple models to the multi-model configuration.
    pub fn with_model_configs(mut self, model_configs: Vec<ModelConfig>) -> Self {
        self.models.extend(model_configs);
        self
    }

    /// Set the default model ID to use when none is specified in requests.
    pub fn with_default_model_id(mut self, default_model_id: String) -> Self {
        self.default_model_id = Some(default_model_id);
        self
    }

    /// Add a model configuration.
    pub fn add_model_config(mut self, config: ModelConfig) -> Self {
        self.models.push(config);
        self
    }

    /// Add a model with just an ID and ModelSelected (convenience method).
    pub fn add_model(mut self, model_id: String, model: ModelSelected) -> Self {
        self.models.push(ModelConfig::new(model_id, model));
        self
    }

    /// Add a model with a custom alias used for API requests.
    pub fn add_model_with_alias(
        mut self,
        model_id: String,
        alias: String,
        model: ModelSelected,
    ) -> Self {
        self.models
            .push(ModelConfig::new(model_id, model).with_alias(alias));
        self
    }

    /// Sets the maximum number of concurrent sequences.
    pub fn with_max_seqs(mut self, max_seqs: usize) -> Self {
        self.max_seqs = max_seqs;
        self.max_seqs_explicit = true;
        self
    }

    /// Sets the maximum number of concurrent sequences if explicitly provided; otherwise leaves
    /// `max_seqs` to be auto-tuned by [`crate::auto_profile::AutoHardwareProfile`].
    pub fn with_max_seqs_optional(mut self, max_seqs: Option<usize>) -> Self {
        if let Some(max_seqs) = max_seqs {
            self = self.with_max_seqs(max_seqs);
        }
        self
    }

    /// Sets whether to disable the key-value cache.
    pub fn with_no_kv_cache(mut self, no_kv_cache: bool) -> Self {
        self.no_kv_cache = no_kv_cache;
        self
    }

    /// Sets the chat template configuration.
    pub fn with_chat_template(mut self, chat_template: String) -> Self {
        self.chat_template = Some(chat_template);
        self
    }

    /// Sets the chat template configuration if provided.
    pub fn with_chat_template_optional(mut self, chat_template: Option<String>) -> Self {
        if let Some(chat_template) = chat_template {
            self = self.with_chat_template(chat_template);
        }
        self
    }

    /// Sets an explicit JINJA chat template file.
    pub fn with_jinja_explicit(mut self, jinja_explicit: String) -> Self {
        self.jinja_explicit = Some(jinja_explicit);
        self
    }

    /// Sets an explicit JINJA chat template file if provided.
    pub fn with_jinja_explicit_optional(mut self, jinja_explicit: Option<String>) -> Self {
        if let Some(jinja_explicit) = jinja_explicit {
            self = self.with_jinja_explicit(jinja_explicit);
        }
        self
    }

    /// Sets the token source for authentication.
    pub fn with_token_source(mut self, token_source: TokenSource) -> Self {
        self.token_source = token_source;
        self
    }

    /// The model is loaded only to write its weights in another format.
    pub fn converting(mut self) -> Self {
        self.converts = true;
        self
    }

    /// Sets whether to run in interactive mode.
    pub fn with_interactive_mode(mut self, interactive_mode: bool) -> Self {
        self.interactive_mode = interactive_mode;
        self
    }

    /// Sets the number of prefix caches to hold on the device.
    pub fn with_prefix_cache_n(mut self, prefix_cache_n: usize) -> Self {
        self.prefix_cache_n = prefix_cache_n;
        self
    }

    /// Sets the device layer mapping
    pub fn with_num_device_layers(mut self, num_device_layers: Vec<String>) -> Self {
        self.num_device_layers = Some(num_device_layers);
        self
    }

    /// Sets the device layer mapping if provided.
    pub fn with_num_device_layers_optional(
        mut self,
        num_device_layers: Option<Vec<String>>,
    ) -> Self {
        if let Some(num_device_layers) = num_device_layers {
            self = self.with_num_device_layers(num_device_layers);
        }
        self
    }

    /// Sets the in-situ quantization method.
    pub fn with_in_situ_quant(mut self, in_situ_quant: String) -> Self {
        self.in_situ_quant = Some(in_situ_quant);
        self
    }

    /// Sets the in-situ quantization method if provided.
    pub fn with_in_situ_quant_optional(mut self, in_situ_quant: Option<String>) -> Self {
        if let Some(in_situ_quant) = in_situ_quant {
            self = self.with_in_situ_quant(in_situ_quant);
        }
        self
    }

    /// Sets PagedAttention.
    ///
    /// Unlike other `with_PROP` or `with_PROP_optional` methods, this method
    /// sets the value to whatever `Option<bool>` is passed in as `None`, `Some(true)`
    /// and `Some(false)` have different implications.
    ///
    /// `None`: default behavior for target device (e.g. enable for CUDA, disable for Metal)
    /// `Some(true)`: enable (if supported by target device)
    /// `Some(false)`: disable
    pub fn set_paged_attn(mut self, paged_attn: Option<bool>) -> Self {
        self.paged_attn = paged_attn;
        self
    }

    /// Sets the GPU memory allocation for PagedAttention KV cache.
    pub fn with_paged_attn_gpu_mem(mut self, paged_attn_gpu_mem: usize) -> Self {
        self.paged_attn_gpu_mem = Some(paged_attn_gpu_mem);
        self
    }

    /// Sets the GPU memory allocation for PagedAttention KV cache if provided.
    pub fn with_paged_attn_gpu_mem_optional(mut self, paged_attn_gpu_mem: Option<usize>) -> Self {
        if let Some(paged_attn_gpu_mem) = paged_attn_gpu_mem {
            self = self.with_paged_attn_gpu_mem(paged_attn_gpu_mem);
        }
        self
    }

    /// Sets the percentage of GPU memory to utilize for PagedAttention.
    pub fn with_paged_attn_gpu_mem_usage(mut self, paged_attn_gpu_mem_usage: f32) -> Self {
        self.paged_attn_gpu_mem_usage = Some(paged_attn_gpu_mem_usage);
        self
    }

    /// Sets the percentage of GPU memory to utilize for PagedAttention if provided.
    pub fn with_paged_attn_gpu_mem_usage_optional(
        mut self,
        paged_attn_gpu_mem_usage: Option<f32>,
    ) -> Self {
        if let Some(paged_attn_gpu_mem_usage) = paged_attn_gpu_mem_usage {
            self = self.with_paged_attn_gpu_mem_usage(paged_attn_gpu_mem_usage);
        }
        self
    }

    /// Sets the total context length for KV cache allocation.
    pub fn with_paged_ctxt_len(mut self, paged_ctxt_len: usize) -> Self {
        self.paged_ctxt_len = Some(paged_ctxt_len);
        self
    }

    /// Sets the total context length for KV cache allocation if provided.
    pub fn with_paged_ctxt_len_optional(mut self, paged_ctxt_len: Option<usize>) -> Self {
        if let Some(paged_ctxt_len) = paged_ctxt_len {
            self = self.with_paged_ctxt_len(paged_ctxt_len);
        }
        self
    }

    /// Sets the block size for PagedAttention.
    pub fn with_paged_attn_block_size(mut self, paged_attn_block_size: usize) -> Self {
        self.paged_attn_block_size = Some(paged_attn_block_size);
        self
    }

    /// Sets the block size for PagedAttention.
    pub fn with_paged_attn_cache_type(mut self, cache_type: PagedCacheType) -> Self {
        self.paged_cache_type = cache_type;
        self
    }

    /// Attach an MTP assistant after the target model loads.
    pub fn with_mtp_config(mut self, config: MtpConfig) -> Self {
        self.mtp_config = Some(config);
        self
    }

    /// Attach an MTP assistant if provided.
    pub fn with_mtp_config_optional(mut self, config: Option<MtpConfig>) -> Self {
        if let Some(config) = config {
            self = self.with_mtp_config(config);
        }
        self
    }

    /// Attach a standalone draft model for classic draft+target speculative decoding.
    pub fn with_draft_model(mut self, draft_model: ModelSelected, gamma: usize) -> Self {
        self.draft_model = Some(draft_model);
        self.gamma = gamma;
        self
    }

    /// Attach a draft model for classic draft+target speculative decoding if one was requested.
    pub fn with_draft_model_optional(
        mut self,
        draft_model: Option<hanzo_engine::ModelSelected>,
        gamma: usize,
    ) -> Self {
        if let Some(draft_model) = draft_model {
            self = self.with_draft_model(draft_model, gamma);
        }
        self
    }

    /// Prompt lookup continuing an MTP head's drafts, when `--prompt-lookup-ngram` is given beside
    /// the head: the head guesses the next token, and the needle it completes, exactly `ngram`
    /// tokens, opens up to `gamma` more copied from the context. A shorter needle matches at nearly
    /// every step and widens every verify forward for tokens that are rarely accepted.
    fn mtp_lookup(
        ngram: Option<usize>,
        gamma: usize,
    ) -> anyhow::Result<Option<hanzo_engine::speculative::Lookup>> {
        ngram
            .map(|ngram| hanzo_engine::speculative::Lookup::new(ngram, ngram, gamma))
            .transpose()
            .map_err(anyhow::Error::from)
    }

    /// Enable prompt-lookup (n-gram) speculative decoding if a max n-gram was requested.
    /// No draft model; drafts come from the sequence's own history and `gamma` bounds
    /// their length. Opt-in — off unless `ngram` is `Some`. Beside an MTP head it continues the
    /// head's drafts instead of replacing them.
    pub fn with_prompt_lookup_optional(mut self, ngram: Option<usize>, gamma: usize) -> Self {
        if let Some(ngram) = ngram {
            self.prompt_lookup_ngram = Some(ngram);
            self.gamma = gamma;
        }
        self
    }

    /// Set the SA_SPEC draft-bypass match-length threshold for MTP + suffix lookup.
    pub fn with_sa_bypass_threshold(mut self, threshold: usize) -> Self {
        self.sa_bypass_threshold = Some(threshold);
        self
    }

    /// Conditionally set the SA_SPEC draft-bypass threshold when `Some`.
    pub fn with_sa_bypass_threshold_optional(mut self, threshold: Option<usize>) -> Self {
        if let Some(threshold) = threshold {
            self = self.with_sa_bypass_threshold(threshold);
        }
        self
    }

    fn resolve_mtp_config(
        mut mtp_config: MtpConfig,
        prompt_lookup_ngram: Option<usize>,
        gamma: usize,
        sa_bypass_threshold: Option<usize>,
    ) -> anyhow::Result<MtpConfig> {
        let lookup = Self::mtp_lookup(prompt_lookup_ngram, gamma)?.or(mtp_config.lookup);
        mtp_config = mtp_config.with_lookup(lookup);
        if sa_bypass_threshold.is_some() {
            mtp_config = mtp_config.with_sa_bypass_threshold(sa_bypass_threshold);
        }
        Ok(mtp_config)
    }

    /// Attach a DFlash 2 block-diffusion draft if a checkpoint directory was given. The draft
    /// decodes through the target's own embedding and output head, so it pairs only with the
    /// model it was trained beside. `block_size` 0 drafts the full trained block.
    pub fn with_dflash_optional(mut self, path: Option<String>, block_size: usize) -> Self {
        self.dflash = path.map(|path| (path, block_size));
        self
    }

    /// Explicitly disable automatic Zen 7 DFlash 2 discovery (`--no-dflash`).
    pub fn with_no_dflash(mut self, no_dflash: bool) -> Self {
        self.no_dflash = no_dflash;
        if no_dflash {
            self.dflash = None;
        }
        self
    }

    /// Configure Latent Sparse Attention (Paged-LSA) without disabling PagedAttention.
    pub fn with_lsa_optional(mut self, lsa: Option<hanzo_engine::LsaConfig>) -> Self {
        self.lsa = lsa;
        self
    }

    /// Explicitly disable default-on Latent Sparse Attention (`--no-lsa`).
    pub fn with_no_lsa(mut self, no_lsa: bool) -> Self {
        self.no_lsa = no_lsa;
        if no_lsa {
            self.lsa = None;
        }
        self
    }

    /// Configure Unlimited QSA Sliding Window (opt-in; default OFF).
    pub fn with_qsa_sliding_window_optional(
        mut self,
        qsa_sliding_window: Option<hanzo_engine::QsaSlidingWindowConfig>,
    ) -> Self {
        self.qsa_sliding_window = qsa_sliding_window;
        self
    }

    /// Configure Zen 8 Kai-Gated Eviction-to-TTT-MLP fast-weight absorption (opt-in; default OFF).
    pub fn with_zen8_ttt(mut self, zen8_ttt: hanzo_engine::Zen8TttConfig) -> Self {
        self.zen8_ttt = Some(zen8_ttt);
        self
    }

    /// Optionally configure Zen 8 Kai-Gated Eviction-to-TTT-MLP (opt-in; default OFF).
    pub fn with_zen8_ttt_optional(
        mut self,
        zen8_ttt: Option<hanzo_engine::Zen8TttConfig>,
    ) -> Self {
        self.zen8_ttt = zen8_ttt;
        self
    }

    /// Disable EOS token stopping (generate until max_len regardless of EOS).
    pub fn with_disable_eos_stop(mut self, disable: bool) -> Self {
        self.disable_eos_stop = disable;
        self
    }

    /// Sets the block size for PagedAttention if provided.
    pub fn with_paged_attn_block_size_optional(
        mut self,
        paged_attn_block_size: Option<usize>,
    ) -> Self {
        if let Some(paged_attn_block_size) = paged_attn_block_size {
            self = self.with_paged_attn_block_size(paged_attn_block_size);
        }
        self
    }

    /// Sets the maximum prompt tokens executed per yielded paged-attention prefill step.
    pub fn with_prefill_chunk_size(mut self, prefill_chunk_size: usize) -> Self {
        self.prefill_chunk_size = Some(prefill_chunk_size.max(1));
        self
    }

    /// Optionally sets the maximum prompt tokens executed per yielded paged-attention prefill step.
    pub fn with_prefill_chunk_size_optional(mut self, prefill_chunk_size: Option<usize>) -> Self {
        if let Some(prefill_chunk_size) = prefill_chunk_size {
            self = self.with_prefill_chunk_size(prefill_chunk_size);
        }
        self
    }

    /// Sets whether to force CPU-only execution.
    pub fn with_cpu(mut self, cpu: bool) -> Self {
        self.cpu = cpu;
        self
    }

    /// Sets whether to enable web search functionality.
    pub fn with_enable_search(mut self, enable_search: bool) -> Self {
        self.enable_search = enable_search;
        self
    }

    /// Sets the embedding model used for web search assistance.
    pub fn with_search_embedding_model(
        mut self,
        search_embedding_model: SearchEmbeddingModel,
    ) -> Self {
        self.search_embedding_model = Some(search_embedding_model);
        self
    }

    /// Override the search function used when `web_search_options` is enabled.
    pub fn with_search_callback(mut self, callback: Arc<SearchCallback>) -> Self {
        self.search_callback = Some(callback);
        self
    }

    /// Sets the MCP client configuration.
    pub fn with_mcp_config(mut self, mcp_config: McpClientConfig) -> Self {
        self.mcp_client_config = Some(mcp_config);
        self
    }

    /// Sets the MCP client configuration if provided.
    pub fn with_mcp_config_optional(mut self, mcp_config: Option<McpClientConfig>) -> Self {
        if let Some(mcp_config) = mcp_config {
            self = self.with_mcp_config(mcp_config);
        }
        self
    }

    /// Sets the Python code execution configuration.
    pub fn with_code_exec_config(mut self, config: hanzo_engine::CodeExecutionConfig) -> Self {
        self.code_exec_config = Some(config);
        self
    }

    /// Sets the Python code execution configuration if present.
    pub fn with_code_exec_config_optional(
        mut self,
        config: Option<hanzo_engine::CodeExecutionConfig>,
    ) -> Self {
        self.code_exec_config = config;
        self
    }

    /// Mount a shared `.plebank` file ONCE across all loaded models (`0 B` GPU VRAM).
    pub fn with_ple_bank(mut self, config: crate::ple_adapters::PleBankConfig) -> Self {
        self.ple_bank = Some(config);
        self
    }

    /// Optionally mount a shared `.plebank` file ONCE across all loaded models.
    pub fn with_ple_bank_optional(
        mut self,
        config: Option<crate::ple_adapters::PleBankConfig>,
    ) -> Self {
        if let Some(cfg) = config {
            self = self.with_ple_bank(cfg);
        }
        self
    }

    /// Attach an already-opened shared `Arc<PleBankRuntime>` across all loaded models.
    pub fn with_shared_ple_bank(
        mut self,
        runtime: Arc<crate::ple_adapters::PleBankRuntime>,
    ) -> Self {
        self.shared_ple_bank = Some(runtime);
        self
    }

    /// Optionally attach an already-opened shared `Arc<PleBankRuntime>`.
    pub fn with_shared_ple_bank_optional(
        mut self,
        runtime: Option<Arc<crate::ple_adapters::PleBankRuntime>>,
    ) -> Self {
        if let Some(rt) = runtime {
            self = self.with_shared_ple_bank(rt);
        }
        self
    }

    fn open_shared_ple_bank(&self) -> Result<Option<Arc<crate::ple_adapters::PleBankRuntime>>> {
        if let Some(ref rt) = self.shared_ple_bank {
            return Ok(Some(Arc::clone(rt)));
        }
        if let Some(ref cfg) = self.ple_bank {
            let rt = crate::ple_adapters::PleBankRuntime::open(cfg.clone())?;
            return Ok(Some(rt));
        }
        Ok(None)
    }

    /// Builds the configured hanzo instance.
    ///
    /// ### Examples
    ///
    /// ```ignore
    /// use hanzo_server_core::server::ServerBuilder;
    ///
    /// let shared_hanzo = ServerBuilder::new()
    ///     .with_model(model)
    ///     .with_in_situ_quant("8".to_string())
    ///     .set_paged_attn(Some(true))
    ///     .build()
    ///     .await?;
    /// ```
    pub async fn build(self) -> Result<SharedState> {
        enforce_license()?;
        if !self.converts {
            crate::solo::check().await?;
        }
        // Determine if we're in single-model or multi-model mode
        if !self.models.is_empty() {
            self.build_multi_model().await
        } else {
            self.build_single_model().await
        }
    }

    /// Build a single-model instance (legacy mode)
    async fn build_single_model(mut self) -> Result<SharedState> {
        let shared_ple_bank = self.open_shared_ple_bank()?;
        let model = self.model.context("Model was None")?;

        let tgt_non_granular_index = get_tgt_non_granular_index(&model);
        let dtype = get_model_dtype(&model)?;
        let auto_device_map_params = get_auto_device_map_params(&model)?;

        if let Some(chunk_size) = self.prefill_chunk_size {
            hanzo_engine::set_paged_prefill_chunk_size(Some(chunk_size));
        }

        let device = if let Some(device) = self.device {
            hanzo_engine::log_selected_cuda_device(&device);
            hanzo_engine::log_selected_rocm_device(&device);
            hanzo_engine::log_selected_vulkan_device(&device);
            hanzo_engine::log_selected_wgpu_device(&device);
            device
        } else {
            init_device(self.cpu, self.seed)?
        };

        let isq = self
            .in_situ_quant
            .as_ref()
            .map(|isq| parse_isq_value(isq, Some(&device)).map_err(|e| anyhow::anyhow!("{e}")))
            .transpose()?;

        if self.no_lsa {
            hanzo_engine::LsaConfig::clear();
        } else if let Some(ref lsa) = self.lsa {
            lsa.clone().install();
        }
        let effective_zen8_ttt = self
            .zen8_ttt
            .clone()
            .or_else(hanzo_engine::Zen8TttConfig::global);
        if let Some(ref zen8_ttt) = effective_zen8_ttt {
            zen8_ttt.clone().install();
        }
        let effective_qsa_sliding = self
            .qsa_sliding_window
            .or_else(hanzo_engine::QsaSlidingWindowConfig::global)
            .or_else(|| {
                effective_zen8_ttt
                    .as_ref()
                    .map(|_| hanzo_engine::QsaSlidingWindowConfig::zen7())
            });
        if let Some(qsa_sw) = effective_qsa_sliding {
            qsa_sw.install();
        }
        let mut auto_profile = crate::auto_profile::AutoHardwareProfile::detect_for_device(&device);
        let primary_weight_paths = local_model_weight_paths(&model);
        let available_headroom_bytes =
            match hanzo_engine::memory_admission::probe_unified_memory_headroom(
                &device,
                &primary_weight_paths,
                isq,
            ) {
                Ok(h) => h.map(|u| u.available_headroom_bytes),
                Err(e) => {
                    warn!(
                        "Unified-memory headroom probe unavailable ({e}); proceeding without headroom cap"
                    );
                    None
                }
            };
        if tgt_non_granular_index.is_some() {
            self.max_seqs = 1;
        } else if !self.max_seqs_explicit {
            self.max_seqs = auto_profile.resolve_max_seqs(None, available_headroom_bytes);
        }
        auto_profile.set_effective_max_seqs(self.max_seqs);
        hanzo_engine::set_hybrid_initial_pool_capacity_hint(self.max_seqs);
        let effective_cache_type = auto_profile.resolve_kv_cache_type_for_headroom(
            self.paged_cache_type,
            self.paged_ctxt_len,
            self.max_seqs,
            available_headroom_bytes,
        );
        auto_profile.set_effective_kv_cache_type(effective_cache_type);
        let model_hint = model_id_hint(&model).unwrap_or_default();
        let effective_dflash = if self.draft_model.is_some()
            || self.mtp_config.is_some()
            || effective_qsa_sliding.is_some()
        {
            if let Some(ref exp) = self.dflash {
                crate::auto_profile::resolve_dflash_for_model_with_headroom(
                    &model_hint,
                    Some(exp),
                    self.no_dflash,
                    available_headroom_bytes,
                )?
            } else {
                None
            }
        } else {
            crate::auto_profile::resolve_dflash_for_model_with_headroom(
                &model_hint,
                self.dflash.as_ref(),
                self.no_dflash || (self.dflash.is_none() && auto_profile.low_vram_gpu.is_some()),
                available_headroom_bytes,
            )?
        };
        auto_profile.set_effective_dflash_auto(effective_dflash.is_some());
        auto_profile.apply_runtime_defaults(&device);
        auto_profile.log_startup();
        let mapper = init_mapper(&self.num_device_layers, &auto_device_map_params);
        let paged_attn = resolve_qsa_sliding_paged_attn(
            &device,
            self.paged_attn,
            effective_dflash.is_some(),
            effective_qsa_sliding,
        );

        let effective_pa_gpu_mem = self.paged_attn_gpu_mem.or_else(|| {
            if self.paged_attn_gpu_mem_usage.is_none() && self.paged_ctxt_len.is_none() {
                auto_profile
                    .low_vram_gpu
                    .as_ref()
                    .map(|l| l.recommended_pa_memory_mb)
            } else {
                None
            }
        });
        let cache_config = init_cache_config(
            self.paged_attn_block_size,
            effective_pa_gpu_mem,
            self.paged_attn_gpu_mem_usage,
            self.paged_ctxt_len,
            effective_cache_type,
            !paged_attn,
        )?;

        // Clone values needed for loader config before they're moved
        let model_for_config = model.clone();
        let token_source_for_config = self.token_source.clone();
        let mapper_for_config = mapper.clone();
        let chat_template_for_config = self.chat_template.clone();
        let jinja_explicit_for_config = self.jinja_explicit.clone();

        // Configure this last to prevent arg moves
        let loader: Box<dyn Loader> = LoaderBuilder::new(model)
            .with_no_kv_cache(self.no_kv_cache)
            .with_chat_template(self.chat_template)
            .with_jinja_explicit(self.jinja_explicit)
            .with_lsa_optional(self.lsa.clone())
            .with_qsa_sliding_window_optional(effective_qsa_sliding)
            .with_zen8_ttt_optional(self.zen8_ttt.clone())
            .build()?;

        hanzo_instance_info(&*loader);

        let pipeline: LoadedPipeline = loader.load_model_from_hf(
            None,
            self.token_source,
            &dtype,
            &device,
            false,
            mapper,
            isq,
            cache_config,
        )?;
        info!("Model loaded.");

        if let Some((path, block_size)) = effective_dflash.clone() {
            pipeline
                .lock()
                .await
                .attach_speculative(hanzo_engine::SpeculativeConfig::Dflash { path, block_size })?;
        } else if let Some(draft_model) = self.draft_model.clone() {
            let draft_loader = LoaderBuilder::new(draft_model).build()?;
            let draft_pipeline = draft_loader.load_model_from_hf(
                None,
                token_source_for_config.clone(),
                &dtype,
                &device,
                false,
                mapper_for_config.clone(),
                isq,
                None,
            )?;
            pipeline.lock().await.attach_speculative(
                hanzo_engine::SpeculativeConfig::DraftModel {
                    draft: draft_pipeline,
                    gamma: self.gamma,
                },
            )?;
        } else if let Some(mtp_config) = self.mtp_config.clone() {
            let resolved = Self::resolve_mtp_config(
                mtp_config,
                self.prompt_lookup_ngram,
                self.gamma,
                self.sa_bypass_threshold,
            )?;
            pipeline
                .lock()
                .await
                .attach_speculative(hanzo_engine::SpeculativeConfig::Mtp(resolved))?;
        } else if let Some(ngram_max) = self.prompt_lookup_ngram {
            pipeline.lock().await.attach_speculative(
                hanzo_engine::SpeculativeConfig::PromptLookup {
                    ngram_min: defaults::PROMPT_LOOKUP_NGRAM_MIN,
                    ngram_max,
                    gamma: self.gamma,
                },
            )?;
        }

        let scheduler_config = init_scheduler_config(&cache_config, &pipeline, self.max_seqs).await;

        let search_embedding_model =
            get_search_embedding_model(self.enable_search, self.search_embedding_model);

        // Create loader config for unload/reload support
        let loader_config = ModelLoaderConfig {
            model_selected: model_for_config,
            token_source: token_source_for_config,
            hf_revision: None,
            dtype,
            device: device.clone(),
            device_map_setting: mapper_for_config,
            isq,
            paged_attn_config: cache_config,
            silent: false,
            chat_template: chat_template_for_config,
            jinja_explicit: jinja_explicit_for_config,
            mtp_config: self.mtp_config.clone(),
        };

        let mut builder = Builder::new(
            pipeline,
            scheduler_config,
            !self.interactive_mode,
            search_embedding_model,
        )
        .with_opt_log(self.log)
        .with_no_kv_cache(self.no_kv_cache)
        .with_prefix_cache_n(self.prefix_cache_n)
        .with_disable_eos_stop(self.disable_eos_stop)
        .with_loader_config(loader_config);

        if let Some(id) = self.model_id_override {
            builder = builder.with_model_id(id);
        }

        // Add MCP client configuration if provided
        if let Some(mcp_config) = self.mcp_client_config {
            builder = builder.with_mcp_client(mcp_config);
        }

        if let Some(code_exec_config) = self.code_exec_config {
            builder = builder.with_code_execution(code_exec_config);
        }

        let hanzo = builder.build().await;

        if let Some(ple) = shared_ple_bank {
            let model_ids = hanzo.list_models().unwrap_or_default();
            crate::ple_adapters::bind_server_ple_bank(&hanzo, Arc::clone(&ple), &model_ids);
            info!(
                "Mounted shared PLE bank `{}` ({} bytes, 0 B GPU VRAM) across {} model(s): [{}]",
                ple.path().display(),
                ple.byte_len(),
                model_ids.len(),
                model_ids.join(", ")
            );
        }

        Ok(hanzo)
    }

    /// Build a multi-model instance
    pub async fn build_multi_model(mut self) -> Result<SharedState> {
        validate_multi_model_configs(&self.models)?;
        let shared_ple_bank = self.open_shared_ple_bank()?;

        // Order unadapted base models before SwitchLinear adapters AND drafter models before
        // target models that reference them via `draft_model_id`, so both adapters and shared
        // drafters reuse already-loaded pipelines with 0 duplicate VRAM.
        self.models = order_models_for_load(self.models)?;
        let adapter_layers_by_base = collect_switch_linear_adapter_layers(&self.models);

        // Use the first model as the base configuration
        let first_model = &self.models[0];
        let model = first_model.model.clone();
        let first_base_key = base_model_key(&model);
        let first_adapter_layers = first_base_key
            .as_ref()
            .and_then(|k| adapter_layers_by_base.get(k))
            .cloned()
            .unwrap_or_default();

        let tgt_non_granular_index = get_tgt_non_granular_index(&model);
        let dtype = get_model_dtype(&model)?;
        let auto_device_map_params = get_auto_device_map_params(&model)?;

        if let Some(chunk_size) = self.prefill_chunk_size {
            hanzo_engine::set_paged_prefill_chunk_size(Some(chunk_size));
        }

        let device = if let Some(device) = self.device {
            hanzo_engine::log_selected_cuda_device(&device);
            hanzo_engine::log_selected_rocm_device(&device);
            hanzo_engine::log_selected_vulkan_device(&device);
            hanzo_engine::log_selected_wgpu_device(&device);
            device
        } else {
            init_device(self.cpu, self.seed)?
        };

        let isq = first_model
            .in_situ_quant
            .as_ref()
            .or(self.in_situ_quant.as_ref())
            .map(|isq| parse_isq_value(isq, Some(&device)).map_err(|e| anyhow::anyhow!("{e}")))
            .transpose()?;

        // Create the first model's pipeline
        let loader: Box<dyn Loader> = LoaderBuilder::new(model.clone())
            .with_no_kv_cache(self.no_kv_cache)
            .with_chat_template(
                first_model
                    .chat_template
                    .clone()
                    .or(self.chat_template.clone()),
            )
            .with_jinja_explicit(
                first_model
                    .jinja_explicit
                    .clone()
                    .or(self.jinja_explicit.clone()),
            )
            .with_lsa_optional(self.lsa.clone())
            .with_qsa_sliding_window_optional(self.qsa_sliding_window)
            .with_zen8_ttt_optional(self.zen8_ttt.clone())
            .with_switch_linear_adapter_layers(first_adapter_layers)
            .build()?;

        hanzo_instance_info(&*loader);

        if self.no_lsa {
            hanzo_engine::LsaConfig::clear();
        } else if let Some(ref lsa) = self.lsa {
            lsa.clone().install();
        }
        let effective_zen8_ttt = self
            .zen8_ttt
            .clone()
            .or_else(hanzo_engine::Zen8TttConfig::global);
        if let Some(ref zen8_ttt) = effective_zen8_ttt {
            zen8_ttt.clone().install();
        }
        let effective_qsa_sliding = self
            .qsa_sliding_window
            .or_else(hanzo_engine::QsaSlidingWindowConfig::global)
            .or_else(|| {
                effective_zen8_ttt
                    .as_ref()
                    .map(|_| hanzo_engine::QsaSlidingWindowConfig::zen7())
            });
        if let Some(qsa_sw) = effective_qsa_sliding {
            qsa_sw.install();
        }
        let mut auto_profile = crate::auto_profile::AutoHardwareProfile::detect_for_device(&device);
        let primary_weight_paths = local_model_weight_paths(&model);
        let available_headroom_bytes =
            match hanzo_engine::memory_admission::probe_unified_memory_headroom(
                &device,
                &primary_weight_paths,
                isq,
            ) {
                Ok(h) => h.map(|u| u.available_headroom_bytes),
                Err(e) => {
                    warn!(
                        "Unified-memory headroom probe unavailable ({e}); proceeding without headroom cap"
                    );
                    None
                }
            };
        if tgt_non_granular_index.is_some() {
            self.max_seqs = 1;
        } else if !self.max_seqs_explicit {
            self.max_seqs = auto_profile.resolve_max_seqs(None, available_headroom_bytes);
        }
        auto_profile.set_effective_max_seqs(self.max_seqs);
        hanzo_engine::set_hybrid_initial_pool_capacity_hint(self.max_seqs);
        let effective_cache_type = auto_profile.resolve_kv_cache_type_for_headroom(
            self.paged_cache_type,
            self.paged_ctxt_len,
            self.max_seqs,
            available_headroom_bytes,
        );
        auto_profile.set_effective_kv_cache_type(effective_cache_type);
        let multi_model_hint =
            model_id_hint(&model).unwrap_or_else(|| first_model.model_id.clone());
        let effective_dflash = if self.draft_model.is_some()
            || first_model.draft_model_id.is_some()
            || first_model.draft_model_path.is_some()
            || self.mtp_config.is_some()
            || effective_qsa_sliding.is_some()
        {
            if let Some(ref exp) = self.dflash {
                crate::auto_profile::resolve_dflash_for_model_with_headroom(
                    &multi_model_hint,
                    Some(exp),
                    self.no_dflash,
                    available_headroom_bytes,
                )?
            } else {
                None
            }
        } else {
            crate::auto_profile::resolve_dflash_for_model_with_headroom(
                &multi_model_hint,
                self.dflash.as_ref(),
                self.no_dflash || (self.dflash.is_none() && auto_profile.low_vram_gpu.is_some()),
                available_headroom_bytes,
            )?
        };
        auto_profile.set_effective_dflash_auto(effective_dflash.is_some());
        auto_profile.apply_runtime_defaults(&device);
        auto_profile.log_startup();
        let mapper = init_mapper(
            &first_model
                .num_device_layers
                .clone()
                .or(self.num_device_layers.clone()),
            &auto_device_map_params,
        );
        let paged_attn = resolve_qsa_sliding_paged_attn(
            &device,
            self.paged_attn,
            effective_dflash.is_some(),
            effective_qsa_sliding,
        );

        let effective_pa_gpu_mem = self.paged_attn_gpu_mem.or_else(|| {
            if self.paged_attn_gpu_mem_usage.is_none() && self.paged_ctxt_len.is_none() {
                auto_profile
                    .low_vram_gpu
                    .as_ref()
                    .map(|l| l.recommended_pa_memory_mb)
            } else {
                None
            }
        });
        let cache_config = init_cache_config(
            self.paged_attn_block_size,
            effective_pa_gpu_mem,
            self.paged_attn_gpu_mem_usage,
            self.paged_ctxt_len,
            effective_cache_type,
            !paged_attn,
        )?;

        let mut loaded_model_ids = Vec::new();
        let mut registered_ids = HashSet::new();
        let mut loaded_pipelines: HashMap<String, LoadedPipeline> = HashMap::new();
        let mut standalone_draft_cache: HashMap<String, LoadedPipeline> = HashMap::new();

        let draft_mapper = (self.draft_model.is_some() || first_model.draft_model_path.is_some())
            .then(|| mapper.clone());
        let pipeline: LoadedPipeline = loader.load_model_from_hf(
            first_model.revision.clone(),
            self.token_source.clone(),
            &dtype,
            &device,
            false,
            mapper,
            isq,
            cache_config,
        )?;
        if let Some(ref draft_path) = first_model.draft_model_path {
            let gamma = validate_draft_gamma(first_model.draft_gamma.unwrap_or(self.gamma))?;
            let (draft_max_seq_len, draft_max_batch_size) = first_model.model.max_dims();
            let draft_selected = select_draft_model_from_path(
                draft_path,
                None,
                draft_max_seq_len,
                draft_max_batch_size,
            );
            let draft_loader = LoaderBuilder::new(draft_selected).build()?;
            let draft_pipeline = draft_loader.load_model_from_hf(
                None,
                self.token_source.clone(),
                &dtype,
                &device,
                false,
                draft_mapper.expect("draft mapper cloned when draft_model_path present"),
                isq,
                None,
            )?;
            standalone_draft_cache.insert(draft_path.clone(), draft_pipeline.clone());
            pipeline.lock().await.attach_speculative(
                hanzo_engine::SpeculativeConfig::DraftModel {
                    draft: draft_pipeline,
                    gamma,
                },
            )?;
            info!(
                "Model `{}` attached standalone drafter `{}` (gamma={gamma})",
                first_model.model_id, draft_path
            );
        } else if let Some((path, block_size)) = effective_dflash.clone() {
            pipeline
                .lock()
                .await
                .attach_speculative(hanzo_engine::SpeculativeConfig::Dflash { path, block_size })?;
        } else if let Some(draft_model) = self.draft_model.clone() {
            let draft_loader = LoaderBuilder::new(draft_model).build()?;
            let draft_pipeline = draft_loader.load_model_from_hf(
                None,
                self.token_source.clone(),
                &dtype,
                &device,
                false,
                draft_mapper.expect("draft mapper cloned when draft model present"),
                isq,
                None,
            )?;
            pipeline.lock().await.attach_speculative(
                hanzo_engine::SpeculativeConfig::DraftModel {
                    draft: draft_pipeline,
                    gamma: self.gamma,
                },
            )?;
        } else if let Some(mtp_config) = self.mtp_config.clone() {
            let resolved = Self::resolve_mtp_config(
                mtp_config,
                self.prompt_lookup_ngram,
                self.gamma,
                self.sa_bypass_threshold,
            )?;
            pipeline
                .lock()
                .await
                .attach_speculative(hanzo_engine::SpeculativeConfig::Mtp(resolved))?;
        } else if let Some(ngram_max) = self.prompt_lookup_ngram {
            pipeline.lock().await.attach_speculative(
                hanzo_engine::SpeculativeConfig::PromptLookup {
                    ngram_min: defaults::PROMPT_LOOKUP_NGRAM_MIN,
                    ngram_max,
                    gamma: self.gamma,
                },
            )?;
        }
        let first_pipeline_name = pipeline.lock().await.name();
        let first_primary_id = first_model
            .alias
            .clone()
            .unwrap_or_else(|| first_pipeline_name.clone());

        loaded_pipelines.insert(first_model.model_id.clone(), pipeline.clone());
        loaded_pipelines.insert(first_primary_id.clone(), pipeline.clone());
        if let Some(ref alias) = first_model.alias {
            loaded_pipelines.insert(alias.clone(), pipeline.clone());
        }

        if !registered_ids.insert(first_primary_id.clone()) {
            anyhow::bail!(
                "Model ID conflict: '{}' is already registered (config key: {}).",
                first_primary_id,
                first_model.model_id
            );
        }

        if first_primary_id == first_pipeline_name {
            info!(
                "First model loaded: `{}` (from config key: {})",
                first_primary_id, first_model.model_id
            );
        } else {
            info!(
                "First model loaded: `{}` (pipeline: `{}`; config key: {})",
                first_primary_id, first_pipeline_name, first_model.model_id
            );
        }
        loaded_model_ids.push(first_primary_id.clone());

        let scheduler_config = init_scheduler_config(&cache_config, &pipeline, self.max_seqs).await;
        let search_embedding_model =
            get_search_embedding_model(self.enable_search, self.search_embedding_model);

        // Create the first Hanzo instance with the first model
        let mut builder = Builder::new(
            pipeline,
            scheduler_config.clone(),
            !self.interactive_mode,
            search_embedding_model,
        )
        .with_opt_log(self.log.clone())
        .with_no_kv_cache(self.no_kv_cache)
        .with_prefix_cache_n(self.prefix_cache_n)
        .with_disable_eos_stop(self.disable_eos_stop);
        if first_primary_id != first_pipeline_name {
            builder = builder.with_model_id(first_primary_id.clone());
        }

        // Add MCP client configuration if provided
        if let Some(mcp_config) = self.mcp_client_config.clone() {
            builder = builder.with_mcp_client(mcp_config);
        }

        if let Some(code_exec_config) = self.code_exec_config.clone() {
            builder = builder.with_code_execution(code_exec_config);
        }

        let hanzo = builder.build().await;

        if let Some(alias) = first_model.alias.as_ref() {
            if alias != &first_pipeline_name {
                hanzo
                    .register_model_alias(first_pipeline_name.clone(), &first_primary_id)
                    .map_err(|e| anyhow::anyhow!(e))?;
            }
        }

        let mut loaded_bases: HashMap<BaseModelKey, String> = HashMap::new();
        if switch_linear_adapter_path(&model).is_none() {
            if let Some(key) = first_base_key {
                loaded_bases.insert(key, first_primary_id.clone());
            }
        }

        // Load additional models
        for model_config in self.models.iter().skip(1) {
            let model = model_config.model.clone();
            let base_key = base_model_key(&model);
            if let (Some(ref key), Some(adapter_path)) =
                (&base_key, switch_linear_adapter_path(&model))
            {
                if let Some(base_primary_id) = loaded_bases.get(key) {
                    let primary_id = model_config
                        .alias
                        .clone()
                        .unwrap_or_else(|| model_config.model_id.clone());
                    if !registered_ids.insert(primary_id.clone()) {
                        anyhow::bail!(
                            "Model ID conflict: '{}' is already registered (config key: {}).",
                            primary_id,
                            model_config.model_id
                        );
                    }
                    if hanzo_engine::zen7::is_compressed_delta_adapter_path(std::path::Path::new(
                        adapter_path,
                    )) {
                        let spec = hanzo_engine::zen7::CompressedDeltaSpec::from_path(
                            primary_id.clone(),
                            adapter_path,
                        )?;
                        let bundle_bytes = std::fs::metadata(&spec.safetensors_path)
                            .map(|m| m.len() as usize)
                            .unwrap_or(0);
                        let _adapter_guard = hanzo_engine::memory_admission::admit_adapter_bytes(
                            &device,
                            &primary_id,
                            bundle_bytes,
                        )?;
                        hanzo
                            .register_compressed_delta_model(
                                primary_id.clone(),
                                base_primary_id,
                                spec,
                            )
                            .await
                            .map_err(|e| anyhow::anyhow!(e))?;
                        info!(
                            "CompressedDeltaBundle `{}` attached onto shared base `{}` ({:.2} MiB; 0 duplicate base/PLE/KV bytes)",
                            primary_id,
                            base_primary_id,
                            bundle_bytes as f64 / (1024.0 * 1024.0),
                        );
                    } else {
                        let spec = hanzo_engine::zen7::SwitchLinearAdapterSpec::from_path(
                            primary_id.clone(),
                            adapter_path,
                        )?;
                        let adapter_bytes = std::fs::metadata(&spec.safetensors_path)
                            .map(|m| m.len() as usize)
                            .unwrap_or(0);
                        let _adapter_guard = hanzo_engine::memory_admission::admit_adapter_bytes(
                            &device,
                            &primary_id,
                            adapter_bytes,
                        )?;
                        hanzo
                            .register_adapter_model(primary_id.clone(), base_primary_id, spec)
                            .await
                            .map_err(|e| anyhow::anyhow!(e))?;
                        info!(
                            "SwitchLinear adapter `{}` attached onto shared base `{}` ({:.2} MiB; 0 duplicate base/PLE/KV bytes)",
                            primary_id,
                            base_primary_id,
                            adapter_bytes as f64 / (1024.0 * 1024.0),
                        );
                    }
                    loaded_model_ids.push(primary_id);
                    continue;
                }
            }

            info!(
                "Loading additional model from config key: {}",
                model_config.model_id
            );

            let dtype = get_model_dtype(&model)?;
            let auto_device_map_params = get_auto_device_map_params(&model)?;
            let adapter_layers = base_key
                .as_ref()
                .and_then(|k| adapter_layers_by_base.get(k))
                .cloned()
                .unwrap_or_default();

            let loader: Box<dyn Loader> = LoaderBuilder::new(model.clone())
                .with_no_kv_cache(self.no_kv_cache)
                .with_chat_template(
                    model_config
                        .chat_template
                        .clone()
                        .or(self.chat_template.clone()),
                )
                .with_jinja_explicit(
                    model_config
                        .jinja_explicit
                        .clone()
                        .or(self.jinja_explicit.clone()),
                )
                .with_lsa_optional(self.lsa.clone())
                .with_qsa_sliding_window_optional(self.qsa_sliding_window)
                .with_zen8_ttt_optional(self.zen8_ttt.clone())
                .with_switch_linear_adapter_layers(adapter_layers)
                .build()?;

            let mapper = init_mapper(
                &model_config
                    .num_device_layers
                    .clone()
                    .or(self.num_device_layers.clone()),
                &auto_device_map_params,
            );

            let isq = model_config
                .in_situ_quant
                .as_ref()
                .or(self.in_situ_quant.as_ref())
                .map(|isq| parse_isq_value(isq, Some(&device)).map_err(|e| anyhow::anyhow!("{e}")))
                .transpose()?;

            let draft_mapper_for_model = model_config
                .draft_model_path
                .as_ref()
                .map(|_| mapper.clone());
            let pipeline: LoadedPipeline = loader.load_model_from_hf(
                model_config.revision.clone(),
                self.token_source.clone(),
                &dtype,
                &device,
                false,
                mapper,
                isq,
                cache_config,
            )?;

            if let Some(ref draft_id) = model_config.draft_model_id {
                let draft_pipeline = loaded_pipelines
                    .get(draft_id)
                    .cloned()
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "model '{}' references draft_model_id '{}' which is not loaded",
                            model_config.model_id,
                            draft_id
                        )
                    })?;
                let gamma =
                    validate_draft_gamma(model_config.draft_gamma.unwrap_or(self.gamma))?;
                pipeline.lock().await.attach_speculative(
                    hanzo_engine::SpeculativeConfig::DraftModel {
                        draft: draft_pipeline,
                        gamma,
                    },
                )?;
                info!(
                    "Model `{}` attached shared drafter `{}` (gamma={gamma}; 0 duplicate VRAM)",
                    model_config.model_id, draft_id
                );
            } else if let Some(ref draft_path) = model_config.draft_model_path {
                let gamma =
                    validate_draft_gamma(model_config.draft_gamma.unwrap_or(self.gamma))?;
                let draft_pipeline = if let Some(existing) = standalone_draft_cache.get(draft_path)
                {
                    existing.clone()
                } else {
                    let (draft_max_seq_len, draft_max_batch_size) = model_config.model.max_dims();
                    let draft_selected = select_draft_model_from_path(
                        draft_path,
                        None,
                        draft_max_seq_len,
                        draft_max_batch_size,
                    );
                    let draft_loader = LoaderBuilder::new(draft_selected).build()?;
                    let loaded = draft_loader.load_model_from_hf(
                        None,
                        self.token_source.clone(),
                        &dtype,
                        &device,
                        false,
                        draft_mapper_for_model
                            .expect("draft mapper cloned when draft_model_path present"),
                        isq,
                        None,
                    )?;
                    standalone_draft_cache.insert(draft_path.clone(), loaded.clone());
                    loaded
                };
                pipeline.lock().await.attach_speculative(
                    hanzo_engine::SpeculativeConfig::DraftModel {
                        draft: draft_pipeline,
                        gamma,
                    },
                )?;
                info!(
                    "Model `{}` attached drafter `{}` (gamma={gamma})",
                    model_config.model_id, draft_path
                );
            }

            // Use the pipeline's name() as the canonical ID, but allow an alias.
            let pipeline_name = pipeline.lock().await.name();
            let primary_id = model_config
                .alias
                .clone()
                .unwrap_or_else(|| pipeline_name.clone());

            loaded_pipelines.insert(model_config.model_id.clone(), pipeline.clone());
            loaded_pipelines.insert(primary_id.clone(), pipeline.clone());
            if let Some(ref alias) = model_config.alias {
                loaded_pipelines.insert(alias.clone(), pipeline.clone());
            }

            if !registered_ids.insert(primary_id.clone()) {
                anyhow::bail!(
                    "Model ID conflict: '{}' is already registered (config key: {}).",
                    primary_id,
                    model_config.model_id
                );
            }

            // Add the model to the Hanzo instance
            let engine_config = hanzo_engine::EngineConfig {
                no_kv_cache: self.no_kv_cache,
                no_prefix_cache: false,
                prefix_cache_n: self.prefix_cache_n,
                disable_eos_stop: self.disable_eos_stop,
                throughput_logging_enabled: !self.interactive_mode,
                search_embedding_model,
                search_callback: self.search_callback.clone(),
                tool_callbacks: HashMap::new(),
            };

            let mut add_model_config = hanzo_engine::AddModelConfig::new(engine_config);
            if let Some(mcp_config) = self.mcp_client_config.clone() {
                add_model_config = add_model_config.with_mcp_config(mcp_config);
            }
            if let Some(code_exec_config) = self.code_exec_config.clone() {
                add_model_config = add_model_config.with_code_execution(code_exec_config);
            }

            hanzo
                .add_model(
                    primary_id.clone(),
                    pipeline,
                    scheduler_config.clone(),
                    add_model_config,
                )
                .await
                .map_err(|e| anyhow::anyhow!("Failed to add model {}: {}", primary_id, e))?;

            if let Some(alias) = model_config.alias.as_ref() {
                if alias != &pipeline_name {
                    hanzo
                        .register_model_alias(pipeline_name.clone(), &primary_id)
                        .map_err(|e| anyhow::anyhow!(e))?;
                }
            }

            if primary_id == pipeline_name {
                info!(
                    "Model `{}` registered successfully (from config key: {})",
                    primary_id, model_config.model_id
                );
            } else {
                info!(
                    "Model `{}` registered successfully (pipeline: `{}`; config key: {})",
                    primary_id, pipeline_name, model_config.model_id
                );
            }
            if switch_linear_adapter_path(&model).is_none() {
                if let Some(key) = base_key {
                    loaded_bases.insert(key, primary_id.clone());
                }
            }
            loaded_model_ids.push(primary_id);
        }

        // Set the default model if specified
        if let Some(ref default_model_id) = self.default_model_id {
            hanzo
                .set_default_model_id(default_model_id)
                .map_err(|e| anyhow::anyhow!("Failed to set default model: {}", e))?;
        }

        // Mount the single shared Arc<PleBankRuntime> across ALL loaded models (zero duplicate mmap).
        if let Some(ple) = shared_ple_bank {
            crate::ple_adapters::bind_server_ple_bank(&hanzo, Arc::clone(&ple), &loaded_model_ids);
            info!(
                "Mounted shared PLE bank `{}` ({} bytes, 0 B GPU VRAM) across {} model(s): [{}]",
                ple.path().display(),
                ple.byte_len(),
                loaded_model_ids.len(),
                loaded_model_ids.join(", ")
            );
        }

        // Log all models loaded
        info!("All models loaded: `{}`", loaded_model_ids.join("`, `"));

        // Log default model
        if let Some(ref default_id) = self.default_model_id {
            info!("Default model: {}", default_id);
        } else {
            info!(
                "Default model: {} (first model, from config key: {})",
                loaded_model_ids[0], self.models[0].model_id
            );
        }
        Ok(hanzo)
    }
}

/// Load one model into a LIVE [`Hanzo`] engine at runtime and return its routable
/// model id.
///
/// This is the runtime twin of the additional-model arm of
/// [`ServerBuilder::build_multi_model`] (see the loop over
/// `self.models.iter().skip(1)`): it performs the exact same per-model load
/// sequence — `LoaderBuilder` → `load_model_from_hf` → `Hanzo::add_model` →
/// optional `register_model_alias` — by calling the very same private helpers
/// (`init_device`, `init_mapper`, `configure_paged_attn`, `init_cache_config`,
/// `init_scheduler_config`). One load path, two callers (startup builder and
/// runtime operator); no duplicated device/cache/scheduler logic.
///
/// Engine-level defaults match the builder's (`max_seqs = 16`,
/// `prefix_cache_n = 16`, KV cache on, EOS-stop on, throughput logging on,
/// `TokenSource::CacheToken`, automatic PagedAttention per device). The model's
/// own [`ModelConfig`] overrides (chat template, jinja, device layers, ISQ) are
/// honored. A `ModelLoaderConfig` is attached so the runtime-loaded model gets
/// full unload/reload support, matching the single-model build path.
///
/// `config.alias` (when set) becomes the routable id; otherwise the pipeline's
/// own `name()` is used. The returned id is exactly what
/// `hanzo_engine::infer` / `embed` (and the FFI) route on.
///
/// Fails secure: name/alias conflicts are rejected by
/// [`Hanzo::add_model`] / [`Hanzo::register_model_alias`], which return `Err`
/// rather than overwriting a live model.
pub async fn load_model_at_runtime(hanzo: &Arc<Hanzo>, config: ModelConfig) -> Result<String> {
    // Same defaults the builder uses when none are overridden.
    const MAX_SEQS: usize = defaults::MAX_SEQS;
    const NO_KV_CACHE: bool = defaults::NO_KV_CACHE;
    const PREFIX_CACHE_N: usize = defaults::PREFIX_CACHE_N;

    let model = config.model.clone();
    let dtype = get_model_dtype(&model)?;
    let auto_device_map_params = get_auto_device_map_params(&model)?;

    // Recompute device exactly as build() does (no carried-over builder state at
    // runtime). On this build (no GPU feature / no CUDA) this resolves to CPU,
    // identical to the device the startup engine was built on.
    let device = init_device(defaults::CPU, defaults::SEED)?;
    let paged_attn = configure_paged_attn(&device, defaults::PAGED_ATTN);
    let cache_config = init_cache_config(
        defaults::PAGED_ATTN_BLOCK_SIZE,
        defaults::PAGED_ATTN_GPU_MEM,
        defaults::PAGED_ATTN_GPU_MEM_USAGE,
        defaults::PAGED_CTXT_LEN,
        defaults::PAGED_CACHE_TYPE,
        !paged_attn,
    )?;

    let mapper = init_mapper(&config.num_device_layers, &auto_device_map_params);
    let isq = config
        .in_situ_quant
        .as_ref()
        .map(|isq| parse_isq_value(isq, Some(&device)).map_err(|e| anyhow::anyhow!("{e}")))
        .transpose()?;

    // Keep the values needed for the unload/reload loader config before `model`
    // is moved into the loader.
    let model_for_config = model.clone();
    let chat_template = config.chat_template.clone();
    let jinja_explicit = config.jinja_explicit.clone();

    let loader: Box<dyn Loader> = LoaderBuilder::new(model)
        .with_no_kv_cache(NO_KV_CACHE)
        .with_chat_template(config.chat_template.clone())
        .with_jinja_explicit(config.jinja_explicit.clone())
        .build()?;

    hanzo_instance_info(&*loader);

    let pipeline: LoadedPipeline = loader.load_model_from_hf(
        None,
        defaults::TOKEN_SOURCE,
        &dtype,
        &device,
        false,
        mapper.clone(),
        isq,
        cache_config,
    )?;

    let scheduler_config = init_scheduler_config(&cache_config, &pipeline, MAX_SEQS).await;

    let pipeline_name = pipeline.lock().await.name();
    let primary_id = config
        .alias
        .clone()
        .unwrap_or_else(|| pipeline_name.clone());

    let engine_config = EngineConfig {
        no_kv_cache: NO_KV_CACHE,
        no_prefix_cache: false,
        prefix_cache_n: PREFIX_CACHE_N,
        disable_eos_stop: false,
        throughput_logging_enabled: true,
        search_embedding_model: None,
        search_callback: None,
        tool_callbacks: HashMap::new(),
    };

    // Attach the loader config so the runtime-loaded model supports unload/reload,
    // matching the single-model build path.
    let loader_config = ModelLoaderConfig {
        model_selected: model_for_config,
        token_source: defaults::TOKEN_SOURCE,
        hf_revision: None,
        dtype,
        device: device.clone(),
        device_map_setting: mapper,
        isq,
        paged_attn_config: cache_config,
        silent: false,
        chat_template,
        jinja_explicit,
        mtp_config: None,
    };

    let add_model_config = AddModelConfig::new(engine_config).with_loader_config(loader_config);

    hanzo
        .add_model(
            primary_id.clone(),
            pipeline,
            scheduler_config,
            add_model_config,
        )
        .await
        .map_err(|e| anyhow::anyhow!("failed to add model `{}` at runtime: {}", primary_id, e))?;

    // The model is already live and routable by `primary_id` (the engines map
    // key) the moment `add_model` succeeds — that is the contract of a runtime
    // load. The extra `pipeline_name -> primary_id` back-reference alias is a
    // convenience so the model's intrinsic name also resolves; it is NOT
    // required for routing. Registering it can legitimately conflict (e.g. two
    // runtime-loaded models share a `source`, hence the same `pipeline_name`, so
    // the alias slot is already taken by the first one). That conflict must NOT
    // fail the load: doing so would return an error while leaving a fully
    // registered, resource-consuming model behind — a non-atomic load that
    // reports failure for a success and that the caller cannot reconcile (a
    // re-load hits the dup check and also fails). Register the alias
    // best-effort and keep the load successful.
    if let Some(alias) = config.alias.as_ref() {
        if alias != &pipeline_name {
            if let Err(e) = hanzo.register_model_alias(pipeline_name.clone(), &primary_id) {
                warn!(
                    "Runtime-loaded model `{}` is live and routable; its intrinsic-name \
                     alias `{}` was not registered ({}). This is expected when models share \
                     a source; address the model by `{}`.",
                    primary_id, pipeline_name, e, primary_id
                );
            }
        }
    }

    if primary_id == pipeline_name {
        info!(
            "Runtime-loaded model `{}` (config key: {})",
            primary_id, config.model_id
        );
    } else {
        info!(
            "Runtime-loaded model `{}` (pipeline: `{}`; config key: {})",
            primary_id, pipeline_name, config.model_id
        );
    }

    Ok(primary_id)
}

// TODO: replace with best device?
/// Initializes the device to be used for computation, optionally forcing CPU usage and setting a seed.
fn init_device(force_cpu: bool, seed: Option<u64>) -> Result<hanzo_ml::Device> {
    #[cfg(feature = "wgpu")]
    let device = if force_cpu {
        Device::Cpu
    } else {
        Device::new_wgpu(0)?
    };
    #[cfg(all(feature = "vulkan", not(feature = "wgpu")))]
    let device = if force_cpu {
        Device::Cpu
    } else {
        Device::new_vulkan(0)?
    };
    #[cfg(all(feature = "rocm", not(feature = "vulkan"), not(feature = "wgpu")))]
    let device = if force_cpu {
        Device::Cpu
    } else {
        Device::new_rocm(0)?
    };
    #[cfg(all(
        feature = "metal",
        not(feature = "rocm"),
        not(feature = "vulkan"),
        not(feature = "wgpu")
    ))]
    let device = if force_cpu {
        Device::Cpu
    } else {
        Device::new_metal(0)?
    };
    #[cfg(all(
        not(feature = "metal"),
        not(feature = "rocm"),
        not(feature = "vulkan"),
        not(feature = "wgpu")
    ))]
    #[allow(clippy::if_same_then_else)]
    let device = if force_cpu {
        Device::Cpu
    } else if hanzo_engine::distributed::use_nccl() && !hanzo_engine::distributed::use_ring() {
        Device::Cpu
    } else if hanzo_engine::distributed::use_ring() {
        // Ring PP: each rank runs on its own local GPU. cuda_if_available silently
        // falls back to CPU, which strands the worker off-device; demand the GPU.
        Device::new_cuda(0)?
    } else {
        Device::cuda_if_available(0)?
    };

    // Log resolved GPU identity (CUDA, ROCm, or Vulkan) BEFORE set_seed() or model loading triggers JIT.
    hanzo_engine::log_selected_cuda_device(&device);
    hanzo_engine::log_selected_rocm_device(&device);
    hanzo_engine::log_selected_vulkan_device(&device);
    hanzo_engine::log_selected_wgpu_device(&device);

    if let Some(seed) = seed {
        device.set_seed(seed)?;
    }

    Ok(device)
}

/// Initializes the device mapping configuration for distributing model layers.
fn init_mapper(
    num_device_layers: &Option<Vec<String>>,
    auto_device_map_params: &AutoDeviceMapParams,
) -> DeviceMapSetting {
    // Parse device mapper
    if let Some(device_layers) = num_device_layers {
        if device_layers.len() == 1 && device_layers[0].parse::<usize>().is_ok() {
            let layers = device_layers[0].parse::<usize>().unwrap();
            DeviceMapSetting::Map(DeviceMapMetadata::from_num_device_layers(vec![
                DeviceLayerMapMetadata { ordinal: 0, layers },
            ]))
        } else {
            let mut mapping = Vec::new();
            for layer in device_layers {
                let split = layer.splitn(2, ':').collect::<Vec<_>>();
                if split.len() < 2 {
                    panic!("Expected layer to be of format ORD:NUM, got {layer}");
                }
                let ord = split[0]
                    .parse::<usize>()
                    .unwrap_or_else(|_| panic!("Failed to parse {} as integer.", split[0]));
                let num = split[1]
                    .parse::<usize>()
                    .unwrap_or_else(|_| panic!("Failed to parse {} as integer.", split[1]));
                for DeviceLayerMapMetadata { ordinal, layers: _ } in &mapping {
                    if *ordinal == ord {
                        panic!("Duplicate ordinal {ord}");
                    }
                }
                mapping.push(DeviceLayerMapMetadata {
                    ordinal: ord,
                    layers: num,
                });
            }
            DeviceMapSetting::Map(DeviceMapMetadata::from_num_device_layers(mapping))
        }
    } else {
        DeviceMapSetting::Auto(auto_device_map_params.clone())
    }
}

/// Logs hardware feature information and the model's sampling strategy and kind.
fn hanzo_instance_info(loader: &dyn Loader) {
    debug!(
        "avx: {}, neon: {}, simd128: {}, f16c: {}",
        hanzo_ml::utils::with_avx(),
        hanzo_ml::utils::with_neon(),
        hanzo_ml::utils::with_simd128(),
        hanzo_ml::utils::with_f16c()
    );

    debug!("Sampling method: penalties -> temperature -> topk -> topp -> minp -> multinomial");
    debug!("Model kind is: {}", loader.get_kind().to_string());
}

/// Whether paged attention is on: the caller's word where the device has a paged path, the
/// engine's default for that device otherwise.
fn configure_paged_attn(device: &Device, paged_attn: Option<bool>) -> bool {
    let paged_path = device.is_cuda()
        || hanzo_engine::distributed::use_nccl()
        || device.is_metal()
        || device.is_rocm()
        || device.is_vulkan();
    if !paged_path {
        if paged_attn == Some(true) {
            warn!("Paged attention is not supported on this device.");
        }
        return false;
    }
    paged_attn.unwrap_or_else(|| hanzo_engine::paged_attn_default(device))
}

/// Initializes the cache configuration for paged attention based on provided parameters.
fn init_cache_config(
    paged_attn_block_size: Option<usize>,
    paged_attn_gpu_mem: Option<usize>,
    paged_attn_gpu_mem_usage: Option<f32>,
    paged_ctxt_len: Option<usize>,
    cache_type: PagedCacheType,
    no_paged_attn: bool,
) -> Result<Option<PagedAttentionConfig>> {
    match (
        paged_attn_block_size,
        paged_attn_gpu_mem,
        paged_attn_gpu_mem_usage,
        paged_ctxt_len,
        paged_attn_supported(),
        no_paged_attn,
    ) {
        (block_size, None, None, None, true, false) => Ok(Some(PagedAttentionConfig::new(
            block_size,
            MemoryGpuConfig::Utilization(0.9),
            cache_type,
        )?)),
        (block_size, None, None, Some(ctxt), true, false) => Ok(Some(PagedAttentionConfig::new(
            block_size,
            MemoryGpuConfig::ContextSize(ctxt),
            cache_type,
        )?)),
        (block_size, None, Some(f), None, true, false) => Ok(Some(PagedAttentionConfig::new(
            block_size,
            MemoryGpuConfig::Utilization(f),
            cache_type,
        )?)),
        (block_size, Some(m), None, None, true, false) => Ok(Some(PagedAttentionConfig::new(
            block_size,
            MemoryGpuConfig::MbAmount(m),
            cache_type,
        )?)),
        (block_size, Some(_m), Some(f), None, true, false) => {
            warn!("Both memory size and usage were specified, defaulting to the usage value.");
            Ok(Some(PagedAttentionConfig::new(
                block_size,
                MemoryGpuConfig::Utilization(f),
                cache_type,
            )?))
        }
        (block_size, Some(_m), None, Some(ctxt), true, false) => {
            warn!(
                "Both memory size and context length were specified, defaulting to context length."
            );
            Ok(Some(PagedAttentionConfig::new(
                block_size,
                MemoryGpuConfig::ContextSize(ctxt),
                cache_type,
            )?))
        }
        (block_size, None, Some(f), Some(_ctxt), true, false) => {
            warn!("Both context length and usage were specified, defaulting to the usage value.");
            Ok(Some(PagedAttentionConfig::new(
                block_size,
                MemoryGpuConfig::Utilization(f),
                cache_type,
            )?))
        }
        (_, _, _, _, _, _) => Ok(None),
    }
}

/// Initializes the scheduler configuration based on cache settings and pipeline metadata.
async fn init_scheduler_config(
    cache_config: &Option<PagedAttentionConfig>,
    pipeline: &LoadedPipeline,
    args_max_seqs: usize,
) -> SchedulerConfig {
    if cache_config.is_some() {
        // Handle case where we may have device mapping
        if let Some(ref cache_config) = pipeline.lock().await.get_metadata().cache_config {
            SchedulerConfig::PagedAttentionMeta {
                max_num_seqs: args_max_seqs,
                config: cache_config.clone(),
            }
        } else {
            SchedulerConfig::DefaultScheduler {
                method: DefaultSchedulerMethod::Fixed(args_max_seqs.try_into().unwrap()),
            }
        }
    } else {
        SchedulerConfig::DefaultScheduler {
            method: DefaultSchedulerMethod::Fixed(args_max_seqs.try_into().unwrap()),
        }
    }
}

/// Configures PagedAttention based on two flags.
///
/// This function resolves the tri-state PagedAttention configuration from
/// the mutually exclusive `paged_attn` and `no_paged_attn` flags.
pub fn configure_paged_attn_from_flags(
    paged_attn: bool,
    no_paged_attn: bool,
) -> Result<Option<bool>> {
    match (paged_attn, no_paged_attn) {
        (true, true) => {
            anyhow::bail!("Error: `--paged-attn` and `--no-paged-attn` cannot be used together.");
        }
        (true, false) => Ok(Some(true)),
        (false, true) => Ok(Some(false)),
        (false, false) => Ok(None),
    }
}

/// Creates a search embedding model configuration for agentic search reranking.
pub fn get_search_embedding_model(
    enable_search: bool,
    search_embedding_model: Option<SearchEmbeddingModel>,
) -> Option<SearchEmbeddingModel> {
    if enable_search {
        Some(search_embedding_model.unwrap_or_default())
    } else {
        None
    }
}

/// Canonical identity of a base checkpoint shared by SwitchLinear MoE LoRA adapters in
/// multi-model serving (`zen7` + `zen7-coder` + `zen7-cyber`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum BaseModelKey {
    Gguf {
        quantized_model_id: String,
        quantized_filename: String,
    },
    Normal {
        model_id: String,
    },
}

fn local_model_weight_paths(model: &ModelSelected) -> Vec<std::path::PathBuf> {
    match base_model_key(model) {
        Some(BaseModelKey::Normal { model_id }) => {
            hanzo_engine::memory_admission::collect_local_weight_paths(std::path::Path::new(
                &model_id,
            ))
        }
        Some(BaseModelKey::Gguf {
            quantized_model_id,
            quantized_filename,
        }) => {
            let base = std::path::Path::new(&quantized_model_id);
            if base.is_dir() {
                let mut paths = Vec::new();
                for part in quantized_filename.split(';') {
                    let trimmed = part.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let candidate = base.join(trimmed);
                    if candidate.is_file() {
                        paths.push(candidate);
                    }
                }
                if !paths.is_empty() {
                    return paths;
                }
            }
            hanzo_engine::memory_admission::collect_local_weight_paths(base)
        }
        None => Vec::new(),
    }
}

fn model_id_hint(model: &ModelSelected) -> Option<String> {
    match base_model_key(model) {
        Some(BaseModelKey::Normal { model_id }) => Some(model_id),
        Some(BaseModelKey::Gguf {
            quantized_model_id,
            quantized_filename,
        }) => {
            let p = std::path::Path::new(&quantized_model_id);
            if p.is_dir() {
                Some(p.join(&quantized_filename).to_string_lossy().to_string())
            } else {
                Some(quantized_model_id)
            }
        }
        None => None,
    }
}

fn base_model_key(model: &ModelSelected) -> Option<BaseModelKey> {
    match model {
        ModelSelected::GGUF {
            quantized_model_id,
            quantized_filename,
            ..
        } => Some(BaseModelKey::Gguf {
            quantized_model_id: quantized_model_id.clone(),
            quantized_filename: quantized_filename.clone(),
        }),
        ModelSelected::LoraGGUF {
            quantized_model_id,
            quantized_filename,
            order,
            ..
        } if order.trim().is_empty() => Some(BaseModelKey::Gguf {
            quantized_model_id: quantized_model_id.clone(),
            quantized_filename: quantized_filename.clone(),
        }),
        ModelSelected::Plain { model_id, .. } | ModelSelected::Run { model_id, .. } => {
            Some(BaseModelKey::Normal {
                model_id: model_id.clone(),
            })
        }
        ModelSelected::Lora {
            model_id: Some(model_id),
            adapter_model_id,
            ..
        } if hanzo_engine::zen7::is_switch_linear_adapter_path(std::path::Path::new(
            adapter_model_id,
        )) || hanzo_engine::zen7::is_compressed_delta_adapter_path(std::path::Path::new(
            adapter_model_id,
        )) =>
        {
            Some(BaseModelKey::Normal {
                model_id: model_id.clone(),
            })
        }
        _ => None,
    }
}

fn switch_linear_adapter_path(model: &ModelSelected) -> Option<&str> {
    match model {
        ModelSelected::LoraGGUF {
            adapters_model_id,
            order,
            ..
        } if order.trim().is_empty() && !adapters_model_id.trim().is_empty() => {
            Some(adapters_model_id.as_str())
        }
        ModelSelected::Lora {
            adapter_model_id, ..
        } if hanzo_engine::zen7::is_switch_linear_adapter_path(std::path::Path::new(
            adapter_model_id,
        )) || hanzo_engine::zen7::is_compressed_delta_adapter_path(std::path::Path::new(
            adapter_model_id,
        )) =>
        {
            Some(adapter_model_id.as_str())
        }
        _ => None,
    }
}

/// Ensures unadapted base models load before any SwitchLinear adapter entry targeting the exact
/// same [`BaseModelKey`], while preserving the relative order of base models.
fn order_models_bases_first(models: Vec<ModelConfig>) -> Vec<ModelConfig> {
    let base_keys: HashSet<BaseModelKey> = models
        .iter()
        .filter(|m| switch_linear_adapter_path(&m.model).is_none())
        .filter_map(|m| base_model_key(&m.model))
        .collect();
    let mut bases = Vec::with_capacity(models.len());
    let mut dependent_adapters = Vec::new();
    for m in models {
        let is_dependent_adapter = switch_linear_adapter_path(&m.model).is_some()
            && base_model_key(&m.model).is_some_and(|k| base_keys.contains(&k));
        if is_dependent_adapter {
            dependent_adapters.push(m);
        } else {
            bases.push(m);
        }
    }
    bases.extend(dependent_adapters);
    bases
}

/// Topologically orders models for loading so that:
/// 1. Every model referenced by another model's `draft_model_id` loads BEFORE its targets.
/// 2. Unadapted base models load BEFORE any SwitchLinear/CompressedDelta adapter sharing the same
///    [`BaseModelKey`].
/// 3. Relative declaration order is preserved whenever there is no dependency edge.
fn order_models_for_load(models: Vec<ModelConfig>) -> Result<Vec<ModelConfig>> {
    validate_multi_model_configs(&models)?;
    let bases_first = order_models_bases_first(models);
    let n = bases_first.len();
    let mut id_to_idx: HashMap<&str, usize> = HashMap::new();
    for (idx, m) in bases_first.iter().enumerate() {
        id_to_idx.insert(m.model_id.as_str(), idx);
        if let Some(ref alias) = m.alias {
            id_to_idx.insert(alias.as_str(), idx);
        }
    }

    // Build dependency edges: dep -> target (dep must load before target).
    let mut indegree = vec![0usize; n];
    let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (idx, m) in bases_first.iter().enumerate() {
        if let Some(ref draft_id) = m.draft_model_id {
            if let Some(&dep_idx) = id_to_idx.get(draft_id.trim()) {
                dependents[dep_idx].push(idx);
                indegree[idx] += 1;
            }
        }
    }

    // Stable Kahn's algorithm using a min-heap (Reverse<usize>) over original indices so
    // independent models keep their exact relative order.
    let mut ready: std::collections::BinaryHeap<std::cmp::Reverse<usize>> =
        std::collections::BinaryHeap::new();
    for (idx, &deg) in indegree.iter().enumerate() {
        if deg == 0 {
            ready.push(std::cmp::Reverse(idx));
        }
    }

    let mut order = Vec::with_capacity(n);
    while let Some(std::cmp::Reverse(idx)) = ready.pop() {
        order.push(idx);
        for &next in &dependents[idx] {
            indegree[next] -= 1;
            if indegree[next] == 0 {
                ready.push(std::cmp::Reverse(next));
            }
        }
    }
    if order.len() != n {
        anyhow::bail!("cyclic draft_model_id dependency prevented topological load ordering");
    }

    let mut slots: Vec<Option<ModelConfig>> = bases_first.into_iter().map(Some).collect();
    let ordered = order
        .into_iter()
        .map(|i| slots[i].take().expect("each model emitted once"))
        .collect();
    Ok(order_models_bases_first(ordered))
}

fn collect_switch_linear_adapter_layers(
    models: &[ModelConfig],
) -> HashMap<BaseModelKey, Vec<std::ops::RangeInclusive<usize>>> {
    let mut map: HashMap<BaseModelKey, Vec<std::ops::RangeInclusive<usize>>> = HashMap::new();
    for m in models {
        let (Some(key), Some(path)) = (
            base_model_key(&m.model),
            switch_linear_adapter_path(&m.model),
        ) else {
            continue;
        };
        let sku = m.alias.as_deref().unwrap_or(&m.model_id);
        if let Ok(spec) = hanzo_engine::zen7::SwitchLinearAdapterSpec::from_path(sku, path) {
            map.entry(key).or_default().push(spec.layers);
        }
    }
    map
}

/// Resolve effective PagedAttention setting when Unlimited QSA Sliding Window is configured.
/// When `qsa_sw` is active, routes cleanly through the O(1) eager hybrid sliding path (disabling
/// PagedAttention) with a concise startup log; when `None`, defers to standard hardware/DFlash
/// PagedAttention resolution unchanged.
fn resolve_qsa_sliding_paged_attn(
    device: &Device,
    explicit_paged_attn: Option<bool>,
    dflash_attached: bool,
    qsa_sw: Option<hanzo_engine::QsaSlidingWindowConfig>,
) -> bool {
    if let Some(cfg) = qsa_sw {
        if explicit_paged_attn == Some(true) {
            warn!(
                "QSA unlimited sliding window active (sink={}, landmarks={}, window={}) \
                 -> overriding `--paged-attn on` and routing through eager hybrid sliding path",
                cfg.sink_tokens, cfg.landmark_tokens, cfg.window_tokens
            );
        } else {
            info!(
                "QSA unlimited sliding window active (sink={}, landmarks={}, window={}) \
                 -> routing through eager hybrid sliding path (PagedAttention disabled)",
                cfg.sink_tokens, cfg.landmark_tokens, cfg.window_tokens
            );
        }
        return false;
    }
    crate::auto_profile::auto_paged_attn_for_dflash(device, explicit_paged_attn, dflash_attached)
}

#[cfg(test)]
mod switch_linear_multi_model_tests {
    use super::*;
    use hanzo_engine::ModelDType;

    fn gguf_base(alias: &str, dir: &str, files: &str) -> ModelConfig {
        ModelConfig::new(
            alias.to_string(),
            ModelSelected::GGUF {
                tok_model_id: Some(dir.to_string()),
                quantized_model_id: dir.to_string(),
                quantized_filename: files.to_string(),
                dtype: ModelDType::Auto,
                topology: None,
                rope_yarn_factor: None,
                max_seq_len: 4096,
                max_batch_size: 16,
            },
        )
        .with_alias(alias.to_string())
    }

    fn gguf_adapter(alias: &str, dir: &str, files: &str, adapter_path: &str) -> ModelConfig {
        ModelConfig::new(
            alias.to_string(),
            ModelSelected::LoraGGUF {
                tok_model_id: Some(dir.to_string()),
                quantized_model_id: dir.to_string(),
                quantized_filename: files.to_string(),
                adapters_model_id: adapter_path.to_string(),
                order: String::new(),
                dtype: ModelDType::Auto,
                topology: None,
                max_seq_len: 4096,
                max_batch_size: 16,
            },
        )
        .with_alias(alias.to_string())
    }

    #[test]
    fn four_model_gguf_groups_adapters_onto_shared_base_even_when_listed_first() {
        let dir = "/data/models/zen7-gguf";
        let files = "Zen7-35B-A3B-Q4_K_M.gguf;Zen7-35B-A3B-PLE-Q8_0.gguf";
        let mini_files = "Zen7-Mini-35B-A3B-PQ2_0.gguf;Zen7-35B-A3B-PLE-Q8_0.gguf";

        // Intentionally put coder before zen7 base to verify base-first ordering.
        let ordered = order_models_bases_first(vec![
            gguf_adapter("zen7-coder", dir, files, "/data/adapters/coder"),
            gguf_base("zen7", dir, files),
            gguf_adapter("zen7-cyber", dir, files, "/data/adapters/cyber"),
            gguf_base("zen7-mini", "/data/models/zen7-mini-gguf", mini_files),
        ]);
        let aliases: Vec<&str> = ordered
            .iter()
            .map(|m| m.alias.as_deref().unwrap())
            .collect();
        assert_eq!(
            aliases,
            vec!["zen7", "zen7-mini", "zen7-coder", "zen7-cyber"]
        );

        // zen7, zen7-coder, and zen7-cyber share the exact same BaseModelKey; zen7-mini differs.
        let k_base = base_model_key(&ordered[0].model).unwrap();
        let k_mini = base_model_key(&ordered[1].model).unwrap();
        let k_coder = base_model_key(&ordered[2].model).unwrap();
        let k_cyber = base_model_key(&ordered[3].model).unwrap();
        assert_eq!(k_base, k_coder);
        assert_eq!(k_base, k_cyber);
        assert_ne!(k_base, k_mini);

        assert_eq!(
            switch_linear_adapter_path(&ordered[2].model),
            Some("/data/adapters/coder")
        );
        assert_eq!(
            switch_linear_adapter_path(&ordered[3].model),
            Some("/data/adapters/cyber")
        );
        assert!(switch_linear_adapter_path(&ordered[0].model).is_none());
    }

    #[test]
    fn legacy_lora_gguf_with_xlora_order_is_not_rerouted_to_switch_linear() {
        let legacy = ModelSelected::LoraGGUF {
            tok_model_id: None,
            quantized_model_id: "repo".to_string(),
            quantized_filename: "m.gguf".to_string(),
            adapters_model_id: "adapter".to_string(),
            order: "/tmp/order.json".to_string(),
            dtype: ModelDType::Auto,
            topology: None,
            max_seq_len: 4096,
            max_batch_size: 16,
        };
        assert!(base_model_key(&legacy).is_none());
        assert!(switch_linear_adapter_path(&legacy).is_none());
    }

    #[test]
    fn qsa_unlimited_window_auto_routes_to_eager_hybrid_sliding_path() {
        let cpu = Device::Cpu;
        let sw = hanzo_engine::QsaSlidingWindowConfig::zen7();
        // When Unlimited QSA Sliding Window is ON, PagedAttention is disabled even if
        // explicit `--paged-attn on` or `dflash_attached = true` was passed.
        assert!(!resolve_qsa_sliding_paged_attn(&cpu, None, false, Some(sw)));
        assert!(!resolve_qsa_sliding_paged_attn(
            &cpu,
            Some(true),
            true,
            Some(sw)
        ));
        assert!(!resolve_qsa_sliding_paged_attn(
            &cpu,
            Some(false),
            false,
            Some(sw)
        ));

        // When OFF, behavior delegates unchanged to standard hardware resolution.
        assert!(!resolve_qsa_sliding_paged_attn(&cpu, None, false, None));
    }

    #[test]
    fn parse_multi_model_json_supports_legacy_array_and_new_object_with_ple_bank() {
        // 1. Legacy JSON array (exact shipped examples/multi-model-advanced-config.json).
        let legacy_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../examples/multi-model-advanced-config.json");
        let legacy_raw = std::fs::read_to_string(&legacy_path).expect("read legacy example JSON");
        let legacy = parse_multi_model_config_json(&legacy_raw)
            .expect("legacy array JSON must remain 100% backwards-compatible");
        assert!(legacy.ple_bank.is_none());
        assert_eq!(legacy.models.len(), 8);
        assert_eq!(legacy.models[0].model_id, "llama3-3b-instruct");

        // 2. New top-level JSON object with shared ple_bank + shared draft_model_id
        //    (exact shipped examples/zen-stack.json).
        let stack_path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/zen-stack.json");
        let stack_raw = std::fs::read_to_string(&stack_path).expect("read zen-stack.json");
        let stack = parse_multi_model_config_json(&stack_raw)
            .expect("zen-stack.json must parse and validate cleanly");
        let ple = stack.ple_bank.expect("ple_bank must be present");
        assert_eq!(ple.top_k, 4);
        assert!(ple.inject_context);
        assert_eq!(stack.models.len(), 4);
        assert_eq!(stack.models[0].model_id, "zen6-nano-0.8b");
        assert_eq!(stack.models[1].model_id, "zen8-nano-4b");
        assert_eq!(stack.models[2].model_id, "zen7-35b-a3b");
        assert_eq!(
            stack.models[2].draft_model_id.as_deref(),
            Some("zen6-nano-0.8b")
        );
        assert_eq!(stack.models[2].draft_gamma, Some(5));
        assert_eq!(stack.models[3].model_id, "zen8");
        assert_eq!(
            stack.models[3].draft_model_id.as_deref(),
            Some("zen6-nano-0.8b")
        );
        assert_eq!(stack.models[3].draft_gamma, Some(5));
    }

    #[test]
    fn draft_model_id_validation_rejects_unknown_self_and_cycles_fail_closed() {
        let plain_entry = |id: &str, draft_id: Option<&str>, gamma: Option<usize>| {
            let mut m = ModelConfig::new(
                id.to_string(),
                ModelSelected::Plain {
                    model_id: format!("/models/{id}"),
                    tokenizer_json: None,
                    arch: None,
                    dtype: ModelDType::Auto,
                    topology: None,
                    organization: None,
                    write_uqff: None,
                    from_uqff: None,
                    imatrix: None,
                    calibration_file: None,
                    max_seq_len: 4096,
                    max_batch_size: 16,
                    hf_cache_path: None,
                    matformer_config_path: None,
                    matformer_slice_name: None,
                },
            );
            m.draft_model_id = draft_id.map(str::to_string);
            m.draft_gamma = gamma;
            m
        };

        // Unknown draft_model_id rejected.
        let err = validate_multi_model_configs(&[plain_entry("zen7", Some("missing-nano"), None)])
            .expect_err("unknown draft_model_id must fail");
        assert!(err.to_string().contains("unknown draft_model_id"), "{err}");

        // Self-draft rejected.
        let err = validate_multi_model_configs(&[plain_entry("zen7", Some("zen7"), None)])
            .expect_err("self-draft must fail");
        assert!(err.to_string().contains("cannot reference itself"), "{err}");

        // Two-node cycle rejected.
        let err = validate_multi_model_configs(&[
            plain_entry("a", Some("b"), None),
            plain_entry("b", Some("a"), None),
        ])
        .expect_err("2-cycle must fail");
        assert!(err.to_string().contains("cyclic draft_model_id"), "{err}");

        // Three-node cycle rejected.
        let err = validate_multi_model_configs(&[
            plain_entry("a", Some("b"), None),
            plain_entry("b", Some("c"), None),
            plain_entry("c", Some("a"), None),
        ])
        .expect_err("3-cycle must fail");
        assert!(err.to_string().contains("cyclic draft_model_id"), "{err}");

        // Conflict: both draft_model_id and draft_model_path rejected.
        let mut both = plain_entry("zen7", Some("zen6-nano-0.8b"), Some(4));
        both.draft_model_path = Some("/models/other".to_string());
        assert!(
            validate_multi_model_configs(&[plain_entry("zen6-nano-0.8b", None, None), both])
                .is_err()
        );

        // Invalid gamma rejected.
        assert!(validate_multi_model_configs(&[plain_entry("a", None, Some(0))]).is_err());
        assert!(validate_multi_model_configs(&[plain_entry("a", None, Some(17))]).is_err());

        // Topological ordering moves drafter before targets even when listed after them.
        let ordered = order_models_for_load(vec![
            plain_entry("zen7", Some("zen6-nano-0.8b"), Some(5)),
            plain_entry("zen8", Some("zen6-nano-0.8b"), Some(5)),
            plain_entry("zen6-nano-0.8b", None, None),
        ])
        .expect("acyclic draft graph must order cleanly");
        let ids: Vec<&str> = ordered.iter().map(|m| m.model_id.as_str()).collect();
        assert_eq!(ids, vec!["zen6-nano-0.8b", "zen7", "zen8"]);
    }

    #[test]
    fn select_draft_model_from_path_detects_plain_safetensors_dir_vs_gguf() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), b"{}").unwrap();
        std::fs::write(dir.path().join("model.safetensors"), b"stub").unwrap();

        // Local safetensors directory without explicit GGUF filename -> Plain.
        match select_draft_model_from_path(dir.path().to_str().unwrap(), None, 8192, 4) {
            ModelSelected::Plain {
                model_id,
                max_seq_len,
                max_batch_size,
                ..
            } => {
                assert_eq!(model_id, dir.path().to_str().unwrap());
                assert_eq!(max_seq_len, 8192);
                assert_eq!(max_batch_size, 4);
            }
            other => panic!("expected ModelSelected::Plain for safetensors dir, got {other:?}"),
        }

        // Explicit quantized file -> GGUF preserved.
        match select_draft_model_from_path(
            dir.path().to_str().unwrap(),
            Some("nano-q4.gguf"),
            8192,
            4,
        ) {
            ModelSelected::GGUF {
                quantized_filename, ..
            } => assert_eq!(quantized_filename, "nano-q4.gguf"),
            other => panic!("expected ModelSelected::GGUF when quantized file set, got {other:?}"),
        }

        // Direct .gguf file path -> GGUF with split dir + filename.
        match select_draft_model_from_path("/data/models/zen6-nano-0.8b.gguf", None, 4096, 2) {
            ModelSelected::GGUF {
                quantized_model_id,
                quantized_filename,
                ..
            } => {
                assert_eq!(quantized_model_id, "/data/models");
                assert_eq!(quantized_filename, "zen6-nano-0.8b.gguf");
            }
            other => panic!("expected ModelSelected::GGUF for .gguf path, got {other:?}"),
        }
    }
}
