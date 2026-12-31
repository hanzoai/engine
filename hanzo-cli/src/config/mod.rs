//! Configuration file loading for hanzo-cli
//!
//! Supports a full TOML configuration that mirrors the CLI options while
//! allowing multiple models without aliases.

use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::{Path, PathBuf};

use crate::args::{
    AdapterOptions, CacheOptions, DeviceOptions, FormatOptions, GlobalOptions, ModelSourceOptions,
    ModelType, MultimodalOptions, PagedAttentionOptions, QuantizationOptions, RuntimeOptions,
    SandboxOptions, ServerOptions, SpeechSourceOptions,
};
use hanzo_engine::{ModelDType, NormalLoaderType, TokenSource};

#[derive(Deserialize)]
#[serde(tag = "command", rename_all = "kebab-case")]
pub enum CliConfig {
    // Both boxed: each is hundreds of bytes, and the server's options make them differ by more
    // than clippy's large_enum_variant allows.
    Serve(Box<ServeConfig>),
    Run(Box<RunConfig>),
}

#[derive(Deserialize, Default)]
pub struct ServeConfig {
    #[serde(default)]
    pub global: GlobalOptionsToml,
    #[serde(default)]
    pub runtime: RuntimeOptions,
    #[serde(default)]
    pub server: ServerOptions,
    #[serde(default)]
    pub paged_attn: PagedAttentionOptions,
    #[serde(default)]
    pub cache: CacheOptions,
    #[serde(default)]
    pub sandbox: SandboxOptions,
    #[serde(default)]
    pub models: Vec<ModelEntry>,
    #[serde(default)]
    pub default_model_id: Option<String>,
    /// Optional in-process Kai decisions runtime (`[kai]`).
    #[serde(default)]
    pub kai: hanzo_server_core::decisions::KaiConfig,
    /// Optional shared `.plebank` mounted ONCE across all models (`[ple_bank]`).
    #[serde(default)]
    pub ple_bank: Option<hanzo_server_core::ple_adapters::PleBankConfig>,
}

#[derive(Deserialize, Default)]
pub struct RunConfig {
    #[serde(default)]
    pub global: GlobalOptionsToml,
    #[serde(default)]
    pub runtime: RuntimeOptions,
    #[serde(default)]
    pub paged_attn: PagedAttentionOptions,
    #[serde(default)]
    pub cache: CacheOptions,
    #[serde(default)]
    pub sandbox: SandboxOptions,
    #[serde(default)]
    pub models: Vec<ModelEntry>,
    #[serde(default, alias = "enable_thinking")]
    pub thinking: Option<bool>,
    /// Optional shared `.plebank` mounted ONCE across all models (`[ple_bank]`).
    #[serde(default)]
    pub ple_bank: Option<hanzo_server_core::ple_adapters::PleBankConfig>,
}

#[derive(Deserialize, Default, Clone)]
pub struct GlobalOptionsToml {
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub log: Option<PathBuf>,
    #[serde(default)]
    pub token_source: Option<String>,
}

#[derive(Deserialize, Clone, Copy)]
#[serde(rename_all = "kebab-case")]
pub enum ModelKind {
    Auto,
    Text,
    Multimodal,
    Diffusion,
    Speech,
    Embedding,
}

#[derive(Deserialize, Clone)]
pub struct ModelEntry {
    pub kind: ModelKind,
    pub model_id: String,
    /// Optional public API name exposed via `/v1/models` (e.g. `"zen7"`, `"zen7-mini"`,
    /// `"zen7-coder"`, `"zen7-cyber"` when `model_id` is a local directory or HF repo).
    #[serde(default, alias = "served_name")]
    pub alias: Option<String>,
    #[serde(default)]
    pub tokenizer: Option<PathBuf>,
    #[serde(default)]
    pub arch: Option<String>,
    #[serde(default)]
    pub dac_model_id: Option<String>,
    #[serde(default)]
    pub dtype: ModelDType,
    #[serde(default)]
    pub format: FormatOptions,
    #[serde(default)]
    pub adapter: AdapterOptions,
    #[serde(default)]
    pub quantization: QuantizationOptions,
    #[serde(default)]
    pub device: DeviceOptionsToml,
    #[serde(default)]
    pub multimodal: MultimodalOptions,
    #[serde(default)]
    pub chat_template: Option<PathBuf>,
    #[serde(default)]
    pub jinja_explicit: Option<PathBuf>,
    /// Path to a MatFormer slice config. Only meaningful for MatFormer-trained models like Gemma 3n.
    #[serde(default)]
    pub matformer_config_path: Option<PathBuf>,
    /// Named slice to load from the MatFormer config.
    #[serde(default)]
    pub matformer_slice_name: Option<String>,
    /// Optional `model_id` or `alias` of another model in this config to reuse as speculative drafter.
    #[serde(default)]
    pub draft_model_id: Option<String>,
    /// Optional standalone draft model path/ID.
    #[serde(default)]
    pub draft_model_path: Option<String>,
    /// Optional speculative draft tokens proposed per verification step (`1..=16`).
    #[serde(default)]
    pub draft_gamma: Option<usize>,
}

#[derive(Deserialize, Default, Clone)]
pub struct DeviceOptionsToml {
    #[serde(default)]
    pub cpu: Option<bool>,
    #[serde(default)]
    pub device_layers: Option<Vec<String>>,
    #[serde(default)]
    pub topology: Option<PathBuf>,
    #[serde(default)]
    pub hf_cache: Option<PathBuf>,
    #[serde(default)]
    pub max_seq_len: Option<usize>,
    #[serde(default)]
    pub max_batch_size: Option<usize>,
}

pub fn load_cli_config(path: &Path) -> Result<CliConfig> {
    if path
        .extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.eq_ignore_ascii_case("toml"))
        != Some(true)
    {
        anyhow::bail!("hanzo-cli config files must be .toml");
    }

    let contents = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read config file {}", path.to_string_lossy()))?;

    let config: CliConfig =
        toml::from_str(&contents).context("Failed to parse TOML config file")?;
    validate_config(&config)?;
    Ok(config)
}

fn validate_config(config: &CliConfig) -> Result<()> {
    let (models, default_model_id, ple_bank) = match config {
        CliConfig::Serve(cfg) => (
            &cfg.models,
            cfg.default_model_id.as_ref(),
            cfg.ple_bank.as_ref(),
        ),
        CliConfig::Run(cfg) => (&cfg.models, None, cfg.ple_bank.as_ref()),
    };

    if let Some(ple) = ple_bank {
        ple.validate()?;
    }

    if models.is_empty() {
        anyhow::bail!("Config must define at least one model in [[models]]");
    }

    if let Some(default_id) = default_model_id {
        let has_model = models.iter().any(|model| {
            model.model_id == *default_id || model.alias.as_deref() == Some(default_id.as_str())
        });
        if !has_model {
            anyhow::bail!(
                "default_model_id '{}' does not match any model_id or alias in [[models]]",
                default_id
            );
        }
    }

    // Match `build_model_configs`: each entry's effective runtime key is `alias.unwrap_or(model_id)`.
    let mut id_to_idx = std::collections::HashMap::new();
    for (idx, model) in models.iter().enumerate() {
        let effective_id = model.alias.as_deref().unwrap_or(model.model_id.as_str());
        if effective_id.trim().is_empty() {
            anyhow::bail!("models[{idx}] effective model_id/alias must be non-empty");
        }
        if let Some(prev) = id_to_idx.insert(effective_id, idx) {
            anyhow::bail!(
                "Duplicate effective model id '{}' in [[models]] (indices {prev} and {idx})",
                effective_id
            );
        }
    }

    let mut draft_edges: Vec<Option<usize>> = vec![None; models.len()];
    for (idx, model) in models.iter().enumerate() {
        if let Some(gamma) = model.draft_gamma {
            hanzo_server_core::server::validate_draft_gamma(gamma)?;
        }
        if let Some(ref path) = model.draft_model_path {
            if path.trim().is_empty() {
                anyhow::bail!("model '{}' has empty draft_model_path", model.model_id);
            }
        }
        if model.draft_model_id.is_some() && model.draft_model_path.is_some() {
            anyhow::bail!(
                "model '{}' cannot specify both draft_model_id and draft_model_path",
                model.model_id
            );
        }
        if let Some(ref draft_id) = model.draft_model_id {
            let trimmed = draft_id.trim();
            if trimmed.is_empty() {
                anyhow::bail!("model '{}' has empty draft_model_id", model.model_id);
            }
            let Some(&target_idx) = id_to_idx.get(trimmed) else {
                anyhow::bail!(
                    "model '{}' references unknown draft_model_id '{}' (must match another model's effective alias/model_id)",
                    model.model_id,
                    draft_id
                );
            };
            if target_idx == idx {
                anyhow::bail!(
                    "model '{}' cannot reference itself as draft_model_id '{}'",
                    model.model_id,
                    draft_id
                );
            }
            draft_edges[idx] = Some(target_idx);
        }
    }

    let mut visit_state = vec![0u8; models.len()];
    for start in 0..models.len() {
        if visit_state[start] != 0 {
            continue;
        }
        let mut cur = start;
        let mut path = Vec::new();
        while visit_state[cur] == 0 {
            visit_state[cur] = 1;
            path.push(cur);
            match draft_edges[cur] {
                Some(next) if visit_state[next] == 1 => {
                    anyhow::bail!(
                        "cyclic draft_model_id dependency detected involving '{}' -> '{}'",
                        models[cur].model_id,
                        models[next].model_id
                    );
                }
                Some(next) if visit_state[next] == 0 => cur = next,
                _ => break,
            }
        }
        for node in path {
            visit_state[node] = 2;
        }
    }

    let mut cpu_setting: Option<bool> = None;
    for model in models {
        if let Some(cpu) = model.device.cpu {
            match cpu_setting {
                None => cpu_setting = Some(cpu),
                Some(existing) if existing != cpu => {
                    anyhow::bail!(
                        "cpu must be consistent across all models (found both true and false)"
                    );
                }
                _ => {}
            }
        }
    }

    Ok(())
}

impl GlobalOptionsToml {
    pub fn to_global_options(&self) -> Result<GlobalOptions> {
        let token_source = match &self.token_source {
            Some(value) => value
                .parse()
                .map_err(|err| anyhow::anyhow!("Invalid token_source: {err}"))?,
            None => TokenSource::CacheToken,
        };

        Ok(GlobalOptions {
            seed: self.seed,
            log: self.log.clone(),
            token_source,
            verbose: 0,
            no_autotune_cache: false,
        })
    }
}

impl DeviceOptionsToml {
    pub fn to_device_options(&self, cpu: bool) -> DeviceOptions {
        let defaults = DeviceOptions::default();
        DeviceOptions {
            cpu,
            device_layers: self.device_layers.clone(),
            topology: self.topology.clone(),
            hf_cache: self.hf_cache.clone(),
            max_seq_len: self.max_seq_len.unwrap_or(defaults.max_seq_len),
            max_batch_size: self.max_batch_size.unwrap_or(defaults.max_batch_size),
        }
    }
}

impl ModelEntry {
    pub fn to_model_type(&self, cpu: bool) -> Result<ModelType> {
        let device = self.device.to_device_options(cpu);
        let cache = CacheOptions::default();

        if matches!(self.kind, ModelKind::Speech) {
            let model = SpeechSourceOptions {
                model_id: self.model_id.clone(),
                tokenizer: self.tokenizer.clone(),
                arch: self.arch.clone(),
                dac_model_id: self.dac_model_id.clone(),
                dtype: self.dtype,
            };
            return Ok(ModelType::Speech {
                model,
                quantization: self.quantization.clone(),
                device,
            });
        }

        let parsed_arch = self
            .arch
            .as_deref()
            .map(|a| a.parse::<NormalLoaderType>().map_err(anyhow::Error::msg))
            .transpose()?;
        let model = ModelSourceOptions {
            model_id: self.model_id.clone(),
            tokenizer: self.tokenizer.clone(),
            arch: parsed_arch,
            dtype: self.dtype,
        };

        Ok(match self.kind {
            ModelKind::Auto => ModelType::Auto {
                model,
                format: self.format.clone(),
                adapter: self.adapter.clone(),
                quantization: self.quantization.clone(),
                device,
                cache,
                multimodal: self.multimodal.clone(),
            },
            ModelKind::Text => ModelType::Text {
                model,
                format: self.format.clone(),
                adapter: self.adapter.clone(),
                quantization: self.quantization.clone(),
                device,
                cache,
            },
            ModelKind::Multimodal => ModelType::Multimodal {
                model,
                format: self.format.clone(),
                adapter: self.adapter.clone(),
                quantization: self.quantization.clone(),
                device,
                cache,
                multimodal: self.multimodal.clone(),
            },
            ModelKind::Diffusion => ModelType::Diffusion { model, device },
            ModelKind::Speech => unreachable!(),
            ModelKind::Embedding => ModelType::Embedding {
                model,
                format: self.format.clone(),
                quantization: self.quantization.clone(),
                device,
                cache,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::args::SandboxProfileArg;

    /// The shipped example is the only config most people start from, and nothing else loads it.
    #[test]
    fn example_cli_config_loads_with_its_sandbox_profile() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/cli-config.toml");
        let CliConfig::Serve(cfg) = load_cli_config(&path).expect("example config must load")
        else {
            panic!("the example is a serve config");
        };
        assert_eq!(cfg.sandbox.profile, Some(SandboxProfileArg::Developer));
        assert_eq!(cfg.sandbox.max_cpu_secs, Some(600));
        assert!(
            cfg.sandbox.network.is_none(),
            "network is left to the profile"
        );
    }

    #[test]
    fn multi_model_zen7_gguf_toml_parses_with_alias_default_and_no_xlora_order() {
        let toml_text = r#"
command = "serve"
default_model_id = "zen7"

[server]
host = "0.0.0.0"
port = 1234

[[models]]
kind = "text"
alias = "zen7"
model_id = "/data/models/zen7-gguf"
format = { format = "gguf", quantized_file = "Zen7-35B-A3B-Q4_K_M.gguf;Zen7-35B-A3B-PLE-Q8_0.gguf", tok_model_id = "/data/models/zen7-gguf" }

[[models]]
kind = "text"
alias = "zen7-coder"
model_id = "/data/models/zen7-gguf"
format = { format = "gguf", quantized_file = "Zen7-35B-A3B-Q4_K_M.gguf;Zen7-35B-A3B-PLE-Q8_0.gguf", tok_model_id = "/data/models/zen7-gguf" }
adapter = { lora = "/data/adapters/zen7-coder" }

[[models]]
kind = "text"
alias = "zen7-cyber"
model_id = "/data/models/zen7-gguf"
format = { format = "gguf", quantized_file = "Zen7-35B-A3B-Q4_K_M.gguf;Zen7-35B-A3B-PLE-Q8_0.gguf", tok_model_id = "/data/models/zen7-gguf" }
adapter = { lora = "/data/adapters/zen7-cyber" }

[[models]]
kind = "text"
alias = "zen7-mini"
model_id = "/data/models/zen7-mini-gguf"
format = { format = "gguf", quantized_file = "Zen7-Mini-35B-A3B-PQ2_0.gguf;Zen7-35B-A3B-PLE-Q8_0.gguf", tok_model_id = "/data/models/zen7-gguf" }
"#;
        let parsed: CliConfig = toml::from_str(toml_text).expect("TOML must parse");
        validate_config(&parsed).expect("default_model_id matching alias 'zen7' must validate");
        let CliConfig::Serve(cfg) = parsed else {
            panic!("expected serve config");
        };
        assert_eq!(cfg.models.len(), 4);
        assert_eq!(
            cfg.models[1].adapter.lora.as_deref(),
            Some("/data/adapters/zen7-coder")
        );
        assert!(cfg.models[1].adapter.xlora_order.is_none());
        assert!(!cfg.kai.is_enabled());
    }

    #[test]
    fn speech_toml_entry_supports_qwen3_tts_arch() {
        let toml_text = r#"
command = "serve"

[[models]]
kind = "speech"
alias = "qwen3-tts"
model_id = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
arch = "qwen3_tts"
"#;
        let parsed: CliConfig = toml::from_str(toml_text).expect("TOML must parse");
        validate_config(&parsed).expect("speech config must validate");
        let CliConfig::Serve(cfg) = parsed else {
            panic!("expected serve config");
        };
        let mt = cfg.models[0].to_model_type(true).unwrap();
        match mt {
            ModelType::Speech { model, .. } => {
                assert_eq!(model.arch.as_deref(), Some("qwen3_tts"));
            }
            _ => panic!("expected ModelType::Speech"),
        }
    }

    #[test]
    fn serve_toml_parses_optional_kai_section() {
        let toml_text = r#"
command = "serve"
default_model_id = "zen7"

[server]
host = "0.0.0.0"
port = 36900

[kai]
models = ["kai=/data/models/kai-2", "kai-1=/data/models/kai-1"]
device = "cuda"
library = "/usr/local/lib/libkai.so"
reach = 8192
zen7_model = "zen7"

[[models]]
kind = "text"
alias = "zen7"
model_id = "/data/models/zen7-gguf"
"#;
        let parsed: CliConfig = toml::from_str(toml_text).expect("TOML with [kai] must parse");
        validate_config(&parsed).expect("config with [kai] must validate");
        let CliConfig::Serve(cfg) = parsed else {
            panic!("expected serve config");
        };
        assert!(cfg.kai.is_enabled());
        assert_eq!(
            cfg.kai.models,
            vec!["kai=/data/models/kai-2", "kai-1=/data/models/kai-1"]
        );
        assert_eq!(cfg.kai.device.as_deref(), Some("cuda"));
        assert_eq!(
            cfg.kai.library.as_deref(),
            Some(Path::new("/usr/local/lib/libkai.so"))
        );
        assert_eq!(cfg.kai.reach, Some(8192));
        assert_eq!(cfg.kai.zen7_model.as_deref(), Some("zen7"));
    }

    #[test]
    fn serve_toml_parses_pq_tls_server_options() {
        let toml_text = r#"
command = "serve"

[server]
host = "0.0.0.0"
port = 36900
pq_tls = true
tls_cert = "/etc/hanzo/pq-zap-tls/tls.crt"
tls_key = "/etc/hanzo/pq-zap-tls/tls.key"
tls_ca = "/etc/hanzo/pq-zap-tls/ca.crt"

[[models]]
kind = "text"
alias = "zen7"
model_id = "/data/models/zen7-gguf"
"#;
        let parsed: CliConfig = toml::from_str(toml_text).expect("TOML with PQ TLS must parse");
        validate_config(&parsed).expect("config with PQ TLS must validate");
        let CliConfig::Serve(cfg) = parsed else {
            panic!("expected serve config");
        };
        assert!(cfg.server.pq_tls);
        assert_eq!(
            cfg.server.tls_cert.as_deref(),
            Some(Path::new("/etc/hanzo/pq-zap-tls/tls.crt"))
        );
        assert_eq!(
            cfg.server.tls_key.as_deref(),
            Some(Path::new("/etc/hanzo/pq-zap-tls/tls.key"))
        );
        assert_eq!(
            cfg.server.tls_ca.as_deref(),
            Some(Path::new("/etc/hanzo/pq-zap-tls/ca.crt"))
        );
    }

    #[test]
    fn toml_validation_rejects_bad_draft_model_id_cycles_and_gamma_bounds() {
        // Unknown draft_model_id fails validation.
        let unknown = r#"
command = "serve"

[[models]]
kind = "text"
alias = "zen7"
model_id = "/data/models/zen7"
draft_model_id = "missing-nano"
"#;
        let parsed: CliConfig = toml::from_str(unknown).unwrap();
        assert!(validate_config(&parsed).is_err());

        // Self-draft cycle fails validation.
        let self_draft = r#"
command = "serve"

[[models]]
kind = "text"
alias = "zen7"
model_id = "/data/models/zen7"
draft_model_id = "zen7"
"#;
        let parsed: CliConfig = toml::from_str(self_draft).unwrap();
        assert!(validate_config(&parsed).is_err());

        // Two-node cycle fails validation.
        let cycle = r#"
command = "serve"

[[models]]
kind = "text"
alias = "a"
model_id = "/data/models/a"
draft_model_id = "b"

[[models]]
kind = "text"
alias = "b"
model_id = "/data/models/b"
draft_model_id = "a"
"#;
        let parsed: CliConfig = toml::from_str(cycle).unwrap();
        assert!(validate_config(&parsed).is_err());

        // Out-of-range draft_gamma fails validation.
        let bad_gamma = r#"
command = "serve"

[[models]]
kind = "text"
alias = "zen6-nano"
model_id = "/data/models/zen6-nano"

[[models]]
kind = "text"
alias = "zen7"
model_id = "/data/models/zen7"
draft_model_id = "zen6-nano"
draft_gamma = 17
"#;
        let parsed: CliConfig = toml::from_str(bad_gamma).unwrap();
        assert!(validate_config(&parsed).is_err());

        // Referencing raw model_id path when alias overrides it must fail validation
        // (matching `build_model_configs` effective runtime key).
        let raw_path_ref = r#"
command = "serve"

[[models]]
kind = "text"
alias = "zen6-nano"
model_id = "/data/models/zen6-nano"

[[models]]
kind = "text"
alias = "zen7"
model_id = "/data/models/zen7"
draft_model_id = "/data/models/zen6-nano"
"#;
        let parsed: CliConfig = toml::from_str(raw_path_ref).unwrap();
        assert!(validate_config(&parsed).is_err());

        // Empty draft_model_path fails validation.
        let blank_path = r#"
command = "serve"

[[models]]
kind = "text"
alias = "zen7"
model_id = "/data/models/zen7"
draft_model_path = "   "
"#;
        let parsed: CliConfig = toml::from_str(blank_path).unwrap();
        assert!(validate_config(&parsed).is_err());
    }
}
