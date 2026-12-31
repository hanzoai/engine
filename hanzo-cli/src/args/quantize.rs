//! Quantize command argument structs for UQFF and GGUF generation

use clap::{Args, Subcommand, ValueEnum};
use hanzo_engine::{
    AutoDeviceMapParams, IsqOrganization, ModelDType, NormalLoaderType, VisionTensorPolicy,
    Zen8QuantPreset,
};
use std::path::PathBuf;

/// Output container format for the quantize command.
#[derive(ValueEnum, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutputFormat {
    /// Hanzo UQFF: flexible multi-quant single-file format (default).
    #[default]
    Uqff,
    /// GGUF: `--isq f16` or `--isq q8_0`, one standard `.gguf` file the engine loads.
    Gguf,
    /// MLX AFQ safetensors: `--isq afq2|afq4|afq8` (pure-Rust vision-preserving BF16 -> MLX export).
    Mlx,
}

/// Quantize model type selection (base models only, no adapter support)
#[derive(Subcommand, Clone)]
pub enum QuantizeModelType {
    /// Auto-detect model type (recommended)
    Auto {
        #[command(flatten)]
        model: QuantizeModelSourceOptions,

        #[command(flatten)]
        quantization: QuantizeQuantizationOptions,

        #[command(flatten)]
        device: QuantizeDeviceOptions,

        #[command(flatten)]
        output: QuantizeOutputOptions,

        #[command(flatten)]
        multimodal: QuantizeMultimodalOptions,
    },

    /// Text generation model with explicit architecture
    Text {
        #[command(flatten)]
        model: QuantizeModelSourceOptions,

        /// Model architecture (required for text models)
        #[arg(short = 'a', long, value_parser = parse_arch)]
        arch: Option<NormalLoaderType>,

        #[command(flatten)]
        quantization: QuantizeQuantizationOptions,

        #[command(flatten)]
        device: QuantizeDeviceOptions,

        #[command(flatten)]
        output: QuantizeOutputOptions,
    },

    /// Multimodal model
    Multimodal {
        #[command(flatten)]
        model: QuantizeModelSourceOptions,

        #[command(flatten)]
        quantization: QuantizeQuantizationOptions,

        #[command(flatten)]
        device: QuantizeDeviceOptions,

        #[command(flatten)]
        output: QuantizeOutputOptions,

        #[command(flatten)]
        multimodal: QuantizeMultimodalOptions,
    },

    /// Embedding model
    Embedding {
        #[command(flatten)]
        model: QuantizeModelSourceOptions,

        #[command(flatten)]
        quantization: QuantizeQuantizationOptions,

        #[command(flatten)]
        device: QuantizeDeviceOptions,

        #[command(flatten)]
        output: QuantizeOutputOptions,
    },

    /// Print a deterministic Zen 8 (`zen8-4gb` / `zen8-8gb`) disk + GPU VRAM budget plan without loading weights
    #[command(name = "zen8-plan")]
    Zen8Plan {
        /// Zen 8 consumer-GPU preset (`zen8-4gb` or `zen8-8gb`)
        #[arg(long, value_parser = parse_zen8_preset)]
        preset: Zen8QuantPreset,

        /// Routed MoE expert count for budget estimation (`256` standard or `512` expanded)
        #[arg(long, default_value_t = 256)]
        experts: u64,

        /// Emit machine-readable JSON instead of human-readable text
        #[arg(long)]
        json: bool,
    },
}

/// Model source options for quantization
#[derive(Args, Clone)]
pub struct QuantizeModelSourceOptions {
    /// Model ID to load (HuggingFace repo or local path)
    #[arg(short = 'm', long)]
    pub model_id: String,

    /// Path to local tokenizer.json file
    #[arg(short = 't', long)]
    pub tokenizer: Option<PathBuf>,

    /// Model data type
    #[arg(long, default_value = "auto", value_parser = parse_dtype)]
    pub dtype: ModelDType,
}

/// Quantization options for UQFF generation (ISQ-related only, no from_uqff)
#[derive(Args, Clone)]
pub struct QuantizeQuantizationOptions {
    /// In-situ quantization level(s). Multiple values can be comma-separated or specified
    /// via repeated --isq flags (e.g., "--isq q4k,q8_0" or "--isq q4k --isq q8_0").
    /// Optional when `--preset` (`zen8-4gb` / `zen8-8gb`) is supplied.
    #[arg(long = "isq", required_unless_present = "preset", value_delimiter = ',')]
    pub in_situ_quant: Vec<String>,

    /// Zen 8 consumer-GPU quantization policy preset (`zen8-4gb` or `zen8-8gb`):
    /// `TQ1_58` 5-trits/byte routed experts + `Q4_0`/`Q4_K` dense spine + zero-VRAM `token_embd`/`PLE`.
    #[arg(long = "preset", value_parser = parse_zen8_preset)]
    pub preset: Option<Zen8QuantPreset>,

    /// Routed MoE expert count used for `--preset` budget reporting (`256` or `512`).
    #[arg(long = "preset-experts", default_value_t = 256)]
    pub preset_experts: u64,

    /// ISQ organization strategy: default or moqe
    #[arg(long)]
    pub isq_organization: Option<IsqOrganization>,

    /// imatrix file for enhanced quantization
    #[arg(long)]
    pub imatrix: Option<PathBuf>,

    /// Calibration file for imatrix generation
    #[arg(long, conflicts_with = "imatrix")]
    pub calibration_file: Option<PathBuf>,

    /// Vision tower quantization policy (`keep-unquantized` default, or `quantize-vit-blocks-only`).
    /// Vision tensors are NEVER silently skipped or dropped.
    #[arg(long = "vision-policy", default_value = "keep-unquantized", value_parser = parse_vision_policy)]
    pub vision_policy: VisionTensorPolicy,
}

/// Device options for quantization
#[derive(Args, Clone)]
pub struct QuantizeDeviceOptions {
    /// Force CPU-only execution
    #[arg(long)]
    pub cpu: bool,

    /// Device layer mapping (format: ORD:NUM;... e.g., "0:10;1:20")
    #[arg(short = 'n', long, value_delimiter = ';')]
    pub device_layers: Option<Vec<String>>,

    /// Topology YAML file for device mapping
    #[arg(long)]
    pub topology: Option<PathBuf>,

    /// Custom HuggingFace cache directory
    #[arg(long)]
    pub hf_cache: Option<PathBuf>,

    /// Max sequence length for automatic device mapping
    #[arg(long, default_value_t = AutoDeviceMapParams::DEFAULT_MAX_SEQ_LEN)]
    pub max_seq_len: usize,

    /// Max batch size for automatic device mapping
    #[arg(long, default_value_t = AutoDeviceMapParams::DEFAULT_MAX_BATCH_SIZE)]
    pub max_batch_size: usize,
}

/// Output options for UQFF generation
#[derive(Args, Clone)]
pub struct QuantizeOutputOptions {
    /// Output format: `uqff` (default) or `gguf`.
    #[arg(long, value_enum, default_value_t = OutputFormat::Uqff)]
    pub format: OutputFormat,

    /// Output path: a `.uqff` file path (single ISQ) or a directory (auto-names files per ISQ type).
    /// Examples: `-o model/model-q4k.uqff` or `-o output/`
    #[arg(short = 'o', long = "output", required = true)]
    pub output_path: PathBuf,

    /// Skip README.md model card generation (generated by default in directory mode)
    #[arg(long)]
    pub no_readme: bool,

    /// Base model ID for the generated README (skips interactive prompt)
    #[arg(long)]
    pub uqff_base_model: Option<String>,

    /// HF repo ID for the generated README and upload hint (skips interactive prompt)
    #[arg(long)]
    pub uqff_repo_id: Option<String>,
}

/// Multimodal model options for quantization
#[derive(Args, Clone, Default)]
pub struct QuantizeMultimodalOptions {
    /// Maximum edge length for image resizing (aspect ratio preserved)
    #[arg(long)]
    pub max_edge: Option<u32>,

    /// Maximum number of images per request
    #[arg(long)]
    pub max_num_images: Option<usize>,

    /// Maximum image dimension for device mapping
    #[arg(long)]
    pub max_image_length: Option<usize>,
}

/// Default options for quantize command when no model type subcommand is specified.
/// These mirror the Auto variant's options and are used to construct QuantizeModelType::Auto.
#[derive(clap::Args, Clone)]
pub struct QuantizeDefaultOptions {
    /// HuggingFace model ID or local path to model directory
    #[arg(short = 'm', long)]
    pub model_id: Option<String>,

    /// Path to local tokenizer.json file
    #[arg(short = 't', long)]
    pub tokenizer: Option<PathBuf>,

    /// Model data type
    #[arg(long, default_value = "auto", value_parser = parse_dtype)]
    pub dtype: ModelDType,

    /// In-situ quantization level(s). Multiple values can be comma-separated or specified
    /// via repeated --isq flags (e.g., "--isq q4k,q8_0" or "--isq q4k --isq q8_0").
    #[arg(long = "isq", value_delimiter = ',')]
    pub in_situ_quant: Vec<String>,

    /// Zen 8 consumer-GPU quantization policy preset (`zen8-4gb` or `zen8-8gb`):
    /// `TQ1_58` 5-trits/byte routed experts + `Q4_0`/`Q4_K` dense spine + zero-VRAM `token_embd`/`PLE`.
    #[arg(long = "preset", value_parser = parse_zen8_preset)]
    pub preset: Option<Zen8QuantPreset>,

    /// Routed MoE expert count used for `--preset` budget reporting (`256` or `512`).
    #[arg(long = "preset-experts", default_value_t = 256)]
    pub preset_experts: u64,

    /// Print the deterministic `--preset` disk + GPU VRAM budget plan and exit without loading weights.
    #[arg(long = "plan-only")]
    pub plan_only: bool,

    /// Emit JSON when used with `--plan-only`.
    #[arg(long = "plan-json")]
    pub plan_json: bool,

    /// ISQ organization strategy: default or moqe
    #[arg(long)]
    pub isq_organization: Option<IsqOrganization>,

    /// imatrix file for enhanced quantization
    #[arg(long)]
    pub imatrix: Option<PathBuf>,

    /// Calibration file for imatrix generation
    #[arg(long, conflicts_with = "imatrix")]
    pub calibration_file: Option<PathBuf>,

    /// Vision tower quantization policy (`keep-unquantized` default, or `quantize-vit-blocks-only`).
    /// Vision tensors are NEVER silently skipped or dropped.
    #[arg(long = "vision-policy", default_value = "keep-unquantized", value_parser = parse_vision_policy)]
    pub vision_policy: VisionTensorPolicy,

    /// Force CPU-only execution
    #[arg(long)]
    pub cpu: bool,

    /// Device layer mapping (format: ORD:NUM;... e.g., "0:10;1:20")
    #[arg(short = 'n', long, value_delimiter = ';')]
    pub device_layers: Option<Vec<String>>,

    /// Topology YAML file for device mapping
    #[arg(long)]
    pub topology: Option<PathBuf>,

    /// Custom HuggingFace cache directory
    #[arg(long)]
    pub hf_cache: Option<PathBuf>,

    /// Max sequence length for automatic device mapping
    #[arg(long, default_value_t = AutoDeviceMapParams::DEFAULT_MAX_SEQ_LEN)]
    pub max_seq_len: usize,

    /// Max batch size for automatic device mapping
    #[arg(long, default_value_t = AutoDeviceMapParams::DEFAULT_MAX_BATCH_SIZE)]
    pub max_batch_size: usize,

    /// Output format: `uqff` (default) or `gguf`.
    #[arg(long, value_enum, default_value_t = OutputFormat::Uqff)]
    pub format: OutputFormat,

    /// Output path: a `.uqff` file path (single ISQ) or a directory (auto-names files per ISQ type).
    #[arg(short = 'o', long = "output")]
    pub output_path: Option<PathBuf>,

    /// Skip README.md model card generation (generated by default in directory mode)
    #[arg(long)]
    pub no_readme: bool,

    /// Base model ID for the generated README (skips interactive prompt)
    #[arg(long)]
    pub uqff_base_model: Option<String>,

    /// HF repo ID for the generated README and upload hint (skips interactive prompt)
    #[arg(long)]
    pub uqff_repo_id: Option<String>,

    /// Maximum edge length for image resizing (aspect ratio preserved)
    #[arg(long)]
    pub max_edge: Option<u32>,

    /// Maximum number of images per request
    #[arg(long)]
    pub max_num_images: Option<usize>,

    /// Maximum image dimension for device mapping
    #[arg(long)]
    pub max_image_length: Option<usize>,
}

impl QuantizeDefaultOptions {
    /// Convert default options into a QuantizeModelType::Auto (or Zen8Plan) variant.
    /// Returns an error if required fields are missing.
    pub fn into_quantize_model_type(self) -> anyhow::Result<QuantizeModelType> {
        if self.plan_only {
            let preset = self.preset.ok_or_else(|| {
                anyhow::anyhow!("--plan-only requires --preset <zen8-4gb|zen8-8gb>")
            })?;
            return Ok(QuantizeModelType::Zen8Plan {
                preset,
                experts: self.preset_experts,
                json: self.plan_json,
            });
        }

        let model_id = self
            .model_id
            .ok_or_else(|| anyhow::anyhow!("--model-id (-m) is required"))?;
        let mut in_situ_quant = self.in_situ_quant;
        if in_situ_quant.is_empty() {
            if let Some(preset) = self.preset {
                in_situ_quant.push(default_isq_for_preset(preset).to_string());
            } else {
                return Err(anyhow::anyhow!(
                    "--isq (or --preset <zen8-4gb|zen8-8gb>) is required"
                ));
            }
        }
        let output_path = self
            .output_path
            .ok_or_else(|| anyhow::anyhow!("--output (-o) is required"))?;

        Ok(QuantizeModelType::Auto {
            model: QuantizeModelSourceOptions {
                model_id,
                tokenizer: self.tokenizer,
                dtype: self.dtype,
            },
            quantization: QuantizeQuantizationOptions {
                in_situ_quant,
                preset: self.preset,
                preset_experts: self.preset_experts,
                isq_organization: self.isq_organization,
                imatrix: self.imatrix,
                calibration_file: self.calibration_file,
                vision_policy: self.vision_policy,
            },
            device: QuantizeDeviceOptions {
                cpu: self.cpu,
                device_layers: self.device_layers,
                topology: self.topology,
                hf_cache: self.hf_cache,
                max_seq_len: self.max_seq_len,
                max_batch_size: self.max_batch_size,
            },
            output: QuantizeOutputOptions {
                format: self.format,
                output_path,
                no_readme: self.no_readme,
                uqff_base_model: self.uqff_base_model,
                uqff_repo_id: self.uqff_repo_id,
            },
            multimodal: QuantizeMultimodalOptions {
                max_edge: self.max_edge,
                max_num_images: self.max_num_images,
                max_image_length: self.max_image_length,
            },
        })
    }
}

/// Default dense-spine ISQ tag paired with a Zen 8 preset when `--isq` is not explicitly given.
pub fn default_isq_for_preset(preset: Zen8QuantPreset) -> &'static str {
    match preset {
        Zen8QuantPreset::Zen8_4Gb => "q4_0",
        Zen8QuantPreset::Zen8_8Gb => "q4k",
    }
}

/// Get the effective QuantizeModelType, using default options if no subcommand was provided.
/// Returns an error if no subcommand is provided and required fields are missing.
pub fn resolve_quantize_model_type(
    model_type: Option<QuantizeModelType>,
    default_options: QuantizeDefaultOptions,
) -> anyhow::Result<QuantizeModelType> {
    let model_type = match model_type {
        Some(mt) => mt,
        None => default_options.into_quantize_model_type()?,
    };
    if let QuantizeModelType::Auto { model, .. }
    | QuantizeModelType::Text { model, .. }
    | QuantizeModelType::Multimodal { model, .. }
    | QuantizeModelType::Embedding { model, .. } = &model_type
    {
        super::refuse_zen(&model.model_id, "quantize")?;
    }
    Ok(model_type)
}

fn parse_arch(s: &str) -> Result<NormalLoaderType, String> {
    s.parse()
}

fn parse_dtype(s: &str) -> Result<ModelDType, String> {
    s.parse()
}

fn parse_zen8_preset(s: &str) -> Result<Zen8QuantPreset, String> {
    s.parse()
}

fn parse_vision_policy(s: &str) -> Result<VisionTensorPolicy, String> {
    s.parse()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_defaults() -> QuantizeDefaultOptions {
        QuantizeDefaultOptions {
            model_id: None,
            tokenizer: None,
            dtype: ModelDType::Auto,
            in_situ_quant: Vec::new(),
            preset: None,
            preset_experts: 256,
            plan_only: false,
            plan_json: false,
            isq_organization: None,
            imatrix: None,
            calibration_file: None,
            vision_policy: VisionTensorPolicy::KeepUnquantized,
            cpu: false,
            device_layers: None,
            topology: None,
            hf_cache: None,
            max_seq_len: AutoDeviceMapParams::DEFAULT_MAX_SEQ_LEN,
            max_batch_size: AutoDeviceMapParams::DEFAULT_MAX_BATCH_SIZE,
            format: OutputFormat::Uqff,
            output_path: None,
            no_readme: false,
            uqff_base_model: None,
            uqff_repo_id: None,
            max_edge: None,
            max_num_images: None,
            max_image_length: None,
        }
    }

    #[test]
    fn plan_only_preset_resolves_without_model_or_output() {
        let mut opts = empty_defaults();
        opts.preset = Some(Zen8QuantPreset::Zen8_4Gb);
        opts.preset_experts = 512;
        opts.plan_only = true;
        opts.plan_json = true;

        let resolved = resolve_quantize_model_type(None, opts).unwrap();
        assert!(matches!(
            resolved,
            QuantizeModelType::Zen8Plan {
                preset: Zen8QuantPreset::Zen8_4Gb,
                experts: 512,
                json: true
            }
        ));
    }

    #[test]
    fn preset_auto_populates_dense_spine_isq_when_omitted() {
        let mut opts = empty_defaults();
        opts.model_id = Some("/tmp/zen8-bf16".to_string());
        opts.output_path = Some(PathBuf::from("/tmp/out"));
        opts.preset = Some(Zen8QuantPreset::Zen8_4Gb);

        let resolved = resolve_quantize_model_type(None, opts).unwrap();
        match resolved {
            QuantizeModelType::Auto { quantization, .. } => {
                assert_eq!(quantization.in_situ_quant, vec!["q4_0".to_string()]);
                assert_eq!(quantization.preset, Some(Zen8QuantPreset::Zen8_4Gb));
            }
            _ => panic!("expected Auto variant"),
        }

        let mut opts8 = empty_defaults();
        opts8.model_id = Some("/tmp/zen8-bf16".to_string());
        opts8.output_path = Some(PathBuf::from("/tmp/out"));
        opts8.preset = Some(Zen8QuantPreset::Zen8_8Gb);
        let resolved8 = resolve_quantize_model_type(None, opts8).unwrap();
        match resolved8 {
            QuantizeModelType::Auto { quantization, .. } => {
                assert_eq!(quantization.in_situ_quant, vec!["q4k".to_string()]);
                assert_eq!(quantization.preset, Some(Zen8QuantPreset::Zen8_8Gb));
            }
            _ => panic!("expected Auto variant"),
        }
    }

    #[test]
    fn mlx_format_and_vision_policy_roundtrip() {
        let mut opts = empty_defaults();
        opts.model_id = Some("/tmp/qwen4-bf16".to_string());
        opts.output_path = Some(PathBuf::from("/tmp/qwen4-mlx-4bit"));
        opts.in_situ_quant = vec!["afq4".to_string()];
        opts.format = OutputFormat::Mlx;
        opts.vision_policy = "quantize-vit-blocks-only".parse().unwrap();

        let resolved = resolve_quantize_model_type(None, opts).unwrap();
        match resolved {
            QuantizeModelType::Auto {
                quantization,
                output,
                ..
            } => {
                assert_eq!(output.format, OutputFormat::Mlx);
                assert_eq!(
                    quantization.vision_policy,
                    VisionTensorPolicy::QuantizeVitBlocksOnly
                );
            }
            _ => panic!("expected Auto variant"),
        }
        assert_eq!(
            "keep-unquantized".parse::<VisionTensorPolicy>().unwrap(),
            VisionTensorPolicy::KeepUnquantized
        );
    }
}
