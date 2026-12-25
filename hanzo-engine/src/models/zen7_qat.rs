//! Pure-Rust Zen 7 end-to-end Logit-KL + CE QAT recovery CLI library (`zen7-qat`).
//!
//! Four subcommands:
//! 1. `capture-teacher`: runs a high-precision canonical Zen 7 teacher (16-bit BF16 on DGX or 8-bit
//!    MLX on Apple Silicon) over a zero-leak recovery prompt corpus, optionally generates clean
//!    completions via KV-cached greedy/temperature decoding, and caches exact full-sequence top-K
//!    teacher log-probability distributions (`[M, K]`) for every learned assistant token position.
//! 2. `recover`: loads any quantized Zen 7 student (Ternary->2-Bit MLX, 4-level 2-Bit MLX, 4-Bit
//!    MLX, NVFP4, BF16, or GGUF `PTQ1_0`/`PQ2_0` + optional `--ple-gguf`) inside
//!    [`crate::models::zen7_lora::Training`], optimizes dense AND optional routed-expert LoRA
//!    factors directly through the real quantized forward+backward pass (`DenseBwd` + `GatherBwd`
//!    with activation checkpointing and memory-optimal per-active-expert STE ternary quantization
//!    `--routed-ste none|ternary|afq2`, ZERO full 256-expert F32 copy in VRAM) minimizing
//!    `ce_weight * L_CE + kl_beta * L_KL` with cosine LR, fused AdamW, and relative Frobenius
//!    trust-region clamping (`--max-rel-frob`). Exports BOTH `adapters.safetensors` +
//!    `adapter_config.json` (for `zen7-qat fuse-ternary-mlx` / `merge-gguf`) AND
//!    `delta_f32.safetensors` (dense deltas for `hanzo-packager fuse-delta` / `fuse-ternary-mlx`).
//! 3. `merge-gguf`: merges a trained adapter into a GGUF file (via `hanzo_train::merge::merge`) or
//!    into BF16/NVFP4 safetensors shards (via `zen7_merge::merge_out`).
//! 4. `fuse-ternary-mlx` (alias `repack-ternary-mlx`): fuses dense FP32 deltas + routed expert
//!    LoRA factors into a canonical MLX/BF16 checkpoint, re-quantizing updated routed experts into
//!    100% exact ternary AFQ-2 (`scales = +d`, `biases = -d`, `q in {0, 1, 2}`, strictly `0` `q==3`
//!    codes, `0` NaN/Inf) via the globally optimal 1-D L2 solver (`S_k^2 / k`), writing 64B-aligned
//!    atomic safetensors shards + `model.safetensors.index.json`.

#![deny(warnings)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use hanzo_ml::{DType, Device, Tensor, Var, D};
use hanzo_nn::optim::{adamw, ParamsAdamW, Update};
use hanzo_quant::{
    afq_dequantize_op, afq_quantize_op, AfqBits, AfqGroupSize, QuantizedConfig, ShardedSafeTensors,
};
use rayon::prelude::*;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokenizers::Tokenizer;

use crate::device_map::DummyDeviceMapper;
use crate::gguf::Content;
use crate::models::quantized_zen7::ModelWeights;
use crate::models::zen7_config::Config as Zen7Config;
use crate::models::zen7_lora::{
    merged_delta, solve_optimal_ternary_group, Adapter, CompressedDeltaExportOptions, LoraSpec,
    RoutedSteMode, Training,
};
use crate::models::zen7_merge::{merge_out, Experts};
use crate::models::zen7_train::{sft_loss, Example, Schedule};
use crate::paged_attention::AttentionImplementation;
use crate::utils::model_config::FromGGUF;

pub const TEACHER_CACHE_SCHEMA: &str = "zen7-qat-teacher-cache/v1";
pub const QAT_RECEIPT_SCHEMA: &str = "zen7-qat-recovery-receipt/v1";
pub const FUSE_TERNARY_RECEIPT_SCHEMA: &str = "zen7-qat-fuse-ternary-mlx/v1";
pub const CANONICAL_ORGANIZATION: &str = "Hanzo AI, Inc. · San Francisco, CA";
pub const CANONICAL_URL: &str = "https://hanzo.ai";

/// Fail-closed privacy guard: reject street addresses, suite numbers, postal/ZIP codes,
/// or forbidden executive titles using pattern matching (zero literal addresses/ZIPs in source).
pub fn validate_privacy_text(text: &str) -> Result<()> {
    static PATTERNS: OnceLock<Vec<(&'static str, Regex)>> = OnceLock::new();
    let rules = PATTERNS.get_or_init(|| {
        vec![
            (
                "street address",
                Regex::new(
                    r"(?i)\b\d{1,5}\s+[a-z0-9.\s]{2,40}\b(?:ave(?:nue)?|street|blvd|boulevard|road|drive|lane|building|bldg|pkwy|parkway|plaza)\b",
                )
                .expect("valid street address regex"),
            ),
            (
                "suite/unit number",
                Regex::new(r"(?i)\b(?:suite|ste\.?)\s*#?\s*\d+[a-z]?\b")
                    .expect("valid suite regex"),
            ),
            (
                "postal/ZIP code",
                Regex::new(
                    r#"(?i)(?:\b(?:ca|california|san\s+francisco|sf|zip(?:\s*code)?|postal(?:\s*code)?)\b[^.\n"]{0,24}\b\d{5}(?:-\d{4})?\b|\b\d{5}-\d{4}\b)"#,
                )
                .expect("valid postal regex"),
            ),
            (
                "forbidden executive title",
                Regex::new(r"(?i)\bco[-_\s]?ceo\b").expect("valid executive title regex"),
            ),
        ]
    });
    for (label, re) in rules {
        if re.is_match(text) {
            bail!("FAIL-CLOSED privacy guard triggered: {label} detected");
        }
    }
    Ok(())
}

#[derive(Parser, Debug)]
#[command(
    name = "zen7-qat",
    about = "100% Pure-Rust Zen 7 Logit-KL + CE QAT Recovery CLI (MLX, NVFP4, BF16, GGUF)"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Subcommand, Debug)]
pub enum Commands {
    /// Capture teacher completions and exact full-sequence top-K teacher log-prob distributions.
    CaptureTeacher(CaptureTeacherArgs),
    /// Train pure-Rust Logit-KL + CE QAT recovery directly through a quantized Zen 7 student.
    Recover(RecoverArgs),
    /// Merge a trained adapter into a GGUF file or BF16/NVFP4 safetensors checkpoint.
    MergeGguf(MergeGgufArgs),
    /// Fuse dense deltas + routed expert LoRA into an exact ternary AFQ-2 MLX checkpoint (`0 q==3`).
    #[command(visible_alias = "repack-ternary-mlx")]
    FuseTernaryMlx(FuseTernaryMlxArgs),
}

#[derive(Parser, Debug, Clone)]
pub struct CaptureTeacherArgs {
    /// Path to canonical high-precision Zen 7 teacher (safetensors dir or .gguf file).
    #[arg(long)]
    pub model: PathBuf,
    /// Optional sibling PLE GGUF when --model is a split GGUF checkpoint.
    #[arg(long)]
    pub ple_gguf: Option<PathBuf>,
    /// Input JSONL file with `{prompt, completion?, system?, category?, id?}` lines.
    #[arg(long)]
    pub prompts: PathBuf,
    /// Output teacher cache directory (`manifest.json` + `teacher_logits.safetensors`).
    #[arg(long)]
    pub out_dir: PathBuf,
    /// Optional explicit tokenizer.json path (defaults to `<model>/tokenizer.json`).
    #[arg(long)]
    pub tokenizer: Option<PathBuf>,
    /// Maximum tokens to generate when a prompt item has no pre-supplied completion.
    #[arg(long, default_value_t = 192)]
    pub max_tokens: usize,
    /// Sampling temperature for generation (`0.0` = deterministic greedy argmax).
    #[arg(long, default_value_t = 0.0)]
    pub temperature: f64,
    /// Number of top teacher vocabulary entries saved per learned token position.
    #[arg(long, default_value_t = 64)]
    pub top_k: usize,
    /// Maximum total sequence length (`prompt + completion`) kept per example.
    #[arg(long, default_value_t = 768)]
    pub max_seq_len: usize,
    /// Force regenerating completions from the teacher even when `completion` is already present.
    #[arg(long, default_value_t = false)]
    pub force_generate: bool,
    /// Compute device (`auto`, `metal`, `cuda`, `cpu`).
    #[arg(long, default_value = "auto")]
    pub device: String,
    /// Compute dtype (`auto`, `bf16`, `f16`, `f32`).
    #[arg(long, default_value = "auto")]
    pub dtype: String,
}

#[derive(Parser, Debug, Clone)]
pub struct RecoverArgs {
    /// Path to quantized Zen 7 student checkpoint (MLX/NVFP4/BF16 dir or .gguf file).
    #[arg(long)]
    pub student: PathBuf,
    /// Optional sibling PLE GGUF when --student is a split GGUF checkpoint.
    #[arg(long)]
    pub ple_gguf: Option<PathBuf>,
    /// Teacher cache directory produced by `zen7-qat capture-teacher`.
    #[arg(long)]
    pub teacher_cache: PathBuf,
    /// Output directory for `adapters.safetensors`, `adapter_config.json`, and `qat_receipt.json`.
    #[arg(long)]
    pub out_dir: PathBuf,
    /// Layer range to adapt (e.g. `0..=39` or `16..=39`).
    #[arg(long, default_value = "0..=39")]
    pub layers: String,
    /// LoRA rank.
    #[arg(long, default_value_t = 16)]
    pub rank: usize,
    /// LoRA alpha (effective scale = `alpha / rank`).
    #[arg(long, default_value_t = 32.0)]
    pub alpha: f64,
    /// Number of optimizer steps.
    #[arg(long, default_value_t = 200)]
    pub steps: usize,
    /// Examples accumulated per optimizer step.
    #[arg(long, default_value_t = 2)]
    pub batch_size: usize,
    /// Peak learning rate (cosine decay to 10% floor after linear warmup).
    #[arg(long, default_value_t = 2e-4)]
    pub lr: f64,
    /// Linear warmup steps.
    #[arg(long, default_value_t = 10)]
    pub warmup_steps: usize,
    /// Weight on full-sequence top-K teacher logit-KL divergence.
    #[arg(long, default_value_t = 2.0)]
    pub kl_beta: f64,
    /// Temperature `T` for teacher/student KL softmax (`T^2 * KL(p_T || q_T)`).
    #[arg(long, default_value_t = 1.5)]
    pub kl_temp: f64,
    /// Weight on teacher completion cross-entropy (`sft_loss`).
    #[arg(long, default_value_t = 1.0)]
    pub ce_weight: f64,
    /// AdamW weight decay.
    #[arg(long, default_value_t = 0.01)]
    pub weight_decay: f64,
    /// Global gradient norm clipping threshold.
    #[arg(long, default_value_t = 1.0)]
    pub clip: f64,
    /// Relative Frobenius trust-region cap `||scale * B @ A||_F <= max_rel_frob * ||W_base||_F`.
    /// Set to `0.0` to disable trust-region projection.
    #[arg(long, default_value_t = 0.05)]
    pub max_rel_frob: f64,
    /// Adapt full-attention projections (`self_attn.{q,k,v,o}_proj`).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub attention: bool,
    /// Adapt dense shared-expert projections (`mlp.shared_expert.{gate,up,down}_proj`).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub shared: bool,
    /// Adapt GDN linear-attention output projections (`linear_attn.out_proj`).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub linear_attn_out: bool,
    /// Adapt MoE router projections (`mlp.gate`, keeping routed experts frozen).
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub moe_gate: bool,
    /// Adapt routed MoE experts (`mlp.switch_mlp.*`). Combine with `--routed-ste ternary|afq2`
    /// and `--routed-layers 16..=39 --routed-rank 8` for memory-optimal STE ternary QAT, then
    /// export with `zen7-qat fuse-ternary-mlx`.
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub routed: bool,
    /// STE ternary quantization mode for routed MoE experts (`none`, `ternary`, `afq2`).
    /// `ternary` uses PTQ1_0 group size 128; `afq2` uses Apple MLX AFQ-2 group size 64.
    #[arg(long, default_value = "none")]
    pub routed_ste: String,
    /// Optional explicit group size override for `--routed-ste` (`0` = mode default: 64 for `afq2`, 128 for `ternary`).
    #[arg(long, default_value_t = 0)]
    pub routed_ste_group_size: usize,
    /// Optional separate layer range for routed MoE experts (e.g. `16..=39` or `24..=35`).
    /// Defaults to `--layers` when omitted.
    #[arg(long)]
    pub routed_layers: Option<String>,
    /// Optional separate LoRA rank for routed MoE experts (e.g. `8`). Defaults to `--rank`.
    #[arg(long)]
    pub routed_rank: Option<usize>,
    /// Optional separate LoRA alpha for routed MoE experts. Defaults to preserving `alpha / rank` scale.
    #[arg(long)]
    pub routed_alpha: Option<f64>,
    /// Enable layer-by-layer activation checkpointing during backward pass.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub checkpoint: bool,
    /// Optional explicit output path for `delta_f32.safetensors` (for `hanzo-packager fuse-delta`).
    /// Defaults to `<out_dir>/delta_f32.safetensors`.
    #[arg(long)]
    pub export_delta: Option<PathBuf>,
    /// Optional output path for a zero-materialization `CompressedDeltaBundle` `.safetensors`.
    #[arg(long)]
    pub export_compressed_delta: Option<PathBuf>,
    /// Optional key prefix for exported `delta_f32.safetensors` (`auto`, `model.`, `model.language_model.`).
    #[arg(long, default_value = "auto")]
    pub delta_prefix: String,
    /// Deterministic shuffle seed.
    #[arg(long, default_value_t = 20261224)]
    pub seed: u64,
    /// Compute device (`auto`, `metal`, `cuda`, `cpu`).
    #[arg(long, default_value = "auto")]
    pub device: String,
    /// Compute dtype (`auto`, `bf16`, `f16`, `f32`).
    #[arg(long, default_value = "auto")]
    pub dtype: String,
}

#[derive(Parser, Debug, Clone)]
pub struct MergeGgufArgs {
    /// Input GGUF file (when merging into a GGUF checkpoint via `hanzo_train::merge::merge`).
    #[arg(long)]
    pub gguf: Option<PathBuf>,
    /// Base BF16/safetensors checkpoint directory.
    #[arg(long)]
    pub base: PathBuf,
    /// Trained adapter directory containing `adapters.safetensors` + `adapter_config.json`.
    #[arg(long)]
    pub adapter: PathBuf,
    /// Output `.gguf` file path (for GGUF merge) or output checkpoint directory (for `zen7_merge::merge_out`).
    #[arg(long)]
    pub out: PathBuf,
    /// Expert format when merging into safetensors (`bf16` or `nvfp4`).
    #[arg(long, default_value = "bf16")]
    pub experts: String,
    /// Allow binding previously unbound tensors during GGUF merge.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub bind: bool,
}

#[derive(Parser, Debug, Clone)]
pub struct FuseTernaryMlxArgs {
    /// Base canonical checkpoint directory (e.g. `Zen7-35B-A3B-v2g-mlx-8bit` or `zen7-mini-35b-a3b-mlx-2bit`).
    #[arg(long)]
    pub base: PathBuf,
    /// Output directory for fused 64B-aligned exact-ternary MLX checkpoint.
    #[arg(long)]
    pub out: PathBuf,
    /// Optional exported dense FP32 delta safetensors (`delta_f32.safetensors`).
    #[arg(long)]
    pub delta: Option<PathBuf>,
    /// Optional trained adapter directory (`adapters.safetensors` + `adapter_config.json`)
    /// or direct path to `adapters.safetensors`.
    #[arg(long)]
    pub adapter: Option<PathBuf>,
    /// AFQ-2 group size for exact ternary packing (`64` for Apple MLX AFQ-2; supports `32`, `64`, `128`).
    #[arg(long, default_value_t = 64)]
    pub group_size: usize,
    /// Optional explicit LoRA scale override for routed modules (defaults to `adapter_config.json`).
    #[arg(long)]
    pub routed_scale: Option<f64>,
    /// Optional explicit LoRA scale override for dense modules when fusing directly from `--adapter`
    /// without `--delta`.
    #[arg(long)]
    pub dense_scale: Option<f64>,
    /// Re-quantize even untouched AFQ-2 routed `switch_mlp` tensors (non-AFQ-2 bases like 8-bit/BF16
    /// always pack all routed `switch_mlp` tensors into exact ternary AFQ-2).
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub repack_all_routed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FuseTernaryMlxReport {
    pub schema_version: String,
    pub organization: String,
    pub url: String,
    pub group_size: usize,
    pub shards_written: usize,
    pub dense_fused: usize,
    pub routed_fused: usize,
    pub routed_repacked: usize,
    pub routed_verified_copied: usize,
    pub experts_updated: usize,
    pub q3_count: usize,
    pub trit_flips: u64,
    pub total_trits_checked: u64,
    pub max_err_vs_ternary: f64,
    pub non_finite_count: usize,
    pub header_64b_aligned_shards: usize,
    pub elapsed_secs: f64,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptItem {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub category: Option<String>,
    #[serde(default)]
    pub system: Option<String>,
    pub prompt: String,
    #[serde(default)]
    pub completion: Option<String>,
    /// Whether to apply teacher logit-KL on this example (`false` for curated canonical
    /// identity/privacy completions when teacher predates updated alignment rules).
    #[serde(default = "default_true")]
    pub use_kl: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedExampleMeta {
    pub index: usize,
    pub id: String,
    pub category: String,
    pub prompt: String,
    pub completion: String,
    pub ids: Vec<u32>,
    pub prompt_len: usize,
    pub learned_len: usize,
    pub top_k: usize,
    pub topk_ids_key: String,
    pub topk_log_probs_key: String,
    #[serde(default = "default_true")]
    pub use_kl: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TeacherCacheManifest {
    pub schema_version: String,
    pub organization: String,
    pub url: String,
    pub top_k: usize,
    pub num_examples: usize,
    pub total_learned_tokens: usize,
    pub examples: Vec<CachedExampleMeta>,
}

#[derive(Debug, Clone)]
pub struct LoadedTeacherExample {
    pub meta: CachedExampleMeta,
    pub example: Example,
    pub target_positions: Vec<u32>,
    pub target_ids: Vec<u32>,
    /// `[M, K]` U32 top-K vocab indices.
    pub topk_ids: Vec<u32>,
    /// `[M, K]` F32 raw teacher log-probabilities (`log_softmax(teacher_logits)`).
    pub topk_log_probs: Vec<f32>,
    pub top_k: usize,
}

/// Format a user prompt with Zen 7 / Qwen4 canonical `enable_thinking=false` chat template.
pub fn format_zen7_chat_prompt(system: Option<&str>, user_prompt: &str) -> String {
    let mut out = String::from("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n");
    if let Some(sys) = system.map(str::trim).filter(|s| !s.is_empty()) {
        out.push_str("<|im_start|>system\n");
        out.push_str(sys);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>user\n");
    out.push_str(user_prompt);
    out.push_str("<|im_end|>\n<|im_start|>assistant\n<think></think>");
    out
}

/// Parse an inclusive layer range string such as `"0..=39"`, `"16..39"`, or `"24"`.
pub fn parse_layer_range(spec: &str) -> Result<RangeInclusive<usize>> {
    let s = spec.trim();
    if let Some((a, b)) = s.split_once("..=") {
        let start: usize = a.trim().parse().context("invalid range start")?;
        let end: usize = b.trim().parse().context("invalid range end")?;
        if start > end {
            bail!("layer range start ({start}) > end ({end})");
        }
        return Ok(start..=end);
    }
    if let Some((a, b)) = s.split_once("..") {
        let start: usize = a.trim().parse().context("invalid range start")?;
        let end_excl: usize = b.trim().parse().context("invalid range end")?;
        if end_excl == 0 || start >= end_excl {
            bail!("empty exclusive layer range '{spec}'");
        }
        return Ok(start..=(end_excl - 1));
    }
    let single: usize = s
        .parse()
        .with_context(|| format!("invalid layer range '{spec}' (expected start..=end)"))?;
    Ok(single..=single)
}

pub fn select_device(spec: &str) -> Result<Device> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "cpu" => Ok(Device::Cpu),
        "metal" => {
            #[cfg(feature = "metal")]
            {
                Device::new_metal(0).context("failed to initialize Metal device 0")
            }
            #[cfg(not(feature = "metal"))]
            {
                bail!("binary was not compiled with --features metal")
            }
        }
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                Device::new_cuda(0).context("failed to initialize CUDA device 0")
            }
            #[cfg(not(feature = "cuda"))]
            {
                bail!("binary was not compiled with --features cuda")
            }
        }
        "auto" => {
            #[cfg(feature = "metal")]
            {
                if let Ok(dev) = Device::new_metal(0) {
                    return Ok(dev);
                }
            }
            #[cfg(feature = "cuda")]
            {
                if let Ok(dev) = Device::new_cuda(0) {
                    return Ok(dev);
                }
            }
            Ok(Device::Cpu)
        }
        other => bail!("unsupported --device '{other}' (expected auto|metal|cuda|cpu)"),
    }
}

pub fn select_dtype(spec: &str, device: &Device) -> Result<DType> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "auto" => {
            if device.is_cpu() {
                Ok(DType::F32)
            } else {
                Ok(DType::BF16)
            }
        }
        "bf16" => Ok(DType::BF16),
        "f16" => Ok(DType::F16),
        "f32" => Ok(DType::F32),
        other => bail!("unsupported --dtype '{other}' (expected auto|bf16|f16|f32)"),
    }
}

/// Discover root model weight safetensors shards for a Zen 7 checkpoint directory.
pub fn discover_safetensors_shards(dir: &Path) -> Result<Vec<PathBuf>> {
    let idx_path = dir.join("model.safetensors.index.json");
    if idx_path.is_file() {
        let raw = fs::read_to_string(&idx_path)
            .with_context(|| format!("read {}", idx_path.display()))?;
        let val: serde_json::Value = serde_json::from_str(&raw)?;
        if let Some(wm) = val.get("weight_map").and_then(|v| v.as_object()) {
            let unique: BTreeSet<String> = wm
                .values()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect();
            let paths: Vec<PathBuf> = unique.into_iter().map(|s| dir.join(s)).collect();
            if !paths.is_empty() {
                return Ok(paths);
            }
        }
    }

    let single = dir.join("model.safetensors");
    if single.is_file() {
        return Ok(vec![single]);
    }

    let mut shards = Vec::new();
    for entry in fs::read_dir(dir).with_context(|| format!("read_dir {}", dir.display()))? {
        let path = entry?.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if !name.ends_with(".safetensors") {
            continue;
        }
        if name == "zen7_loop_weights.safetensors"
            || name == "adapters.safetensors"
            || name.starts_with("delta_")
            || name.contains("teacher_logits")
        {
            continue;
        }
        shards.push(path);
    }
    shards.sort();
    if shards.is_empty() {
        bail!("no model *.safetensors shards found in {}", dir.display());
    }
    Ok(shards)
}

/// Detect the weight key prefix in a safetensors checkpoint (`model.` vs `model.language_model.`).
pub fn detect_checkpoint_prefix(dir: &Path) -> String {
    let idx_path = dir.join("model.safetensors.index.json");
    if let Ok(raw) = fs::read_to_string(&idx_path) {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
            if let Some(wm) = val.get("weight_map").and_then(|v| v.as_object()) {
                for key in wm.keys() {
                    if key.starts_with("model.language_model.layers.") {
                        return "model.language_model.".to_string();
                    }
                    if key.starts_with("language_model.model.layers.") {
                        return "language_model.model.".to_string();
                    }
                    if key.starts_with("model.layers.") {
                        return "model.".to_string();
                    }
                }
            }
        }
    }
    "model.".to_string()
}

/// Load a Zen 7 `ModelWeights` from either a safetensors directory or a GGUF file (with optional PLE GGUF).
pub fn load_zen7_model(
    model_path: &Path,
    ple_gguf: Option<&Path>,
    device: &Device,
    dtype: DType,
) -> Result<(ModelWeights, usize, Vec<u32>)> {
    if model_path.is_file()
        && model_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        let mut files = vec![File::open(model_path)
            .with_context(|| format!("open GGUF {}", model_path.display()))?];
        if let Some(ple) = ple_gguf {
            files.push(
                File::open(ple).with_context(|| format!("open PLE GGUF {}", ple.display()))?,
            );
        }
        let mut refs: Vec<&mut File> = files.iter_mut().collect();
        let ct = Content::from_readers(&mut refs)?;
        let num_experts = ct
            .get_metadata()
            .get("zen7.expert_count")
            .and_then(|v| v.to_u32().ok())
            .map(|v| v as usize)
            .unwrap_or(256);
        let eos_id = ct
            .get_metadata()
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.to_u32().ok())
            .unwrap_or(248044);
        let model = ModelWeights::from_gguf(
            ct,
            device,
            Box::new(DummyDeviceMapper {
                nm_device: device.clone(),
            }),
            AttentionImplementation::Eager,
            dtype,
        )?;
        model.reset_single_slot_cache()?;
        return Ok((model, num_experts, vec![eos_id]));
    }

    let cfg_path = model_path.join("config.json");
    let cfg_raw =
        fs::read_to_string(&cfg_path).with_context(|| format!("read {}", cfg_path.display()))?;
    let cfg_val: serde_json::Value = serde_json::from_str(&cfg_raw)?;
    let cfg: Zen7Config = serde_json::from_str(&cfg_raw)
        .with_context(|| format!("parse Zen7Config from {}", cfg_path.display()))?;
    let num_experts = cfg.text().num_experts;
    let mut eos_ids = BTreeSet::new();
    eos_ids.insert(cfg.text().eos_token_id);
    if let Some(top_eos) = cfg_val.get("eos_token_id") {
        if let Some(id) = top_eos.as_u64() {
            eos_ids.insert(id as u32);
        } else if let Some(arr) = top_eos.as_array() {
            for item in arr {
                if let Some(id) = item.as_u64() {
                    eos_ids.insert(id as u32);
                }
            }
        }
    }

    let shards = discover_safetensors_shards(model_path)?;
    let vb = unsafe {
        ShardedSafeTensors::sharded(&shards, dtype, device, None, Arc::new(|_| true))?
    };
    let model = ModelWeights::new(
        &cfg,
        vb,
        &shards,
        Box::new(DummyDeviceMapper {
            nm_device: device.clone(),
        }),
        AttentionImplementation::Eager,
        dtype,
    )?;
    model.reset_single_slot_cache()?;
    Ok((model, num_experts, eos_ids.into_iter().collect()))
}

/// Extract exact top-K `(token_id, log_prob)` pairs sorted descending from a 1-D log-prob slice.
pub fn extract_top_k_from_log_probs(log_probs: &[f32], k: usize) -> (Vec<u32>, Vec<f32>) {
    let vocab = log_probs.len();
    let keep = k.min(vocab).max(1);
    let mut pairs: Vec<(u32, f32)> = log_probs
        .iter()
        .enumerate()
        .map(|(i, &lp)| (i as u32, if lp.is_finite() { lp } else { -1e9f32 }))
        .collect();
    if keep < vocab {
        pairs.select_nth_unstable_by(keep - 1, |a, b| b.1.total_cmp(&a.1));
        pairs.truncate(keep);
    }
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let ids = pairs.iter().map(|p| p.0).collect();
    let lps = pairs.iter().map(|p| p.1).collect();
    (ids, lps)
}

/// Greedy (temperature == 0) autoregressive completion from a loaded Zen 7 `ModelWeights`.
pub fn generate_greedy_completion(
    model: &ModelWeights,
    prompt_ids: &[u32],
    eos_ids: &[u32],
    max_tokens: usize,
    device: &Device,
) -> Result<Vec<u32>> {
    if prompt_ids.is_empty() || max_tokens == 0 {
        return Ok(Vec::new());
    }
    model.reset_single_slot_cache()?;
    let prompt_len = prompt_ids.len();
    let prompt_t = Tensor::new(prompt_ids, device)?.unsqueeze(0)?;
    let mut logits = model.forward(
        &prompt_t,
        &[Vec::new()],
        &[0],
        vec![(prompt_len - 1, 1)],
        None,
    )?;

    let mut all_ids = prompt_ids.to_vec();
    let mut generated = Vec::with_capacity(max_tokens);

    for step in 0..max_tokens {
        let last = logits
            .flatten_all()?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .to_vec1::<f32>()?;
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &v) in last.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_id = idx as u32;
            }
        }
        if eos_ids.contains(&best_id) {
            break;
        }
        generated.push(best_id);
        let prior_start = all_ids.len().saturating_sub(2);
        let prior = all_ids[prior_start..].to_vec();
        all_ids.push(best_id);

        if step + 1 >= max_tokens {
            break;
        }
        let tok_t = Tensor::new(&[best_id], device)?.unsqueeze(0)?;
        logits = model.forward(
            &tok_t,
            &[prior],
            &[prompt_len + step],
            vec![(0, 1)],
            None,
        )?;
    }

    Ok(generated)
}

/// Compute combined pure-Rust `ce_weight * L_CE + kl_beta * L_KL` from `logits` (`[1, seq, vocab]`)
/// for one cached teacher example. Returns `(total_loss, ce_scalar, kl_scalar)`.
pub fn qat_example_loss(
    logits: &Tensor,
    ex: &LoadedTeacherExample,
    ce_weight: f64,
    kl_beta: f64,
    kl_temp: f64,
) -> hanzo_ml::Result<(Tensor, f64, f64)> {
    let dev = logits.device();
    let m = ex.target_positions.len();
    if m == 0 {
        hanzo_ml::bail!("LoadedTeacherExample has zero learned tokens");
    }

    let pos_t = Tensor::new(ex.target_positions.as_slice(), dev)?;
    let picked = logits
        .squeeze(0)?
        .to_dtype(DType::F32)?
        .index_select(&pos_t, 0)?; // [M, vocab]

    let mut total: Option<Tensor> = None;
    let mut ce_val = 0.0f64;
    let mut kl_val = 0.0f64;

    if ce_weight > 0.0 {
        let want_t = Tensor::new(ex.target_ids.as_slice(), dev)?;
        let ce = hanzo_nn::loss::cross_entropy(&picked, &want_t)?;
        ce_val = ce.to_scalar::<f32>()? as f64;
        let scaled = (ce * ce_weight)?;
        total = Some(scaled);
    }

    if kl_beta > 0.0 && ex.meta.use_kl {
        let t = kl_temp.max(1e-4);
        let scaled_logits = if (t - 1.0).abs() > 1e-9 {
            (&picked / t)?
        } else {
            picked.clone()
        };
        let student_log_probs = hanzo_nn::ops::log_softmax(&scaled_logits, D::Minus1)?; // [M, vocab]

        let topk_ids_t = Tensor::from_slice(&ex.topk_ids, (m, ex.top_k), dev)?;
        let student_topk_lp = student_log_probs.gather(&topk_ids_t, 1)?; // [M, K]

        let raw_teacher_lp = Tensor::from_slice(&ex.topk_log_probs, (m, ex.top_k), dev)?;
        let scaled_teacher = if (t - 1.0).abs() > 1e-9 {
            (&raw_teacher_lp / t)?
        } else {
            raw_teacher_lp
        };
        let teacher_lp = hanzo_nn::ops::log_softmax(&scaled_teacher, D::Minus1)?.detach();
        let teacher_p = teacher_lp.exp()?.detach();

        // Forward KL over top-K support: T^2 * mean_m sum_k p_T * (log p_T - log q_S)
        let kl = (&teacher_p * (&teacher_lp - &student_topk_lp)?)?
            .sum(D::Minus1)?
            .mean_all()?
            * (t * t);
        let kl = kl?;
        kl_val = kl.to_scalar::<f32>()? as f64;
        let kl_scaled = (kl * kl_beta)?;
        total = Some(match total {
            Some(acc) => (acc + kl_scaled)?,
            None => kl_scaled,
        });
    }

    let loss = match total {
        Some(t) => t,
        None => {
            // Fallback to unweighted CE if both weights were zero.
            let ce = (sft_loss(logits, &ex.example)? / (m as f64))?;
            ce_val = ce.to_scalar::<f32>()? as f64;
            ce
        }
    };

    Ok((loss, ce_val, kl_val))
}

/// Apply exact zero-materialization Frobenius trust-region projection to every dense module:
/// if `||scale * B @ A||_F > max_rel_frob * ||W_base||_F`, rescales `B` cleanly in-place.
/// Returns the number of modules clamped in this step.
pub fn clamp_adapter_trust_region(
    adapter: &Adapter,
    base_norms: &BTreeMap<String, f64>,
    max_rel_frob: f64,
) -> Result<usize> {
    if max_rel_frob <= 0.0 {
        return Ok(0);
    }
    let scale = adapter.spec.scale();
    let mut clamped = 0usize;
    for (key, f) in &adapter.modules {
        if f.experts().is_some() {
            continue;
        }
        let Some(&base_frob) = base_norms.get(key) else {
            continue;
        };
        if !base_frob.is_finite() || base_frob <= 0.0 {
            continue;
        }
        let a = f.a.as_tensor();
        let b = f.b.as_tensor();
        // Exact ||scale * B A||_F^2 = scale^2 * tr((B^T B)(A A^T))
        let btb = b.t()?.matmul(b)?;
        let aat = a.matmul(&a.t()?)?;
        let tr = (btb * aat)?.sum_all()?.to_scalar::<f32>()? as f64;
        let delta_frob = scale * tr.max(0.0).sqrt();
        let cap = max_rel_frob * base_frob;
        if delta_frob > cap && delta_frob.is_finite() {
            let ratio = cap / delta_frob;
            let b_new = (b * ratio)?;
            f.b.set(&b_new)?;
            clamped += 1;
        }
    }
    Ok(clamped)
}

/// Export dense LoRA factors (`scale * B @ A`) as F32 tensors into `delta_f32.safetensors`
/// compatible with `hanzo-packager fuse-delta`. Fail-closed: rejects routed-expert keys unless
/// `allow_routed` is explicitly true, and verifies 0 NaN/Inf.
pub fn export_adapter_delta_f32(
    adapter: &Adapter,
    out_path: &Path,
    key_prefix: &str,
    allow_routed: bool,
) -> Result<(usize, f64)> {
    let scale = adapter.spec.scale();
    let mut tensors: HashMap<String, Tensor> = HashMap::new();
    let mut max_abs = 0.0f64;

    for (key, f) in &adapter.modules {
        let is_routed = f.experts().is_some()
            || key.contains("switch_mlp")
            || key.contains(".experts.");
        if is_routed && !allow_routed {
            bail!("FAIL-CLOSED: refusing to export routed-expert delta '{key}' when routed=false");
        }
        let delta = merged_delta(f, scale)?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .contiguous()?;
        let vals = delta.flatten_all()?.to_vec1::<f32>()?;
        for &v in &vals {
            if !v.is_finite() {
                bail!("FAIL-CLOSED: non-finite delta value in module '{key}'");
            }
            let av = (v as f64).abs();
            if av > max_abs {
                max_abs = av;
            }
        }
        let full_key = format!("{key_prefix}{key}.weight");
        tensors.insert(full_key, delta);
    }

    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    hanzo_ml::safetensors::save(&tensors, out_path)?;
    Ok((tensors.len(), max_abs))
}

/// Export ONLY dense LoRA factors (`scale * B @ A`) as F32 tensors into `delta_f32.safetensors`,
/// skipping routed `switch_mlp` modules (which stay compact in `adapters.safetensors` for
/// `zen7-qat fuse-ternary-mlx`). Returns `(exported_count, max_abs)`.
pub fn export_adapter_dense_delta_f32(
    adapter: &Adapter,
    out_path: &Path,
    key_prefix: &str,
) -> Result<(usize, f64)> {
    let mut tensors: HashMap<String, Tensor> = HashMap::new();
    let mut max_abs = 0.0f64;

    for (key, f) in &adapter.modules {
        let is_routed = f.experts().is_some()
            || key.contains("switch_mlp")
            || key.contains(".experts.");
        if is_routed {
            continue;
        }
        let scale = adapter.module_scale(f);
        let delta = merged_delta(f, scale)?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .contiguous()?;
        let vals = delta.flatten_all()?.to_vec1::<f32>()?;
        for &v in &vals {
            if !v.is_finite() {
                bail!("FAIL-CLOSED: non-finite delta value in module '{key}'");
            }
            let av = (v as f64).abs();
            if av > max_abs {
                max_abs = av;
            }
        }
        let full_key = format!("{key_prefix}{key}.weight");
        tensors.insert(full_key, delta);
    }

    if tensors.is_empty() {
        return Ok((0, 0.0));
    }
    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    hanzo_ml::safetensors::save(&tensors, out_path)?;
    Ok((tensors.len(), max_abs))
}

fn load_prompt_items(path: &Path) -> Result<Vec<PromptItem>> {
    let file = File::open(path).with_context(|| format!("open prompts {}", path.display()))?;
    let reader = BufReader::new(file);
    let mut items = Vec::new();
    for (idx, line) in reader.lines().enumerate() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let item: PromptItem = serde_json::from_str(trimmed)
            .with_context(|| format!("parse JSONL line {} in {}", idx + 1, path.display()))?;
        items.push(item);
    }
    if items.is_empty() {
        bail!("no prompt items found in {}", path.display());
    }
    Ok(items)
}

fn load_tokenizer(model_path: &Path, explicit: Option<&Path>) -> Result<Tokenizer> {
    let tok_path = match explicit {
        Some(p) => p.to_path_buf(),
        None => {
            if model_path.is_dir() {
                model_path.join("tokenizer.json")
            } else {
                model_path
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join("tokenizer.json")
            }
        }
    };
    Tokenizer::from_file(&tok_path)
        .map_err(|e| anyhow::anyhow!("load tokenizer {}: {e}", tok_path.display()))
}

pub fn run_capture_teacher(args: &CaptureTeacherArgs) -> Result<()> {
    let t0 = Instant::now();
    let device = select_device(&args.device)?;
    let dtype = select_dtype(&args.dtype, &device)?;
    eprintln!(
        "[zen7-qat capture-teacher] loading teacher={} device={:?} dtype={:?} top_k={}",
        args.model.display(),
        device,
        dtype,
        args.top_k
    );

    let tokenizer = load_tokenizer(&args.model, args.tokenizer.as_deref())?;
    let im_end_id = tokenizer.token_to_id("<|im_end|>");
    let items = load_prompt_items(&args.prompts)?;
    let (model, _num_experts, mut eos_ids) =
        load_zen7_model(&args.model, args.ple_gguf.as_deref(), &device, dtype)?;
    if let Some(id) = im_end_id {
        if !eos_ids.contains(&id) {
            eos_ids.push(id);
        }
    }
    let stop_tok = im_end_id.unwrap_or(eos_ids[0]);
    eprintln!(
        "[zen7-qat capture-teacher] model loaded in {:.1}s ({} prompts, eos={:?})",
        t0.elapsed().as_secs_f64(),
        items.len(),
        eos_ids
    );

    fs::create_dir_all(&args.out_dir)?;
    let mut logits_tensors: HashMap<String, Tensor> = HashMap::new();
    let mut cached_meta: Vec<CachedExampleMeta> = Vec::with_capacity(items.len());
    let mut total_learned = 0usize;

    for (idx, item) in items.iter().enumerate() {
        let item_t0 = Instant::now();
        let prompt_str = format_zen7_chat_prompt(item.system.as_deref(), &item.prompt);
        let prompt_enc = tokenizer
            .encode(prompt_str.as_str(), true)
            .map_err(|e| anyhow::anyhow!("tokenize prompt {idx}: {e}"))?;
        let prompt_ids: Vec<u32> = prompt_enc.get_ids().to_vec();

        let (completion_str, mut completion_ids) =
            if !args.force_generate && item.completion.as_deref().is_some_and(|s| !s.trim().is_empty()) {
                let comp = item.completion.as_deref().unwrap().trim().to_string();
                validate_privacy_text(&comp)?;
                let comp_enc = tokenizer
                    .encode(comp.as_str(), true)
                    .map_err(|e| anyhow::anyhow!("tokenize completion {idx}: {e}"))?;
                let mut ids: Vec<u32> = comp_enc.get_ids().to_vec();
                if ids.last().copied() != Some(stop_tok) {
                    ids.push(stop_tok);
                }
                (comp, ids)
            } else {
                let gen_ids = generate_greedy_completion(
                    &model,
                    &prompt_ids,
                    &eos_ids,
                    args.max_tokens,
                    &device,
                )?;
                let decoded = tokenizer
                    .decode(&gen_ids, true)
                    .map_err(|e| anyhow::anyhow!("decode completion {idx}: {e}"))?;
                validate_privacy_text(&decoded)?;
                let mut ids = gen_ids;
                ids.push(stop_tok);
                (decoded, ids)
            };

        let max_comp = args.max_seq_len.saturating_sub(prompt_ids.len()).max(1);
        if completion_ids.len() > max_comp {
            completion_ids.truncate(max_comp);
        }

        let mut full_ids = Vec::with_capacity(prompt_ids.len() + completion_ids.len());
        full_ids.extend_from_slice(&prompt_ids);
        full_ids.extend_from_slice(&completion_ids);

        let prompt_len = prompt_ids.len();
        let learned_len = completion_ids.len();
        let target_positions: Vec<u32> = (prompt_len..full_ids.len())
            .map(|t| (t - 1) as u32)
            .collect();

        // Single forward_train pass to capture exact full-sequence teacher log-probs
        let ids_t = Tensor::new(full_ids.as_slice(), &device)?.unsqueeze(0)?;
        let logits = model.forward_train(&ids_t)?;
        let pos_t = Tensor::new(target_positions.as_slice(), &device)?;
        let picked = logits
            .squeeze(0)?
            .to_dtype(DType::F32)?
            .index_select(&pos_t, 0)?;
        let log_probs = hanzo_nn::ops::log_softmax(&picked, D::Minus1)?
            .to_device(&Device::Cpu)?;
        let (m_rows, vocab) = log_probs.dims2()?;
        let flat_lp = log_probs.flatten_all()?.to_vec1::<f32>()?;
        let k = args.top_k.min(vocab).max(1);

        let mut all_top_ids = Vec::with_capacity(m_rows * k);
        let mut all_top_lps = Vec::with_capacity(m_rows * k);
        for row in 0..m_rows {
            let slice = &flat_lp[row * vocab..(row + 1) * vocab];
            let (t_ids, t_lps) = extract_top_k_from_log_probs(slice, k);
            all_top_ids.extend_from_slice(&t_ids);
            all_top_lps.extend_from_slice(&t_lps);
        }

        let ids_key = format!("ex_{idx}.topk_ids");
        let lps_key = format!("ex_{idx}.topk_log_probs");
        logits_tensors.insert(
            ids_key.clone(),
            Tensor::from_vec(all_top_ids, (m_rows, k), &Device::Cpu)?,
        );
        logits_tensors.insert(
            lps_key.clone(),
            Tensor::from_vec(all_top_lps, (m_rows, k), &Device::Cpu)?,
        );

        let ex_id = item
            .id
            .clone()
            .unwrap_or_else(|| format!("ex_{idx:04}"));
        let cat = item
            .category
            .clone()
            .unwrap_or_else(|| "general".to_string());
        total_learned += learned_len;
        cached_meta.push(CachedExampleMeta {
            index: idx,
            id: ex_id.clone(),
            category: cat.clone(),
            prompt: item.prompt.clone(),
            completion: completion_str,
            ids: full_ids,
            prompt_len,
            learned_len,
            top_k: k,
            topk_ids_key: ids_key,
            topk_log_probs_key: lps_key,
            use_kl: item.use_kl,
        });

        if (idx + 1) % 8 == 0 || idx + 1 == items.len() {
            eprintln!(
                "[zen7-qat capture-teacher] {}/{} id={} cat={} learned_toks={} ({:.2}s)",
                idx + 1,
                items.len(),
                ex_id,
                cat,
                learned_len,
                item_t0.elapsed().as_secs_f64()
            );
        }
    }

    let logits_path = args.out_dir.join("teacher_logits.safetensors");
    hanzo_ml::safetensors::save(&logits_tensors, &logits_path)?;

    let manifest = TeacherCacheManifest {
        schema_version: TEACHER_CACHE_SCHEMA.to_string(),
        organization: CANONICAL_ORGANIZATION.to_string(),
        url: CANONICAL_URL.to_string(),
        top_k: args.top_k,
        num_examples: cached_meta.len(),
        total_learned_tokens: total_learned,
        examples: cached_meta,
    };
    let manifest_json = serde_json::to_string_pretty(&manifest)?;
    validate_privacy_text(&manifest_json)?;
    fs::write(args.out_dir.join("manifest.json"), &manifest_json)?;

    let summary = json!({
        "schema_version": TEACHER_CACHE_SCHEMA,
        "organization": CANONICAL_ORGANIZATION,
        "url": CANONICAL_URL,
        "num_examples": manifest.num_examples,
        "total_learned_tokens": manifest.total_learned_tokens,
        "top_k": manifest.top_k,
        "elapsed_secs": t0.elapsed().as_secs_f64(),
    });
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

pub fn load_teacher_cache(cache_dir: &Path) -> Result<Vec<LoadedTeacherExample>> {
    let manifest_path = cache_dir.join("manifest.json");
    let raw = fs::read_to_string(&manifest_path)
        .with_context(|| format!("read {}", manifest_path.display()))?;
    let manifest: TeacherCacheManifest = serde_json::from_str(&raw)?;
    let tensors = hanzo_ml::safetensors::load(
        cache_dir.join("teacher_logits.safetensors"),
        &Device::Cpu,
    )?;

    let mut out = Vec::with_capacity(manifest.examples.len());
    for meta in manifest.examples {
        let mut learn = vec![false; meta.ids.len()];
        for flag in learn.iter_mut().skip(meta.prompt_len) {
            *flag = true;
        }
        let target_positions: Vec<u32> = (meta.prompt_len..meta.ids.len())
            .map(|t| (t - 1) as u32)
            .collect();
        let target_ids: Vec<u32> = meta.ids[meta.prompt_len..].to_vec();

        let ids_t = tensors
            .get(&meta.topk_ids_key)
            .ok_or_else(|| anyhow::anyhow!("missing tensor '{}'", meta.topk_ids_key))?;
        let lps_t = tensors
            .get(&meta.topk_log_probs_key)
            .ok_or_else(|| anyhow::anyhow!("missing tensor '{}'", meta.topk_log_probs_key))?;
        let topk_ids = ids_t.to_dtype(DType::U32)?.flatten_all()?.to_vec1::<u32>()?;
        let topk_log_probs = lps_t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let top_k = meta.top_k;
        if topk_ids.len() != target_positions.len() * top_k
            || topk_log_probs.len() != target_positions.len() * top_k
        {
            bail!(
                "teacher cache shape mismatch for '{}': positions={}, top_k={}, ids_len={}, lps_len={}",
                meta.id,
                target_positions.len(),
                top_k,
                topk_ids.len(),
                topk_log_probs.len()
            );
        }

        out.push(LoadedTeacherExample {
            example: Example {
                ids: meta.ids.clone(),
                learn,
            },
            meta,
            target_positions,
            target_ids,
            topk_ids,
            topk_log_probs,
            top_k,
        });
    }
    if out.is_empty() {
        bail!("teacher cache in {} has 0 examples", cache_dir.display());
    }
    Ok(out)
}

/// Core reusable QAT training step runner (used by both CLI `recover` and unit tests).
#[allow(clippy::too_many_arguments)]
pub fn run_qat_training_loop(
    model: &ModelWeights,
    adapter: &Adapter,
    base_norms: &BTreeMap<String, f64>,
    examples: &[LoadedTeacherExample],
    steps: usize,
    batch_size: usize,
    schedule: Schedule,
    weight_decay: f64,
    clip: f64,
    ce_weight: f64,
    kl_beta: f64,
    kl_temp: f64,
    max_rel_frob: f64,
    checkpoint: bool,
    seed: u64,
) -> Result<QatRunMetrics> {
    let vars = adapter.params();
    if vars.is_empty() {
        bail!("adapter has 0 trainable parameters — check --layers / --attention / --shared flags");
    }
    let dev = vars[0].device().clone();
    let mut m_buf: Vec<Var> = Vec::with_capacity(vars.len());
    let mut v_buf: Vec<Var> = Vec::with_capacity(vars.len());
    for var in &vars {
        m_buf.push(Var::zeros(var.shape(), var.dtype(), var.device())?);
        v_buf.push(Var::zeros(var.shape(), var.dtype(), var.device())?);
    }
    let adam_params = ParamsAdamW {
        lr: schedule.rate(0),
        weight_decay,
        ..Default::default()
    };

    let n = examples.len();
    let bs = batch_size.max(1).min(n);
    let mut order: Vec<usize> = (0..n).collect();
    let mut rng_state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || -> u64 {
        rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let shuffle = |arr: &mut [usize], rng: &mut dyn FnMut() -> u64| {
        for i in (1..arr.len()).rev() {
            let j = (rng() as usize) % (i + 1);
            arr.swap(i, j);
        }
    };
    shuffle(&mut order, &mut next_u64);

    let mut cursor = 0usize;
    let mut initial_total_loss = 0.0f64;
    let mut initial_ce_loss = 0.0f64;
    let mut initial_kl_loss = 0.0f64;
    let mut final_total_loss = 0.0f64;
    let mut final_ce_loss = 0.0f64;
    let mut final_kl_loss = 0.0f64;
    let mut total_clamps = 0usize;
    let t_start = Instant::now();

    for step in 0..steps {
        let step_t0 = Instant::now();
        let mut sums: Vec<Option<Tensor>> = vec![None; vars.len()];
        let mut step_total = 0.0f64;
        let mut step_ce = 0.0f64;
        let mut step_kl = 0.0f64;

        for _ in 0..bs {
            if cursor >= n {
                shuffle(&mut order, &mut next_u64);
                cursor = 0;
            }
            let ex = &examples[order[cursor]];
            cursor += 1;

            let ids_t = Tensor::new(ex.example.ids.as_slice(), &dev)?.unsqueeze(0)?;
            let ce_cell = std::cell::Cell::new(0.0f64);
            let kl_cell = std::cell::Cell::new(0.0f64);

            let (loss_t, found): (Tensor, Vec<Option<Tensor>>) = if checkpoint {
                model.checkpointed_grads(&ids_t, &vars, |logits| {
                    let (loss, ce_v, kl_v) =
                        qat_example_loss(logits, ex, ce_weight, kl_beta, kl_temp)?;
                    ce_cell.set(ce_v);
                    kl_cell.set(kl_v);
                    Ok(loss)
                })?
            } else {
                let logits = model.forward_train(&ids_t)?;
                let (loss, ce_v, kl_v) =
                    qat_example_loss(&logits, ex, ce_weight, kl_beta, kl_temp)?;
                ce_cell.set(ce_v);
                kl_cell.set(kl_v);
                let grads = loss.backward()?;
                let found = vars
                    .iter()
                    .map(|v| grads.get(v.as_tensor()).cloned())
                    .collect();
                (loss, found)
            };

            let lv = loss_t.to_scalar::<f32>()? as f64;
            if !lv.is_finite() {
                bail!("FAIL-CLOSED: non-finite loss ({lv}) at QAT step {step}");
            }
            step_total += lv;
            step_ce += ce_cell.get();
            step_kl += kl_cell.get();

            for (dst, src) in sums.iter_mut().zip(found) {
                if let Some(g) = src {
                    let gf = g.to_dtype(DType::F32)?;
                    *dst = Some(match dst.take() {
                        Some(acc) => (acc + gf)?,
                        None => gf,
                    });
                }
            }
            dev.synchronize()?;
        }

        let inv_bs = 1.0 / (bs as f64);
        step_total *= inv_bs;
        step_ce *= inv_bs;
        step_kl *= inv_bs;

        let mut grads: Vec<Tensor> = Vec::with_capacity(vars.len());
        let mut sq_norm = 0.0f64;
        for (sum, var) in sums.into_iter().zip(&vars) {
            let g = match sum {
                Some(s) => (s * inv_bs)?,
                None => Tensor::zeros(var.shape(), DType::F32, var.device())?,
            };
            sq_norm += g.sqr()?.sum_all()?.to_scalar::<f32>()? as f64;
            grads.push(g);
        }
        let grad_norm = sq_norm.sqrt();
        if !grad_norm.is_finite() {
            bail!("FAIL-CLOSED: non-finite grad_norm at QAT step {step}");
        }
        let shrink = if clip > 0.0 && grad_norm > clip {
            clip / grad_norm
        } else {
            1.0
        };
        let rate = schedule.rate(step);
        let step_i32 = (step + 1) as i32;
        let upd = Update {
            lr: rate,
            beta1: adam_params.beta1,
            beta2: adam_params.beta2,
            eps: adam_params.eps,
            weight_decay: adam_params.weight_decay,
            scale_m: 1.0 / (1.0 - adam_params.beta1.powi(step_i32)),
            scale_v: 1.0 / (1.0 - adam_params.beta2.powi(step_i32)),
            grad_scale: shrink,
        };
        for (((var, g), m), v) in vars.iter().zip(&grads).zip(&m_buf).zip(&v_buf) {
            adamw(var, g, m, v, &upd)?;
        }
        dev.synchronize()?;

        let clamps = clamp_adapter_trust_region(adapter, base_norms, max_rel_frob)?;
        dev.synchronize()?;
        total_clamps += clamps;

        if step == 0 {
            initial_total_loss = step_total;
            initial_ce_loss = step_ce;
            initial_kl_loss = step_kl;
        }
        final_total_loss = step_total;
        final_ce_loss = step_ce;
        final_kl_loss = step_kl;

        if step == 0 || (step + 1) % 10 == 0 || step + 1 == steps {
            eprintln!(
                "[zen7-qat recover] step {:>4}/{} total={:.4} ce={:.4} kl={:.4} gnorm={:.3} lr={:.2e} clamps={} ({:.2}s)",
                step + 1,
                steps,
                step_total,
                step_ce,
                step_kl,
                grad_norm,
                rate,
                clamps,
                step_t0.elapsed().as_secs_f64()
            );
        }
    }

    Ok(QatRunMetrics {
        steps,
        initial_total_loss,
        initial_ce_loss,
        initial_kl_loss,
        final_total_loss,
        final_ce_loss,
        final_kl_loss,
        total_trust_region_clamps: total_clamps,
        elapsed_secs: t_start.elapsed().as_secs_f64(),
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QatRunMetrics {
    pub steps: usize,
    pub initial_total_loss: f64,
    pub initial_ce_loss: f64,
    pub initial_kl_loss: f64,
    pub final_total_loss: f64,
    pub final_ce_loss: f64,
    pub final_kl_loss: f64,
    pub total_trust_region_clamps: usize,
    pub elapsed_secs: f64,
}

pub fn run_recover(args: &RecoverArgs) -> Result<()> {
    let t0 = Instant::now();
    let device = select_device(&args.device)?;
    let dtype = select_dtype(&args.dtype, &device)?;
    let layers = parse_layer_range(&args.layers)?;
    let routed_layers = args
        .routed_layers
        .as_deref()
        .map(parse_layer_range)
        .transpose()?;
    let routed_ste = RoutedSteMode::parse(&args.routed_ste)?;
    if routed_ste.is_enabled() && !args.routed {
        bail!("--routed-ste {routed_ste} requires --routed true");
    }
    let examples = load_teacher_cache(&args.teacher_cache)?;

    // Determine num_experts before building Training hook
    let num_experts = if args.student.is_dir() {
        let cfg_raw = fs::read_to_string(args.student.join("config.json"))?;
        let cfg: Zen7Config = serde_json::from_str(&cfg_raw)?;
        cfg.text().num_experts
    } else {
        256usize
    };

    let spec = LoraSpec {
        rank: args.rank,
        alpha: args.alpha,
        layers: layers.clone(),
        attention: args.attention,
        shared: args.shared,
        routed: args.routed,
    };

    eprintln!(
        "[zen7-qat recover] loading student={} device={:?} dtype={:?} layers={:?} rank={} alpha={} attn={} shared={} linear_attn_out={} moe_gate={} routed={} routed_ste={} routed_layers={:?} routed_rank={:?}",
        args.student.display(),
        device,
        dtype,
        layers,
        args.rank,
        args.alpha,
        args.attention,
        args.shared,
        args.linear_attn_out,
        args.moe_gate,
        args.routed,
        routed_ste,
        routed_layers,
        args.routed_rank,
    );

    let train = Training::new(spec, num_experts, device.clone())
        .with_linear_attn_out(args.linear_attn_out)
        .with_moe_gate(args.moe_gate)
        .with_base_norms(args.max_rel_frob > 0.0)
        .with_routed_layers(routed_layers.clone())
        .with_routed_rank(args.routed_rank)
        .with_routed_alpha(args.routed_alpha)
        .with_routed_ste(routed_ste, args.routed_ste_group_size);

    let (model, _n_exp, _eos) = train.load(|| {
        load_zen7_model(&args.student, args.ple_gguf.as_deref(), &device, dtype)
    })?;
    let adapter = train.adapter();
    let base_norms = train.base_norms();
    let routed_modules = adapter
        .modules
        .values()
        .filter(|f| f.experts().is_some())
        .count();
    let dense_modules = adapter.modules.len() - routed_modules;
    eprintln!(
        "[zen7-qat recover] wrapped {} modules (dense={}, routed={}, {} trainable params, {} base norms) in {:.1}s",
        adapter.modules.len(),
        dense_modules,
        routed_modules,
        adapter.trainable_params(),
        base_norms.len(),
        t0.elapsed().as_secs_f64()
    );

    let schedule = Schedule {
        peak: args.lr,
        floor: args.lr * 0.1,
        warmup: args.warmup_steps.min(args.steps.max(1)),
        total: args.steps.max(1),
    };

    let metrics = run_qat_training_loop(
        &model,
        &adapter,
        &base_norms,
        &examples,
        args.steps,
        args.batch_size,
        schedule,
        args.weight_decay,
        args.clip,
        args.ce_weight,
        args.kl_beta,
        args.kl_temp,
        args.max_rel_frob,
        args.checkpoint,
        args.seed,
    )?;

    fs::create_dir_all(&args.out_dir)?;
    let base_label = args
        .student
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("zen7-student");
    adapter.save(&args.out_dir, base_label)?;

    let key_prefix = match args.delta_prefix.as_str() {
        "auto" => {
            if args.student.is_dir() {
                detect_checkpoint_prefix(&args.student)
            } else {
                "model.".to_string()
            }
        }
        other => other.to_string(),
    };

    let delta_path = args
        .export_delta
        .clone()
        .unwrap_or_else(|| args.out_dir.join("delta_f32.safetensors"));
    let (deltas_exported, max_abs_delta) = if args.routed {
        // Export dense deltas only; routed LoRA factors stay compact in `adapters.safetensors`
        // for `zen7-qat fuse-ternary-mlx` (avoiding 77+ GiB F32 routed materialization).
        export_adapter_dense_delta_f32(&adapter, &delta_path, &key_prefix)?
    } else {
        export_adapter_delta_f32(&adapter, &delta_path, &key_prefix, false)?
    };

    let mut compressed_bytes = 0usize;
    if let Some(ref cpath) = args.export_compressed_delta {
        let opts = CompressedDeltaExportOptions {
            encoding: hanzo_quant::FactorEncoding::Bf16,
            parent_base_sha256: None,
            base_model: Some(base_label.to_string()),
            gdn_tiled_v_heads: model.gdn_tiled_v_heads(),
        };
        let rep = adapter.export_compressed_delta_bundle(cpath, &opts)?;
        compressed_bytes = rep.file_bytes;
    }

    let effective_ste_gs = if args.routed_ste_group_size > 0 {
        args.routed_ste_group_size
    } else {
        routed_ste.default_group_size()
    };
    let receipt = json!({
        "schema_version": QAT_RECEIPT_SCHEMA,
        "organization": CANONICAL_ORGANIZATION,
        "url": CANONICAL_URL,
        "adapted_modules": adapter.modules.len(),
        "dense_modules": dense_modules,
        "routed_modules": routed_modules,
        "trainable_params": adapter.trainable_params(),
        "layers": args.layers,
        "routed_layers": args.routed_layers.as_deref().unwrap_or(&args.layers),
        "rank": args.rank,
        "routed_rank": args.routed_rank.unwrap_or(args.rank),
        "alpha": args.alpha,
        "routed_experts_touched": args.routed,
        "routed_ste": routed_ste.to_string(),
        "routed_ste_group_size": effective_ste_gs,
        "deltas_exported": deltas_exported,
        "max_abs_delta": max_abs_delta,
        "compressed_delta_bytes": compressed_bytes,
        "metrics": metrics,
        "total_elapsed_secs": t0.elapsed().as_secs_f64(),
    });
    let receipt_txt = serde_json::to_string_pretty(&receipt)?;
    validate_privacy_text(&receipt_txt)?;
    fs::write(args.out_dir.join("qat_receipt.json"), &receipt_txt)?;
    println!("{receipt_txt}");
    Ok(())
}

/// Normalize any model tensor or module name to canonical `layers.{L}.{module}` (stripping
/// leading `model.language_model.` / `language_model.model.` / `model.` and trailing `.weight`).
fn canonical_module_key(name: &str) -> String {
    let s = name.strip_suffix(".weight").unwrap_or(name);
    let s = s
        .strip_prefix("model.language_model.")
        .or_else(|| s.strip_prefix("language_model.model."))
        .or_else(|| s.strip_prefix("model."))
        .unwrap_or(s);
    s.to_string()
}

fn round_scale_to_dtype(v: f32, dtype: DType) -> f32 {
    match dtype {
        DType::BF16 => half::bf16::from_f32(v).to_f32(),
        DType::F16 => half::f16::from_f32(v).to_f32(),
        _ => v,
    }
}

/// Exact per-expert AFQ-2 ternary packing stats.
#[derive(Debug, Default, Clone, Copy)]
struct ExpertTernaryStats {
    q3_count: usize,
    trit_flips: u64,
    total_trits: u64,
    max_err_vs_ternary: f64,
    non_finite_count: usize,
}

/// Pack a single `[out_dim, in_dim]` expert weight matrix into 100% EXACT ternary AFQ-2:
/// `scales = +d_q`, `biases = -d_q` (bit-exact negation in `scale_dtype`), `q in {0, 1, 2}`
/// packed 16 codes per little-endian `u32` (strictly ZERO `q == 3` codes!), using the provably
/// globally optimal 1-D L2 solver (`S_k^2 / k`).
fn pack_exact_ternary_afq2_expert(
    w_f32: &[f32],
    out_dim: usize,
    in_dim: usize,
    group_size: usize,
    scale_dtype: DType,
    old_packed_u32: Option<&[u32]>,
) -> Result<(Vec<u32>, Vec<f32>, Vec<f32>, ExpertTernaryStats)> {
    if w_f32.len() != out_dim * in_dim {
        bail!(
            "pack_exact_ternary_afq2_expert: expected {} elements, got {}",
            out_dim * in_dim,
            w_f32.len()
        );
    }
    if group_size == 0 || !in_dim.is_multiple_of(group_size) || !in_dim.is_multiple_of(16) {
        bail!("in_dim={in_dim} must be divisible by group_size={group_size} and 16");
    }
    let words_per_row = in_dim / 16;
    let groups_per_row = in_dim / group_size;

    let mut packed = vec![0u32; out_dim * words_per_row];
    let mut scales = vec![0.0f32; out_dim * groups_per_row];
    let mut biases = vec![0.0f32; out_dim * groups_per_row];

    let row_stats: Vec<ExpertTernaryStats> = packed
        .par_chunks_exact_mut(words_per_row)
        .zip(scales.par_chunks_exact_mut(groups_per_row))
        .zip(biases.par_chunks_exact_mut(groups_per_row))
        .enumerate()
        .map(|(row_idx, ((p_row, s_row), b_row))| {
            let w_row = &w_f32[row_idx * in_dim..(row_idx + 1) * in_dim];
            let old_row = old_packed_u32
                .map(|old| &old[row_idx * words_per_row..(row_idx + 1) * words_per_row]);
            let mut trits_stack = [0i8; 256];
            let mut trits_heap = if group_size > 256 {
                vec![0i8; group_size]
            } else {
                Vec::new()
            };
            let trits: &mut [i8] = if group_size > 256 {
                &mut trits_heap
            } else {
                &mut trits_stack[..group_size]
            };

            let mut st = ExpertTernaryStats::default();
            for g in 0..groups_per_row {
                let grp = &w_row[g * group_size..(g + 1) * group_size];
                for &v in grp {
                    if !v.is_finite() {
                        st.non_finite_count += 1;
                    }
                }
                let d_opt = solve_optimal_ternary_group(grp, trits);
                let d_q = round_scale_to_dtype(d_opt.max(0.0), scale_dtype);
                let b_q = -d_q;
                if !d_q.is_finite() || !b_q.is_finite() {
                    st.non_finite_count += 1;
                }
                s_row[g] = d_q;
                b_row[g] = b_q;

                for (i, &trit) in trits.iter().enumerate() {
                    let j = g * group_size + i;
                    let code: u32 = match trit {
                        -1 => 0,
                        0 => 1,
                        1 => 2,
                        _ => unreachable!("trit must be in {{-1, 0, +1}}"),
                    };
                    let word_id = j / 16;
                    let shift = (j % 16) * 2;
                    p_row[word_id] |= code << shift;
                }
            }

            // Independent bit-level verification on the final packed u32 words
            for g in 0..groups_per_row {
                let d_q = s_row[g];
                let b_q = b_row[g];
                for i in 0..group_size {
                    let j = g * group_size + i;
                    let word_id = j / 16;
                    let shift = (j % 16) * 2;
                    let code = (p_row[word_id] >> shift) & 0x3;
                    st.total_trits += 1;
                    if code == 3 {
                        st.q3_count += 1;
                    }
                    if let Some(old_r) = old_row {
                        let old_code = (old_r[word_id] >> shift) & 0x3;
                        if old_code != code {
                            st.trit_flips += 1;
                        }
                    }
                    let recon = b_q + (code as f32) * d_q;
                    let expected = match code {
                        0 => -d_q,
                        1 => 0.0f32,
                        2 => d_q,
                        _ => f32::NAN,
                    };
                    let err = if recon.is_finite() && expected.is_finite() {
                        (recon - expected).abs() as f64
                    } else {
                        st.non_finite_count += 1;
                        f64::INFINITY
                    };
                    if err > st.max_err_vs_ternary {
                        st.max_err_vs_ternary = err;
                    }
                }
            }
            st
        })
        .collect();

    let mut total = ExpertTernaryStats::default();
    for st in row_stats {
        total.q3_count += st.q3_count;
        total.trit_flips += st.trit_flips;
        total.total_trits += st.total_trits;
        total.non_finite_count += st.non_finite_count;
        if st.max_err_vs_ternary > total.max_err_vs_ternary {
            total.max_err_vs_ternary = st.max_err_vs_ternary;
        }
    }

    if total.q3_count != 0 {
        bail!(
            "FAIL-CLOSED: exact ternary AFQ-2 packing emitted {} forbidden q==3 codes",
            total.q3_count
        );
    }
    if total.non_finite_count != 0 {
        bail!(
            "FAIL-CLOSED: exact ternary AFQ-2 packing detected {} non-finite values",
            total.non_finite_count
        );
    }
    Ok((packed, scales, biases, total))
}

/// Compute `delta_e = scale * B_e @ A_e` (`[out_dim, in_dim]` F32) for one routed expert `e`,
/// supporting both `zen7_lora` layout (`A [E, r, in]`, `B [E, out, r]`) and MLX `SwitchLinear`
/// layout (`A [E, in, r]`, `B [E, r, out]`).
fn compute_routed_lora_delta_expert(
    a: &Tensor,
    b: &Tensor,
    scale: f64,
    expert: usize,
    out_dim: usize,
    in_dim: usize,
) -> Result<Vec<f32>> {
    let a_e = a.get(expert)?.to_dtype(DType::F32)?;
    let b_e = b.get(expert)?.to_dtype(DType::F32)?;
    let (a0, a1) = a_e.dims2()?;
    let (b0, b1) = b_e.dims2()?;
    let delta = if a1 == in_dim && b0 == out_dim && a0 == b1 {
        // zen7_lora layout: A [r, in], B [out, r]
        (b_e.matmul(&a_e)? * scale)?
    } else if a0 == in_dim && b1 == out_dim && a1 == b0 {
        // MLX SwitchLinear layout: A [in, r], B [r, out] -> W_delta = (A @ B)^T = B^T @ A^T
        (b_e.t()?.matmul(&a_e.t()?)? * scale)?
    } else {
        bail!(
            "routed LoRA shape mismatch for expert {expert}: A={:?}, B={:?}, expected out={out_dim}, in={in_dim}",
            (a0, a1),
            (b0, b1)
        );
    };
    Ok(delta.flatten_all()?.to_vec1::<f32>()?)
}

fn tensor_to_le_bytes(t: &Tensor) -> Result<(&'static str, Vec<usize>, Vec<u8>)> {
    let t = t.to_device(&Device::Cpu)?.contiguous()?;
    let shape = t.dims().to_vec();
    match t.dtype() {
        DType::F32 => {
            let v = t.flatten_all()?.to_vec1::<f32>()?;
            Ok(("F32", shape, bytemuck::cast_slice(&v).to_vec()))
        }
        DType::F16 => {
            let v = t.flatten_all()?.to_vec1::<half::f16>()?;
            let mut out = Vec::with_capacity(v.len() * 2);
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
            Ok(("F16", shape, out))
        }
        DType::BF16 => {
            let v = t.flatten_all()?.to_vec1::<half::bf16>()?;
            let mut out = Vec::with_capacity(v.len() * 2);
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
            Ok(("BF16", shape, out))
        }
        DType::U32 => {
            let v = t.flatten_all()?.to_vec1::<u32>()?;
            Ok(("U32", shape, bytemuck::cast_slice(&v).to_vec()))
        }
        DType::U8 => {
            let v = t.flatten_all()?.to_vec1::<u8>()?;
            Ok(("U8", shape, v))
        }
        DType::I64 => {
            let v = t.flatten_all()?.to_vec1::<i64>()?;
            Ok(("I64", shape, bytemuck::cast_slice(&v).to_vec()))
        }
        DType::I32 => {
            let v = t.flatten_all()?.to_vec1::<i32>()?;
            Ok(("I32", shape, bytemuck::cast_slice(&v).to_vec()))
        }
        DType::F64 => {
            let v = t.flatten_all()?.to_vec1::<f64>()?;
            Ok(("F64", shape, bytemuck::cast_slice(&v).to_vec()))
        }
        DType::F8E4M3 => {
            let v = t.flatten_all()?.to_vec1::<float8::F8E4M3>()?;
            let out: Vec<u8> = v.into_iter().map(|x| x.to_bits()).collect();
            Ok(("F8_E4M3", shape, out))
        }
        other => bail!("unsupported safetensors dtype {other:?}"),
    }
}

/// Write a 64-byte-aligned safetensors file atomically (`tmp -> fsync -> rename`).
///
/// Sorts 64B-multiple tensors first and pads the JSON header with trailing ASCII spaces (`0x20`)
/// so `(8 + header_len) % 64 == 0`, guaranteeing zero-copy 64B alignment while strictly
/// preserving contiguous `data_offsets` required by `safetensors::SafeTensors::deserialize`.
/// Returns `(total_bytes_written, header_len)`.
pub fn save_safetensors_aligned_atomic(
    tensors: &HashMap<String, Tensor>,
    dst: &Path,
) -> Result<(usize, usize)> {
    if let Some(parent) = dst.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }

    let mut entries: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> =
        Vec::with_capacity(tensors.len());
    for (name, t) in tensors {
        let (dtype_str, shape, bytes) = tensor_to_le_bytes(t)?;
        entries.push((name.clone(), dtype_str, shape, bytes));
    }
    // Place 64B-aligned byte-length tensors first so every weight/scale/bias tensor lands on a 64B boundary.
    entries.sort_by(|a, b| {
        let a_unaligned = !a.3.len().is_multiple_of(64);
        let b_unaligned = !b.3.len().is_multiple_of(64);
        a_unaligned.cmp(&b_unaligned).then_with(|| a.0.cmp(&b.0))
    });

    let mut header = serde_json::Map::new();
    let mut meta = serde_json::Map::new();
    meta.insert("format".into(), json!("pt"));
    meta.insert("organization".into(), json!(CANONICAL_ORGANIZATION));
    meta.insert("alignment_bytes".into(), json!("64"));
    header.insert("__metadata__".into(), serde_json::Value::Object(meta));

    let mut offset = 0usize;
    for (name, dtype_str, shape, bytes) in &entries {
        let end = offset + bytes.len();
        header.insert(
            name.clone(),
            json!({
                "dtype": dtype_str,
                "shape": shape,
                "data_offsets": [offset, end],
            }),
        );
        offset = end;
    }

    let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    let rem = (8 + hdr_bytes.len()) % 64;
    if rem != 0 {
        hdr_bytes.resize(hdr_bytes.len() + (64 - rem), b' ');
    }
    if !(8 + hdr_bytes.len()).is_multiple_of(64) {
        bail!("internal error: safetensors header alignment failed");
    }

    let file_name = dst
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("shard.safetensors");
    let tmp_path = dst.with_file_name(format!(".{file_name}.tmp.{}", std::process::id()));
    {
        let f = File::create(&tmp_path)
            .with_context(|| format!("create temp shard {}", tmp_path.display()))?;
        let mut w = BufWriter::new(f);
        w.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
        w.write_all(&hdr_bytes)?;
        for (_, _, _, bytes) in &entries {
            w.write_all(bytes)?;
        }
        w.flush()?;
        let inner = w.into_inner().map_err(|e| anyhow::anyhow!("flush error: {e}"))?;
        inner.sync_all()?;
    }
    fs::rename(&tmp_path, dst)
        .with_context(|| format!("atomic rename {} -> {}", tmp_path.display(), dst.display()))?;
    Ok((8 + hdr_bytes.len() + offset, hdr_bytes.len()))
}

fn infer_afq_bits_and_group(
    prefix: &str,
    w_q: &Tensor,
    scales: &Tensor,
    quant_cfg: Option<&QuantizedConfig>,
    default_gs: usize,
) -> Result<(usize, usize)> {
    if let Some(q) = quant_cfg {
        if let Some((bits, gs)) = q.afq_at(prefix) {
            return Ok((bits, gs));
        }
    }
    let packed_cols = w_q.dim(D::Minus1)?;
    let groups = scales.dim(D::Minus1)?;
    if groups == 0 {
        bail!("invalid zero group count for AFQ tensor '{prefix}'");
    }
    let in_dim = groups * default_gs;
    let bits_num = packed_cols * 32;
    if !bits_num.is_multiple_of(in_dim) {
        bail!(
            "cannot infer AFQ bits for '{prefix}': packed_cols={packed_cols}, groups={groups}, default_gs={default_gs}"
        );
    }
    let bits = bits_num / in_dim;
    Ok((bits, default_gs))
}

fn scan_afq2_u32_for_q3(w_q: &Tensor) -> Result<(usize, u64)> {
    let words = w_q.flatten_all()?.to_vec1::<u32>()?;
    let mut q3 = 0usize;
    let mut total = 0u64;
    for &word in &words {
        for slot in 0..16 {
            let code = (word >> (slot * 2)) & 0x3;
            total += 1;
            if code == 3 {
                q3 += 1;
            }
        }
    }
    Ok((q3, total))
}

fn load_adapter_factors_for_fuse(
    adapter_path: &Path,
    routed_scale_override: Option<f64>,
    dense_scale_override: Option<f64>,
) -> Result<(
    BTreeMap<String, (Tensor, Tensor, f64)>,
    BTreeMap<String, (Tensor, Tensor, f64)>,
)> {
    let (st_path, cfg_path) = if adapter_path.is_dir() {
        (
            adapter_path.join(crate::models::zen7_lora::ADAPTER_FILE),
            adapter_path.join(crate::models::zen7_lora::CONFIG_FILE),
        )
    } else {
        let cfg = adapter_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(crate::models::zen7_lora::CONFIG_FILE);
        (adapter_path.to_path_buf(), cfg)
    };

    let (cfg_dense_scale, cfg_routed_scale) = if cfg_path.is_file() {
        let raw = fs::read_to_string(&cfg_path)
            .with_context(|| format!("read {}", cfg_path.display()))?;
        let val: serde_json::Value = serde_json::from_str(&raw)?;
        let ds = val
            .get("lora_parameters")
            .and_then(|p| p.get("scale"))
            .and_then(|v| v.as_f64());
        let rs = val
            .get("routed_lora_parameters")
            .and_then(|p| p.get("scale"))
            .and_then(|v| v.as_f64())
            .or(ds);
        (ds, rs)
    } else {
        (None, None)
    };

    let tensors = hanzo_ml::safetensors::load(&st_path, &Device::Cpu)
        .with_context(|| format!("load adapter safetensors {}", st_path.display()))?;
    let mut routed = BTreeMap::new();
    let mut dense = BTreeMap::new();

    for (name, a) in &tensors {
        let Some(raw_key) = name.strip_suffix(".lora_a") else {
            continue;
        };
        let b_key = format!("{raw_key}.lora_b");
        let b = tensors
            .get(&b_key)
            .ok_or_else(|| anyhow::anyhow!("missing '{b_key}' in {}", st_path.display()))?;
        let canon = canonical_module_key(raw_key);
        if a.rank() == 3 || canon.contains("switch_mlp") {
            let scale = routed_scale_override
                .or(cfg_routed_scale)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "missing routed LoRA scale: provide adapter_config.json or --routed-scale"
                    )
                })?;
            routed.insert(canon, (a.clone(), b.clone(), scale));
        } else {
            let scale = dense_scale_override
                .or(cfg_dense_scale)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "missing dense LoRA scale: provide adapter_config.json or --dense-scale"
                    )
                })?;
            dense.insert(canon, (a.clone(), b.clone(), scale));
        }
    }
    Ok((routed, dense))
}

/// Fuse dense FP32 deltas + routed expert LoRA factors into a canonical MLX/BF16 checkpoint,
/// re-quantizing every updated routed expert back into 100% EXACT ternary AFQ-2
/// (`scales = +d`, `biases = -d`, `q in {0, 1, 2}`, strictly `0` `q==3` codes, `0` NaN/Inf)
/// using the globally optimal 1-D L2 solver (`S_k^2 / k`), writing 64B-aligned atomic safetensors
/// shards + updated `model.safetensors.index.json` + `config.json`.
pub fn run_fuse_ternary_mlx(args: &FuseTernaryMlxArgs) -> Result<FuseTernaryMlxReport> {
    let t0 = Instant::now();
    let _gs_valid = AfqGroupSize::try_from(args.group_size)
        .map_err(|e| anyhow::anyhow!("invalid --group-size {}: {e}", args.group_size))?;
    if args.base == args.out {
        bail!("--out must be a distinct directory from --base to prevent in-place corruption");
    }
    if !args.base.is_dir() {
        bail!("--base directory does not exist: {}", args.base.display());
    }

    let base_shards = discover_safetensors_shards(&args.base)?;
    let cfg_path = args.base.join("config.json");
    let base_quant_cfg: Option<QuantizedConfig> = if cfg_path.is_file() {
        let raw = fs::read_to_string(&cfg_path)?;
        let val: serde_json::Value = serde_json::from_str(&raw)?;
        val.get("quantization_config")
            .or_else(|| val.get("quantization"))
            .cloned()
            .and_then(|q| serde_json::from_value::<QuantizedConfig>(q).ok())
    } else {
        None
    };

    // Load dense deltas (--delta)
    let mut dense_deltas: BTreeMap<String, Tensor> = BTreeMap::new();
    if let Some(ref delta_path) = args.delta {
        let raw_deltas = hanzo_ml::safetensors::load(delta_path, &Device::Cpu)
            .with_context(|| format!("load dense delta {}", delta_path.display()))?;
        for (k, v) in raw_deltas {
            let canon = canonical_module_key(&k);
            dense_deltas.insert(canon, v.to_dtype(DType::F32)?);
        }
    }

    // Load adapter (--adapter): routed switch_mlp factors + any dense factors not already in --delta
    let mut routed_loras: BTreeMap<String, (Tensor, Tensor, f64)> = BTreeMap::new();
    let mut dense_loras: BTreeMap<String, (Tensor, Tensor, f64)> = BTreeMap::new();
    if let Some(ref adapter_path) = args.adapter {
        let (r_map, d_map) =
            load_adapter_factors_for_fuse(adapter_path, args.routed_scale, args.dense_scale)?;
        routed_loras = r_map;
        for (k, v) in d_map {
            if !dense_deltas.contains_key(&k) {
                dense_loras.insert(k, v);
            }
        }
    }

    fs::create_dir_all(&args.out)?;
    let mut weight_map: BTreeMap<String, String> = BTreeMap::new();
    let mut total_size_bytes: usize = 0;
    let mut dense_fused = 0usize;
    let mut routed_fused = 0usize;
    let mut routed_repacked = 0usize;
    let mut routed_verified_copied = 0usize;
    let mut experts_updated = 0usize;
    let mut q3_count = 0usize;
    let mut trit_flips = 0u64;
    let mut total_trits_checked = 0u64;
    let mut max_err_vs_ternary = 0.0f64;
    let mut non_finite_count = 0usize;
    let mut header_64b_aligned_shards = 0usize;
    let mut repacked_switch_prefixes: BTreeSet<String> = BTreeSet::new();

    for shard_path in &base_shards {
        let shard = hanzo_ml::safetensors::load(shard_path, &Device::Cpu)
            .with_context(|| format!("load base shard {}", shard_path.display()))?;
        let mut out_tensors: HashMap<String, Tensor> = HashMap::new();
        let mut consumed_companions: BTreeSet<String> = BTreeSet::new();

        // Collect sorted keys for deterministic processing
        let mut keys: Vec<String> = shard.keys().cloned().collect();
        keys.sort();

        for name in &keys {
            if consumed_companions.contains(name) {
                continue;
            }
            let Some(prefix) = name.strip_suffix(".weight") else {
                continue;
            };
            let canon = canonical_module_key(name);
            let w_tensor = &shard[name];
            let scales_key = format!("{prefix}.scales");
            let biases_key = format!("{prefix}.biases");
            let has_afq_companions =
                w_tensor.dtype() == DType::U32 && shard.contains_key(&scales_key) && shard.contains_key(&biases_key);

            let is_switch = canon.contains("mlp.switch_mlp.");
            if is_switch {
                let routed_entry = routed_loras.get(&canon);
                let (src_bits, src_gs, scale_dtype, num_experts, out_dim, in_dim) =
                    if has_afq_companions {
                        let sc = &shard[&scales_key];
                        let (sb, sgs) = infer_afq_bits_and_group(
                            prefix,
                            w_tensor,
                            sc,
                            base_quant_cfg.as_ref(),
                            args.group_size,
                        )?;
                        let (e, o, packed_cols) = w_tensor.dims3()?;
                        let i = packed_cols * 32 / sb;
                        (sb, sgs, sc.dtype(), e, o, i)
                    } else {
                        let (e, o, i) = w_tensor.dims3()?;
                        let sdt = match w_tensor.dtype() {
                            DType::F16 => DType::F16,
                            _ => DType::BF16,
                        };
                        (0usize, 0usize, sdt, e, o, i)
                    };

                let is_base_afq2 =
                    has_afq_companions && src_bits == 2 && src_gs == args.group_size;
                let need_repack =
                    routed_entry.is_some() || !is_base_afq2 || args.repack_all_routed;

                if has_afq_companions {
                    consumed_companions.insert(scales_key.clone());
                    consumed_companions.insert(biases_key.clone());
                }

                if !need_repack {
                    // Untouched AFQ-2 routed tensor: verify 0 q==3 codes and copy verbatim.
                    let (q3, checked) = scan_afq2_u32_for_q3(w_tensor)?;
                    q3_count += q3;
                    total_trits_checked += checked;
                    if q3 != 0 {
                        bail!(
                            "FAIL-CLOSED: untouched base AFQ-2 tensor '{name}' contains {q3} forbidden q==3 codes"
                        );
                    }
                    out_tensors.insert(name.clone(), w_tensor.clone());
                    out_tensors.insert(scales_key.clone(), shard[&scales_key].clone());
                    out_tensors.insert(biases_key.clone(), shard[&biases_key].clone());
                    routed_verified_copied += 1;
                    continue;
                }

                // Process ONE expert at a time (4 MiB peak RAM instead of 1+ GiB!)
                let words_per_row = in_dim / 16;
                let groups_per_row = in_dim / args.group_size;
                let mut all_packed = Vec::with_capacity(num_experts * out_dim * words_per_row);
                let mut all_scales = Vec::with_capacity(num_experts * out_dim * groups_per_row);
                let mut all_biases = Vec::with_capacity(num_experts * out_dim * groups_per_row);

                for e in 0..num_experts {
                    let (mut w_e, old_packed_opt) = if has_afq_companions {
                        let wq_e = w_tensor.get(e)?.contiguous()?;
                        let sc_e = shard[&scales_key].get(e)?.contiguous()?;
                        let bi_e = shard[&biases_key].get(e)?.contiguous()?;
                        let deq = afq_dequantize_op(
                            &wq_e,
                            &sc_e,
                            &bi_e,
                            AfqGroupSize::try_from(src_gs)?,
                            AfqBits::try_from(src_bits)?,
                        )?
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                        let old_p = if src_bits == 2 && src_gs == args.group_size {
                            Some(wq_e.flatten_all()?.to_vec1::<u32>()?)
                        } else {
                            let (p0, _, _, _) = pack_exact_ternary_afq2_expert(
                                &deq,
                                out_dim,
                                in_dim,
                                args.group_size,
                                scale_dtype,
                                None,
                            )?;
                            Some(p0)
                        };
                        (deq, old_p)
                    } else {
                        let deq = w_tensor
                            .get(e)?
                            .to_dtype(DType::F32)?
                            .flatten_all()?
                            .to_vec1::<f32>()?;
                        let (p0, _, _, _) = pack_exact_ternary_afq2_expert(
                            &deq,
                            out_dim,
                            in_dim,
                            args.group_size,
                            scale_dtype,
                            None,
                        )?;
                        (deq, Some(p0))
                    };

                    if let Some((a, b, sc)) = routed_entry {
                        let delta_e =
                            compute_routed_lora_delta_expert(a, b, *sc, e, out_dim, in_dim)?;
                        for (dst, &d) in w_e.iter_mut().zip(delta_e.iter()) {
                            *dst += d;
                        }
                        experts_updated += 1;
                    }

                    let (p_e, s_e, b_e, st) = pack_exact_ternary_afq2_expert(
                        &w_e,
                        out_dim,
                        in_dim,
                        args.group_size,
                        scale_dtype,
                        old_packed_opt.as_deref(),
                    )?;
                    q3_count += st.q3_count;
                    trit_flips += st.trit_flips;
                    total_trits_checked += st.total_trits;
                    non_finite_count += st.non_finite_count;
                    if st.max_err_vs_ternary > max_err_vs_ternary {
                        max_err_vs_ternary = st.max_err_vs_ternary;
                    }

                    all_packed.extend_from_slice(&p_e);
                    all_scales.extend_from_slice(&s_e);
                    all_biases.extend_from_slice(&b_e);
                }

                let wq_out = Tensor::from_vec(
                    all_packed,
                    (num_experts, out_dim, words_per_row),
                    &Device::Cpu,
                )?;
                let sc_out = Tensor::from_vec(
                    all_scales,
                    (num_experts, out_dim, groups_per_row),
                    &Device::Cpu,
                )?
                .to_dtype(scale_dtype)?;
                let bi_out = Tensor::from_vec(
                    all_biases,
                    (num_experts, out_dim, groups_per_row),
                    &Device::Cpu,
                )?
                .to_dtype(scale_dtype)?;

                out_tensors.insert(name.clone(), wq_out);
                out_tensors.insert(scales_key, sc_out);
                out_tensors.insert(biases_key, bi_out);
                repacked_switch_prefixes.insert(prefix.to_string());
                if routed_entry.is_some() {
                    routed_fused += 1;
                } else {
                    routed_repacked += 1;
                }
                continue;
            }

            // Dense module: apply additive fusion from --delta (or --adapter dense LoRA)
            let dense_delta_opt: Option<Tensor> = if let Some(d) = dense_deltas.get(&canon) {
                Some(d.clone())
            } else if let Some((a, b, sc)) = dense_loras.get(&canon) {
                let d = (b.to_dtype(DType::F32)?.matmul(&a.to_dtype(DType::F32)?)? * *sc)?;
                Some(d)
            } else {
                None
            };

            if let Some(delta_f32) = dense_delta_opt {
                if has_afq_companions {
                    let sc = &shard[&scales_key];
                    let bi = &shard[&biases_key];
                    let (src_bits, src_gs) = infer_afq_bits_and_group(
                        prefix,
                        w_tensor,
                        sc,
                        base_quant_cfg.as_ref(),
                        args.group_size,
                    )?;
                    let w_base = afq_dequantize_op(
                        w_tensor,
                        sc,
                        bi,
                        AfqGroupSize::try_from(src_gs)?,
                        AfqBits::try_from(src_bits)?,
                    )?
                    .to_dtype(DType::F32)?;
                    if w_base.dims() != delta_f32.dims() {
                        bail!(
                            "dense delta shape {:?} != base weight '{name}' shape {:?}",
                            delta_f32.dims(),
                            w_base.dims()
                        );
                    }
                    let w_new = (w_base + delta_f32)?;
                    let vals = w_new.flatten_all()?.to_vec1::<f32>()?;
                    if vals.iter().any(|v| !v.is_finite()) {
                        bail!("FAIL-CLOSED: non-finite dense fused weight in '{name}'");
                    }
                    let w_cast = w_new.to_dtype(sc.dtype())?;
                    let (wq_new, sc_new, bi_new) = afq_quantize_op(
                        &w_cast,
                        AfqGroupSize::try_from(src_gs)?,
                        AfqBits::try_from(src_bits)?,
                    )?;
                    out_tensors.insert(name.clone(), wq_new);
                    out_tensors.insert(scales_key.clone(), sc_new);
                    out_tensors.insert(biases_key.clone(), bi_new);
                    consumed_companions.insert(scales_key);
                    consumed_companions.insert(biases_key);
                } else {
                    let orig_dt = w_tensor.dtype();
                    let w_base = w_tensor.to_dtype(DType::F32)?;
                    if w_base.dims() != delta_f32.dims() {
                        bail!(
                            "dense delta shape {:?} != base weight '{name}' shape {:?}",
                            delta_f32.dims(),
                            w_base.dims()
                        );
                    }
                    let w_new = (w_base + delta_f32)?;
                    let vals = w_new.flatten_all()?.to_vec1::<f32>()?;
                    if vals.iter().any(|v| !v.is_finite()) {
                        bail!("FAIL-CLOSED: non-finite dense fused weight in '{name}'");
                    }
                    out_tensors.insert(name.clone(), w_new.to_dtype(orig_dt)?);
                }
                dense_fused += 1;
            }
        }

        // Copy all remaining untouched tensors verbatim
        for name in &keys {
            if out_tensors.contains_key(name) || consumed_companions.contains(name) {
                continue;
            }
            out_tensors.insert(name.clone(), shard[name].clone());
        }

        let shard_name = shard_path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| anyhow::anyhow!("invalid shard file name"))?
            .to_string();
        let dst_shard = args.out.join(&shard_name);
        let (written_bytes, hdr_len) = save_safetensors_aligned_atomic(&out_tensors, &dst_shard)?;
        if (8 + hdr_len).is_multiple_of(64) {
            header_64b_aligned_shards += 1;
        }
        total_size_bytes += written_bytes;
        for k in out_tensors.keys() {
            weight_map.insert(k.clone(), shard_name.clone());
        }
    }

    // Write model.safetensors.index.json atomically
    let index_json = json!({
        "metadata": {
            "total_size": total_size_bytes,
            "organization": CANONICAL_ORGANIZATION,
            "url": CANONICAL_URL,
        },
        "weight_map": weight_map,
    });
    let index_txt = serde_json::to_string_pretty(&index_json)?;
    validate_privacy_text(&index_txt)?;
    let idx_tmp = args
        .out
        .join(format!(".model.safetensors.index.json.tmp.{}", std::process::id()));
    fs::write(&idx_tmp, &index_txt)?;
    fs::rename(&idx_tmp, args.out.join("model.safetensors.index.json"))?;

    // Copy non-weight files and update config.json quantization recipe for repacked switch_mlp
    for entry in fs::read_dir(&args.base)? {
        let path = entry?.path();
        if !path.is_file() {
            continue;
        }
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if fname.ends_with(".safetensors") || fname == "model.safetensors.index.json" {
            continue;
        }
        if fname == "config.json" {
            let raw = fs::read_to_string(&path)?;
            let mut val: serde_json::Value = serde_json::from_str(&raw)?;
            if !repacked_switch_prefixes.is_empty() {
                let update_q = |qobj: &mut serde_json::Map<String, serde_json::Value>| {
                    for p in &repacked_switch_prefixes {
                        qobj.insert(
                            p.clone(),
                            json!({"bits": 2, "group_size": args.group_size}),
                        );
                    }
                };
                let mut touched_any = false;
                if let Some(q) = val.get_mut("quantization").and_then(|v| v.as_object_mut()) {
                    update_q(q);
                    touched_any = true;
                }
                if let Some(q) = val
                    .get_mut("quantization_config")
                    .and_then(|v| v.as_object_mut())
                {
                    update_q(q);
                    touched_any = true;
                }
                if !touched_any {
                    let mut q = serde_json::Map::new();
                    q.insert("bits".into(), json!(2));
                    q.insert("group_size".into(), json!(args.group_size));
                    update_q(&mut q);
                    val["quantization"] = serde_json::Value::Object(q.clone());
                    val["quantization_config"] = serde_json::Value::Object(q);
                }
            }
            let out_cfg = serde_json::to_string_pretty(&val)?;
            validate_privacy_text(&out_cfg)?;
            fs::write(args.out.join(fname), out_cfg)?;
        } else {
            fs::copy(&path, args.out.join(fname))?;
        }
    }

    let report = FuseTernaryMlxReport {
        schema_version: FUSE_TERNARY_RECEIPT_SCHEMA.to_string(),
        organization: CANONICAL_ORGANIZATION.to_string(),
        url: CANONICAL_URL.to_string(),
        group_size: args.group_size,
        shards_written: base_shards.len(),
        dense_fused,
        routed_fused,
        routed_repacked,
        routed_verified_copied,
        experts_updated,
        q3_count,
        trit_flips,
        total_trits_checked,
        max_err_vs_ternary,
        non_finite_count,
        header_64b_aligned_shards,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    };
    let receipt_txt = serde_json::to_string_pretty(&report)?;
    validate_privacy_text(&receipt_txt)?;
    fs::write(args.out.join("fuse_ternary_receipt.json"), &receipt_txt)?;
    println!("{receipt_txt}");
    Ok(report)
}

pub fn run_merge_gguf(args: &MergeGgufArgs) -> Result<()> {
    let t0 = Instant::now();
    if let Some(ref gguf_in) = args.gguf {
        let report =
            hanzo_train::merge::merge(gguf_in, &args.base, &args.adapter, &args.out, args.bind)?;
        let out = json!({
            "mode": "gguf",
            "organization": CANONICAL_ORGANIZATION,
            "url": CANONICAL_URL,
            "merged_tensors": report.tensors,
            "elapsed_secs": t0.elapsed().as_secs_f64(),
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }

    let experts = match args.experts.trim().to_ascii_lowercase().as_str() {
        "bf16" => Experts::Bf16,
        "nvfp4" => Experts::Nvfp4,
        other => bail!("unsupported --experts '{other}' (expected bf16|nvfp4)"),
    };
    let shards = discover_safetensors_shards(&args.base)?;
    let adapter = Adapter::load(&args.adapter, &Device::Cpu)?;
    let report = merge_out(&args.base, &shards, &adapter, &args.out, experts)?;
    let out = json!({
        "mode": "safetensors",
        "organization": CANONICAL_ORGANIZATION,
        "url": CANONICAL_URL,
        "shards_written": report.shards.len(),
        "merged": report.merged,
        "dequantized": report.dequantized,
        "copied": report.copied,
        "requantized": report.requantized,
        "unmatched": report.unmatched,
        "elapsed_secs": t0.elapsed().as_secs_f64(),
    });
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

pub fn run_cli() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::CaptureTeacher(args) => run_capture_teacher(&args),
        Commands::Recover(args) => run_recover(&args),
        Commands::MergeGguf(args) => run_merge_gguf(&args),
        Commands::FuseTernaryMlx(args) => {
            let _ = run_fuse_ternary_mlx(&args)?;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::quantized_zen7::tests::tiny_model;
    use crate::models::zen7_config::tests::tiny_config;

    #[test]
    fn test_privacy_guard_and_layer_range_parser() {
        assert!(validate_privacy_text("Hanzo AI, Inc. · San Francisco, CA — CEO Antje Worring").is_ok());
        assert!(validate_privacy_text("Founding CTO Zach Kelling — https://hanzo.ai").is_ok());
        let synthetic_street = format!("{} {} {}", 100, "Example", "Avenue");
        let synthetic_suite = format!("{} {}", "Suite", 100);
        let synthetic_postal = format!("San Francisco, CA {:05}", 12345);
        assert!(validate_privacy_text(&synthetic_street).is_err());
        assert!(validate_privacy_text(&synthetic_suite).is_err());
        assert!(validate_privacy_text(&synthetic_postal).is_err());
        assert!(validate_privacy_text("Co-CEO of Hanzo").is_err());

        assert_eq!(parse_layer_range("0..=39").unwrap(), 0..=39);
        assert_eq!(parse_layer_range("24..36").unwrap(), 24..=35);
        assert_eq!(parse_layer_range("12").unwrap(), 12..=12);
        assert!(parse_layer_range("30..=10").is_err());
    }

    #[test]
    fn test_extract_top_k_and_exact_kl_zero_at_identity() -> Result<()> {
        let logits_vec = vec![-2.0f32, 0.5, 3.0, -1.0, 1.5, 0.0];
        let logits_t = Tensor::from_slice(&logits_vec, (1, 1, 6), &Device::Cpu)?;
        let lp = hanzo_nn::ops::log_softmax(&logits_t.squeeze(0)?, D::Minus1)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let (ids, lps) = extract_top_k_from_log_probs(&lp, 4);
        assert_eq!(ids.len(), 4);
        assert_eq!(ids[0], 2); // max logit is index 2 (3.0)
        assert_eq!(ids[1], 4); // second max is index 4 (1.5)

        let ex = LoadedTeacherExample {
            meta: CachedExampleMeta {
                index: 0,
                id: "t0".into(),
                category: "unit".into(),
                prompt: "p".into(),
                completion: "c".into(),
                ids: vec![1, 2],
                prompt_len: 1,
                learned_len: 1,
                top_k: 4,
                topk_ids_key: String::new(),
                topk_log_probs_key: String::new(),
                use_kl: true,
            },
            example: Example {
                ids: vec![1, 2],
                learn: vec![false, true],
            },
            target_positions: vec![0],
            target_ids: vec![2],
            topk_ids: ids,
            topk_log_probs: lps,
            top_k: 4,
        };

        // Self-KL on full support (K = vocab = 6) must be ~0.0; on top-4 is tiny and strictly smaller than perturbed!
        let (_, ce_same, kl_same) = qat_example_loss(&logits_t, &ex, 1.0, 2.0, 1.0)?;
        let perturbed = Tensor::from_slice(&[2.0f32, -1.0, -2.5, 1.0, -0.5, 0.0], (1, 1, 6), &Device::Cpu)?;
        let (_, ce_diff, kl_diff) = qat_example_loss(&perturbed, &ex, 1.0, 2.0, 1.0)?;
        assert!(ce_same < ce_diff);
        assert!(kl_same < kl_diff, "expected kl_same ({kl_same}) < kl_diff ({kl_diff})");
        Ok(())
    }

    #[test]
    fn test_end_to_end_tiny_zen7_qat_recovery_and_delta_export() -> Result<()> {
        let dev = Device::Cpu;
        let (teacher, _, _tdir) = tiny_model(&dev, DType::F32)?;

        // Build 2 synthetic teacher sequences and capture top-8 teacher log-probs
        let seqs: Vec<(Vec<u32>, Vec<u32>)> = vec![
            (vec![1, 5, 9], vec![3, 7, 2]),
            (vec![2, 6, 4], vec![8, 1, 5]),
        ];
        let mut cached = Vec::new();
        for (idx, (p, c)) in seqs.iter().enumerate() {
            let mut full = p.clone();
            full.extend_from_slice(c);
            let target_positions: Vec<u32> = (p.len()..full.len()).map(|t| (t - 1) as u32).collect();
            let ids_t = Tensor::new(full.as_slice(), &dev)?.unsqueeze(0)?;
            let logits = teacher.forward_train(&ids_t)?;
            let pos_t = Tensor::new(target_positions.as_slice(), &dev)?;
            let picked = logits.squeeze(0)?.to_dtype(DType::F32)?.index_select(&pos_t, 0)?;
            let lp = hanzo_nn::ops::log_softmax(&picked, D::Minus1)?;
            let (m, vocab) = lp.dims2()?;
            let flat = lp.flatten_all()?.to_vec1::<f32>()?;
            let k = 8.min(vocab);
            let mut top_ids = Vec::with_capacity(m * k);
            let mut top_lps = Vec::with_capacity(m * k);
            for r in 0..m {
                let (ti, tl) = extract_top_k_from_log_probs(&flat[r * vocab..(r + 1) * vocab], k);
                top_ids.extend_from_slice(&ti);
                top_lps.extend_from_slice(&tl);
            }
            let mut learn = vec![false; full.len()];
            for f in learn.iter_mut().skip(p.len()) {
                *f = true;
            }
            cached.push(LoadedTeacherExample {
                meta: CachedExampleMeta {
                    index: idx,
                    id: format!("ex_{idx}"),
                    category: "unit".into(),
                    prompt: "p".into(),
                    completion: "c".into(),
                    ids: full.clone(),
                    prompt_len: p.len(),
                    learned_len: c.len(),
                    top_k: k,
                    topk_ids_key: format!("ex_{idx}.topk_ids"),
                    topk_log_probs_key: format!("ex_{idx}.topk_log_probs"),
                    use_kl: true,
                },
                example: Example { ids: full, learn },
                target_positions,
                target_ids: c.clone(),
                topk_ids: top_ids,
                topk_log_probs: top_lps,
                top_k: k,
            });
        }

        // Load student inside Training (attention + shared + linear_attn_out, routed = false!)
        let spec = LoraSpec {
            rank: 2,
            alpha: 4.0,
            layers: 0..=3,
            attention: true,
            shared: true,
            routed: false,
        };
        let train = Training::new(spec, tiny_config().text().num_experts, dev.clone())
            .with_linear_attn_out(true)
            .with_base_norms(true);
        let (student, _, _sdir) = train.load(|| tiny_model(&dev, DType::F32))?;
        let adapter = train.adapter();
        let base_norms = train.base_norms();
        assert!(!adapter.modules.is_empty());
        assert!(!base_norms.is_empty());
        assert!(
            adapter.modules.keys().all(|k| !k.contains("switch_mlp")),
            "routed=false must never wrap switch_mlp"
        );

        let metrics = run_qat_training_loop(
            &student,
            &adapter,
            &base_norms,
            &cached,
            8,
            2,
            Schedule {
                peak: 5e-3,
                floor: 1e-3,
                warmup: 2,
                total: 8,
            },
            0.0,
            1.0,
            1.0,
            2.0,
            1.5,
            0.25,
            true,
            42,
        )?;
        assert!(
            metrics.final_total_loss < metrics.initial_total_loss,
            "expected QAT loss decrease: {:.4} -> {:.4}",
            metrics.initial_total_loss,
            metrics.final_total_loss
        );

        // Verify delta_f32.safetensors export + Adapter save/load roundtrip
        let tmp = tempfile::tempdir()?;
        let delta_path = tmp.path().join("delta_f32.safetensors");
        let (exported, max_abs) =
            export_adapter_delta_f32(&adapter, &delta_path, "model.", false)?;
        assert_eq!(exported, adapter.modules.len());
        assert!(max_abs > 0.0 && max_abs.is_finite());

        let loaded_deltas = hanzo_ml::safetensors::load(&delta_path, &Device::Cpu)?;
        assert_eq!(loaded_deltas.len(), adapter.modules.len());
        assert!(loaded_deltas
            .keys()
            .all(|k| k.starts_with("model.layers.") && k.ends_with(".weight") && !k.contains("switch_mlp")));

        adapter.save(tmp.path(), "zen7-tiny")?;
        let reloaded = Adapter::load(tmp.path(), &dev)?;
        assert_eq!(reloaded.modules.len(), adapter.modules.len());
        Ok(())
    }

    #[test]
    fn test_optimal_ternary_solver_provably_globally_optimal() {
        let cases: Vec<Vec<f32>> = vec![
            vec![0.0; 8],
            vec![10.0, 0.05, -0.05, 0.02, -0.01, 0.0, 0.03, -0.04],
            vec![1.0, -0.6, 0.55, -0.52, 0.1, -0.08, 0.02, 0.0],
            vec![-3.2, 2.7, -1.9, 1.5, -0.8, 0.6, -0.4, 0.15],
            vec![0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55],
        ];
        for w in &cases {
            let n = w.len();
            let mut trits = vec![0i8; n];
            let d = solve_optimal_ternary_group(w, &mut trits);
            let solver_err: f64 = w
                .iter()
                .zip(&trits)
                .map(|(&wi, &q)| {
                    let diff = (wi as f64) - (d as f64) * (q as f64);
                    diff * diff
                })
                .sum();

            // Brute-force all 3^8 = 6561 ternary vectors with optimal continuous d = (w.q)/(q.q)
            let mut best_err = f64::INFINITY;
            let total = 3usize.pow(n as u32);
            for mask in 0..total {
                let mut m = mask;
                let mut dot = 0.0f64;
                let mut nnz = 0usize;
                let mut qv = [0i8; 8];
                for i in 0..n {
                    let q = (m % 3) as i8 - 1;
                    m /= 3;
                    qv[i] = q;
                    dot += (w[i] as f64) * (q as f64);
                    if q != 0 {
                        nnz += 1;
                    }
                }
                let d_opt = if nnz > 0 { (dot / (nnz as f64)).max(0.0) } else { 0.0 };
                let err: f64 = (0..n)
                    .map(|i| {
                        let diff = (w[i] as f64) - d_opt * (qv[i] as f64);
                        diff * diff
                    })
                    .sum();
                if err < best_err {
                    best_err = err;
                }
            }
            assert!(
                solver_err <= best_err + 1e-5,
                "solver not globally optimal on {w:?}: solver_err={solver_err} vs brute_best={best_err}"
            );
        }
    }

    #[test]
    fn test_routed_ste_ternary_forward_exact_trits_and_gradients_flow() -> Result<()> {
        use crate::models::zen7_lora::{
            quantize_ternary_optimal_2d, Factors, LoraQuant, RoutedSteMode,
        };
        use hanzo_quant::{AfqLayer, QuantMethod, QuantMethodConfig, UnquantLinear};

        let dev = Device::Cpu;
        // Case A: real AFQ-2 exact ternary 4-expert bank (group_size = 64)
        let (e_cnt, out_dim, in_dim, rank) = (4usize, 16usize, 64usize, 4usize);
        let mut all_p = Vec::new();
        let mut all_s = Vec::new();
        let mut all_b = Vec::new();
        for e in 0..e_cnt {
            let w_raw: Vec<f32> = (0..(out_dim * in_dim))
                .map(|i| (((i * 13 + e * 29) % 37) as f32 - 18.0) * 0.07)
                .collect();
            let (p, s, b, st) =
                pack_exact_ternary_afq2_expert(&w_raw, out_dim, in_dim, 64, DType::BF16, None)?;
            assert_eq!(st.q3_count, 0);
            all_p.extend_from_slice(&p);
            all_s.extend_from_slice(&s);
            all_b.extend_from_slice(&b);
        }
        let wq = Tensor::from_vec(all_p, (e_cnt, out_dim, in_dim / 16), &dev)?;
        let sc = Tensor::from_vec(all_s, (e_cnt, out_dim, in_dim / 64), &dev)?.to_dtype(DType::BF16)?;
        let bi = Tensor::from_vec(all_b, (e_cnt, out_dim, in_dim / 64), &dev)?.to_dtype(DType::BF16)?;
        let afq_base: Arc<dyn hanzo_quant::QuantMethod> =
            AfqLayer::from_parts(wq, sc, bi, None, 2, 64)?;
        assert!(afq_base.supports_single_expert_dequant());

        let a_init = Tensor::randn(0f32, 0.2, (e_cnt, rank, in_dim), &dev)?;
        let b_init = Tensor::randn(0f32, 0.2, (e_cnt, out_dim, rank), &dev)?;
        let factors = Factors::from_tensors(&a_init, &b_init)?;
        let scale = 2.0f64;
        let ste_layer = LoraQuant::new_with_routed_ste(
            afq_base.clone(),
            factors.clone(),
            scale,
            RoutedSteMode::Afq2,
            64,
        );

        // Route tokens to experts {0, 2} only (leave experts {1, 3} inactive)
        let ids = Tensor::new(&[[0u32, 2], [2, 0], [0, 0]], &dev)?;
        let x = Var::from_tensor(&Tensor::randn(0f32, 1.0, (3, 1, in_dim), &dev)?)?;
        let y = ste_layer.gather_forward(x.as_tensor(), &ids)?;

        // Verify forward equals exact discrete ternary rows @ Q_ternary(W_base_e + scale * B_e @ A_e)^T
        let y_vals = y.flatten_all()?.to_vec1::<f32>()?;
        let mut ref_vals = Vec::with_capacity(y_vals.len());
        for (t, pair) in [[0usize, 2], [2, 0], [0, 0]].iter().enumerate() {
            let xt = x.as_tensor().get(t)?.get(0)?.unsqueeze(0)?;
            for &e in pair {
                let w_e = afq_base.dequantize_expert(e)?.to_dtype(DType::F32)?;
                let delta_e = (factors.b.as_tensor().get(e)?.matmul(&factors.a.as_tensor().get(e)?)? * scale)?;
                let w_eff = (w_e + delta_e)?;
                let w_q = quantize_ternary_optimal_2d(&w_eff, 64)?;
                // Verify w_q has exact {-d, 0, +d} per group of 64
                let wqv = w_q.flatten_all()?.to_vec1::<f32>()?;
                for grp in wqv.chunks_exact(64) {
                    let d = grp.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                    for &v in grp {
                        let err = (v.abs() - d).abs().min(v.abs());
                        assert!(err < 1e-6, "STE weight not exact ternary: v={v}, d={d}");
                    }
                }
                let ye = xt.matmul(&w_q.t()?)?.flatten_all()?.to_vec1::<f32>()?;
                ref_vals.extend_from_slice(&ye);
            }
        }
        for (got, want) in y_vals.iter().zip(&ref_vals) {
            assert!(
                (got - want).abs() < 1e-4,
                "STE forward mismatch: got={got} vs want={want}"
            );
        }

        // Verify non-zero finite gradients flow to A, B (active experts) and x, and 0 to inactive experts
        let loss = y.sqr()?.sum_all()?;
        let grads = loss.backward()?;
        let ga = grads
            .get(factors.a.as_tensor())
            .expect("STE grad_A missing")
            .to_dtype(DType::F32)?;
        let gb = grads
            .get(factors.b.as_tensor())
            .expect("STE grad_B missing")
            .to_dtype(DType::F32)?;
        let gx = grads
            .get(x.as_tensor())
            .expect("STE grad_x missing")
            .to_dtype(DType::F32)?;

        for (label, g) in [("grad_A", &ga), ("grad_B", &gb), ("grad_x", &gx)] {
            let v = g.flatten_all()?.to_vec1::<f32>()?;
            assert!(v.iter().all(|x| x.is_finite()), "{label} has non-finite entries");
            let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!(norm > 1e-4, "{label} norm unexpectedly near zero: {norm}");
        }
        // Inactive expert 1 and 3 must have strictly zero gradient
        for inactive in [1usize, 3] {
            let na: f32 = ga.get(inactive)?.abs()?.max_all()?.to_scalar::<f32>()?;
            let nb: f32 = gb.get(inactive)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert_eq!(na, 0.0, "inactive expert {inactive} got non-zero grad_A");
            assert_eq!(nb, 0.0, "inactive expert {inactive} got non-zero grad_B");
        }

        // Case B: PTQ1_0 ternary STE (group_size = 128) on UnquantLinear 3D bank
        let w_dense = Tensor::randn(0f32, 0.5, (2, 8, 128), &dev)?;
        let uq_base: Arc<dyn hanzo_quant::QuantMethod> = Arc::new(UnquantLinear::new(
            QuantMethodConfig::Unquantized(hanzo_nn::Linear::new(w_dense, None)),
        )?);
        let f2 = Factors::from_tensors(
            &Tensor::randn(0f32, 0.1, (2, 4, 128), &dev)?,
            &Tensor::randn(0f32, 0.1, (2, 8, 4), &dev)?,
        )?;
        let ste_ptq1 = LoraQuant::new_with_routed_ste(
            uq_base,
            f2.clone(),
            1.5,
            RoutedSteMode::Ternary,
            128,
        );
        let ids2 = Tensor::new(&[[0u32, 1]], &dev)?;
        let x2 = Tensor::randn(0f32, 1.0, (1, 1, 128), &dev)?;
        let y2 = ste_ptq1.gather_forward(&x2, &ids2)?;
        let grads2 = y2.sqr()?.sum_all()?.backward()?;
        let ga2 = grads2
            .get(f2.a.as_tensor())
            .expect("PTQ1_0 STE grad_A missing")
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        let gb2 = grads2
            .get(f2.b.as_tensor())
            .expect("PTQ1_0 STE grad_B missing")
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(ga2 > 0.0 && ga2.is_finite());
        assert!(gb2 > 0.0 && gb2.is_finite());
        Ok(())
    }

    #[test]
    fn test_end_to_end_tiny_zen7_routed_ste_qat_recovery() -> Result<()> {
        let dev = Device::Cpu;
        let (teacher, _, _tdir) = tiny_model(&dev, DType::F32)?;

        let seqs: Vec<(Vec<u32>, Vec<u32>)> = vec![
            (vec![1, 5, 9], vec![3, 7, 2]),
            (vec![2, 6, 4], vec![8, 1, 5]),
        ];
        let mut cached = Vec::new();
        for (idx, (p, c)) in seqs.iter().enumerate() {
            let mut full = p.clone();
            full.extend_from_slice(c);
            let target_positions: Vec<u32> =
                (p.len()..full.len()).map(|t| (t - 1) as u32).collect();
            let ids_t = Tensor::new(full.as_slice(), &dev)?.unsqueeze(0)?;
            let logits = teacher.forward_train(&ids_t)?;
            let pos_t = Tensor::new(target_positions.as_slice(), &dev)?;
            let picked = logits
                .squeeze(0)?
                .to_dtype(DType::F32)?
                .index_select(&pos_t, 0)?;
            let lp = hanzo_nn::ops::log_softmax(&picked, D::Minus1)?;
            let (m, vocab) = lp.dims2()?;
            let flat = lp.flatten_all()?.to_vec1::<f32>()?;
            let k = 8.min(vocab);
            let mut top_ids = Vec::with_capacity(m * k);
            let mut top_lps = Vec::with_capacity(m * k);
            for r in 0..m {
                let (ti, tl) = extract_top_k_from_log_probs(&flat[r * vocab..(r + 1) * vocab], k);
                top_ids.extend_from_slice(&ti);
                top_lps.extend_from_slice(&tl);
            }
            let mut learn = vec![false; full.len()];
            for f in learn.iter_mut().skip(p.len()) {
                *f = true;
            }
            cached.push(LoadedTeacherExample {
                meta: CachedExampleMeta {
                    index: idx,
                    id: format!("ex_{idx}"),
                    category: "unit".into(),
                    prompt: "p".into(),
                    completion: "c".into(),
                    ids: full.clone(),
                    prompt_len: p.len(),
                    learned_len: c.len(),
                    top_k: k,
                    topk_ids_key: format!("ex_{idx}.topk_ids"),
                    topk_log_probs_key: format!("ex_{idx}.topk_log_probs"),
                    use_kl: true,
                },
                example: Example { ids: full, learn },
                target_positions,
                target_ids: c.clone(),
                topk_ids: top_ids,
                topk_log_probs: top_lps,
                top_k: k,
            });
        }

        // Dense layers 0..=3 rank=4, Routed STE layers 1..=2 rank=2 alpha=6.0 (distinct scale!)
        let spec = LoraSpec {
            rank: 4,
            alpha: 8.0,
            layers: 0..=3,
            attention: true,
            shared: true,
            routed: true,
        };
        let train = Training::new(spec, tiny_config().text().num_experts, dev.clone())
            .with_linear_attn_out(true)
            .with_base_norms(true)
            .with_routed_layers(Some(1..=2))
            .with_routed_rank(Some(2))
            .with_routed_alpha(Some(6.0))
            .with_routed_ste(RoutedSteMode::Afq2, 0);
        let (student, _, _sdir) = train.load(|| tiny_model(&dev, DType::F32))?;
        let adapter = train.adapter();
        let base_norms = train.base_norms();

        let routed_keys: Vec<&String> = adapter
            .modules
            .iter()
            .filter(|(_, f)| f.experts().is_some())
            .map(|(k, _)| k)
            .collect();
        assert_eq!(routed_keys.len(), 6, "expected 2 layers x 3 switch_mlp projs");
        for rk in &routed_keys {
            assert!(
                rk.starts_with("layers.1.") || rk.starts_with("layers.2."),
                "routed key {rk} outside routed_layers 1..=2"
            );
            let f = &adapter.modules[*rk];
            assert_eq!(f.a.dims()[1], 2, "expected routed rank 2");
            assert!((adapter.module_scale(f) - 3.0).abs() < 1e-9);
        }

        let metrics = run_qat_training_loop(
            &student,
            &adapter,
            &base_norms,
            &cached,
            6,
            2,
            Schedule {
                peak: 5e-3,
                floor: 1e-3,
                warmup: 1,
                total: 6,
            },
            0.0,
            1.0,
            1.0,
            2.0,
            1.5,
            0.25,
            true,
            123,
        )?;
        assert!(
            metrics.final_total_loss < metrics.initial_total_loss,
            "expected routed STE QAT loss decrease: {:.4} -> {:.4}",
            metrics.initial_total_loss,
            metrics.final_total_loss
        );

        let tmp = tempfile::tempdir()?;
        let delta_path = tmp.path().join("delta_f32.safetensors");
        let (dense_exported, _) =
            export_adapter_dense_delta_f32(&adapter, &delta_path, "model.")?;
        assert_eq!(dense_exported, adapter.modules.len() - routed_keys.len());
        let loaded_deltas = hanzo_ml::safetensors::load(&delta_path, &Device::Cpu)?;
        assert!(loaded_deltas.keys().all(|k| !k.contains("switch_mlp")));

        adapter.save(tmp.path(), "zen7-tiny-ste")?;
        let reloaded = Adapter::load(tmp.path(), &dev)?;
        assert_eq!(reloaded.modules.len(), adapter.modules.len());
        for rk in &routed_keys {
            assert!(
                (reloaded.module_scale(&reloaded.modules[*rk]) - 3.0).abs() < 1e-9,
                "routed scale did not roundtrip for {rk}"
            );
        }
        Ok(())
    }

    #[test]
    fn test_fuse_ternary_mlx_synthetic_multi_expert_afq2_and_afq8() -> Result<()> {
        let dev = Device::Cpu;
        let (e_cnt, out_dim, in_dim, rank, gs) = (4usize, 32usize, 128usize, 4usize, 64usize);

        for is_afq8_base in [false, true] {
            let tmp = tempfile::tempdir()?;
            let base_dir = tmp.path().join("base");
            let adapter_dir = tmp.path().join("adapter");
            let out_dir = tmp.path().join("fused");
            fs::create_dir_all(&base_dir)?;
            fs::create_dir_all(&adapter_dir)?;

            // Build synthetic base checkpoint with:
            // - 1 updated routed switch_mlp.gate_proj (AFQ-2 or AFQ-8)
            // - 1 untouched routed switch_mlp.up_proj (AFQ-2 or AFQ-8)
            // - 1 dense AFQ-8 self_attn.q_proj
            // - 1 dense unquantized BF16 mlp.shared_expert.down_proj
            let mut shard: HashMap<String, Tensor> = HashMap::new();
            let mut base_gate_f32: Vec<Vec<f32>> = Vec::new();
            if is_afq8_base {
                let mut gate_all = Vec::with_capacity(e_cnt * out_dim * in_dim);
                let mut up_all = Vec::with_capacity(e_cnt * out_dim * in_dim);
                for e in 0..e_cnt {
                    let g: Vec<f32> = (0..(out_dim * in_dim))
                        .map(|i| (((i * 7 + e * 31) % 41) as f32 - 20.0) * 0.04)
                        .collect();
                    let u: Vec<f32> = (0..(out_dim * in_dim))
                        .map(|i| (((i * 11 + e * 17) % 29) as f32 - 14.0) * 0.05)
                        .collect();
                    gate_all.extend_from_slice(&g);
                    up_all.extend_from_slice(&u);
                }
                let g_t = Tensor::from_vec(gate_all, (e_cnt, out_dim, in_dim), &dev)?
                    .to_dtype(DType::BF16)?;
                let (gwq, gsc, gbi) = afq_quantize_op(&g_t, AfqGroupSize::Med, AfqBits::Eight)?;
                // Record exact dequantized base per expert for verification
                for e in 0..e_cnt {
                    let deq = afq_dequantize_op(
                        &gwq.get(e)?.contiguous()?,
                        &gsc.get(e)?.contiguous()?,
                        &gbi.get(e)?.contiguous()?,
                        AfqGroupSize::Med,
                        AfqBits::Eight,
                    )?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                    base_gate_f32.push(deq);
                }
                shard.insert("model.layers.16.mlp.switch_mlp.gate_proj.weight".into(), gwq);
                shard.insert("model.layers.16.mlp.switch_mlp.gate_proj.scales".into(), gsc);
                shard.insert("model.layers.16.mlp.switch_mlp.gate_proj.biases".into(), gbi);

                let u_t = Tensor::from_vec(up_all, (e_cnt, out_dim, in_dim), &dev)?
                    .to_dtype(DType::BF16)?;
                let (uwq, usc, ubi) = afq_quantize_op(&u_t, AfqGroupSize::Med, AfqBits::Eight)?;
                shard.insert("model.layers.16.mlp.switch_mlp.up_proj.weight".into(), uwq);
                shard.insert("model.layers.16.mlp.switch_mlp.up_proj.scales".into(), usc);
                shard.insert("model.layers.16.mlp.switch_mlp.up_proj.biases".into(), ubi);
            } else {
                let mut gp = Vec::new();
                let mut gs_v = Vec::new();
                let mut gb_v = Vec::new();
                let mut up = Vec::new();
                let mut us_v = Vec::new();
                let mut ub_v = Vec::new();
                for e in 0..e_cnt {
                    let g: Vec<f32> = (0..(out_dim * in_dim))
                        .map(|i| (((i * 7 + e * 31) % 41) as f32 - 20.0) * 0.04)
                        .collect();
                    let (p, s, b, _) =
                        pack_exact_ternary_afq2_expert(&g, out_dim, in_dim, gs, DType::BF16, None)?;
                    let wq_e = Tensor::from_vec(p.clone(), (out_dim, in_dim / 16), &dev)?;
                    let sc_e = Tensor::from_vec(s.clone(), (out_dim, in_dim / gs), &dev)?
                        .to_dtype(DType::BF16)?;
                    let bi_e = Tensor::from_vec(b.clone(), (out_dim, in_dim / gs), &dev)?
                        .to_dtype(DType::BF16)?;
                    let deq = afq_dequantize_op(&wq_e, &sc_e, &bi_e, AfqGroupSize::Med, AfqBits::Two)?
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    base_gate_f32.push(deq);
                    gp.extend_from_slice(&p);
                    gs_v.extend_from_slice(&s);
                    gb_v.extend_from_slice(&b);

                    let u: Vec<f32> = (0..(out_dim * in_dim))
                        .map(|i| (((i * 11 + e * 17) % 29) as f32 - 14.0) * 0.05)
                        .collect();
                    let (pu, su, bu, _) =
                        pack_exact_ternary_afq2_expert(&u, out_dim, in_dim, gs, DType::BF16, None)?;
                    up.extend_from_slice(&pu);
                    us_v.extend_from_slice(&su);
                    ub_v.extend_from_slice(&bu);
                }
                shard.insert(
                    "model.layers.16.mlp.switch_mlp.gate_proj.weight".into(),
                    Tensor::from_vec(gp, (e_cnt, out_dim, in_dim / 16), &dev)?,
                );
                shard.insert(
                    "model.layers.16.mlp.switch_mlp.gate_proj.scales".into(),
                    Tensor::from_vec(gs_v, (e_cnt, out_dim, in_dim / gs), &dev)?
                        .to_dtype(DType::BF16)?,
                );
                shard.insert(
                    "model.layers.16.mlp.switch_mlp.gate_proj.biases".into(),
                    Tensor::from_vec(gb_v, (e_cnt, out_dim, in_dim / gs), &dev)?
                        .to_dtype(DType::BF16)?,
                );
                shard.insert(
                    "model.layers.16.mlp.switch_mlp.up_proj.weight".into(),
                    Tensor::from_vec(up, (e_cnt, out_dim, in_dim / 16), &dev)?,
                );
                shard.insert(
                    "model.layers.16.mlp.switch_mlp.up_proj.scales".into(),
                    Tensor::from_vec(us_v, (e_cnt, out_dim, in_dim / gs), &dev)?
                        .to_dtype(DType::BF16)?,
                );
                shard.insert(
                    "model.layers.16.mlp.switch_mlp.up_proj.biases".into(),
                    Tensor::from_vec(ub_v, (e_cnt, out_dim, in_dim / gs), &dev)?
                        .to_dtype(DType::BF16)?,
                );
            }

            // Dense AFQ-8 projection + dense unquantized BF16 projection
            let q_dense = Tensor::randn(0f32, 0.3, (out_dim, in_dim), &dev)?.to_dtype(DType::BF16)?;
            let (qwq, qsc, qbi) = afq_quantize_op(&q_dense, AfqGroupSize::Med, AfqBits::Eight)?;
            shard.insert("model.layers.16.self_attn.q_proj.weight".into(), qwq);
            shard.insert("model.layers.16.self_attn.q_proj.scales".into(), qsc);
            shard.insert("model.layers.16.self_attn.q_proj.biases".into(), qbi);

            let shared_down =
                Tensor::randn(0f32, 0.2, (out_dim, in_dim), &dev)?.to_dtype(DType::BF16)?;
            shard.insert(
                "model.layers.16.mlp.shared_expert.down_proj.weight".into(),
                shared_down.clone(),
            );

            let shard_name = "model-00001-of-00001.safetensors";
            save_safetensors_aligned_atomic(&shard, &base_dir.join(shard_name))?;
            let wm: BTreeMap<String, String> = shard
                .keys()
                .map(|k| (k.clone(), shard_name.to_string()))
                .collect();
            fs::write(
                base_dir.join("model.safetensors.index.json"),
                serde_json::to_string_pretty(&json!({"metadata": {}, "weight_map": wm}))?,
            )?;
            let q_bits_cfg = if is_afq8_base { 8 } else { 2 };
            let cfg_json = json!({
                "quantization": {
                    "bits": 8,
                    "group_size": 64,
                    "model.layers.16.mlp.switch_mlp.gate_proj": {"bits": q_bits_cfg, "group_size": 64},
                    "model.layers.16.mlp.switch_mlp.up_proj": {"bits": q_bits_cfg, "group_size": 64},
                    "model.layers.16.mlp.shared_expert.down_proj": false,
                },
                "quantization_config": {
                    "bits": 8,
                    "group_size": 64,
                    "model.layers.16.mlp.switch_mlp.gate_proj": {"bits": q_bits_cfg, "group_size": 64},
                    "model.layers.16.mlp.switch_mlp.up_proj": {"bits": q_bits_cfg, "group_size": 64},
                    "model.layers.16.mlp.shared_expert.down_proj": false,
                }
            });
            fs::write(
                base_dir.join("config.json"),
                serde_json::to_string_pretty(&cfg_json)?,
            )?;

            // Exported dense delta_f32.safetensors (2 dense layers)
            let delta_path = tmp.path().join("delta_f32.safetensors");
            let delta_q = Tensor::randn(0f32, 0.05, (out_dim, in_dim), &dev)?;
            let delta_sd = Tensor::randn(0f32, 0.05, (out_dim, in_dim), &dev)?;
            let mut deltas_map = HashMap::new();
            deltas_map.insert(
                "model.layers.16.self_attn.q_proj.weight".to_string(),
                delta_q.clone(),
            );
            deltas_map.insert(
                "model.layers.16.mlp.shared_expert.down_proj.weight".to_string(),
                delta_sd.clone(),
            );
            hanzo_ml::safetensors::save(&deltas_map, &delta_path)?;

            // Routed LoRA adapter on layers.16.mlp.switch_mlp.gate_proj with large enough delta
            // to guarantee trit flips!
            let a_vals: Vec<f32> = (0..(e_cnt * rank * in_dim))
                .map(|i| (((i * 5 + 3) % 19) as f32 - 9.0) * 0.15)
                .collect();
            let b_vals: Vec<f32> = (0..(e_cnt * out_dim * rank))
                .map(|i| (((i * 7 + 1) % 17) as f32 - 8.0) * 0.15)
                .collect();
            let a_t = Tensor::from_vec(a_vals, (e_cnt, rank, in_dim), &dev)?.to_dtype(DType::BF16)?;
            let b_t = Tensor::from_vec(b_vals, (e_cnt, out_dim, rank), &dev)?.to_dtype(DType::BF16)?;
            let mut ad_map = HashMap::new();
            ad_map.insert(
                "layers.16.mlp.switch_mlp.gate_proj.lora_a".to_string(),
                a_t.clone(),
            );
            ad_map.insert(
                "layers.16.mlp.switch_mlp.gate_proj.lora_b".to_string(),
                b_t.clone(),
            );
            hanzo_ml::safetensors::save(&ad_map, adapter_dir.join("adapters.safetensors"))?;
            fs::write(
                adapter_dir.join("adapter_config.json"),
                serde_json::to_string_pretty(&json!({
                    "adapted_layer_range": "L16..L16",
                    "lora_parameters": {"rank": 4, "scale": 2.0},
                    "routed_lora_parameters": {"rank": 4, "scale": 2.0, "adapted_layer_range": "L16..L16"}
                }))?,
            )?;

            let fuse_args = FuseTernaryMlxArgs {
                base: base_dir.clone(),
                out: out_dir.clone(),
                delta: Some(delta_path),
                adapter: Some(adapter_dir),
                group_size: gs,
                routed_scale: None,
                dense_scale: None,
                repack_all_routed: false,
            };
            let rep = run_fuse_ternary_mlx(&fuse_args)?;

            assert_eq!(rep.q3_count, 0, "MUST have strictly 0 q==3 codes");
            assert_eq!(rep.max_err_vs_ternary, 0.0, "MUST have 0.0 error vs exact ternary");
            assert_eq!(rep.non_finite_count, 0, "MUST have 0 NaN/Inf");
            assert!(rep.trit_flips > 0, "expected trit_flips > 0, got {}", rep.trit_flips);
            assert_eq!(rep.dense_fused, 2);
            assert_eq!(rep.routed_fused, 1);
            assert_eq!(rep.experts_updated, e_cnt);
            assert_eq!(rep.header_64b_aligned_shards, rep.shards_written);
            if is_afq8_base {
                assert_eq!(rep.routed_repacked, 1, "untouched 8-bit switch_mlp must be repacked to ternary AFQ-2");
            } else {
                assert_eq!(rep.routed_verified_copied, 1, "untouched AFQ-2 switch_mlp must be verified & copied");
            }

            // Independently verify 64B header alignment + safetensors::SafeTensors::deserialize
            let out_shard_path = out_dir.join(shard_name);
            let raw_bytes = fs::read(&out_shard_path)?;
            let hdr_len = u64::from_le_bytes(raw_bytes[0..8].try_into().unwrap()) as usize;
            assert_eq!((8 + hdr_len) % 64, 0, "output shard header+8 must be 64B aligned");
            let parsed_st = ::safetensors::SafeTensors::deserialize(&raw_bytes)?;
            assert!(parsed_st.tensor("model.layers.16.mlp.switch_mlp.gate_proj.weight").is_ok());

            // Verify fused gate_proj AFQ-2 dequantizes to exact ternary matching (base + scale * B @ A)
            let loaded_out = hanzo_ml::safetensors::load(&out_shard_path, &dev)?;
            let out_wq = &loaded_out["model.layers.16.mlp.switch_mlp.gate_proj.weight"];
            let out_sc = &loaded_out["model.layers.16.mlp.switch_mlp.gate_proj.scales"];
            let out_bi = &loaded_out["model.layers.16.mlp.switch_mlp.gate_proj.biases"];
            let (scan_q3, _) = scan_afq2_u32_for_q3(out_wq)?;
            assert_eq!(scan_q3, 0);

            // Exact bit-for-bit biases == -scales check
            let sc_vals = out_sc.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let bi_vals = out_bi.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            for (&s, &b) in sc_vals.iter().zip(&bi_vals) {
                assert_eq!(b, -s, "exact ternary invariant bias == -scale violated");
            }

            // Check per-expert dequant matches independent optimal ternary of (base_e + 2.0 * B_e @ A_e)
            for e in 0..e_cnt {
                let mut expected_w = base_gate_f32[e].clone();
                let delta_e = compute_routed_lora_delta_expert(&a_t, &b_t, 2.0, e, out_dim, in_dim)?;
                for (dst, &d) in expected_w.iter_mut().zip(&delta_e) {
                    *dst += d;
                }
                let (exp_p, exp_s, exp_b, exp_st) = pack_exact_ternary_afq2_expert(
                    &expected_w,
                    out_dim,
                    in_dim,
                    gs,
                    DType::BF16,
                    None,
                )?;
                assert_eq!(exp_st.q3_count, 0);
                let got_p = out_wq.get(e)?.flatten_all()?.to_vec1::<u32>()?;
                assert_eq!(got_p, exp_p, "packed ternary words mismatch on expert {e}");
                let got_deq = afq_dequantize_op(
                    &out_wq.get(e)?.contiguous()?,
                    &out_sc.get(e)?.contiguous()?,
                    &out_bi.get(e)?.contiguous()?,
                    AfqGroupSize::Med,
                    AfqBits::Two,
                )?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
                let exp_deq = afq_dequantize_op(
                    &Tensor::from_vec(exp_p, (out_dim, in_dim / 16), &dev)?,
                    &Tensor::from_vec(exp_s, (out_dim, in_dim / gs), &dev)?.to_dtype(DType::BF16)?,
                    &Tensor::from_vec(exp_b, (out_dim, in_dim / gs), &dev)?.to_dtype(DType::BF16)?,
                    AfqGroupSize::Med,
                    AfqBits::Two,
                )?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
                assert_eq!(got_deq, exp_deq);
            }

            // Check unquantized dense fused weight matches base + delta
            let got_sd = &loaded_out["model.layers.16.mlp.shared_expert.down_proj.weight"];
            let want_sd = (shared_down.to_dtype(DType::F32)? + &delta_sd)?.to_dtype(DType::BF16)?;
            let sd_err = (got_sd.to_dtype(DType::F32)? - want_sd.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert_eq!(sd_err, 0.0, "dense BF16 additive fusion must be exact");

            // Check updated index.json and config.json
            let idx_raw = fs::read_to_string(out_dir.join("model.safetensors.index.json"))?;
            let idx_val: serde_json::Value = serde_json::from_str(&idx_raw)?;
            assert_eq!(
                idx_val["weight_map"].as_object().unwrap().len(),
                loaded_out.len()
            );
            let out_cfg_raw = fs::read_to_string(out_dir.join("config.json"))?;
            let out_cfg_val: serde_json::Value = serde_json::from_str(&out_cfg_raw)?;
            assert_eq!(
                out_cfg_val["quantization"]["model.layers.16.mlp.switch_mlp.gate_proj"]["bits"],
                2
            );
            assert_eq!(
                out_cfg_val["quantization"]["model.layers.16.mlp.switch_mlp.up_proj"]["bits"],
                2
            );
        }
        Ok(())
    }
}
