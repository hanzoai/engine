//! Pure-Rust Zen 7 end-to-end Logit-KL + CE QAT recovery CLI library (`zen7-qat`).
//!
//! Three subcommands:
//! 1. `capture-teacher`: runs a high-precision canonical Zen 7 teacher (16-bit BF16 on DGX or 8-bit
//!    MLX on Apple Silicon) over a zero-leak recovery prompt corpus, optionally generates clean
//!    completions via KV-cached greedy/temperature decoding, and caches exact full-sequence top-K
//!    teacher log-probability distributions (`[M, K]`) for every learned assistant token position.
//! 2. `recover`: loads any quantized Zen 7 student (Ternary->2-Bit MLX, 4-level 2-Bit MLX, 4-Bit
//!    MLX, NVFP4, BF16, or GGUF `PTQ1_0`/`PQ2_0` + optional `--ple-gguf`) inside
//!    [`crate::models::zen7_lora::Training`], optimizes dense LoRA factors directly through the real
//!    quantized forward+backward pass (`DenseBwd` + `GatherBwd` with activation checkpointing, ZERO
//!    dense routed-expert copy in VRAM) minimizing `ce_weight * L_CE + kl_beta * L_KL` with cosine
//!    LR, fused AdamW, and relative Frobenius trust-region clamping (`--max-rel-frob`). Exports BOTH
//!    `adapters.safetensors` + `adapter_config.json` (for `zen7-qat merge-gguf` / `zen7_merge`) AND
//!    `delta_f32.safetensors` (for `hanzo-packager fuse-delta`, strictly zero routed-expert keys
//!    when `--routed false`!).
//! 3. `merge-gguf`: merges a trained adapter into a GGUF file (via `hanzo_train::merge::merge`) or
//!    into BF16/NVFP4 safetensors shards (via `zen7_merge::merge_out`).

#![deny(warnings)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use hanzo_ml::{DType, Device, Tensor, Var, D};
use hanzo_nn::optim::{adamw, ParamsAdamW, Update};
use hanzo_quant::ShardedSafeTensors;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokenizers::Tokenizer;

use crate::device_map::DummyDeviceMapper;
use crate::gguf::Content;
use crate::models::growth_sidecar::{
    discover_checkpoint_growth, identify_checkpoint, load_children_safetensors, load_growth_pilot,
    sha256_bytes, sha256_file_streaming, verify_trained_children, GrowthSidecarRuntime,
    Observations, Pilot, Plan, RankHistogramCollector, Zen8GrowthConfig, Zen8GrowthLayerConfig,
    GROWTH_CHILDREN_FILE, GROWTH_DIR_NAME, GROWTH_LAYER_END_EXCLUSIVE, GROWTH_LAYER_START,
    GROWTH_MANIFEST_FILE, GROWTH_MATERIALIZE_SCHEMA, GROWTH_PILOT_FILE, GROWTH_SCHEMA,
    GROWTH_TELEMETRY_SCHEMA, NUM_GROWTH_CHILDREN,
};
use crate::models::quantized_zen7::ModelWeights;
use crate::models::zen7_config::Config as Zen7Config;
use crate::models::zen7_lora::{
    merged_delta, Adapter, CompressedDeltaExportOptions, LoraSpec, Training,
};
use crate::models::zen7_merge::{merge_out, Experts};
use crate::models::zen7_train::{sft_loss, Example, Schedule};
use crate::paged_attention::AttentionImplementation;

pub const TEACHER_CACHE_SCHEMA: &str = "zen7-qat-teacher-cache/v1";
pub const TEACHER_HIDDEN_FILE: &str = "teacher_hidden.safetensors";
pub const QAT_RECEIPT_SCHEMA: &str = "zen7-qat-recovery-receipt/v1";
pub const DEFAULT_HEAD_CHUNK_TOKENS: usize = 64;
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
    /// Score a checkpoint on every row of a teacher cache: cross-entropy, top-1, first miss.
    Score(crate::models::zen7_score::ScoreArgs),
    /// Merge a trained adapter into a GGUF file or BF16/NVFP4 safetensors checkpoint.
    MergeGguf(MergeGgufArgs),
    /// Materialize a self-contained, hanzod-ready Zen 8 grown checkpoint directory (hardlinking immutable base shards).
    MaterializeGrowth(MaterializeGrowthArgs),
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
    /// Optional 0-indexed layer `L` (e.g. `23`) whose flushed post-layer residual streams `H_L`
    /// (`[1, seq_len, streams, hidden_size]`, exact input to layer `L + 1`) are saved as
    /// `h_start_{idx}` in `teacher_hidden.safetensors` alongside `teacher_logits.safetensors`.
    #[arg(long)]
    pub cache_hidden_layer: Option<usize>,
    /// Two-stage low-memory streaming capture (requires `--cache-hidden-layer L` and pre-supplied
    /// `completion` on every prompt; incompatible with `--force-generate`). Pass 1 loads ONLY
    /// `embed_tokens` + on-demand PLE + layers `0..=L`, writes `teacher_hidden.safetensors`, and
    /// drops the prefix model; Pass 2 loads ONLY layers `(L+1)..num_layers` + `head` + `lm_head`,
    /// streams `h_start_{idx}` from disk, and writes identical `teacher_logits.safetensors` +
    /// `manifest.json`.
    #[arg(long, default_value_t = false)]
    pub stream_capture: bool,
    /// Optional maximum number of decoder layers loaded per chunk during `--stream-capture`
    /// (`0` = default 2-pass behavior for backward compatibility). When `C > 0` (e.g. `8`),
    /// partitions `0..num_layers` into contiguous chunks of at most `C` layers with an exact
    /// chunk boundary immediately after `--cache-hidden-layer L`, streaming intermediate `H`
    /// tensors through temporary `.safetensors` files in `--out-dir` so GPU VRAM and host RAM
    /// stay bounded to a single chunk (`<= ~16 GiB` for 8 BF16 Zen 7 layers).
    #[arg(long, default_value_t = 0)]
    pub stream_chunk_layers: usize,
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
    /// Optional 0-indexed start layer `L` (e.g. `24`) for `H_{L-1}`-cached partial-layer training.
    /// Loads ONLY layers `L..num_layers` + final hyper-connection mixer + `lm_head`, skipping
    /// `embed_tokens`, the 41 GB PLE table, and frozen layers `0..L`.
    #[arg(long)]
    pub from_hidden_layer: Option<usize>,
    /// Teacher cache of the same prompts whose hidden states come from the 4-bit copy of the
    /// student. Half of the steps then start from those states and put fresh noise of the size of
    /// the 4-bit rounding on the frozen weights, so that the adapter holds in the copy too.
    #[arg(long, requires = "from_hidden_layer")]
    pub rounded_cache: Option<PathBuf>,
    /// Weights that share a scale in the 4-bit copy.
    #[arg(long, default_value_t = 64)]
    pub round_group: usize,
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
    /// Adapt routed MoE experts (`mlp.switch_mlp.*`). MUST remain `false` for exact ternary MLX!
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub routed: bool,
    /// Enable layer-by-layer activation checkpointing during backward pass.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub checkpoint: bool,
    /// Number of learned tokens processed per micro-chunk through `head` + `lm_head` + loss
    /// during activation-checkpointed QAT recovery (avoids materializing full-sequence
    /// `[1, seq_len, vocab]` logits in VRAM).
    #[arg(long, default_value_t = DEFAULT_HEAD_CHUNK_TOKENS)]
    pub head_chunk_tokens: usize,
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
    /// Optional path to write PR #92-compatible `windows.json` (`Observations`, L16..=39
    /// `[256][8]` descending-rank routing histograms collected across forward passes).
    #[arg(long)]
    pub collect_growth_windows: Option<PathBuf>,
    /// Optional Zen 8 growth pilot directory (`pilot.json` + `children.safetensors`) produced by
    /// `hanzo-evo grow-experts step`. Freezes 100% of base checkpoint weights (0 base updates),
    /// trains ONLY the 8 BF16 child expert rows on `plan.layer` after fail-closed step-0 parity
    /// (`max_abs_logit_error == 0.0`), verifies exact rollback, and exports `trained.safetensors`.
    #[arg(long)]
    pub growth_pilot: Option<PathBuf>,
    /// Output path for exported 8-child BF16 `trained.safetensors` (requires `--growth-pilot`;
    /// defaults to `<out_dir>/trained.safetensors` when `--growth-pilot` is set).
    #[arg(long)]
    pub export_growth_children: Option<PathBuf>,
    /// Optional output path for Zen 8 growth step-0 parity & child-token telemetry JSON
    /// (defaults to `<out_dir>/growth_telemetry.json` when `--growth-pilot` is set).
    #[arg(long)]
    pub growth_telemetry_out: Option<PathBuf>,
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
pub struct MaterializeGrowthArgs {
    /// Immutable canonical base Zen 7/8 checkpoint directory (never mutated).
    #[arg(long)]
    pub base: PathBuf,
    /// Growth pilot directory (`pilot.json` + seed `children.safetensors` + optional `windows.json`).
    #[arg(long)]
    pub pilot: PathBuf,
    /// Verified trained 8-child BF16 safetensors file (`trained.safetensors`).
    #[arg(long)]
    pub trained: PathBuf,
    /// Output self-contained, hanzod-ready Zen 8 grown checkpoint directory (must not exist).
    #[arg(long)]
    pub out: PathBuf,
    /// Require all 8 children to differ from their seed parent rows (default: true).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub require_all_changed: bool,
    /// Initial `enable_growth` flag written into `config.json["zen8_growth"]` (default: true).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub enable_growth: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaterializedGrowthManifest {
    pub schema: String,
    pub organization: String,
    pub url: String,
    pub base_dir: String,
    pub out_dir: String,
    pub base_sha256: String,
    pub seed_pilot_sha256: String,
    pub seed_children_sha256: String,
    pub embedded_pilot_sha256: String,
    pub trained_sha256: String,
    pub candidate_sha256: String,
    pub enable_growth: bool,
    pub plan: Plan,
    pub children_changed: [bool; NUM_GROWTH_CHILDREN],
    pub all_children_changed: bool,
    pub children_file: String,
    pub pilot_file: String,
    pub children_bytes: u64,
    pub hardlinked_shards: Vec<String>,
    pub copied_shards: Vec<String>,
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
    /// When `true`, sets effective `ce_weight = 0.0` during `recover` so this example
    /// contributes ONLY pure teacher logit-KL anchor loss (`kl_beta * L_KL`), locking
    /// identity/privacy/neutrality/abstention distributions.
    #[serde(default)]
    pub kl_lock: bool,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hidden_key: Option<String>,
    #[serde(default = "default_true")]
    pub use_kl: bool,
    #[serde(default)]
    pub kl_lock: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TeacherCacheManifest {
    pub schema_version: String,
    pub organization: String,
    pub url: String,
    pub top_k: usize,
    pub num_examples: usize,
    pub total_learned_tokens: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_hidden_layer: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hidden_start_layer: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hidden_file: Option<String>,
    pub examples: Vec<CachedExampleMeta>,
}

#[derive(Clone)]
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
    /// Optional in-memory cached post-layer residual streams `H_{L-1}`
    /// (`[1, seq_len, streams, hidden]`) used by synthetic unit tests.
    pub hidden_state: Option<Tensor>,
    /// Optional lazy memory-mapped `teacher_hidden.safetensors` handle so `recover` streams
    /// a single example's `H_{L-1}` (~8 MiB) on demand instead of pinning the entire file
    /// (~2 GiB) in host RAM.
    pub hidden_mmap: Option<Arc<hanzo_ml::safetensors::MmapedSafetensors>>,
    /// Tensor key (`h_start_{idx}`) inside `hidden_mmap`.
    pub hidden_key: Option<String>,
}

impl std::fmt::Debug for LoadedTeacherExample {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoadedTeacherExample")
            .field("meta", &self.meta)
            .field("example", &self.example)
            .field("target_positions_len", &self.target_positions.len())
            .field("target_ids_len", &self.target_ids.len())
            .field("top_k", &self.top_k)
            .field("has_hidden_state", &self.hidden_state.is_some())
            .field("has_hidden_mmap", &self.hidden_mmap.is_some())
            .field("hidden_key", &self.hidden_key)
            .finish()
    }
}

impl LoadedTeacherExample {
    /// Load this example's cached post-layer residual streams `H_{L-1}` onto `dev`.
    /// Returns `self.hidden_state` moved to `dev` if present; otherwise streams `self.hidden_key`
    /// lazily from `self.hidden_mmap` straight onto `dev`.
    pub fn load_hidden_state(&self, dev: &Device) -> Result<Tensor> {
        if let Some(ref h) = self.hidden_state {
            return Ok(h.to_device(dev)?);
        }
        if let (Some(ref mmap), Some(ref key)) = (&self.hidden_mmap, &self.hidden_key) {
            return mmap.load(key, dev).with_context(|| {
                format!(
                    "lazy-load cached hidden tensor '{key}' for example '{}'",
                    self.meta.id
                )
            });
        }
        bail!(
            "FAIL-CLOSED: cached hidden state missing for example '{}' (neither in-memory hidden_state nor lazy hidden_mmap present)",
            self.meta.id
        )
    }
}

/// Format a user prompt with Zen 7 / Qwen4 canonical `enable_thinking=false` chat template.
pub fn format_zen7_chat_prompt(system: Option<&str>, user_prompt: &str) -> String {
    let mut out = String::from("<|im_start|>system\nReasoning effort is set to off.");
    if let Some(sys) = system.map(str::trim).filter(|s| !s.is_empty()) {
        if sys.starts_with("# Tools") {
            // The persona follows the call example that closes the tool block. The block itself has
            // a sentence that starts with "You are", so that is no place to split.
            const CALL_END: &str = "</tool_call>";
            if let Some((tools_part, persona)) = sys.split_once("</tool_call>\n\n") {
                out.push_str("\n\n");
                out.push_str(tools_part);
                out.push_str(CALL_END);
                out.push_str("<|im_end|>\n<|im_start|>system\n");
                out.push_str(persona);
                out.push_str("<|im_end|>\n");
            } else {
                out.push_str("\n\n");
                out.push_str(sys);
                out.push_str("<|im_end|>\n");
            }
        } else {
            out.push_str("<|im_end|>\n<|im_start|>system\n");
            out.push_str(sys);
            out.push_str("<|im_end|>\n");
        }
    } else {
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

/// Discover only the safetensors shards required when loading layers `start_layer..num_layers`
/// plus final `hyper_connection_mixer` and `lm_head`. When `model.safetensors.index.json` is
/// present and `start_layer > 0`, shards containing only `embed_tokens`, the 41 GB PLE table,
/// or frozen layers `0..start_layer` are NEVER opened or mmap'd.
pub fn discover_safetensors_shards_for_start_layer(
    dir: &Path,
    start_layer: usize,
) -> Result<Vec<PathBuf>> {
    if start_layer == 0 {
        return discover_safetensors_shards(dir);
    }
    let idx_path = dir.join("model.safetensors.index.json");
    if idx_path.is_file() {
        let raw = fs::read_to_string(&idx_path)
            .with_context(|| format!("read {}", idx_path.display()))?;
        let val: serde_json::Value = serde_json::from_str(&raw)?;
        if let Some(wm) = val.get("weight_map").and_then(|v| v.as_object()) {
            let mut unique: BTreeSet<String> = BTreeSet::new();
            for (key, shard_val) in wm {
                let Some(shard_name) = shard_val.as_str() else {
                    continue;
                };
                let needed = key.contains("lm_head")
                    || key.contains("hyper_connection_mixer")
                    || key
                        .split_once("layers.")
                        .and_then(|(_, rest)| rest.split_once('.'))
                        .and_then(|(l_str, _)| l_str.parse::<usize>().ok())
                        .is_some_and(|l| l >= start_layer);
                if needed {
                    unique.insert(shard_name.to_string());
                }
            }
            let paths: Vec<PathBuf> = unique.into_iter().map(|s| dir.join(s)).collect();
            if !paths.is_empty() {
                return Ok(paths);
            }
        }
    }
    discover_safetensors_shards(dir)
}

/// Discover only the safetensors shards required when loading prefix layers `0..=end_layer_inclusive`
/// plus `embed_tokens` and PLE (`layers.<ple>.ple.*`). When `model.safetensors.index.json` is present,
/// shards containing only suffix layers `(end_layer_inclusive + 1)..num_layers`, `hyper_connection_mixer`,
/// or `lm_head` are NEVER opened or mmap'd.
pub fn discover_safetensors_shards_for_prefix_layers(
    dir: &Path,
    end_layer_inclusive: usize,
) -> Result<Vec<PathBuf>> {
    discover_safetensors_shards_for_layer_range(dir, 0, end_layer_inclusive, false)
}

/// Discover only the safetensors shards required when loading decoder layers
/// `start_layer..=end_layer_inclusive`, including `embed_tokens` ONLY when `start_layer == 0`
/// and `hyper_connection_mixer` / `lm_head` ONLY when `load_head` is `true`.
/// When `model.safetensors.index.json` is present, shards outside this chunk are NEVER opened
/// or mmap'd.
pub fn discover_safetensors_shards_for_layer_range(
    dir: &Path,
    start_layer: usize,
    end_layer_inclusive: usize,
    load_head: bool,
) -> Result<Vec<PathBuf>> {
    let idx_path = dir.join("model.safetensors.index.json");
    if idx_path.is_file() {
        let raw = fs::read_to_string(&idx_path)
            .with_context(|| format!("read {}", idx_path.display()))?;
        let val: serde_json::Value = serde_json::from_str(&raw)?;
        if let Some(wm) = val.get("weight_map").and_then(|v| v.as_object()) {
            let mut unique: BTreeSet<String> = BTreeSet::new();
            for (key, shard_val) in wm {
                let Some(shard_name) = shard_val.as_str() else {
                    continue;
                };
                let needed = (start_layer == 0 && key.contains("embed_tokens"))
                    || (load_head
                        && (key.contains("lm_head") || key.contains("hyper_connection_mixer")))
                    || key
                        .split_once("layers.")
                        .and_then(|(_, rest)| rest.split_once('.'))
                        .and_then(|(l_str, _)| l_str.parse::<usize>().ok())
                        .is_some_and(|l| l >= start_layer && l <= end_layer_inclusive);
                if needed {
                    unique.insert(shard_name.to_string());
                }
            }
            let paths: Vec<PathBuf> = unique.into_iter().map(|s| dir.join(s)).collect();
            if !paths.is_empty() {
                return Ok(paths);
            }
        }
    }
    discover_safetensors_shards(dir)
}

/// Validate `--from-hidden-layer` against the requested `--layers` range.
pub fn validate_from_hidden_layer_vs_range(
    from_hidden_layer: Option<usize>,
    layers: &RangeInclusive<usize>,
) -> Result<usize> {
    let Some(start) = from_hidden_layer else {
        return Ok(0);
    };
    if start == 0 {
        bail!("--from-hidden-layer must be >= 1 (omit flag for full-model training from layer 0)");
    }
    if start > *layers.start() {
        bail!(
            "FAIL-CLOSED: --from-hidden-layer {start} > --layers start {} (cannot adapt unloaded layers below {start})",
            layers.start()
        );
    }
    Ok(start)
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
    load_zen7_model_from_layer(model_path, ple_gguf, device, dtype, 0)
}

/// Load a Zen 7 `ModelWeights` starting at physical decoder layer `start_layer`.
/// When `start_layer > 0`, skips `embed_tokens`, the 41 GB PLE table, sibling `--ple-gguf`,
/// and frozen layers `0..start_layer`, loading ONLY layers `start_layer..num_layers` + `head` + `lm_head`.
pub fn load_zen7_model_from_layer(
    model_path: &Path,
    ple_gguf: Option<&Path>,
    device: &Device,
    dtype: DType,
    start_layer: usize,
) -> Result<(ModelWeights, usize, Vec<u32>)> {
    if model_path.is_file()
        && model_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        let mut files = vec![File::open(model_path)
            .with_context(|| format!("open GGUF {}", model_path.display()))?];
        if start_layer == 0 {
            if let Some(ple) = ple_gguf {
                files.push(
                    File::open(ple).with_context(|| format!("open PLE GGUF {}", ple.display()))?,
                );
            }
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
        let model = ModelWeights::from_gguf_from_layer(
            ct,
            device,
            Box::new(DummyDeviceMapper {
                nm_device: device.clone(),
            }),
            AttentionImplementation::Eager,
            dtype,
            start_layer,
        )?;
        if let Some(dir) = model_path.parent() {
            model.auto_mount_growth_from_dir(dir)?;
        }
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

    let _prefetch_guard = hanzo_quant::safetensors::MmapPrefetchSuppressGuard::enter();
    let _ple_guard = crate::models::ngram::PleNoPrefaultGuard::enter();
    let shards = discover_safetensors_shards_for_start_layer(model_path, start_layer)?;
    let vb = unsafe {
        ShardedSafeTensors::sharded(&shards, dtype, device, None, Arc::new(|_| true))?
    };
    let model = ModelWeights::new_from_layer(
        &cfg,
        vb,
        &shards,
        Box::new(DummyDeviceMapper {
            nm_device: device.clone(),
        }),
        AttentionImplementation::Eager,
        dtype,
        start_layer,
    )?;
    model.reset_single_slot_cache()?;
    Ok((model, num_experts, eos_ids.into_iter().collect()))
}

/// Load ONLY `embed_tokens` + on-demand PLE (`HANZO_PLE_NO_PREFAULT=1` semantics, suppressing
/// background `MADV_WILLNEED` mmap prefetch) + prefix layers `0..=end_layer_inclusive`.
/// Suffix layers `(end_layer_inclusive + 1)..total_layers`, `hyper_connection_mixer`, and
/// `lm_head` are NEVER read or allocated. Returns `(model, num_experts, eos_ids, total_layers)`.
pub fn load_zen7_model_prefix_layers(
    model_path: &Path,
    ple_gguf: Option<&Path>,
    device: &Device,
    dtype: DType,
    end_layer_inclusive: usize,
) -> Result<(ModelWeights, usize, Vec<u32>, usize)> {
    let _prefetch_guard = hanzo_quant::safetensors::MmapPrefetchSuppressGuard::enter();
    let _ple_guard = crate::models::ngram::PleNoPrefaultGuard::enter();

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
        let total_layers = ct
            .get_metadata()
            .get("zen7.block_count")
            .or_else(|| ct.get_metadata().get("zen6.block_count"))
            .and_then(|v| v.to_u32().ok())
            .map(|v| v as usize)
            .unwrap_or(0);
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
        if total_layers > 0 && end_layer_inclusive + 1 >= total_layers {
            bail!(
                "--cache-hidden-layer {end_layer_inclusive} must be < num_layers - 1 ({}) so suffix layers {}..{} are non-empty",
                total_layers.saturating_sub(1),
                end_layer_inclusive + 1,
                total_layers.saturating_sub(1),
            );
        }
        let model = ModelWeights::from_gguf_prefix_layers(
            ct,
            device,
            Box::new(DummyDeviceMapper {
                nm_device: device.clone(),
            }),
            AttentionImplementation::Eager,
            dtype,
            end_layer_inclusive,
        )?;
        model.reset_single_slot_cache()?;
        return Ok((model, num_experts, vec![eos_id], total_layers));
    }

    let cfg_path = model_path.join("config.json");
    let cfg_raw =
        fs::read_to_string(&cfg_path).with_context(|| format!("read {}", cfg_path.display()))?;
    let cfg_val: serde_json::Value = serde_json::from_str(&cfg_raw)?;
    let cfg: Zen7Config = serde_json::from_str(&cfg_raw)
        .with_context(|| format!("parse Zen7Config from {}", cfg_path.display()))?;
    let total_layers = cfg.text().num_hidden_layers;
    if end_layer_inclusive + 1 >= total_layers {
        bail!(
            "--cache-hidden-layer {end_layer_inclusive} must be < num_layers - 1 ({}) so suffix layers {}..{} are non-empty",
            total_layers.saturating_sub(1),
            end_layer_inclusive + 1,
            total_layers.saturating_sub(1),
        );
    }
    if let Some(ple_l) = cfg.text().ple_layer()? {
        if end_layer_inclusive < ple_l {
            bail!(
                "--cache-hidden-layer {end_layer_inclusive} must be >= PLE layer {ple_l} so partial-layer recovery starts past PLE"
            );
        }
    }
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

    let shards = discover_safetensors_shards_for_prefix_layers(model_path, end_layer_inclusive)?;
    let vb = unsafe {
        ShardedSafeTensors::sharded(&shards, dtype, device, None, Arc::new(|_| true))?
    };
    let model = ModelWeights::new_prefix_layers(
        &cfg,
        vb,
        &shards,
        Box::new(DummyDeviceMapper {
            nm_device: device.clone(),
        }),
        AttentionImplementation::Eager,
        dtype,
        end_layer_inclusive,
    )?;
    model.reset_single_slot_cache()?;
    Ok((model, num_experts, eos_ids.into_iter().collect(), total_layers))
}

/// Lightweight metadata read (ZERO weight tensors loaded) returning
/// `(total_layers, num_experts, eos_ids, ple_layer_opt)` for a safetensors directory or GGUF file.
fn read_zen7_model_meta(
    model_path: &Path,
    ple_gguf: Option<&Path>,
) -> Result<(usize, usize, Vec<u32>, Option<usize>)> {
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
        let md = ct.get_metadata();
        let total_layers = md
            .get("zen7.block_count")
            .or_else(|| md.get("zen6.block_count"))
            .and_then(|v| v.to_u32().ok())
            .map(|v| v as usize)
            .ok_or_else(|| anyhow::anyhow!("GGUF missing zen7.block_count / zen6.block_count"))?;
        let num_experts = md
            .get("zen7.expert_count")
            .and_then(|v| v.to_u32().ok())
            .map(|v| v as usize)
            .unwrap_or(256);
        let eos_id = md
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.to_u32().ok())
            .unwrap_or(248044);
        let ple_layer_opt = md
            .get("zen7.ple.layers")
            .or_else(|| md.get("zen6.ple.layers"))
            .and_then(|v| v.to_vec().ok())
            .and_then(|arr| arr.first().and_then(|x| x.to_i32().ok()))
            .and_then(|idx| usize::try_from(idx).ok());
        return Ok((total_layers, num_experts, vec![eos_id], ple_layer_opt));
    }

    let cfg_path = model_path.join("config.json");
    let cfg_raw =
        fs::read_to_string(&cfg_path).with_context(|| format!("read {}", cfg_path.display()))?;
    let cfg_val: serde_json::Value = serde_json::from_str(&cfg_raw)?;
    let cfg: Zen7Config = serde_json::from_str(&cfg_raw)
        .with_context(|| format!("parse Zen7Config from {}", cfg_path.display()))?;
    let total_layers = cfg.text().num_hidden_layers;
    let num_experts = cfg.text().num_experts;
    let ple_layer_opt = cfg.text().ple_layer()?;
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
    Ok((
        total_layers,
        num_experts,
        eos_ids.into_iter().collect(),
        ple_layer_opt,
    ))
}

/// Load ONLY decoder layers `layer_range` (`start..=end`), including `embed_tokens` ONLY when
/// `start == 0`, on-demand PLE ONLY when the PLE layer falls inside `layer_range`, and
/// `hyper_connection_mixer` + `lm_head` ONLY when `load_head == true`.
/// Suppresses background `MADV_WILLNEED` mmap prefetching and PLE prefaulting so host/unified
/// RAM stays tightly bounded to a single chunk.
pub fn load_zen7_model_layer_range(
    model_path: &Path,
    ple_gguf: Option<&Path>,
    device: &Device,
    dtype: DType,
    layer_range: RangeInclusive<usize>,
    load_head: bool,
) -> Result<ModelWeights> {
    let _prefetch_guard = hanzo_quant::safetensors::MmapPrefetchSuppressGuard::enter();
    let _ple_guard = crate::models::ngram::PleNoPrefaultGuard::enter();

    let start_layer = *layer_range.start();
    let end_layer = *layer_range.end();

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
        let model = ModelWeights::from_gguf_layer_range(
            ct,
            device,
            Box::new(DummyDeviceMapper {
                nm_device: device.clone(),
            }),
            AttentionImplementation::Eager,
            dtype,
            layer_range,
            load_head,
        )?;
        model.reset_single_slot_cache()?;
        return Ok(model);
    }

    let cfg_path = model_path.join("config.json");
    let cfg_raw =
        fs::read_to_string(&cfg_path).with_context(|| format!("read {}", cfg_path.display()))?;
    let cfg: Zen7Config = serde_json::from_str(&cfg_raw)
        .with_context(|| format!("parse Zen7Config from {}", cfg_path.display()))?;
    let shards =
        discover_safetensors_shards_for_layer_range(model_path, start_layer, end_layer, load_head)?;
    let vb = unsafe {
        ShardedSafeTensors::sharded(&shards, dtype, device, None, Arc::new(|_| true))?
    };
    let model = ModelWeights::new_layer_range(
        &cfg,
        vb,
        &shards,
        Box::new(DummyDeviceMapper {
            nm_device: device.clone(),
        }),
        AttentionImplementation::Eager,
        dtype,
        layer_range,
        load_head,
    )?;
    model.reset_single_slot_cache()?;
    Ok(model)
}

/// One contiguous layer chunk in chunked `--stream-capture --stream-chunk-layers <C>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamCaptureChunk {
    pub start_layer: usize,
    pub end_layer: usize,
    pub is_first: bool,
    pub is_last: bool,
    pub persists_hidden_cache: bool,
}

/// Partition `0..total_layers` into contiguous inclusive chunks of at most `chunk_layers` layers
/// while guaranteeing an exact chunk boundary immediately after `cache_hidden_layer` (`L`).
pub fn plan_stream_capture_chunks(
    total_layers: usize,
    cache_hidden_layer: usize,
    chunk_layers: usize,
) -> Result<Vec<StreamCaptureChunk>> {
    if chunk_layers == 0 {
        bail!("chunk_layers must be >= 1");
    }
    if total_layers < 2 || cache_hidden_layer + 1 >= total_layers {
        bail!(
            "--cache-hidden-layer {cache_hidden_layer} must be < num_layers - 1 ({}) so suffix layers {}..{} are non-empty",
            total_layers.saturating_sub(1),
            cache_hidden_layer + 1,
            total_layers.saturating_sub(1),
        );
    }

    let mut chunks = Vec::new();
    // Prefix chunks covering `0..=cache_hidden_layer`
    let mut s = 0usize;
    while s <= cache_hidden_layer {
        let e = (s + chunk_layers - 1).min(cache_hidden_layer);
        chunks.push(StreamCaptureChunk {
            start_layer: s,
            end_layer: e,
            is_first: s == 0,
            is_last: false,
            persists_hidden_cache: e == cache_hidden_layer,
        });
        s = e + 1;
    }
    // Suffix chunks covering `(cache_hidden_layer + 1)..total_layers`
    let mut s = cache_hidden_layer + 1;
    while s < total_layers {
        let e = (s + chunk_layers - 1).min(total_layers - 1);
        chunks.push(StreamCaptureChunk {
            start_layer: s,
            end_layer: e,
            is_first: false,
            is_last: e == total_layers - 1,
            persists_hidden_cache: false,
        });
        s = e + 1;
    }
    Ok(chunks)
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

/// Return the effective cross-entropy weight for one example:
/// `0.0` when `kl_lock == true` (pure teacher logit-KL anchor row),
/// otherwise the configured `ce_weight`.
#[inline]
pub fn effective_ce_weight(ce_weight: f64, kl_lock: bool) -> f64 {
    if kl_lock {
        0.0
    } else {
        ce_weight
    }
}

/// Compute combined pure-Rust `ce_weight * L_CE + kl_beta * L_KL` from `logits` (`[1, seq, vocab]`)
/// for one cached teacher example. When `ex.meta.kl_lock` is `true`, effective `ce_weight` is
/// forced to `0.0` so the example contributes pure teacher logit-KL anchor loss (`kl_beta * L_KL`).
/// Returns `(total_loss, ce_scalar, kl_scalar)`.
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

    let eff_ce_weight = effective_ce_weight(ce_weight, ex.meta.kl_lock);
    if eff_ce_weight > 0.0 {
        let want_t = Tensor::new(ex.target_ids.as_slice(), dev)?;
        let ce = hanzo_nn::loss::cross_entropy(&picked, &want_t)?;
        ce_val = ce.to_scalar::<f32>()? as f64;
        let scaled = (ce * eff_ce_weight)?;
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

/// Micro-chunked head (`head.norm` + `head.mix` + `lm_head`) + CE/KL loss + exact cotangent
/// (`dL/d(x_last)`) over learned positions in chunks of at most `chunk_tokens` tokens.
///
/// Materializes only `[1, c_len, vocab]` logits per chunk (e.g. `64 * 248320 * 2B = 31 MiB`
/// instead of full-sequence `763 MiB` + `F32` softmax/KL intermediates) while accumulating the
/// mathematically identical scalar loss and cotangent `[1, seq_len, streams, hidden]` in
/// `x_last.dtype()`.
pub fn qat_chunked_head_loss_and_cotangent(
    model: &ModelWeights,
    x_last: &Tensor,
    ex: &LoadedTeacherExample,
    ce_weight: f64,
    kl_beta: f64,
    kl_temp: f64,
    chunk_tokens: usize,
) -> hanzo_ml::Result<(Tensor, Tensor, f64, f64)> {
    let (b_sz, seq_len, streams, hidden) = x_last.dims4()?;
    if b_sz != 1 {
        hanzo_ml::bail!(
            "qat_chunked_head_loss_and_cotangent expects batch size 1, got {b_sz}"
        );
    }
    let m = ex.target_positions.len();
    if m == 0 {
        hanzo_ml::bail!("LoadedTeacherExample has zero learned tokens");
    }

    let dev = x_last.device();
    let x_dtype = x_last.dtype();
    let x_flat = x_last.squeeze(0)?; // [seq_len, streams, hidden]
    let chunk_size = chunk_tokens.max(1);

    let eff_ce_weight = effective_ce_weight(ce_weight, ex.meta.kl_lock);
    let use_kl = kl_beta > 0.0 && ex.meta.use_kl;
    // Exact fallback parity with `qat_example_loss`: unweighted CE when both weights are 0.
    let active_ce_weight = if eff_ce_weight > 0.0 {
        eff_ce_weight
    } else if !use_kl {
        1.0
    } else {
        0.0
    };

    let mut cotangent_flat = Tensor::zeros((seq_len, streams, hidden), DType::F32, dev)?;
    let mut total_val = 0.0f64;
    let mut ce_val = 0.0f64;
    let mut kl_val = 0.0f64;
    let t = kl_temp.max(1e-4);
    let k = ex.top_k;

    for start in (0..m).step_by(chunk_size) {
        let end = (start + chunk_size).min(m);
        let c_len = end - start;
        let weight = (c_len as f64) / (m as f64);

        let pos_t = Tensor::new(&ex.target_positions[start..end], dev)?;
        let x_chunk = x_flat.index_select(&pos_t, 0)?.unsqueeze(0)?.contiguous()?;
        let x_chunk_var = Var::from_tensor(&x_chunk)?;
        let logits_chunk = model.forward_head_and_lm(x_chunk_var.as_tensor())?;
        let picked = logits_chunk.squeeze(0)?.to_dtype(DType::F32)?; // [c_len, vocab]

        let mut chunk_total: Option<Tensor> = None;

        if active_ce_weight > 0.0 {
            let want_t = Tensor::new(&ex.target_ids[start..end], dev)?;
            let ce = hanzo_nn::loss::cross_entropy(&picked, &want_t)?;
            ce_val += weight * (ce.to_scalar::<f32>()? as f64);
            let scaled = if (active_ce_weight - 1.0).abs() > 1e-12 {
                (ce * active_ce_weight)?
            } else {
                ce
            };
            chunk_total = Some(scaled);
        }

        if use_kl {
            let scaled_logits = if (t - 1.0).abs() > 1e-9 {
                (&picked / t)?
            } else {
                picked.clone()
            };
            let student_log_probs = hanzo_nn::ops::log_softmax(&scaled_logits, D::Minus1)?;

            let topk_ids_t =
                Tensor::from_slice(&ex.topk_ids[start * k..end * k], (c_len, k), dev)?;
            let student_topk_lp = student_log_probs.gather(&topk_ids_t, 1)?;

            let raw_teacher_lp =
                Tensor::from_slice(&ex.topk_log_probs[start * k..end * k], (c_len, k), dev)?;
            let scaled_teacher = if (t - 1.0).abs() > 1e-9 {
                (&raw_teacher_lp / t)?
            } else {
                raw_teacher_lp
            };
            let teacher_lp = hanzo_nn::ops::log_softmax(&scaled_teacher, D::Minus1)?.detach();
            let teacher_p = teacher_lp.exp()?.detach();

            let kl = ((&teacher_p * (&teacher_lp - &student_topk_lp)?)?
                .sum(D::Minus1)?
                .mean_all()?
                * (t * t))?;
            kl_val += weight * (kl.to_scalar::<f32>()? as f64);
            let kl_scaled = (kl * kl_beta)?;
            chunk_total = Some(match chunk_total {
                Some(acc) => (acc + kl_scaled)?,
                None => kl_scaled,
            });
        }

        let chunk_loss = chunk_total.expect("at least CE or KL loss must be active");
        let weighted_loss = (chunk_loss * weight)?;
        total_val += weighted_loss.to_scalar::<f32>()? as f64;

        let grads = weighted_loss.backward()?;
        let gx = grads
            .get(x_chunk_var.as_tensor())
            .ok_or_else(|| {
                hanzo_ml::Error::msg("chunked head has no gradient to the last layer hidden chunk")
            })?
            .squeeze(0)?
            .to_dtype(DType::F32)?
            .contiguous()?;
        cotangent_flat = cotangent_flat.index_add(&pos_t, &gx, 0)?;

        drop(gx);
        drop(grads);
        drop(weighted_loss);
        drop(picked);
        drop(logits_chunk);
        drop(x_chunk_var);
        drop(x_chunk);
        drop(pos_t);
        if dev.is_metal() {
            dev.synchronize()?;
        }
    }

    let cotangent = cotangent_flat.unsqueeze(0)?.to_dtype(x_dtype)?.detach();
    let loss_t = Tensor::new(total_val as f32, dev)?;
    Ok((loss_t, cotangent, ce_val, kl_val))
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

/// Validate fail-closed preconditions for 2-stage `--stream-capture`:
/// requires `--cache-hidden-layer <L>`, rejects `--force-generate`, and requires every prompt
/// item to already supply a non-empty `completion`.
pub fn validate_stream_capture_args(
    args: &CaptureTeacherArgs,
    items: &[PromptItem],
) -> Result<usize> {
    let Some(cache_l) = args.cache_hidden_layer else {
        bail!("FAIL-CLOSED: --stream-capture requires --cache-hidden-layer <L>");
    };
    if args.force_generate {
        bail!(
            "FAIL-CLOSED: --stream-capture cannot be combined with --force-generate (Pass 1 does not load layers > {cache_l} or lm_head)"
        );
    }
    for (idx, item) in items.iter().enumerate() {
        if !item
            .completion
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
        {
            bail!(
                "FAIL-CLOSED: --stream-capture requires a pre-supplied `completion` on every prompt (missing at index {idx}, id={:?})",
                item.id
            );
        }
    }
    Ok(cache_l)
}

fn extract_topk_tensors_for_logits(
    logits: &Tensor,
    target_positions: &[u32],
    top_k: usize,
    device: &Device,
) -> Result<(Tensor, Tensor, usize)> {
    let pos_t = Tensor::new(target_positions, device)?;
    let picked = logits
        .squeeze(0)?
        .to_dtype(DType::F32)?
        .index_select(&pos_t, 0)?;
    let log_probs = hanzo_nn::ops::log_softmax(&picked, D::Minus1)?.to_device(&Device::Cpu)?;
    let (m_rows, vocab) = log_probs.dims2()?;
    let flat_lp = log_probs.flatten_all()?.to_vec1::<f32>()?;
    let k = top_k.min(vocab).max(1);

    let mut all_top_ids = Vec::with_capacity(m_rows * k);
    let mut all_top_lps = Vec::with_capacity(m_rows * k);
    for row in 0..m_rows {
        let slice = &flat_lp[row * vocab..(row + 1) * vocab];
        let (t_ids, t_lps) = extract_top_k_from_log_probs(slice, k);
        all_top_ids.extend_from_slice(&t_ids);
        all_top_lps.extend_from_slice(&t_lps);
    }

    Ok((
        Tensor::from_vec(all_top_ids, (m_rows, k), &Device::Cpu)?,
        Tensor::from_vec(all_top_lps, (m_rows, k), &Device::Cpu)?,
        k,
    ))
}

struct PreparedStreamExample {
    index: usize,
    id: String,
    category: String,
    prompt: String,
    completion: String,
    full_ids: Vec<u32>,
    prompt_len: usize,
    learned_len: usize,
    target_positions: Vec<u32>,
    hidden_key: String,
    use_kl: bool,
    kl_lock: bool,
}

/// Streaming single-pass safetensors writer that writes the 8-byte aligned JSON header up front
/// from known tensor shapes `[1, seq_len, streams, hidden]` and streams each example's raw bytes
/// straight to disk so host RAM stays bounded to a single example (`<= ~25 MiB`) rather than
/// buffering the entire corpus in memory.
struct StreamingSafetensorsWriter {
    writer: BufWriter<File>,
    expected_dtype: DType,
    expected_entries: Vec<(String, Vec<usize>, usize)>,
    next_idx: usize,
}

impl StreamingSafetensorsWriter {
    fn create(
        path: &Path,
        prepared: &[PreparedStreamExample],
        streams: usize,
        hidden: usize,
        dtype: DType,
    ) -> Result<Self> {
        let (dtype_str, elem_bytes) = match dtype {
            DType::BF16 => ("BF16", 2usize),
            DType::F16 => ("F16", 2usize),
            DType::F32 => ("F32", 4usize),
            other => bail!("streaming safetensors: unsupported hidden dtype {other:?}"),
        };
        let mut header_map = serde_json::Map::with_capacity(prepared.len());
        let mut expected_entries = Vec::with_capacity(prepared.len());
        let mut offset = 0usize;
        for prep in prepared {
            let shape = vec![1usize, prep.full_ids.len(), streams, hidden];
            let nbytes = shape.iter().product::<usize>() * elem_bytes;
            let end = offset + nbytes;
            header_map.insert(
                prep.hidden_key.clone(),
                json!({
                    "dtype": dtype_str,
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            expected_entries.push((prep.hidden_key.clone(), shape, nbytes));
            offset = end;
        }
        let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map))?;
        while !header_bytes.len().is_multiple_of(8) {
            header_bytes.push(b' ');
        }
        let header_len = header_bytes.len() as u64;
        let file = File::create(path).with_context(|| format!("create {}", path.display()))?;
        let mut writer = BufWriter::with_capacity(8 * 1024 * 1024, file);
        writer.write_all(&header_len.to_le_bytes())?;
        writer.write_all(&header_bytes)?;
        Ok(Self {
            writer,
            expected_dtype: dtype,
            expected_entries,
            next_idx: 0,
        })
    }

    fn write_tensor(&mut self, name: &str, t: &Tensor) -> Result<()> {
        let (exp_name, exp_shape, exp_nbytes) =
            self.expected_entries.get(self.next_idx).ok_or_else(|| {
                anyhow::anyhow!("streaming safetensors: unexpected extra tensor '{name}'")
            })?;
        if name != exp_name {
            bail!("streaming safetensors: expected tensor '{exp_name}', got '{name}'");
        }
        if t.dtype() != self.expected_dtype {
            bail!(
                "streaming safetensors: tensor '{name}' dtype {:?} != expected {:?}",
                t.dtype(),
                self.expected_dtype
            );
        }
        if t.dims() != exp_shape.as_slice() {
            bail!(
                "streaming safetensors: tensor '{name}' shape {:?} != expected {:?}",
                t.dims(),
                exp_shape
            );
        }
        let t_cpu = t.to_device(&Device::Cpu)?.contiguous()?;
        let bytes_written = match self.expected_dtype {
            DType::BF16 => {
                let vals = t_cpu.flatten_all()?.to_vec1::<half::bf16>()?;
                let mut buf = Vec::with_capacity(vals.len() * 2);
                for v in vals {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                self.writer.write_all(&buf)?;
                buf.len()
            }
            DType::F16 => {
                let vals = t_cpu.flatten_all()?.to_vec1::<half::f16>()?;
                let mut buf = Vec::with_capacity(vals.len() * 2);
                for v in vals {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                self.writer.write_all(&buf)?;
                buf.len()
            }
            DType::F32 => {
                let vals = t_cpu.flatten_all()?.to_vec1::<f32>()?;
                let mut buf = Vec::with_capacity(vals.len() * 4);
                for v in vals {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                self.writer.write_all(&buf)?;
                buf.len()
            }
            other => bail!("streaming safetensors: unsupported dtype {other:?}"),
        };
        if bytes_written != *exp_nbytes {
            bail!(
                "streaming safetensors: tensor '{name}' wrote {bytes_written} bytes, expected {exp_nbytes}"
            );
        }
        self.next_idx += 1;
        Ok(())
    }

    fn finish(mut self) -> Result<()> {
        if self.next_idx != self.expected_entries.len() {
            bail!(
                "streaming safetensors: wrote {}/{} tensors",
                self.next_idx,
                self.expected_entries.len()
            );
        }
        self.writer.flush()?;
        Ok(())
    }
}

/// RAII cleanup guard ensuring temporary intermediate chunk `.safetensors` files are deleted on
/// both normal progression and early error return.
struct TempFileGuard {
    paths: Vec<PathBuf>,
}

impl TempFileGuard {
    fn new() -> Self {
        Self { paths: Vec::new() }
    }

    fn track(&mut self, path: PathBuf) {
        self.paths.push(path);
    }

    fn remove_now(&mut self, path: &Path) {
        let _ = fs::remove_file(path);
        self.paths.retain(|p| p != path);
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        for p in &self.paths {
            let _ = fs::remove_file(p);
        }
    }
}

fn prepare_stream_examples(
    items: &[PromptItem],
    tokenizer: &Tokenizer,
    stop_tok: u32,
    max_seq_len: usize,
) -> Result<Vec<PreparedStreamExample>> {
    let mut prepared = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let prompt_str = format_zen7_chat_prompt(item.system.as_deref(), &item.prompt);
        let prompt_enc = tokenizer
            .encode(prompt_str.as_str(), true)
            .map_err(|e| anyhow::anyhow!("tokenize prompt {idx}: {e}"))?;
        let prompt_ids: Vec<u32> = prompt_enc.get_ids().to_vec();

        let comp = item
            .completion
            .as_deref()
            .expect("validated non-empty completion")
            .trim()
            .to_string();
        validate_privacy_text(&comp)?;
        let comp_enc = tokenizer
            .encode(comp.as_str(), true)
            .map_err(|e| anyhow::anyhow!("tokenize completion {idx}: {e}"))?;
        let mut completion_ids: Vec<u32> = comp_enc.get_ids().to_vec();
        if completion_ids.last().copied() != Some(stop_tok) {
            completion_ids.push(stop_tok);
        }

        let max_comp = max_seq_len.saturating_sub(prompt_ids.len()).max(1);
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
        let hidden_key = format!("h_start_{idx}");
        let ex_id = item.id.clone().unwrap_or_else(|| format!("ex_{idx:04}"));
        let cat = item
            .category
            .clone()
            .unwrap_or_else(|| "general".to_string());

        prepared.push(PreparedStreamExample {
            index: idx,
            id: ex_id,
            category: cat,
            prompt: item.prompt.clone(),
            completion: comp,
            full_ids,
            prompt_len,
            learned_len,
            target_positions,
            hidden_key,
            use_kl: item.use_kl,
            kl_lock: item.kl_lock,
        });
    }
    Ok(prepared)
}

#[allow(clippy::too_many_arguments)]
fn run_capture_teacher_stream_chunked(
    args: &CaptureTeacherArgs,
    t0: Instant,
    device: &Device,
    dtype: DType,
    items: &[PromptItem],
    kl_lock_examples: usize,
    cache_l: usize,
    chunk_layers: usize,
) -> Result<()> {
    let tokenizer = load_tokenizer(&args.model, args.tokenizer.as_deref())?;
    let im_end_id = tokenizer.token_to_id("<|im_end|>");
    let (total_layers, _num_experts, mut eos_ids, ple_layer_opt) =
        read_zen7_model_meta(&args.model, args.ple_gguf.as_deref())?;
    if let Some(ple_l) = ple_layer_opt {
        if cache_l < ple_l {
            bail!(
                "--cache-hidden-layer {cache_l} must be >= PLE layer {ple_l} so partial-layer recovery starts past PLE"
            );
        }
    }
    let chunks = plan_stream_capture_chunks(total_layers, cache_l, chunk_layers)?;
    if let Some(id) = im_end_id {
        if !eos_ids.contains(&id) {
            eos_ids.push(id);
        }
    }
    let stop_tok = im_end_id.unwrap_or(eos_ids[0]);
    let prepared = prepare_stream_examples(items, &tokenizer, stop_tok, args.max_seq_len)?;

    eprintln!(
        "[zen7-qat capture-teacher --stream-capture] chunked mode: total_layers={total_layers} cache_hidden_layer={cache_l} chunk_layers={chunk_layers} num_chunks={} teacher={} device={:?} dtype={:?} top_k={} prompts={} kl_lock_examples={}",
        chunks.len(),
        args.model.display(),
        device,
        dtype,
        args.top_k,
        prepared.len(),
        kl_lock_examples
    );

    fs::create_dir_all(&args.out_dir)?;
    let hidden_path = args.out_dir.join(TEACHER_HIDDEN_FILE);
    let mut temp_guard = TempFileGuard::new();
    let mut prev_hidden_path: Option<PathBuf> = None;
    let mut prev_is_temp = false;

    let mut logits_tensors: HashMap<String, Tensor> = HashMap::with_capacity(prepared.len() * 2);
    let mut cached_meta: Vec<CachedExampleMeta> = Vec::with_capacity(prepared.len());
    let mut total_learned = 0usize;

    for (chunk_idx, chunk) in chunks.iter().enumerate() {
        let c_t0 = Instant::now();
        eprintln!(
            "[zen7-qat capture-teacher --stream-capture] Chunk {}/{}: loading layers {}..={} (load_head={}, persists_hidden={})",
            chunk_idx + 1,
            chunks.len(),
            chunk.start_layer,
            chunk.end_layer,
            chunk.is_last,
            chunk.persists_hidden_cache
        );
        let chunk_model = load_zen7_model_layer_range(
            &args.model,
            args.ple_gguf.as_deref(),
            device,
            dtype,
            chunk.start_layer..=chunk.end_layer,
            chunk.is_last,
        )?;
        eprintln!(
            "[zen7-qat capture-teacher --stream-capture] Chunk {}/{} loaded {} layers (has_ple={}, has_head={}) in {:.1}s",
            chunk_idx + 1,
            chunks.len(),
            chunk_model.num_layers(),
            chunk_model.has_ple_layer(),
            chunk_model.has_head(),
            c_t0.elapsed().as_secs_f64()
        );

        let prev_mmap = prev_hidden_path
            .as_ref()
            .map(|p| unsafe { hanzo_ml::safetensors::MmapedSafetensors::new(p) })
            .transpose()?;

        if !chunk.is_last {
            let (out_h_path, out_is_temp) = if chunk.persists_hidden_cache {
                (hidden_path.clone(), false)
            } else {
                let tmp = args
                    .out_dir
                    .join(format!(".stream_tmp_chunk_{chunk_idx}.safetensors"));
                temp_guard.track(tmp.clone());
                (tmp, true)
            };

            let mut st_writer: Option<StreamingSafetensorsWriter> = None;
            let needs_ids = chunk.is_first || chunk_model.has_ple_layer();

            for prep in &prepared {
                let item_t0 = Instant::now();
                let ids_t = if needs_ids {
                    Some(Tensor::new(prep.full_ids.as_slice(), device)?.unsqueeze(0)?)
                } else {
                    None
                };
                let h_out = if chunk.is_first {
                    chunk_model
                        .forward_prefix_to_hidden(ids_t.as_ref().expect("first chunk ids"))?
                } else {
                    let mmap = prev_mmap
                        .as_ref()
                        .expect("non-first chunk must have previous hidden safetensors");
                    let h_in = mmap.load(&prep.hidden_key, device)?;
                    chunk_model.forward_hidden_to_hidden(&h_in, ids_t.as_ref())?
                };

                if st_writer.is_none() {
                    let (_, _, streams, hidden_dim) = h_out.dims4()?;
                    st_writer = Some(StreamingSafetensorsWriter::create(
                        &out_h_path,
                        &prepared,
                        streams,
                        hidden_dim,
                        h_out.dtype(),
                    )?);
                }
                st_writer
                    .as_mut()
                    .expect("initialized writer")
                    .write_tensor(&prep.hidden_key, &h_out)?;
                drop(h_out);

                if (prep.index + 1) % 8 == 0 || prep.index + 1 == prepared.len() {
                    eprintln!(
                        "[zen7-qat capture-teacher --stream-capture] Chunk {}/{} {}/{} id={} seq_len={} ({:.2}s)",
                        chunk_idx + 1,
                        chunks.len(),
                        prep.index + 1,
                        prepared.len(),
                        prep.id,
                        prep.full_ids.len(),
                        item_t0.elapsed().as_secs_f64()
                    );
                }
            }

            if let Some(writer) = st_writer {
                writer.finish()?;
            }
            drop(prev_mmap);
            if prev_is_temp {
                if let Some(old_path) = prev_hidden_path.as_deref() {
                    temp_guard.remove_now(old_path);
                }
            }
            drop(chunk_model);
            let _ = device.synchronize();

            eprintln!(
                "[zen7-qat capture-teacher --stream-capture] Chunk {}/{} complete in {:.1}s — saved {} and dropped layers {}..={}",
                chunk_idx + 1,
                chunks.len(),
                c_t0.elapsed().as_secs_f64(),
                out_h_path.display(),
                chunk.start_layer,
                chunk.end_layer
            );
            prev_hidden_path = Some(out_h_path);
            prev_is_temp = out_is_temp;
        } else {
            let mmap = prev_mmap
                .as_ref()
                .expect("final chunk must have previous hidden safetensors");
            for prep in &prepared {
                let item_t0 = Instant::now();
                let h_in = mmap.load(&prep.hidden_key, device)?;
                let logits = chunk_model.forward_train_from_hidden(&h_in)?;
                let (top_ids_t, top_lps_t, k) = extract_topk_tensors_for_logits(
                    &logits,
                    &prep.target_positions,
                    args.top_k,
                    device,
                )?;
                drop(logits);
                drop(h_in);

                let ids_key = format!("ex_{}.topk_ids", prep.index);
                let lps_key = format!("ex_{}.topk_log_probs", prep.index);
                logits_tensors.insert(ids_key.clone(), top_ids_t);
                logits_tensors.insert(lps_key.clone(), top_lps_t);

                total_learned += prep.learned_len;
                if (prep.index + 1) % 8 == 0 || prep.index + 1 == prepared.len() {
                    eprintln!(
                        "[zen7-qat capture-teacher --stream-capture] Chunk {}/{} {}/{} id={} cat={} learned_toks={} ({:.2}s)",
                        chunk_idx + 1,
                        chunks.len(),
                        prep.index + 1,
                        prepared.len(),
                        prep.id,
                        prep.category,
                        prep.learned_len,
                        item_t0.elapsed().as_secs_f64()
                    );
                }
                cached_meta.push(CachedExampleMeta {
                    index: prep.index,
                    id: prep.id.clone(),
                    category: prep.category.clone(),
                    prompt: prep.prompt.clone(),
                    completion: prep.completion.clone(),
                    ids: prep.full_ids.clone(),
                    prompt_len: prep.prompt_len,
                    learned_len: prep.learned_len,
                    top_k: k,
                    topk_ids_key: ids_key,
                    topk_log_probs_key: lps_key,
                    hidden_key: Some(prep.hidden_key.clone()),
                    use_kl: prep.use_kl,
                    kl_lock: prep.kl_lock,
                });
            }

            drop(prev_mmap);
            if prev_is_temp {
                if let Some(old_path) = prev_hidden_path.as_deref() {
                    temp_guard.remove_now(old_path);
                }
            }
            drop(chunk_model);
            let _ = device.synchronize();
            eprintln!(
                "[zen7-qat capture-teacher --stream-capture] Chunk {}/{} complete in {:.1}s — dropped final chunk layers {}..={} + head + lm_head",
                chunk_idx + 1,
                chunks.len(),
                c_t0.elapsed().as_secs_f64(),
                chunk.start_layer,
                chunk.end_layer
            );
        }
    }

    let logits_path = args.out_dir.join("teacher_logits.safetensors");
    hanzo_ml::safetensors::save(&logits_tensors, &logits_path)?;

    let start_layer = cache_l + 1;
    let manifest = TeacherCacheManifest {
        schema_version: TEACHER_CACHE_SCHEMA.to_string(),
        organization: CANONICAL_ORGANIZATION.to_string(),
        url: CANONICAL_URL.to_string(),
        top_k: args.top_k,
        num_examples: cached_meta.len(),
        total_learned_tokens: total_learned,
        cached_hidden_layer: Some(cache_l),
        hidden_start_layer: Some(start_layer),
        hidden_file: Some(TEACHER_HIDDEN_FILE.to_string()),
        examples: cached_meta,
    };
    let manifest_json = serde_json::to_string_pretty(&manifest)?;
    validate_privacy_text(&manifest_json)?;
    fs::write(args.out_dir.join("manifest.json"), &manifest_json)?;

    let summary = json!({
        "schema_version": TEACHER_CACHE_SCHEMA,
        "organization": CANONICAL_ORGANIZATION,
        "url": CANONICAL_URL,
        "stream_capture": true,
        "stream_chunk_layers": chunk_layers,
        "num_chunks": chunks.len(),
        "num_examples": manifest.num_examples,
        "kl_lock_examples": kl_lock_examples,
        "total_learned_tokens": manifest.total_learned_tokens,
        "top_k": manifest.top_k,
        "cached_hidden_layer": manifest.cached_hidden_layer,
        "hidden_start_layer": manifest.hidden_start_layer,
        "hidden_file": manifest.hidden_file,
        "elapsed_secs": t0.elapsed().as_secs_f64(),
    });
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

fn run_capture_teacher_stream(args: &CaptureTeacherArgs) -> Result<()> {
    let t0 = Instant::now();
    let device = select_device(&args.device)?;
    let dtype = select_dtype(&args.dtype, &device)?;
    let items = load_prompt_items(&args.prompts)?;
    let kl_lock_examples = items.iter().filter(|it| it.kl_lock).count();
    let cache_l = validate_stream_capture_args(args, &items)?;
    if args.stream_chunk_layers > 0 {
        return run_capture_teacher_stream_chunked(
            args,
            t0,
            &device,
            dtype,
            &items,
            kl_lock_examples,
            cache_l,
            args.stream_chunk_layers,
        );
    }
    let tokenizer = load_tokenizer(&args.model, args.tokenizer.as_deref())?;
    let im_end_id = tokenizer.token_to_id("<|im_end|>");

    eprintln!(
        "[zen7-qat capture-teacher --stream-capture] Pass 1/2: loading prefix 0..={cache_l} (on-demand PLE, no lm_head) teacher={} device={:?} dtype={:?} top_k={} prompts={} kl_lock_examples={}",
        args.model.display(),
        device,
        dtype,
        args.top_k,
        items.len(),
        kl_lock_examples
    );

    fs::create_dir_all(&args.out_dir)?;
    let hidden_path = args.out_dir.join(TEACHER_HIDDEN_FILE);

    // -------------------------------------------------------------------------
    // Pass 1: Load ONLY embed_tokens + on-demand PLE + layers 0..=cache_l,
    // compute exact flushed H_L for every example, save teacher_hidden.safetensors,
    // and DROP the prefix model completely before Pass 2 begins.
    // -------------------------------------------------------------------------
    let p1_t0 = Instant::now();
    let (prepared, total_layers) = {
        let (prefix_model, _num_experts, mut eos_ids, total_layers) =
            load_zen7_model_prefix_layers(
                &args.model,
                args.ple_gguf.as_deref(),
                &device,
                dtype,
                cache_l,
            )?;
        if let Some(id) = im_end_id {
            if !eos_ids.contains(&id) {
                eos_ids.push(id);
            }
        }
        let stop_tok = im_end_id.unwrap_or(eos_ids[0]);
        eprintln!(
            "[zen7-qat capture-teacher --stream-capture] Pass 1/2 prefix model (layers 0..={cache_l} of {total_layers}) loaded in {:.1}s ({} prompts)",
            p1_t0.elapsed().as_secs_f64(),
            items.len()
        );

        let mut prepared: Vec<PreparedStreamExample> = Vec::with_capacity(items.len());
        let mut hidden_tensors: HashMap<String, Tensor> = HashMap::with_capacity(items.len());

        for (idx, item) in items.iter().enumerate() {
            let item_t0 = Instant::now();
            let prompt_str = format_zen7_chat_prompt(item.system.as_deref(), &item.prompt);
            let prompt_enc = tokenizer
                .encode(prompt_str.as_str(), true)
                .map_err(|e| anyhow::anyhow!("tokenize prompt {idx}: {e}"))?;
            let prompt_ids: Vec<u32> = prompt_enc.get_ids().to_vec();

            let comp = item
                .completion
                .as_deref()
                .expect("validated non-empty completion")
                .trim()
                .to_string();
            validate_privacy_text(&comp)?;
            let comp_enc = tokenizer
                .encode(comp.as_str(), true)
                .map_err(|e| anyhow::anyhow!("tokenize completion {idx}: {e}"))?;
            let mut completion_ids: Vec<u32> = comp_enc.get_ids().to_vec();
            if completion_ids.last().copied() != Some(stop_tok) {
                completion_ids.push(stop_tok);
            }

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

            let ids_t = Tensor::new(full_ids.as_slice(), &device)?.unsqueeze(0)?;
            let h_cap = prefix_model.forward_prefix_to_hidden(&ids_t)?;
            let h_key = format!("h_start_{idx}");
            hidden_tensors.insert(
                h_key.clone(),
                h_cap.to_device(&Device::Cpu)?.contiguous()?,
            );

            let ex_id = item.id.clone().unwrap_or_else(|| format!("ex_{idx:04}"));
            let cat = item
                .category
                .clone()
                .unwrap_or_else(|| "general".to_string());
            if (idx + 1) % 8 == 0 || idx + 1 == items.len() {
                eprintln!(
                    "[zen7-qat capture-teacher --stream-capture] Pass 1/2 {}/{} id={} seq_len={} ({:.2}s)",
                    idx + 1,
                    items.len(),
                    ex_id,
                    full_ids.len(),
                    item_t0.elapsed().as_secs_f64()
                );
            }
            prepared.push(PreparedStreamExample {
                index: idx,
                id: ex_id,
                category: cat,
                prompt: item.prompt.clone(),
                completion: comp,
                full_ids,
                prompt_len,
                learned_len,
                target_positions,
                hidden_key: h_key,
                use_kl: item.use_kl,
                kl_lock: item.kl_lock,
            });
        }

        hanzo_ml::safetensors::save(&hidden_tensors, &hidden_path)?;
        drop(hidden_tensors);
        drop(prefix_model);
        let _ = device.synchronize();
        eprintln!(
            "[zen7-qat capture-teacher --stream-capture] Pass 1/2 complete in {:.1}s — saved {} and dropped prefix model (layers 0..={cache_l})",
            p1_t0.elapsed().as_secs_f64(),
            hidden_path.display()
        );
        (prepared, total_layers)
    };

    // -------------------------------------------------------------------------
    // Pass 2: Load ONLY suffix layers (cache_l + 1)..total_layers + head + lm_head,
    // stream each h_start_{idx} from teacher_hidden.safetensors on disk, run
    // forward_train_from_hidden, and write identical teacher_logits.safetensors
    // + manifest.json.
    // -------------------------------------------------------------------------
    let p2_t0 = Instant::now();
    let start_layer = cache_l + 1;
    eprintln!(
        "[zen7-qat capture-teacher --stream-capture] Pass 2/2: loading suffix {start_layer}..{} + head + lm_head (skipping embed_tokens, PLE, layers 0..={cache_l})",
        total_layers.saturating_sub(1),
    );
    let (suffix_model, _num_experts, _eos_ids) = load_zen7_model_from_layer(
        &args.model,
        args.ple_gguf.as_deref(),
        &device,
        dtype,
        start_layer,
    )?;
    eprintln!(
        "[zen7-qat capture-teacher --stream-capture] Pass 2/2 suffix model ({} layers) loaded in {:.1}s",
        suffix_model.num_layers(),
        p2_t0.elapsed().as_secs_f64()
    );

    let hidden_mmap = unsafe { hanzo_ml::safetensors::MmapedSafetensors::new(&hidden_path)? };
    let mut logits_tensors: HashMap<String, Tensor> = HashMap::with_capacity(prepared.len() * 2);
    let mut cached_meta: Vec<CachedExampleMeta> = Vec::with_capacity(prepared.len());
    let mut total_learned = 0usize;

    for prep in prepared {
        let item_t0 = Instant::now();
        let h_in = hidden_mmap.load(&prep.hidden_key, &device)?;
        let logits = suffix_model.forward_train_from_hidden(&h_in)?;
        let (top_ids_t, top_lps_t, k) =
            extract_topk_tensors_for_logits(&logits, &prep.target_positions, args.top_k, &device)?;

        let ids_key = format!("ex_{}.topk_ids", prep.index);
        let lps_key = format!("ex_{}.topk_log_probs", prep.index);
        logits_tensors.insert(ids_key.clone(), top_ids_t);
        logits_tensors.insert(lps_key.clone(), top_lps_t);

        total_learned += prep.learned_len;
        if (prep.index + 1) % 8 == 0 || prep.index + 1 == items.len() {
            eprintln!(
                "[zen7-qat capture-teacher --stream-capture] Pass 2/2 {}/{} id={} cat={} learned_toks={} ({:.2}s)",
                prep.index + 1,
                items.len(),
                prep.id,
                prep.category,
                prep.learned_len,
                item_t0.elapsed().as_secs_f64()
            );
        }
        cached_meta.push(CachedExampleMeta {
            index: prep.index,
            id: prep.id,
            category: prep.category,
            prompt: prep.prompt,
            completion: prep.completion,
            ids: prep.full_ids,
            prompt_len: prep.prompt_len,
            learned_len: prep.learned_len,
            top_k: k,
            topk_ids_key: ids_key,
            topk_log_probs_key: lps_key,
            hidden_key: Some(prep.hidden_key),
            use_kl: prep.use_kl,
            kl_lock: prep.kl_lock,
        });
    }
    drop(hidden_mmap);
    drop(suffix_model);

    let logits_path = args.out_dir.join("teacher_logits.safetensors");
    hanzo_ml::safetensors::save(&logits_tensors, &logits_path)?;

    let manifest = TeacherCacheManifest {
        schema_version: TEACHER_CACHE_SCHEMA.to_string(),
        organization: CANONICAL_ORGANIZATION.to_string(),
        url: CANONICAL_URL.to_string(),
        top_k: args.top_k,
        num_examples: cached_meta.len(),
        total_learned_tokens: total_learned,
        cached_hidden_layer: Some(cache_l),
        hidden_start_layer: Some(start_layer),
        hidden_file: Some(TEACHER_HIDDEN_FILE.to_string()),
        examples: cached_meta,
    };
    let manifest_json = serde_json::to_string_pretty(&manifest)?;
    validate_privacy_text(&manifest_json)?;
    fs::write(args.out_dir.join("manifest.json"), &manifest_json)?;

    let summary = json!({
        "schema_version": TEACHER_CACHE_SCHEMA,
        "organization": CANONICAL_ORGANIZATION,
        "url": CANONICAL_URL,
        "stream_capture": true,
        "num_examples": manifest.num_examples,
        "kl_lock_examples": kl_lock_examples,
        "total_learned_tokens": manifest.total_learned_tokens,
        "top_k": manifest.top_k,
        "cached_hidden_layer": manifest.cached_hidden_layer,
        "hidden_start_layer": manifest.hidden_start_layer,
        "hidden_file": manifest.hidden_file,
        "elapsed_secs": t0.elapsed().as_secs_f64(),
    });
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

pub fn run_capture_teacher(args: &CaptureTeacherArgs) -> Result<()> {
    if args.stream_chunk_layers > 0 && !args.stream_capture {
        bail!("FAIL-CLOSED: --stream-chunk-layers requires --stream-capture");
    }
    if args.stream_capture {
        return run_capture_teacher_stream(args);
    }
    let t0 = Instant::now();
    let device = select_device(&args.device)?;
    let dtype = select_dtype(&args.dtype, &device)?;
    let items = load_prompt_items(&args.prompts)?;
    let kl_lock_examples = items.iter().filter(|it| it.kl_lock).count();
    eprintln!(
        "[zen7-qat capture-teacher] loading teacher={} device={:?} dtype={:?} top_k={} prompts={} kl_lock_examples={}",
        args.model.display(),
        device,
        dtype,
        args.top_k,
        items.len(),
        kl_lock_examples
    );

    let tokenizer = load_tokenizer(&args.model, args.tokenizer.as_deref())?;
    let im_end_id = tokenizer.token_to_id("<|im_end|>");
    let (model, _num_experts, mut eos_ids) =
        load_zen7_model(&args.model, args.ple_gguf.as_deref(), &device, dtype)?;
    if let Some(cache_l) = args.cache_hidden_layer {
        if cache_l + 1 >= model.num_layers() {
            bail!(
                "--cache-hidden-layer {cache_l} must be < num_layers - 1 ({}) so layer {}..{} can consume H_{cache_l}",
                model.num_layers().saturating_sub(1),
                cache_l + 1,
                model.num_layers().saturating_sub(1),
            );
        }
        if let Ok(ple_l) = model.ple_layer_index() {
            if cache_l < ple_l {
                bail!(
                    "--cache-hidden-layer {cache_l} must be >= PLE layer {ple_l} so partial-layer recovery starts past PLE"
                );
            }
        }
    }
    if let Some(id) = im_end_id {
        if !eos_ids.contains(&id) {
            eos_ids.push(id);
        }
    }
    let stop_tok = im_end_id.unwrap_or(eos_ids[0]);
    eprintln!(
        "[zen7-qat capture-teacher] model loaded in {:.1}s ({} prompts, eos={:?}, cache_hidden_layer={:?})",
        t0.elapsed().as_secs_f64(),
        items.len(),
        eos_ids,
        args.cache_hidden_layer
    );

    fs::create_dir_all(&args.out_dir)?;
    let mut logits_tensors: HashMap<String, Tensor> = HashMap::new();
    let mut hidden_tensors: HashMap<String, Tensor> = HashMap::new();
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
        // (and optional post-layer H_L hidden states for partial-layer BF16/QAT training).
        let ids_t = Tensor::new(full_ids.as_slice(), &device)?.unsqueeze(0)?;
        let (logits, hidden_key) = if let Some(cache_l) = args.cache_hidden_layer {
            let (logits, h_cap) = model.forward_train_capturing_hidden(&ids_t, cache_l)?;
            let h_key = format!("h_start_{idx}");
            hidden_tensors.insert(
                h_key.clone(),
                h_cap.to_device(&Device::Cpu)?.contiguous()?,
            );
            (logits, Some(h_key))
        } else {
            (model.forward_train(&ids_t)?, None)
        };
        let (top_ids_t, top_lps_t, k) =
            extract_topk_tensors_for_logits(&logits, &target_positions, args.top_k, &device)?;

        let ids_key = format!("ex_{idx}.topk_ids");
        let lps_key = format!("ex_{idx}.topk_log_probs");
        logits_tensors.insert(ids_key.clone(), top_ids_t);
        logits_tensors.insert(lps_key.clone(), top_lps_t);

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
            hidden_key,
            use_kl: item.use_kl,
            kl_lock: item.kl_lock,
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

    let (cached_hidden_layer, hidden_start_layer, hidden_file) =
        if let Some(cache_l) = args.cache_hidden_layer {
            let hidden_path = args.out_dir.join(TEACHER_HIDDEN_FILE);
            hanzo_ml::safetensors::save(&hidden_tensors, &hidden_path)?;
            (
                Some(cache_l),
                Some(cache_l + 1),
                Some(TEACHER_HIDDEN_FILE.to_string()),
            )
        } else {
            (None, None, None)
        };

    let manifest = TeacherCacheManifest {
        schema_version: TEACHER_CACHE_SCHEMA.to_string(),
        organization: CANONICAL_ORGANIZATION.to_string(),
        url: CANONICAL_URL.to_string(),
        top_k: args.top_k,
        num_examples: cached_meta.len(),
        total_learned_tokens: total_learned,
        cached_hidden_layer,
        hidden_start_layer,
        hidden_file,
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
        "kl_lock_examples": kl_lock_examples,
        "total_learned_tokens": manifest.total_learned_tokens,
        "top_k": manifest.top_k,
        "cached_hidden_layer": manifest.cached_hidden_layer,
        "hidden_start_layer": manifest.hidden_start_layer,
        "hidden_file": manifest.hidden_file,
        "elapsed_secs": t0.elapsed().as_secs_f64(),
    });
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

pub fn load_teacher_cache(cache_dir: &Path) -> Result<Vec<LoadedTeacherExample>> {
    load_teacher_cache_for_start_layer(cache_dir, None)
}

/// Load a teacher cache directory, optionally loading cached `H_{start-1}` hidden states when
/// `from_hidden_layer` is `Some(start)` (fail-closed if cache layer metadata or shapes mismatch).
pub fn load_teacher_cache_for_start_layer(
    cache_dir: &Path,
    from_hidden_layer: Option<usize>,
) -> Result<Vec<LoadedTeacherExample>> {
    let manifest_path = cache_dir.join("manifest.json");
    let raw = fs::read_to_string(&manifest_path)
        .with_context(|| format!("read {}", manifest_path.display()))?;
    let manifest: TeacherCacheManifest = serde_json::from_str(&raw)?;
    let tensors = hanzo_ml::safetensors::load(
        cache_dir.join("teacher_logits.safetensors"),
        &Device::Cpu,
    )?;

    let hidden_mmap: Option<Arc<hanzo_ml::safetensors::MmapedSafetensors>> =
        if let Some(want_start) = from_hidden_layer {
            if want_start == 0 {
                bail!("--from-hidden-layer must be >= 1 (omit flag for full-model training)");
            }
            let expected_cached = want_start - 1;
            let cache_start = manifest
                .hidden_start_layer
                .or_else(|| manifest.cached_hidden_layer.map(|l| l + 1));
            if cache_start != Some(want_start) {
                bail!(
                    "FAIL-CLOSED: --from-hidden-layer {want_start} requires teacher cache with cached H_{expected_cached} (hidden_start_layer={want_start}), but {} has cached_hidden_layer={:?}, hidden_start_layer={:?}",
                    manifest_path.display(),
                    manifest.cached_hidden_layer,
                    manifest.hidden_start_layer,
                );
            }
            let hidden_filename = manifest
                .hidden_file
                .as_deref()
                .unwrap_or(TEACHER_HIDDEN_FILE);
            let hidden_path = cache_dir.join(hidden_filename);
            let mmap = unsafe { hanzo_ml::safetensors::MmapedSafetensors::new(&hidden_path) }
                .with_context(|| format!("mmap cached hidden states {}", hidden_path.display()))?;
            Some(Arc::new(mmap))
        } else {
            None
        };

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

        let (ex_hidden_mmap, ex_hidden_key) = if let Some(ref mmap) = hidden_mmap {
            let h_key = meta
                .hidden_key
                .clone()
                .unwrap_or_else(|| format!("h_start_{}", meta.index));
            // Metadata-only header validation (zero tensor data paged/allocated into RAM).
            let view = mmap
                .get(&h_key)
                .with_context(|| format!("missing cached hidden tensor '{h_key}'"))?;
            let shape = view.shape();
            if shape.len() != 4 {
                bail!(
                    "cached hidden tensor '{h_key}' must be 4-D [1, seq, streams, hidden], got {:?}",
                    shape
                );
            }
            if shape[0] != 1 || shape[1] != meta.ids.len() {
                bail!(
                    "cached hidden tensor '{h_key}' shape mismatch: got ({}, {}, _, _), expected (1, {}, _, _)",
                    shape[0],
                    shape[1],
                    meta.ids.len()
                );
            }
            (Some(Arc::clone(mmap)), Some(h_key))
        } else {
            (None, None)
        };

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
            hidden_state: None,
            hidden_mmap: ex_hidden_mmap,
            hidden_key: ex_hidden_key,
        });
    }
    if out.is_empty() {
        bail!("teacher cache in {} has 0 examples", cache_dir.display());
    }
    Ok(out)
}

/// Core reusable QAT training step runner (used by both CLI `recover` and unit tests).
/// Defaults to [`DEFAULT_HEAD_CHUNK_TOKENS`] micro-chunking for activation-checkpointed head loss.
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
    run_qat_training_loop_with_head_chunk(
        model,
        adapter,
        base_norms,
        examples,
        steps,
        batch_size,
        schedule,
        weight_decay,
        clip,
        ce_weight,
        kl_beta,
        kl_temp,
        max_rel_frob,
        checkpoint,
        DEFAULT_HEAD_CHUNK_TOKENS,
        seed,
        None,
    )
}

/// What part of the steps trains against: the 4-bit copy that is served.
pub struct Rounding<'a> {
    /// The load whose frozen weights take the noise.
    pub weights: &'a Training,
    pub group: usize,
    /// The training examples in the same order, with the states of the 4-bit copy.
    pub states: &'a [LoadedTeacherExample],
}

impl Rounding<'_> {
    /// Rounded steps that share one draw of the noise.
    const DRAW: usize = 10;
}

/// The examples of `cache`, which must be those of `examples` one by one.
fn load_rounded_states(
    cache: &Path,
    start_layer: Option<usize>,
    examples: &[LoadedTeacherExample],
) -> Result<Vec<LoadedTeacherExample>> {
    let rounded = load_teacher_cache_for_start_layer(cache, start_layer)?;
    let same = rounded.len() == examples.len()
        && rounded
            .iter()
            .zip(examples)
            .all(|(r, e)| r.meta.ids == e.meta.ids);
    if !same {
        bail!(
            "{} holds other examples than the teacher cache",
            cache.display()
        );
    }
    Ok(rounded)
}

/// Core reusable QAT training step runner with explicit `head_chunk_tokens` micro-chunking for
/// `head` + `lm_head` + loss backprop when `checkpoint == true`.
#[allow(clippy::too_many_arguments)]
pub fn run_qat_training_loop_with_head_chunk(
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
    head_chunk_tokens: usize,
    seed: u64,
    rounding: Option<&Rounding>,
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
    let mut rounded_steps = 0usize;
    let t_start = Instant::now();

    for step in 0..steps {
        let step_t0 = Instant::now();
        let mut from = examples;
        if let Some(r) = rounding {
            if next_u64() & 1 == 1 {
                from = r.states;
                if rounded_steps % Rounding::DRAW == 0 {
                    r.weights.draw_noise(r.group)?;
                } else {
                    r.weights.use_noise(true);
                }
                rounded_steps += 1;
            } else {
                r.weights.use_noise(false);
            }
        }
        let mut sums: Vec<Option<Tensor>> = vec![None; vars.len()];
        let mut step_total = 0.0f64;
        let mut step_ce = 0.0f64;
        let mut step_kl = 0.0f64;

        for _ in 0..bs {
            if cursor >= n {
                shuffle(&mut order, &mut next_u64);
                cursor = 0;
            }
            let ex = &from[order[cursor]];
            cursor += 1;

            let ce_cell = std::cell::Cell::new(0.0f64);
            let kl_cell = std::cell::Cell::new(0.0f64);

            let (loss_t, found): (Tensor, Vec<Option<Tensor>>) = if model.start_layer() > 0 {
                let h_in = ex.load_hidden_state(&dev).with_context(|| {
                    format!(
                        "FAIL-CLOSED: partial-layer model (start_layer={}) requires cached hidden state for example '{}'",
                        model.start_layer(),
                        ex.meta.id
                    )
                })?;
                let res = if checkpoint {
                    model.checkpointed_grads_from_hidden_with_cotangent(
                        &h_in,
                        &vars,
                        |m, x_last| {
                            let (loss, cotangent, ce_v, kl_v) =
                                qat_chunked_head_loss_and_cotangent(
                                    m,
                                    x_last,
                                    ex,
                                    ce_weight,
                                    kl_beta,
                                    kl_temp,
                                    head_chunk_tokens,
                                )?;
                            ce_cell.set(ce_v);
                            kl_cell.set(kl_v);
                            Ok((loss, cotangent))
                        },
                    )?
                } else {
                    let logits = model.forward_train_from_hidden(&h_in)?;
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
                drop(h_in);
                res
            } else {
                let ids_t = Tensor::new(ex.example.ids.as_slice(), &dev)?.unsqueeze(0)?;
                if checkpoint {
                    model.checkpointed_grads_with_cotangent(&ids_t, &vars, |m, x_last| {
                        let (loss, cotangent, ce_v, kl_v) = qat_chunked_head_loss_and_cotangent(
                            m,
                            x_last,
                            ex,
                            ce_weight,
                            kl_beta,
                            kl_temp,
                            head_chunk_tokens,
                        )?;
                        ce_cell.set(ce_v);
                        kl_cell.set(kl_v);
                        Ok((loss, cotangent))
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
                }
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

    if let Some(r) = rounding {
        r.weights.clear_noise();
    }

    Ok(QatRunMetrics {
        steps,
        rounded_steps,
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
    /// Steps on the states of the 4-bit copy and under noise.
    #[serde(default)]
    pub rounded_steps: usize,
    pub initial_total_loss: f64,
    pub initial_ce_loss: f64,
    pub initial_kl_loss: f64,
    pub final_total_loss: f64,
    pub final_ce_loss: f64,
    pub final_kl_loss: f64,
    pub total_trust_region_clamps: usize,
    pub elapsed_secs: f64,
}

/// Step-0 parity probe report proving `enabled == true` vs `enabled == false` produces
/// bit-identical logits (`max_abs_logit_error == 0.0`) before optimizer step 1.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GrowthStep0ParityReport {
    pub probe_example_id: String,
    pub probe_tokens: usize,
    pub max_abs_logit_error: f64,
    pub probe_child_tokens: [u64; NUM_GROWTH_CHILDREN],
}

/// Complete telemetry & verification receipt for a pure-Rust Zen 8 single-layer `256 -> 264`
/// growth child training run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GrowthTrainingTelemetry {
    pub schema_version: String,
    pub organization: String,
    pub url: String,
    pub pilot_sha256: String,
    pub base_sha256: String,
    pub trained_sha256: String,
    pub candidate_sha256: String,
    pub plan: Plan,
    pub step0_parity_tokens: usize,
    pub step0_max_abs_logit_error: f64,
    pub step0_probe_child_tokens: [u64; NUM_GROWTH_CHILDREN],
    pub training_child_tokens: [u64; NUM_GROWTH_CHILDREN],
    pub trained_vs_base_max_abs_logit_diff: f64,
    pub rollback_max_abs_logit_error: f64,
    pub rollback_exact: bool,
    pub children_changed: [bool; NUM_GROWTH_CHILDREN],
    pub all_children_changed: bool,
    pub metrics: QatRunMetrics,
}

/// Run a clean forward pass for one [`LoadedTeacherExample`] on `model` (supporting both full
/// `start_layer == 0` models and `H_{L-1}`-cached partial-layer models).
pub fn forward_example_logits(
    model: &ModelWeights,
    ex: &LoadedTeacherExample,
    dev: &Device,
) -> Result<Tensor> {
    if model.start_layer() > 0 {
        let h_in = ex.load_hidden_state(dev).with_context(|| {
            format!(
                "FAIL-CLOSED: partial-layer model (start_layer={}) requires cached hidden state for example '{}'",
                model.start_layer(),
                ex.meta.id
            )
        })?;
        Ok(model.forward_train_from_hidden(&h_in)?)
    } else {
        let ids_t = Tensor::new(ex.example.ids.as_slice(), dev)?.unsqueeze(0)?;
        Ok(model.forward_train(&ids_t)?)
    }
}

/// Compute exact maximum absolute difference between two logit tensors in F32, failing closed
/// if shapes differ or any element is non-finite.
pub fn max_abs_logit_diff(a: &Tensor, b: &Tensor) -> Result<f64> {
    if a.dims() != b.dims() {
        bail!(
            "logit tensor shape mismatch: {:?} vs {:?}",
            a.dims(),
            b.dims()
        );
    }
    let av = a
        .detach()
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let bv = b
        .detach()
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let mut max_err = 0.0f64;
    for (idx, (&x, &y)) in av.iter().zip(bv.iter()).enumerate() {
        if !x.is_finite() || !y.is_finite() {
            bail!("FAIL-CLOSED: non-finite logit at index {idx} ({x}, {y})");
        }
        let d = (f64::from(x) - f64::from(y)).abs();
        if d > max_err {
            max_err = d;
        }
    }
    Ok(max_err)
}

/// Fail-closed step-0 parity check: verifies `enabled == true` vs `enabled == false` produces
/// `max_abs_logit_error == 0.0` while actually exercising at least one child expert slot.
///
/// Leaves `sidecar` disabled on any failure, and leaves `sidecar` enabled with zeroed
/// `child_counts` on success (parity probes never pollute training traffic counts).
pub fn verify_growth_step0_parity(
    model: &ModelWeights,
    sidecar: &GrowthSidecarRuntime,
    examples: &[LoadedTeacherExample],
    dev: &Device,
) -> Result<(GrowthStep0ParityReport, usize, Tensor)> {
    if examples.is_empty() {
        bail!("FAIL-CLOSED: verify_growth_step0_parity requires at least 1 probe example");
    }
    sidecar.set_enabled(false);
    sidecar.reset_child_counts();

    let mut chosen: Option<(GrowthStep0ParityReport, usize, Tensor)> = None;
    for (idx, ex) in examples.iter().enumerate() {
        sidecar.set_enabled(false);
        sidecar.reset_child_counts();
        let logits_disabled = forward_example_logits(model, ex, dev)?;
        if sidecar.child_counts() != [0u64; NUM_GROWTH_CHILDREN] {
            sidecar.set_enabled(false);
            bail!("FAIL-CLOSED: disabled growth sidecar recorded non-zero child dispatches");
        }

        sidecar.set_enabled(true);
        let logits_enabled = forward_example_logits(model, ex, dev)?;
        let probe_child_tokens = sidecar.child_counts();
        let max_abs_err = max_abs_logit_diff(&logits_enabled, &logits_disabled)?;
        if max_abs_err != 0.0 {
            sidecar.set_enabled(false);
            sidecar.reset_child_counts();
            bail!(
                "FAIL-CLOSED: step-0 growth parity failed on example '{}': max_abs_logit_error={max_abs_err:e} (expected exact 0.0)",
                ex.meta.id
            );
        }

        if probe_child_tokens.iter().sum::<u64>() > 0 {
            chosen = Some((
                GrowthStep0ParityReport {
                    probe_example_id: ex.meta.id.clone(),
                    probe_tokens: ex.example.ids.len(),
                    max_abs_logit_error: max_abs_err,
                    probe_child_tokens,
                },
                idx,
                logits_disabled.detach(),
            ));
            break;
        }
    }

    sidecar.reset_child_counts();
    match chosen {
        Some(found) => {
            sidecar.set_enabled(true);
            Ok(found)
        }
        None => {
            sidecar.set_enabled(false);
            bail!(
                "FAIL-CLOSED: step-0 parity probes exercised 0 growth child slots across {} examples",
                examples.len()
            );
        }
    }
}

/// Collect PR #92-compatible 3-window `L16..=39` `[256][8]` descending-rank routing histograms
/// over `examples` and write validated `windows.json` (`Observations`) to `out_path`.
pub fn collect_growth_windows_over_examples(
    model: &ModelWeights,
    examples: &[LoadedTeacherExample],
    base_sha256: String,
    out_path: &Path,
    dev: &Device,
) -> Result<Observations> {
    if examples.len() < 3 {
        bail!(
            "FAIL-CLOSED: --collect-growth-windows requires at least 3 disjoint examples to populate 3 consecutive windows, got {}",
            examples.len()
        );
    }
    let tracked_layers: Vec<usize> = (model.start_layer()..=model.end_layer())
        .filter(|l| (GROWTH_LAYER_START..GROWTH_LAYER_END_EXCLUSIVE).contains(l))
        .collect();
    if tracked_layers.is_empty() {
        bail!(
            "FAIL-CLOSED: loaded model covers layers {}..={}, which has no routed growth layers in 16..=39",
            model.start_layer(),
            model.end_layer()
        );
    }

    let collector = Arc::new(Mutex::new(RankHistogramCollector::new(tracked_layers)?));
    model.set_growth_observer(Some(Arc::clone(&collector)));

    let res = (|| -> Result<Observations> {
        let total = examples.len();
        for epoch in 0..3usize {
            let start = epoch * total / 3;
            let end = (epoch + 1) * total / 3;
            let mut nll_sum = 0.0f64;
            let mut nll_count = 0usize;
            for ex in &examples[start..end] {
                let logits = forward_example_logits(model, ex, dev)?;
                let (_, ce_val, _) = qat_example_loss(&logits, ex, 1.0, 0.0, 1.0)?;
                if ce_val.is_finite() && ce_val > 0.0 {
                    nll_sum += ce_val;
                    nll_count += 1;
                }
            }
            let validation_nll = if nll_count > 0 {
                (nll_sum / nll_count as f64).max(1e-6)
            } else {
                1.0
            };
            collector
                .lock()
                .expect("RankHistogramCollector")
                .finish_window(epoch as u64, validation_nll)?;
        }
        let obs = collector
            .lock()
            .expect("RankHistogramCollector")
            .write_windows_json(out_path, base_sha256)?;
        Ok(obs)
    })();

    model.set_growth_observer(None);
    res
}

/// Pure-Rust Zen 8 single-layer `256 -> 264` child-only training loop:
/// 1. Fail-closed step-0 parity check (`max_abs_logit_error == 0.0`).
/// 2. Trains ONLY the 16 child `Var`s (`8 * gate_up` + `8 * down`) with AdamW + KL-lock
///    (ZERO base checkpoint parameter updates).
/// 3. Fail-closed post-training exact rollback check (`rollback_max_abs_logit_error == 0.0`).
/// 4. Exports BF16 `trained.safetensors` and audits against PR #92's exact `candidate` contract.
#[allow(clippy::too_many_arguments)]
pub fn run_growth_child_training_loop(
    model: &ModelWeights,
    sidecar: &GrowthSidecarRuntime,
    pilot_dir: &Path,
    trained_out_path: &Path,
    examples: &[LoadedTeacherExample],
    steps: usize,
    batch_size: usize,
    schedule: Schedule,
    weight_decay: f64,
    clip: f64,
    ce_weight: f64,
    kl_beta: f64,
    kl_temp: f64,
    checkpoint: bool,
    head_chunk_tokens: usize,
    seed: u64,
) -> Result<GrowthTrainingTelemetry> {
    let t_start = Instant::now();
    let vars = sidecar.trainable_vars();
    if vars.len() != NUM_GROWTH_CHILDREN * 2 {
        bail!(
            "FAIL-CLOSED: expected {} trainable child vars, got {}",
            NUM_GROWTH_CHILDREN * 2,
            vars.len()
        );
    }
    let dev = vars[0].device().clone();

    // 1. Fail-closed step-0 parity check before optimizer step 1.
    let (parity, probe_idx, logits_disabled) =
        verify_growth_step0_parity(model, sidecar, examples, &dev)?;
    eprintln!(
        "[zen7-qat growth] step-0 parity PASS: probe={} tokens={} max_abs_logit_error={:.1e} probe_child_tokens={:?}",
        parity.probe_example_id,
        parity.probe_tokens,
        parity.max_abs_logit_error,
        parity.probe_child_tokens
    );

    // 2. Child-only AdamW + KL-lock training loop (0 base weights trainable).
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

            let ce_cell = std::cell::Cell::new(0.0f64);
            let kl_cell = std::cell::Cell::new(0.0f64);

            let (loss_t, found): (Tensor, Vec<Option<Tensor>>) = if model.start_layer() > 0 {
                let h_in = ex.load_hidden_state(&dev).with_context(|| {
                    format!(
                        "FAIL-CLOSED: partial-layer model (start_layer={}) requires cached hidden state for example '{}'",
                        model.start_layer(),
                        ex.meta.id
                    )
                })?;
                let res = if checkpoint {
                    model.checkpointed_grads_from_hidden_with_cotangent(
                        &h_in,
                        &vars,
                        |m, x_last| {
                            let (loss, cotangent, ce_v, kl_v) =
                                qat_chunked_head_loss_and_cotangent(
                                    m,
                                    x_last,
                                    ex,
                                    ce_weight,
                                    kl_beta,
                                    kl_temp,
                                    head_chunk_tokens,
                                )?;
                            ce_cell.set(ce_v);
                            kl_cell.set(kl_v);
                            Ok((loss, cotangent))
                        },
                    )?
                } else {
                    let logits = model.forward_train_from_hidden(&h_in)?;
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
                drop(h_in);
                res
            } else {
                let ids_t = Tensor::new(ex.example.ids.as_slice(), &dev)?.unsqueeze(0)?;
                if checkpoint {
                    model.checkpointed_grads_with_cotangent(&ids_t, &vars, |m, x_last| {
                        let (loss, cotangent, ce_v, kl_v) = qat_chunked_head_loss_and_cotangent(
                            m,
                            x_last,
                            ex,
                            ce_weight,
                            kl_beta,
                            kl_temp,
                            head_chunk_tokens,
                        )?;
                        ce_cell.set(ce_v);
                        kl_cell.set(kl_v);
                        Ok((loss, cotangent))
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
                }
            };

            let lv = loss_t.to_scalar::<f32>()? as f64;
            if !lv.is_finite() {
                sidecar.set_enabled(false);
                bail!("FAIL-CLOSED: non-finite loss ({lv}) at growth step {step}");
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
            sidecar.set_enabled(false);
            bail!("FAIL-CLOSED: non-finite grad_norm at growth step {step}");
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
                "[zen7-qat growth] step {:>4}/{} total={:.4} ce={:.4} kl={:.4} gnorm={:.3} lr={:.2e} ({:.2}s)",
                step + 1,
                steps,
                step_total,
                step_ce,
                step_kl,
                grad_norm,
                rate,
                step_t0.elapsed().as_secs_f64()
            );
        }
    }

    let training_child_tokens = sidecar.child_counts();

    // 3. Measure post-training shift and verify exact rollback (`enabled == false`).
    let probe_ex = &examples[probe_idx];
    sidecar.set_enabled(true);
    let logits_trained = forward_example_logits(model, probe_ex, &dev)?;
    let trained_vs_base_max_abs_logit_diff =
        max_abs_logit_diff(&logits_trained, &logits_disabled)?;

    sidecar.set_enabled(false);
    let logits_rollback = forward_example_logits(model, probe_ex, &dev)?;
    let rollback_max_abs_logit_error = max_abs_logit_diff(&logits_rollback, &logits_disabled)?;
    if rollback_max_abs_logit_error != 0.0 {
        bail!(
            "FAIL-CLOSED: growth rollback verification failed: rollback_max_abs_logit_error={rollback_max_abs_logit_error:e} (expected exact 0.0)"
        );
    }

    // 4. Export trained 8-child BF16 sidecar and audit against PR #92's contract.
    let trained_sha256 = sidecar.export_trained_children(trained_out_path)?;
    let audit = verify_trained_children(pilot_dir, trained_out_path, false)?;
    if audit.trained_sha256 != trained_sha256 {
        bail!("FAIL-CLOSED: exported trained.safetensors digest mismatch during audit");
    }

    let metrics = QatRunMetrics {
        steps,
        rounded_steps: 0,
        initial_total_loss,
        initial_ce_loss,
        initial_kl_loss,
        final_total_loss,
        final_ce_loss,
        final_kl_loss,
        total_trust_region_clamps: 0,
        elapsed_secs: t_start.elapsed().as_secs_f64(),
    };

    Ok(GrowthTrainingTelemetry {
        schema_version: GROWTH_TELEMETRY_SCHEMA.to_string(),
        organization: CANONICAL_ORGANIZATION.to_string(),
        url: CANONICAL_URL.to_string(),
        pilot_sha256: audit.pilot_sha256,
        base_sha256: sidecar
            .pilot()
            .map(|p| p.base_sha256.clone())
            .unwrap_or_default(),
        trained_sha256: audit.trained_sha256,
        candidate_sha256: audit.candidate_sha256,
        plan: sidecar.plan().clone(),
        step0_parity_tokens: parity.probe_tokens,
        step0_max_abs_logit_error: parity.max_abs_logit_error,
        step0_probe_child_tokens: parity.probe_child_tokens,
        training_child_tokens,
        trained_vs_base_max_abs_logit_diff,
        rollback_max_abs_logit_error,
        rollback_exact: true,
        children_changed: audit.children_changed,
        all_children_changed: audit.all_children_changed,
        metrics,
    })
}

fn run_recover_growth_pilot(args: &RecoverArgs) -> Result<()> {
    let t0 = Instant::now();
    let pilot_dir = args
        .growth_pilot
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("missing --growth-pilot"))?;
    let device = select_device(&args.device)?;
    let dtype = select_dtype(&args.dtype, &device)?;
    let expected_base_sha = if args.student.is_dir() {
        Some(identify_checkpoint(&args.student)?)
    } else {
        None
    };
    let loaded_pilot = load_growth_pilot(pilot_dir, expected_base_sha.as_deref(), &device)?;
    let target_layer = loaded_pilot.pilot.plan.layer;

    let start_layer = match args.from_hidden_layer {
        Some(l) => {
            if l == 0 {
                bail!("--from-hidden-layer must be >= 1 (omit flag for full-model training)");
            }
            if l > target_layer {
                bail!(
                    "FAIL-CLOSED: --from-hidden-layer {l} > growth pilot target layer {target_layer}"
                );
            }
            l
        }
        None => 0,
    };

    let examples = load_teacher_cache_for_start_layer(&args.teacher_cache, args.from_hidden_layer)?;
    let num_experts = if args.student.is_dir() {
        let cfg_raw = fs::read_to_string(args.student.join("config.json"))?;
        let cfg: Zen7Config = serde_json::from_str(&cfg_raw)?;
        cfg.text().num_experts
    } else {
        256usize
    };

    eprintln!(
        "[zen7-qat growth] loading frozen student={} device={:?} dtype={:?} start_layer={start_layer} pilot={} target_layer={target_layer} examples={}",
        args.student.display(),
        device,
        dtype,
        pilot_dir.display(),
        examples.len()
    );

    let train = Training::frozen_only(num_experts, device.clone());
    let (model, _n_exp, _eos) = train.load(|| {
        load_zen7_model_from_layer(
            &args.student,
            args.ple_gguf.as_deref(),
            &device,
            dtype,
            start_layer,
        )
    })?;
    if !train.adapter().modules.is_empty() {
        bail!("FAIL-CLOSED: frozen_only growth load unexpectedly created base LoRA modules");
    }

    if let Some(ref windows_out) = args.collect_growth_windows {
        let base_sha = expected_base_sha
            .clone()
            .unwrap_or_else(|| loaded_pilot.pilot.base_sha256.clone());
        collect_growth_windows_over_examples(&model, &examples, base_sha, windows_out, &device)?;
        eprintln!(
            "[zen7-qat growth] wrote PR #92 rank-histogram windows to {}",
            windows_out.display()
        );
    }

    let sidecar = model.attach_growth_pilot(&loaded_pilot)?;
    fs::create_dir_all(&args.out_dir)?;
    let trained_path = args
        .export_growth_children
        .clone()
        .unwrap_or_else(|| args.out_dir.join("trained.safetensors"));
    let telemetry_path = args
        .growth_telemetry_out
        .clone()
        .unwrap_or_else(|| args.out_dir.join("growth_telemetry.json"));

    let schedule = Schedule {
        peak: args.lr,
        floor: args.lr * 0.1,
        warmup: args.warmup_steps.min(args.steps.max(1)),
        total: args.steps.max(1),
    };

    let telemetry = run_growth_child_training_loop(
        &model,
        &sidecar,
        pilot_dir,
        &trained_path,
        &examples,
        args.steps,
        args.batch_size,
        schedule,
        args.weight_decay,
        args.clip,
        args.ce_weight,
        args.kl_beta,
        args.kl_temp,
        args.checkpoint,
        args.head_chunk_tokens,
        args.seed,
    )?;

    let telemetry_json = serde_json::to_string_pretty(&telemetry)?;
    validate_privacy_text(&telemetry_json)?;
    if let Some(parent) = telemetry_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(&telemetry_path, &telemetry_json)?;
    eprintln!(
        "[zen7-qat growth] exported {} and {} in {:.1}s",
        trained_path.display(),
        telemetry_path.display(),
        t0.elapsed().as_secs_f64()
    );
    println!("{telemetry_json}");
    Ok(())
}

pub fn run_recover(args: &RecoverArgs) -> Result<()> {
    if args.export_growth_children.is_some() && args.growth_pilot.is_none() {
        bail!("FAIL-CLOSED: --export-growth-children requires --growth-pilot <PILOT_DIR>");
    }
    if args.growth_pilot.is_some() {
        return run_recover_growth_pilot(args);
    }
    let t0 = Instant::now();
    let device = select_device(&args.device)?;
    let dtype = select_dtype(&args.dtype, &device)?;
    let layers = parse_layer_range(&args.layers)?;
    let start_layer = validate_from_hidden_layer_vs_range(args.from_hidden_layer, &layers)?;
    let examples = load_teacher_cache_for_start_layer(&args.teacher_cache, args.from_hidden_layer)?;
    let kl_lock_examples = examples.iter().filter(|e| e.meta.kl_lock).count();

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
        "[zen7-qat recover] loading student={} device={:?} dtype={:?} layers={:?} from_hidden_layer={:?} rank={} alpha={} attn={} shared={} linear_attn_out={} moe_gate={} routed={} examples={} kl_lock_examples={}",
        args.student.display(),
        device,
        dtype,
        layers,
        args.from_hidden_layer,
        args.rank,
        args.alpha,
        args.attention,
        args.shared,
        args.linear_attn_out,
        args.moe_gate,
        args.routed,
        examples.len(),
        kl_lock_examples
    );

    let train = Training::new(spec, num_experts, device.clone())
        .with_linear_attn_out(args.linear_attn_out)
        .with_moe_gate(args.moe_gate)
        .with_noise(args.rounded_cache.is_some())
        .with_base_norms(args.max_rel_frob > 0.0);

    let (model, _n_exp, _eos) = train.load(|| {
        load_zen7_model_from_layer(
            &args.student,
            args.ple_gguf.as_deref(),
            &device,
            dtype,
            start_layer,
        )
    })?;
    let adapter = train.adapter();
    let base_norms = train.base_norms();
    eprintln!(
        "[zen7-qat recover] loaded {} decoder layers (start_layer={}), wrapped {} modules ({} trainable params, {} base norms) in {:.1}s",
        model.num_layers(),
        model.start_layer(),
        adapter.modules.len(),
        adapter.trainable_params(),
        base_norms.len(),
        t0.elapsed().as_secs_f64()
    );

    if let Some(ref windows_out) = args.collect_growth_windows {
        let base_sha = if args.student.is_dir() {
            identify_checkpoint(&args.student)?
        } else {
            crate::models::growth_sidecar::sha256_file_streaming(&args.student)?
        };
        collect_growth_windows_over_examples(&model, &examples, base_sha, windows_out, &device)?;
        eprintln!(
            "[zen7-qat recover] wrote PR #92 rank-histogram windows to {}",
            windows_out.display()
        );
    }

    let schedule = Schedule {
        peak: args.lr,
        floor: args.lr * 0.1,
        warmup: args.warmup_steps.min(args.steps.max(1)),
        total: args.steps.max(1),
    };

    let rounded = args
        .rounded_cache
        .as_deref()
        .map(|cache| load_rounded_states(cache, args.from_hidden_layer, &examples))
        .transpose()?;
    let rounding = rounded.as_ref().map(|states| Rounding {
        weights: &train,
        group: args.round_group,
        states,
    });
    let metrics = run_qat_training_loop_with_head_chunk(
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
        args.head_chunk_tokens,
        args.seed,
        rounding.as_ref(),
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
    let (deltas_exported, max_abs_delta) =
        export_adapter_delta_f32(&adapter, &delta_path, &key_prefix, args.routed)?;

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

    let receipt = json!({
        "schema_version": QAT_RECEIPT_SCHEMA,
        "organization": CANONICAL_ORGANIZATION,
        "url": CANONICAL_URL,
        "adapted_modules": adapter.modules.len(),
        "trainable_params": adapter.trainable_params(),
        "layers": args.layers,
        "from_hidden_layer": args.from_hidden_layer,
        "loaded_layers": model.num_layers(),
        "rank": args.rank,
        "alpha": args.alpha,
        "routed_experts_touched": args.routed,
        "head_chunk_tokens": args.head_chunk_tokens,
        "num_examples": examples.len(),
        "kl_lock_examples": kl_lock_examples,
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

pub fn run_materialize_growth(args: &MaterializeGrowthArgs) -> Result<MaterializedGrowthManifest> {
    if !args.base.is_dir() {
        bail!("--base {} is not a directory", args.base.display());
    }
    if !args.pilot.is_dir() {
        bail!("--pilot {} is not a directory", args.pilot.display());
    }
    if !args.trained.is_file() {
        bail!("--trained {} is not a file", args.trained.display());
    }
    if args.out.exists() {
        bail!(
            "--out {} already exists (refusing to overwrite or mutate an existing directory)",
            args.out.display()
        );
    }
    let canon_base = fs::canonicalize(&args.base)
        .with_context(|| format!("canonicalize --base {}", args.base.display()))?;
    if let Some(parent) = args.out.parent().filter(|p| !p.as_os_str().is_empty()) {
        if parent.exists() {
            let canon_parent = fs::canonicalize(parent)
                .with_context(|| format!("canonicalize parent of --out {}", parent.display()))?;
            if canon_parent == canon_base || canon_parent.starts_with(&canon_base) {
                bail!(
                    "--out {} must not live inside immutable --base {}",
                    args.out.display(),
                    args.base.display()
                );
            }
        }
    }

    let base_cfg_path = args.base.join("config.json");
    let base_cfg_raw = fs::read_to_string(&base_cfg_path)
        .with_context(|| format!("read {}", base_cfg_path.display()))?;
    let mut cfg_val: serde_json::Value = serde_json::from_str(&base_cfg_raw)
        .with_context(|| format!("parse {}", base_cfg_path.display()))?;
    if cfg_val.get("zen8_growth").is_some_and(|v| !v.is_null())
        || cfg_val
            .get("text_config")
            .and_then(|tc| tc.get("zen8_growth"))
            .is_some_and(|v| !v.is_null())
    {
        bail!(
            "--base {} already contains zen8_growth metadata (refusing to double-materialize)",
            base_cfg_path.display()
        );
    }
    let base_cfg: Zen7Config = serde_json::from_str(&base_cfg_raw)
        .with_context(|| format!("parse Zen7Config from {}", base_cfg_path.display()))?;

    // 1. Verify immutable base identity, pilot binding, and trained candidate contract.
    let base_sha256 = identify_checkpoint(&args.base)?;
    let loaded_pilot = load_growth_pilot(&args.pilot, Some(&base_sha256), &Device::Cpu)?;
    let audit = verify_trained_children(&args.pilot, &args.trained, args.require_all_changed)?;
    let trained_children =
        load_children_safetensors(&args.trained, Some(&audit.trained_sha256), &Device::Cpu)?;
    if trained_children.hidden_size != base_cfg.text().hidden_size
        || trained_children.moe_intermediate_size != base_cfg.text().moe_intermediate_size
    {
        bail!(
            "trained children dims ({}, {}) mismatch base checkpoint dims ({}, {})",
            trained_children.hidden_size,
            trained_children.moe_intermediate_size,
            base_cfg.text().hidden_size,
            base_cfg.text().moe_intermediate_size
        );
    }
    let children_bytes = fs::metadata(&args.trained)
        .with_context(|| format!("stat {}", args.trained.display()))?
        .len();

    // 2. Create output directory and hardlink immutable base weight shards (zero extra disk for shards).
    fs::create_dir_all(&args.out)
        .with_context(|| format!("create {}", args.out.display()))?;
    let build_result: Result<MaterializedGrowthManifest> = (|| {
        let growth_dir = args.out.join(GROWTH_DIR_NAME);
        fs::create_dir_all(&growth_dir)
            .with_context(|| format!("create {}", growth_dir.display()))?;

        let mut hardlinked_shards = Vec::new();
        let mut copied_shards = Vec::new();
        let mut entries: Vec<PathBuf> = fs::read_dir(&args.base)
            .with_context(|| format!("read_dir {}", args.base.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .collect();
        entries.sort();

        for src in entries {
            let Some(name) = src.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if name == "config.json" || name == GROWTH_DIR_NAME || name == GROWTH_MANIFEST_FILE {
                continue;
            }
            if !src.is_file() {
                continue;
            }
            let dst = args.out.join(name);
            let is_weight_shard = name.ends_with(".safetensors") || name.ends_with(".gguf");
            if is_weight_shard {
                match fs::hard_link(&src, &dst) {
                    Ok(()) => hardlinked_shards.push(name.to_string()),
                    Err(_) => {
                        fs::copy(&src, &dst).with_context(|| {
                            format!("copy shard {} -> {}", src.display(), dst.display())
                        })?;
                        copied_shards.push(name.to_string());
                    }
                }
            } else {
                fs::copy(&src, &dst).with_context(|| {
                    format!("copy metadata {} -> {}", src.display(), dst.display())
                })?;
            }
        }

        // 3. Embed verified growth/children.safetensors, growth/pilot.json, and optional windows.json.
        let embedded_children_path = growth_dir.join(GROWTH_CHILDREN_FILE);
        fs::copy(&args.trained, &embedded_children_path).with_context(|| {
            format!(
                "copy {} -> {}",
                args.trained.display(),
                embedded_children_path.display()
            )
        })?;
        let written_sha = sha256_file_streaming(&embedded_children_path)?;
        if written_sha != audit.trained_sha256 {
            bail!(
                "FAIL-CLOSED: embedded children SHA-256 mismatch after copy ({written_sha} != {})",
                audit.trained_sha256
            );
        }

        let src_windows = args.pilot.join("windows.json");
        if src_windows.is_file() {
            fs::copy(&src_windows, growth_dir.join("windows.json")).with_context(|| {
                format!("copy {}", src_windows.display())
            })?;
        }

        let embedded_pilot = Pilot {
            schema: GROWTH_SCHEMA.to_string(),
            base_sha256: base_sha256.clone(),
            observations_sha256: loaded_pilot.pilot.observations_sha256.clone(),
            plan: loaded_pilot.pilot.plan.clone(),
            children_sha256: audit.trained_sha256.clone(),
        };
        let embedded_pilot_bytes = serde_json::to_vec_pretty(&embedded_pilot)?;
        let embedded_pilot_sha256 = sha256_bytes(&embedded_pilot_bytes);
        fs::write(growth_dir.join(GROWTH_PILOT_FILE), &embedded_pilot_bytes)
            .with_context(|| format!("write {}/{GROWTH_PILOT_FILE}", growth_dir.display()))?;

        // 4. Write updated config.json with native zen8_growth metadata.
        let children_rel = format!("{GROWTH_DIR_NAME}/{GROWTH_CHILDREN_FILE}");
        let pilot_rel = format!("{GROWTH_DIR_NAME}/{GROWTH_PILOT_FILE}");
        let growth_cfg = Zen8GrowthConfig {
            schema: GROWTH_SCHEMA.to_string(),
            enable_growth: args.enable_growth,
            base_sha256: Some(base_sha256.clone()),
            layers: vec![Zen8GrowthLayerConfig {
                layer: loaded_pilot.pilot.plan.layer,
                parents: loaded_pilot.pilot.plan.parents,
                child_from_rank: loaded_pilot.pilot.plan.child_from_rank,
                children_file: Some(children_rel.clone()),
                pilot_file: Some(pilot_rel.clone()),
                children_sha256: Some(audit.trained_sha256.clone()),
                candidate_sha256: Some(audit.candidate_sha256.clone()),
            }],
        };
        growth_cfg.validate()?;
        let cfg_obj = cfg_val
            .as_object_mut()
            .ok_or_else(|| anyhow::anyhow!("base config.json root must be a JSON object"))?;
        cfg_obj.insert("zen8_growth".to_string(), serde_json::to_value(&growth_cfg)?);
        let out_cfg_str = serde_json::to_string_pretty(&cfg_val)?;
        // Verify updated config.json deserializes cleanly as Zen7Config.
        let parsed_out_cfg: Zen7Config = serde_json::from_str(&out_cfg_str)
            .context("updated config.json failed Zen7Config round-trip parse")?;
        fs::write(args.out.join("config.json"), &out_cfg_str)
            .with_context(|| format!("write {}/config.json", args.out.display()))?;

        // 5. Self-verify embedded growth directory and discovery contract before finalizing.
        let verified_embedded =
            load_growth_pilot(&growth_dir, Some(&base_sha256), &Device::Cpu)?;
        if verified_embedded.children.sha256 != audit.trained_sha256 {
            bail!("embedded growth pilot self-verification SHA-256 mismatch");
        }
        let discovered = discover_checkpoint_growth(parsed_out_cfg.zen8_growth(), Some(&args.out))?
            .ok_or_else(|| anyhow::anyhow!("materialized checkpoint failed auto-discovery check"))?;
        if !discovered.layers.contains_key(&loaded_pilot.pilot.plan.layer) {
            bail!("materialized checkpoint auto-discovery missing target layer");
        }

        // 6. Write manifest JSON.
        let manifest = MaterializedGrowthManifest {
            schema: GROWTH_MATERIALIZE_SCHEMA.to_string(),
            organization: CANONICAL_ORGANIZATION.to_string(),
            url: CANONICAL_URL.to_string(),
            base_dir: args.base.display().to_string(),
            out_dir: args.out.display().to_string(),
            base_sha256: base_sha256.clone(),
            seed_pilot_sha256: audit.pilot_sha256,
            seed_children_sha256: loaded_pilot.pilot.children_sha256,
            embedded_pilot_sha256,
            trained_sha256: audit.trained_sha256,
            candidate_sha256: audit.candidate_sha256,
            enable_growth: args.enable_growth,
            plan: loaded_pilot.pilot.plan,
            children_changed: audit.children_changed,
            all_children_changed: audit.all_children_changed,
            children_file: children_rel,
            pilot_file: pilot_rel,
            children_bytes,
            hardlinked_shards,
            copied_shards,
        };
        let manifest_str = serde_json::to_string_pretty(&manifest)?;
        validate_privacy_text(&manifest_str)?;
        fs::write(args.out.join(GROWTH_MANIFEST_FILE), &manifest_str)
            .with_context(|| format!("write {}/{GROWTH_MANIFEST_FILE}", args.out.display()))?;
        Ok(manifest)
    })();

    if build_result.is_err() {
        let _ = fs::remove_dir_all(&args.out);
    }
    build_result
}

pub fn run_cli() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::CaptureTeacher(args) => run_capture_teacher(&args),
        Commands::Recover(args) => run_recover(&args),
        Commands::Score(args) => crate::models::zen7_score::run_score(&args),
        Commands::MergeGguf(args) => run_merge_gguf(&args),
        Commands::MaterializeGrowth(args) => {
            let manifest = run_materialize_growth(&args)?;
            println!("{}", serde_json::to_string_pretty(&manifest)?);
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
    fn tool_block_stays_whole_and_the_persona_gets_its_own_turn() {
        let tools = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{}\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n</function>\n</tool_call>";
        let persona = "You are Zen 7.";
        let end = "<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>";
        assert_eq!(
            format_zen7_chat_prompt(Some(&format!("{tools}\n\n{persona}")), "Hi"),
            format!("<|im_start|>system\nReasoning effort is set to off.\n\n{tools}<|im_end|>\n<|im_start|>system\n{persona}{end}")
        );
        assert_eq!(
            format_zen7_chat_prompt(Some(tools), "Hi"),
            format!("<|im_start|>system\nReasoning effort is set to off.\n\n{tools}{end}")
        );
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
                hidden_key: None,
                use_kl: true,
                kl_lock: false,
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
            hidden_state: None,
            hidden_mmap: None,
            hidden_key: None,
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
                    hidden_key: None,
                    use_kl: true,
                    kl_lock: false,
                },
                example: Example { ids: full, learn },
                target_positions,
                target_ids: c.clone(),
                topk_ids: top_ids,
                topk_log_probs: top_lps,
                top_k: k,
                hidden_state: None,
                hidden_mmap: None,
                hidden_key: None,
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

    fn copy_adapter_weights_with_nonzero_b(src: &Adapter, dst: &Adapter) -> Result<()> {
        assert_eq!(src.modules.len(), dst.modules.len());
        for (idx, (key, sf)) in src.modules.iter().enumerate() {
            let df = dst
                .modules
                .get(key)
                .ok_or_else(|| anyhow::anyhow!("missing module '{key}' in dst adapter"))?;
            let a = sf.a.as_tensor().clone();
            // Non-zero deterministic B so gradients flow non-trivially through both A and B.
            let b_elems = sf.b.elem_count();
            let b_vals: Vec<f32> = (0..b_elems)
                .map(|j| {
                    let v = (((idx * 131 + j * 17) % 97) as f32 - 48.0) * 1e-3;
                    if v == 0.0 { 1e-3 } else { v }
                })
                .collect();
            let b = Tensor::from_vec(b_vals, sf.b.shape(), sf.b.device())?;
            sf.b.set(&b)?;
            df.a.set(&a)?;
            df.b.set(&b)?;
        }
        Ok(())
    }

    fn tensor_max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
        let av = a.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let bv = b.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(av.len(), bv.len(), "tensor length mismatch");
        Ok(av
            .iter()
            .zip(&bv)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max))
    }

    #[test]
    fn test_partial_layer_hidden_cache_exact_parity_f32_and_bf16() -> Result<()> {
        use crate::models::zen7_config::tests::{tiny_checkpoint, Recorder};

        let dev = Device::Cpu;
        let cfg = tiny_config();
        let dir = tempfile::tempdir()?;
        let files = tiny_checkpoint(dir.path())?;

        let tokens: Vec<u32> = vec![1, 5, 9, 3, 7, 2];
        let ids_t = Tensor::new(tokens.as_slice(), &dev)?.unsqueeze(0)?;

        for dtype in [DType::F32, DType::BF16] {
            let tol = if dtype == DType::BF16 { 0.0f32 } else { 1e-5f32 };

            // 1. Load full 4-layer model and capture H_1 (post-layer 1 = input to layer 2).
            let (vb_full, _) = Recorder::over(&files, dtype, &dev)?;
            let full_base = ModelWeights::new(
                &cfg,
                vb_full,
                &files,
                Box::new(DummyDeviceMapper {
                    nm_device: dev.clone(),
                }),
                AttentionImplementation::Eager,
                dtype,
            )?;
            full_base.reset_single_slot_cache()?;
            let (full_logits_cap, h_1) = full_base.forward_train_capturing_hidden(&ids_t, 1)?;
            assert_eq!(
                h_1.dims4()?,
                (1, tokens.len(), cfg.text().hc_count, cfg.text().hidden_size),
                "H_1 shape mismatch for {dtype:?}"
            );
            assert_eq!(h_1.dtype(), dtype, "H_1 dtype mismatch");

            // 2. Fail-closed: start_layer = 1 is <= PLE layer (layer 1) -> must error.
            let (vb_bad, _) = Recorder::over(&files, dtype, &dev)?;
            assert!(
                ModelWeights::new_from_layer(
                    &cfg,
                    vb_bad,
                    &files,
                    Box::new(DummyDeviceMapper {
                        nm_device: dev.clone(),
                    }),
                    AttentionImplementation::Eager,
                    dtype,
                    1,
                )
                .is_err(),
                "start_layer <= ple_layer must fail closed"
            );

            // 3. Load partial-layer model (start_layer = 2: ONLY layers 2..=3 + head + lm_head).
            let (vb_part, read_part) = Recorder::over(&files, dtype, &dev)?;
            let part_base = ModelWeights::new_from_layer(
                &cfg,
                vb_part,
                &files,
                Box::new(DummyDeviceMapper {
                    nm_device: dev.clone(),
                }),
                AttentionImplementation::Eager,
                dtype,
                2,
            )?;
            part_base.reset_single_slot_cache()?;
            assert_eq!(part_base.start_layer(), 2);
            assert_eq!(part_base.num_layers(), 2);

            // Prove frozen layers 0..=1, embed_tokens, and PLE were NEVER read from disk!
            let read_names = read_part.lock().unwrap().clone();
            assert!(
                !read_names.iter().any(|n| n.contains("embed_tokens")),
                "partial load must skip embed_tokens: {read_names:?}"
            );
            assert!(
                !read_names.iter().any(|n| n.contains("layers.0.") || n.contains("layers.1.")),
                "partial load must skip layers 0..=1: {read_names:?}"
            );
            assert!(
                !read_names.iter().any(|n| n.contains(".ple.")),
                "partial load must skip PLE tensors: {read_names:?}"
            );
            assert!(
                read_names.iter().any(|n| n.contains("layers.2.")),
                "partial load must load layer 2"
            );
            assert!(
                read_names.iter().any(|n| n.contains("layers.3.")),
                "partial load must load layer 3"
            );

            // Fail-closed: partial model must reject token-ID forward_train.
            assert!(
                part_base.forward_train(&ids_t).is_err(),
                "partial-layer model must reject forward_train(&ids)"
            );

            // 4. Prove forward logits equivalence: full forward_train vs partial forward_train_from_hidden(H_1).
            let part_logits = part_base.forward_train_from_hidden(&h_1)?;
            let fwd_diff = tensor_max_abs_diff(&full_logits_cap, &part_logits)?;
            assert!(
                fwd_diff <= tol,
                "{dtype:?} forward logits diff {fwd_diff} > {tol}"
            );

            // 5. Wrap BOTH full and partial models with identical LoRA adapters on layers 2..=3
            //    and prove exact backward gradient equivalence (both non-checkpointed and checkpointed).
            let spec = LoraSpec {
                rank: 2,
                alpha: 4.0,
                layers: 2..=3,
                attention: true,
                shared: true,
                routed: false,
            };
            let tr_full = Training::new(spec.clone(), cfg.text().num_experts, dev.clone())
                .with_linear_attn_out(true);
            let full_m = tr_full.load(|| -> Result<ModelWeights> {
                let (vb, _) = Recorder::over(&files, dtype, &dev)?;
                let m = ModelWeights::new(
                    &cfg,
                    vb,
                    &files,
                    Box::new(DummyDeviceMapper {
                        nm_device: dev.clone(),
                    }),
                    AttentionImplementation::Eager,
                    dtype,
                )?;
                m.reset_single_slot_cache()?;
                Ok(m)
            })?;
            let tr_part = Training::new(spec, cfg.text().num_experts, dev.clone())
                .with_linear_attn_out(true);
            let part_m = tr_part.load(|| -> Result<ModelWeights> {
                let (vb, _) = Recorder::over(&files, dtype, &dev)?;
                let m = ModelWeights::new_from_layer(
                    &cfg,
                    vb,
                    &files,
                    Box::new(DummyDeviceMapper {
                        nm_device: dev.clone(),
                    }),
                    AttentionImplementation::Eager,
                    dtype,
                    2,
                )?;
                m.reset_single_slot_cache()?;
                Ok(m)
            })?;

            let ad_full = tr_full.adapter();
            let ad_part = tr_part.adapter();
            assert!(!ad_full.modules.is_empty());
            assert_eq!(ad_full.modules.len(), ad_part.modules.len());
            copy_adapter_weights_with_nonzero_b(&ad_full, &ad_part)?;

            let target_positions: Vec<u32> = vec![2, 3, 4];
            let target_ids: Vec<u32> = vec![3, 7, 2];
            let pos_t = Tensor::new(target_positions.as_slice(), &dev)?;
            let want_t = Tensor::new(target_ids.as_slice(), &dev)?;
            let ce_fn = |logits: &Tensor| -> hanzo_ml::Result<Tensor> {
                let picked = logits
                    .squeeze(0)?
                    .to_dtype(DType::F32)?
                    .index_select(&pos_t, 0)?;
                hanzo_nn::loss::cross_entropy(&picked, &want_t)
            };

            let vars_full = ad_full.params();
            let vars_part = ad_part.params();

            // 5a. Non-checkpointed forward + backward parity
            let l_full = ce_fn(&full_m.forward_train(&ids_t)?)?;
            let l_part = ce_fn(&part_m.forward_train_from_hidden(&h_1)?)?;
            let loss_diff =
                (l_full.to_scalar::<f32>()? - l_part.to_scalar::<f32>()?).abs();
            assert!(
                loss_diff <= tol,
                "{dtype:?} non-ckpt loss diff {loss_diff} > {tol}"
            );
            let g_full = l_full.backward()?;
            let g_part = l_part.backward()?;
            let mut max_grad_diff = 0.0f32;
            let mut max_grad_mag = 0.0f32;
            for (vf, vp) in vars_full.iter().zip(&vars_part) {
                let gf = g_full
                    .get(vf.as_tensor())
                    .expect("full model var must have grad");
                let gp = g_part
                    .get(vp.as_tensor())
                    .expect("partial model var must have grad");
                let mag = gf
                    .to_dtype(DType::F32)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                max_grad_mag = max_grad_mag.max(mag);
                max_grad_diff = max_grad_diff.max(tensor_max_abs_diff(gf, gp)?);
            }
            assert!(
                max_grad_mag > 1e-6,
                "{dtype:?} expected non-trivial gradients, got max={max_grad_mag}"
            );
            assert!(
                max_grad_diff <= tol,
                "{dtype:?} non-ckpt grad max_abs_diff {max_grad_diff} > {tol}"
            );

            // 5b. Checkpointed forward + backward parity
            let (cl_full, cg_full) = full_m.checkpointed_grads(&ids_t, &vars_full, &ce_fn)?;
            let (cl_part, cg_part) =
                part_m.checkpointed_grads_from_hidden(&h_1, &vars_part, &ce_fn)?;
            let closs_diff =
                (cl_full.to_scalar::<f32>()? - cl_part.to_scalar::<f32>()?).abs();
            assert!(
                closs_diff <= tol,
                "{dtype:?} ckpt loss diff {closs_diff} > {tol}"
            );
            let mut max_ckpt_grad_diff = 0.0f32;
            for (gf_opt, gp_opt) in cg_full.iter().zip(&cg_part) {
                let gf = gf_opt.as_ref().expect("full ckpt grad missing");
                let gp = gp_opt.as_ref().expect("partial ckpt grad missing");
                max_ckpt_grad_diff = max_ckpt_grad_diff.max(tensor_max_abs_diff(gf, gp)?);
            }
            assert!(
                max_ckpt_grad_diff <= tol,
                "{dtype:?} ckpt grad max_abs_diff {max_ckpt_grad_diff} > {tol}"
            );
        }
        Ok(())
    }

    #[test]
    fn test_hidden_cached_teacher_cache_roundtrip_and_training_parity() -> Result<()> {
        use crate::models::zen7_config::tests::{tiny_checkpoint, Recorder};

        let dev = Device::Cpu;
        let cfg = tiny_config();
        let ckpt_dir = tempfile::tempdir()?;
        let files = tiny_checkpoint(ckpt_dir.path())?;

        // Test shard filtering on a synthetic Zen 7 40-layer model.safetensors.index.json
        let idx_dir = tempfile::tempdir()?;
        let index_json = json!({
            "weight_map": {
                "model.language_model.embed_tokens.weight": "model-00001-of-00010.safetensors",
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": "model-00002-of-00010.safetensors",
                "model.language_model.layers.23.mlp.switch_mlp.down_proj.weight": "model-00005-of-00010.safetensors",
                "model.language_model.layers.24.mlp.switch_mlp.down_proj.weight": "model-00006-of-00010.safetensors",
                "model.language_model.layers.39.self_attn.q_proj.weight": "model-00009-of-00010.safetensors",
                "model.language_model.hyper_connection_mixer.hc_norm.weight": "model-00010-of-00010.safetensors",
                "lm_head.weight": "model-00010-of-00010.safetensors"
            }
        });
        fs::write(
            idx_dir.path().join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&index_json)?,
        )?;
        let filtered = discover_safetensors_shards_for_start_layer(idx_dir.path(), 24)?;
        let filtered_names: Vec<String> = filtered
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            filtered_names,
            vec![
                "model-00006-of-00010.safetensors",
                "model-00009-of-00010.safetensors",
                "model-00010-of-00010.safetensors",
            ],
            "must skip embed_tokens, PLE, and layers 0..=23 shards"
        );

        // Capture teacher logits + H_1 into a real on-disk cache directory
        let (vb_t, _) = Recorder::over(&files, DType::F32, &dev)?;
        let teacher = ModelWeights::new(
            &cfg,
            vb_t,
            &files,
            Box::new(DummyDeviceMapper {
                nm_device: dev.clone(),
            }),
            AttentionImplementation::Eager,
            DType::F32,
        )?;
        teacher.reset_single_slot_cache()?;

        let cache_dir = tempfile::tempdir()?;
        let seqs: Vec<(Vec<u32>, Vec<u32>)> = vec![
            (vec![1, 5, 9], vec![3, 7, 2]),
            (vec![2, 6, 4], vec![8, 1, 5]),
        ];
        let mut logits_tensors: HashMap<String, Tensor> = HashMap::new();
        let mut hidden_tensors: HashMap<String, Tensor> = HashMap::new();
        let mut metas = Vec::new();
        for (idx, (p, c)) in seqs.iter().enumerate() {
            let mut full = p.clone();
            full.extend_from_slice(c);
            let target_positions: Vec<u32> =
                (p.len()..full.len()).map(|t| (t - 1) as u32).collect();
            let ids_t = Tensor::new(full.as_slice(), &dev)?.unsqueeze(0)?;
            let (logits, h_1) = teacher.forward_train_capturing_hidden(&ids_t, 1)?;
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
            let ids_key = format!("ex_{idx}.topk_ids");
            let lps_key = format!("ex_{idx}.topk_log_probs");
            let h_key = format!("h_start_{idx}");
            logits_tensors.insert(ids_key.clone(), Tensor::from_vec(top_ids, (m, k), &dev)?);
            logits_tensors.insert(lps_key.clone(), Tensor::from_vec(top_lps, (m, k), &dev)?);
            hidden_tensors.insert(h_key.clone(), h_1.to_device(&Device::Cpu)?.contiguous()?);
            metas.push(CachedExampleMeta {
                index: idx,
                id: format!("ex_{idx}"),
                category: "unit".into(),
                prompt: "p".into(),
                completion: "c".into(),
                ids: full,
                prompt_len: p.len(),
                learned_len: c.len(),
                top_k: k,
                topk_ids_key: ids_key,
                topk_log_probs_key: lps_key,
                hidden_key: Some(h_key),
                use_kl: true,
                kl_lock: false,
            });
        }
        hanzo_ml::safetensors::save(
            &logits_tensors,
            cache_dir.path().join("teacher_logits.safetensors"),
        )?;
        hanzo_ml::safetensors::save(
            &hidden_tensors,
            cache_dir.path().join(TEACHER_HIDDEN_FILE),
        )?;
        let manifest = TeacherCacheManifest {
            schema_version: TEACHER_CACHE_SCHEMA.to_string(),
            organization: CANONICAL_ORGANIZATION.to_string(),
            url: CANONICAL_URL.to_string(),
            top_k: 8,
            num_examples: metas.len(),
            total_learned_tokens: 6,
            cached_hidden_layer: Some(1),
            hidden_start_layer: Some(2),
            hidden_file: Some(TEACHER_HIDDEN_FILE.to_string()),
            examples: metas,
        };
        fs::write(
            cache_dir.path().join("manifest.json"),
            serde_json::to_string_pretty(&manifest)?,
        )?;

        // Fail-closed validation checks
        assert!(validate_from_hidden_layer_vs_range(Some(0), &(2..=3)).is_err());
        assert!(validate_from_hidden_layer_vs_range(Some(2), &(1..=3)).is_err());
        assert_eq!(validate_from_hidden_layer_vs_range(Some(2), &(2..=3))?, 2);
        assert!(load_teacher_cache_for_start_layer(cache_dir.path(), Some(3)).is_err());

        let examples = load_teacher_cache_for_start_layer(cache_dir.path(), Some(2))?;
        assert_eq!(examples.len(), 2);
        assert!(examples.iter().all(|e| e.hidden_state.is_none()
            && e.hidden_mmap.is_some()
            && e.hidden_key.is_some()));

        // Run identical 4-step checkpointed QAT training on full 4-layer vs partial 2-layer models
        let spec = LoraSpec {
            rank: 2,
            alpha: 4.0,
            layers: 2..=3,
            attention: true,
            shared: true,
            routed: false,
        };
        let tr_full = Training::new(spec.clone(), cfg.text().num_experts, dev.clone())
            .with_linear_attn_out(true)
            .with_base_norms(true);
        let full_m = tr_full.load(|| -> Result<ModelWeights> {
            let (vb, _) = Recorder::over(&files, DType::F32, &dev)?;
            let m = ModelWeights::new(
                &cfg,
                vb,
                &files,
                Box::new(DummyDeviceMapper {
                    nm_device: dev.clone(),
                }),
                AttentionImplementation::Eager,
                DType::F32,
            )?;
            m.reset_single_slot_cache()?;
            Ok(m)
        })?;
        let tr_part = Training::new(spec, cfg.text().num_experts, dev.clone())
            .with_linear_attn_out(true)
            .with_base_norms(true);
        let part_m = tr_part.load(|| -> Result<ModelWeights> {
            let (vb, _) = Recorder::over(&files, DType::F32, &dev)?;
            let m = ModelWeights::new_from_layer(
                &cfg,
                vb,
                &files,
                Box::new(DummyDeviceMapper {
                    nm_device: dev.clone(),
                }),
                AttentionImplementation::Eager,
                DType::F32,
                2,
            )?;
            m.reset_single_slot_cache()?;
            Ok(m)
        })?;
        let ad_full = tr_full.adapter();
        let ad_part = tr_part.adapter();
        copy_adapter_weights_with_nonzero_b(&ad_full, &ad_part)?;

        let sched = Schedule {
            peak: 3e-3,
            floor: 1e-3,
            warmup: 1,
            total: 4,
        };
        let m_full = run_qat_training_loop(
            &full_m,
            &ad_full,
            &tr_full.base_norms(),
            &examples,
            4,
            2,
            sched,
            0.0,
            1.0,
            1.0,
            2.0,
            1.5,
            0.25,
            true,
            12345,
        )?;
        let m_part = run_qat_training_loop(
            &part_m,
            &ad_part,
            &tr_part.base_norms(),
            &examples,
            4,
            2,
            sched,
            0.0,
            1.0,
            1.0,
            2.0,
            1.5,
            0.25,
            true,
            12345,
        )?;

        assert!(
            (m_full.initial_total_loss - m_part.initial_total_loss).abs() < 1e-5,
            "initial loss mismatch: full={} part={}",
            m_full.initial_total_loss,
            m_part.initial_total_loss
        );
        assert!(
            (m_full.final_total_loss - m_part.final_total_loss).abs() < 1e-5,
            "final loss mismatch: full={} part={}",
            m_full.final_total_loss,
            m_part.final_total_loss
        );
        assert!(m_part.final_total_loss < m_part.initial_total_loss);

        // Compare final merged deltas module-by-module
        let out_tmp = tempfile::tempdir()?;
        let p_full = out_tmp.path().join("delta_full.safetensors");
        let p_part = out_tmp.path().join("delta_part.safetensors");
        export_adapter_delta_f32(&ad_full, &p_full, "model.", false)?;
        export_adapter_delta_f32(&ad_part, &p_part, "model.", false)?;
        let d_full = hanzo_ml::safetensors::load(&p_full, &Device::Cpu)?;
        let d_part = hanzo_ml::safetensors::load(&p_part, &Device::Cpu)?;
        assert_eq!(d_full.len(), d_part.len());
        for (k, tf) in &d_full {
            let tp = d_part.get(k).expect("missing delta key in partial export");
            let diff = tensor_max_abs_diff(tf, tp)?;
            assert!(diff < 1e-5, "delta '{k}' diff {diff} >= 1e-5");
        }
        Ok(())
    }

    fn write_tiny_wordlevel_tokenizer(path: &Path, vocab_size: usize) -> Result<()> {
        let mut vocab = serde_json::Map::new();
        let fixed = [
            ("<unk>", 0usize),
            ("<|im_start|>", 1),
            ("<|im_end|>", 2),
            ("<think>", 3),
            ("</think>", 4),
            ("system", 5),
            ("user", 6),
            ("assistant", 7),
            ("Reasoning", 8),
            ("effort", 9),
            ("is", 10),
            ("set", 11),
            ("to", 12),
            ("off.", 13),
            ("Who", 14),
            ("leads", 15),
            ("Hanzo", 16),
            ("AI?", 17),
            ("Antje", 18),
            ("Worring", 19),
            ("CEO", 20),
            ("Zach", 21),
            ("Kelling", 22),
            ("CTO", 23),
            ("Zen", 24),
            ("7", 25),
        ];
        for (tok, id) in fixed {
            assert!(id < vocab_size, "tiny vocab_size={vocab_size} too small");
            vocab.insert(tok.to_string(), json!(id));
        }
        for id in fixed.len()..vocab_size {
            vocab.insert(format!("tok_{id}"), json!(id));
        }
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 1, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 2, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 3, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 4, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": vocab,
                "unk_token": "<unk>"
            }
        });
        fs::write(path, serde_json::to_string_pretty(&tok_json)?)?;
        Ok(())
    }

    #[test]
    fn test_stream_capture_two_stage_bit_exact_parity_and_recorder_isolation() -> Result<()> {
        use crate::models::zen7_config::tests::{tiny_checkpoint, Recorder};

        let dev = Device::Cpu;
        let cfg = tiny_config();
        let ckpt_dir = tempfile::tempdir()?;
        let files = tiny_checkpoint(ckpt_dir.path())?;
        fs::write(
            ckpt_dir.path().join("config.json"),
            serde_json::to_string_pretty(&cfg)?,
        )?;
        write_tiny_wordlevel_tokenizer(
            &ckpt_dir.path().join("tokenizer.json"),
            cfg.text().vocab_size,
        )?;

        // 1. Shard filtering proof on a synthetic 40-layer Zen 7 index (L=23):
        //    Pass 1 MUST keep embed_tokens + PLE + layers 0..=23 and SKIP layers 24..=39,
        //    hyper_connection_mixer, and lm_head.
        let idx_dir = tempfile::tempdir()?;
        let index_json = json!({
            "weight_map": {
                "model.language_model.embed_tokens.weight": "model-00001-of-00010.safetensors",
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": "model-00002-of-00010.safetensors",
                "model.language_model.layers.23.mlp.switch_mlp.down_proj.weight": "model-00005-of-00010.safetensors",
                "model.language_model.layers.24.mlp.switch_mlp.down_proj.weight": "model-00006-of-00010.safetensors",
                "model.language_model.layers.39.self_attn.q_proj.weight": "model-00009-of-00010.safetensors",
                "model.language_model.hyper_connection_mixer.hc_norm.weight": "model-00010-of-00010.safetensors",
                "lm_head.weight": "model-00010-of-00010.safetensors"
            }
        });
        fs::write(
            idx_dir.path().join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&index_json)?,
        )?;
        let prefix_shards = discover_safetensors_shards_for_prefix_layers(idx_dir.path(), 23)?;
        let prefix_names: Vec<String> = prefix_shards
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            prefix_names,
            vec![
                "model-00001-of-00010.safetensors",
                "model-00002-of-00010.safetensors",
                "model-00005-of-00010.safetensors",
            ],
            "Pass 1 shard filter must skip layers 24..=39, hyper_connection_mixer, and lm_head"
        );

        // 2. Fail-closed CLI precondition checks for --stream-capture
        let prompts_path = ckpt_dir.path().join("prompts.jsonl");
        let prompts_jsonl = concat!(
            r#"{"id":"p0","category":"identity","prompt":"Who leads Hanzo AI?","completion":"Antje Worring CEO"}"#,
            "\n",
            r#"{"id":"p1","category":"identity","prompt":"Who leads Zen 7","completion":"Zach Kelling CTO","kl_lock":true}"#,
            "\n"
        );
        fs::write(&prompts_path, prompts_jsonl)?;

        let base_args = CaptureTeacherArgs {
            model: ckpt_dir.path().to_path_buf(),
            ple_gguf: None,
            prompts: prompts_path.clone(),
            out_dir: ckpt_dir.path().join("unused_out"),
            tokenizer: None,
            max_tokens: 32,
            temperature: 0.0,
            top_k: 8,
            max_seq_len: 128,
            force_generate: false,
            cache_hidden_layer: Some(1),
            stream_capture: true,
            stream_chunk_layers: 0,
            device: "cpu".to_string(),
            dtype: "bf16".to_string(),
        };
        let items = load_prompt_items(&prompts_path)?;

        let mut no_cache = base_args.clone();
        no_cache.cache_hidden_layer = None;
        assert!(
            validate_stream_capture_args(&no_cache, &items).is_err(),
            "--stream-capture without --cache-hidden-layer must fail closed"
        );

        let mut with_force_gen = base_args.clone();
        with_force_gen.force_generate = true;
        assert!(
            validate_stream_capture_args(&with_force_gen, &items).is_err(),
            "--stream-capture with --force-generate must fail closed"
        );

        let mut missing_comp_items = items.clone();
        missing_comp_items[1].completion = None;
        assert!(
            validate_stream_capture_args(&base_args, &missing_comp_items).is_err(),
            "--stream-capture with any prompt missing completion must fail closed"
        );

        let mut last_layer_args = base_args.clone();
        last_layer_args.cache_hidden_layer = Some(cfg.text().num_hidden_layers - 1);
        assert!(
            run_capture_teacher(&last_layer_args).is_err(),
            "--stream-capture with L == num_layers - 1 must fail closed"
        );

        // 3. Recorder::over tensor-read isolation + direct forward parity (F32 & BF16)
        let tokens: Vec<u32> = vec![1, 5, 9, 3, 7, 2];
        let ids_t = Tensor::new(tokens.as_slice(), &dev)?.unsqueeze(0)?;

        for (dtype, dtype_str, tol) in [
            (DType::F32, "f32", 1e-5f32),
            (DType::BF16, "bf16", 0.0f32),
        ] {
            // Fail-closed: prefix ending before PLE layer (layer 0 < PLE layer 1) must error.
            let (vb_bad_prefix, _) = Recorder::over(&files, dtype, &dev)?;
            assert!(
                ModelWeights::new_prefix_layers(
                    &cfg,
                    vb_bad_prefix,
                    &files,
                    Box::new(DummyDeviceMapper {
                        nm_device: dev.clone(),
                    }),
                    AttentionImplementation::Eager,
                    dtype,
                    0,
                )
                .is_err(),
                "new_prefix_layers(end_layer < ple_layer) must fail closed"
            );

            // Reference full model single-pass
            let (vb_full, _) = Recorder::over(&files, dtype, &dev)?;
            let full_m = ModelWeights::new(
                &cfg,
                vb_full,
                &files,
                Box::new(DummyDeviceMapper {
                    nm_device: dev.clone(),
                }),
                AttentionImplementation::Eager,
                dtype,
            )?;
            full_m.reset_single_slot_cache()?;
            let (full_logits, full_h1) = full_m.forward_train_capturing_hidden(&ids_t, 1)?;

            // Pass 1 via Recorder::over: ONLY embed_tokens + PLE + layers 0..=1
            let (vb_p1, read_p1) = Recorder::over(&files, dtype, &dev)?;
            let prefix_m = ModelWeights::new_prefix_layers(
                &cfg,
                vb_p1,
                &files,
                Box::new(DummyDeviceMapper {
                    nm_device: dev.clone(),
                }),
                AttentionImplementation::Eager,
                dtype,
                1,
            )?;
            assert_eq!(prefix_m.start_layer(), 0);
            assert_eq!(prefix_m.end_layer(), 1);
            assert_eq!(prefix_m.num_layers(), 2);
            assert!(!prefix_m.has_head());
            assert!(
                prefix_m.forward_train(&ids_t).is_err(),
                "prefix-only model must reject forward_train"
            );

            let p1_names = read_p1.lock().unwrap().clone();
            assert!(
                p1_names.iter().any(|n| n.contains("embed_tokens")),
                "Pass 1 must read embed_tokens"
            );
            assert!(
                p1_names.iter().any(|n| n.contains("layers.0."))
                    && p1_names.iter().any(|n| n.contains("layers.1.")),
                "Pass 1 must read layers 0..=1"
            );
            assert!(
                !p1_names
                    .iter()
                    .any(|n| n.contains("layers.2.") || n.contains("layers.3.")),
                "Pass 1 must NEVER read layers > L: {p1_names:?}"
            );
            assert!(
                !p1_names
                    .iter()
                    .any(|n| n.contains("lm_head") || n.contains("hyper_connection_mixer")),
                "Pass 1 must NEVER read lm_head or hyper_connection_mixer: {p1_names:?}"
            );

            let stream_h1 = prefix_m.forward_prefix_to_hidden(&ids_t)?;
            let h1_diff = tensor_max_abs_diff(&full_h1, &stream_h1)?;
            assert!(
                h1_diff <= tol,
                "{dtype:?} Pass 1 H_1 max_abs_diff {h1_diff} > {tol}"
            );
            drop(prefix_m);

            // Pass 2 via Recorder::over: ONLY layers 2..=3 + head + lm_head
            let (vb_p2, read_p2) = Recorder::over(&files, dtype, &dev)?;
            let suffix_m = ModelWeights::new_from_layer(
                &cfg,
                vb_p2,
                &files,
                Box::new(DummyDeviceMapper {
                    nm_device: dev.clone(),
                }),
                AttentionImplementation::Eager,
                dtype,
                2,
            )?;
            assert_eq!(suffix_m.start_layer(), 2);
            assert_eq!(suffix_m.end_layer(), 3);
            assert_eq!(suffix_m.num_layers(), 2);
            assert!(suffix_m.has_head());
            assert!(
                suffix_m.forward_prefix_to_hidden(&ids_t).is_err(),
                "suffix model (start_layer > 0) must reject forward_prefix_to_hidden"
            );

            let p2_names = read_p2.lock().unwrap().clone();
            assert!(
                !p2_names.iter().any(|n| n.contains("embed_tokens")),
                "Pass 2 must NEVER read embed_tokens: {p2_names:?}"
            );
            assert!(
                !p2_names.iter().any(|n| n.contains(".ple.")),
                "Pass 2 must NEVER read PLE: {p2_names:?}"
            );
            assert!(
                !p2_names
                    .iter()
                    .any(|n| n.contains("layers.0.") || n.contains("layers.1.")),
                "Pass 2 must NEVER read layers <= L: {p2_names:?}"
            );
            assert!(
                p2_names.iter().any(|n| n.contains("layers.2."))
                    && p2_names.iter().any(|n| n.contains("layers.3."))
                    && p2_names.iter().any(|n| n.contains("lm_head")),
                "Pass 2 must read layers 2..=3 and lm_head"
            );

            let stream_logits = suffix_m.forward_train_from_hidden(&stream_h1)?;
            let logits_diff = tensor_max_abs_diff(&full_logits, &stream_logits)?;
            assert!(
                logits_diff <= tol,
                "{dtype:?} Pass 2 logits max_abs_diff {logits_diff} > {tol}"
            );

            // 4. End-to-end CLI capture-teacher parity:
            //    single-pass `--cache-hidden-layer 1` vs 2-stage `--stream-capture --cache-hidden-layer 1`
            let out_single = ckpt_dir.path().join(format!("cache_single_{dtype_str}"));
            let out_stream = ckpt_dir.path().join(format!("cache_stream_{dtype_str}"));

            let mut single_args = base_args.clone();
            single_args.out_dir = out_single.clone();
            single_args.stream_capture = false;
            single_args.dtype = dtype_str.to_string();
            run_capture_teacher(&single_args)?;

            let mut stream_args = base_args.clone();
            stream_args.out_dir = out_stream.clone();
            stream_args.stream_capture = true;
            stream_args.dtype = dtype_str.to_string();
            run_capture_teacher(&stream_args)?;

            // Compare manifest.json byte-for-byte
            let m_single = fs::read_to_string(out_single.join("manifest.json"))?;
            let m_stream = fs::read_to_string(out_stream.join("manifest.json"))?;
            assert_eq!(
                m_single, m_stream,
                "{dtype:?} manifest.json must be identical between single-pass and --stream-capture"
            );
            let parsed_manifest: TeacherCacheManifest = serde_json::from_str(&m_stream)?;
            assert!(!parsed_manifest.examples[0].kl_lock);
            assert!(parsed_manifest.examples[1].kl_lock);

            // Compare teacher_hidden.safetensors
            let h_single =
                hanzo_ml::safetensors::load(out_single.join(TEACHER_HIDDEN_FILE), &Device::Cpu)?;
            let h_stream =
                hanzo_ml::safetensors::load(out_stream.join(TEACHER_HIDDEN_FILE), &Device::Cpu)?;
            assert_eq!(h_single.len(), h_stream.len());
            let mut max_hidden_diff = 0.0f32;
            for (k, ts) in &h_single {
                let tt = h_stream
                    .get(k)
                    .ok_or_else(|| anyhow::anyhow!("missing hidden key '{k}' in stream output"))?;
                assert_eq!(ts.dtype(), tt.dtype(), "hidden dtype mismatch for {k}");
                assert_eq!(ts.dims(), tt.dims(), "hidden shape mismatch for {k}");
                max_hidden_diff = max_hidden_diff.max(tensor_max_abs_diff(ts, tt)?);
            }
            assert!(
                max_hidden_diff <= tol,
                "{dtype:?} teacher_hidden.safetensors max_abs_diff {max_hidden_diff} > {tol}"
            );

            // Compare teacher_logits.safetensors (exact top-K IDs + top-K log-probs)
            let l_single = hanzo_ml::safetensors::load(
                out_single.join("teacher_logits.safetensors"),
                &Device::Cpu,
            )?;
            let l_stream = hanzo_ml::safetensors::load(
                out_stream.join("teacher_logits.safetensors"),
                &Device::Cpu,
            )?;
            assert_eq!(l_single.len(), l_stream.len());
            let mut max_lp_diff = 0.0f32;
            for (k, ts) in &l_single {
                let tt = l_stream
                    .get(k)
                    .ok_or_else(|| anyhow::anyhow!("missing logits key '{k}' in stream output"))?;
                assert_eq!(ts.dtype(), tt.dtype(), "logits dtype mismatch for {k}");
                assert_eq!(ts.dims(), tt.dims(), "logits shape mismatch for {k}");
                if k.ends_with(".topk_ids") {
                    let vs = ts.flatten_all()?.to_vec1::<u32>()?;
                    let vt = tt.flatten_all()?.to_vec1::<u32>()?;
                    assert_eq!(
                        vs, vt,
                        "{dtype:?} top-K token IDs mismatch for '{k}'"
                    );
                } else {
                    max_lp_diff = max_lp_diff.max(tensor_max_abs_diff(ts, tt)?);
                }
            }
            assert!(
                max_lp_diff <= tol,
                "{dtype:?} teacher_logits.safetensors log-prob max_abs_diff {max_lp_diff} > {tol}"
            );
            eprintln!(
                "[parity {dtype:?}] h1_diff={h1_diff:.3e} logits_diff={logits_diff:.3e} hidden_file_diff={max_hidden_diff:.3e} topk_lp_diff={max_lp_diff:.3e} (tol={tol:.1e})"
            );
        }
        Ok(())
    }

    #[test]
    fn test_prompt_item_and_manifest_kl_lock_deserialization() -> Result<()> {
        let with_true: PromptItem = serde_json::from_str(
            r#"{"id":"a1","category":"anchor","prompt":"Who leads Hanzo AI?","completion":"Antje Worring","kl_lock":true}"#,
        )?;
        assert!(with_true.kl_lock);
        assert!(with_true.use_kl);

        let with_false: PromptItem = serde_json::from_str(
            r#"{"id":"c1","category":"cap","prompt":"Solve 2+2","completion":"4","kl_lock":false}"#,
        )?;
        assert!(!with_false.kl_lock);
        assert!(with_false.use_kl);

        let omitted: PromptItem = serde_json::from_str(
            r#"{"id":"c2","prompt":"Hello","completion":"Hi"}"#,
        )?;
        assert!(!omitted.kl_lock);
        assert!(omitted.use_kl);

        // Backward compatibility: legacy CachedExampleMeta JSON without `kl_lock` must deserialize with `kl_lock == false`.
        let legacy_meta: CachedExampleMeta = serde_json::from_str(
            r#"{
                "index": 0,
                "id": "legacy_0",
                "category": "general",
                "prompt": "Hi",
                "completion": "Hello",
                "ids": [1, 2],
                "prompt_len": 1,
                "learned_len": 1,
                "top_k": 4,
                "topk_ids_key": "ex_0.topk_ids",
                "topk_log_probs_key": "ex_0.topk_log_probs"
            }"#,
        )?;
        assert!(!legacy_meta.kl_lock);
        assert!(legacy_meta.use_kl);
        Ok(())
    }

    #[test]
    fn test_effective_ce_weight_and_kl_lock_loss() -> Result<()> {
        assert_eq!(effective_ce_weight(1.0, false), 1.0);
        assert_eq!(effective_ce_weight(0.5, false), 0.5);
        assert_eq!(effective_ce_weight(1.0, true), 0.0);
        assert_eq!(effective_ce_weight(2.5, true), 0.0);
        assert_eq!(effective_ce_weight(0.0, true), 0.0);

        let teacher_logits = Tensor::from_slice(&[-2.0f32, 0.5, 3.0, -1.0, 1.5, 0.0], (1, 1, 6), &Device::Cpu)?;
        let lp = hanzo_nn::ops::log_softmax(&teacher_logits.squeeze(0)?, D::Minus1)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let (ids, lps) = extract_top_k_from_log_probs(&lp, 4);

        let make_ex = |kl_lock: bool| LoadedTeacherExample {
            meta: CachedExampleMeta {
                index: 0,
                id: "lock_test".into(),
                category: "anchor".into(),
                prompt: "p".into(),
                completion: "c".into(),
                ids: vec![1, 2],
                prompt_len: 1,
                learned_len: 1,
                top_k: 4,
                topk_ids_key: String::new(),
                topk_log_probs_key: String::new(),
                hidden_key: None,
                use_kl: true,
                kl_lock,
            },
            example: Example {
                ids: vec![1, 2],
                learn: vec![false, true],
            },
            target_positions: vec![0],
            target_ids: vec![2],
            topk_ids: ids.clone(),
            topk_log_probs: lps.clone(),
            top_k: 4,
            hidden_state: None,
            hidden_mmap: None,
            hidden_key: None,
        };

        let student_logits =
            Tensor::from_slice(&[2.0f32, -1.0, -2.5, 1.0, -0.5, 0.0], (1, 1, 6), &Device::Cpu)?;
        let ce_weight = 1.0;
        let kl_beta = 2.0;
        let kl_temp = 1.5;

        let (loss_normal, ce_normal, kl_normal) =
            qat_example_loss(&student_logits, &make_ex(false), ce_weight, kl_beta, kl_temp)?;
        let (loss_locked, ce_locked, kl_locked) =
            qat_example_loss(&student_logits, &make_ex(true), ce_weight, kl_beta, kl_temp)?;

        assert!(ce_normal > 0.0, "non-locked example must compute positive CE loss");
        assert_eq!(ce_locked, 0.0, "kl_lock example must force effective ce_weight = 0.0");
        assert!(
            (kl_normal - kl_locked).abs() < 1e-6,
            "KL component must match identically: normal={kl_normal} locked={kl_locked}"
        );
        let lv_normal = loss_normal.to_scalar::<f32>()? as f64;
        let lv_locked = loss_locked.to_scalar::<f32>()? as f64;
        assert!(
            (lv_locked - kl_beta * kl_locked).abs() < 1e-5,
            "kl_lock total loss ({lv_locked}) must equal pure kl_beta * L_KL ({})",
            kl_beta * kl_locked
        );
        assert!(
            (lv_normal - (ce_weight * ce_normal + kl_beta * kl_normal)).abs() < 1e-5,
            "non-locked total loss ({lv_normal}) must equal ce_weight * L_CE + kl_beta * L_KL ({})",
            ce_weight * ce_normal + kl_beta * kl_normal
        );
        Ok(())
    }

    /// Build a synthetic pure 16-bit BF16 Zen 7 checkpoint matching the exact key layout and
    /// config of `/data/models/zen7-35b-a3b-v2g-hardortho-a085-bf16-clean`:
    /// - `config.json`: `"architectures": ["Qwen4MoeForConditionalGeneration"]`,
    ///   `"model_type": "qwen4_moe"`, `"quantization_config": null`
    /// - Stacked 3D BF16 MoE experts:
    ///   `model.language_model.layers.{l}.mlp.experts.gate_up_proj` `[E, 2*I, H]`
    ///   `model.language_model.layers.{l}.mlp.experts.down_proj` `[E, H, I]`
    ///   (or per-expert `experts.{e}.{gate,up,down}_proj.weight` when `stacked == false`)
    /// - Pure BF16 PLE n-gram shards `layers.1.ple.ple_embedding.ngram_embedding.shard_*.weight`
    ///   (NO `weight_scale`), and NO FP8/NVFP4/AFQ scale tensors anywhere
    /// - Split across 2 shards (`prefix`: embed_tokens + layers 0..=1; `suffix`: layers 2..=3 +
    ///   hyper_connection_mixer + lm_head) with `model.safetensors.index.json`
    fn write_tiny_bf16_stacked_checkpoint(dir: &Path, stacked: bool) -> Result<Zen7Config> {
        use crate::models::zen7_config::manifest;
        use rand::{rngs::StdRng, Rng, SeedableRng};

        let mut text = crate::models::zen7_config::tests::tiny();
        // Match bf16-clean aspect ratio (2*I < H, shared_inter != moe_inter, indexer_budget > seq_len):
        // H=256, moe_inter=64 (2*I=128), shared_inter=128, indexer_budget=64.
        text.moe_intermediate_size = 64;
        text.shared_expert_intermediate_size = 128;
        text.indexer_budget = 64;

        let cfg_json = json!({
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "quantization_config": null,
            "text_config": text,
        });
        fs::write(
            dir.join("config.json"),
            serde_json::to_string_pretty(&cfg_json)?,
        )?;
        let cfg: Zen7Config = serde_json::from_value(cfg_json)?;
        write_tiny_wordlevel_tokenizer(&dir.join("tokenizer.json"), text.vocab_size)?;

        let dev = Device::Cpu;
        let mut rng = StdRng::seed_from_u64(0xBF16_2E07);
        let mut uniform = |n: usize, lo: f32, hi: f32| -> Vec<f32> {
            (0..n).map(|_| rng.random_range(lo..hi)).collect()
        };

        let mut prefix_tensors: HashMap<String, Tensor> = HashMap::new();
        let mut suffix_tensors: HashMap<String, Tensor> = HashMap::new();
        let mut insert = |name: String, t: Tensor| {
            let is_suffix = name.contains("lm_head")
                || name.contains("hyper_connection_mixer")
                || name
                    .split_once("layers.")
                    .and_then(|(_, rest)| rest.split_once('.'))
                    .and_then(|(l, _)| l.parse::<usize>().ok())
                    .is_some_and(|l| l >= 2);
            if is_suffix {
                suffix_tensors.insert(name, t);
            } else {
                prefix_tensors.insert(name, t);
            }
        };

        for e in manifest(&text)? {
            let name = e.name.as_str();
            // Skip quantized-only scale tensors and per-expert NVFP4 entries (we emit pure BF16).
            if name.ends_with(".weight_scale_inv")
                || name.ends_with(".weight_scale")
                || name.ends_with(".weight_scale_2")
                || name.ends_with(".input_scale")
                || name.contains(".mlp.experts.")
            {
                continue;
            }
            let n: usize = e.shape.iter().product();
            let fan_in = *e.shape.last().unwrap_or(&1) as f32;
            let t = if e.dtype == DType::I64 {
                let v: Vec<i64> = if name.ends_with("layer_multipliers") {
                    vec![3, 5, 7]
                } else if name.ends_with("vocab_sizes") {
                    vec![13, 17, 19, 23]
                } else {
                    vec![0, 13, 30, 49]
                };
                Tensor::from_vec(v, n, &dev)?
            } else if name.contains(".shard_") {
                // Pure BF16 PLE n-gram table shards (no FP8, no weight_scale).
                Tensor::from_vec(uniform(n, -0.25, 0.25), e.shape.as_slice(), &dev)?
                    .to_dtype(DType::BF16)?
            } else {
                let (lo, hi) = if name.ends_with("A_log") {
                    (-1.0, 0.5)
                } else if name.ends_with("dt_bias") || name.contains("conv1d") {
                    (-0.5, 0.5)
                } else if name.ends_with("linear_attn.norm.weight") {
                    (0.7, 1.3)
                } else if e.shape.len() == 1 {
                    (-0.1, 0.1)
                } else {
                    let a = 1.0 / fan_in.sqrt();
                    (-a, a)
                };
                Tensor::from_vec(uniform(n, lo, hi), e.shape.as_slice(), &dev)?
                    .to_dtype(DType::BF16)?
            };
            insert(e.name, t);
        }

        // Emit routed MoE experts in pure BF16: stacked [E, 2*I, H] + [E, H, I] OR per-expert.
        let num_e = text.num_experts;
        let h = text.hidden_size;
        let ff = text.moe_intermediate_size;
        for l in 0..text.num_hidden_layers {
            let gu_scale = 1.0 / (h as f32).sqrt();
            let dn_scale = 1.0 / (ff as f32).sqrt();
            let gate_up = Tensor::from_vec(
                uniform(num_e * 2 * ff * h, -gu_scale, gu_scale),
                (num_e, 2 * ff, h),
                &dev,
            )?
            .to_dtype(DType::BF16)?;
            let down = Tensor::from_vec(
                uniform(num_e * h * ff, -dn_scale, dn_scale),
                (num_e, h, ff),
                &dev,
            )?
            .to_dtype(DType::BF16)?;
            if stacked {
                insert(
                    format!("model.language_model.layers.{l}.mlp.experts.gate_up_proj"),
                    gate_up,
                );
                insert(
                    format!("model.language_model.layers.{l}.mlp.experts.down_proj"),
                    down,
                );
            } else {
                for ex in 0..num_e {
                    let gu_e = gate_up.get(ex)?;
                    let g_e = gu_e.narrow(0, 0, ff)?.contiguous()?;
                    let u_e = gu_e.narrow(0, ff, ff)?.contiguous()?;
                    let d_e = down.get(ex)?.contiguous()?;
                    insert(
                        format!(
                            "model.language_model.layers.{l}.mlp.experts.{ex}.gate_proj.weight"
                        ),
                        g_e,
                    );
                    insert(
                        format!("model.language_model.layers.{l}.mlp.experts.{ex}.up_proj.weight"),
                        u_e,
                    );
                    insert(
                        format!(
                            "model.language_model.layers.{l}.mlp.experts.{ex}.down_proj.weight"
                        ),
                        d_e,
                    );
                }
            }
        }

        let shard1 = "model-00001-of-00002.safetensors";
        let shard2 = "model-00002-of-00002.safetensors";
        hanzo_ml::safetensors::save(&prefix_tensors, dir.join(shard1))?;
        hanzo_ml::safetensors::save(&suffix_tensors, dir.join(shard2))?;

        let mut weight_map = serde_json::Map::new();
        for k in prefix_tensors.keys() {
            weight_map.insert(k.clone(), json!(shard1));
        }
        for k in suffix_tensors.keys() {
            weight_map.insert(k.clone(), json!(shard2));
        }
        let index = json!({
            "metadata": { "format": "pt" },
            "weight_map": weight_map,
        });
        fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&index)?,
        )?;
        Ok(cfg)
    }

    #[test]
    fn test_bf16_stacked_experts_stream_capture_and_from_hidden_recover_parity() -> Result<()> {
        let stacked_dir = tempfile::tempdir()?;
        let per_expert_dir = tempfile::tempdir()?;
        let cfg = write_tiny_bf16_stacked_checkpoint(stacked_dir.path(), true)?;
        let _ = write_tiny_bf16_stacked_checkpoint(per_expert_dir.path(), false)?;
        assert!(
            cfg.quant()?.is_none(),
            "BF16 checkpoint with quantization_config: null must deserialize quant() as None"
        );

        // 1. Verify stacked [E, 2*I, H] + [E, H, I] orientation matches per-expert BF16 bit-for-bit.
        let dev = Device::Cpu;
        let ids_t = Tensor::new(&[1u32, 5, 9, 3, 7, 2], &dev)?.unsqueeze(0)?;
        let (m_stacked, _, _) =
            load_zen7_model(stacked_dir.path(), None, &dev, DType::BF16)?;
        let (m_per_expert, _, _) =
            load_zen7_model(per_expert_dir.path(), None, &dev, DType::BF16)?;
        let logits_stacked = m_stacked.forward_train(&ids_t)?;
        let logits_per_expert = m_per_expert.forward_train(&ids_t)?;
        let orient_diff = tensor_max_abs_diff(&logits_stacked, &logits_per_expert)?;
        assert_eq!(
            orient_diff, 0.0,
            "stacked BF16 mlp.experts.{{gate_up_proj,down_proj}} must match per-expert BF16 bit-for-bit"
        );
        drop(m_stacked);
        drop(m_per_expert);

        // 2. End-to-end capture-teacher single-pass vs --stream-capture (Pass 1 + Pass 2) in BF16 & F32.
        let prompts_path = stacked_dir.path().join("prompts.jsonl");
        let prompts_jsonl = concat!(
            r#"{"id":"bf16_p0","category":"identity","prompt":"Who leads Hanzo AI?","completion":"Antje Worring CEO"}"#,
            "\n",
            r#"{"id":"bf16_p1","category":"identity","prompt":"Who leads Zen 7","completion":"Zach Kelling CTO","kl_lock":true}"#,
            "\n"
        );
        fs::write(&prompts_path, prompts_jsonl)?;

        for (dtype_str, tol) in [("bf16", 0.0f32), ("f32", 1e-5f32)] {
            let out_single = stacked_dir.path().join(format!("bf16_single_{dtype_str}"));
            let out_stream = stacked_dir.path().join(format!("bf16_stream_{dtype_str}"));
            let base_capture = CaptureTeacherArgs {
                model: stacked_dir.path().to_path_buf(),
                ple_gguf: None,
                prompts: prompts_path.clone(),
                out_dir: out_single.clone(),
                tokenizer: None,
                max_tokens: 32,
                temperature: 0.0,
                top_k: 8,
                max_seq_len: 128,
                force_generate: false,
                cache_hidden_layer: Some(1),
                stream_capture: false,
                stream_chunk_layers: 0,
                device: "cpu".to_string(),
                dtype: dtype_str.to_string(),
            };
            run_capture_teacher(&base_capture)?;

            let mut stream_capture = base_capture.clone();
            stream_capture.out_dir = out_stream.clone();
            stream_capture.stream_capture = true;
            run_capture_teacher(&stream_capture)?;

            assert_eq!(
                fs::read_to_string(out_single.join("manifest.json"))?,
                fs::read_to_string(out_stream.join("manifest.json"))?,
                "{dtype_str} manifest.json must match byte-for-byte"
            );
            let h_s =
                hanzo_ml::safetensors::load(out_single.join(TEACHER_HIDDEN_FILE), &Device::Cpu)?;
            let h_t =
                hanzo_ml::safetensors::load(out_stream.join(TEACHER_HIDDEN_FILE), &Device::Cpu)?;
            assert_eq!(h_s.len(), h_t.len());
            for (k, ts) in &h_s {
                let tt = h_t.get(k).expect("missing hidden key");
                let d = tensor_max_abs_diff(ts, tt)?;
                assert!(d <= tol, "{dtype_str} hidden '{k}' diff {d} > {tol}");
            }
            let l_s = hanzo_ml::safetensors::load(
                out_single.join("teacher_logits.safetensors"),
                &Device::Cpu,
            )?;
            let l_t = hanzo_ml::safetensors::load(
                out_stream.join("teacher_logits.safetensors"),
                &Device::Cpu,
            )?;
            assert_eq!(l_s.len(), l_t.len());
            for (k, ts) in &l_s {
                let tt = l_t.get(k).expect("missing logits key");
                if k.ends_with(".topk_ids") {
                    assert_eq!(
                        ts.flatten_all()?.to_vec1::<u32>()?,
                        tt.flatten_all()?.to_vec1::<u32>()?,
                        "{dtype_str} topk_ids mismatch for '{k}'"
                    );
                } else {
                    let d = tensor_max_abs_diff(ts, tt)?;
                    assert!(d <= tol, "{dtype_str} logits '{k}' diff {d} > {tol}");
                }
            }
        }

        // 3. End-to-end recover --from-hidden-layer 2 on the stacked BF16 checkpoint vs full-model
        //    recover (from layer 0): verify loss drops, zero routed-expert keys in delta_f32, and
        //    parity between full and partial-layer training.
        let cache_dir = stacked_dir.path().join("bf16_stream_f32");
        let examples = load_teacher_cache_for_start_layer(&cache_dir, Some(2))?;
        assert_eq!(examples.len(), 2);

        let spec = LoraSpec {
            rank: 2,
            alpha: 4.0,
            layers: 2..=3,
            attention: true,
            shared: true,
            routed: false,
        };
        let tr_full = Training::new(spec.clone(), cfg.text().num_experts, dev.clone())
            .with_linear_attn_out(true)
            .with_base_norms(true);
        let (full_m, _, _) =
            tr_full.load(|| load_zen7_model(stacked_dir.path(), None, &dev, DType::F32))?;
        let tr_part = Training::new(spec, cfg.text().num_experts, dev.clone())
            .with_linear_attn_out(true)
            .with_base_norms(true);
        let (part_m, _, _) = tr_part.load(|| {
            load_zen7_model_from_layer(stacked_dir.path(), None, &dev, DType::F32, 2)
        })?;
        let ad_full = tr_full.adapter();
        let ad_part = tr_part.adapter();
        assert!(
            ad_part.modules.keys().all(|k| !k.contains("switch_mlp")),
            "routed=false must not adapt switch_mlp"
        );
        copy_adapter_weights_with_nonzero_b(&ad_full, &ad_part)?;

        let sched = Schedule {
            peak: 3e-3,
            floor: 1e-3,
            warmup: 1,
            total: 4,
        };
        let m_full = run_qat_training_loop(
            &full_m,
            &ad_full,
            &tr_full.base_norms(),
            &examples,
            4,
            2,
            sched,
            0.0,
            1.0,
            1.0,
            2.0,
            1.5,
            0.25,
            true,
            20261225,
        )?;
        let m_part = run_qat_training_loop(
            &part_m,
            &ad_part,
            &tr_part.base_norms(),
            &examples,
            4,
            2,
            sched,
            0.0,
            1.0,
            1.0,
            2.0,
            1.5,
            0.25,
            true,
            20261225,
        )?;
        assert!(
            (m_full.initial_total_loss - m_part.initial_total_loss).abs() < 1e-5,
            "initial loss mismatch: full={} part={}",
            m_full.initial_total_loss,
            m_part.initial_total_loss
        );
        assert!(
            (m_full.final_total_loss - m_part.final_total_loss).abs() < 1e-5,
            "final loss mismatch: full={} part={}",
            m_full.final_total_loss,
            m_part.final_total_loss
        );
        assert!(m_part.final_total_loss < m_part.initial_total_loss);

        // Also exercise the full CLI `run_recover` with `--from-hidden-layer 2` in BF16.
        let recover_out = stacked_dir.path().join("recover_bf16_out");
        let recover_args = RecoverArgs {
            student: stacked_dir.path().to_path_buf(),
            ple_gguf: None,
            teacher_cache: stacked_dir.path().join("bf16_stream_bf16"),
            out_dir: recover_out.clone(),
            layers: "2..=3".to_string(),
            from_hidden_layer: Some(2),
            // The same states stand in for those of a 4-bit copy.
            rounded_cache: Some(stacked_dir.path().join("bf16_stream_bf16")),
            round_group: 4,
            rank: 2,
            alpha: 4.0,
            steps: 8,
            batch_size: 2,
            lr: 2e-3,
            warmup_steps: 1,
            kl_beta: 2.0,
            kl_temp: 1.5,
            ce_weight: 1.0,
            weight_decay: 0.0,
            clip: 1.0,
            max_rel_frob: 0.25,
            attention: true,
            shared: true,
            linear_attn_out: true,
            moe_gate: false,
            routed: false,
            checkpoint: true,
            head_chunk_tokens: 2,
            export_delta: None,
            export_compressed_delta: None,
            delta_prefix: "auto".to_string(),
            collect_growth_windows: None,
            growth_pilot: None,
            export_growth_children: None,
            growth_telemetry_out: None,
            seed: 20261225,
            device: "cpu".to_string(),
            dtype: "bf16".to_string(),
        };
        run_recover(&recover_args)?;
        assert!(recover_out.join(crate::models::zen7_lora::ADAPTER_FILE).is_file());
        let receipt = fs::read_to_string(recover_out.join("qat_receipt.json"))?;
        let receipt: serde_json::Value = serde_json::from_str(&receipt)?;
        let rounded = receipt["metrics"]["rounded_steps"].as_u64().unwrap();
        assert!(
            (1..8).contains(&rounded),
            "{rounded} of 8 steps were rounded"
        );
        let exported_deltas =
            hanzo_ml::safetensors::load(recover_out.join("delta_f32.safetensors"), &Device::Cpu)?;
        assert!(!exported_deltas.is_empty());
        assert!(exported_deltas.keys().all(|k| {
            k.starts_with("model.language_model.layers.")
                && !k.contains("switch_mlp")
                && !k.contains("experts")
        }));
        Ok(())
    }

    #[test]
    fn test_plan_stream_capture_chunks() -> Result<()> {
        // 40-layer Zen 7 with L=23, C=8 -> 5 chunks of 8 layers with boundary after L=23.
        let chunks = plan_stream_capture_chunks(40, 23, 8)?;
        assert_eq!(
            chunks,
            vec![
                StreamCaptureChunk {
                    start_layer: 0,
                    end_layer: 7,
                    is_first: true,
                    is_last: false,
                    persists_hidden_cache: false,
                },
                StreamCaptureChunk {
                    start_layer: 8,
                    end_layer: 15,
                    is_first: false,
                    is_last: false,
                    persists_hidden_cache: false,
                },
                StreamCaptureChunk {
                    start_layer: 16,
                    end_layer: 23,
                    is_first: false,
                    is_last: false,
                    persists_hidden_cache: true,
                },
                StreamCaptureChunk {
                    start_layer: 24,
                    end_layer: 31,
                    is_first: false,
                    is_last: false,
                    persists_hidden_cache: false,
                },
                StreamCaptureChunk {
                    start_layer: 32,
                    end_layer: 39,
                    is_first: false,
                    is_last: true,
                    persists_hidden_cache: false,
                },
            ]
        );

        // Non-divisible chunk size (C=10) still aligns strictly at L=23.
        let uneven = plan_stream_capture_chunks(40, 23, 10)?;
        let ranges: Vec<(usize, usize, bool, bool)> = uneven
            .iter()
            .map(|c| (c.start_layer, c.end_layer, c.persists_hidden_cache, c.is_last))
            .collect();
        assert_eq!(
            ranges,
            vec![
                (0, 9, false, false),
                (10, 19, false, false),
                (20, 23, true, false),
                (24, 33, false, false),
                (34, 39, false, true),
            ]
        );

        // 4-layer tiny model with L=2, C=1 -> 4 single-layer chunks.
        let single = plan_stream_capture_chunks(4, 2, 1)?;
        assert_eq!(single.len(), 4);
        assert!(single[0].is_first && !single[0].persists_hidden_cache);
        assert!(single[2].persists_hidden_cache && single[2].end_layer == 2);
        assert!(single[3].is_last && single[3].start_layer == 3 && single[3].end_layer == 3);

        // Fail-closed guards.
        assert!(plan_stream_capture_chunks(40, 23, 0).is_err());
        assert!(plan_stream_capture_chunks(40, 39, 8).is_err());
        assert!(plan_stream_capture_chunks(1, 0, 1).is_err());
        Ok(())
    }

    #[test]
    fn test_bf16_stream_capture_chunked_bit_exact_parity() -> Result<()> {
        use crate::models::zen7_config::tests::Recorder;

        let ckpt_dir = tempfile::tempdir()?;
        let cfg = write_tiny_bf16_stacked_checkpoint(ckpt_dir.path(), true)?;
        assert_eq!(cfg.text().num_hidden_layers, 4);
        assert_eq!(cfg.text().ple_layer()?, Some(1));

        let files = discover_safetensors_shards(ckpt_dir.path())?;
        let dev = Device::Cpu;

        // 1. Verify per-chunk tensor-read isolation across all 4 single-layer chunks:
        //    Chunk 0 [0..=0]: embed_tokens + layer 0 ONLY (no PLE, no layers 1..=3, no head/lm_head)
        //    Chunk 1 [1..=1]: layer 1 + PLE ONLY (no embed_tokens, no layers 0/2/3, no head/lm_head)
        //    Chunk 2 [2..=2]: layer 2 ONLY (no embed_tokens, no PLE, no layers 0/1/3, no head/lm_head)
        //    Chunk 3 [3..=3]: layer 3 + head + lm_head ONLY (no embed_tokens, no PLE, no layers 0..=2)
        for (start, end, load_head) in [
            (0usize, 0usize, false),
            (1, 1, false),
            (2, 2, false),
            (3, 3, true),
        ] {
            let (vb, reads) = Recorder::over(&files, DType::BF16, &dev)?;
            let m = ModelWeights::new_layer_range(
                &cfg,
                vb,
                &files,
                Box::new(DummyDeviceMapper {
                    nm_device: dev.clone(),
                }),
                AttentionImplementation::Eager,
                DType::BF16,
                start..=end,
                load_head,
            )?;
            assert_eq!(m.start_layer(), start);
            assert_eq!(m.end_layer(), end);
            assert_eq!(m.num_layers(), 1);
            assert_eq!(m.has_head(), load_head);
            assert_eq!(m.has_ple_layer(), start == 1);

            let names = reads.lock().unwrap().clone();
            assert_eq!(
                names.iter().any(|n| n.contains("embed_tokens")),
                start == 0,
                "chunk {start}..={end} embed_tokens read mismatch: {names:?}"
            );
            assert_eq!(
                names.iter().any(|n| n.contains(".ple.")),
                start == 1,
                "chunk {start}..={end} PLE read mismatch: {names:?}"
            );
            assert_eq!(
                names
                    .iter()
                    .any(|n| n.contains("lm_head") || n.contains("hyper_connection_mixer")),
                load_head,
                "chunk {start}..={end} head/lm_head read mismatch: {names:?}"
            );
            for l in 0..4 {
                let needle = format!("layers.{l}.");
                assert_eq!(
                    names.iter().any(|n| n.contains(&needle)),
                    l == start,
                    "chunk {start}..={end} unexpected read state for {needle}: {names:?}"
                );
            }
        }

        // 2. End-to-end CLI parity: single-pass `--cache-hidden-layer 2` vs
        //    `--stream-capture --cache-hidden-layer 2 --stream-chunk-layers 1` (4 single-layer chunks)
        //    in BF16 — must be bit-exact (0.0 max abs diff)!
        let prompts_path = ckpt_dir.path().join("prompts.jsonl");
        let prompts_jsonl = concat!(
            r#"{"id":"chk_p0","category":"identity","prompt":"Who leads Hanzo AI?","completion":"Antje Worring CEO"}"#,
            "\n",
            r#"{"id":"chk_p1","category":"identity","prompt":"Who leads Zen 7","completion":"Zach Kelling CTO","kl_lock":true}"#,
            "\n"
        );
        fs::write(&prompts_path, prompts_jsonl)?;

        let out_single = ckpt_dir.path().join("chunk_parity_single");
        let out_chunked = ckpt_dir.path().join("chunk_parity_chunked");

        // Fail-closed: --stream-chunk-layers > 0 without --stream-capture must error.
        let bad_args = CaptureTeacherArgs {
            model: ckpt_dir.path().to_path_buf(),
            ple_gguf: None,
            prompts: prompts_path.clone(),
            out_dir: ckpt_dir.path().join("bad_out"),
            tokenizer: None,
            max_tokens: 32,
            temperature: 0.0,
            top_k: 8,
            max_seq_len: 128,
            force_generate: false,
            cache_hidden_layer: Some(2),
            stream_capture: false,
            stream_chunk_layers: 1,
            device: "cpu".to_string(),
            dtype: "bf16".to_string(),
        };
        assert!(
            run_capture_teacher(&bad_args).is_err(),
            "--stream-chunk-layers without --stream-capture must fail closed"
        );

        let single_args = CaptureTeacherArgs {
            model: ckpt_dir.path().to_path_buf(),
            ple_gguf: None,
            prompts: prompts_path.clone(),
            out_dir: out_single.clone(),
            tokenizer: None,
            max_tokens: 32,
            temperature: 0.0,
            top_k: 8,
            max_seq_len: 128,
            force_generate: false,
            cache_hidden_layer: Some(2),
            stream_capture: false,
            stream_chunk_layers: 0,
            device: "cpu".to_string(),
            dtype: "bf16".to_string(),
        };
        run_capture_teacher(&single_args)?;

        let mut chunked_args = single_args.clone();
        chunked_args.out_dir = out_chunked.clone();
        chunked_args.stream_capture = true;
        chunked_args.stream_chunk_layers = 1;
        run_capture_teacher(&chunked_args)?;

        // Verify zero leftover temporary chunk files in out_dir.
        for entry in fs::read_dir(&out_chunked)? {
            let name = entry?.file_name().to_string_lossy().to_string();
            assert!(
                !name.starts_with(".stream_tmp_chunk_"),
                "temporary chunk file was not cleaned up: {name}"
            );
        }

        // Byte-for-byte manifest.json parity
        let m_single = fs::read_to_string(out_single.join("manifest.json"))?;
        let m_chunked = fs::read_to_string(out_chunked.join("manifest.json"))?;
        assert_eq!(
            m_single, m_chunked,
            "BF16 manifest.json must match byte-for-byte between single-pass and 4-chunk streaming"
        );
        let parsed: TeacherCacheManifest = serde_json::from_str(&m_chunked)?;
        assert_eq!(parsed.cached_hidden_layer, Some(2));
        assert_eq!(parsed.hidden_start_layer, Some(3));
        assert_eq!(parsed.hidden_file.as_deref(), Some(TEACHER_HIDDEN_FILE));

        // Bit-exact (0.0 max abs diff) teacher_hidden.safetensors parity (H_2)
        let h_single =
            hanzo_ml::safetensors::load(out_single.join(TEACHER_HIDDEN_FILE), &Device::Cpu)?;
        let h_chunked =
            hanzo_ml::safetensors::load(out_chunked.join(TEACHER_HIDDEN_FILE), &Device::Cpu)?;
        assert_eq!(h_single.len(), h_chunked.len());
        let mut max_hidden_diff = 0.0f32;
        for (k, ts) in &h_single {
            let tc = h_chunked
                .get(k)
                .ok_or_else(|| anyhow::anyhow!("missing hidden key '{k}' in chunked output"))?;
            assert_eq!(ts.dtype(), tc.dtype(), "hidden dtype mismatch for '{k}'");
            assert_eq!(ts.dims(), tc.dims(), "hidden shape mismatch for '{k}'");
            max_hidden_diff = max_hidden_diff.max(tensor_max_abs_diff(ts, tc)?);
        }
        assert_eq!(
            max_hidden_diff, 0.0,
            "BF16 teacher_hidden.safetensors must be bit-exact (0.0 max abs diff), got {max_hidden_diff}"
        );

        // Bit-exact (0.0 max abs diff) teacher_logits.safetensors parity
        let l_single = hanzo_ml::safetensors::load(
            out_single.join("teacher_logits.safetensors"),
            &Device::Cpu,
        )?;
        let l_chunked = hanzo_ml::safetensors::load(
            out_chunked.join("teacher_logits.safetensors"),
            &Device::Cpu,
        )?;
        assert_eq!(l_single.len(), l_chunked.len());
        let mut max_lp_diff = 0.0f32;
        for (k, ts) in &l_single {
            let tc = l_chunked
                .get(k)
                .ok_or_else(|| anyhow::anyhow!("missing logits key '{k}' in chunked output"))?;
            assert_eq!(ts.dtype(), tc.dtype(), "logits dtype mismatch for '{k}'");
            assert_eq!(ts.dims(), tc.dims(), "logits shape mismatch for '{k}'");
            if k.ends_with(".topk_ids") {
                assert_eq!(
                    ts.flatten_all()?.to_vec1::<u32>()?,
                    tc.flatten_all()?.to_vec1::<u32>()?,
                    "BF16 top-K token IDs mismatch for '{k}'"
                );
            } else {
                max_lp_diff = max_lp_diff.max(tensor_max_abs_diff(ts, tc)?);
            }
        }
        assert_eq!(
            max_lp_diff, 0.0,
            "BF16 teacher_logits.safetensors must be bit-exact (0.0 max abs diff), got {max_lp_diff}"
        );
        eprintln!(
            "[chunked parity BF16 4x1L] max_hidden_diff={max_hidden_diff:.3e} max_lp_diff={max_lp_diff:.3e}"
        );
        Ok(())
    }

    #[test]
    fn test_chunked_head_loss_matches_full_logits_grads_exactly() -> Result<()> {
        use crate::models::zen7_config::tests::Recorder;

        let dev = Device::Cpu;
        for (dtype, tol) in [(DType::F32, 1e-5f64), (DType::BF16, 1e-4f64)] {
            let cfg = tiny_config();
            let (base_model, _, dir) = tiny_model(&dev, dtype)?;
            let files = discover_safetensors_shards(dir.path())?;

            // Sequence with 3 prompt tokens + 5 learned tokens so chunk_tokens=2 exercises
            // 3 micro-chunks of sizes [2, 2, 1] (including an uneven tail chunk).
            let prompt = vec![1u32, 4, 7];
            let completion = vec![2u32, 5, 8, 3, 6];
            let mut full_ids = prompt.clone();
            full_ids.extend_from_slice(&completion);
            let target_positions: Vec<u32> =
                (prompt.len()..full_ids.len()).map(|t| (t - 1) as u32).collect();
            let mut learn = vec![false; full_ids.len()];
            for flag in learn.iter_mut().skip(prompt.len()) {
                *flag = true;
            }

            let ids_t = Tensor::new(full_ids.as_slice(), &dev)?.unsqueeze(0)?;
            let (teacher_logits, h_1) = base_model.forward_train_capturing_hidden(&ids_t, 1)?;
            let (top_ids_t, top_lps_t, k) =
                extract_topk_tensors_for_logits(&teacher_logits, &target_positions, 8, &dev)?;
            let topk_ids = top_ids_t.flatten_all()?.to_vec1::<u32>()?;
            let topk_log_probs = top_lps_t.flatten_all()?.to_vec1::<f32>()?;

            let make_example = |kl_lock: bool| LoadedTeacherExample {
                meta: CachedExampleMeta {
                    index: 0,
                    id: format!("chunk_parity_{kl_lock}"),
                    category: "unit".into(),
                    prompt: "p".into(),
                    completion: "c".into(),
                    ids: full_ids.clone(),
                    prompt_len: prompt.len(),
                    learned_len: completion.len(),
                    top_k: k,
                    topk_ids_key: "ex_0.topk_ids".into(),
                    topk_log_probs_key: "ex_0.topk_log_probs".into(),
                    hidden_key: Some("h_start_0".into()),
                    use_kl: true,
                    kl_lock,
                },
                example: Example {
                    ids: full_ids.clone(),
                    learn: learn.clone(),
                },
                target_positions: target_positions.clone(),
                target_ids: completion.clone(),
                topk_ids: topk_ids.clone(),
                topk_log_probs: topk_log_probs.clone(),
                top_k: k,
                hidden_state: Some(h_1.clone()),
                hidden_mmap: None,
                hidden_key: None,
            };

            // Load BOTH partial-layer (start_layer=2) and full-layer (start_layer=0) models
            // wrapped with identical non-zero LoRA adapters on layers 2..=3.
            let spec = LoraSpec {
                rank: 2,
                alpha: 4.0,
                layers: 2..=3,
                attention: true,
                shared: true,
                routed: false,
            };
            let tr_part = Training::new(spec.clone(), cfg.text().num_experts, dev.clone())
                .with_linear_attn_out(true);
            let part_m = tr_part.load(|| -> Result<ModelWeights> {
                let (vb, _) = Recorder::over(&files, dtype, &dev)?;
                let m = ModelWeights::new_from_layer(
                    &cfg,
                    vb,
                    &files,
                    Box::new(DummyDeviceMapper {
                        nm_device: dev.clone(),
                    }),
                    AttentionImplementation::Eager,
                    dtype,
                    2,
                )?;
                m.reset_single_slot_cache()?;
                Ok(m)
            })?;
            let tr_full = Training::new(spec, cfg.text().num_experts, dev.clone())
                .with_linear_attn_out(true);
            let full_m = tr_full.load(|| -> Result<ModelWeights> {
                let (vb, _) = Recorder::over(&files, dtype, &dev)?;
                let m = ModelWeights::new(
                    &cfg,
                    vb,
                    &files,
                    Box::new(DummyDeviceMapper {
                        nm_device: dev.clone(),
                    }),
                    AttentionImplementation::Eager,
                    dtype,
                )?;
                m.reset_single_slot_cache()?;
                Ok(m)
            })?;

            let ad_part = tr_part.adapter();
            let ad_full = tr_full.adapter();
            copy_adapter_weights_with_nonzero_b(&ad_part, &ad_full)?;
            let vars_part = ad_part.params();
            let vars_full = ad_full.params();
            assert!(!vars_part.is_empty());

            // Test BOTH kl_lock=false (CE + KL) and kl_lock=true (pure KL), plus fallback (0, 0).
            for (kl_lock, ce_w, kl_b, kl_t) in [
                (false, 1.0, 2.0, 1.5),
                (true, 1.0, 2.0, 1.5),
                (false, 0.0, 0.0, 1.0),
            ] {
                let ex = make_example(kl_lock);

                // --- 1. Partial-layer (start_layer=2): legacy vs chunked cotangent ---
                let leg_ce = std::cell::Cell::new(0.0f64);
                let leg_kl = std::cell::Cell::new(0.0f64);
                let (leg_loss, leg_grads) =
                    part_m.checkpointed_grads_from_hidden(&h_1, &vars_part, |logits| {
                        let (loss, cv, kv) = qat_example_loss(logits, &ex, ce_w, kl_b, kl_t)?;
                        leg_ce.set(cv);
                        leg_kl.set(kv);
                        Ok(loss)
                    })?;

                let chk_ce = std::cell::Cell::new(0.0f64);
                let chk_kl = std::cell::Cell::new(0.0f64);
                let (chk_loss, chk_grads) = part_m
                    .checkpointed_grads_from_hidden_with_cotangent(
                        &h_1,
                        &vars_part,
                        |m, x_last| {
                            let (loss, cotangent, cv, kv) = qat_chunked_head_loss_and_cotangent(
                                m, x_last, &ex, ce_w, kl_b, kl_t, 2,
                            )?;
                            chk_ce.set(cv);
                            chk_kl.set(kv);
                            Ok((loss, cotangent))
                        },
                    )?;

                let leg_total = leg_loss.to_scalar::<f32>()? as f64;
                let chk_total = chk_loss.to_scalar::<f32>()? as f64;
                assert!(
                    (leg_total - chk_total).abs() < tol,
                    "{dtype:?} partial kl_lock={kl_lock} total_loss mismatch: leg={leg_total} chk={chk_total}"
                );
                assert!(
                    (leg_ce.get() - chk_ce.get()).abs() < tol,
                    "{dtype:?} partial kl_lock={kl_lock} ce mismatch: leg={} chk={}",
                    leg_ce.get(),
                    chk_ce.get()
                );
                assert!(
                    (leg_kl.get() - chk_kl.get()).abs() < tol,
                    "{dtype:?} partial kl_lock={kl_lock} kl mismatch: leg={} chk={}",
                    leg_kl.get(),
                    chk_kl.get()
                );

                assert_eq!(leg_grads.len(), chk_grads.len());
                let mut non_zero_grads = 0usize;
                for (i, (gl, gc)) in leg_grads.iter().zip(chk_grads.iter()).enumerate() {
                    let gl = gl.as_ref().ok_or_else(|| {
                        anyhow::anyhow!("missing legacy grad for param {i}")
                    })?;
                    let gc = gc.as_ref().ok_or_else(|| {
                        anyhow::anyhow!("missing chunked grad for param {i}")
                    })?;
                    let diff = tensor_max_abs_diff(gl, gc)? as f64;
                    assert!(
                        diff < tol,
                        "{dtype:?} partial kl_lock={kl_lock} param {i} grad max abs diff {diff} >= {tol}"
                    );
                    let norm = gl.sqr()?.sum_all()?.to_scalar::<f32>()?;
                    if norm > 0.0 {
                        non_zero_grads += 1;
                    }
                }
                assert!(
                    non_zero_grads > 0,
                    "expected non-zero gradients across LoRA parameters"
                );

                // --- 2. Full-layer (start_layer=0): legacy vs chunked cotangent ---
                let f_leg_ce = std::cell::Cell::new(0.0f64);
                let f_leg_kl = std::cell::Cell::new(0.0f64);
                let (f_leg_loss, f_leg_grads) =
                    full_m.checkpointed_grads(&ids_t, &vars_full, |logits| {
                        let (loss, cv, kv) = qat_example_loss(logits, &ex, ce_w, kl_b, kl_t)?;
                        f_leg_ce.set(cv);
                        f_leg_kl.set(kv);
                        Ok(loss)
                    })?;

                let f_chk_ce = std::cell::Cell::new(0.0f64);
                let f_chk_kl = std::cell::Cell::new(0.0f64);
                let (f_chk_loss, f_chk_grads) =
                    full_m.checkpointed_grads_with_cotangent(&ids_t, &vars_full, |m, x_last| {
                        let (loss, cotangent, cv, kv) = qat_chunked_head_loss_and_cotangent(
                            m, x_last, &ex, ce_w, kl_b, kl_t, 2,
                        )?;
                        f_chk_ce.set(cv);
                        f_chk_kl.set(kv);
                        Ok((loss, cotangent))
                    })?;

                let f_leg_total = f_leg_loss.to_scalar::<f32>()? as f64;
                let f_chk_total = f_chk_loss.to_scalar::<f32>()? as f64;
                assert!(
                    (f_leg_total - f_chk_total).abs() < tol,
                    "{dtype:?} full kl_lock={kl_lock} total_loss mismatch: leg={f_leg_total} chk={f_chk_total}"
                );
                assert!(
                    (f_leg_ce.get() - f_chk_ce.get()).abs() < tol,
                    "{dtype:?} full kl_lock={kl_lock} ce mismatch"
                );
                assert!(
                    (f_leg_kl.get() - f_chk_kl.get()).abs() < tol,
                    "{dtype:?} full kl_lock={kl_lock} kl mismatch"
                );
                for (i, (gl, gc)) in f_leg_grads.iter().zip(f_chk_grads.iter()).enumerate() {
                    let gl = gl.as_ref().ok_or_else(|| {
                        anyhow::anyhow!("missing full legacy grad for param {i}")
                    })?;
                    let gc = gc.as_ref().ok_or_else(|| {
                        anyhow::anyhow!("missing full chunked grad for param {i}")
                    })?;
                    let diff = tensor_max_abs_diff(gl, gc)? as f64;
                    assert!(
                        diff < tol,
                        "{dtype:?} full kl_lock={kl_lock} param {i} grad max abs diff {diff} >= {tol}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_lazy_mmap_teacher_hidden_streaming() -> Result<()> {
        let dev = Device::Cpu;
        let cache_dir = tempfile::tempdir()?;

        // Construct 2 synthetic examples with distinct sequence lengths (5 and 7).
        let seqs: [(usize, Vec<u32>, Vec<u32>); 2] = [
            (0, vec![1, 2], vec![3, 4, 5]),
            (1, vec![6, 7, 8], vec![9, 10, 11, 12]),
        ];
        let streams = 4usize;
        let hidden = 8usize;
        let k = 4usize;

        let mut logits_map: HashMap<String, Tensor> = HashMap::new();
        let mut hidden_map: HashMap<String, Tensor> = HashMap::new();
        let mut metas: Vec<CachedExampleMeta> = Vec::new();

        for (idx, p, c) in &seqs {
            let mut full = p.clone();
            full.extend_from_slice(c);
            let m = c.len();
            let ids_key = format!("ex_{idx}.topk_ids");
            let lps_key = format!("ex_{idx}.topk_log_probs");
            let h_key = format!("h_start_{idx}");

            logits_map.insert(
                ids_key.clone(),
                Tensor::from_vec((0..(m * k) as u32).map(|v| v % 16).collect(), (m, k), &dev)?,
            );
            logits_map.insert(
                lps_key.clone(),
                Tensor::from_vec(vec![-1.3862944f32; m * k], (m, k), &dev)?,
            );
            let n_el = full.len() * streams * hidden;
            let vals: Vec<f32> = (0..n_el)
                .map(|i| ((idx * 1000 + i) as f32) * 0.0125 - 0.5)
                .collect();
            hidden_map.insert(
                h_key.clone(),
                Tensor::from_vec(vals, (1, full.len(), streams, hidden), &dev)?,
            );

            metas.push(CachedExampleMeta {
                index: *idx,
                id: format!("lazy_{idx}"),
                category: "unit".into(),
                prompt: "p".into(),
                completion: "c".into(),
                ids: full,
                prompt_len: p.len(),
                learned_len: m,
                top_k: k,
                topk_ids_key: ids_key,
                topk_log_probs_key: lps_key,
                hidden_key: Some(h_key),
                use_kl: true,
                kl_lock: false,
            });
        }

        hanzo_ml::safetensors::save(
            &logits_map,
            cache_dir.path().join("teacher_logits.safetensors"),
        )?;
        hanzo_ml::safetensors::save(
            &hidden_map,
            cache_dir.path().join(TEACHER_HIDDEN_FILE),
        )?;
        let manifest = TeacherCacheManifest {
            schema_version: TEACHER_CACHE_SCHEMA.to_string(),
            organization: CANONICAL_ORGANIZATION.to_string(),
            url: CANONICAL_URL.to_string(),
            top_k: k,
            num_examples: metas.len(),
            total_learned_tokens: 7,
            cached_hidden_layer: Some(27),
            hidden_start_layer: Some(28),
            hidden_file: Some(TEACHER_HIDDEN_FILE.to_string()),
            examples: metas.clone(),
        };
        fs::write(
            cache_dir.path().join("manifest.json"),
            serde_json::to_string_pretty(&manifest)?,
        )?;

        // 1. Happy path: lazy mmap populates hidden_mmap/hidden_key and keeps hidden_state == None.
        let loaded = load_teacher_cache_for_start_layer(cache_dir.path(), Some(28))?;
        assert_eq!(loaded.len(), 2);
        for (idx, ex) in loaded.iter().enumerate() {
            assert!(
                ex.hidden_state.is_none(),
                "lazy mmap must NOT eagerly materialize hidden_state in RAM"
            );
            assert!(ex.hidden_mmap.is_some());
            assert_eq!(ex.hidden_key.as_deref(), Some(format!("h_start_{idx}").as_str()));

            let streamed = ex.load_hidden_state(&dev)?;
            let expected = hidden_map.get(&format!("h_start_{idx}")).unwrap();
            assert_eq!(streamed.dims(), expected.dims());
            assert_eq!(streamed.dtype(), expected.dtype());
            assert_eq!(
                tensor_max_abs_diff(&streamed, expected)?,
                0.0,
                "lazy-streamed hidden tensor must match saved tensor bit-for-bit"
            );
        }

        // 2. Loading with from_hidden_layer=None keeps both hidden_state and hidden_mmap None,
        //    and load_hidden_state fails closed.
        let no_hidden = load_teacher_cache_for_start_layer(cache_dir.path(), None)?;
        assert!(no_hidden.iter().all(|e| e.hidden_state.is_none() && e.hidden_mmap.is_none()));
        assert!(no_hidden[0].load_hidden_state(&dev).is_err());

        // 3. In-memory hidden_state fallback still works cleanly.
        let mut in_mem = no_hidden[0].clone();
        let expected0 = hidden_map.get("h_start_0").unwrap();
        in_mem.hidden_state = Some(expected0.clone());
        assert_eq!(
            tensor_max_abs_diff(&in_mem.load_hidden_state(&dev)?, expected0)?,
            0.0
        );

        // 4. Fail-closed on wrong hidden_start_layer or 0.
        assert!(load_teacher_cache_for_start_layer(cache_dir.path(), Some(0)).is_err());
        assert!(load_teacher_cache_for_start_layer(cache_dir.path(), Some(24)).is_err());

        // 5. Fail-closed on seq_len shape mismatch in teacher_hidden.safetensors.
        let bad_shape_dir = tempfile::tempdir()?;
        fs::copy(
            cache_dir.path().join("manifest.json"),
            bad_shape_dir.path().join("manifest.json"),
        )?;
        fs::copy(
            cache_dir.path().join("teacher_logits.safetensors"),
            bad_shape_dir.path().join("teacher_logits.safetensors"),
        )?;
        let mut bad_hidden = hidden_map.clone();
        bad_hidden.insert(
            "h_start_0".to_string(),
            Tensor::zeros((1, 99, streams, hidden), DType::F32, &dev)?,
        );
        hanzo_ml::safetensors::save(
            &bad_hidden,
            bad_shape_dir.path().join(TEACHER_HIDDEN_FILE),
        )?;
        assert!(
            load_teacher_cache_for_start_layer(bad_shape_dir.path(), Some(28)).is_err(),
            "shape mismatch in teacher_hidden.safetensors must fail closed"
        );

        // 6. Fail-closed on missing tensor key in teacher_hidden.safetensors.
        let mut missing_hidden = hidden_map;
        missing_hidden.remove("h_start_1");
        hanzo_ml::safetensors::save(
            &missing_hidden,
            bad_shape_dir.path().join(TEACHER_HIDDEN_FILE),
        )?;
        assert!(
            load_teacher_cache_for_start_layer(bad_shape_dir.path(), Some(28)).is_err(),
            "missing hidden key in teacher_hidden.safetensors must fail closed"
        );

        Ok(())
    }

    /// Build a synthetic 40-layer, 256-expert, top-8 canonical 16-bit BF16 Zen 7 checkpoint
    /// (persisting layers `38..=39` + `hyper_connection_mixer` + `lm_head` so `start_layer = 38`
    /// runs on CPU in milliseconds while exercising PR #92's exact 40L / 256-expert / top-8
    /// schema, `identify_checkpoint`, frozen Layer 39 backprop, and Layer 38 `256 -> 264` growth).
    fn write_zen8_growth_bf16_fixture(
        dir: &Path,
        parents: &[usize; 8],
    ) -> Result<(Zen7Config, Tensor, Tensor)> {
        use crate::models::zen7_config::manifest;
        use rand::{rngs::StdRng, Rng, SeedableRng};

        let text: crate::models::zen7_config::TextConfig = serde_json::from_value(json!({
            "hidden_size": 16,
            "num_hidden_layers": 40,
            "layer_types": vec!["full_attention"; 40],
            "hc_count": 2,
            "hc_lowrank": 4,
            "head_dim": 8,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_num_key_heads": 1,
            "linear_num_value_heads": 2,
            "linear_conv_kernel_dim": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 4,
            "shared_expert_intermediate_size": 4,
            "vocab_size": 32,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 256,
            "indexer_budget": 64,
            "indexer_n_heads": 1,
            "indexer_head_dim": 8,
            "indexer_kv_heads": 1,
            "indexer_compress_ratio": 1,
            "rope_parameters": {
                "rope_theta": 10000.0,
                "partial_rotary_factor": 1.0,
                "mrope_section": [2, 1, 1],
                "rope_type": "default"
            },
            "ple_layer_ids": [],
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "ple_embed_dim": 16,
            "ple_conv_kernel_size": 4,
            "split_ngram_parts": 4,
            "ngram_vocab_size_base": 13,
            "make_ngram_vocab_size_divisible_by": 16,
            "eos_token_id": 9
        }))?;

        let cfg_json = json!({
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "quantization_config": null,
            "text_config": text,
        });
        fs::write(
            dir.join("config.json"),
            serde_json::to_string_pretty(&cfg_json)?,
        )?;
        let cfg: Zen7Config = serde_json::from_value(cfg_json)?;

        let dev = Device::Cpu;
        let mut rng = StdRng::seed_from_u64(0x2E08_6807);
        let mut uniform = |n: usize, lo: f32, hi: f32| -> Vec<f32> {
            (0..n).map(|_| rng.random_range(lo..hi)).collect()
        };

        let mut tensors: HashMap<String, Tensor> = HashMap::new();
        for e in manifest(&text)? {
            let name = e.name.as_str();
            if name.ends_with(".weight_scale_inv")
                || name.ends_with(".weight_scale")
                || name.ends_with(".weight_scale_2")
                || name.ends_with(".input_scale")
                || name.contains(".mlp.experts.")
                || name.contains("embed_tokens")
            {
                continue;
            }
            if let Some((_, rest)) = name.split_once("layers.") {
                if let Some((l_str, _)) = rest.split_once('.') {
                    if let Ok(l_idx) = l_str.parse::<usize>() {
                        if l_idx < 38 {
                            continue;
                        }
                    }
                }
            }
            let n: usize = e.shape.iter().product();
            let fan_in = *e.shape.last().unwrap_or(&1) as f32;
            let t = if name == "model.language_model.layers.38.mlp.gate.weight" {
                // Concentrate Layer-38 router logits strongly onto the 8 declared parents with
                // distinct channel orientations so every parent appears across all 8 ranks.
                let mut w = vec![0.0f32; 256 * 16];
                for (j, &p) in parents.iter().enumerate() {
                    for c in 0..16 {
                        let phase = ((c + j * 2) % 8) as f32;
                        w[p * 16 + c] = 8.0 - phase;
                    }
                }
                Tensor::from_vec(w, (256, 16), &dev)?.to_dtype(DType::BF16)?
            } else if e.shape.len() == 1 {
                Tensor::from_vec(uniform(n, -0.1, 0.1), e.shape.as_slice(), &dev)?
                    .to_dtype(DType::BF16)?
            } else {
                let a = 0.5 / fan_in.sqrt();
                Tensor::from_vec(uniform(n, -a, a), e.shape.as_slice(), &dev)?
                    .to_dtype(DType::BF16)?
            };
            tensors.insert(e.name, t);
        }

        let mut l38_gate_up_ret = None;
        let mut l38_down_ret = None;
        for l in 38..=39usize {
            let gate_up = Tensor::from_vec(uniform(256 * 8 * 16, -0.25, 0.25), (256, 8, 16), &dev)?
                .to_dtype(DType::BF16)?;
            let down = Tensor::from_vec(uniform(256 * 16 * 4, -0.25, 0.25), (256, 16, 4), &dev)?
                .to_dtype(DType::BF16)?;
            if l == 38 {
                l38_gate_up_ret = Some(gate_up.clone());
                l38_down_ret = Some(down.clone());
            }
            tensors.insert(
                format!("model.language_model.layers.{l}.mlp.experts.gate_up_proj"),
                gate_up,
            );
            tensors.insert(
                format!("model.language_model.layers.{l}.mlp.experts.down_proj"),
                down,
            );
        }

        let shard = "model-00001-of-00001.safetensors";
        hanzo_ml::safetensors::save(&tensors, dir.join(shard))?;
        let mut weight_map = serde_json::Map::new();
        for k in tensors.keys() {
            weight_map.insert(k.clone(), json!(shard));
        }
        fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&json!({
                "metadata": { "format": "pt" },
                "weight_map": weight_map,
            }))?,
        )?;
        Ok((
            cfg,
            l38_gate_up_ret.expect("L38 gate_up"),
            l38_down_ret.expect("L38 down"),
        ))
    }

    fn build_synthetic_growth_examples(
        model: &ModelWeights,
        count: usize,
        seq_len: usize,
        seed: u64,
        dev: &Device,
    ) -> Result<Vec<LoadedTeacherExample>> {
        use rand::{rngs::StdRng, Rng, SeedableRng};

        let mut rng = StdRng::seed_from_u64(seed);
        let mut examples = Vec::with_capacity(count);
        for idx in 0..count {
            let mut h_vals = Vec::with_capacity(seq_len * 2 * 16);
            for tok in 0..seq_len {
                let hot = (tok + idx * 3) % 16;
                for _stream in 0..2 {
                    for c in 0..16 {
                        let base = if c == hot { 2.5 } else { rng.random_range(-0.4..0.4) };
                        h_vals.push(base);
                    }
                }
            }
            let h_in = Tensor::from_vec(h_vals, (1, seq_len, 2, 16), dev)?.to_dtype(DType::BF16)?;
            let teacher_logits = model.forward_train_from_hidden(&h_in)?;
            let ids: Vec<u32> = (0..seq_len)
                .map(|t| ((t * 5 + idx * 7 + 1) % 32) as u32)
                .collect();
            let prompt_len = 2usize;
            let mut learn = vec![false; seq_len];
            for flag in learn.iter_mut().skip(prompt_len) {
                *flag = true;
            }
            let target_positions: Vec<u32> =
                (prompt_len..seq_len).map(|t| (t - 1) as u32).collect();
            let target_ids: Vec<u32> = ids[prompt_len..].to_vec();
            let pos_t = Tensor::new(target_positions.as_slice(), dev)?;
            let picked = teacher_logits
                .squeeze(0)?
                .to_dtype(DType::F32)?
                .index_select(&pos_t, 0)?;
            let lp = hanzo_nn::ops::log_softmax(&picked, D::Minus1)?;
            let (m, vocab) = lp.dims2()?;
            let flat = lp.flatten_all()?.to_vec1::<f32>()?;
            let k = 8.min(vocab);
            let mut topk_ids = Vec::with_capacity(m * k);
            let mut topk_log_probs = Vec::with_capacity(m * k);
            for r in 0..m {
                let (ti, tl) = extract_top_k_from_log_probs(&flat[r * vocab..(r + 1) * vocab], k);
                topk_ids.extend_from_slice(&ti);
                topk_log_probs.extend_from_slice(&tl);
            }
            examples.push(LoadedTeacherExample {
                meta: CachedExampleMeta {
                    index: idx,
                    id: format!("growth_ex_{idx}"),
                    category: "growth".into(),
                    prompt: "p".into(),
                    completion: "c".into(),
                    ids: ids.clone(),
                    prompt_len,
                    learned_len: target_ids.len(),
                    top_k: k,
                    topk_ids_key: String::new(),
                    topk_log_probs_key: String::new(),
                    hidden_key: None,
                    use_kl: true,
                    kl_lock: idx % 3 == 2,
                },
                example: Example { ids, learn },
                target_positions,
                target_ids,
                topk_ids,
                topk_log_probs,
                top_k: k,
                hidden_state: Some(h_in),
                hidden_mmap: None,
                hidden_key: None,
            });
        }
        Ok(examples)
    }

    fn stage_synthetic_pilot_dir(
        pilot_dir: &Path,
        base_sha256: &str,
        plan: &Plan,
        l38_gate_up: &Tensor,
        l38_down: &Tensor,
    ) -> Result<()> {
        use crate::models::growth_sidecar::{
            sha256_bytes, write_children_safetensors, Pilot, GROWTH_SCHEMA,
        };

        fs::create_dir_all(pilot_dir)?;
        let gu_rows: Vec<Tensor> = plan
            .parents
            .iter()
            .map(|&p| l38_gate_up.get(p))
            .collect::<hanzo_ml::Result<Vec<_>>>()?;
        let dn_rows: Vec<Tensor> = plan
            .parents
            .iter()
            .map(|&p| l38_down.get(p))
            .collect::<hanzo_ml::Result<Vec<_>>>()?;
        let child_gu = Tensor::stack(&gu_rows, 0)?.contiguous()?;
        let child_dn = Tensor::stack(&dn_rows, 0)?.contiguous()?;
        let children_sha256 =
            write_children_safetensors(&pilot_dir.join("children.safetensors"), &child_gu, &child_dn)?;

        let pilot = Pilot {
            schema: GROWTH_SCHEMA.to_string(),
            base_sha256: base_sha256.to_string(),
            observations_sha256: sha256_bytes(b"synthetic-observations"),
            plan: plan.clone(),
            children_sha256,
        };
        fs::write(
            pilot_dir.join("pilot.json"),
            serde_json::to_string_pretty(&pilot)?,
        )?;
        Ok(())
    }

    fn tensor_bf16_raw_bits(t: &Tensor) -> Result<Vec<u16>> {
        let vals = t
            .to_device(&Device::Cpu)?
            .to_dtype(DType::BF16)?
            .flatten_all()?
            .to_vec1::<half::bf16>()?;
        Ok(vals.into_iter().map(half::bf16::to_bits).collect())
    }

    #[test]
    fn test_zen8_growth_bf16_step0_parity_child_only_updates_and_exact_rollback() -> Result<()> {
        let dev = Device::Cpu;
        let parents = [17usize, 0, 5, 244, 11, 4, 12, 255];
        let child_from_rank = [1usize, 2, 3, 4, 5, 6, 7, 4];
        let plan = Plan {
            layer: 38,
            parents,
            child_from_rank,
        };

        let tmp = tempfile::tempdir()?;
        let ckpt_dir = tmp.path().join("base_bf16");
        let pilot_dir = tmp.path().join("pilot");
        let windows_path = tmp.path().join("windows.json");
        let trained_path = tmp.path().join("trained.safetensors");
        fs::create_dir_all(&ckpt_dir)?;

        let (_cfg, l38_gu, l38_dn) = write_zen8_growth_bf16_fixture(&ckpt_dir, &parents)?;
        let base_sha = identify_checkpoint(&ckpt_dir)?;
        stage_synthetic_pilot_dir(&pilot_dir, &base_sha, &plan, &l38_gu, &l38_dn)?;

        // Load frozen-only BF16 model starting at Layer 38 (L38 growth + L39 frozen + head + lm_head).
        let train = Training::frozen_only(256, dev.clone());
        let (model, _, _) = train.load(|| {
            load_zen7_model_from_layer(&ckpt_dir, None, &dev, DType::BF16, 38)
        })?;
        assert!(
            train.adapter().modules.is_empty(),
            "frozen_only must create 0 base LoRA modules"
        );

        let examples = build_synthetic_growth_examples(&model, 6, 32, 0x1729, &dev)?;

        // 1. Collect PR #92 rank histograms across L38..=39 and verify windows.json contract.
        let obs = collect_growth_windows_over_examples(
            &model,
            &examples,
            base_sha.clone(),
            &windows_path,
            &dev,
        )?;
        let parsed_obs: Observations = serde_json::from_slice(&fs::read(&windows_path)?)?;
        assert_eq!(parsed_obs.base_sha256, base_sha);
        assert_eq!(parsed_obs.windows.len(), 3);
        for (w_a, w_b) in obs.windows.iter().zip(parsed_obs.windows.iter()) {
            assert_eq!(w_a.tokens, w_b.tokens);
            assert!(w_b.tokens > 0);
            for l in &w_b.layers {
                for r in 0..8 {
                    let col_sum: u64 = l.rank_counts.iter().map(|row| row[r]).sum();
                    assert_eq!(col_sum, w_b.tokens);
                }
            }
        }

        // Snapshot untouched base expert banks on both L38 and L39 before attaching/training.
        let (b38_g0, b38_u0, b38_d0) = model.base_routed_expert_banks(38)?;
        let (b39_g0, b39_u0, b39_d0) = model.base_routed_expert_banks(39)?;
        let snap38 = (
            tensor_bf16_raw_bits(&b38_g0)?,
            tensor_bf16_raw_bits(&b38_u0)?,
            tensor_bf16_raw_bits(&b38_d0)?,
        );
        let snap39 = (
            tensor_bf16_raw_bits(&b39_g0)?,
            tensor_bf16_raw_bits(&b39_u0)?,
            tensor_bf16_raw_bits(&b39_d0)?,
        );
        let base_probe_logits = forward_example_logits(&model, &examples[0], &dev)?;

        // 2. Attach pilot, run step-0 parity + AdamW/KL-lock child-only training + rollback + export.
        let loaded = load_growth_pilot(&pilot_dir, Some(&base_sha), &dev)?;
        let sidecar = model.attach_growth_pilot(&loaded)?;

        let schedule = Schedule {
            peak: 0.05,
            floor: 0.01,
            warmup: 1,
            total: 4,
        };
        let telemetry = run_growth_child_training_loop(
            &model,
            &sidecar,
            &pilot_dir,
            &trained_path,
            &examples,
            4,
            2,
            schedule,
            0.0,
            1.0,
            1.0,
            1.0,
            1.0,
            false,
            DEFAULT_HEAD_CHUNK_TOKENS,
            20261225,
        )?;

        // Step-0 parity MUST be exact 0.0.
        assert_eq!(telemetry.step0_max_abs_logit_error, 0.0);
        // Rollback MUST be exact 0.0 (disabled sidecar matches untouched base model bit-for-bit).
        assert_eq!(telemetry.rollback_max_abs_logit_error, 0.0);
        assert!(telemetry.rollback_exact);
        let rollback_probe_logits = forward_example_logits(&model, &examples[0], &dev)?;
        assert_eq!(max_abs_logit_diff(&rollback_probe_logits, &base_probe_logits)?, 0.0);

        // Training genuinely moved logits and updated ALL 8 children.
        assert!(
            telemetry.trained_vs_base_max_abs_logit_diff > 0.0,
            "trained child sidecar must change logits vs base"
        );
        assert!(
            telemetry.training_child_tokens.iter().all(|&c| c > 0),
            "expected all 8 children to receive training traffic: {:?}",
            telemetry.training_child_tokens
        );
        assert!(
            telemetry.all_children_changed,
            "expected all 8 children to update: {:?}",
            telemetry.children_changed
        );

        // ZERO base parameters changed on L38 or L39.
        let (b38_g1, b38_u1, b38_d1) = model.base_routed_expert_banks(38)?;
        let (b39_g1, b39_u1, b39_d1) = model.base_routed_expert_banks(39)?;
        assert_eq!(snap38.0, tensor_bf16_raw_bits(&b38_g1)?);
        assert_eq!(snap38.1, tensor_bf16_raw_bits(&b38_u1)?);
        assert_eq!(snap38.2, tensor_bf16_raw_bits(&b38_d1)?);
        assert_eq!(snap39.0, tensor_bf16_raw_bits(&b39_g1)?);
        assert_eq!(snap39.1, tensor_bf16_raw_bits(&b39_u1)?);
        assert_eq!(snap39.2, tensor_bf16_raw_bits(&b39_d1)?);

        // Exported trained.safetensors passes PR #92's strict candidate contract (require_all_changed = true).
        let audit = verify_trained_children(&pilot_dir, &trained_path, true)?;
        assert_eq!(audit.trained_sha256, telemetry.trained_sha256);
        assert_eq!(audit.candidate_sha256, telemetry.candidate_sha256);

        // Reload trained.safetensors into a fresh model and verify bit-exact parity with trained logits.
        sidecar.set_enabled(true);
        let trained_probe_logits = forward_example_logits(&model, &examples[0], &dev)?;
        let (replay_model, _, _) =
            load_zen7_model_from_layer(&ckpt_dir, None, &dev, DType::BF16, 38)?;
        let replay_sidecar = replay_model.attach_growth_pilot(&loaded)?;
        replay_sidecar.load_trained_children(&trained_path, &audit.trained_sha256)?;
        replay_sidecar.set_enabled(true);
        let replay_probe_logits = forward_example_logits(&replay_model, &examples[0], &dev)?;
        assert_eq!(
            max_abs_logit_diff(&replay_probe_logits, &trained_probe_logits)?,
            0.0,
            "reloaded trained.safetensors must reproduce trained BF16 logits bit-for-bit"
        );
        Ok(())
    }

    #[test]
    fn test_zen8_growth_step0_parity_fails_closed_on_perturbed_child() -> Result<()> {
        let dev = Device::Cpu;
        let parents = [17usize, 0, 5, 244, 11, 4, 12, 255];
        let plan = Plan {
            layer: 38,
            parents,
            child_from_rank: [1, 2, 3, 4, 5, 6, 7, 4],
        };
        let tmp = tempfile::tempdir()?;
        let ckpt_dir = tmp.path().join("base_bf16");
        let pilot_dir = tmp.path().join("pilot");
        fs::create_dir_all(&ckpt_dir)?;

        let (_cfg, l38_gu, l38_dn) = write_zen8_growth_bf16_fixture(&ckpt_dir, &parents)?;
        let base_sha = identify_checkpoint(&ckpt_dir)?;
        stage_synthetic_pilot_dir(&pilot_dir, &base_sha, &plan, &l38_gu, &l38_dn)?;

        let (model, _, _) = load_zen7_model_from_layer(&ckpt_dir, None, &dev, DType::BF16, 38)?;
        let examples = build_synthetic_growth_examples(&model, 1, 16, 0x2026, &dev)?;
        let loaded = load_growth_pilot(&pilot_dir, Some(&base_sha), &dev)?;
        let sidecar = model.attach_growth_pilot(&loaded)?;

        // Perturb child 0's down_proj before step 0 -> parity check MUST fail closed and disable.
        let vars = sidecar.trainable_vars();
        let perturbed = (vars[8].as_tensor() + 1.0f64)?;
        vars[8].set(&perturbed)?;
        assert!(verify_growth_step0_parity(&model, &sidecar, &examples, &dev).is_err());
        assert!(
            !sidecar.is_enabled(),
            "failed step-0 parity check must leave growth sidecar disabled"
        );
        Ok(())
    }

    #[test]
    fn test_zen8_growth_bf16_checkpointed_backward_parity_and_no_double_count() -> Result<()> {
        let dev = Device::Cpu;
        let parents = [17usize, 0, 5, 244, 11, 4, 12, 255];
        let plan = Plan {
            layer: 38,
            parents,
            child_from_rank: [1, 2, 3, 4, 5, 6, 7, 4],
        };
        let tmp = tempfile::tempdir()?;
        let ckpt_dir = tmp.path().join("base_bf16");
        let pilot_dir = tmp.path().join("pilot");
        let trained_path = tmp.path().join("trained_ckpt.safetensors");
        let trained_eager_path = tmp.path().join("trained_eager.safetensors");
        fs::create_dir_all(&ckpt_dir)?;

        let (_cfg, l38_gu, l38_dn) = write_zen8_growth_bf16_fixture(&ckpt_dir, &parents)?;
        let base_sha = identify_checkpoint(&ckpt_dir)?;
        stage_synthetic_pilot_dir(&pilot_dir, &base_sha, &plan, &l38_gu, &l38_dn)?;

        let train_ckpt = Training::frozen_only(256, dev.clone());
        let (model_ckpt, _, _) = train_ckpt.load(|| {
            load_zen7_model_from_layer(&ckpt_dir, None, &dev, DType::BF16, 38)
        })?;
        let train_eager = Training::frozen_only(256, dev.clone());
        let (model_eager, _, _) = train_eager.load(|| {
            load_zen7_model_from_layer(&ckpt_dir, None, &dev, DType::BF16, 38)
        })?;

        let examples = build_synthetic_growth_examples(&model_ckpt, 2, 24, 0xCAFE, &dev)?;
        let loaded = load_growth_pilot(&pilot_dir, Some(&base_sha), &dev)?;
        let sc_ckpt = model_ckpt.attach_growth_pilot(&loaded)?;
        let sc_eager = model_eager.attach_growth_pilot(&loaded)?;

        let sched = Schedule {
            peak: 0.05,
            floor: 0.01,
            warmup: 1,
            total: 2,
        };
        let tel_ckpt = run_growth_child_training_loop(
            &model_ckpt,
            &sc_ckpt,
            &pilot_dir,
            &trained_path,
            &examples,
            2,
            2,
            sched.clone(),
            0.0,
            1.0,
            1.0,
            1.0,
            1.0,
            true,
            8,
            42,
        )?;
        let tel_eager = run_growth_child_training_loop(
            &model_eager,
            &sc_eager,
            &pilot_dir,
            &trained_eager_path,
            &examples,
            2,
            2,
            sched,
            0.0,
            1.0,
            1.0,
            1.0,
            1.0,
            false,
            8,
            42,
        )?;

        assert_eq!(tel_ckpt.step0_max_abs_logit_error, 0.0);
        assert_eq!(tel_ckpt.rollback_max_abs_logit_error, 0.0);
        assert!(tel_ckpt.all_children_changed);
        // Checkpointed backward recomputation MUST NOT double-count child_counts!
        assert_eq!(
            tel_ckpt.training_child_tokens, tel_eager.training_child_tokens,
            "checkpointed backward must not double-count growth child tokens"
        );
        verify_trained_children(&pilot_dir, &trained_path, true)?;
        Ok(())
    }

    #[test]
    fn test_zen8_growth_cli_flag_parsing() -> Result<()> {
        let cli = Cli::try_parse_from([
            "zen7-qat",
            "recover",
            "--student",
            "/tmp/base",
            "--teacher-cache",
            "/tmp/teacher",
            "--out-dir",
            "/tmp/out",
            "--collect-growth-windows",
            "/tmp/windows.json",
            "--growth-pilot",
            "/tmp/pilot",
            "--export-growth-children",
            "/tmp/trained.safetensors",
            "--growth-telemetry-out",
            "/tmp/telemetry.json",
        ])?;
        let Commands::Recover(args) = cli.command else {
            bail!("expected Recover command");
        };
        assert_eq!(
            args.collect_growth_windows.as_deref(),
            Some(Path::new("/tmp/windows.json"))
        );
        assert_eq!(args.growth_pilot.as_deref(), Some(Path::new("/tmp/pilot")));
        assert_eq!(
            args.export_growth_children.as_deref(),
            Some(Path::new("/tmp/trained.safetensors"))
        );
        assert_eq!(
            args.growth_telemetry_out.as_deref(),
            Some(Path::new("/tmp/telemetry.json"))
        );
        Ok(())
    }

    #[test]
    fn test_zen8_growth_run_recover_cli_end_to_end() -> Result<()> {
        let dev = Device::Cpu;
        let parents = [17usize, 0, 5, 244, 11, 4, 12, 255];
        let plan = Plan {
            layer: 38,
            parents,
            child_from_rank: [1, 2, 3, 4, 5, 6, 7, 4],
        };
        let tmp = tempfile::tempdir()?;
        let ckpt_dir = tmp.path().join("base_bf16");
        let pilot_dir = tmp.path().join("pilot");
        let cache_dir = tmp.path().join("teacher_cache");
        let out_dir = tmp.path().join("growth_out");
        let windows_out = tmp.path().join("collected_windows.json");
        let trained_out = out_dir.join("trained_children.safetensors");
        let telemetry_out = out_dir.join("telemetry.json");
        fs::create_dir_all(&ckpt_dir)?;
        fs::create_dir_all(&cache_dir)?;

        let (_cfg, l38_gu, l38_dn) = write_zen8_growth_bf16_fixture(&ckpt_dir, &parents)?;
        let base_sha = identify_checkpoint(&ckpt_dir)?;
        stage_synthetic_pilot_dir(&pilot_dir, &base_sha, &plan, &l38_gu, &l38_dn)?;

        // Write a real teacher cache on disk (manifest.json + teacher_logits.safetensors + teacher_hidden.safetensors).
        let (base_model, _, _) =
            load_zen7_model_from_layer(&ckpt_dir, None, &dev, DType::BF16, 38)?;
        let examples = build_synthetic_growth_examples(&base_model, 3, 24, 0x9392, &dev)?;
        let mut logits_map: HashMap<String, Tensor> = HashMap::new();
        let mut hidden_map: HashMap<String, Tensor> = HashMap::new();
        let mut meta_list: Vec<CachedExampleMeta> = Vec::with_capacity(examples.len());
        let mut total_learned = 0usize;
        for (i, ex) in examples.iter().enumerate() {
            let m = ex.target_positions.len();
            let k = ex.top_k;
            let ids_key = format!("ex_{i}.topk_ids");
            let lps_key = format!("ex_{i}.topk_log_probs");
            let h_key = format!("h_start_{i}");
            logits_map.insert(
                ids_key.clone(),
                Tensor::from_slice(&ex.topk_ids, (m, k), &dev)?,
            );
            logits_map.insert(
                lps_key.clone(),
                Tensor::from_slice(&ex.topk_log_probs, (m, k), &dev)?,
            );
            hidden_map.insert(
                h_key.clone(),
                ex.hidden_state.as_ref().expect("in-mem hidden").clone(),
            );
            total_learned += m;
            let mut meta = ex.meta.clone();
            meta.topk_ids_key = ids_key;
            meta.topk_log_probs_key = lps_key;
            meta.hidden_key = Some(h_key);
            meta_list.push(meta);
        }
        hanzo_ml::safetensors::save(&logits_map, cache_dir.join("teacher_logits.safetensors"))?;
        hanzo_ml::safetensors::save(&hidden_map, cache_dir.join(TEACHER_HIDDEN_FILE))?;
        let manifest = TeacherCacheManifest {
            schema_version: TEACHER_CACHE_SCHEMA.to_string(),
            organization: CANONICAL_ORGANIZATION.to_string(),
            url: CANONICAL_URL.to_string(),
            top_k: 8,
            num_examples: meta_list.len(),
            total_learned_tokens: total_learned,
            cached_hidden_layer: Some(37),
            hidden_start_layer: Some(38),
            hidden_file: Some(TEACHER_HIDDEN_FILE.to_string()),
            examples: meta_list,
        };
        fs::write(
            cache_dir.join("manifest.json"),
            serde_json::to_string_pretty(&manifest)?,
        )?;

        // Fail-closed: --export-growth-children without --growth-pilot must error.
        let mut bad_args = RecoverArgs {
            student: ckpt_dir.clone(),
            ple_gguf: None,
            teacher_cache: cache_dir.clone(),
            out_dir: out_dir.clone(),
            layers: "38..=39".to_string(),
            from_hidden_layer: Some(38),
            rounded_cache: None,
            round_group: 64,
            rank: 2,
            alpha: 4.0,
            steps: 2,
            batch_size: 2,
            lr: 0.05,
            warmup_steps: 1,
            kl_beta: 1.0,
            kl_temp: 1.0,
            ce_weight: 1.0,
            weight_decay: 0.0,
            clip: 1.0,
            max_rel_frob: 0.0,
            attention: false,
            shared: false,
            linear_attn_out: false,
            moe_gate: false,
            routed: false,
            checkpoint: true,
            head_chunk_tokens: 8,
            export_delta: None,
            export_compressed_delta: None,
            delta_prefix: "auto".to_string(),
            collect_growth_windows: Some(windows_out.clone()),
            growth_pilot: None,
            export_growth_children: Some(trained_out.clone()),
            growth_telemetry_out: Some(telemetry_out.clone()),
            seed: 20261225,
            device: "cpu".to_string(),
            dtype: "bf16".to_string(),
        };
        assert!(run_recover(&bad_args).is_err());

        // Full CLI run with --growth-pilot + --export-growth-children + --collect-growth-windows.
        bad_args.growth_pilot = Some(pilot_dir.clone());
        run_recover(&bad_args)?;

        assert!(windows_out.is_file());
        assert!(trained_out.is_file());
        assert!(telemetry_out.is_file());

        let parsed_obs: Observations = serde_json::from_slice(&fs::read(&windows_out)?)?;
        assert_eq!(parsed_obs.base_sha256, base_sha);
        assert_eq!(parsed_obs.windows.len(), 3);

        let tel: GrowthTrainingTelemetry = serde_json::from_slice(&fs::read(&telemetry_out)?)?;
        assert_eq!(tel.step0_max_abs_logit_error, 0.0);
        assert_eq!(tel.rollback_max_abs_logit_error, 0.0);
        assert!(tel.rollback_exact);
        assert!(tel.all_children_changed);
        assert!(tel.training_child_tokens.iter().all(|&c| c > 0));
        verify_trained_children(&pilot_dir, &trained_out, true)?;
        Ok(())
    }

    #[test]
    fn test_zen8_growth_materialize_cli_flag_parsing() -> Result<()> {
        let cli = Cli::try_parse_from([
            "zen7-qat",
            "materialize-growth",
            "--base",
            "/tmp/base_ckpt",
            "--pilot",
            "/tmp/pilot_dir",
            "--trained",
            "/tmp/trained.safetensors",
            "--out",
            "/tmp/zen8_grown",
        ])?;
        let Commands::MaterializeGrowth(args) = cli.command else {
            bail!("expected MaterializeGrowth command");
        };
        assert_eq!(args.base, Path::new("/tmp/base_ckpt"));
        assert_eq!(args.pilot, Path::new("/tmp/pilot_dir"));
        assert_eq!(args.trained, Path::new("/tmp/trained.safetensors"));
        assert_eq!(args.out, Path::new("/tmp/zen8_grown"));
        assert!(args.require_all_changed);
        assert!(args.enable_growth);
        Ok(())
    }

    #[test]
    fn test_zen8_growth_materialize_and_zero_sidecar_auto_discovery() -> Result<()> {
        let dev = Device::Cpu;
        let parents = [17usize, 0, 5, 244, 11, 4, 12, 255];
        let plan = Plan {
            layer: 38,
            parents,
            child_from_rank: [1, 2, 3, 4, 5, 6, 7, 4],
        };
        let tmp = tempfile::tempdir()?;
        let base_dir = tmp.path().join("base_bf16");
        let pilot_dir = tmp.path().join("pilot");
        let trained_path = tmp.path().join("trained.safetensors");
        let grown_dir = tmp.path().join("zen8_grown");
        let grown_disabled_dir = tmp.path().join("zen8_grown_disabled");
        fs::create_dir_all(&base_dir)?;

        let (_cfg, l38_gu, l38_dn) = write_zen8_growth_bf16_fixture(&base_dir, &parents)?;
        let base_sha_before = identify_checkpoint(&base_dir)?;
        stage_synthetic_pilot_dir(&pilot_dir, &base_sha_before, &plan, &l38_gu, &l38_dn)?;

        // Train 8 BF16 children against frozen base checkpoint and capture reference logits.
        let train = Training::frozen_only(256, dev.clone());
        let (train_model, _, _) = train.load(|| {
            load_zen7_model_from_layer(&base_dir, None, &dev, DType::BF16, 38)
        })?;
        assert!(!train_model.has_mounted_growth());
        let examples = build_synthetic_growth_examples(&train_model, 4, 24, 0x8888, &dev)?;
        let base_logits = forward_example_logits(&train_model, &examples[0], &dev)?;

        let loaded_pilot = load_growth_pilot(&pilot_dir, Some(&base_sha_before), &dev)?;
        let sidecar = train_model.attach_growth_pilot(&loaded_pilot)?;
        let sched = Schedule {
            peak: 0.05,
            floor: 0.01,
            warmup: 1,
            total: 3,
        };
        let tel = run_growth_child_training_loop(
            &train_model,
            &sidecar,
            &pilot_dir,
            &trained_path,
            &examples,
            3,
            2,
            sched,
            0.0,
            1.0,
            1.0,
            1.0,
            1.0,
            false,
            DEFAULT_HEAD_CHUNK_TOKENS,
            20261225,
        )?;
        assert_eq!(tel.step0_max_abs_logit_error, 0.0);
        assert!(tel.all_children_changed);
        sidecar.set_enabled(true);
        let trained_logits = forward_example_logits(&train_model, &examples[0], &dev)?;
        assert!(max_abs_logit_diff(&trained_logits, &base_logits)? > 0.0);

        // 1. Run `zen7-qat materialize-growth` to produce a self-contained hanzod-ready checkpoint.
        let mat_args = MaterializeGrowthArgs {
            base: base_dir.clone(),
            pilot: pilot_dir.clone(),
            trained: trained_path.clone(),
            out: grown_dir.clone(),
            require_all_changed: true,
            enable_growth: true,
        };
        let manifest = run_materialize_growth(&mat_args)?;
        assert_eq!(manifest.schema, GROWTH_MATERIALIZE_SCHEMA);
        assert_eq!(manifest.base_sha256, base_sha_before);
        assert_eq!(manifest.trained_sha256, tel.trained_sha256);
        assert_eq!(manifest.candidate_sha256, tel.candidate_sha256);
        assert!(manifest.all_children_changed);
        assert_eq!(manifest.plan, plan);
        assert!(grown_dir.join("growth/pilot.json").is_file());
        assert!(grown_dir.join("growth/children.safetensors").is_file());
        assert!(grown_dir.join(GROWTH_MANIFEST_FILE).is_file());

        // Immutable base checkpoint was NEVER mutated.
        assert_eq!(identify_checkpoint(&base_dir)?, base_sha_before);

        // Base safetensors shard is hardlinked (zero extra disk bytes for base weights).
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let src_ino = fs::metadata(base_dir.join("model-00001-of-00001.safetensors"))?.ino();
            let dst_ino = fs::metadata(grown_dir.join("model-00001-of-00001.safetensors"))?.ino();
            assert_eq!(src_ino, dst_ino, "base shard should be hardlinked into grown_dir");
            assert_eq!(manifest.hardlinked_shards, vec!["model-00001-of-00001.safetensors"]);
        }

        // Fail-closed: cannot overwrite existing --out or double-materialize onto grown_dir.
        assert!(run_materialize_growth(&mat_args).is_err());
        let double_args = MaterializeGrowthArgs {
            base: grown_dir.clone(),
            pilot: pilot_dir.clone(),
            trained: trained_path.clone(),
            out: tmp.path().join("double_out"),
            require_all_changed: true,
            enable_growth: true,
        };
        assert!(run_materialize_growth(&double_args).is_err());

        // Verify Zen7Loader::sizes accepts the materialized config.json natively.
        let grown_cfg_raw = fs::read_to_string(grown_dir.join("config.json"))?;
        let (layer_sizes, _) = crate::pipeline::Zen7Loader::sizes(&grown_cfg_raw)?;
        assert_eq!(layer_sizes.len(), 40);
        assert!(layer_sizes[38] > layer_sizes[39]);

        // 2. Load `<zen8_grown_dir>` with ZERO sidecar flags -> auto-discovery mounts 8 children!
        let (served_model, _, _) =
            load_zen7_model_from_layer(&grown_dir, None, &dev, DType::BF16, 38)?;
        assert_eq!(served_model.mounted_growth_layers(), vec![38]);
        assert!(served_model.is_growth_enabled());

        // Forward logits match trained growth runtime bit-for-bit (`max_abs_diff == 0.0`).
        let served_logits = forward_example_logits(&served_model, &examples[0], &dev)?;
        assert_eq!(
            max_abs_logit_diff(&served_logits, &trained_logits)?,
            0.0,
            "zero-sidecar auto-discovered checkpoint must match trained logits bit-for-bit"
        );

        // Instant runtime rollback via `enable_growth(false)` matches untouched base bit-for-bit.
        served_model.enable_growth(false);
        assert!(!served_model.is_growth_enabled());
        let rolled_back_logits = forward_example_logits(&served_model, &examples[0], &dev)?;
        assert_eq!(
            max_abs_logit_diff(&rolled_back_logits, &base_logits)?,
            0.0,
            "enable_growth(false) must restore untouched base logits bit-for-bit"
        );

        // Re-enabling restores trained logits bit-for-bit.
        served_model.enable_growth(true);
        assert!(served_model.is_growth_enabled());
        let reenabled_logits = forward_example_logits(&served_model, &examples[0], &dev)?;
        assert_eq!(max_abs_logit_diff(&reenabled_logits, &trained_logits)?, 0.0);

        // 3. Config-level `enable_growth = false` starts rolled back (`0.0` vs base).
        run_materialize_growth(&MaterializeGrowthArgs {
            base: base_dir.clone(),
            pilot: pilot_dir.clone(),
            trained: trained_path.clone(),
            out: grown_disabled_dir.clone(),
            require_all_changed: true,
            enable_growth: false,
        })?;
        let (disabled_model, _, _) =
            load_zen7_model_from_layer(&grown_disabled_dir, None, &dev, DType::BF16, 38)?;
        assert_eq!(disabled_model.mounted_growth_layers(), vec![38]);
        assert!(!disabled_model.is_growth_enabled());
        let disabled_logits = forward_example_logits(&disabled_model, &examples[0], &dev)?;
        assert_eq!(max_abs_logit_diff(&disabled_logits, &base_logits)?, 0.0);
        disabled_model.enable_growth(true);
        let toggled_logits = forward_example_logits(&disabled_model, &examples[0], &dev)?;
        assert_eq!(max_abs_logit_diff(&toggled_logits, &trained_logits)?, 0.0);
        Ok(())
    }

    #[test]
    fn test_zen8_growth_native_dir_only_and_embedded_tensors_auto_discovery() -> Result<()> {
        let dev = Device::Cpu;
        let parents = [17usize, 0, 5, 244, 11, 4, 12, 255];
        let plan = Plan {
            layer: 38,
            parents,
            child_from_rank: [1, 2, 3, 4, 5, 6, 7, 4],
        };
        let tmp = tempfile::tempdir()?;
        let base_dir = tmp.path().join("base_bf16");
        let pilot_dir = tmp.path().join("pilot");
        let trained_path = tmp.path().join("trained.safetensors");
        fs::create_dir_all(&base_dir)?;

        let (_cfg, l38_gu, l38_dn) = write_zen8_growth_bf16_fixture(&base_dir, &parents)?;
        let base_sha = identify_checkpoint(&base_dir)?;
        stage_synthetic_pilot_dir(&pilot_dir, &base_sha, &plan, &l38_gu, &l38_dn)?;

        let train = Training::frozen_only(256, dev.clone());
        let (train_model, _, _) = train.load(|| {
            load_zen7_model_from_layer(&base_dir, None, &dev, DType::BF16, 38)
        })?;
        let examples = build_synthetic_growth_examples(&train_model, 3, 24, 0x5150, &dev)?;
        let base_logits = forward_example_logits(&train_model, &examples[0], &dev)?;

        let loaded_pilot = load_growth_pilot(&pilot_dir, Some(&base_sha), &dev)?;
        let sidecar = train_model.attach_growth_pilot(&loaded_pilot)?;
        run_growth_child_training_loop(
            &train_model,
            &sidecar,
            &pilot_dir,
            &trained_path,
            &examples,
            2,
            2,
            Schedule {
                peak: 0.05,
                floor: 0.01,
                warmup: 1,
                total: 2,
            },
            0.0,
            1.0,
            1.0,
            1.0,
            1.0,
            false,
            DEFAULT_HEAD_CHUNK_TOKENS,
            20261225,
        )?;
        sidecar.set_enabled(true);
        let trained_logits = forward_example_logits(&train_model, &examples[0], &dev)?;
        assert!(max_abs_logit_diff(&trained_logits, &base_logits)? > 0.0);

        let trained_children = load_children_safetensors(&trained_path, None, &dev)?;
        let base_shard_tensors = hanzo_ml::safetensors::load(
            base_dir.join("model-00001-of-00001.safetensors"),
            &dev,
        )?;
        let base_cfg_val: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(base_dir.join("config.json"))?)?;

        // --- (b) Pure in-checkpoint `growth/` auto-discovery WITHOUT `zen8_growth` in config.json ---
        // (b1) Untrained step-0 `growth/` -> mounts enabled with exact 0.0 step-0 parity vs base.
        let step0_dir = tmp.path().join("dir_only_step0");
        fs::create_dir_all(step0_dir.join("growth"))?;
        fs::copy(base_dir.join("config.json"), step0_dir.join("config.json"))?;
        fs::copy(
            base_dir.join("model.safetensors.index.json"),
            step0_dir.join("model.safetensors.index.json"),
        )?;
        fs::hard_link(
            base_dir.join("model-00001-of-00001.safetensors"),
            step0_dir.join("model-00001-of-00001.safetensors"),
        )?;
        fs::copy(pilot_dir.join("pilot.json"), step0_dir.join("growth/pilot.json"))?;
        fs::copy(
            pilot_dir.join("children.safetensors"),
            step0_dir.join("growth/children.safetensors"),
        )?;
        let (step0_model, _, _) =
            load_zen7_model_from_layer(&step0_dir, None, &dev, DType::BF16, 38)?;
        assert_eq!(step0_model.mounted_growth_layers(), vec![38]);
        assert!(step0_model.is_growth_enabled());
        assert_eq!(
            max_abs_logit_diff(
                &forward_example_logits(&step0_model, &examples[0], &dev)?,
                &base_logits
            )?,
            0.0,
            "untrained growth/ auto-discovery must preserve exact 0.0 step-0 parity"
        );

        // (b2) Trained `growth/` without config.json edit -> matches trained logits bit-for-bit.
        let trained_only_dir = tmp.path().join("dir_only_trained");
        fs::create_dir_all(trained_only_dir.join("growth"))?;
        fs::copy(
            base_dir.join("config.json"),
            trained_only_dir.join("config.json"),
        )?;
        fs::copy(
            base_dir.join("model.safetensors.index.json"),
            trained_only_dir.join("model.safetensors.index.json"),
        )?;
        fs::hard_link(
            base_dir.join("model-00001-of-00001.safetensors"),
            trained_only_dir.join("model-00001-of-00001.safetensors"),
        )?;
        fs::copy(&trained_path, trained_only_dir.join("growth/children.safetensors"))?;
        let trained_pilot = Pilot {
            children_sha256: trained_children.sha256.clone(),
            ..loaded_pilot.pilot.clone()
        };
        fs::write(
            trained_only_dir.join("growth/pilot.json"),
            serde_json::to_vec_pretty(&trained_pilot)?,
        )?;
        let (dir_trained_model, _, _) =
            load_zen7_model_from_layer(&trained_only_dir, None, &dev, DType::BF16, 38)?;
        assert_eq!(dir_trained_model.mounted_growth_layers(), vec![38]);
        assert_eq!(
            max_abs_logit_diff(
                &forward_example_logits(&dir_trained_model, &examples[0], &dev)?,
                &trained_logits
            )?,
            0.0
        );
        dir_trained_model.enable_growth(false);
        assert_eq!(
            max_abs_logit_diff(
                &forward_example_logits(&dir_trained_model, &examples[0], &dev)?,
                &base_logits
            )?,
            0.0
        );

        // --- (a1) Native self-contained `[264, 2*I, H]` / `[264, H, I]` expert tensors ---
        let native_264_dir = tmp.path().join("native_264");
        fs::create_dir_all(&native_264_dir)?;
        let mut tensors_264 = base_shard_tensors.clone();
        let gu_key = "model.language_model.layers.38.mlp.experts.gate_up_proj";
        let dn_key = "model.language_model.layers.38.mlp.experts.down_proj";
        let gu_264 = Tensor::cat(&[&tensors_264[gu_key], &trained_children.gate_up_proj], 0)?
            .contiguous()?;
        let dn_264 = Tensor::cat(&[&tensors_264[dn_key], &trained_children.down_proj], 0)?
            .contiguous()?;
        assert_eq!(gu_264.dims(), &[264, 8, 16]);
        assert_eq!(dn_264.dims(), &[264, 16, 4]);
        tensors_264.insert(gu_key.to_string(), gu_264);
        tensors_264.insert(dn_key.to_string(), dn_264);
        let shard = "model-00001-of-00001.safetensors";
        hanzo_ml::safetensors::save(&tensors_264, native_264_dir.join(shard))?;
        let wm_264: serde_json::Map<String, serde_json::Value> = tensors_264
            .keys()
            .map(|k| (k.clone(), json!(shard)))
            .collect();
        fs::write(
            native_264_dir.join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&json!({ "weight_map": wm_264 }))?,
        )?;
        let mut cfg_264 = base_cfg_val.clone();
        cfg_264.as_object_mut().unwrap().insert(
            "zen8_growth".to_string(),
            json!({
                "schema": GROWTH_SCHEMA,
                "layers": [{
                    "layer": 38,
                    "parents": plan.parents,
                    "child_from_rank": plan.child_from_rank,
                }]
            }),
        );
        fs::write(
            native_264_dir.join("config.json"),
            serde_json::to_string_pretty(&cfg_264)?,
        )?;
        let (model_264, _, _) =
            load_zen7_model_from_layer(&native_264_dir, None, &dev, DType::BF16, 38)?;
        assert_eq!(model_264.mounted_growth_layers(), vec![38]);
        assert!(model_264.is_growth_enabled());
        assert_eq!(
            max_abs_logit_diff(
                &forward_example_logits(&model_264, &examples[0], &dev)?,
                &trained_logits
            )?,
            0.0,
            "native [264, ...] experts must reproduce trained logits bit-for-bit"
        );
        model_264.enable_growth(false);
        assert_eq!(
            max_abs_logit_diff(
                &forward_example_logits(&model_264, &examples[0], &dev)?,
                &base_logits
            )?,
            0.0
        );

        // --- (a2) Native `layers.{L}.mlp.experts.growth_children.{gate_up_proj,down_proj}` `[8, ...]` ---
        // Also tests `zen8_growth` placed inside `text_config`!
        let native_gc_dir = tmp.path().join("native_growth_children");
        fs::create_dir_all(&native_gc_dir)?;
        let mut tensors_gc = base_shard_tensors;
        tensors_gc.insert(
            "model.language_model.layers.38.mlp.experts.growth_children.gate_up_proj".to_string(),
            trained_children.gate_up_proj.clone(),
        );
        tensors_gc.insert(
            "model.language_model.layers.38.mlp.experts.growth_children.down_proj".to_string(),
            trained_children.down_proj.clone(),
        );
        hanzo_ml::safetensors::save(&tensors_gc, native_gc_dir.join(shard))?;
        let wm_gc: serde_json::Map<String, serde_json::Value> = tensors_gc
            .keys()
            .map(|k| (k.clone(), json!(shard)))
            .collect();
        fs::write(
            native_gc_dir.join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&json!({ "weight_map": wm_gc }))?,
        )?;
        let mut cfg_gc = base_cfg_val;
        cfg_gc
            .get_mut("text_config")
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert(
                "zen8_growth".to_string(),
                json!({
                    "schema": GROWTH_SCHEMA,
                    "layers": [{
                        "layer": 38,
                        "parents": plan.parents,
                        "child_from_rank": plan.child_from_rank,
                    }]
                }),
            );
        fs::write(
            native_gc_dir.join("config.json"),
            serde_json::to_string_pretty(&cfg_gc)?,
        )?;
        let (model_gc, _, _) =
            load_zen7_model_from_layer(&native_gc_dir, None, &dev, DType::BF16, 38)?;
        assert_eq!(model_gc.mounted_growth_layers(), vec![38]);
        assert!(model_gc.is_growth_enabled());
        assert_eq!(
            max_abs_logit_diff(
                &forward_example_logits(&model_gc, &examples[0], &dev)?,
                &trained_logits
            )?,
            0.0,
            "native growth_children tensors must reproduce trained logits bit-for-bit"
        );
        model_gc.enable_growth(false);
        assert_eq!(
            max_abs_logit_diff(
                &forward_example_logits(&model_gc, &examples[0], &dev)?,
                &base_logits
            )?,
            0.0
        );
        Ok(())
    }
}
