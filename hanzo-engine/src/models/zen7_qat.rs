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
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use hanzo_ml::quantized::{gguf_file, GgmlDType, QTensor};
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
use crate::models::zen7_loop::MAX_LOOP_PASSES;
use crate::models::zen7_lora::{
    merged_delta, solve_optimal_ternary_group, Adapter, CompressedDeltaExportOptions, LoraSpec,
    RoutedSteMode, Training,
};
use crate::models::zen7_merge::{merge_out, Experts};
use crate::models::zen7_train::{sft_loss, Example, Schedule};
use crate::paged_attention::AttentionImplementation;
use crate::recurrence::{Limits, LoopMode};

pub const TEACHER_CACHE_SCHEMA: &str = "zen7-qat-teacher-cache/v1";
pub const TEACHER_HIDDEN_FILE: &str = "teacher_hidden.safetensors";
pub const QAT_RECEIPT_SCHEMA: &str = "zen7-qat-recovery-receipt/v1";
pub const QAT_CHECKPOINT_SCHEMA: &str = "zen7-qat-checkpoint/v1";
pub const FUSE_TERNARY_RECEIPT_SCHEMA: &str = "zen7-qat-fuse-ternary-mlx/v1";
pub const MERGE_GGUF_RECEIPT_SCHEMA: &str = "zen7-qat-merge-gguf/v1";
pub const DEFAULT_HEAD_CHUNK_TOKENS: usize = 64;
pub const DEFAULT_RLVR_CLIP_EPS: f64 = 0.2;
pub const DEFAULT_RLVR_KL_BETA: f64 = 0.04;
pub const PAUSE_EXIT_CODE: i32 = 75;
pub const CANONICAL_ORGANIZATION: &str = "Hanzo AI, Inc. · San Francisco, CA";
pub const CANONICAL_URL: &str = "https://hanzo.ai";

/// Sentinel error returned when a resumable `zen7-qat` run pauses cleanly on SIGTERM/SIGINT.
#[derive(Debug, Clone)]
pub struct QatPausedError {
    pub step_completed: usize,
    pub total_steps: usize,
    pub checkpoint_dir: PathBuf,
}

impl std::fmt::Display for QatPausedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "zen7-qat paused cleanly at step {}/{} (checkpoint saved to {})",
            self.step_completed,
            self.total_steps,
            self.checkpoint_dir.display()
        )
    }
}

impl std::error::Error for QatPausedError {}

/// Exact `BlockPTQ1_0` block constants matching `hanzo_ml::quantized::BlockPTQ1_0` (28 B / 128 trits).
pub const QK_PTQ1_0: usize = 128;
pub const PTQ1_0_BLOCK_BYTES: usize = 28;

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
    /// Train pure-Rust Logit-KL + CE / GRPO-RLVR recovery directly through a Zen 7 BF16/quantized student.
    Recover(RecoverArgs),
    /// Run full-model BF16 GRPO-RLVR (group-normalized advantage-weighted PPO-clip + Schulman K3 KL)
    /// directly over real 40-layer Zen 7 token log-probs (supporting both positive and negative advantages).
    GrpoRlvr(GrpoRlvrArgs),
    /// Merge a trained adapter into a GGUF file or BF16/NVFP4 safetensors checkpoint.
    MergeGguf(MergeGgufArgs),
    /// Fuse dense deltas + routed expert LoRA into an exact ternary AFQ-2 MLX checkpoint (`0 q==3`).
    #[command(visible_alias = "repack-ternary-mlx")]
    FuseTernaryMlx(FuseTernaryMlxArgs),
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
    /// Reject any row that would be truncated by --max-seq-len, including the stop token.
    #[arg(long, default_value_t = false)]
    pub strict_length: bool,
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
    /// When `true` and `--out-dir/manifest.json` already exists with identical prompt corpus
    /// SHA-256, `top_k`, and `cache_hidden_layer` (plus valid `.safetensors` files), return
    /// immediately with an instant `0.0s` cache hit instead of re-running teacher capture.
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub reuse_cache: bool,
    /// Optional directory to export final post-norm pre-`lm_head` hidden states as
    /// `hidden_states.safetensors` (`"hidden_states"` `[N, D]` BF16) + `labels.jsonl`
    /// (`{"lang":"<iso>_<Script>","weight":<f64>}`), directly consumable by
    /// `hanzo-evo lm-head-multilingual --mode hidden-ridge --hidden-cache <DIR>`.
    #[arg(long)]
    pub export_final_hidden: Option<PathBuf>,
    /// Token pooling strategy for `--export-final-hidden`: `mean` (mean over completion/learned
    /// tokens, or all sequence tokens when prompt-only), `last` (final token), or `tokens:<K>`
    /// (up to `K` evenly-spaced token positions per prompt, each weighted `weight / sampled`).
    #[arg(long, default_value = "mean")]
    pub final_hidden_pool: String,
    /// Export ONLY `--export-final-hidden` (`hidden_states.safetensors` + `labels.jsonl`),
    /// skipping `lm_head` projection, `teacher_logits.safetensors`, and `manifest.json`.
    /// Allows prompt-only JSONL rows (no `completion` required) and works with
    /// `--stream-capture --stream-chunk-layers 8` at `<= 14 GiB` RSS.
    #[arg(long, default_value_t = false)]
    pub hidden_only: bool,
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
    /// Teacher cache directory produced by `zen7-qat capture-teacher` (optional when `--sft-jsonl` is provided).
    #[arg(long)]
    pub teacher_cache: Option<PathBuf>,
    /// Direct pure-Rust SFT/RFT JSONL path (`{"messages":[...]}` or `{"prompt", "response"|"completion"}`).
    /// When used without `--teacher-cache`, runs pure CE loss (`kl_beta = 0.0`, `use_kl = false`)
    /// directly on assistant completion tokens (masking prompt tokens out of CE loss).
    #[arg(long)]
    pub sft_jsonl: Option<PathBuf>,
    /// Optional explicit tokenizer.json path for `--sft-jsonl` (defaults to `<student>/tokenizer.json`).
    #[arg(long)]
    pub tokenizer: Option<PathBuf>,
    /// Maximum total sequence length (`prompt + completion`) kept per `--sft-jsonl` example.
    #[arg(long, default_value_t = 2048)]
    pub max_seq_len: usize,
    /// Output directory for `adapters.safetensors`, `adapter_config.json`, and `qat_receipt.json`.
    #[arg(long)]
    pub out_dir: PathBuf,
    /// Layer range to adapt (e.g. `0..=39` or `16..=39`).
    #[arg(long, default_value = "0..=39")]
    pub layers: String,
    /// Optional layer range that ONLY updates from teacher-KL-enabled examples (`use_kl = true`),
    /// masking out CE-only (`use_kl = false`) gradient contributions (e.g. `0..=15` to prevent
    /// lower-layer subword drift while letting `L16..39` absorb alignment/identity).
    #[arg(long)]
    pub kl_only_layers: Option<String>,
    /// Optional 0-indexed start layer `L` (e.g. `24`) for `H_{L-1}`-cached partial-layer training.
    /// Loads ONLY layers `L..num_layers` + final hyper-connection mixer + `lm_head`, skipping
    /// `embed_tokens`, the 41 GB PLE table, and frozen layers `0..L`.
    #[arg(long)]
    pub from_hidden_layer: Option<usize>,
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
    /// Peak learning rate for dense modules (cosine decay to 10% floor after linear warmup).
    #[arg(long, default_value_t = 2e-4)]
    pub lr: f64,
    /// Optional separate peak learning rate for routed MoE experts (`mlp.switch_mlp.*`), using
    /// the same warmup + cosine decay ratio as `--lr`. Defaults to `--lr` when omitted.
    #[arg(long)]
    pub routed_lr: Option<f64>,
    /// Linear warmup steps.
    #[arg(long, default_value_t = 10)]
    pub warmup_steps: usize,
    /// Weight on full-sequence top-K teacher logit-KL divergence for `kl_lock` retention anchors
    /// (and general `use_kl=true` SFT rows when `--sft-kl-beta` is omitted).
    #[arg(long, default_value_t = 2.0)]
    pub kl_beta: f64,
    /// Optional separate KL weight for non-`kl_lock` SFT rows with `use_kl=true` (selective KL:
    /// set `0.0` so KL anchors ONLY retention rows without fighting SFT corrections).
    #[arg(long)]
    pub sft_kl_beta: Option<f64>,
    /// Temperature `T` for teacher/student KL softmax (`T^2 * KL(p_T || q_T)`).
    #[arg(long, default_value_t = 1.5)]
    pub kl_temp: f64,
    /// Weight on teacher completion cross-entropy (`sft_loss`).
    #[arg(long, default_value_t = 1.0)]
    pub ce_weight: f64,
    /// Outcome RLVR loss multiplier `lambda_outcome` when mixing RLVR rows with SFT+KL in a
    /// unified single-stage BF16 training run.
    #[arg(long, default_value_t = 1.0)]
    pub rlvr_weight: f64,
    /// Retention anchor multiplier `lambda_retention` applied to `kl_lock=true` rows.
    #[arg(long, default_value_t = 1.0)]
    pub retention_weight: f64,
    /// Explicit zero-materialization L2 weight-drift regularization `lambda_reg * sum ||scale * B @ A||_F^2`
    /// (`0.0` disables; e.g. `1e-4` smoothly bounds functional parameter drift from clean BF16 master).
    #[arg(long, default_value_t = 0.0)]
    pub l2_drift_lambda: f64,
    /// AdamW weight decay.
    #[arg(long, default_value_t = 0.01)]
    pub weight_decay: f64,
    /// Global gradient norm clipping threshold.
    #[arg(long, default_value_t = 1.0)]
    pub clip: f64,
    /// Relative Frobenius trust-region cap `||scale * B @ A||_F <= max_rel_frob * ||W_base||_F`
    /// for dense modules. Set to `0.0` to disable trust-region projection.
    #[arg(long, default_value_t = 0.05)]
    pub max_rel_frob: f64,
    /// Per-module spectral / operator-norm trust-region cap `sigma_1(scale * B @ A) <= max_rel_spec * sigma_1(W_base)`
    /// for dense modules (prevents rank-1 spectral collapse invisible to Frobenius clamping; e.g. `0.20`).
    /// Set to `0.0` to disable spectral clamping while still recording spectral telemetry.
    #[arg(long, default_value_t = 0.0)]
    pub max_rel_spec: f64,
    /// Optional separate relative Frobenius trust-region cap for routed MoE experts
    /// (`||scale * B_e @ A_e||_F <= routed_max_rel_frob * ||W_base_e||_F` per expert).
    /// Defaults to `--max-rel-frob` when omitted; `0.0` disables routed clamping.
    #[arg(long)]
    pub routed_max_rel_frob: Option<f64>,
    /// Adapt full-attention projections (`self_attn.{q,k,v,o}_proj`).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub attention: bool,
    /// Adapt dense shared-expert projections (`mlp.shared_expert.{gate,up,down}_proj`).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub shared: bool,
    /// Adapt GDN linear-attention output projections (`linear_attn.out_proj`).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub linear_attn_out: bool,
    /// Adapt GDN linear-attention input projections (`linear_attn.in_proj_*`).
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub linear_attn_in: bool,
    /// Optional comma-separated explicit dense module suffix allowlist (e.g.
    /// `self_attn.o_proj,mlp.shared_expert.down_proj`) overriding default dense module presets.
    #[arg(long)]
    pub module_filter: Option<String>,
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
    /// Save a resumable F32 adapter + optimizer + RNG/cursor checkpoint every `N` steps
    /// (`0` disables periodic saves; SIGTERM/SIGINT always saves on pause).
    #[arg(long, default_value_t = 50)]
    pub save_every: usize,
    /// Resume an interrupted/paused multi-day run from `--checkpoint-dir`
    /// (or `<out_dir>/resume_checkpoint`). Also honors `HANZO_RUN_RESUME=1` when present.
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub resume: bool,
    /// Directory for resumable checkpoints (`checkpoint_state.json`, `adapters_f32.safetensors`,
    /// `optimizer.safetensors`). Defaults to `<out_dir>/resume_checkpoint`.
    #[arg(long)]
    pub checkpoint_dir: Option<PathBuf>,
    /// Optional early-completion step target (finish cleanly at step `N` while preserving `steps`
    /// in resume checkpoint fingerprints).
    #[arg(long)]
    pub finish_at_step: Option<usize>,
    /// Optional LoRA adapter directory or `.safetensors` file used to warm-start weights on a
    /// fresh run (`--resume=false`).
    #[arg(long)]
    pub init_adapter: Option<PathBuf>,
    /// Optional JSONL advantage field name (e.g. `advantage`) enabling real full-model GRPO-RLVR
    /// PPO-clip + Schulman K3 KL loss over `--sft-jsonl` rollouts (supports both positive and
    /// negative advantages, plus optional `old_logprobs` / `ref_logprobs`).
    #[arg(long)]
    pub rlvr_advantage_field: Option<String>,
    /// PPO clipping epsilon (`1 - eps <= r_t <= 1 + eps`) for GRPO-RLVR mode.
    #[arg(long, default_value_t = DEFAULT_RLVR_CLIP_EPS)]
    pub rlvr_clip_eps: f64,
    /// Schulman K3 unbiased KL penalty coefficient (`beta * (exp(d) - d - 1)`) for GRPO-RLVR mode.
    #[arg(long, default_value_t = DEFAULT_RLVR_KL_BETA)]
    pub rlvr_kl_beta: f64,
    /// When `true` and an RLVR JSONL row omits `--rlvr-advantage-field` but supplies `reward` +
    /// `group_id`, compute exact group-relative GRPO advantages `(r - mean) / (std + 1e-8)`.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub rlvr_group_normalize: bool,
    /// Skip zero-variance / zero-advantage RLVR examples (`|advantage| < 1e-8`) cleanly so
    /// uniform-reward groups consume zero gradient steps.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub skip_zero_var_rlvr: bool,
    /// Epoch repeat factor for core correction SFT rows (`!use_kl && !kl_lock && rlvr.is_none()`).
    #[arg(long, default_value_t = 1)]
    pub sft_oversample: usize,
    /// Rotating subsample factor for `kl_lock` anchor rows (`1` keeps all).
    #[arg(long, default_value_t = 1)]
    pub own_subsample: usize,
    /// When `true`, apply PCGrad orthogonal projection to task gradients against retention-anchor
    /// gradients whenever `cos(g_task, g_anchor) < 0.0` inside a mixed microbatch.
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub project_conflicting_grads: bool,
    /// Optional RLVR/KL drift ceiling (`0.0` disables): skip optimizer step if batch KL exceeds ceiling.
    #[arg(long, default_value_t = 0.0)]
    pub max_kl_drift: f64,
    /// Optional RLVR token-entropy floor (`0.0` disables): skip optimizer step if policy entropy collapses below floor.
    #[arg(long, default_value_t = 0.0)]
    pub min_entropy: f64,
    /// Optional early stopping patience in evaluation windows of 10 steps (`0` disables).
    #[arg(long, default_value_t = 0)]
    pub early_stop_patience: usize,
    /// Minimum EMA total-loss improvement required to reset early stopping patience.
    #[arg(long, default_value_t = 1e-4)]
    pub early_stop_min_delta: f64,
    /// Optional recurrent latent loop pass count (`1` = stock single pass with zero overhead;
    /// `2..=9` loads `zen7_loop_weights.safetensors` and runs differentiable multi-pass BPTT).
    #[arg(long, default_value_t = 1)]
    pub train_loop_passes: usize,
    /// Recurrent loop execution mode (`fixed` or `adaptive`) when `--train-loop-passes > 1`.
    #[arg(long, default_value = "fixed")]
    pub loop_mode: String,
    /// Include `zen7_loop_weights.safetensors` parameters in the optimizer and export updated
    /// `<out_dir>/zen7_loop_weights.safetensors` when `--train-loop-passes > 1`.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub train_loop_weights: bool,
    /// Group similarly-sized sequences into deterministic length-homogeneous microbatches
    /// (shuffling bucket order with `--seed`) to minimize length-variance waste and maximize
    /// GPU SM utilization.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub length_bucket: bool,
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

/// Dedicated full-model BF16 GRPO-RLVR CLI (`zen7-qat grpo-rlvr`) consuming scored rollout JSONL
/// (e.g. from `gen-bench bench reward`, AA-Omniscience calibration, or `hanzo-vm` sandboxes).
#[derive(Parser, Debug, Clone)]
pub struct GrpoRlvrArgs {
    /// Scored rollout JSONL path (`advantage` / `reward`+`group_id`, optional `old_logprobs` /
    /// `ref_logprobs`, plus `messages` or `prompt` + `completion`/`response`).
    #[arg(long)]
    pub rollouts: PathBuf,
    /// Advantage field name in `--rollouts` JSONL (default: `advantage`).
    #[arg(long, default_value = "advantage")]
    pub advantage_field: String,
    /// Shared recovery / model / LoRA / loop / resume configuration.
    #[command(flatten)]
    pub recover: RecoverArgs,
}

#[derive(Parser, Debug, Clone)]
pub struct MergeGgufArgs {
    /// Input GGUF file (supports dense AND routed MoE `blk.{L}.ffn_{gate,up,down}_exps.weight`
    /// `PTQ1_0` blockwise optimal ternary merge).
    #[arg(long)]
    pub gguf: Option<PathBuf>,
    /// Base BF16/safetensors checkpoint directory (required when `--gguf` is omitted).
    #[arg(long)]
    pub base: Option<PathBuf>,
    /// Trained adapter directory containing `adapters.safetensors` + `adapter_config.json`,
    /// or direct path to `adapters.safetensors`.
    #[arg(long)]
    pub adapter: PathBuf,
    /// Output `.gguf` file path (for GGUF merge) or output checkpoint directory (for `zen7_merge::merge_out`).
    #[arg(long)]
    pub out: PathBuf,
    /// Expert format when merging into safetensors (`bf16` or `nvfp4`).
    #[arg(long, default_value = "bf16")]
    pub experts: String,
    /// Optional explicit LoRA scale override for routed modules (defaults to `adapter_config.json`).
    #[arg(long)]
    pub routed_scale: Option<f64>,
    /// Optional explicit LoRA scale override for dense modules (defaults to `adapter_config.json`).
    #[arg(long)]
    pub dense_scale: Option<f64>,
    /// Allow binding previously unbound tensors during GGUF merge (retained for CLI compatibility).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub bind: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MergeGgufReport {
    pub schema_version: String,
    pub mode: String,
    pub organization: String,
    pub url: String,
    pub merged_tensors: usize,
    pub dense_merged: usize,
    pub routed_merged: usize,
    pub experts_updated: usize,
    pub ptq1_blocks_repacked: u64,
    pub trit_flips: u64,
    pub total_trits: u64,
    pub trit_flip_rate: f64,
    pub max_err: f64,
    pub max_quant_err: f64,
    pub non_finite_count: usize,
    pub elapsed_secs: f64,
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
    /// Optional BCP-47 / FLORES-200 language tag (e.g. `"fra_Latn"`, `"jpn_Jpan"`, `"eng_Latn"`,
    /// `"code"`, `"zho_Hans"`) written to `labels.jsonl` when `--export-final-hidden` is used.
    /// Falls back to `category` when omitted.
    #[serde(default)]
    pub lang: Option<String>,
    /// Optional positive sample weight (defaults to `1.0`).
    #[serde(default, alias = "sample_weight")]
    pub weight: Option<f64>,
    /// Optional signed GRPO-RLVR advantage carried through `capture-teacher` for unified
    /// single-stage SFT + selective-KL + RLVR training (including `--from-hidden-layer`).
    #[serde(default)]
    pub advantage: Option<f32>,
    /// Optional scalar RLVR reward for automatic group-relative advantage normalization.
    #[serde(default)]
    pub reward: Option<f64>,
    /// Optional RLVR group identifier for group-relative advantage normalization.
    #[serde(default)]
    pub group_id: Option<String>,
    /// Optional behavior-policy per-token log-probabilities.
    #[serde(default)]
    pub old_logprobs: Option<Vec<f32>>,
    /// Optional reference-policy per-token log-probabilities (auto-captured from clean teacher when omitted).
    #[serde(default)]
    pub ref_logprobs: Option<Vec<f32>>,
}

/// Optional per-example RLVR metadata stored in `TeacherCacheManifest::rlvr_rows` so
/// `--from-hidden-layer` unified runs can train SFT + selective KL + RLVR from one cache.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedRlvrMeta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub advantage: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reward: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub old_logprobs: Option<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_logprobs: Option<Vec<f32>>,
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
    pub corpus_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub teacher_fingerprint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_fingerprint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dtype: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_seq_len: Option<usize>,
    #[serde(default)]
    pub strict_length: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub force_generate: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature_bits: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_hidden_layer: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hidden_start_layer: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hidden_file: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub rlvr_rows: BTreeMap<usize, CachedRlvrMeta>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sample_weights: BTreeMap<usize, f64>,
    pub examples: Vec<CachedExampleMeta>,
}

/// Optional per-example GRPO / RLVR policy-gradient metadata attached to a
/// [`LoadedTeacherExample`] when loaded with `--rlvr-advantage-field` or `zen7-qat grpo-rlvr`.
#[derive(Debug, Clone)]
pub struct RlvrExampleData {
    /// Signed group-normalized advantage (`> 0` reinforces rollout tokens; `< 0` suppresses
    /// wrong hallucinations or failing VM-sandbox trajectories; `0.0` produces zero policy grad).
    pub advantage: f32,
    /// Optional per-token behavior-policy log-probabilities `log pi_old(y_t | x, y_<t)`
    /// (`len == learned_len`). When `None`, defaults to detached current `log pi_theta(y_t)`.
    pub old_logprobs: Option<Vec<f32>>,
    /// Optional per-token reference-policy log-probabilities `log pi_ref(y_t | x, y_<t)`
    /// (`len == learned_len`) for unbiased non-negative Schulman K3 KL anchoring.
    pub ref_logprobs: Option<Vec<f32>>,
}

/// Loss hyperparameters for full-model GRPO-RLVR PPO-clip + Schulman K3 KL updates.
#[derive(Debug, Clone, Copy)]
pub struct RlvrLossConfig {
    pub clip_eps: f64,
    pub kl_beta: f64,
}

impl Default for RlvrLossConfig {
    fn default() -> Self {
        Self {
            clip_eps: DEFAULT_RLVR_CLIP_EPS,
            kl_beta: DEFAULT_RLVR_KL_BETA,
        }
    }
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
    /// Optional GRPO-RLVR advantage and per-token old/reference log-probabilities.
    pub rlvr: Option<RlvrExampleData>,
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
            .field("has_rlvr", &self.rlvr.is_some())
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
            if let Some((tools_part, rest_sys)) = sys.split_once("\n\nYou are ") {
                out.push_str("\n\n");
                out.push_str(tools_part.trim_end());
                out.push_str("<|im_end|>\n<|im_start|>system\nYou are ");
                out.push_str(rest_sys);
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

/// Parse a flexible layer specification supporting both contiguous ranges (`"24..=39"`) and
/// arbitrary comma-separated non-contiguous sets (`"16..=23,28..=39"` or `"20,24,28..=39"`).
/// Returns `(bounding_range, exact_layer_set)`.
pub fn parse_layer_spec(spec: &str) -> Result<(RangeInclusive<usize>, BTreeSet<usize>)> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        bail!("layer specification must be non-empty");
    }
    let mut set = BTreeSet::new();
    for part in trimmed.split(',') {
        let p = part.trim();
        if p.is_empty() {
            bail!("empty segment in layer spec '{spec}'");
        }
        let r = parse_layer_range(p)?;
        for l in r {
            set.insert(l);
        }
    }
    let first = *set.first().ok_or_else(|| anyhow::anyhow!("empty layer set '{spec}'"))?;
    let last = *set.last().ok_or_else(|| anyhow::anyhow!("empty layer set '{spec}'"))?;
    Ok((first..=last, set))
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
    load_zen7_model_from_layer_with_loop_passes(model_path, ple_gguf, device, dtype, start_layer, 1)
}

/// Validate `--train-loop-passes`, `--loop-mode`, and `--from-hidden-layer` compatibility.
pub fn validate_train_loop_args(
    train_loop_passes: usize,
    loop_mode: &str,
    from_hidden_layer: Option<usize>,
) -> Result<LoopMode> {
    if train_loop_passes == 0 || train_loop_passes > MAX_LOOP_PASSES {
        bail!(
            "--train-loop-passes={train_loop_passes} is outside valid range 1..={MAX_LOOP_PASSES}"
        );
    }
    if train_loop_passes > 1 && from_hidden_layer.is_some() {
        bail!(
            "--train-loop-passes={train_loop_passes} requires full model (--from-hidden-layer must be unset)"
        );
    }
    loop_mode
        .parse::<LoopMode>()
        .map_err(|e| anyhow::anyhow!("invalid --loop-mode '{loop_mode}': {e}"))
}

/// Load a Zen 7 `ModelWeights` starting at `start_layer`, optionally loading
/// `zen7_loop_weights.safetensors` for `train_loop_passes > 1` (`1` = stock single pass with
/// zero loop overhead).
pub fn load_zen7_model_from_layer_with_loop_passes(
    model_path: &Path,
    ple_gguf: Option<&Path>,
    device: &Device,
    dtype: DType,
    start_layer: usize,
    train_loop_passes: usize,
) -> Result<(ModelWeights, usize, Vec<u32>)> {
    if train_loop_passes == 0 || train_loop_passes > MAX_LOOP_PASSES {
        bail!(
            "--train-loop-passes={train_loop_passes} is outside valid range 1..={MAX_LOOP_PASSES}"
        );
    }
    if train_loop_passes > 1 && start_layer > 0 {
        bail!(
            "--train-loop-passes={train_loop_passes} requires start_layer=0 (got {start_layer})"
        );
    }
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
        let mut model = ModelWeights::from_gguf_from_layer(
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
            if train_loop_passes > 1 {
                let limits = Limits {
                    default: train_loop_passes,
                    max: train_loop_passes,
                };
                model.attach_loop_from_dir_with_limits(dir, limits)?;
            }
        } else if train_loop_passes > 1 {
            bail!(
                "--train-loop-passes={train_loop_passes} cannot locate sibling zen7_loop_weights.safetensors for {}",
                model_path.display()
            );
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
    let model = ModelWeights::new_from_layer_with_loop_passes(
        &cfg,
        vb,
        &shards,
        Box::new(DummyDeviceMapper {
            nm_device: device.clone(),
        }),
        AttentionImplementation::Eager,
        dtype,
        start_layer,
        train_loop_passes,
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

/// Selective KL weighting for unified BF16 training (`L_sft + λ_kl * KL + λ_outcome * L_rlvr + λ_retention + λ_reg`):
/// - `kl_lock == true` (retention anchor): `kl_beta * retention_weight`
/// - `kl_lock == false && use_kl == false` (correction row where teacher was wrong): `0.0`
/// - `kl_lock == false && use_kl == true` (general SFT row): `sft_kl_beta.unwrap_or(kl_beta)`
#[inline]
pub fn effective_kl_weight(
    kl_beta: f64,
    sft_kl_beta: Option<f64>,
    retention_weight: f64,
    use_kl: bool,
    kl_lock: bool,
) -> f64 {
    if kl_lock {
        if use_kl {
            (kl_beta * retention_weight).max(0.0)
        } else {
            0.0
        }
    } else if use_kl {
        sft_kl_beta.unwrap_or(kl_beta).max(0.0)
    } else {
        0.0
    }
}

/// Unified multi-objective configuration attached to [`QatRunExtras`].
#[derive(Debug, Clone)]
pub struct UnifiedObjectiveConfig {
    /// Separate KL weight on non-`kl_lock` `use_kl=true` SFT rows (`None` inherits `kl_beta`).
    pub sft_kl_beta: Option<f64>,
    /// Multiplier `lambda_outcome` on RLVR PPO-clip + K3 loss.
    pub rlvr_weight: f64,
    /// Multiplier `lambda_retention` on `kl_lock` retention anchor rows.
    pub retention_weight: f64,
    /// Explicit zero-materialization L2 weight-drift regularization `lambda_reg * sum ||scale * B @ A||_F^2`.
    pub l2_drift_lambda: f64,
    /// Per-module spectral / operator-norm trust-region cap `sigma_1(Delta W) / sigma_1(W_base) <= max_rel_spec` (`0.0` = disabled).
    pub max_rel_spec: f64,
    /// Optional per-example positive sample weights keyed by `ex.meta.index`.
    pub sample_weights: BTreeMap<usize, f64>,
    /// Apply PCGrad orthogonal projection when `cos(g_task, g_anchor) < 0.0` inside mixed batches.
    pub project_conflicting_grads: bool,
    /// Optional KL drift ceiling (`0.0` = disabled): skip step when batch KL > `max_kl_drift`.
    pub max_kl_drift: f64,
    /// Optional policy token entropy floor (`0.0` = disabled): skip step when RLVR entropy < `min_entropy`.
    pub min_entropy: f64,
    /// Optional early-stopping patience in 10-step windows (`0` = disabled).
    pub early_stop_patience: usize,
    /// Minimum EMA total-loss improvement to reset early-stopping patience.
    pub early_stop_min_delta: f64,
}

impl Default for UnifiedObjectiveConfig {
    fn default() -> Self {
        Self {
            sft_kl_beta: None,
            rlvr_weight: 1.0,
            retention_weight: 1.0,
            l2_drift_lambda: 0.0,
            max_rel_spec: 0.0,
            sample_weights: BTreeMap::new(),
            project_conflicting_grads: false,
            max_kl_drift: 0.0,
            min_entropy: 0.0,
            early_stop_patience: 0,
            early_stop_min_delta: 1e-4,
        }
    }
}

/// Per-family (`ex.meta.category`) loss & entropy telemetry emitted in `QatRunMetrics`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FamilyLossMetrics {
    pub count: usize,
    pub initial_loss: f64,
    pub final_loss: f64,
    pub mean_loss: f64,
    pub mean_ce_or_ppo: f64,
    pub mean_kl_or_k3: f64,
    pub mean_entropy: f64,
}

/// Gradient-conflict cosine telemetry between task (`!kl_lock`) and retention (`kl_lock`) updates.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GradConflictMetrics {
    pub steps_measured: usize,
    pub mean_cosine: f64,
    pub min_cosine: f64,
    pub max_cosine: f64,
    pub conflict_steps: usize,
    pub conflict_fraction: f64,
    pub projected_steps: usize,
}

/// Zero-materialization parameter diff & update-norm receipt proving real bounded weight updates.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UpdateDiffReceipt {
    pub total_delta_frob_l2: f64,
    pub mean_rel_frob: f64,
    pub max_rel_frob_observed: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_rel_frob_module: Option<String>,
    #[serde(default)]
    pub max_rel_spec_observed: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_rel_spec_module: Option<String>,
    #[serde(default)]
    pub min_stable_rank: f64,
    #[serde(default)]
    pub mean_stable_rank: f64,
    pub nonzero_modules: usize,
    pub total_modules: usize,
    #[serde(default)]
    pub per_layer_delta_frob: BTreeMap<usize, f64>,
    pub param_diff_verified: bool,
}

/// Exact zero-materialization `(sigma_1(scale * B @ A), ||scale * B @ A||_F)` for dense 2D LoRA
/// factors `A: [r, in]`, `B: [out, r]`.
///
/// Uses the exact identity `sigma_1(B @ A)^2 = lambda_max((B^T B) @ (A A^T))` on tiny `r x r`
/// Gram matrices (`r <= 64`), avoiding `[out, in]` allocation while matching full SVD to `< 1e-5`.
pub fn exact_lora_spectral_and_frob_2d(
    a: &Tensor,
    b: &Tensor,
    scale: f64,
) -> Result<(f64, f64)> {
    let a_f = a.detach().to_dtype(DType::F32)?;
    let b_f = b.detach().to_dtype(DType::F32)?;
    let r = a_f.dim(0)?;
    if r == 0 || scale <= 0.0 {
        return Ok((0.0, 0.0));
    }
    let gb_v = b_f
        .t()?
        .matmul(&b_f)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let ga_v = a_f
        .matmul(&a_f.t()?)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    // Form M = G_b @ G_a (r x r) in f64; tr(M) = ||B A||_F^2 and lambda_max(M) = sigma_1(B A)^2.
    let mut m = vec![0.0f64; r * r];
    let mut trace = 0.0f64;
    for i in 0..r {
        for j in 0..r {
            let mut acc = 0.0f64;
            for k in 0..r {
                acc += (gb_v[i * r + k] as f64) * (ga_v[k * r + j] as f64);
            }
            m[i * r + j] = acc;
            if i == j {
                trace += acc;
            }
        }
    }
    let frob_sq = trace.max(0.0);
    let frob = scale * frob_sq.sqrt();
    if frob <= 1e-15 {
        return Ok((0.0, 0.0));
    }
    // Seed power iteration with the highest-norm column of M (guaranteed non-orthogonal to v_1).
    let mut best_col = 0usize;
    let mut best_norm_sq = -1.0f64;
    for j in 0..r {
        let mut s = 0.0f64;
        for i in 0..r {
            let v = m[i * r + j];
            s += v * v;
        }
        if s > best_norm_sq {
            best_norm_sq = s;
            best_col = j;
        }
    }
    let mut x = vec![0.0f64; r];
    if best_norm_sq > 1e-30 {
        let inv = 1.0 / best_norm_sq.sqrt();
        for i in 0..r {
            x[i] = m[i * r + best_col] * inv;
        }
    } else {
        x[0] = 1.0;
    }
    let mut lambda_max = 0.0f64;
    let mut y = vec![0.0f64; r];
    for _ in 0..64 {
        let mut ny_sq = 0.0f64;
        for i in 0..r {
            let mut acc = 0.0f64;
            for j in 0..r {
                acc += m[i * r + j] * x[j];
            }
            y[i] = acc;
            ny_sq += acc * acc;
        }
        let ny = ny_sq.sqrt();
        if !ny.is_finite() || ny <= 1e-30 {
            lambda_max = 0.0;
            break;
        }
        lambda_max = ny;
        let inv = 1.0 / ny;
        for i in 0..r {
            x[i] = y[i] * inv;
        }
    }
    // Spectral norm cannot exceed Frobenius norm (guard tiny f64 rounding).
    let sigma_1 = (scale * lambda_max.max(0.0).sqrt()).min(frob);
    Ok((sigma_1, frob))
}

/// Apply exact zero-materialization per-module spectral / operator-norm trust-region clamping:
/// for every dense adapted module with `sigma_1(scale * B @ A) > max_rel_spec * sigma_1(W_base)`,
/// rescales `B` in-place so `sigma_1(Delta W) / sigma_1(W_base) <= max_rel_spec`.
/// Returns the count of clamped dense modules.
pub fn clamp_adapter_spectral_trust_region(
    adapter: &Adapter,
    base_spec_norms: &BTreeMap<String, f64>,
    max_rel_spec: f64,
) -> Result<usize> {
    if max_rel_spec <= 0.0 {
        return Ok(0);
    }
    let mut clamped = 0usize;
    for (key, f) in &adapter.modules {
        if f.experts().is_some() {
            continue;
        }
        let base_spec = require_dense_norm(base_spec_norms, key, "spectral")?;
        let scale = adapter.module_scale(f);
        let (sigma_1, _) = exact_lora_spectral_and_frob_2d(f.a.as_tensor(), f.b.as_tensor(), scale)?;
        let cap = max_rel_spec * base_spec;
        if sigma_1 > cap && sigma_1.is_finite() {
            let ratio = cap / sigma_1;
            let b_new = (f.b.as_tensor() * ratio)?;
            f.b.set(&b_new)?;
            clamped += 1;
        }
    }
    Ok(clamped)
}

/// Compute exact zero-materialization L2 weight-drift regularization:
/// `L_reg = lambda_reg * sum_m ||scale_m * B_m @ A_m||_F^2 = lambda_reg * sum_m scale_m^2 * tr((B_m^T B_m)(A_m A_m^T))`
/// and exact analytic gradients:
/// - `dL_reg / dA_m = 2 * lambda_reg * scale_m^2 * (B_m^T B_m) @ A_m`
/// - `dL_reg / dB_m = 2 * lambda_reg * scale_m^2 * B_m @ (A_m A_m^T)`
/// Works for both dense 2D (`[r, in]`, `[out, r]`) and routed 3D (`[E, r, in]`, `[E, out, r]`) modules
/// without ever materializing `[out, in]` or `[E, out, in]`.
pub fn compute_l2_drift_penalty_and_grads(
    adapter: &Adapter,
    lambda_reg: f64,
) -> Result<(f64, Vec<(Tensor, Tensor)>)> {
    if !lambda_reg.is_finite() || lambda_reg <= 0.0 {
        return Ok((0.0, Vec::new()));
    }
    let mut total_loss = 0.0f64;
    let mut grads = Vec::with_capacity(adapter.modules.len());
    for (_key, f) in &adapter.modules {
        let scale = adapter.module_scale(f);
        let s2 = scale * scale;
        let a = f.a.as_tensor().detach().to_dtype(DType::F32)?;
        let b = f.b.as_tensor().detach().to_dtype(DType::F32)?;
        let (btb, aat, ga, gb, tr_val) = if f.experts().is_some() {
            let btb = b.transpose(1, 2)?.matmul(&b)?; // [E, r, r]
            let aat = a.matmul(&a.transpose(1, 2)?)?; // [E, r, r]
            let tr = (&btb * &aat)?
                .sum_all()?
                .to_scalar::<f32>()? as f64;
            let coeff = 2.0 * lambda_reg * s2;
            let ga = (btb.matmul(&a)? * coeff)?;
            let gb = (b.matmul(&aat)? * coeff)?;
            (btb, aat, ga, gb, tr)
        } else {
            let btb = b.t()?.matmul(&b)?; // [r, r]
            let aat = a.matmul(&a.t()?)?; // [r, r]
            let tr = (&btb * &aat)?
                .sum_all()?
                .to_scalar::<f32>()? as f64;
            let coeff = 2.0 * lambda_reg * s2;
            let ga = (btb.matmul(&a)? * coeff)?;
            let gb = (b.matmul(&aat)? * coeff)?;
            (btb, aat, ga, gb, tr)
        };
        drop(btb);
        drop(aat);
        total_loss += lambda_reg * s2 * tr_val.max(0.0);
        grads.push((ga, gb));
    }
    Ok((total_loss, grads))
}

/// Compute exact cosine similarity between flattened task gradients `g_task` and retention-anchor
/// gradients `g_anchor`, and optionally apply PCGrad orthogonal projection to `g_task` in-place
/// whenever `cos(g_task, g_anchor) < 0.0` (`g_task <- g_task - (<g_task, g_anchor> / ||g_anchor||^2) * g_anchor`).
/// Returns `(cosine_before_projection, was_projected)`.
pub fn compute_grad_cosine_and_optional_pcgrad(
    g_task: &mut [Option<Tensor>],
    g_anchor: &[Option<Tensor>],
    project_conflicts: bool,
) -> Result<(Option<f64>, bool)> {
    let mut dot = 0.0f64;
    let mut norm_t_sq = 0.0f64;
    let mut norm_a_sq = 0.0f64;
    for (gt_opt, ga_opt) in g_task.iter().zip(g_anchor.iter()) {
        if let Some(gt) = gt_opt {
            norm_t_sq += gt.sqr()?.sum_all()?.to_scalar::<f32>()? as f64;
        }
        if let Some(ga) = ga_opt {
            norm_a_sq += ga.sqr()?.sum_all()?.to_scalar::<f32>()? as f64;
        }
        if let (Some(gt), Some(ga)) = (gt_opt, ga_opt) {
            dot += (gt * ga)?.sum_all()?.to_scalar::<f32>()? as f64;
        }
    }
    let denom = (norm_t_sq * norm_a_sq).sqrt();
    if !denom.is_finite() || denom <= 1e-12 {
        return Ok((None, false));
    }
    let cos = (dot / denom).clamp(-1.0, 1.0);
    if project_conflicts && cos < 0.0 && norm_a_sq > 1e-12 {
        let proj_scale = dot / norm_a_sq; // negative scalar
        for (gt_opt, ga_opt) in g_task.iter_mut().zip(g_anchor.iter()) {
            if let Some(ga) = ga_opt {
                let adj = (ga * (-proj_scale))?;
                *gt_opt = Some(match gt_opt.take() {
                    Some(gt) => (gt + adj)?,
                    None => adj,
                });
            }
        }
        return Ok((Some(cos), true));
    }
    Ok((Some(cos), false))
}

/// Compute exact zero-materialization parameter diff & update-norm receipt from adapter factors.
pub fn compute_update_diff_receipt(
    adapter: &Adapter,
    base_norms: &BTreeMap<String, f64>,
    routed_base_norms: &BTreeMap<String, Vec<f64>>,
) -> Result<UpdateDiffReceipt> {
    compute_update_diff_receipt_with_spec(adapter, base_norms, None, routed_base_norms)
}

/// Same as [`compute_update_diff_receipt`], plus per-module spectral operator-norm ratio
/// `sigma_1(Delta W) / sigma_1(W_base)` and stable-rank `||Delta W||_F^2 / sigma_1(Delta W)^2`
/// telemetry for every dense module.
pub fn compute_update_diff_receipt_with_spec(
    adapter: &Adapter,
    base_norms: &BTreeMap<String, f64>,
    base_spec_norms: Option<&BTreeMap<String, f64>>,
    routed_base_norms: &BTreeMap<String, Vec<f64>>,
) -> Result<UpdateDiffReceipt> {
    let mut total_sq = 0.0f64;
    let mut rel_sum = 0.0f64;
    let mut rel_cnt = 0usize;
    let mut max_rel = 0.0f64;
    let mut max_rel_mod: Option<String> = None;
    let mut max_rel_spec = 0.0f64;
    let mut max_rel_spec_mod: Option<String> = None;
    let mut min_stable_rank = f64::INFINITY;
    let mut stable_rank_sum = 0.0f64;
    let mut stable_rank_cnt = 0usize;
    let mut nonzero_modules = 0usize;
    let mut per_layer_sq: BTreeMap<usize, f64> = BTreeMap::new();
    let mut all_finite = true;

    for (key, f) in &adapter.modules {
        let scale = adapter.module_scale(f);
        let a = f.a.as_tensor().detach().to_dtype(DType::F32)?;
        let b = f.b.as_tensor().detach().to_dtype(DType::F32)?;
        let mod_sq = if let Some(num_experts) = f.experts() {
            let btb = b.transpose(1, 2)?.matmul(&b)?;
            let aat = a.matmul(&a.transpose(1, 2)?)?;
            let tr_vec = (btb * aat)?
                .sum(2)?
                .sum(1)?
                .to_device(&Device::Cpu)?
                .to_vec1::<f32>()?;
            let mut sum_sq = 0.0f64;
            let base_vec = routed_base_norms.get(key);
            for (e, &tr_f) in tr_vec.iter().enumerate().take(num_experts) {
                let sq = (scale * scale) * (tr_f.max(0.0) as f64);
                if !sq.is_finite() {
                    all_finite = false;
                }
                sum_sq += sq;
                if let Some(bn) = base_vec.and_then(|v| v.get(e)).copied() {
                    if bn > 0.0 && bn.is_finite() {
                        let rel = sq.sqrt() / bn;
                        rel_sum += rel;
                        rel_cnt += 1;
                        if rel > max_rel {
                            max_rel = rel;
                            max_rel_mod = Some(format!("{key}[e={e}]"));
                        }
                    }
                }
            }
            sum_sq
        } else {
            let (sigma_1, frob) = exact_lora_spectral_and_frob_2d(&a, &b, scale)?;
            let sq = frob * frob;
            if !sq.is_finite() || !sigma_1.is_finite() {
                all_finite = false;
            }
            if let Some(&bn) = base_norms.get(key) {
                if bn > 0.0 && bn.is_finite() {
                    let rel = frob / bn;
                    rel_sum += rel;
                    rel_cnt += 1;
                    if rel > max_rel {
                        max_rel = rel;
                        max_rel_mod = Some(key.clone());
                    }
                }
            }
            if sigma_1 > 1e-12 {
                let srank = (frob / sigma_1).powi(2).max(1.0);
                if srank.is_finite() {
                    min_stable_rank = min_stable_rank.min(srank);
                    stable_rank_sum += srank;
                    stable_rank_cnt += 1;
                }
                if let Some(bs) = base_spec_norms.and_then(|m| m.get(key)).copied() {
                    if bs > 0.0 && bs.is_finite() {
                        let rel_s = sigma_1 / bs;
                        if rel_s > max_rel_spec {
                            max_rel_spec = rel_s;
                            max_rel_spec_mod = Some(key.clone());
                        }
                    }
                }
            }
            sq
        };

        if mod_sq > 1e-18 {
            nonzero_modules += 1;
        }
        total_sq += mod_sq;
        if let Some(l) = parse_module_layer(key) {
            *per_layer_sq.entry(l).or_insert(0.0) += mod_sq;
        }
    }

    let per_layer_delta_frob: BTreeMap<usize, f64> = per_layer_sq
        .into_iter()
        .map(|(l, sq)| (l, sq.sqrt()))
        .collect();
    let total_delta_frob_l2 = total_sq.sqrt();
    let mean_rel_frob = if rel_cnt > 0 {
        rel_sum / (rel_cnt as f64)
    } else {
        0.0
    };
    let param_diff_verified = all_finite && total_delta_frob_l2.is_finite() && nonzero_modules > 0;

    Ok(UpdateDiffReceipt {
        total_delta_frob_l2,
        mean_rel_frob,
        max_rel_frob_observed: max_rel,
        max_rel_frob_module: max_rel_mod,
        max_rel_spec_observed: max_rel_spec,
        max_rel_spec_module: max_rel_spec_mod,
        min_stable_rank: if stable_rank_cnt > 0 {
            min_stable_rank
        } else {
            0.0
        },
        mean_stable_rank: if stable_rank_cnt > 0 {
            stable_rank_sum / (stable_rank_cnt as f64)
        } else {
            0.0
        },
        nonzero_modules,
        total_modules: adapter.modules.len(),
        per_layer_delta_frob,
        param_diff_verified,
    })
}

/// Compute exact GRPO PPO-clip surrogate + unbiased non-negative Schulman K3 KL loss AND exact
/// policy token Shannon entropy `H = -mean_t sum_v p_v log p_v` over real token logits
/// `[c_len, vocab]` (`F32`) and target completion token IDs `[c_len]`.
/// Returns `(total_loss_tensor, ppo_scalar, k3_kl_scalar, clip_fraction, mean_token_entropy)`.
pub fn grpo_rlvr_token_loss_with_entropy(
    logits_f32: &Tensor,
    target_ids: &[u32],
    advantage: f64,
    old_logprobs: Option<&[f32]>,
    ref_logprobs: Option<&[f32]>,
    clip_eps: f64,
    kl_beta: f64,
) -> hanzo_ml::Result<(Tensor, f64, f64, f64, f64)> {
    let c_len = target_ids.len();
    if c_len == 0 {
        hanzo_ml::bail!("grpo_rlvr_token_loss requires at least 1 target token");
    }
    if !advantage.is_finite() {
        hanzo_ml::bail!("grpo_rlvr_token_loss received non-finite advantage: {advantage}");
    }
    if !clip_eps.is_finite() || clip_eps < 0.0 {
        hanzo_ml::bail!("grpo_rlvr_token_loss requires finite clip_eps >= 0, got {clip_eps}");
    }
    if !kl_beta.is_finite() || kl_beta < 0.0 {
        hanzo_ml::bail!("grpo_rlvr_token_loss requires finite kl_beta >= 0, got {kl_beta}");
    }
    let dev = logits_f32.device();
    let log_probs_all = hanzo_nn::ops::log_softmax(logits_f32, D::Minus1)?; // [c_len, vocab]
    // Detached token Shannon entropy H = -mean_t sum_v p_{t,v} log p_{t,v} for anti-collapse telemetry.
    let lp_det = log_probs_all.detach();
    let probs_det = lp_det.exp()?;
    let entropy_val = (probs_det * lp_det)?
        .sum(D::Minus1)?
        .neg()?
        .mean_all()?
        .to_scalar::<f32>()? as f64;
    let entropy_val = if entropy_val.is_finite() {
        entropy_val.max(0.0)
    } else {
        0.0
    };

    let ids_col = Tensor::new(target_ids, dev)?.unsqueeze(1)?; // [c_len, 1]
    let cur_lp = log_probs_all.gather(&ids_col, 1)?.squeeze(1)?; // [c_len] F32

    let old_lp = match old_logprobs {
        Some(slice) => {
            if slice.len() != c_len {
                hanzo_ml::bail!(
                    "old_logprobs length {} != target_ids length {c_len}",
                    slice.len()
                );
            }
            Tensor::new(slice, dev)?
        }
        None => cur_lp.detach(),
    };

    let log_ratio = (&cur_lp - &old_lp)?.clamp(-20.0f64, 20.0f64)?;
    let ratio = log_ratio.exp()?; // [c_len]
    let ratio_vals = ratio.detach().to_vec1::<f32>()?;

    let hi = 1.0 + clip_eps;
    let lo = (1.0 - clip_eps).max(0.0);
    let mut unclipped_mask = vec![0.0f32; c_len];
    let mut clipped_const = vec![0.0f32; c_len];
    let mut clipped_count = 0usize;

    for (i, &r_f32) in ratio_vals.iter().enumerate() {
        let r = r_f32 as f64;
        if advantage >= 0.0 {
            if r > hi {
                clipped_count += 1;
                clipped_const[i] = (hi * advantage) as f32;
            } else {
                unclipped_mask[i] = 1.0;
            }
        } else if r < lo {
            clipped_count += 1;
            clipped_const[i] = (lo * advantage) as f32;
        } else {
            unclipped_mask[i] = 1.0;
        }
    }

    let mask_t = Tensor::new(unclipped_mask.as_slice(), dev)?;
    let clipped_const_t = Tensor::new(clipped_const.as_slice(), dev)?;
    let ppo_terms = (((&ratio * (-advantage))? * &mask_t)? - &clipped_const_t)?;
    let ppo_loss = ppo_terms.mean_all()?;
    let ppo_val = ppo_loss.to_scalar::<f32>()? as f64;
    let clip_frac = (clipped_count as f64) / (c_len as f64);

    let mut total = ppo_loss;
    let mut k3_val = 0.0f64;
    if kl_beta > 0.0 {
        if let Some(ref_slice) = ref_logprobs {
            if ref_slice.len() != c_len {
                hanzo_ml::bail!(
                    "ref_logprobs length {} != target_ids length {c_len}",
                    ref_slice.len()
                );
            }
            let ref_lp = Tensor::new(ref_slice, dev)?;
            let delta = (&ref_lp - &cur_lp)?.clamp(-20.0f64, 20.0f64)?;
            let k3_terms = ((delta.exp()? - &delta)? - 1.0f64)?;
            let k3_loss = k3_terms.mean_all()?;
            k3_val = k3_loss.to_scalar::<f32>()? as f64;
            let k3_scaled = (k3_loss * kl_beta)?;
            total = (total + k3_scaled)?;
        }
    }

    Ok((total, ppo_val, k3_val, clip_frac, entropy_val))
}

/// Compute exact GRPO PPO-clip surrogate + unbiased non-negative Schulman K3 KL loss over real
/// token logits `[c_len, vocab]` (`F32`) and target completion token IDs `[c_len]`.
/// Returns `(total_loss_tensor, ppo_scalar, k3_kl_scalar, clip_fraction)`.
pub fn grpo_rlvr_token_loss(
    logits_f32: &Tensor,
    target_ids: &[u32],
    advantage: f64,
    old_logprobs: Option<&[f32]>,
    ref_logprobs: Option<&[f32]>,
    clip_eps: f64,
    kl_beta: f64,
) -> hanzo_ml::Result<(Tensor, f64, f64, f64)> {
    let (loss, ppo, k3, cf, _ent) = grpo_rlvr_token_loss_with_entropy(
        logits_f32,
        target_ids,
        advantage,
        old_logprobs,
        ref_logprobs,
        clip_eps,
        kl_beta,
    )?;
    Ok((loss, ppo, k3, cf))
}

/// Compute combined pure-Rust `ce_weight * L_CE + kl_beta * L_KL` (or GRPO-RLVR PPO-clip +
/// Schulman K3 KL when `ex.rlvr.is_some()`) from `logits` (`[1, seq, vocab]`) for one example.
/// Returns `(total_loss, ce_or_ppo_scalar, kl_or_k3_scalar)`.
pub fn qat_example_loss(
    logits: &Tensor,
    ex: &LoadedTeacherExample,
    ce_weight: f64,
    kl_beta: f64,
    kl_temp: f64,
) -> hanzo_ml::Result<(Tensor, f64, f64)> {
    let (loss, primary, kl, _clip) = qat_example_loss_with_rlvr(
        logits,
        ex,
        ce_weight,
        kl_beta,
        kl_temp,
        RlvrLossConfig::default(),
    )?;
    Ok((loss, primary, kl))
}

/// Full-logit loss supporting both standard QAT (`ce_weight * L_CE + kl_beta * L_KL`) and
/// full-model BF16 GRPO-RLVR (`PPO-clip + Schulman K3 KL`, returning `(loss, ppo_or_ce, kl_or_k3, clip_frac)`).
pub fn qat_example_loss_with_rlvr(
    logits: &Tensor,
    ex: &LoadedTeacherExample,
    ce_weight: f64,
    kl_beta: f64,
    kl_temp: f64,
    rlvr_cfg: RlvrLossConfig,
) -> hanzo_ml::Result<(Tensor, f64, f64, f64)> {
    let (loss, primary, kl, cf, _ent) = qat_example_loss_unified(
        logits,
        ex,
        ce_weight,
        kl_beta,
        kl_temp,
        rlvr_cfg,
        &UnifiedObjectiveConfig::default(),
    )?;
    Ok((loss, primary, kl, cf))
}

// Both full-logit and chunked losses must reject invalid anchors before the RLVR/CE branches.
fn checked_row_weight(
    ex: &LoadedTeacherExample,
    kl_beta: f64,
    unified: &UnifiedObjectiveConfig,
) -> hanzo_ml::Result<f64> {
    let weight = unified.sample_weights.get(&ex.meta.index).copied().unwrap_or(1.0);
    if !weight.is_finite() || weight <= 0.0 {
        hanzo_ml::bail!("example '{}' requires a positive finite sample weight", ex.meta.id);
    }
    if ex.meta.kl_lock {
        let beta = kl_beta * unified.retention_weight * weight;
        let expected = ex.target_positions.len().checked_mul(ex.top_k);
        if ex.rlvr.is_some()
            || !ex.meta.use_kl
            || !beta.is_finite()
            || beta <= 0.0
            || ex.top_k == 0
            || ex.target_positions.is_empty()
            || expected != Some(ex.topk_ids.len())
            || expected != Some(ex.topk_log_probs.len())
        {
            hanzo_ml::bail!(
                "KL anchor '{}' needs a positive KL weight, valid teacher top-k and no RLVR target",
                ex.meta.id
            );
        }
    }
    Ok(weight)
}

/// Unified full-logit loss supporting selective KL masking (`--sft-kl-beta`), retention
/// weighting (`--retention-weight`), outcome RLVR weighting (`--rlvr-weight`), per-row
/// `sample_weights`, and exact token entropy telemetry.
pub fn qat_example_loss_unified(
    logits: &Tensor,
    ex: &LoadedTeacherExample,
    ce_weight: f64,
    kl_beta: f64,
    kl_temp: f64,
    rlvr_cfg: RlvrLossConfig,
    unified: &UnifiedObjectiveConfig,
) -> hanzo_ml::Result<(Tensor, f64, f64, f64, f64)> {
    let dev = logits.device();
    let m = ex.target_positions.len();
    if m == 0 {
        hanzo_ml::bail!("LoadedTeacherExample has zero learned tokens");
    }
    let row_weight = checked_row_weight(ex, kl_beta, unified)?;

    let pos_t = Tensor::new(ex.target_positions.as_slice(), dev)?;
    let picked = logits
        .squeeze(0)?
        .to_dtype(DType::F32)?
        .index_select(&pos_t, 0)?; // [M, vocab]

    if let Some(ref rlvr) = ex.rlvr {
        let (loss, ppo, k3, cf, ent) = grpo_rlvr_token_loss_with_entropy(
            &picked,
            &ex.target_ids,
            rlvr.advantage as f64,
            rlvr.old_logprobs.as_deref(),
            rlvr.ref_logprobs.as_deref(),
            rlvr_cfg.clip_eps,
            rlvr_cfg.kl_beta,
        )?;
        let eff_rlvr_w = (unified.rlvr_weight * row_weight).max(0.0);
        let scaled = if (eff_rlvr_w - 1.0).abs() > 1e-12 {
            (loss * eff_rlvr_w)?
        } else {
            loss
        };
        return Ok((scaled, ppo, k3, cf, ent));
    }

    let mut total: Option<Tensor> = None;
    let mut ce_val = 0.0f64;
    let mut kl_val = 0.0f64;

    let eff_ce_weight = effective_ce_weight(ce_weight, ex.meta.kl_lock) * row_weight;
    if eff_ce_weight > 0.0 {
        let want_t = Tensor::new(ex.target_ids.as_slice(), dev)?;
        let ce = hanzo_nn::loss::cross_entropy(&picked, &want_t)?;
        ce_val = ce.to_scalar::<f32>()? as f64;
        let scaled = (ce * eff_ce_weight)?;
        total = Some(scaled);
    }

    let eff_kl_beta = effective_kl_weight(
        kl_beta,
        unified.sft_kl_beta,
        unified.retention_weight,
        ex.meta.use_kl,
        ex.meta.kl_lock,
    ) * row_weight;
    if eff_kl_beta > 0.0 && !ex.topk_ids.is_empty() {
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
        let kl_scaled = (kl * eff_kl_beta)?;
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

    Ok((loss, ce_val, kl_val, 0.0, 0.0))
}

/// Micro-chunked head (`head.norm` + `head.mix` + `lm_head`) + CE/KL (or GRPO-RLVR) loss + exact
/// cotangent (`dL/d(x_last)`) over learned positions in chunks of at most `chunk_tokens` tokens.
pub fn qat_chunked_head_loss_and_cotangent(
    model: &ModelWeights,
    x_last: &Tensor,
    ex: &LoadedTeacherExample,
    ce_weight: f64,
    kl_beta: f64,
    kl_temp: f64,
    chunk_tokens: usize,
) -> hanzo_ml::Result<(Tensor, Tensor, f64, f64)> {
    let (loss, cot, primary, kl, _clip) = qat_chunked_head_loss_and_cotangent_with_rlvr(
        model,
        x_last,
        ex,
        ce_weight,
        kl_beta,
        kl_temp,
        chunk_tokens,
        RlvrLossConfig::default(),
    )?;
    Ok((loss, cot, primary, kl))
}

/// Micro-chunked head + loss + exact cotangent supporting both QAT (`CE + KL`) and full-model
/// GRPO-RLVR (`PPO-clip + Schulman K3 KL`).
#[allow(clippy::too_many_arguments)]
pub fn qat_chunked_head_loss_and_cotangent_with_rlvr(
    model: &ModelWeights,
    x_last: &Tensor,
    ex: &LoadedTeacherExample,
    ce_weight: f64,
    kl_beta: f64,
    kl_temp: f64,
    chunk_tokens: usize,
    rlvr_cfg: RlvrLossConfig,
) -> hanzo_ml::Result<(Tensor, Tensor, f64, f64, f64)> {
    let (loss, cot, primary, kl, cf, _ent) = qat_chunked_head_loss_and_cotangent_unified(
        model,
        x_last,
        ex,
        ce_weight,
        kl_beta,
        kl_temp,
        chunk_tokens,
        rlvr_cfg,
        &UnifiedObjectiveConfig::default(),
    )?;
    Ok((loss, cot, primary, kl, cf))
}

/// Unified micro-chunked head + loss + cotangent supporting selective KL, retention weighting,
/// outcome RLVR weighting, per-row sample weights, and exact token entropy telemetry.
#[allow(clippy::too_many_arguments)]
pub fn qat_chunked_head_loss_and_cotangent_unified(
    model: &ModelWeights,
    x_last: &Tensor,
    ex: &LoadedTeacherExample,
    ce_weight: f64,
    kl_beta: f64,
    kl_temp: f64,
    chunk_tokens: usize,
    rlvr_cfg: RlvrLossConfig,
    unified: &UnifiedObjectiveConfig,
) -> hanzo_ml::Result<(Tensor, Tensor, f64, f64, f64, f64)> {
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
    let row_weight = checked_row_weight(ex, kl_beta, unified)?;

    let eff_ce_weight = effective_ce_weight(ce_weight, ex.meta.kl_lock) * row_weight;
    let eff_kl_beta = effective_kl_weight(
        kl_beta,
        unified.sft_kl_beta,
        unified.retention_weight,
        ex.meta.use_kl,
        ex.meta.kl_lock,
    ) * row_weight;
    let use_kl = eff_kl_beta > 0.0 && !ex.topk_ids.is_empty();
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
    let mut clip_val = 0.0f64;
    let mut entropy_val = 0.0f64;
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

        let chunk_loss = if let Some(ref rlvr) = ex.rlvr {
            let old_slice = rlvr.old_logprobs.as_deref().map(|s| &s[start..end]);
            let ref_slice = rlvr.ref_logprobs.as_deref().map(|s| &s[start..end]);
            let (loss, ppo_v, k3_v, cf, ent) = grpo_rlvr_token_loss_with_entropy(
                &picked,
                &ex.target_ids[start..end],
                rlvr.advantage as f64,
                old_slice,
                ref_slice,
                rlvr_cfg.clip_eps,
                rlvr_cfg.kl_beta,
            )?;
            ce_val += weight * ppo_v;
            kl_val += weight * k3_v;
            clip_val += weight * cf;
            entropy_val += weight * ent;
            let eff_rlvr_w = (unified.rlvr_weight * row_weight).max(0.0);
            if (eff_rlvr_w - 1.0).abs() > 1e-12 {
                (loss * eff_rlvr_w)?
            } else {
                loss
            }
        } else {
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
                let kl_scaled = (kl * eff_kl_beta)?;
                chunk_total = Some(match chunk_total {
                    Some(acc) => (acc + kl_scaled)?,
                    None => kl_scaled,
                });
            }

            chunk_total.expect("at least CE or KL loss must be active")
        };

        let weighted_loss = (chunk_loss * weight)?;
        total_val += weighted_loss.to_scalar::<f32>()? as f64;

        let grads = weighted_loss.backward()?;
        if let Some(gx_raw) = grads.get(x_chunk_var.as_tensor()) {
            let gx = gx_raw
                .squeeze(0)?
                .to_dtype(DType::F32)?
                .contiguous()?;
            cotangent_flat = cotangent_flat.index_add(&pos_t, &gx, 0)?;
        } else if ex.rlvr.is_none() {
            hanzo_ml::bail!("chunked head has no gradient to the last layer hidden chunk");
        }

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
    Ok((loss_t, cotangent, ce_val, kl_val, clip_val, entropy_val))
}

/// Apply exact zero-materialization Frobenius trust-region projection to every adapted module:
/// - Dense modules: if `||scale * B @ A||_F > max_rel_frob * ||W_base||_F`, rescales `B` in-place.
/// - Routed MoE modules (`[E, r, in]`, `[E, out, r]`): for each expert `e`, if
///   `||scale * B_e @ A_e||_F > routed_max_rel_frob * ||W_base_e||_F`, rescales `B_e` in-place
///   via a single batched `[E, r, r]` trace computation (zero `[E, out, in]` materialization!).
/// Returns `(dense_clamps, routed_expert_clamps)`.
pub fn clamp_adapter_trust_region(
    adapter: &Adapter,
    base_norms: &BTreeMap<String, f64>,
    routed_base_norms: &BTreeMap<String, Vec<f64>>,
    max_rel_frob: f64,
    routed_max_rel_frob: f64,
) -> Result<(usize, usize)> {
    if max_rel_frob <= 0.0 && routed_max_rel_frob <= 0.0 {
        return Ok((0, 0));
    }
    let mut dense_clamped = 0usize;
    let mut routed_clamped = 0usize;
    for (key, f) in &adapter.modules {
        let scale = adapter.module_scale(f);
        if let Some(num_experts) = f.experts() {
            if routed_max_rel_frob <= 0.0 {
                continue;
            }
            let expert_norms = require_routed_norms(routed_base_norms, key, num_experts)?;
            let a = f.a.as_tensor();
            let b = f.b.as_tensor();
            // Batched per-expert exact ||scale * B_e A_e||_F^2 = scale^2 * tr((B_e^T B_e)(A_e A_e^T))
            let btb = b.transpose(1, 2)?.matmul(b)?; // [E, r, r]
            let aat = a.matmul(&a.transpose(1, 2)?)?; // [E, r, r]
            let tr_vec = (btb * aat)?
                .sum(2)?
                .sum(1)?
                .to_device(&Device::Cpu)?
                .to_vec1::<f32>()?;

            let mut ratios = vec![1.0f32; num_experts];
            let mut any_clamped = false;
            for e in 0..num_experts {
                let base_frob = expert_norms[e];
                let delta_frob = scale * (tr_vec[e].max(0.0) as f64).sqrt();
                let cap = routed_max_rel_frob * base_frob;
                if delta_frob > cap && delta_frob.is_finite() {
                    ratios[e] = (cap / delta_frob) as f32;
                    any_clamped = true;
                    routed_clamped += 1;
                }
            }
            if any_clamped {
                let ratio_t = Tensor::from_vec(ratios, (num_experts, 1, 1), b.device())?
                    .to_dtype(b.dtype())?;
                let b_new = b.broadcast_mul(&ratio_t)?;
                f.b.set(&b_new)?;
            }
            continue;
        }

        if max_rel_frob <= 0.0 {
            continue;
        }
        let base_frob = require_dense_norm(base_norms, key, "Frobenius")?;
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
            dense_clamped += 1;
        }
    }
    Ok((dense_clamped, routed_clamped))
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
        if item.weight.is_some_and(|w| !w.is_finite() || w <= 0.0) {
            bail!("invalid sample weight on capture line {}", idx + 1);
        }
        if item.kl_lock && (!item.use_kl || item.reward.is_some() || item.advantage.is_some()) {
            bail!("KL anchor on capture line {} requires use_kl and no RLVR target", idx + 1);
        }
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

/// Pooling mode for `--export-final-hidden` (`hidden_states.safetensors` + `labels.jsonl`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinalHiddenPool {
    Mean,
    Last,
    Tokens(usize),
}

impl FinalHiddenPool {
    pub fn parse(raw: &str) -> Result<Self> {
        let s = raw.trim().to_ascii_lowercase();
        if s == "mean" {
            return Ok(Self::Mean);
        }
        if s == "last" {
            return Ok(Self::Last);
        }
        if let Some(rest) = s.strip_prefix("tokens:") {
            let k: usize = rest
                .parse()
                .map_err(|_| anyhow::anyhow!("invalid --final-hidden-pool '{raw}': expected tokens:<K> with K >= 1"))?;
            if k == 0 {
                bail!("invalid --final-hidden-pool '{raw}': K must be >= 1");
            }
            return Ok(Self::Tokens(k));
        }
        bail!("invalid --final-hidden-pool '{raw}' (expected mean|last|tokens:<K>)")
    }

    pub fn as_str(&self) -> String {
        match self {
            Self::Mean => "mean".to_string(),
            Self::Last => "last".to_string(),
            Self::Tokens(k) => format!("tokens:{k}"),
        }
    }
}

/// Resolve and validate `(lang, weight)` for a `PromptItem` when `--export-final-hidden` is active.
fn resolve_hidden_label(item: &PromptItem, idx: usize) -> Result<(String, f64)> {
    let lang = item
        .lang
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            item.category
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
        })
        .ok_or_else(|| {
            anyhow::anyhow!(
                "FAIL-CLOSED: --export-final-hidden requires a non-empty `lang` (or `category`) on prompt index {idx} (id={:?})",
                item.id
            )
        })?
        .to_string();
    let weight = item.weight.unwrap_or(1.0);
    if !weight.is_finite() || weight <= 0.0 {
        bail!(
            "FAIL-CLOSED: invalid sample weight {weight} on prompt index {idx} (id={:?})",
            item.id
        );
    }
    Ok((lang, weight))
}

/// Accumulates post-norm pre-`lm_head` hidden vectors as compact BF16 CPU row chunks `[m, D]`
/// and exact 1:1 `labels.jsonl` lines for `hanzo-evo lm-head-multilingual --mode hidden-ridge`.
struct FinalHiddenExporter {
    out_dir: PathBuf,
    pool: FinalHiddenPool,
    row_chunks: Vec<Tensor>,
    label_lines: Vec<String>,
    total_rows: usize,
    hidden_dim: Option<usize>,
    langs: BTreeSet<String>,
}

impl FinalHiddenExporter {
    fn new(out_dir: PathBuf, pool: FinalHiddenPool) -> Self {
        Self {
            out_dir,
            pool,
            row_chunks: Vec::new(),
            label_lines: Vec::new(),
            total_rows: 0,
            hidden_dim: None,
            langs: BTreeSet::new(),
        }
    }

    fn select_positions(seq_len: usize, target_positions: &[u32], pool: FinalHiddenPool) -> Vec<usize> {
        let base: Vec<usize> = if !target_positions.is_empty() {
            target_positions
                .iter()
                .map(|&p| (p as usize).min(seq_len.saturating_sub(1)))
                .collect()
        } else {
            (0..seq_len).collect()
        };
        match pool {
            FinalHiddenPool::Mean => base,
            FinalHiddenPool::Last => vec![*base.last().unwrap()],
            FinalHiddenPool::Tokens(k) => {
                if base.len() <= k {
                    base
                } else if k == 1 {
                    vec![*base.last().unwrap()]
                } else {
                    let max_i = base.len() - 1;
                    let mut chosen = Vec::with_capacity(k);
                    for j in 0..k {
                        let pos = (j * max_i) / (k - 1);
                        chosen.push(base[pos]);
                    }
                    chosen
                }
            }
        }
    }

    fn push_example(
        &mut self,
        h_final: &Tensor,
        target_positions: &[u32],
        lang: &str,
        weight: f64,
    ) -> Result<()> {
        let h_cpu = h_final
            .squeeze(0)?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .contiguous()?;
        let (seq_len, hidden_dim) = h_cpu.dims2()?;
        if seq_len == 0 || hidden_dim == 0 {
            bail!("FAIL-CLOSED: empty final hidden state tensor [{seq_len}, {hidden_dim}]");
        }
        if let Some(prev_d) = self.hidden_dim {
            if prev_d != hidden_dim {
                bail!("FAIL-CLOSED: hidden_dim mismatch ({hidden_dim} != {prev_d})");
            }
        } else {
            self.hidden_dim = Some(hidden_dim);
        }

        let flat = h_cpu.flatten_all()?.to_vec1::<f32>()?;
        let positions = Self::select_positions(seq_len, target_positions, self.pool);
        if positions.is_empty() {
            bail!("FAIL-CLOSED: zero selected positions for final hidden export");
        }

        let (out_f32, emitted_rows, row_weight) = match self.pool {
            FinalHiddenPool::Mean => {
                let mut acc = vec![0.0f64; hidden_dim];
                for &pos in &positions {
                    let row = &flat[pos * hidden_dim..(pos + 1) * hidden_dim];
                    for (j, &v) in row.iter().enumerate() {
                        if !v.is_finite() {
                            bail!("FAIL-CLOSED: non-finite final hidden value at pos={pos} dim={j}");
                        }
                        acc[j] += v as f64;
                    }
                }
                let inv = 1.0 / (positions.len() as f64);
                let mean: Vec<f32> = acc.into_iter().map(|s| (s * inv) as f32).collect();
                (mean, 1usize, weight)
            }
            FinalHiddenPool::Last | FinalHiddenPool::Tokens(_) => {
                let m = positions.len();
                let mut rows = Vec::with_capacity(m * hidden_dim);
                for &pos in &positions {
                    let row = &flat[pos * hidden_dim..(pos + 1) * hidden_dim];
                    for (j, &v) in row.iter().enumerate() {
                        if !v.is_finite() {
                            bail!("FAIL-CLOSED: non-finite final hidden value at pos={pos} dim={j}");
                        }
                        rows.push(v);
                    }
                }
                (rows, m, weight / (m as f64))
            }
        };

        let chunk_bf16 = Tensor::from_vec(out_f32, (emitted_rows, hidden_dim), &Device::Cpu)?
            .to_dtype(DType::BF16)?;
        self.row_chunks.push(chunk_bf16);
        let label_line = serde_json::to_string(&json!({
            "lang": lang,
            "weight": row_weight,
        }))?;
        for _ in 0..emitted_rows {
            self.label_lines.push(label_line.clone());
        }
        self.total_rows += emitted_rows;
        self.langs.insert(lang.to_string());
        Ok(())
    }

    fn finish(self) -> Result<(usize, usize, usize)> {
        if self.total_rows == 0 || self.row_chunks.is_empty() {
            bail!("FAIL-CLOSED: --export-final-hidden accumulated 0 rows");
        }
        let hidden_dim = self
            .hidden_dim
            .ok_or_else(|| anyhow::anyhow!("FAIL-CLOSED: missing hidden_dim"))?;

        // Validate privacy BEFORE creating or writing any file on disk.
        let labels_text = self.label_lines.join("\n") + "\n";
        validate_privacy_text(&labels_text)?;

        fs::create_dir_all(&self.out_dir)?;

        let stacked = if self.row_chunks.len() == 1 {
            self.row_chunks[0].clone()
        } else {
            Tensor::cat(&self.row_chunks, 0)?
        };
        let mut map: HashMap<String, Tensor> = HashMap::with_capacity(1);
        map.insert("hidden_states".to_string(), stacked.contiguous()?);

        // Stage BOTH `.tmp` files first with RAII cleanup on any error before renaming either.
        let st_path = self.out_dir.join("hidden_states.safetensors");
        let st_tmp = self.out_dir.join("hidden_states.safetensors.tmp");
        let labels_path = self.out_dir.join("labels.jsonl");
        let labels_tmp = self.out_dir.join("labels.jsonl.tmp");
        let mut tmp_guard = TempFileGuard::new();
        tmp_guard.track(st_tmp.clone());
        tmp_guard.track(labels_tmp.clone());

        hanzo_ml::safetensors::save(&map, &st_tmp)?;
        fs::write(&labels_tmp, &labels_text)?;

        fs::rename(&st_tmp, &st_path)?;
        fs::rename(&labels_tmp, &labels_path)?;

        Ok((self.total_rows, hidden_dim, self.langs.len()))
    }
}

/// Validate fail-closed preconditions for 2-stage `--stream-capture`:
/// requires `--cache-hidden-layer <L>` (unless `--hidden-only` is set), rejects `--force-generate`,
/// and requires every prompt item to already supply a non-empty `completion` (unless `--hidden-only`).
pub fn validate_stream_capture_args(
    args: &CaptureTeacherArgs,
    items: &[PromptItem],
) -> Result<usize> {
    if args.hidden_only && args.export_final_hidden.is_none() {
        bail!("FAIL-CLOSED: --hidden-only requires --export-final-hidden <DIR>");
    }
    if args.export_final_hidden.is_some() {
        let _ = FinalHiddenPool::parse(&args.final_hidden_pool)?;
        for (idx, item) in items.iter().enumerate() {
            let _ = resolve_hidden_label(item, idx)?;
        }
    }
    if args.force_generate {
        bail!(
            "FAIL-CLOSED: --stream-capture cannot be combined with --force-generate (Pass 1 does not load layers > L or lm_head)"
        );
    }
    if !args.hidden_only {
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
    }
    match args.cache_hidden_layer {
        Some(cache_l) => Ok(cache_l),
        None if args.hidden_only => Ok(usize::MAX), // sentinel: auto-selected after reading model meta
        None => bail!("FAIL-CLOSED: --stream-capture requires --cache-hidden-layer <L>"),
    }
}

/// Exact fail-closed cache key for `capture-teacher --reuse-cache`.
/// Every field is computed with zero weight loading (`< ~2 ms`) so a cache hit skips model load
/// completely while ANY change to model weights/config, PLE GGUF, tokenizer, dtype, corpus,
/// top-K, sequence length, generation mode, or cached hidden layer strictly invalidates the cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TeacherCacheReuseKey {
    pub corpus_sha256: String,
    pub teacher_fingerprint: String,
    pub tokenizer_fingerprint: String,
    pub dtype: String,
    pub top_k: usize,
    pub max_seq_len: usize,
    pub strict_length: bool,
    pub force_generate: bool,
    pub max_tokens: usize,
    pub temperature_bits: u64,
    pub cache_hidden_layer: Option<usize>,
}

fn read_prefix_bytes(path: &Path, max_bytes: usize) -> Result<(u64, Vec<u8>)> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let len = file.metadata()?.len();
    let to_read = (len as usize).min(max_bytes);
    let mut buf = vec![0u8; to_read];
    file.read_exact(&mut buf)?;
    Ok((len, buf))
}

/// Fast zero-weight-load fingerprint for a Zen 7 teacher checkpoint + optional PLE GGUF + dtype.
/// Hashes `config.json`, `model.safetensors.index.json` (if present), sorted shard filenames +
/// byte lengths + leading 64 KiB headers (or GGUF header prefix), optional `ple_gguf` metadata,
/// and canonical resolved `dtype`.
pub fn compute_teacher_fingerprint(
    model_path: &Path,
    ple_gguf: Option<&Path>,
    dtype: DType,
) -> Result<String> {
    const HEADER_PREFIX_BYTES: usize = 64 * 1024;
    let mut acc = Vec::with_capacity(128 * 1024);
    let push_field = |buf: &mut Vec<u8>, tag: &[u8], payload: &[u8]| {
        buf.extend_from_slice(tag);
        buf.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        buf.extend_from_slice(payload);
    };
    push_field(&mut acc, b"dtype:", format!("{dtype:?}").as_bytes());

    if model_path.is_dir() {
        push_field(&mut acc, b"kind:", b"dir");
        let cfg_path = model_path.join("config.json");
        let cfg_bytes = fs::read(&cfg_path)
            .with_context(|| format!("fingerprint teacher config {}", cfg_path.display()))?;
        push_field(&mut acc, b"config.json:", &cfg_bytes);

        let idx_path = model_path.join("model.safetensors.index.json");
        if idx_path.is_file() {
            let idx_bytes = fs::read(&idx_path)
                .with_context(|| format!("fingerprint teacher index {}", idx_path.display()))?;
            push_field(&mut acc, b"index.json:", &idx_bytes);
        }

        let mut shards: Vec<(String, PathBuf)> = Vec::new();
        for entry in fs::read_dir(model_path)
            .with_context(|| format!("list teacher dir {}", model_path.display()))?
        {
            let entry = entry?;
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if name.ends_with(".safetensors") || name.ends_with(".gguf") {
                shards.push((name.to_string(), path));
            }
        }
        shards.sort_by(|a, b| a.0.cmp(&b.0));
        if shards.is_empty() {
            bail!(
                "fingerprint teacher {}: no .safetensors or .gguf weight files found",
                model_path.display()
            );
        }
        for (name, path) in shards {
            let (len, head) = read_prefix_bytes(&path, HEADER_PREFIX_BYTES)?;
            push_field(&mut acc, b"shard_name:", name.as_bytes());
            push_field(&mut acc, b"shard_len:", &len.to_le_bytes());
            push_field(&mut acc, b"shard_head:", &head);
        }
    } else if model_path.is_file() {
        push_field(&mut acc, b"kind:", b"file");
        let (len, head) = read_prefix_bytes(model_path, HEADER_PREFIX_BYTES)?;
        if let Some(name) = model_path.file_name().and_then(|s| s.to_str()) {
            push_field(&mut acc, b"file_name:", name.as_bytes());
        }
        push_field(&mut acc, b"file_len:", &len.to_le_bytes());
        push_field(&mut acc, b"file_head:", &head);
    } else {
        bail!(
            "fingerprint teacher: path does not exist: {}",
            model_path.display()
        );
    }

    if let Some(ple) = ple_gguf {
        let (len, head) = read_prefix_bytes(ple, HEADER_PREFIX_BYTES)?;
        if let Some(name) = ple.file_name().and_then(|s| s.to_str()) {
            push_field(&mut acc, b"ple_name:", name.as_bytes());
        }
        push_field(&mut acc, b"ple_len:", &len.to_le_bytes());
        push_field(&mut acc, b"ple_head:", &head);
    } else {
        push_field(&mut acc, b"ple:", b"none");
    }

    Ok(sha256_bytes(&acc))
}

/// Fast zero-weight-load SHA-256 fingerprint for the tokenizer resolved by [`load_tokenizer`].
pub fn compute_tokenizer_fingerprint(model_path: &Path, explicit: Option<&Path>) -> Result<String> {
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
    sha256_file_streaming(&tok_path)
        .with_context(|| format!("fingerprint tokenizer {}", tok_path.display()))
}

impl TeacherCacheReuseKey {
    pub fn compute(args: &CaptureTeacherArgs, dtype: DType) -> Result<Self> {
        Ok(Self {
            corpus_sha256: sha256_file_streaming(&args.prompts)?,
            teacher_fingerprint: compute_teacher_fingerprint(
                &args.model,
                args.ple_gguf.as_deref(),
                dtype,
            )?,
            tokenizer_fingerprint: compute_tokenizer_fingerprint(
                &args.model,
                args.tokenizer.as_deref(),
            )?,
            dtype: format!("{dtype:?}"),
            top_k: args.top_k,
            max_seq_len: args.max_seq_len,
            strict_length: args.strict_length,
            force_generate: args.force_generate,
            max_tokens: args.max_tokens,
            temperature_bits: args.temperature.to_bits(),
            cache_hidden_layer: args.cache_hidden_layer,
        })
    }
}

// Check lengths before slicing IDs, loading large tensors or accepting a cache hit.
// A legacy cache can have more prompt tokens than its declared length.
fn validate_cache_lengths(manifest: &TeacherCacheManifest) -> Result<()> {
    let mut learned = 0usize;
    for row in &manifest.examples {
        if row.prompt_len == 0
            || row.learned_len == 0
            || row.prompt_len.checked_add(row.learned_len) != Some(row.ids.len())
            || manifest.max_seq_len.is_some_and(|max| row.ids.len() > max)
        {
            bail!(
                "invalid teacher cache lengths for '{}': prompt={}, learned={}, ids={}, max={:?}",
                row.id, row.prompt_len, row.learned_len, row.ids.len(), manifest.max_seq_len
            );
        }
        learned += row.learned_len;
    }
    if manifest.examples.is_empty()
        || manifest.num_examples != manifest.examples.len()
        || manifest.total_learned_tokens != learned
    {
        bail!("teacher cache row or learned token count disagrees with manifest");
    }
    Ok(())
}

/// Verify whether an existing teacher cache in `out_dir` is strictly reusable for `expected`.
///
/// Fails closed (`Ok(None)`) if ANY manifest field is missing or differs (`corpus_sha256`,
/// `teacher_fingerprint`, `tokenizer_fingerprint`, `dtype`, `top_k`, `max_seq_len`,
/// `force_generate`, `max_tokens`, `temperature_bits`, `cached_hidden_layer`), OR if
/// `teacher_logits.safetensors` (or `teacher_hidden.safetensors` when hidden caching is enabled)
/// fails safetensors header parsing / tensor-key verification.
pub fn check_reusable_teacher_cache(
    out_dir: &Path,
    expected: &TeacherCacheReuseKey,
) -> Result<Option<TeacherCacheManifest>> {
    let manifest_path = out_dir.join("manifest.json");
    if !manifest_path.is_file() {
        return Ok(None);
    }
    let logits_path = out_dir.join("teacher_logits.safetensors");
    if !logits_path.is_file() {
        return Ok(None);
    }
    let raw = match fs::read_to_string(&manifest_path) {
        Ok(s) => s,
        Err(_) => return Ok(None),
    };
    let manifest: TeacherCacheManifest = match serde_json::from_str(&raw) {
        Ok(m) => m,
        Err(_) => return Ok(None),
    };
    if manifest.schema_version != TEACHER_CACHE_SCHEMA || validate_cache_lengths(&manifest).is_err() {
        return Ok(None);
    }
    if manifest.corpus_sha256.as_deref() != Some(expected.corpus_sha256.as_str())
        || manifest.teacher_fingerprint.as_deref() != Some(expected.teacher_fingerprint.as_str())
        || manifest.tokenizer_fingerprint.as_deref()
            != Some(expected.tokenizer_fingerprint.as_str())
        || manifest.dtype.as_deref() != Some(expected.dtype.as_str())
        || manifest.top_k != expected.top_k
        || manifest.max_seq_len != Some(expected.max_seq_len)
        || manifest.strict_length != expected.strict_length
        || manifest.force_generate != Some(expected.force_generate)
        || manifest.max_tokens != Some(expected.max_tokens)
        || manifest.temperature_bits != Some(expected.temperature_bits)
        || manifest.cached_hidden_layer != expected.cache_hidden_layer
    {
        return Ok(None);
    }

    // Fail-closed safetensors header verification on teacher_logits.safetensors.
    let logits_mmap = match unsafe { hanzo_ml::safetensors::MmapedSafetensors::new(&logits_path) } {
        Ok(m) => m,
        Err(_) => return Ok(None),
    };
    for ex in &manifest.examples {
        if logits_mmap.get(&ex.topk_ids_key).is_err()
            || logits_mmap.get(&ex.topk_log_probs_key).is_err()
        {
            return Ok(None);
        }
    }

    if expected.cache_hidden_layer.is_some() {
        let hidden_name = manifest
            .hidden_file
            .as_deref()
            .unwrap_or(TEACHER_HIDDEN_FILE);
        let hidden_path = out_dir.join(hidden_name);
        if !hidden_path.is_file() {
            return Ok(None);
        }
        let hidden_mmap =
            match unsafe { hanzo_ml::safetensors::MmapedSafetensors::new(&hidden_path) } {
                Ok(m) => m,
                Err(_) => return Ok(None),
            };
        for ex in &manifest.examples {
            let h_key = ex
                .hidden_key
                .as_deref()
                .unwrap_or("");
            if h_key.is_empty() || hidden_mmap.get(h_key).is_err() {
                return Ok(None);
            }
        }
    }
    Ok(Some(manifest))
}

fn extract_topk_from_cpu_log_probs(
    flat_lp: &[f32],
    m_rows: usize,
    vocab: usize,
    top_k: usize,
) -> Result<(Tensor, Tensor, usize)> {
    let k = top_k.min(vocab).max(1);
    let per_row: Vec<(Vec<u32>, Vec<f32>)> = if m_rows >= 4 && vocab >= 4096 {
        (0..m_rows)
            .into_par_iter()
            .map(|row| {
                let slice = &flat_lp[row * vocab..(row + 1) * vocab];
                extract_top_k_from_log_probs(slice, k)
            })
            .collect()
    } else {
        (0..m_rows)
            .map(|row| {
                let slice = &flat_lp[row * vocab..(row + 1) * vocab];
                extract_top_k_from_log_probs(slice, k)
            })
            .collect()
    };

    let mut all_top_ids = Vec::with_capacity(m_rows * k);
    let mut all_top_lps = Vec::with_capacity(m_rows * k);
    for (t_ids, t_lps) in per_row {
        all_top_ids.extend_from_slice(&t_ids);
        all_top_lps.extend_from_slice(&t_lps);
    }

    Ok((
        Tensor::from_vec(all_top_ids, (m_rows, k), &Device::Cpu)?,
        Tensor::from_vec(all_top_lps, (m_rows, k), &Device::Cpu)?,
        k,
    ))
}

fn extract_target_log_probs_from_cpu_lp(
    flat_lp: &[f32],
    target_ids: &[u32],
    vocab: usize,
) -> Vec<f32> {
    target_ids
        .iter()
        .enumerate()
        .map(|(m, &tid)| {
            let off = m * vocab + (tid as usize);
            flat_lp.get(off).copied().unwrap_or(0.0)
        })
        .collect()
}

#[cfg(test)]
fn extract_topk_tensors_for_logits(
    logits: &Tensor,
    target_positions: &[u32],
    top_k: usize,
    device: &Device,
) -> Result<(Tensor, Tensor, usize)> {
    let (ids, lps, k, _) =
        extract_topk_and_ref_lps_for_logits(logits, target_positions, None, top_k, device)?;
    Ok((ids, lps, k))
}

fn extract_topk_and_ref_lps_for_logits(
    logits: &Tensor,
    target_positions: &[u32],
    target_ids_for_ref: Option<&[u32]>,
    top_k: usize,
    device: &Device,
) -> Result<(Tensor, Tensor, usize, Option<Vec<f32>>)> {
    let pos_t = Tensor::new(target_positions, device)?;
    let picked = logits
        .squeeze(0)?
        .to_dtype(DType::F32)?
        .index_select(&pos_t, 0)?;
    let log_probs = hanzo_nn::ops::log_softmax(&picked, D::Minus1)?.to_device(&Device::Cpu)?;
    let (m_rows, vocab) = log_probs.dims2()?;
    let flat_lp = log_probs.flatten_all()?.to_vec1::<f32>()?;
    let ref_lps = target_ids_for_ref
        .map(|tids| extract_target_log_probs_from_cpu_lp(&flat_lp, tids, vocab));
    let (ids, lps, k) = extract_topk_from_cpu_log_probs(&flat_lp, m_rows, vocab, top_k)?;
    Ok((ids, lps, k, ref_lps))
}

type AsyncTopKCollectorResult = (
    HashMap<String, Tensor>,
    Vec<CachedExampleMeta>,
    usize,
    BTreeMap<usize, CachedRlvrMeta>,
    BTreeMap<usize, f64>,
);

/// Double-buffered background top-K extractor off the CUDA critical path: the GPU thread computes
/// `logits -> log_softmax -> CPU f32 vec` and pushes to a bounded channel (`cap = 2`), while a
/// dedicated background thread runs parallel `rayon` top-K selection and builds output tensors.
struct AsyncTopKCollector {
    tx: Option<std::sync::mpsc::SyncSender<AsyncTopKJob>>,
    handle: Option<std::thread::JoinHandle<Result<AsyncTopKCollectorResult>>>,
}

struct AsyncTopKJob {
    prep: PreparedStreamExample,
    flat_lp: Vec<f32>,
    m_rows: usize,
    vocab: usize,
    top_k: usize,
}

impl AsyncTopKCollector {
    fn spawn(expected_len: usize) -> Result<Self> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<AsyncTopKJob>(2);
        let handle = std::thread::Builder::new()
            .name("zen7-qat-topk-writer".into())
            .spawn(move || {
                let mut logits_tensors: HashMap<String, Tensor> =
                    HashMap::with_capacity(expected_len * 2);
                let mut cached_meta: Vec<CachedExampleMeta> = Vec::with_capacity(expected_len);
                let mut rlvr_rows: BTreeMap<usize, CachedRlvrMeta> = BTreeMap::new();
                let mut sample_weights: BTreeMap<usize, f64> = BTreeMap::new();
                let mut total_learned = 0usize;
                for job in rx {
                    let (top_ids_t, top_lps_t, k) = extract_topk_from_cpu_log_probs(
                        &job.flat_lp,
                        job.m_rows,
                        job.vocab,
                        job.top_k,
                    )?;
                    let ids_key = format!("ex_{}.topk_ids", job.prep.index);
                    let lps_key = format!("ex_{}.topk_log_probs", job.prep.index);
                    logits_tensors.insert(ids_key.clone(), top_ids_t);
                    logits_tensors.insert(lps_key.clone(), top_lps_t);
                    total_learned += job.prep.learned_len;
                    if (job.prep.weight - 1.0).abs() > 1e-9 {
                        sample_weights.insert(job.prep.index, job.prep.weight);
                    }
                    if let Some(mut rlvr) = job.prep.rlvr_meta {
                        if rlvr.ref_logprobs.is_none() {
                            let tids = &job.prep.full_ids[job.prep.prompt_len..];
                            rlvr.ref_logprobs = Some(extract_target_log_probs_from_cpu_lp(
                                &job.flat_lp,
                                tids,
                                job.vocab,
                            ));
                        }
                        rlvr_rows.insert(job.prep.index, rlvr);
                    }
                    cached_meta.push(CachedExampleMeta {
                        index: job.prep.index,
                        id: job.prep.id,
                        category: job.prep.category,
                        prompt: job.prep.prompt,
                        completion: job.prep.completion,
                        ids: job.prep.full_ids,
                        prompt_len: job.prep.prompt_len,
                        learned_len: job.prep.learned_len,
                        top_k: k,
                        topk_ids_key: ids_key,
                        topk_log_probs_key: lps_key,
                        hidden_key: Some(job.prep.hidden_key),
                        use_kl: job.prep.use_kl,
                        kl_lock: job.prep.kl_lock,
                    });
                }
                Ok((logits_tensors, cached_meta, total_learned, rlvr_rows, sample_weights))
            })
            .context("spawn zen7-qat-topk-writer thread")?;
        Ok(Self {
            tx: Some(tx),
            handle: Some(handle),
        })
    }

    fn enqueue(
        &mut self,
        prep: PreparedStreamExample,
        logits: &Tensor,
        top_k: usize,
        device: &Device,
    ) -> Result<()> {
        let pos_t = Tensor::new(prep.target_positions.as_slice(), device)?;
        let picked = logits
            .squeeze(0)?
            .to_dtype(DType::F32)?
            .index_select(&pos_t, 0)?;
        let log_probs = hanzo_nn::ops::log_softmax(&picked, D::Minus1)?.to_device(&Device::Cpu)?;
        let (m_rows, vocab) = log_probs.dims2()?;
        let flat_lp = log_probs.flatten_all()?.to_vec1::<f32>()?;
        let job = AsyncTopKJob {
            prep,
            flat_lp,
            m_rows,
            vocab,
            top_k,
        };
        let send_res = {
            let tx = self
                .tx
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("zen7-qat-topk-writer channel already closed"))?;
            tx.send(job)
        };
        if send_res.is_err() {
            drop(self.tx.take());
            if let Some(h) = self.handle.take() {
                match h.join() {
                    Ok(Err(e)) => return Err(e),
                    Ok(Ok(_)) => bail!("zen7-qat-topk-writer closed unexpectedly"),
                    Err(_) => bail!("zen7-qat-topk-writer thread panicked"),
                }
            }
            bail!("zen7-qat-topk-writer channel closed");
        }
        Ok(())
    }

    fn finish(mut self) -> Result<AsyncTopKCollectorResult> {
        drop(self.tx.take());
        let handle = self
            .handle
            .take()
            .ok_or_else(|| anyhow::anyhow!("zen7-qat-topk-writer already finished"))?;
        match handle.join() {
            Ok(res) => res,
            Err(_) => bail!("zen7-qat-topk-writer thread panicked"),
        }
    }
}

impl Drop for AsyncTopKCollector {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Double-buffered background safetensors writer (`sync_channel(2)`) so GPU forward passes in
/// `--stream-capture` never stall waiting for CPU byte-packing and disk flushes.
/// Stages into `<path>.tmp`, atomically renames on `finish()`, and cleans up `.tmp` + joins
/// the background writer thread on `Drop`.
struct AsyncStreamingSafetensorsWriter {
    tx: Option<std::sync::mpsc::SyncSender<(String, Tensor)>>,
    handle: Option<std::thread::JoinHandle<Result<()>>>,
    final_path: PathBuf,
    tmp_path: PathBuf,
    committed: bool,
}

impl AsyncStreamingSafetensorsWriter {
    fn create(
        path: &Path,
        prepared: &[PreparedStreamExample],
        streams: usize,
        hidden: usize,
        dtype: DType,
    ) -> Result<Self> {
        let mut tmp_os = path.as_os_str().to_os_string();
        tmp_os.push(".tmp");
        let tmp_path = PathBuf::from(tmp_os);
        let writer = StreamingSafetensorsWriter::create(&tmp_path, prepared, streams, hidden, dtype)?;
        let (tx, rx) = std::sync::mpsc::sync_channel::<(String, Tensor)>(2);
        let handle = match std::thread::Builder::new()
            .name("zen7-qat-st-writer".into())
            .spawn(move || {
                let mut w = writer;
                for (name, tensor) in rx {
                    w.write_tensor(&name, &tensor)?;
                }
                w.finish()
            }) {
            Ok(h) => h,
            Err(e) => {
                let _ = fs::remove_file(&tmp_path);
                return Err(e).context("spawn zen7-qat-st-writer thread");
            }
        };
        Ok(Self {
            tx: Some(tx),
            handle: Some(handle),
            final_path: path.to_path_buf(),
            tmp_path,
            committed: false,
        })
    }

    fn write_tensor(&mut self, name: &str, t: &Tensor) -> Result<()> {
        // Copy device -> CPU on the producer thread while keeping disk packing & write_all on the
        // background thread so CUDA contexts stay strictly on the main thread.
        let t_cpu = t.to_device(&Device::Cpu)?.contiguous()?;
        let send_res = {
            let tx = self
                .tx
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("zen7-qat-st-writer channel already closed"))?;
            tx.send((name.to_string(), t_cpu))
        };
        if send_res.is_err() {
            drop(self.tx.take());
            if let Some(h) = self.handle.take() {
                match h.join() {
                    Ok(Err(e)) => return Err(e),
                    Ok(Ok(())) => bail!("zen7-qat-st-writer closed unexpectedly"),
                    Err(_) => bail!("zen7-qat-st-writer thread panicked"),
                }
            }
            bail!("zen7-qat-st-writer channel closed");
        }
        Ok(())
    }

    fn finish(mut self) -> Result<()> {
        drop(self.tx.take());
        let handle = self
            .handle
            .take()
            .ok_or_else(|| anyhow::anyhow!("zen7-qat-st-writer already finished"))?;
        match handle.join() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                let _ = fs::remove_file(&self.tmp_path);
                return Err(e);
            }
            Err(_) => {
                let _ = fs::remove_file(&self.tmp_path);
                bail!("zen7-qat-st-writer thread panicked");
            }
        }
        fs::rename(&self.tmp_path, &self.final_path).with_context(|| {
            format!(
                "atomic rename {} -> {}",
                self.tmp_path.display(),
                self.final_path.display()
            )
        })?;
        self.committed = true;
        Ok(())
    }
}

impl Drop for AsyncStreamingSafetensorsWriter {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        if !self.committed {
            let _ = fs::remove_file(&self.tmp_path);
        }
    }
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
    lang: String,
    weight: f64,
    rlvr_meta: Option<CachedRlvrMeta>,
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

// Shared by full, two-pass and chunked capture. A supervised prompt must leave
// room for at least one token, even when completion truncation is permitted.
fn enforce_capture_length(
    idx: usize,
    prompt: &mut Vec<u32>,
    completion: &mut Vec<u32>,
    max_seq_len: usize,
    strict_length: bool,
) -> Result<()> {
    if max_seq_len == 0 || prompt.is_empty() {
        bail!("capture index {idx}: non-empty prompt and positive --max-seq-len required");
    }
    let required = prompt.len() + completion.len();
    if required <= max_seq_len {
        return Ok(());
    }
    if strict_length || (!completion.is_empty() && prompt.len() >= max_seq_len) {
        bail!(
            "capture index {idx} requires --max-seq-len >= {required} (prompt={}, completion={}, limit={max_seq_len})",
            prompt.len(), completion.len()
        );
    }
    if completion.is_empty() {
        prompt.truncate(max_seq_len);
    } else {
        completion.truncate(max_seq_len - prompt.len());
    }
    Ok(())
}

fn prepare_stream_examples(
    items: &[PromptItem],
    tokenizer: &Tokenizer,
    stop_tok: u32,
    max_seq_len: usize,
    strict_length: bool,
    allow_prompt_only: bool,
    export_hidden: bool,
) -> Result<Vec<PreparedStreamExample>> {
    let mut prepared = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let prompt_str = format_zen7_chat_prompt(item.system.as_deref(), &item.prompt);
        let prompt_enc = tokenizer
            .encode(prompt_str.as_str(), true)
            .map_err(|e| anyhow::anyhow!("tokenize prompt {idx}: {e}"))?;
        let mut prompt_ids: Vec<u32> = prompt_enc.get_ids().to_vec();

        let (comp, mut completion_ids) = if let Some(raw_c) = item
            .completion
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            validate_privacy_text(raw_c)?;
            let comp_enc = tokenizer
                .encode(raw_c, true)
                .map_err(|e| anyhow::anyhow!("tokenize completion {idx}: {e}"))?;
            let mut ids: Vec<u32> = comp_enc.get_ids().to_vec();
            if ids.last().copied() != Some(stop_tok) {
                ids.push(stop_tok);
            }
            (raw_c.to_string(), ids)
        } else if allow_prompt_only {
            (String::new(), Vec::new())
        } else {
            bail!(
                "FAIL-CLOSED: missing completion at prompt index {idx} (id={:?})",
                item.id
            );
        };

        enforce_capture_length(idx, &mut prompt_ids, &mut completion_ids, max_seq_len, strict_length)?;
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
        let (lang, weight) = if export_hidden {
            resolve_hidden_label(item, idx)?
        } else {
            (
                item.lang
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(&cat)
                    .to_string(),
                item.weight.unwrap_or(1.0),
            )
        };

        let rlvr_meta = if item.advantage.is_some() || item.reward.is_some() {
            let mut old_lp = item.old_logprobs.clone();
            if let Some(ref mut v) = old_lp {
                v.truncate(learned_len);
            }
            let mut ref_lp = item.ref_logprobs.clone();
            if let Some(ref mut v) = ref_lp {
                v.truncate(learned_len);
            }
            Some(CachedRlvrMeta {
                advantage: item.advantage,
                reward: item.reward,
                group_id: item.group_id.clone(),
                old_logprobs: old_lp,
                ref_logprobs: ref_lp,
            })
        } else {
            None
        };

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
            lang,
            weight,
            rlvr_meta,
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
    cache_l_in: usize,
    chunk_layers: usize,
) -> Result<()> {
    let tokenizer = load_tokenizer(&args.model, args.tokenizer.as_deref())?;
    let im_end_id = tokenizer.token_to_id("<|im_end|>");
    let (total_layers, _num_experts, mut eos_ids, ple_layer_opt) =
        read_zen7_model_meta(&args.model, args.ple_gguf.as_deref())?;
    let cache_l = if cache_l_in == usize::MAX {
        chunk_layers
            .saturating_sub(1)
            .max(ple_layer_opt.unwrap_or(0))
            .min(total_layers.saturating_sub(2))
    } else {
        cache_l_in
    };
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
    let prepared = prepare_stream_examples(
        items,
        &tokenizer,
        stop_tok,
        args.max_seq_len,
        args.strict_length,
        args.hidden_only,
        args.export_final_hidden.is_some(),
    )?;
    let mut final_hidden_exporter = if let Some(ref export_dir) = args.export_final_hidden {
        let pool = FinalHiddenPool::parse(&args.final_hidden_pool)?;
        Some(FinalHiddenExporter::new(export_dir.clone(), pool))
    } else {
        None
    };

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
    let mut rlvr_rows: BTreeMap<usize, CachedRlvrMeta> = BTreeMap::new();
    let mut sample_weights: BTreeMap<usize, f64> = BTreeMap::new();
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
            let (out_h_path, out_is_temp) = if chunk.persists_hidden_cache && !args.hidden_only {
                (hidden_path.clone(), false)
            } else {
                let tmp = args
                    .out_dir
                    .join(format!(".stream_tmp_chunk_{chunk_idx}.safetensors"));
                temp_guard.track(tmp.clone());
                (tmp, true)
            };

            let mut st_writer: Option<AsyncStreamingSafetensorsWriter> = None;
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
                    st_writer = Some(AsyncStreamingSafetensorsWriter::create(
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
            let mut collector = if args.hidden_only {
                None
            } else {
                Some(AsyncTopKCollector::spawn(prepared.len())?)
            };
            for prep in &prepared {
                let item_t0 = Instant::now();
                let h_in = mmap.load(&prep.hidden_key, device)?;
                let prep_idx = prep.index;
                let prep_id = prep.id.clone();
                let prep_cat = prep.category.clone();
                let prep_learned = prep.learned_len;
                if args.hidden_only {
                    let h_final = chunk_model.forward_final_hidden_from_hidden(&h_in)?;
                    final_hidden_exporter
                        .as_mut()
                        .expect("hidden_only exporter")
                        .push_example(&h_final, &prep.target_positions, &prep.lang, prep.weight)?;
                    drop(h_final);
                } else if let Some(ref mut exporter) = final_hidden_exporter {
                    let (h_final, logits) =
                        chunk_model.forward_final_hidden_and_logits_from_hidden(&h_in)?;
                    exporter.push_example(
                        &h_final,
                        &prep.target_positions,
                        &prep.lang,
                        prep.weight,
                    )?;
                    drop(h_final);
                    collector.as_mut().unwrap().enqueue(
                        PreparedStreamExample {
                            index: prep.index,
                            id: prep.id.clone(),
                            category: prep.category.clone(),
                            prompt: prep.prompt.clone(),
                            completion: prep.completion.clone(),
                            full_ids: prep.full_ids.clone(),
                            prompt_len: prep.prompt_len,
                            learned_len: prep.learned_len,
                            target_positions: prep.target_positions.clone(),
                            hidden_key: prep.hidden_key.clone(),
                            use_kl: prep.use_kl,
                            kl_lock: prep.kl_lock,
                            lang: prep.lang.clone(),
                            weight: prep.weight,
                            rlvr_meta: prep.rlvr_meta.clone(),
                        },
                        &logits,
                        args.top_k,
                        device,
                    )?;
                    drop(logits);
                } else {
                    let logits = chunk_model.forward_train_from_hidden(&h_in)?;
                    collector.as_mut().unwrap().enqueue(
                        PreparedStreamExample {
                            index: prep.index,
                            id: prep.id.clone(),
                            category: prep.category.clone(),
                            prompt: prep.prompt.clone(),
                            completion: prep.completion.clone(),
                            full_ids: prep.full_ids.clone(),
                            prompt_len: prep.prompt_len,
                            learned_len: prep.learned_len,
                            target_positions: prep.target_positions.clone(),
                            hidden_key: prep.hidden_key.clone(),
                            use_kl: prep.use_kl,
                            kl_lock: prep.kl_lock,
                            lang: prep.lang.clone(),
                            weight: prep.weight,
                            rlvr_meta: prep.rlvr_meta.clone(),
                        },
                        &logits,
                        args.top_k,
                        device,
                    )?;
                    drop(logits);
                }
                drop(h_in);

                if (prep_idx + 1) % 8 == 0 || prep_idx + 1 == prepared.len() {
                    eprintln!(
                        "[zen7-qat capture-teacher --stream-capture] Chunk {}/{} {}/{} id={} cat={} learned_toks={} ({:.2}s)",
                        chunk_idx + 1,
                        chunks.len(),
                        prep_idx + 1,
                        prepared.len(),
                        prep_id,
                        prep_cat,
                        prep_learned,
                        item_t0.elapsed().as_secs_f64()
                    );
                }
            }
            if let Some(c) = collector {
                let (collected_logits, collected_meta, collected_learned, collected_rlvr, collected_w) =
                    c.finish()?;
                logits_tensors = collected_logits;
                cached_meta = collected_meta;
                total_learned = collected_learned;
                rlvr_rows = collected_rlvr;
                sample_weights = collected_w;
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

    let exported_hidden = if let Some(exporter) = final_hidden_exporter {
        Some(exporter.finish()?)
    } else {
        None
    };

    if args.hidden_only {
        let (rows, hdim, langs) = exported_hidden.expect("hidden_only exported");
        let summary = json!({
            "schema_version": TEACHER_CACHE_SCHEMA,
            "organization": CANONICAL_ORGANIZATION,
            "url": CANONICAL_URL,
            "stream_capture": true,
            "stream_chunk_layers": chunk_layers,
            "num_chunks": chunks.len(),
            "hidden_only": true,
            "export_final_hidden": args.export_final_hidden.as_ref().map(|p| p.display().to_string()),
            "final_hidden_pool": args.final_hidden_pool,
            "exported_hidden_rows": rows,
            "exported_hidden_dim": hdim,
            "exported_hidden_langs": langs,
            "num_examples": prepared.len(),
            "elapsed_secs": t0.elapsed().as_secs_f64(),
        });
        println!("{}", serde_json::to_string_pretty(&summary)?);
        return Ok(());
    }

    let logits_path = args.out_dir.join("teacher_logits.safetensors");
    hanzo_ml::safetensors::save(&logits_tensors, &logits_path)?;

    let reuse_key = TeacherCacheReuseKey::compute(args, dtype)?;
    let start_layer = cache_l + 1;
    let manifest = TeacherCacheManifest {
        schema_version: TEACHER_CACHE_SCHEMA.to_string(),
        organization: CANONICAL_ORGANIZATION.to_string(),
        url: CANONICAL_URL.to_string(),
        top_k: args.top_k,
        num_examples: cached_meta.len(),
        total_learned_tokens: total_learned,
        corpus_sha256: Some(reuse_key.corpus_sha256),
        teacher_fingerprint: Some(reuse_key.teacher_fingerprint),
        tokenizer_fingerprint: Some(reuse_key.tokenizer_fingerprint),
        dtype: Some(reuse_key.dtype),
        max_seq_len: Some(reuse_key.max_seq_len),
        strict_length: reuse_key.strict_length,
        force_generate: Some(reuse_key.force_generate),
        max_tokens: Some(reuse_key.max_tokens),
        temperature_bits: Some(reuse_key.temperature_bits),
        cached_hidden_layer: Some(cache_l),
        hidden_start_layer: Some(start_layer),
        hidden_file: Some(TEACHER_HIDDEN_FILE.to_string()),
        rlvr_rows,
        sample_weights,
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
    let cache_l_in = validate_stream_capture_args(args, &items)?;
    if args.stream_chunk_layers > 0 {
        return run_capture_teacher_stream_chunked(
            args,
            t0,
            &device,
            dtype,
            &items,
            kl_lock_examples,
            cache_l_in,
            args.stream_chunk_layers,
        );
    }
    let cache_l = if cache_l_in == usize::MAX {
        let (total_l, _, _, ple_l_opt) =
            read_zen7_model_meta(&args.model, args.ple_gguf.as_deref())?;
        (total_l / 2)
            .max(ple_l_opt.unwrap_or(0))
            .min(total_l.saturating_sub(2))
    } else {
        cache_l_in
    };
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
    let mut temp_guard = TempFileGuard::new();
    let hidden_path = if args.hidden_only {
        let tmp = args.out_dir.join(".stream_tmp_pass1.safetensors");
        temp_guard.track(tmp.clone());
        tmp
    } else {
        args.out_dir.join(TEACHER_HIDDEN_FILE)
    };
    let mut final_hidden_exporter = if let Some(ref export_dir) = args.export_final_hidden {
        let pool = FinalHiddenPool::parse(&args.final_hidden_pool)?;
        Some(FinalHiddenExporter::new(export_dir.clone(), pool))
    } else {
        None
    };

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

        let prepared = prepare_stream_examples(
            &items,
            &tokenizer,
            stop_tok,
            args.max_seq_len,
            args.strict_length,
            args.hidden_only,
            args.export_final_hidden.is_some(),
        )?;
        let mut hidden_tensors: HashMap<String, Tensor> = HashMap::with_capacity(prepared.len());

        for prep in &prepared {
            let item_t0 = Instant::now();
            let ids_t = Tensor::new(prep.full_ids.as_slice(), &device)?.unsqueeze(0)?;
            let h_cap = prefix_model.forward_prefix_to_hidden(&ids_t)?;
            hidden_tensors.insert(
                prep.hidden_key.clone(),
                h_cap.to_device(&Device::Cpu)?.contiguous()?,
            );
            if (prep.index + 1) % 8 == 0 || prep.index + 1 == prepared.len() {
                eprintln!(
                    "[zen7-qat capture-teacher --stream-capture] Pass 1/2 {}/{} id={} seq_len={} ({:.2}s)",
                    prep.index + 1,
                    prepared.len(),
                    prep.id,
                    prep.full_ids.len(),
                    item_t0.elapsed().as_secs_f64()
                );
            }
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
    let total_prepared = prepared.len();
    let mut collector = if args.hidden_only {
        None
    } else {
        Some(AsyncTopKCollector::spawn(total_prepared)?)
    };

    for prep in prepared {
        let item_t0 = Instant::now();
        let h_in = hidden_mmap.load(&prep.hidden_key, &device)?;
        let prep_idx = prep.index;
        let prep_id = prep.id.clone();
        let prep_cat = prep.category.clone();
        let prep_learned = prep.learned_len;
        if args.hidden_only {
            let h_final = suffix_model.forward_final_hidden_from_hidden(&h_in)?;
            final_hidden_exporter
                .as_mut()
                .expect("hidden_only exporter")
                .push_example(&h_final, &prep.target_positions, &prep.lang, prep.weight)?;
            drop(h_final);
        } else if let Some(ref mut exporter) = final_hidden_exporter {
            let (h_final, logits) =
                suffix_model.forward_final_hidden_and_logits_from_hidden(&h_in)?;
            exporter.push_example(&h_final, &prep.target_positions, &prep.lang, prep.weight)?;
            drop(h_final);
            collector.as_mut().unwrap().enqueue(prep, &logits, args.top_k, &device)?;
            drop(logits);
        } else {
            let logits = suffix_model.forward_train_from_hidden(&h_in)?;
            collector.as_mut().unwrap().enqueue(prep, &logits, args.top_k, &device)?;
            drop(logits);
        }
        drop(h_in);

        if (prep_idx + 1) % 8 == 0 || prep_idx + 1 == items.len() {
            eprintln!(
                "[zen7-qat capture-teacher --stream-capture] Pass 2/2 {}/{} id={} cat={} learned_toks={} ({:.2}s)",
                prep_idx + 1,
                items.len(),
                prep_id,
                prep_cat,
                prep_learned,
                item_t0.elapsed().as_secs_f64()
            );
        }
    }
    drop(hidden_mmap);
    drop(suffix_model);

    let exported_hidden = if let Some(exporter) = final_hidden_exporter {
        Some(exporter.finish()?)
    } else {
        None
    };

    if args.hidden_only {
        temp_guard.remove_now(&hidden_path);
        let (rows, hdim, langs) = exported_hidden.expect("hidden_only exported");
        let summary = json!({
            "schema_version": TEACHER_CACHE_SCHEMA,
            "organization": CANONICAL_ORGANIZATION,
            "url": CANONICAL_URL,
            "stream_capture": true,
            "hidden_only": true,
            "export_final_hidden": args.export_final_hidden.as_ref().map(|p| p.display().to_string()),
            "final_hidden_pool": args.final_hidden_pool,
            "exported_hidden_rows": rows,
            "exported_hidden_dim": hdim,
            "exported_hidden_langs": langs,
            "num_examples": total_prepared,
            "elapsed_secs": t0.elapsed().as_secs_f64(),
        });
        println!("{}", serde_json::to_string_pretty(&summary)?);
        return Ok(());
    }

    let (logits_tensors, cached_meta, total_learned, rlvr_rows, sample_weights) =
        collector.unwrap().finish()?;

    let logits_path = args.out_dir.join("teacher_logits.safetensors");
    hanzo_ml::safetensors::save(&logits_tensors, &logits_path)?;

    let reuse_key = TeacherCacheReuseKey::compute(args, dtype)?;
    let manifest = TeacherCacheManifest {
        schema_version: TEACHER_CACHE_SCHEMA.to_string(),
        organization: CANONICAL_ORGANIZATION.to_string(),
        url: CANONICAL_URL.to_string(),
        top_k: args.top_k,
        num_examples: cached_meta.len(),
        total_learned_tokens: total_learned,
        corpus_sha256: Some(reuse_key.corpus_sha256),
        teacher_fingerprint: Some(reuse_key.teacher_fingerprint),
        tokenizer_fingerprint: Some(reuse_key.tokenizer_fingerprint),
        dtype: Some(reuse_key.dtype),
        max_seq_len: Some(reuse_key.max_seq_len),
        strict_length: reuse_key.strict_length,
        force_generate: Some(reuse_key.force_generate),
        max_tokens: Some(reuse_key.max_tokens),
        temperature_bits: Some(reuse_key.temperature_bits),
        cached_hidden_layer: Some(cache_l),
        hidden_start_layer: Some(start_layer),
        hidden_file: Some(TEACHER_HIDDEN_FILE.to_string()),
        rlvr_rows,
        sample_weights,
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
    if args.hidden_only && args.export_final_hidden.is_none() {
        bail!("FAIL-CLOSED: --hidden-only requires --export-final-hidden <DIR>");
    }
    if args.export_final_hidden.is_some() {
        let _ = FinalHiddenPool::parse(&args.final_hidden_pool)?;
    }
    let device = select_device(&args.device)?;
    let dtype = select_dtype(&args.dtype, &device)?;
    let reuse_key = TeacherCacheReuseKey::compute(args, dtype)?;
    if args.reuse_cache && args.export_final_hidden.is_none() {
        if let Some(manifest) = check_reusable_teacher_cache(&args.out_dir, &reuse_key)? {
            eprintln!(
                "[zen7-qat capture-teacher --reuse-cache] CACHE HIT (0.0s): out_dir={} corpus_sha256={} teacher_fp={} top_k={} dtype={} cache_hidden_layer={:?} examples={} learned_tokens={}",
                args.out_dir.display(),
                reuse_key.corpus_sha256,
                &reuse_key.teacher_fingerprint[..16.min(reuse_key.teacher_fingerprint.len())],
                manifest.top_k,
                reuse_key.dtype,
                manifest.cached_hidden_layer,
                manifest.num_examples,
                manifest.total_learned_tokens,
            );
            let summary = json!({
                "schema_version": TEACHER_CACHE_SCHEMA,
                "organization": CANONICAL_ORGANIZATION,
                "url": CANONICAL_URL,
                "stream_capture": args.stream_capture,
                "reused_cache": true,
                "corpus_sha256": reuse_key.corpus_sha256,
                "teacher_fingerprint": reuse_key.teacher_fingerprint,
                "tokenizer_fingerprint": reuse_key.tokenizer_fingerprint,
                "dtype": reuse_key.dtype,
                "num_examples": manifest.num_examples,
                "total_learned_tokens": manifest.total_learned_tokens,
                "top_k": manifest.top_k,
                "cached_hidden_layer": manifest.cached_hidden_layer,
                "hidden_start_layer": manifest.hidden_start_layer,
                "hidden_file": manifest.hidden_file,
                "elapsed_secs": 0.0,
            });
            println!("{}", serde_json::to_string_pretty(&summary)?);
            return Ok(());
        }
    }
    if args.stream_capture {
        return run_capture_teacher_stream(args);
    }
    let t0 = Instant::now();
    let items = load_prompt_items(&args.prompts)?;
    if args.export_final_hidden.is_some() {
        for (idx, item) in items.iter().enumerate() {
            let _ = resolve_hidden_label(item, idx)?;
        }
    }
    let mut final_hidden_exporter = if let Some(ref export_dir) = args.export_final_hidden {
        let pool = FinalHiddenPool::parse(&args.final_hidden_pool)?;
        Some(FinalHiddenExporter::new(export_dir.clone(), pool))
    } else {
        None
    };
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
    let mut rlvr_rows_std: BTreeMap<usize, CachedRlvrMeta> = BTreeMap::new();
    let mut sample_weights_std: BTreeMap<usize, f64> = BTreeMap::new();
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
            } else if args.hidden_only {
                (String::new(), Vec::new())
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

        let mut prompt_ids_trunc = prompt_ids;
        enforce_capture_length(
            idx,
            &mut prompt_ids_trunc,
            &mut completion_ids,
            args.max_seq_len,
            args.strict_length,
        )?;

        let mut full_ids = Vec::with_capacity(prompt_ids_trunc.len() + completion_ids.len());
        full_ids.extend_from_slice(&prompt_ids_trunc);
        full_ids.extend_from_slice(&completion_ids);

        let prompt_len = prompt_ids_trunc.len();
        let learned_len = completion_ids.len();
        let target_positions: Vec<u32> = (prompt_len..full_ids.len())
            .map(|t| (t - 1) as u32)
            .collect();

        // Single forward pass to capture exact full-sequence teacher log-probs
        // (and optional post-layer H_L hidden states + final post-norm hidden states).
        let ids_t = Tensor::new(full_ids.as_slice(), &device)?.unsqueeze(0)?;
        if args.hidden_only {
            let (h_final, _, _) = model.forward_final_hidden_from_ids(&ids_t, None, false)?;
            let (lang, weight) = resolve_hidden_label(item, idx)?;
            final_hidden_exporter
                .as_mut()
                .expect("hidden_only exporter")
                .push_example(&h_final, &target_positions, &lang, weight)?;
            continue;
        }
        let (logits, hidden_key) = if let Some(ref mut exporter) = final_hidden_exporter {
            let (h_final, logits_opt, h_cap_opt) =
                model.forward_final_hidden_from_ids(&ids_t, args.cache_hidden_layer, true)?;
            let (lang, weight) = resolve_hidden_label(item, idx)?;
            exporter.push_example(&h_final, &target_positions, &lang, weight)?;
            let h_key = if let Some(h_cap) = h_cap_opt {
                let k = format!("h_start_{idx}");
                hidden_tensors.insert(k.clone(), h_cap.to_device(&Device::Cpu)?.contiguous()?);
                Some(k)
            } else {
                None
            };
            (logits_opt.expect("compute_logits=true"), h_key)
        } else if let Some(cache_l) = args.cache_hidden_layer {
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
        let want_ref_ids = if (item.advantage.is_some() || item.reward.is_some())
            && item.ref_logprobs.is_none()
        {
            Some(&full_ids[prompt_len..])
        } else {
            None
        };
        let (top_ids_t, top_lps_t, k, auto_ref_lps) = extract_topk_and_ref_lps_for_logits(
            &logits,
            &target_positions,
            want_ref_ids,
            args.top_k,
            &device,
        )?;
        if let Some(w) = item.weight.filter(|w| w.is_finite() && *w > 0.0 && (*w - 1.0).abs() > 1e-9) {
            sample_weights_std.insert(idx, w);
        }
        if item.advantage.is_some() || item.reward.is_some() {
            let mut old_lp = item.old_logprobs.clone();
            if let Some(ref mut v) = old_lp {
                v.truncate(learned_len);
            }
            let mut ref_lp = item.ref_logprobs.clone().or(auto_ref_lps);
            if let Some(ref mut v) = ref_lp {
                v.truncate(learned_len);
            }
            rlvr_rows_std.insert(
                idx,
                CachedRlvrMeta {
                    advantage: item.advantage,
                    reward: item.reward,
                    group_id: item.group_id.clone(),
                    old_logprobs: old_lp,
                    ref_logprobs: ref_lp,
                },
            );
        }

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

    let exported_hidden = if let Some(exporter) = final_hidden_exporter {
        Some(exporter.finish()?)
    } else {
        None
    };

    if args.hidden_only {
        let (rows, hdim, langs) = exported_hidden.expect("hidden_only exported");
        let summary = json!({
            "schema_version": TEACHER_CACHE_SCHEMA,
            "organization": CANONICAL_ORGANIZATION,
            "url": CANONICAL_URL,
            "stream_capture": false,
            "hidden_only": true,
            "export_final_hidden": args.export_final_hidden.as_ref().map(|p| p.display().to_string()),
            "final_hidden_pool": args.final_hidden_pool,
            "exported_hidden_rows": rows,
            "exported_hidden_dim": hdim,
            "exported_hidden_langs": langs,
            "num_examples": items.len(),
            "elapsed_secs": t0.elapsed().as_secs_f64(),
        });
        println!("{}", serde_json::to_string_pretty(&summary)?);
        return Ok(());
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
        corpus_sha256: Some(reuse_key.corpus_sha256),
        teacher_fingerprint: Some(reuse_key.teacher_fingerprint),
        tokenizer_fingerprint: Some(reuse_key.tokenizer_fingerprint),
        dtype: Some(reuse_key.dtype),
        max_seq_len: Some(reuse_key.max_seq_len),
        strict_length: reuse_key.strict_length,
        force_generate: Some(reuse_key.force_generate),
        max_tokens: Some(reuse_key.max_tokens),
        temperature_bits: Some(reuse_key.temperature_bits),
        cached_hidden_layer,
        hidden_start_layer,
        hidden_file,
        rlvr_rows: rlvr_rows_std,
        sample_weights: sample_weights_std,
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

/// Load a teacher cache directory along with any per-example `sample_weights` persisted in
/// `manifest.json`, attaching any cached `rlvr_rows` (including auto-normalizing `reward` +
/// `group_id` into signed GRPO advantages when `advantage` is omitted).
pub fn load_teacher_cache_with_weights(
    cache_dir: &Path,
    from_hidden_layer: Option<usize>,
) -> Result<(Vec<LoadedTeacherExample>, BTreeMap<usize, f64>)> {
    let manifest_path = cache_dir.join("manifest.json");
    let raw = fs::read_to_string(&manifest_path)
        .with_context(|| format!("read {}", manifest_path.display()))?;
    let manifest: TeacherCacheManifest = serde_json::from_str(&raw)?;
    validate_cache_lengths(&manifest)?;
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

    let sample_weights = manifest.sample_weights.clone();
    let rlvr_rows = manifest.rlvr_rows;
    let mut pending_rewards: Vec<Option<(String, f64)>> = Vec::with_capacity(manifest.examples.len());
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

        let (rlvr_opt, pending_r) = if let Some(rm) = rlvr_rows.get(&meta.index) {
            if let Some(adv) = rm.advantage {
                (
                    Some(RlvrExampleData {
                        advantage: adv,
                        old_logprobs: rm.old_logprobs.clone(),
                        ref_logprobs: rm.ref_logprobs.clone(),
                    }),
                    None,
                )
            } else if let Some(rew) = rm.reward {
                let gkey = rm
                    .group_id
                    .clone()
                    .unwrap_or_else(|| meta.prompt.clone());
                (
                    Some(RlvrExampleData {
                        advantage: 0.0,
                        old_logprobs: rm.old_logprobs.clone(),
                        ref_logprobs: rm.ref_logprobs.clone(),
                    }),
                    Some((gkey, rew)),
                )
            } else {
                (None, None)
            }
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
            rlvr: rlvr_opt,
        });
        pending_rewards.push(pending_r);
    }

    // Group-relative GRPO advantage normalization for cached RLVR rows supplying `reward` + `group_id`.
    const GRPO_STD_EPS: f64 = 1e-8;
    let mut groups: BTreeMap<String, Vec<(usize, f64)>> = BTreeMap::new();
    for (idx, item) in pending_rewards.into_iter().enumerate() {
        if let Some((gkey, rew)) = item {
            groups.entry(gkey).or_default().push((idx, rew));
        }
    }
    for members in groups.values() {
        let count = members.len() as f64;
        if count <= 1.0 {
            continue;
        }
        let mean = members.iter().map(|(_, r)| *r).sum::<f64>() / count;
        let var = members
            .iter()
            .map(|(_, r)| {
                let d = *r - mean;
                d * d
            })
            .sum::<f64>()
            / count;
        let std = var.sqrt();
        for &(idx, r) in members {
            if let Some(ref mut rlvr) = out[idx].rlvr {
                rlvr.advantage = if std <= 1e-8 {
                    0.0
                } else {
                    ((r - mean) / (std + GRPO_STD_EPS)) as f32
                };
            }
        }
    }

    if out.is_empty() {
        bail!("teacher cache in {} has 0 examples", cache_dir.display());
    }
    Ok((out, sample_weights))
}

/// Load a teacher cache directory, optionally loading cached `H_{start-1}` hidden states when
/// `from_hidden_layer` is `Some(start)` (fail-closed if cache layer metadata or shapes mismatch).
pub fn load_teacher_cache_for_start_layer(
    cache_dir: &Path,
    from_hidden_layer: Option<usize>,
) -> Result<Vec<LoadedTeacherExample>> {
    let (examples, _weights) = load_teacher_cache_with_weights(cache_dir, from_hidden_layer)?;
    Ok(examples)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SftChatMessage {
    pub role: String,
    pub content: String,
}

/// Standard chat/RFT JSONL row supporting:
/// - `{"messages": [{"role": "user", "content": ...}, {"role": "assistant", "content": ...}]}`
/// - `{"prompt": ..., "response": ...}`
/// - `{"prompt": ..., "completion": ...}`
#[derive(Debug, Clone, Deserialize)]
pub struct SftJsonlRow {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub category: Option<String>,
    #[serde(default)]
    pub system: Option<String>,
    #[serde(default)]
    pub messages: Option<Vec<SftChatMessage>>,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub response: Option<String>,
    #[serde(default)]
    pub completion: Option<String>,
}

/// Format a chat message history (preceding the final assistant reply) using Zen 7's canonical
/// `enable_thinking=false` chat template. For a single `user` message, produces byte-exact output
/// identical to [`format_zen7_chat_prompt`].
pub fn format_zen7_chat_messages(system: Option<&str>, prefix_messages: &[SftChatMessage]) -> String {
    let mut out = String::from("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n");
    if let Some(sys) = system.map(str::trim).filter(|s| !s.is_empty()) {
        out.push_str("<|im_start|>system\n");
        out.push_str(sys);
        out.push_str("<|im_end|>\n");
    }
    for msg in prefix_messages {
        let role = msg.role.trim();
        if role.is_empty() {
            continue;
        }
        out.push_str("<|im_start|>");
        out.push_str(role);
        out.push('\n');
        out.push_str(&msg.content);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n<think></think>");
    out
}

/// Load and tokenize a direct SFT/RFT JSONL corpus into CE-only [`LoadedTeacherExample`] rows
/// (`use_kl = false`, empty top-K KL buffers) with prompt tokens strictly masked out of CE loss.
pub fn load_sft_jsonl_examples(
    path: &Path,
    tokenizer: &Tokenizer,
    stop_tok: u32,
    max_seq_len: usize,
) -> Result<Vec<LoadedTeacherExample>> {
    load_sft_jsonl_examples_with_rlvr(path, tokenizer, stop_tok, max_seq_len, None, false)
}

fn parse_optional_f32_vec(
    val: &serde_json::Value,
    field: &str,
    line_no: usize,
    learned_len: usize,
) -> Result<Option<Vec<f32>>> {
    let Some(arr) = val.get(field).and_then(|v| v.as_array()) else {
        return Ok(None);
    };
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let Some(v) = item.as_f64() else {
            bail!("RLVR JSONL line {line_no} field '{field}[{idx}]' is not a number");
        };
        let f = v as f32;
        if !f.is_finite() {
            bail!("RLVR JSONL line {line_no} field '{field}[{idx}]' is non-finite ({f})");
        }
        out.push(f);
    }
    if out.len() < learned_len {
        bail!(
            "RLVR JSONL line {line_no} field '{field}' length {} < learned_len {}",
            out.len(),
            learned_len
        );
    }
    out.truncate(learned_len);
    Ok(Some(out))
}

/// Load and tokenize an SFT or scored GRPO-RLVR JSONL corpus (compatible with `gen-bench bench
/// reward`, AA-Omniscience calibration, and `hanzo-vm` sandbox rollouts).
///
/// When `rlvr_advantage_field` is `Some(field)`:
/// - Reads signed finite `advantage` from `row[field]` (supports both positive and negative values).
/// - If `row[field]` is absent and `group_normalize == true`, groups rows by `group_id` (falling
///   back to `prompt_id` or prompt text) and computes exact group-relative GRPO advantages
///   `A_i = (r_i - mean_g) / (std_g + 1e-8)` from `row["reward"]`.
/// - Parses optional per-token `old_logprobs` and `ref_logprobs` arrays (`len >= learned_len`).
pub fn load_sft_jsonl_examples_with_rlvr(
    path: &Path,
    tokenizer: &Tokenizer,
    stop_tok: u32,
    max_seq_len: usize,
    rlvr_advantage_field: Option<&str>,
    group_normalize: bool,
) -> Result<Vec<LoadedTeacherExample>> {
    if max_seq_len < 2 {
        bail!("--max-seq-len must be >= 2, got {max_seq_len}");
    }
    let file = File::open(path).with_context(|| format!("open SFT/RLVR JSONL {}", path.display()))?;
    let reader = BufReader::new(file);
    let mut out = Vec::new();
    let mut pending_rewards: Vec<Option<(String, f64)>> = Vec::new();
    let mut skipped_long = 0usize;

    for (line_idx, line) in reader.lines().enumerate() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let line_no = line_idx + 1;
        let raw_val: serde_json::Value = serde_json::from_str(trimmed)
            .with_context(|| format!("parse JSONL line {line_no} in {}", path.display()))?;
        // The direct SFT reader has no teacher logits and cannot honor a KL contract.
        for key in ["kl_lock", "use_kl"] {
            if raw_val.get(key).is_some_and(|v| v.as_bool() != Some(false)) {
                bail!(
                    "SFT line {line_no} sets {key}: use capture-teacher --prompts and recover --teacher-cache"
                );
            }
        }
        let row: SftJsonlRow = serde_json::from_value(raw_val.clone())
            .with_context(|| format!("parse SFT/RLVR row line {line_no} in {}", path.display()))?;

        let (prompt_display, prompt_formatted, completion_str) =
            if let Some(ref msgs) = row.messages {
                let last_asst_pos = msgs
                    .iter()
                    .rposition(|m| m.role.trim().eq_ignore_ascii_case("assistant"))
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "SFT JSONL line {line_no} has `messages` without an assistant turn"
                        )
                    })?;
                let comp = msgs[last_asst_pos].content.trim().to_string();
                if comp.is_empty() {
                    bail!("SFT JSONL line {line_no} has empty assistant completion");
                }
                let prefix = &msgs[..last_asst_pos];
                let formatted = format_zen7_chat_messages(row.system.as_deref(), prefix);
                let user_disp = prefix
                    .iter()
                    .rev()
                    .find(|m| m.role.trim().eq_ignore_ascii_case("user"))
                    .map(|m| m.content.clone())
                    .unwrap_or_default();
                (user_disp, formatted, comp)
            } else if let Some(ref prompt) = row.prompt {
                let comp = row
                    .completion
                    .as_deref()
                    .or(row.response.as_deref())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "SFT JSONL line {line_no} has `prompt` but neither `completion` nor `response`"
                        )
                    })?
                    .to_string();
                let formatted = format_zen7_chat_prompt(row.system.as_deref(), prompt);
                (prompt.clone(), formatted, comp)
            } else {
                bail!(
                    "SFT JSONL line {line_no} must contain either `messages` or `prompt` + `response`/`completion`"
                );
            };

        validate_privacy_text(&completion_str)
            .with_context(|| format!("SFT JSONL line {line_no}"))?;

        let prompt_enc = tokenizer
            .encode(prompt_formatted.as_str(), true)
            .map_err(|e| anyhow::anyhow!("tokenize SFT prompt line {line_no}: {e}"))?;
        let prompt_ids: Vec<u32> = prompt_enc.get_ids().to_vec();
        if prompt_ids.is_empty() || prompt_ids.len() >= max_seq_len {
            skipped_long += 1;
            continue;
        }

        let comp_enc = tokenizer
            .encode(completion_str.as_str(), true)
            .map_err(|e| anyhow::anyhow!("tokenize SFT completion line {line_no}: {e}"))?;
        let mut completion_ids: Vec<u32> = comp_enc.get_ids().to_vec();
        if completion_ids.last().copied() != Some(stop_tok) {
            completion_ids.push(stop_tok);
        }
        let max_comp = max_seq_len - prompt_ids.len();
        if completion_ids.len() > max_comp {
            completion_ids.truncate(max_comp);
        }
        if completion_ids.is_empty() {
            continue;
        }

        let prompt_len = prompt_ids.len();
        let learned_len = completion_ids.len();
        let mut full_ids = Vec::with_capacity(prompt_len + learned_len);
        full_ids.extend_from_slice(&prompt_ids);
        full_ids.extend_from_slice(&completion_ids);

        // Strictly mask prompt tokens (`false`) and un-mask assistant completion tokens (`true`).
        let mut learn = vec![false; full_ids.len()];
        for flag in learn.iter_mut().skip(prompt_len) {
            *flag = true;
        }
        let target_positions: Vec<u32> = (prompt_len..full_ids.len())
            .map(|t| (t - 1) as u32)
            .collect();
        let target_ids: Vec<u32> = full_ids[prompt_len..].to_vec();

        let (rlvr_data, pending_rew) = if let Some(adv_field) = rlvr_advantage_field {
            let old_lp = parse_optional_f32_vec(&raw_val, "old_logprobs", line_no, learned_len)?;
            let ref_lp = parse_optional_f32_vec(&raw_val, "ref_logprobs", line_no, learned_len)?;
            if let Some(adv_v) = raw_val.get(adv_field).and_then(|v| v.as_f64()) {
                let adv = adv_v as f32;
                if !adv.is_finite() {
                    bail!("RLVR JSONL line {line_no} field '{adv_field}' is non-finite ({adv})");
                }
                (
                    Some(RlvrExampleData {
                        advantage: adv,
                        old_logprobs: old_lp,
                        ref_logprobs: ref_lp,
                    }),
                    None,
                )
            } else if group_normalize {
                let Some(rew) = raw_val.get("reward").and_then(|v| v.as_f64()) else {
                    bail!(
                        "RLVR JSONL line {line_no} missing both '{adv_field}' and 'reward' for group normalization"
                    );
                };
                if !rew.is_finite() {
                    bail!("RLVR JSONL line {line_no} has non-finite 'reward' ({rew})");
                }
                let group_key = raw_val
                    .get("group_id")
                    .and_then(|v| v.as_str())
                    .or_else(|| raw_val.get("prompt_id").and_then(|v| v.as_str()))
                    .map(str::to_string)
                    .unwrap_or_else(|| prompt_display.clone());
                (
                    Some(RlvrExampleData {
                        advantage: 0.0,
                        old_logprobs: old_lp,
                        ref_logprobs: ref_lp,
                    }),
                    Some((group_key, rew)),
                )
            } else {
                bail!("RLVR JSONL line {line_no} missing required advantage field '{adv_field}'");
            }
        } else {
            (None, None)
        };

        let idx = out.len();
        let ex_id = row
            .id
            .or_else(|| {
                raw_val
                    .get("candidate_id")
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
            })
            .unwrap_or_else(|| format!("sft_{idx:05}"));
        let cat = row.category.unwrap_or_else(|| {
            if rlvr_data.is_some() {
                "rlvr".to_string()
            } else {
                "sft".to_string()
            }
        });
        out.push(LoadedTeacherExample {
            meta: CachedExampleMeta {
                index: idx,
                id: ex_id,
                category: cat,
                prompt: prompt_display,
                completion: completion_str,
                ids: full_ids.clone(),
                prompt_len,
                learned_len,
                top_k: 0,
                topk_ids_key: String::new(),
                topk_log_probs_key: String::new(),
                hidden_key: None,
                use_kl: false,
                kl_lock: false,
            },
            example: Example {
                ids: full_ids,
                learn,
            },
            target_positions,
            target_ids,
            topk_ids: Vec::new(),
            topk_log_probs: Vec::new(),
            top_k: 0,
            hidden_state: None,
            hidden_mmap: None,
            hidden_key: None,
            rlvr: rlvr_data,
        });
        pending_rewards.push(pending_rew);
    }

    // Apply exact group-relative GRPO advantage normalization `A_i = (r_i - mean) / (std + 1e-8)`
    // for any rows that provided `reward` + `group_id` without a pre-normalized advantage field.
    const GRPO_STD_EPS: f64 = 1e-8;
    let mut groups: BTreeMap<String, Vec<(usize, f64)>> = BTreeMap::new();
    for (idx, item) in pending_rewards.into_iter().enumerate() {
        if let Some((gkey, rew)) = item {
            groups.entry(gkey).or_default().push((idx, rew));
        }
    }
    for members in groups.values() {
        let count = members.len() as f64;
        if count <= 1.0 {
            for &(idx, _) in members {
                if let Some(ref mut rlvr) = out[idx].rlvr {
                    rlvr.advantage = 0.0;
                }
            }
            continue;
        }
        let mean = members.iter().map(|(_, r)| *r).sum::<f64>() / count;
        let var = members
            .iter()
            .map(|(_, r)| {
                let d = *r - mean;
                d * d
            })
            .sum::<f64>()
            / count;
        let std = var.sqrt();
        for &(idx, r) in members {
            if let Some(ref mut rlvr) = out[idx].rlvr {
                rlvr.advantage = ((r - mean) / (std + GRPO_STD_EPS)) as f32;
            }
        }
    }

    if skipped_long > 0 {
        eprintln!(
            "[zen7-qat sft] skipped {skipped_long} rows whose prompt alone exceeded --max-seq-len={max_seq_len}"
        );
    }
    if out.is_empty() {
        bail!("SFT/RLVR JSONL {} produced 0 trainable examples", path.display());
    }
    Ok(out)
}

/// Snapshot exact per-token reference log-probabilities `log pi_ref(y_t | x, y_<t)` from the
/// initial BF16 base model (prior to optimizer step 0) for any RLVR example that lacks
/// pre-computed `ref_logprobs`. Enables exact Schulman K3 KL anchoring even on offline
/// `gen-bench bench reward` JSONLs that only store completions and group-normalized advantages.
pub fn populate_missing_rlvr_ref_logprobs(
    model: &ModelWeights,
    examples: &mut [LoadedTeacherExample],
    dev: &Device,
) -> Result<usize> {
    populate_missing_rlvr_ref_logprobs_with_loop_mode(model, examples, dev, 1, LoopMode::Fixed)
}

/// [`populate_missing_rlvr_ref_logprobs`] honoring explicit recurrent `loop_passes` and
/// `loop_mode` (`Fixed` vs `Adaptive`) so reference log-probabilities match the active
/// recurrent forward pass configuration when combining `grpo-rlvr` with `--train-loop-passes > 1`.
pub fn populate_missing_rlvr_ref_logprobs_with_loop_mode(
    model: &ModelWeights,
    examples: &mut [LoadedTeacherExample],
    dev: &Device,
    loop_passes: usize,
    loop_mode: LoopMode,
) -> Result<usize> {
    let use_looped_forward =
        loop_passes > 1 && model.active_loop_passes() > 1 && model.start_layer() == 0;
    let mut populated = 0usize;
    for ex in examples.iter_mut() {
        let needs_ref = ex
            .rlvr
            .as_ref()
            .is_some_and(|r| r.ref_logprobs.is_none());
        if !needs_ref {
            continue;
        }
        let logits = if use_looped_forward {
            let ids_t = Tensor::new(ex.example.ids.as_slice(), dev)?.unsqueeze(0)?;
            crate::recurrence::begin_step_observation_with_mode(
                loop_mode == LoopMode::Adaptive,
                loop_mode,
            );
            let res = model.forward_train_with_passes(&ids_t, loop_passes);
            let _ = crate::recurrence::take_step_trace();
            res?
        } else {
            forward_example_logits(model, ex, dev)?
        };
        let pos_t = Tensor::new(ex.target_positions.as_slice(), dev)?;
        let picked = logits
            .squeeze(0)?
            .to_dtype(DType::F32)?
            .index_select(&pos_t, 0)?;
        let lp_all = hanzo_nn::ops::log_softmax(&picked, D::Minus1)?;
        let ids_col = Tensor::new(ex.target_ids.as_slice(), dev)?.unsqueeze(1)?;
        let ref_lp = lp_all
            .gather(&ids_col, 1)?
            .squeeze(1)?
            .detach()
            .to_vec1::<f32>()?;
        if let Some(ref mut rlvr) = ex.rlvr {
            rlvr.ref_logprobs = Some(ref_lp);
        }
        populated += 1;
    }
    Ok(populated)
}

/// Extract the numeric layer index `L` from a canonical adapter module key `layers.{L}.{module}`.
fn parse_module_layer(key: &str) -> Option<usize> {
    key.strip_prefix("layers.")?
        .split('.')
        .next()?
        .parse::<usize>()
        .ok()
}

/// Configuration for [`run_qat_training_loop`].
#[derive(Debug, Clone)]
pub struct QatLoopConfig {
    pub steps: usize,
    pub batch_size: usize,
    pub dense_schedule: Schedule,
    pub routed_schedule: Schedule,
    pub weight_decay: f64,
    pub clip: f64,
    pub ce_weight: f64,
    pub kl_beta: f64,
    pub kl_temp: f64,
    pub max_rel_frob: f64,
    pub routed_max_rel_frob: f64,
    pub kl_only_layers: Option<RangeInclusive<usize>>,
    pub checkpoint: bool,
    pub seed: u64,
}

/// Fingerprint guarding resume checkpoint compatibility (`--resume`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QatCheckpointFingerprint {
    pub layers: String,
    pub from_hidden_layer: Option<usize>,
    pub rank: usize,
    pub alpha_bits: u64,
    pub attention: bool,
    pub shared: bool,
    pub linear_attn_out: bool,
    pub moe_gate: bool,
    pub routed: bool,
    pub batch_size: usize,
    pub steps: usize,
    pub num_examples: usize,
    pub seed: u64,
    #[serde(default = "default_train_loop_passes")]
    pub train_loop_passes: usize,
    #[serde(default)]
    pub train_loop_weights: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub length_bucket: Option<bool>,
}

impl QatCheckpointFingerprint {
    /// Returns `true` when `self` (saved checkpoint fingerprint) is compatible with `expected`
    /// (current invocation). Legacy checkpoints that predate `--length-bucket` (`None`) resume
    /// cleanly under the default `length_bucket: Some(true)` (or `Some(false)`), while explicit
    /// `Some(false)` vs `Some(true)` mismatches fail closed.
    pub fn is_compatible_with(&self, expected: &Self) -> bool {
        let lb_ok = match (self.length_bucket, expected.length_bucket) {
            (Some(saved), Some(want)) => saved == want,
            (None, _) | (_, None) => true,
        };
        lb_ok
            && self.layers == expected.layers
            && self.from_hidden_layer == expected.from_hidden_layer
            && self.rank == expected.rank
            && self.alpha_bits == expected.alpha_bits
            && self.attention == expected.attention
            && self.shared == expected.shared
            && self.linear_attn_out == expected.linear_attn_out
            && self.moe_gate == expected.moe_gate
            && self.routed == expected.routed
            && self.batch_size == expected.batch_size
            && self.steps == expected.steps
            && self.num_examples == expected.num_examples
            && self.seed == expected.seed
            && self.train_loop_passes == expected.train_loop_passes
            && self.train_loop_weights == expected.train_loop_weights
    }
}

fn default_train_loop_passes() -> usize {
    1
}

/// Pure finite-check guard executed BEFORE every optimizer update in `recover` and `grpo-rlvr`
/// so a transient NaN/Inf loss or gradient norm NEVER poisons adapter weights or aborts a
/// multi-hour run.
#[inline]
pub fn check_step_finite(loss: f64, grad_norm: f64) -> bool {
    loss.is_finite() && grad_norm.is_finite()
}

/// Deterministic splitmix64 PRNG step shared by uniform shuffle and length-bucketed ordering.
#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Build an epoch example ordering of `0..lengths.len()`.
///
/// - When `length_bucket == false`: standard deterministic Fisher-Yates shuffle.
/// - When `length_bucket == true`: sorts examples deterministically by `(lengths[i], i)`,
///   partitions full length-homogeneous buckets of size `batch_size.max(1)`, Fisher-Yates
///   shuffles those full buckets with `rng_state`, and places any remainder partial bucket
///   (`n % batch_size != 0`) last so full microbatches stay aligned to exact bucket boundaries.
pub fn build_epoch_order(
    lengths: &[usize],
    batch_size: usize,
    length_bucket: bool,
    rng_state: &mut u64,
) -> Vec<usize> {
    let n = lengths.len();
    if n <= 1 {
        return (0..n).collect();
    }
    if !length_bucket {
        let mut order: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = (splitmix64_next(rng_state) as usize) % (i + 1);
            order.swap(i, j);
        }
        return order;
    }

    let mut sorted: Vec<usize> = (0..n).collect();
    sorted.sort_unstable_by_key(|&i| (lengths[i], i));

    let bs = batch_size.max(1);
    let full_buckets = n / bs;
    let mut bucket_order: Vec<usize> = (0..full_buckets).collect();
    for i in (1..full_buckets).rev() {
        let j = (splitmix64_next(rng_state) as usize) % (i + 1);
        bucket_order.swap(i, j);
    }

    let mut order = Vec::with_capacity(n);
    for b in bucket_order {
        let start = b * bs;
        order.extend_from_slice(&sorted[start..start + bs]);
    }
    let rem_start = full_buckets * bs;
    if rem_start < n {
        order.extend_from_slice(&sorted[rem_start..n]);
    }
    order
}

/// Persistent resume checkpoint metadata (`checkpoint_state.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QatCheckpointState {
    pub schema_version: String,
    pub fingerprint: QatCheckpointFingerprint,
    pub step_completed: usize,
    pub rng_state: u64,
    pub order: Vec<usize>,
    pub cursor: usize,
    pub initial_total_loss: f64,
    pub initial_ce_loss: f64,
    pub initial_kl_loss: f64,
    pub final_total_loss: f64,
    pub final_ce_loss: f64,
    pub final_kl_loss: f64,
    pub total_dense_clamps: usize,
    pub total_routed_clamps: usize,
    pub kl_only_steps_applied: usize,
    pub kl_only_steps_skipped: usize,
    #[serde(default)]
    pub skipped_nan_steps: usize,
    pub prior_elapsed_secs: f64,
}

/// Options controlling periodic and pause-on-signal checkpointing + `--resume`.
#[derive(Debug, Clone)]
pub struct QatCheckpointOpts {
    pub checkpoint_dir: PathBuf,
    pub save_every: usize,
    pub resume: bool,
    pub fingerprint: QatCheckpointFingerprint,
    pub base_label: String,
    pub finish_at_step: Option<usize>,
}

/// Optional extensions passed to [`run_qat_training_loop_with_extras`].
pub struct QatRunExtras<'a> {
    pub head_chunk_tokens: usize,
    pub rlvr: RlvrLossConfig,
    pub unified: UnifiedObjectiveConfig,
    pub base_spec_norms: Option<&'a BTreeMap<String, f64>>,
    pub checkpoint_opts: Option<&'a QatCheckpointOpts>,
    pub external_stop: Option<&'a AtomicBool>,
    pub loop_vars: &'a [(String, Var)],
    pub loop_passes: usize,
    pub loop_mode: LoopMode,
    pub length_bucket: bool,
}

impl Default for QatRunExtras<'_> {
    fn default() -> Self {
        Self {
            head_chunk_tokens: DEFAULT_HEAD_CHUNK_TOKENS,
            rlvr: RlvrLossConfig::default(),
            unified: UnifiedObjectiveConfig::default(),
            base_spec_norms: None,
            checkpoint_opts: None,
            external_stop: None,
            loop_vars: &[],
            loop_passes: 1,
            loop_mode: LoopMode::Fixed,
            length_bucket: false,
        }
    }
}

const QAT_CKPT_STATE_FILE: &str = "checkpoint_state.json";
const QAT_CKPT_ADAPTERS_F32_FILE: &str = "adapters_f32.safetensors";
const QAT_CKPT_OPTIM_FILE: &str = "optimizer.safetensors";

static QAT_STOP_REQUESTED: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn handle_qat_stop_signal(_sig: libc::c_int) {
    QAT_STOP_REQUESTED.store(true, Ordering::Release);
}

#[cfg(unix)]
struct StopSignalGuard {
    prev_term: libc::sighandler_t,
    prev_int: libc::sighandler_t,
}

#[cfg(unix)]
impl StopSignalGuard {
    fn install() -> Self {
        QAT_STOP_REQUESTED.store(false, Ordering::Release);
        let handler = handle_qat_stop_signal as *const () as libc::sighandler_t;
        let prev_term = unsafe { libc::signal(libc::SIGTERM, handler) };
        let prev_int = unsafe { libc::signal(libc::SIGINT, handler) };
        Self {
            prev_term,
            prev_int,
        }
    }
}

#[cfg(unix)]
impl Drop for StopSignalGuard {
    fn drop(&mut self) {
        unsafe {
            let _ = libc::signal(libc::SIGTERM, self.prev_term);
            let _ = libc::signal(libc::SIGINT, self.prev_int);
        }
        QAT_STOP_REQUESTED.store(false, Ordering::Release);
    }
}

fn save_qat_resume_checkpoint(
    dir: &Path,
    adapter: &Adapter,
    loop_vars: &[(String, Var)],
    m_buf: &[Var],
    v_buf: &[Var],
    state: &QatCheckpointState,
    base_label: &str,
) -> Result<()> {
    let parent = dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let name = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("resume_checkpoint");
    let tmp = parent.join(format!(".{name}.tmp.{}.{stamp}", std::process::id()));
    let bak = parent.join(format!(".{name}.bak.{}.{stamp}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp)?;

    let write_all = || -> Result<()> {
        if !adapter.modules.is_empty() {
            adapter.save(&tmp, base_label)?;
        }
        let mut f32_tensors = HashMap::new();
        for (key, f) in &adapter.modules {
            f32_tensors.insert(
                format!("{key}.lora_a"),
                f.a.as_tensor()
                    .detach()
                    .to_dtype(DType::F32)?
                    .to_device(&Device::Cpu)?,
            );
            f32_tensors.insert(
                format!("{key}.lora_b"),
                f.b.as_tensor()
                    .detach()
                    .to_dtype(DType::F32)?
                    .to_device(&Device::Cpu)?,
            );
        }
        for (key, v) in loop_vars {
            f32_tensors.insert(
                format!("loop.{key}"),
                v.as_tensor()
                    .detach()
                    .to_dtype(DType::F32)?
                    .to_device(&Device::Cpu)?,
            );
        }
        hanzo_ml::safetensors::save(&f32_tensors, tmp.join(QAT_CKPT_ADAPTERS_F32_FILE))?;

        let mut opt_tensors = HashMap::new();
        for (idx, (m, v)) in m_buf.iter().zip(v_buf).enumerate() {
            opt_tensors.insert(
                format!("m.{idx}"),
                m.as_tensor()
                    .detach()
                    .to_dtype(DType::F32)?
                    .to_device(&Device::Cpu)?,
            );
            opt_tensors.insert(
                format!("v.{idx}"),
                v.as_tensor()
                    .detach()
                    .to_dtype(DType::F32)?
                    .to_device(&Device::Cpu)?,
            );
        }
        hanzo_ml::safetensors::save(&opt_tensors, tmp.join(QAT_CKPT_OPTIM_FILE))?;

        let state_txt = serde_json::to_string_pretty(state)?;
        fs::write(tmp.join(QAT_CKPT_STATE_FILE), state_txt)?;
        Ok(())
    };

    if let Err(err) = write_all() {
        let _ = fs::remove_dir_all(&tmp);
        return Err(err);
    }

    if dir.exists() {
        let _ = fs::remove_dir_all(&bak);
        fs::rename(dir, &bak)?;
        if let Err(err) = fs::rename(&tmp, dir) {
            let _ = fs::rename(&bak, dir);
            let _ = fs::remove_dir_all(&tmp);
            return Err(err.into());
        }
        let _ = fs::remove_dir_all(&bak);
    } else {
        fs::rename(&tmp, dir)?;
    }
    Ok(())
}

fn load_qat_resume_checkpoint(
    dir: &Path,
    expected: &QatCheckpointFingerprint,
    adapter: &Adapter,
    loop_vars: &[(String, Var)],
    m_buf: &[Var],
    v_buf: &[Var],
    dev: &Device,
) -> Result<QatCheckpointState> {
    let state_path = dir.join(QAT_CKPT_STATE_FILE);
    if !state_path.is_file() {
        bail!(
            "cannot resume: missing checkpoint state file {}",
            state_path.display()
        );
    }
    let raw = fs::read_to_string(&state_path)?;
    let state: QatCheckpointState = serde_json::from_str(&raw)?;
    if state.schema_version != QAT_CHECKPOINT_SCHEMA {
        bail!(
            "cannot resume: checkpoint schema '{}' != expected '{QAT_CHECKPOINT_SCHEMA}'",
            state.schema_version
        );
    }
    if !state.fingerprint.is_compatible_with(expected) {
        bail!(
            "cannot resume: checkpoint fingerprint mismatch\n  saved:    {:?}\n  expected: {:?}",
            state.fingerprint,
            expected
        );
    }
    let f32_tensors = hanzo_ml::safetensors::load(dir.join(QAT_CKPT_ADAPTERS_F32_FILE), dev)?;
    for (key, f) in &adapter.modules {
        let a = f32_tensors
            .get(&format!("{key}.lora_a"))
            .ok_or_else(|| anyhow::anyhow!("missing {key}.lora_a in resume checkpoint"))?;
        let b = f32_tensors
            .get(&format!("{key}.lora_b"))
            .ok_or_else(|| anyhow::anyhow!("missing {key}.lora_b in resume checkpoint"))?;
        f.a.set(&a.to_dtype(DType::F32)?)?;
        f.b.set(&b.to_dtype(DType::F32)?)?;
    }
    for (key, v) in loop_vars {
        let t = f32_tensors
            .get(&format!("loop.{key}"))
            .ok_or_else(|| anyhow::anyhow!("missing loop.{key} in resume checkpoint"))?;
        v.set(&t.to_dtype(DType::F32)?)?;
    }
    let opt_tensors = hanzo_ml::safetensors::load(dir.join(QAT_CKPT_OPTIM_FILE), dev)?;
    for (idx, (m, v)) in m_buf.iter().zip(v_buf).enumerate() {
        let mt = opt_tensors
            .get(&format!("m.{idx}"))
            .ok_or_else(|| anyhow::anyhow!("missing m.{idx} in optimizer checkpoint"))?;
        let vt = opt_tensors
            .get(&format!("v.{idx}"))
            .ok_or_else(|| anyhow::anyhow!("missing v.{idx} in optimizer checkpoint"))?;
        m.set(&mt.to_dtype(DType::F32)?)?;
        v.set(&vt.to_dtype(DType::F32)?)?;
    }
    Ok(state)
}

fn warm_start_adapter_from_path(adapter: &Adapter, path: &Path, dev: &Device) -> Result<usize> {
    let file = if path.is_dir() {
        let f32_ckpt = path.join(QAT_CKPT_ADAPTERS_F32_FILE);
        if f32_ckpt.is_file() {
            f32_ckpt
        } else {
            path.join(crate::models::zen7_lora::ADAPTER_FILE)
        }
    } else {
        path.to_path_buf()
    };
    if !file.is_file() {
        bail!("--init-adapter file not found: {}", file.display());
    }
    let tensors = hanzo_ml::safetensors::load(&file, dev)?;
    let mut loaded = 0usize;
    for (key, f) in &adapter.modules {
        let a = tensors
            .get(&format!("{key}.lora_a"))
            .or_else(|| tensors.get(&format!("{key}.a")));
        let b = tensors
            .get(&format!("{key}.lora_b"))
            .or_else(|| tensors.get(&format!("{key}.b")));
        if let (Some(a), Some(b)) = (a, b) {
            f.a.set(&a.to_dtype(DType::F32)?)?;
            f.b.set(&b.to_dtype(DType::F32)?)?;
            loaded += 1;
        }
    }
    if loaded == 0 {
        bail!(
            "--init-adapter {} matched 0 of {} adapted modules",
            file.display(),
            adapter.modules.len()
        );
    }
    Ok(loaded)
}

/// Core reusable QAT / SFT training step runner (used by both CLI `recover` and unit tests).
/// Defaults to [`DEFAULT_HEAD_CHUNK_TOKENS`] micro-chunking for activation-checkpointed head loss.
pub fn run_qat_training_loop(
    model: &ModelWeights,
    adapter: &Adapter,
    base_norms: &BTreeMap<String, f64>,
    routed_base_norms: &BTreeMap<String, Vec<f64>>,
    examples: &[LoadedTeacherExample],
    cfg: &QatLoopConfig,
) -> Result<QatRunMetrics> {
    run_qat_training_loop_with_head_chunk(
        model,
        adapter,
        base_norms,
        routed_base_norms,
        examples,
        cfg,
        DEFAULT_HEAD_CHUNK_TOKENS,
    )
}

/// Core reusable QAT / SFT training step runner with explicit `head_chunk_tokens` micro-chunking
/// for `head` + `lm_head` + loss backprop when `cfg.checkpoint == true`.
pub fn run_qat_training_loop_with_head_chunk(
    model: &ModelWeights,
    adapter: &Adapter,
    base_norms: &BTreeMap<String, f64>,
    routed_base_norms: &BTreeMap<String, Vec<f64>>,
    examples: &[LoadedTeacherExample],
    cfg: &QatLoopConfig,
    head_chunk_tokens: usize,
) -> Result<QatRunMetrics> {
    let extras = QatRunExtras {
        head_chunk_tokens,
        ..Default::default()
    };
    run_qat_training_loop_with_extras(
        model,
        adapter,
        base_norms,
        routed_base_norms,
        examples,
        cfg,
        &extras,
    )
}

fn require_dense_norm(norms: &BTreeMap<String, f64>, key: &str, kind: &str) -> Result<f64> {
    norms
        .get(key)
        .copied()
        .filter(|n| n.is_finite() && *n > 0.0)
        .with_context(|| format!("missing or invalid {kind} base norm for {key}"))
}

fn require_routed_norms<'a>(
    norms: &'a BTreeMap<String, Vec<f64>>,
    key: &str,
    count: usize,
) -> Result<&'a [f64]> {
    norms
        .get(key)
        .filter(|v| v.len() == count && v.iter().all(|n| n.is_finite() && *n > 0.0))
        .map(Vec::as_slice)
        .with_context(|| format!("missing or invalid routed Frobenius base norms for {key}"))
}

/// Unified QAT / SFT / GRPO-RLVR / recurrent-loop BPTT training loop supporting:
/// - Standard Logit-KL + CE QAT (dense + routed-STE)
/// - Full-model BF16 GRPO-RLVR (signed advantage PPO-clip + Schulman K3 KL)
/// - Multi-pass recurrent latent loop BPTT (`--train-loop-passes 2..=9`, `loop_vars`)
/// - Resumable F32 checkpoints (`--resume`, `--save-every`, `--finish-at-step`, SIGTERM/SIGINT)
pub fn run_qat_training_loop_with_extras(
    model: &ModelWeights,
    adapter: &Adapter,
    base_norms: &BTreeMap<String, f64>,
    routed_base_norms: &BTreeMap<String, Vec<f64>>,
    examples: &[LoadedTeacherExample],
    cfg: &QatLoopConfig,
    extras: &QatRunExtras<'_>,
) -> Result<QatRunMetrics> {
    // Validate every enabled bound before a resume or optimizer step can mutate the adapter.
    for cap in [cfg.max_rel_frob, cfg.routed_max_rel_frob, extras.unified.max_rel_spec] {
        if !cap.is_finite() || cap < 0.0 {
            bail!("trust-region caps must be finite and non-negative");
        }
    }
    for (key, factors) in &adapter.modules {
        if let Some(count) = factors.experts() {
            if cfg.routed_max_rel_frob > 0.0 {
                require_routed_norms(routed_base_norms, key, count)?;
            }
            continue;
        }
        if cfg.max_rel_frob > 0.0 {
            require_dense_norm(base_norms, key, "Frobenius")?;
        }
        if extras.unified.max_rel_spec > 0.0 {
            let norms = extras.base_spec_norms.context("missing spectral base norms")?;
            require_dense_norm(norms, key, "spectral")?;
        }
    }

    struct ParamEntry {
        var: Var,
        is_routed: bool,
        is_kl_only: bool,
    }

    let mut entries: Vec<ParamEntry> =
        Vec::with_capacity(adapter.modules.len() * 2 + extras.loop_vars.len());
    for (key, f) in &adapter.modules {
        let is_routed = f.experts().is_some() || key.contains("switch_mlp");
        let layer = parse_module_layer(key);
        let is_kl_only = cfg
            .kl_only_layers
            .as_ref()
            .is_some_and(|range| layer.is_some_and(|l| range.contains(&l)));
        entries.push(ParamEntry {
            var: f.a.clone(),
            is_routed,
            is_kl_only,
        });
        entries.push(ParamEntry {
            var: f.b.clone(),
            is_routed,
            is_kl_only,
        });
    }
    for (_name, var) in extras.loop_vars {
        entries.push(ParamEntry {
            var: var.clone(),
            is_routed: false,
            is_kl_only: false,
        });
    }
    if entries.is_empty() {
        bail!("adapter has 0 trainable parameters — check --layers / --attention / --shared / --train-loop-passes flags");
    }
    let vars: Vec<Var> = entries.iter().map(|e| e.var.clone()).collect();
    let dev = vars[0].device().clone();
    let mut m_buf: Vec<Var> = Vec::with_capacity(vars.len());
    let mut v_buf: Vec<Var> = Vec::with_capacity(vars.len());
    for var in &vars {
        m_buf.push(Var::zeros(var.shape(), var.dtype(), var.device())?);
        v_buf.push(Var::zeros(var.shape(), var.dtype(), var.device())?);
    }
    let adam_params = ParamsAdamW {
        lr: cfg.dense_schedule.rate(0),
        weight_decay: cfg.weight_decay,
        ..Default::default()
    };

    let n = examples.len();
    let bs = cfg.batch_size.max(1).min(n);
    let example_lengths: Vec<usize> = examples.iter().map(|e| e.example.ids.len()).collect();
    let mut rng_state = cfg.seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut order = build_epoch_order(&example_lengths, bs, extras.length_bucket, &mut rng_state);

    let mut cursor = 0usize;
    let mut start_step = 0usize;
    let mut initial_total_loss = 0.0f64;
    let mut initial_ce_loss = 0.0f64;
    let mut initial_kl_loss = 0.0f64;
    let mut final_total_loss = 0.0f64;
    let mut final_ce_loss = 0.0f64;
    let mut final_kl_loss = 0.0f64;
    let mut final_rlvr_clip_frac = 0.0f64;
    let mut final_l2_drift_loss = 0.0f64;
    let mut total_dense_clamps = 0usize;
    let mut total_routed_clamps = 0usize;
    let mut total_spectral_clamps = 0usize;
    let mut kl_only_steps_applied = 0usize;
    let mut kl_only_steps_skipped = 0usize;
    let mut skipped_nan_steps = 0usize;
    let mut skipped_guard_steps = 0usize;
    let mut prior_elapsed_secs = 0.0f64;
    let mut loop_passes_executed_sum = 0usize;
    let mut loop_forward_count = 0usize;

    // Unified objective telemetry accumulators (per-family loss, gradient conflict, RLVR entropy, early stop).
    let has_mixed_task_and_anchor = examples.iter().any(|e| e.meta.kl_lock)
        && examples.iter().any(|e| !e.meta.kl_lock);
    let mut fam_acc: BTreeMap<String, (usize, f64, f64, f64, f64, f64, f64)> = BTreeMap::new(); // (count, init, final, sum_tot, sum_ce, sum_kl, sum_ent)
    let mut gc_steps = 0usize;
    let mut gc_sum = 0.0f64;
    let mut gc_min = f64::INFINITY;
    let mut gc_max = f64::NEG_INFINITY;
    let mut gc_conflicts = 0usize;
    let mut gc_projected = 0usize;
    let mut initial_policy_entropy: Option<f64> = None;
    let mut final_policy_entropy = 0.0f64;
    let mut min_policy_entropy = f64::INFINITY;
    let mut entropy_sum = 0.0f64;
    let mut entropy_cnt = 0usize;
    let mut max_kl_observed = 0.0f64;
    let mut ema_loss: Option<f64> = None;
    let mut best_window_loss = f64::INFINITY;
    let mut no_improve_windows = 0usize;
    let mut early_stopped = false;
    let mut early_stop_reason: Option<String> = None;

    if let Some(opts) = extras.checkpoint_opts {
        if opts.resume {
            let restored = load_qat_resume_checkpoint(
                &opts.checkpoint_dir,
                &opts.fingerprint,
                adapter,
                extras.loop_vars,
                &m_buf,
                &v_buf,
                &dev,
            )?;
            start_step = restored.step_completed.min(cfg.steps);
            rng_state = restored.rng_state;
            order = restored.order;
            cursor = restored.cursor;
            initial_total_loss = restored.initial_total_loss;
            initial_ce_loss = restored.initial_ce_loss;
            initial_kl_loss = restored.initial_kl_loss;
            final_total_loss = restored.final_total_loss;
            final_ce_loss = restored.final_ce_loss;
            final_kl_loss = restored.final_kl_loss;
            total_dense_clamps = restored.total_dense_clamps;
            total_routed_clamps = restored.total_routed_clamps;
            kl_only_steps_applied = restored.kl_only_steps_applied;
            kl_only_steps_skipped = restored.kl_only_steps_skipped;
            skipped_nan_steps = restored.skipped_nan_steps;
            prior_elapsed_secs = restored.prior_elapsed_secs;
            eprintln!(
                "[zen7-qat recover] resumed from step {start_step}/{} (elapsed={prior_elapsed_secs:.1}s, total_loss={final_total_loss:.4}, skipped_nan_steps={skipped_nan_steps})",
                cfg.steps
            );
        }
    }

    #[cfg(unix)]
    let _sig_guard = extras.checkpoint_opts.map(|_| StopSignalGuard::install());
    let t_start = Instant::now();
    let head_chunk_tokens = extras.head_chunk_tokens;
    let active_loop_passes = extras.loop_passes.max(1);
    let use_looped_forward = active_loop_passes > 1 && model.active_loop_passes() > 1;
    let mut steps_executed = start_step;

    for step in start_step..cfg.steps {
        let step_t0 = Instant::now();
        let mut sums: Vec<Option<Tensor>> = vec![None; vars.len()];
        let mut task_sums: Vec<Option<Tensor>> = if has_mixed_task_and_anchor {
            vec![None; vars.len()]
        } else {
            Vec::new()
        };
        let mut anchor_sums: Vec<Option<Tensor>> = if has_mixed_task_and_anchor {
            vec![None; vars.len()]
        } else {
            Vec::new()
        };
        let mut step_total = 0.0f64;
        let mut step_ce = 0.0f64;
        let mut step_kl = 0.0f64;
        let mut step_clip_frac = 0.0f64;
        let mut step_entropy_sum = 0.0f64;
        let mut step_entropy_cnt = 0usize;
        let mut batch_kl_examples = 0usize;
        let mut batch_task_examples = 0usize;
        let mut batch_anchor_examples = 0usize;
        let mut step_non_finite = false;

        for micro_idx in 0..bs {
            if cursor >= n {
                order =
                    build_epoch_order(&example_lengths, bs, extras.length_bucket, &mut rng_state);
                cursor = 0;
            }
            let ex = &examples[order[cursor]];
            cursor += 1;

            let eff_ex_kl = effective_kl_weight(
                cfg.kl_beta,
                extras.unified.sft_kl_beta,
                extras.unified.retention_weight,
                ex.meta.use_kl,
                ex.meta.kl_lock,
            );
            let ex_has_kl = eff_ex_kl > 0.0;
            if ex_has_kl {
                batch_kl_examples += 1;
            }
            if ex.meta.kl_lock {
                batch_anchor_examples += 1;
            } else {
                batch_task_examples += 1;
            }

            let ce_cell = std::cell::Cell::new(0.0f64);
            let kl_cell = std::cell::Cell::new(0.0f64);
            let clip_cell = std::cell::Cell::new(0.0f64);
            let ent_cell = std::cell::Cell::new(0.0f64);

            let (loss_t, found): (Tensor, Vec<Option<Tensor>>) = if model.start_layer() > 0 {
                let h_in = ex.load_hidden_state(&dev).with_context(|| {
                    format!(
                        "FAIL-CLOSED: partial-layer model (start_layer={}) requires cached hidden state for example '{}'",
                        model.start_layer(),
                        ex.meta.id
                    )
                })?;
                let res = if cfg.checkpoint {
                    model.checkpointed_grads_from_hidden_with_cotangent(
                        &h_in,
                        &vars,
                        |m, x_last| {
                            let (loss, cotangent, ce_v, kl_v, cf_v, ent_v) =
                                qat_chunked_head_loss_and_cotangent_unified(
                                    m,
                                    x_last,
                                    ex,
                                    cfg.ce_weight,
                                    cfg.kl_beta,
                                    cfg.kl_temp,
                                    head_chunk_tokens,
                                    extras.rlvr,
                                    &extras.unified,
                                )?;
                            ce_cell.set(ce_v);
                            kl_cell.set(kl_v);
                            clip_cell.set(cf_v);
                            ent_cell.set(ent_v);
                            Ok((loss, cotangent))
                        },
                    )?
                } else {
                    let logits = model.forward_train_from_hidden(&h_in)?;
                    let (loss, ce_v, kl_v, cf_v, ent_v) = qat_example_loss_unified(
                        &logits,
                        ex,
                        cfg.ce_weight,
                        cfg.kl_beta,
                        cfg.kl_temp,
                        extras.rlvr,
                        &extras.unified,
                    )?;
                    ce_cell.set(ce_v);
                    kl_cell.set(kl_v);
                    clip_cell.set(cf_v);
                    ent_cell.set(ent_v);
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
                if cfg.checkpoint && !use_looped_forward {
                    model.checkpointed_grads_with_cotangent(&ids_t, &vars, |m, x_last| {
                        let (loss, cotangent, ce_v, kl_v, cf_v, ent_v) =
                            qat_chunked_head_loss_and_cotangent_unified(
                                m,
                                x_last,
                                ex,
                                cfg.ce_weight,
                                cfg.kl_beta,
                                cfg.kl_temp,
                                head_chunk_tokens,
                                extras.rlvr,
                                &extras.unified,
                            )?;
                        ce_cell.set(ce_v);
                        kl_cell.set(kl_v);
                        clip_cell.set(cf_v);
                        ent_cell.set(ent_v);
                        Ok((loss, cotangent))
                    })?
                } else {
                    let logits = if use_looped_forward {
                        crate::recurrence::begin_step_observation_with_mode(
                            extras.loop_mode == LoopMode::Adaptive,
                            extras.loop_mode,
                        );
                        let res = model.forward_train_with_passes(&ids_t, active_loop_passes);
                        let trace = crate::recurrence::take_step_trace();
                        let logits = res?;
                        let executed = trace
                            .map(|t| t.passes_executed)
                            .unwrap_or(active_loop_passes);
                        loop_passes_executed_sum += executed;
                        loop_forward_count += 1;
                        logits
                    } else {
                        model.forward_train(&ids_t)?
                    };
                    let (loss, ce_v, kl_v, cf_v, ent_v) = qat_example_loss_unified(
                        &logits,
                        ex,
                        cfg.ce_weight,
                        cfg.kl_beta,
                        cfg.kl_temp,
                        extras.rlvr,
                        &extras.unified,
                    )?;
                    ce_cell.set(ce_v);
                    kl_cell.set(kl_v);
                    clip_cell.set(cf_v);
                    ent_cell.set(ent_v);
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
                step_non_finite = true;
                step_total = lv;
                // Zero accumulated gradients immediately, advance cursor through the remaining
                // slots of this microbatch to preserve bucket alignment, and skip this step.
                for slot in &mut sums {
                    *slot = None;
                }
                for _ in (micro_idx + 1)..bs {
                    if cursor >= n {
                        order = build_epoch_order(
                            &example_lengths,
                            bs,
                            extras.length_bucket,
                            &mut rng_state,
                        );
                        cursor = 0;
                    }
                    cursor += 1;
                }
                dev.synchronize()?;
                break;
            }
            let ce_v = ce_cell.get();
            let kl_v = kl_cell.get();
            let cf_v = clip_cell.get();
            let ent_v = ent_cell.get();
            step_total += lv;
            step_ce += ce_v;
            step_kl += kl_v;
            step_clip_frac += cf_v;
            if ex.rlvr.is_some() && ent_v.is_finite() {
                step_entropy_sum += ent_v;
                step_entropy_cnt += 1;
            }
            let fe = fam_acc
                .entry(ex.meta.category.clone())
                .or_insert((0, lv, lv, 0.0, 0.0, 0.0, 0.0));
            fe.0 += 1;
            fe.2 = lv;
            fe.3 += lv;
            fe.4 += ce_v;
            fe.5 += kl_v;
            fe.6 += ent_v;

            for (idx, ((dst, entry), src)) in
                sums.iter_mut().zip(&entries).zip(found).enumerate()
            {
                // Selective per-layer teacher-KL-only mask: parameters inside `--kl-only-layers`
                // strictly ignore gradients from CE-only / RLVR (`use_kl = false`) examples.
                if entry.is_kl_only && !ex_has_kl {
                    continue;
                }
                if let Some(g) = src {
                    let gf = g.to_dtype(DType::F32)?;
                    if has_mixed_task_and_anchor {
                        let bucket = if ex.meta.kl_lock {
                            &mut anchor_sums[idx]
                        } else {
                            &mut task_sums[idx]
                        };
                        *bucket = Some(match bucket.take() {
                            Some(acc) => (acc + &gf)?,
                            None => gf.clone(),
                        });
                    }
                    *dst = Some(match dst.take() {
                        Some(acc) => (acc + gf)?,
                        None => gf,
                    });
                }
            }
            dev.synchronize()?;
        }

        let inv_bs = 1.0 / (bs as f64);
        let inv_kl_bs = if batch_kl_examples > 0 {
            1.0 / (batch_kl_examples as f64)
        } else {
            0.0
        };
        if !step_non_finite {
            step_total *= inv_bs;
            step_ce *= inv_bs;
            step_kl *= inv_bs;
            step_clip_frac *= inv_bs;
            if step_kl > max_kl_observed {
                max_kl_observed = step_kl;
            }
        }
        let step_entropy = if step_entropy_cnt > 0 {
            Some(step_entropy_sum / (step_entropy_cnt as f64))
        } else {
            None
        };
        if let Some(ent) = step_entropy {
            if initial_policy_entropy.is_none() {
                initial_policy_entropy = Some(ent);
            }
            final_policy_entropy = ent;
            if ent < min_policy_entropy {
                min_policy_entropy = ent;
            }
            entropy_sum += ent;
            entropy_cnt += 1;
        }

        // Measure task-vs-retention gradient cosine similarity (and optionally apply PCGrad).
        if !step_non_finite
            && has_mixed_task_and_anchor
            && batch_task_examples > 0
            && batch_anchor_examples > 0
        {
            if let Ok((Some(cos), projected)) = compute_grad_cosine_and_optional_pcgrad(
                &mut task_sums,
                &anchor_sums,
                extras.unified.project_conflicting_grads,
            ) {
                gc_steps += 1;
                gc_sum += cos;
                if cos < gc_min {
                    gc_min = cos;
                }
                if cos > gc_max {
                    gc_max = cos;
                }
                if cos < 0.0 {
                    gc_conflicts += 1;
                }
                if projected {
                    gc_projected += 1;
                    // Recombine projected task gradients + anchor gradients into `sums`.
                    for idx in 0..sums.len() {
                        sums[idx] = match (task_sums[idx].take(), anchor_sums[idx].take()) {
                            (Some(t), Some(a)) => Some((t + a)?),
                            (Some(t), None) => Some(t),
                            (None, Some(a)) => Some(a),
                            (None, None) => None,
                        };
                    }
                }
            }
        }

        // Add exact zero-materialization L2 weight-drift regularization `lambda_reg * sum ||scale * B @ A||_F^2`.
        let mut step_l2_reg = 0.0f64;
        let l2_reg_grads = if !step_non_finite && extras.unified.l2_drift_lambda > 0.0 {
            let (reg_loss, reg_g) =
                compute_l2_drift_penalty_and_grads(adapter, extras.unified.l2_drift_lambda)?;
            step_l2_reg = reg_loss;
            step_total += reg_loss;
            reg_g
        } else {
            Vec::new()
        };

        let mut grads: Vec<Option<Tensor>> = Vec::with_capacity(vars.len());
        let mut sq_norm = 0.0f64;
        if !step_non_finite {
            for (var_idx, (sum, entry)) in sums.into_iter().zip(&entries).enumerate() {
                if entry.is_kl_only && batch_kl_examples == 0 {
                    // Pure CE-only/RLVR batch: keep `kl_only_layers` parameters bit-for-bit untouched
                    // (skip AdamW so neither weight decay nor prior momentum drifts them).
                    grads.push(None);
                    continue;
                }
                let denom = if entry.is_kl_only { inv_kl_bs } else { inv_bs };
                let mut g = match sum {
                    Some(s) => (s * denom)?,
                    None => Tensor::zeros(entry.var.shape(), DType::F32, entry.var.device())?,
                };
                // Adapter variables occupy indices 0..(2 * adapter.modules.len()) as (A, B) pairs.
                if !l2_reg_grads.is_empty() && var_idx < l2_reg_grads.len() * 2 {
                    let mod_idx = var_idx / 2;
                    let reg_t = if var_idx % 2 == 0 {
                        &l2_reg_grads[mod_idx].0
                    } else {
                        &l2_reg_grads[mod_idx].1
                    };
                    g = (g + reg_t)?;
                }
                sq_norm += g.sqr()?.sum_all()?.to_scalar::<f32>()? as f64;
                grads.push(Some(g));
            }
        }
        let grad_norm = if step_non_finite {
            f64::NAN
        } else {
            sq_norm.sqrt()
        };

        let completed = step + 1;
        steps_executed = completed;

        let kl_drift_tripped = !step_non_finite
            && extras.unified.max_kl_drift > 0.0
            && step_kl > extras.unified.max_kl_drift;
        let entropy_floor_tripped = !step_non_finite
            && extras.unified.min_entropy > 0.0
            && step_entropy.is_some_and(|e| e < extras.unified.min_entropy);

        if step_non_finite || !check_step_finite(step_total, grad_norm) {
            skipped_nan_steps += 1;
            drop(grads);
            eprintln!(
                "[zen7-qat WARN] step {:>4}/{}: non-finite loss/grad detected (loss={step_total:.4}, gnorm={grad_norm:.4}) — zeroing grads, skipping optimizer update (skipped_nan_steps={skipped_nan_steps}, {:.2}s)",
                completed,
                cfg.steps,
                step_t0.elapsed().as_secs_f64(),
            );
        } else if kl_drift_tripped || entropy_floor_tripped {
            skipped_guard_steps += 1;
            drop(grads);
            eprintln!(
                "[zen7-qat GUARD] step {:>4}/{}: safety guard tripped (kl={step_kl:.4}, max_kl={}, entropy={:?}, min_ent={}) — skipping update (skipped_guard_steps={skipped_guard_steps})",
                completed,
                cfg.steps,
                extras.unified.max_kl_drift,
                step_entropy,
                extras.unified.min_entropy,
            );
        } else {
            let shrink = if cfg.clip > 0.0 && grad_norm > cfg.clip {
                cfg.clip / grad_norm
            } else {
                1.0
            };

            let dense_rate = cfg.dense_schedule.rate(step);
            let routed_rate = cfg.routed_schedule.rate(step);
            let step_i32 = completed.saturating_sub(skipped_nan_steps).max(1) as i32;
            if cfg.kl_only_layers.is_some() {
                if batch_kl_examples > 0 {
                    kl_only_steps_applied += 1;
                } else {
                    kl_only_steps_skipped += 1;
                }
            }
            let kl_step_i32 = kl_only_steps_applied.max(1) as i32;

            let make_upd = |lr: f64, t_step: i32| Update {
                lr,
                beta1: adam_params.beta1,
                beta2: adam_params.beta2,
                eps: adam_params.eps,
                weight_decay: adam_params.weight_decay,
                scale_m: 1.0 / (1.0 - adam_params.beta1.powi(t_step)),
                scale_v: 1.0 / (1.0 - adam_params.beta2.powi(t_step)),
                grad_scale: shrink,
            };
            let upd_dense = make_upd(dense_rate, step_i32);
            let upd_routed = make_upd(routed_rate, step_i32);
            let upd_dense_kl = make_upd(dense_rate, kl_step_i32);
            let upd_routed_kl = make_upd(routed_rate, kl_step_i32);

            for (((entry, g_opt), m), v) in entries
                .iter()
                .zip(&grads)
                .zip(&m_buf)
                .zip(&v_buf)
            {
                let Some(g) = g_opt else {
                    continue;
                };
                let upd = match (entry.is_routed, entry.is_kl_only) {
                    (false, false) => &upd_dense,
                    (true, false) => &upd_routed,
                    (false, true) => &upd_dense_kl,
                    (true, true) => &upd_routed_kl,
                };
                adamw(&entry.var, g, m, v, upd)?;
            }
            dev.synchronize()?;

            let (dense_clamps, routed_clamps) = clamp_adapter_trust_region(
                adapter,
                base_norms,
                routed_base_norms,
                cfg.max_rel_frob,
                cfg.routed_max_rel_frob,
            )?;
            let spec_clamps = if let Some(bspec) = extras.base_spec_norms {
                clamp_adapter_spectral_trust_region(adapter, bspec, extras.unified.max_rel_spec)?
            } else {
                0
            };
            dev.synchronize()?;
            total_dense_clamps += dense_clamps;
            total_routed_clamps += routed_clamps;
            total_spectral_clamps += spec_clamps;

            if step == 0 || (initial_total_loss == 0.0 && skipped_nan_steps == step) {
                initial_total_loss = step_total;
                initial_ce_loss = step_ce;
                initial_kl_loss = step_kl;
            }
            final_total_loss = step_total;
            final_ce_loss = step_ce;
            final_kl_loss = step_kl;
            final_rlvr_clip_frac = step_clip_frac;
            final_l2_drift_loss = step_l2_reg;

            let cur_ema = match ema_loss {
                Some(prev) => 0.8 * prev + 0.2 * step_total,
                None => step_total,
            };
            ema_loss = Some(cur_ema);

            if step == 0 || completed % 10 == 0 || completed == cfg.steps {
                eprintln!(
                    "[zen7-qat recover] step {:>4}/{} total={:.4} ce/ppo={:.4} kl/k3={:.4} l2_reg={:.4} clip_f={:.3} gnorm={:.3} lr={:.2e} routed_lr={:.2e} clamps={} (dense={}, routed={}) nan_skips={} ({:.2}s)",
                    completed,
                    cfg.steps,
                    step_total,
                    step_ce,
                    step_kl,
                    step_l2_reg,
                    step_clip_frac,
                    grad_norm,
                    dense_rate,
                    routed_rate,
                    dense_clamps + routed_clamps,
                    dense_clamps,
                    routed_clamps,
                    skipped_nan_steps,
                    step_t0.elapsed().as_secs_f64()
                );
            }

            if extras.unified.early_stop_patience > 0
                && completed > cfg.dense_schedule.warmup
                && completed % 10 == 0
            {
                if cur_ema + extras.unified.early_stop_min_delta < best_window_loss {
                    best_window_loss = cur_ema;
                    no_improve_windows = 0;
                } else {
                    no_improve_windows += 1;
                    if no_improve_windows >= extras.unified.early_stop_patience {
                        early_stopped = true;
                        early_stop_reason = Some(format!(
                            "ema_loss_plateau(patience={}, best={:.5}, cur={:.5})",
                            extras.unified.early_stop_patience, best_window_loss, cur_ema
                        ));
                    }
                }
            }
        }

        let early_finish = extras
            .checkpoint_opts
            .and_then(|opts| opts.finish_at_step)
            .is_some_and(|target| completed >= target);
        let pause_requested = extras
            .external_stop
            .is_some_and(|f| f.load(Ordering::Acquire))
            || QAT_STOP_REQUESTED.load(Ordering::Acquire);
        if let Some(opts) = extras.checkpoint_opts {
            let need_periodic = opts.save_every > 0
                && completed % opts.save_every == 0
                && completed < cfg.steps
                && !early_finish;
            if (pause_requested && completed < cfg.steps && !early_finish) || need_periodic {
                let ckpt_state = QatCheckpointState {
                    schema_version: QAT_CHECKPOINT_SCHEMA.to_string(),
                    fingerprint: opts.fingerprint.clone(),
                    step_completed: completed,
                    rng_state,
                    order: order.clone(),
                    cursor,
                    initial_total_loss,
                    initial_ce_loss,
                    initial_kl_loss,
                    final_total_loss,
                    final_ce_loss,
                    final_kl_loss,
                    total_dense_clamps,
                    total_routed_clamps,
                    kl_only_steps_applied,
                    kl_only_steps_skipped,
                    skipped_nan_steps,
                    prior_elapsed_secs: prior_elapsed_secs + t_start.elapsed().as_secs_f64(),
                };
                save_qat_resume_checkpoint(
                    &opts.checkpoint_dir,
                    adapter,
                    extras.loop_vars,
                    &m_buf,
                    &v_buf,
                    &ckpt_state,
                    &opts.base_label,
                )?;
                if pause_requested {
                    return Err(QatPausedError {
                        step_completed: completed,
                        total_steps: cfg.steps,
                        checkpoint_dir: opts.checkpoint_dir.clone(),
                    }
                    .into());
                }
            }
        }
        if early_finish {
            eprintln!(
                "[zen7-qat recover] reached --finish-at-step {completed}/{}; completing cleanly",
                cfg.steps
            );
            break;
        }
        if early_stopped {
            eprintln!(
                "[zen7-qat recover] early stopping at step {completed}/{}: {}",
                cfg.steps,
                early_stop_reason.as_deref().unwrap_or("plateau")
            );
            break;
        }
    }

    if steps_executed > 0 && skipped_nan_steps >= steps_executed {
        bail!(
            "FAIL-CLOSED: all {steps_executed} training step(s) produced non-finite loss/grad (skipped_nan_steps={skipped_nan_steps}); aborting rather than exiting 0 with zero parameter updates"
        );
    }

    let mean_loop_passes = if loop_forward_count > 0 {
        (loop_passes_executed_sum as f64) / (loop_forward_count as f64)
    } else {
        1.0
    };

    let family_metrics: BTreeMap<String, FamilyLossMetrics> = fam_acc
        .into_iter()
        .map(|(cat, (cnt, init_l, fin_l, sum_tot, sum_ce, sum_kl, sum_ent))| {
            let inv = 1.0 / (cnt.max(1) as f64);
            (
                cat,
                FamilyLossMetrics {
                    count: cnt,
                    initial_loss: init_l,
                    final_loss: fin_l,
                    mean_loss: sum_tot * inv,
                    mean_ce_or_ppo: sum_ce * inv,
                    mean_kl_or_k3: sum_kl * inv,
                    mean_entropy: sum_ent * inv,
                },
            )
        })
        .collect();
    let grad_conflict = GradConflictMetrics {
        steps_measured: gc_steps,
        mean_cosine: if gc_steps > 0 {
            gc_sum / (gc_steps as f64)
        } else {
            0.0
        },
        min_cosine: if gc_steps > 0 { gc_min } else { 0.0 },
        max_cosine: if gc_steps > 0 { gc_max } else { 0.0 },
        conflict_steps: gc_conflicts,
        conflict_fraction: if gc_steps > 0 {
            (gc_conflicts as f64) / (gc_steps as f64)
        } else {
            0.0
        },
        projected_steps: gc_projected,
    };
    let update_receipt = compute_update_diff_receipt_with_spec(
        adapter,
        base_norms,
        extras.base_spec_norms,
        routed_base_norms,
    )?;

    Ok(QatRunMetrics {
        steps: steps_executed,
        initial_total_loss,
        initial_ce_loss,
        initial_kl_loss,
        final_total_loss,
        final_ce_loss,
        final_kl_loss,
        final_l2_drift_loss,
        final_rlvr_clip_frac,
        initial_policy_entropy: initial_policy_entropy.unwrap_or(0.0),
        final_policy_entropy,
        min_policy_entropy: if entropy_cnt > 0 {
            min_policy_entropy
        } else {
            0.0
        },
        mean_policy_entropy: if entropy_cnt > 0 {
            entropy_sum / (entropy_cnt as f64)
        } else {
            0.0
        },
        max_kl_observed,
        mean_loop_passes_executed: mean_loop_passes,
        total_trust_region_clamps: total_dense_clamps + total_routed_clamps + total_spectral_clamps,
        dense_trust_region_clamps: total_dense_clamps,
        routed_trust_region_clamps: total_routed_clamps,
        spectral_trust_region_clamps: total_spectral_clamps,
        peak_lr: cfg.dense_schedule.peak,
        peak_routed_lr: cfg.routed_schedule.peak,
        kl_only_steps_applied,
        kl_only_steps_skipped,
        skipped_nan_steps,
        skipped_guard_steps,
        early_stopped,
        early_stop_reason,
        family_metrics,
        grad_conflict,
        update_receipt,
        elapsed_secs: prior_elapsed_secs + t_start.elapsed().as_secs_f64(),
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
    #[serde(default)]
    pub final_l2_drift_loss: f64,
    #[serde(default)]
    pub final_rlvr_clip_frac: f64,
    #[serde(default)]
    pub initial_policy_entropy: f64,
    #[serde(default)]
    pub final_policy_entropy: f64,
    #[serde(default)]
    pub min_policy_entropy: f64,
    #[serde(default)]
    pub mean_policy_entropy: f64,
    #[serde(default)]
    pub max_kl_observed: f64,
    #[serde(default = "default_one_f64")]
    pub mean_loop_passes_executed: f64,
    pub total_trust_region_clamps: usize,
    pub dense_trust_region_clamps: usize,
    pub routed_trust_region_clamps: usize,
    #[serde(default)]
    pub spectral_trust_region_clamps: usize,
    pub peak_lr: f64,
    pub peak_routed_lr: f64,
    pub kl_only_steps_applied: usize,
    pub kl_only_steps_skipped: usize,
    #[serde(default)]
    pub skipped_nan_steps: usize,
    #[serde(default)]
    pub skipped_guard_steps: usize,
    #[serde(default)]
    pub early_stopped: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub early_stop_reason: Option<String>,
    #[serde(default)]
    pub family_metrics: BTreeMap<String, FamilyLossMetrics>,
    #[serde(default)]
    pub grad_conflict: GradConflictMetrics,
    #[serde(default)]
    pub update_receipt: UpdateDiffReceipt,
    pub elapsed_secs: f64,
}

fn default_one_f64() -> f64 {
    1.0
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
                // This diagnostic measures NLL even on anchors. It never updates parameters.
                let ce_val = (sft_loss(&logits, &ex.example)? / ex.target_positions.len().max(1) as f64)?
                    .to_scalar::<f32>()? as f64;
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
        initial_total_loss,
        initial_ce_loss,
        initial_kl_loss,
        final_total_loss,
        final_ce_loss,
        final_kl_loss,
        final_l2_drift_loss: 0.0,
        final_rlvr_clip_frac: 0.0,
        initial_policy_entropy: 0.0,
        final_policy_entropy: 0.0,
        min_policy_entropy: 0.0,
        mean_policy_entropy: 0.0,
        max_kl_observed: 0.0,
        mean_loop_passes_executed: 1.0,
        total_trust_region_clamps: 0,
        dense_trust_region_clamps: 0,
        routed_trust_region_clamps: 0,
        spectral_trust_region_clamps: 0,
        peak_lr: schedule.peak,
        peak_routed_lr: schedule.peak,
        kl_only_steps_applied: 0,
        kl_only_steps_skipped: 0,
        skipped_nan_steps: 0,
        skipped_guard_steps: 0,
        early_stopped: false,
        early_stop_reason: None,
        family_metrics: BTreeMap::new(),
        grad_conflict: GradConflictMetrics::default(),
        update_receipt: UpdateDiffReceipt::default(),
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

    let teacher_cache = args
        .teacher_cache
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("missing --teacher-cache"))?;
    let examples = load_teacher_cache_for_start_layer(teacher_cache, args.from_hidden_layer)?;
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

pub fn run_grpo_rlvr(args: &GrpoRlvrArgs) -> Result<()> {
    let mut recover = args.recover.clone();
    recover.sft_jsonl = Some(args.rollouts.clone());
    if recover.rlvr_advantage_field.is_none() {
        recover.rlvr_advantage_field = Some(args.advantage_field.clone());
    }
    run_recover(&recover)
}

pub fn run_recover(args: &RecoverArgs) -> Result<()> {
    if args.export_growth_children.is_some() && args.growth_pilot.is_none() {
        bail!("FAIL-CLOSED: --export-growth-children requires --growth-pilot <PILOT_DIR>");
    }
    if args.growth_pilot.is_some() {
        return run_recover_growth_pilot(args);
    }
    let loop_mode = validate_train_loop_args(
        args.train_loop_passes,
        &args.loop_mode,
        args.from_hidden_layer,
    )?;
    if let Some(target) = args.finish_at_step {
        if target == 0 || target > args.steps {
            bail!("--finish-at-step ({target}) must be in 1..={}", args.steps);
        }
    }
    if !args.rlvr_clip_eps.is_finite() || args.rlvr_clip_eps < 0.0 {
        bail!("--rlvr-clip-eps must be finite >= 0, got {}", args.rlvr_clip_eps);
    }
    if !args.rlvr_kl_beta.is_finite() || args.rlvr_kl_beta < 0.0 {
        bail!("--rlvr-kl-beta must be finite >= 0, got {}", args.rlvr_kl_beta);
    }
    if args.rlvr_advantage_field.is_some() && args.sft_jsonl.is_none() {
        bail!("--rlvr-advantage-field requires --sft-jsonl <PATH> (or use `zen7-qat grpo-rlvr --rollouts <PATH>`)");
    }

    let t0 = Instant::now();
    let device = select_device(&args.device)?;
    let dtype = select_dtype(&args.dtype, &device)?;
    let (layers, layer_set) = parse_layer_spec(&args.layers)?;
    let start_layer = validate_from_hidden_layer_vs_range(args.from_hidden_layer, &layers)?;
    let routed_layer_parsed = args
        .routed_layers
        .as_deref()
        .map(parse_layer_spec)
        .transpose()?;
    let routed_layers = routed_layer_parsed.as_ref().map(|(r, _)| r.clone());
    let routed_layer_set = routed_layer_parsed.map(|(_, s)| s);
    let kl_only_layers = args
        .kl_only_layers
        .as_deref()
        .map(parse_layer_range)
        .transpose()?;
    let module_filter: Option<Vec<String>> = args.module_filter.as_deref().map(|csv| {
        csv.split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect()
    });
    if let Some(ref mf) = module_filter {
        if mf.is_empty() {
            bail!("--module-filter must contain at least one non-empty module suffix");
        }
    }
    if !args.l2_drift_lambda.is_finite() || args.l2_drift_lambda < 0.0 {
        bail!("--l2-drift-lambda must be finite >= 0, got {}", args.l2_drift_lambda);
    }
    if !args.rlvr_weight.is_finite() || args.rlvr_weight < 0.0 {
        bail!("--rlvr-weight must be finite >= 0, got {}", args.rlvr_weight);
    }
    if !args.retention_weight.is_finite() || args.retention_weight < 0.0 {
        bail!("--retention-weight must be finite >= 0, got {}", args.retention_weight);
    }
    if let Some(skb) = args.sft_kl_beta {
        if !skb.is_finite() || skb < 0.0 {
            bail!("--sft-kl-beta must be finite >= 0, got {skb}");
        }
    }
    let routed_ste = RoutedSteMode::parse(&args.routed_ste)?;
    if routed_ste.is_enabled() && !args.routed {
        bail!("--routed-ste {routed_ste} requires --routed true");
    }
    if args.teacher_cache.is_none() && args.sft_jsonl.is_none() {
        bail!("must specify either --teacher-cache <DIR> or --sft-jsonl <PATH>");
    }
    if start_layer > 0 && args.teacher_cache.is_none() {
        bail!(
            "--from-hidden-layer={start_layer} requires --teacher-cache with cached H_{} hidden states",
            start_layer - 1
        );
    }

    let pure_sft_mode = args.teacher_cache.is_none();
    let effective_kl_beta = if pure_sft_mode { 0.0 } else { args.kl_beta };
    let effective_ce_weight = if pure_sft_mode && args.ce_weight <= 0.0 {
        1.0
    } else {
        args.ce_weight
    };
    let effective_routed_lr = args.routed_lr.unwrap_or(args.lr);
    let effective_routed_max_rel_frob = args.routed_max_rel_frob.unwrap_or(args.max_rel_frob);

    let mut examples: Vec<LoadedTeacherExample> = Vec::new();
    let mut sample_weights: BTreeMap<usize, f64> = BTreeMap::new();
    if let Some(ref tc) = args.teacher_cache {
        let (tc_examples, tc_weights) =
            load_teacher_cache_with_weights(tc, args.from_hidden_layer)?;
        // Refuse invalid anchors before loading large student weights or taking any optimizer step.
        let objective = UnifiedObjectiveConfig {
            sample_weights: tc_weights,
            retention_weight: args.retention_weight,
            ..Default::default()
        };
        for ex in &tc_examples {
            checked_row_weight(ex, effective_kl_beta, &objective)?;
        }
        examples.extend(tc_examples);
        sample_weights.extend(objective.sample_weights);
    }
    if let Some(ref sft_path) = args.sft_jsonl {
        let tokenizer = load_tokenizer(&args.student, args.tokenizer.as_deref())?;
        let stop_tok = tokenizer.token_to_id("<|im_end|>").unwrap_or(248044);
        let sft_examples = load_sft_jsonl_examples_with_rlvr(
            sft_path,
            &tokenizer,
            stop_tok,
            args.max_seq_len,
            args.rlvr_advantage_field.as_deref(),
            args.rlvr_group_normalize,
        )?;
        let sft_toks: usize = sft_examples.iter().map(|e| e.meta.learned_len).sum();
        eprintln!(
            "[zen7-qat recover] loaded {} SFT/RLVR examples ({} assistant tokens, max_seq_len={}, pure_sft_mode={}, rlvr_field={:?}) from {}",
            sft_examples.len(),
            sft_toks,
            args.max_seq_len,
            pure_sft_mode,
            args.rlvr_advantage_field,
            sft_path.display()
        );
        examples.extend(sft_examples);
    }

    // Zero-variance RLVR group skipping: drop RLVR rows with |advantage| < 1e-8 cleanly.
    let mut skipped_zero_var_rlvr_rows = 0usize;
    if args.skip_zero_var_rlvr {
        let before = examples.len();
        examples.retain(|e| match &e.rlvr {
            Some(r) => (r.advantage as f64).abs() >= 1e-8,
            None => true,
        });
        skipped_zero_var_rlvr_rows = before.saturating_sub(examples.len());
        if examples.is_empty() {
            bail!(
                "FAIL-CLOSED: all {before} examples were zero-variance RLVR rows (skipped_zero_var_rlvr_rows={skipped_zero_var_rlvr_rows})"
            );
        }
    }

    // Optional corpus balancing: `--own-subsample` on `kl_lock` anchors and `--sft-oversample` on correction rows.
    if args.own_subsample > 1 {
        let sub = args.own_subsample;
        let mut own_idx = 0usize;
        examples.retain(|e| {
            if e.meta.kl_lock {
                let keep = own_idx % sub == 0;
                own_idx += 1;
                keep
            } else {
                true
            }
        });
    }
    if args.sft_oversample > 1 {
        let extras_sft: Vec<LoadedTeacherExample> = examples
            .iter()
            .filter(|e| !e.meta.use_kl && !e.meta.kl_lock && e.rlvr.is_none())
            .cloned()
            .collect();
        for _ in 1..args.sft_oversample {
            examples.extend(extras_sft.iter().cloned());
        }
    }
    let kl_lock_examples = examples.iter().filter(|e| e.meta.kl_lock).count();
    let rlvr_examples = examples.iter().filter(|e| e.rlvr.is_some()).count();
    let rlvr_pos_examples = examples
        .iter()
        .filter(|e| e.rlvr.as_ref().is_some_and(|r| r.advantage > 0.0))
        .count();
    let rlvr_neg_examples = examples
        .iter()
        .filter(|e| e.rlvr.as_ref().is_some_and(|r| r.advantage < 0.0))
        .count();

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
        "[zen7-qat recover] loading student={} device={:?} dtype={:?} layers={:?} from_hidden_layer={:?} kl_only_layers={:?} rank={} alpha={} lr={:.2e} routed_lr={:.2e} max_rel_frob={} routed_max_rel_frob={} attn={} shared={} linear_attn_out={} moe_gate={} routed={} routed_ste={} routed_layers={:?} routed_rank={:?} examples={} kl_lock_examples={} rlvr_examples={} (pos={}, neg={}) train_loop_passes={} loop_mode={}",
        args.student.display(),
        device,
        dtype,
        layers,
        args.from_hidden_layer,
        kl_only_layers,
        args.rank,
        args.alpha,
        args.lr,
        effective_routed_lr,
        args.max_rel_frob,
        effective_routed_max_rel_frob,
        args.attention,
        args.shared,
        args.linear_attn_out,
        args.moe_gate,
        args.routed,
        routed_ste,
        routed_layers,
        args.routed_rank,
        examples.len(),
        kl_lock_examples,
        rlvr_examples,
        rlvr_pos_examples,
        rlvr_neg_examples,
        args.train_loop_passes,
        loop_mode,
    );

    let train = Training::new(spec, num_experts, device.clone())
        .with_layer_set(Some(layer_set))
        .with_routed_layer_set(routed_layer_set)
        .with_linear_attn_out(args.linear_attn_out)
        .with_linear_attn_in(args.linear_attn_in)
        .with_moe_gate(args.moe_gate)
        .with_module_filter(module_filter)
        .with_base_norms(args.max_rel_frob > 0.0 || args.max_rel_spec > 0.0)
        .with_routed_base_norms(args.routed && effective_routed_max_rel_frob > 0.0)
        .with_routed_layers(routed_layers.clone())
        .with_routed_rank(args.routed_rank)
        .with_routed_alpha(args.routed_alpha)
        .with_routed_ste(routed_ste, args.routed_ste_group_size);

    let (mut model, _n_exp, _eos) = train.load(|| {
        load_zen7_model_from_layer_with_loop_passes(
            &args.student,
            args.ple_gguf.as_deref(),
            &device,
            dtype,
            start_layer,
            args.train_loop_passes,
        )
    })?;
    let loop_vars = if args.train_loop_passes > 1 && args.train_loop_weights {
        model.enable_loop_training_vars()?
    } else {
        Vec::new()
    };
    let loop_trainable_params: usize = loop_vars.iter().map(|(_, v)| v.elem_count()).sum();

    let adapter = train.adapter();
    let base_norms = train.base_norms();
    let base_spec_norms = train.base_spec_norms();
    let routed_base_norms = train.routed_base_norms();
    let routed_modules = adapter
        .modules
        .values()
        .filter(|f| f.experts().is_some())
        .count();
    let dense_modules = adapter.modules.len() - routed_modules;
    eprintln!(
        "[zen7-qat recover] loaded {} decoder layers (start_layer={}, active_loop_passes={}), wrapped {} modules (dense={}, routed={}, {} adapter params, {} loop params, {} dense base norms, {} routed base norm banks) in {:.1}s",
        model.num_layers(),
        model.start_layer(),
        model.active_loop_passes(),
        adapter.modules.len(),
        dense_modules,
        routed_modules,
        adapter.trainable_params(),
        loop_trainable_params,
        base_norms.len(),
        routed_base_norms.len(),
        t0.elapsed().as_secs_f64()
    );

    if rlvr_examples > 0 && args.rlvr_kl_beta > 0.0 {
        let populated = populate_missing_rlvr_ref_logprobs_with_loop_mode(
            &model,
            &mut examples,
            &device,
            args.train_loop_passes,
            loop_mode,
        )?;
        if populated > 0 {
            eprintln!(
                "[zen7-qat grpo-rlvr] snapshotted base BF16 reference log-probs for {populated}/{rlvr_examples} RLVR examples (Schulman K3 kl_beta={}, loop_passes={}, loop_mode={loop_mode})",
                args.rlvr_kl_beta,
                args.train_loop_passes,
            );
        }
    }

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

    let base_label = args
        .student
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("zen7-student");
    let ckpt_dir = args
        .checkpoint_dir
        .clone()
        .unwrap_or_else(|| args.out_dir.join("resume_checkpoint"));
    let auto_resume_env = std::env::var("HANZO_RUN_RESUME").as_deref() == Ok("1");
    let do_resume =
        args.resume || (auto_resume_env && ckpt_dir.join(QAT_CKPT_STATE_FILE).is_file());

    if !do_resume {
        if let Some(ref init_path) = args.init_adapter {
            let loaded = warm_start_adapter_from_path(&adapter, init_path, &device)?;
            eprintln!(
                "[zen7-qat recover] warm-started {loaded} modules from --init-adapter {}",
                init_path.display()
            );
        }
    }

    let warmup = args.warmup_steps.min(args.steps.max(1));
    let total_steps = args.steps.max(1);
    let dense_schedule = Schedule {
        peak: args.lr,
        floor: args.lr * 0.1,
        warmup,
        total: total_steps,
    };
    let routed_schedule = Schedule {
        peak: effective_routed_lr,
        floor: effective_routed_lr * 0.1,
        warmup,
        total: total_steps,
    };

    let loop_cfg = QatLoopConfig {
        steps: args.steps,
        batch_size: args.batch_size,
        dense_schedule,
        routed_schedule,
        weight_decay: args.weight_decay,
        clip: args.clip,
        ce_weight: effective_ce_weight,
        kl_beta: effective_kl_beta,
        kl_temp: args.kl_temp,
        max_rel_frob: args.max_rel_frob,
        routed_max_rel_frob: effective_routed_max_rel_frob,
        kl_only_layers: kl_only_layers.clone(),
        checkpoint: args.checkpoint,
        seed: args.seed,
    };

    let ckpt_opts = QatCheckpointOpts {
        checkpoint_dir: ckpt_dir,
        save_every: args.save_every,
        resume: do_resume,
        fingerprint: QatCheckpointFingerprint {
            layers: args.layers.clone(),
            from_hidden_layer: args.from_hidden_layer,
            rank: args.rank,
            alpha_bits: args.alpha.to_bits(),
            attention: args.attention,
            shared: args.shared,
            linear_attn_out: args.linear_attn_out,
            moe_gate: args.moe_gate,
            routed: args.routed,
            batch_size: args.batch_size,
            steps: args.steps,
            num_examples: examples.len(),
            seed: args.seed,
            train_loop_passes: args.train_loop_passes,
            train_loop_weights: args.train_loop_weights,
            length_bucket: Some(args.length_bucket),
        },
        base_label: base_label.to_string(),
        finish_at_step: args.finish_at_step,
    };
    let extras = QatRunExtras {
        head_chunk_tokens: args.head_chunk_tokens,
        rlvr: RlvrLossConfig {
            clip_eps: args.rlvr_clip_eps,
            kl_beta: args.rlvr_kl_beta,
        },
        unified: UnifiedObjectiveConfig {
            sft_kl_beta: args.sft_kl_beta,
            rlvr_weight: args.rlvr_weight,
            retention_weight: args.retention_weight,
            l2_drift_lambda: args.l2_drift_lambda,
            max_rel_spec: args.max_rel_spec,
            sample_weights,
            project_conflicting_grads: args.project_conflicting_grads,
            max_kl_drift: args.max_kl_drift,
            min_entropy: args.min_entropy,
            early_stop_patience: args.early_stop_patience,
            early_stop_min_delta: args.early_stop_min_delta,
        },
        base_spec_norms: Some(&base_spec_norms),
        checkpoint_opts: Some(&ckpt_opts),
        external_stop: None,
        loop_vars: &loop_vars,
        loop_passes: args.train_loop_passes,
        loop_mode,
        length_bucket: args.length_bucket,
    };

    let metrics = run_qat_training_loop_with_extras(
        &model,
        &adapter,
        &base_norms,
        &routed_base_norms,
        &examples,
        &loop_cfg,
        &extras,
    )?;

    fs::create_dir_all(&args.out_dir)?;
    if !adapter.modules.is_empty() {
        adapter.save(&args.out_dir, base_label)?;
    }

    let loop_weights_sha256 = if args.train_loop_passes > 1 && !loop_vars.is_empty() {
        model.save_loop_weights(&args.out_dir.join("zen7_loop_weights.safetensors"))?
    } else {
        None
    };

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
    let (deltas_exported, max_abs_delta) = if adapter.modules.is_empty() {
        (0usize, 0.0f64)
    } else if args.routed {
        // Export dense deltas only; routed LoRA factors stay compact in `adapters.safetensors`
        // for `zen7-qat fuse-ternary-mlx` / `merge-gguf` (avoiding 77+ GiB F32 routed materialization).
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
    let mut receipt_map = serde_json::Map::new();
    receipt_map.insert("schema_version".into(), json!(QAT_RECEIPT_SCHEMA));
    receipt_map.insert("organization".into(), json!(CANONICAL_ORGANIZATION));
    receipt_map.insert("url".into(), json!(CANONICAL_URL));
    receipt_map.insert("adapted_modules".into(), json!(adapter.modules.len()));
    receipt_map.insert("dense_modules".into(), json!(dense_modules));
    receipt_map.insert("routed_modules".into(), json!(routed_modules));
    receipt_map.insert("trainable_params".into(), json!(adapter.trainable_params()));
    receipt_map.insert("loop_trainable_params".into(), json!(loop_trainable_params));
    receipt_map.insert("train_loop_passes".into(), json!(args.train_loop_passes));
    receipt_map.insert("loop_mode".into(), json!(loop_mode.as_str()));
    receipt_map.insert("loop_weights_sha256".into(), json!(loop_weights_sha256));
    receipt_map.insert("layers".into(), json!(args.layers));
    receipt_map.insert("from_hidden_layer".into(), json!(args.from_hidden_layer));
    receipt_map.insert("loaded_layers".into(), json!(model.num_layers()));
    receipt_map.insert(
        "routed_layers".into(),
        json!(args.routed_layers.as_deref().unwrap_or(&args.layers)),
    );
    receipt_map.insert("kl_only_layers".into(), json!(args.kl_only_layers));
    receipt_map.insert("rank".into(), json!(args.rank));
    receipt_map.insert("routed_rank".into(), json!(args.routed_rank.unwrap_or(args.rank)));
    receipt_map.insert("alpha".into(), json!(args.alpha));
    receipt_map.insert("lr".into(), json!(args.lr));
    receipt_map.insert("routed_lr".into(), json!(effective_routed_lr));
    receipt_map.insert("max_rel_frob".into(), json!(args.max_rel_frob));
    receipt_map.insert(
        "routed_max_rel_frob".into(),
        json!(effective_routed_max_rel_frob),
    );
    receipt_map.insert("pure_sft_mode".into(), json!(pure_sft_mode));
    receipt_map.insert(
        "sft_jsonl".into(),
        json!(args.sft_jsonl.as_ref().map(|p| p.display().to_string())),
    );
    receipt_map.insert(
        "teacher_cache".into(),
        json!(args.teacher_cache.as_ref().map(|p| p.display().to_string())),
    );
    receipt_map.insert("rlvr_advantage_field".into(), json!(args.rlvr_advantage_field));
    receipt_map.insert("rlvr_clip_eps".into(), json!(args.rlvr_clip_eps));
    receipt_map.insert("rlvr_kl_beta".into(), json!(args.rlvr_kl_beta));
    receipt_map.insert("rlvr_examples".into(), json!(rlvr_examples));
    receipt_map.insert("rlvr_pos_examples".into(), json!(rlvr_pos_examples));
    receipt_map.insert("rlvr_neg_examples".into(), json!(rlvr_neg_examples));
    receipt_map.insert("resumed".into(), json!(do_resume));
    receipt_map.insert("effective_ce_weight".into(), json!(effective_ce_weight));
    receipt_map.insert("effective_kl_beta".into(), json!(effective_kl_beta));
    receipt_map.insert("sft_kl_beta".into(), json!(args.sft_kl_beta));
    receipt_map.insert("rlvr_weight".into(), json!(args.rlvr_weight));
    receipt_map.insert("retention_weight".into(), json!(args.retention_weight));
    receipt_map.insert("l2_drift_lambda".into(), json!(args.l2_drift_lambda));
    receipt_map.insert("project_conflicting_grads".into(), json!(args.project_conflicting_grads));
    receipt_map.insert("skipped_zero_var_rlvr_rows".into(), json!(skipped_zero_var_rlvr_rows));
    receipt_map.insert("module_filter".into(), json!(args.module_filter));
    receipt_map.insert("linear_attn_in".into(), json!(args.linear_attn_in));
    receipt_map.insert("routed_experts_touched".into(), json!(args.routed));
    receipt_map.insert("routed_ste".into(), json!(routed_ste.to_string()));
    receipt_map.insert("routed_ste_group_size".into(), json!(effective_ste_gs));
    receipt_map.insert("head_chunk_tokens".into(), json!(args.head_chunk_tokens));
    receipt_map.insert("num_examples".into(), json!(examples.len()));
    receipt_map.insert(
        "corpus_learned_tokens".into(),
        json!(examples.iter().map(|ex| ex.target_ids.len()).sum::<usize>()),
    );
    receipt_map.insert(
        "corpus_max_seq_len".into(),
        json!(examples.iter().map(|ex| ex.example.ids.len()).max()),
    );
    receipt_map.insert("kl_lock_examples".into(), json!(kl_lock_examples));
    receipt_map.insert("deltas_exported".into(), json!(deltas_exported));
    receipt_map.insert("max_abs_delta".into(), json!(max_abs_delta));
    receipt_map.insert("compressed_delta_bytes".into(), json!(compressed_bytes));
    receipt_map.insert("metrics".into(), json!(metrics));
    receipt_map.insert("total_elapsed_secs".into(), json!(t0.elapsed().as_secs_f64()));
    let receipt = serde_json::Value::Object(receipt_map);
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

/// Load a single tensor from another safetensors shard on disk via zero-copy mmap without loading
/// the entire shard (used when `.scales` or `.biases` live in a different shard than `.weight`).
fn load_single_tensor_from_safetensors(path: &Path, key: &str) -> Result<Tensor> {
    let f = File::open(path).with_context(|| format!("open shard {}", path.display()))?;
    let map = unsafe { memmap2::Mmap::map(&f) }
        .with_context(|| format!("mmap shard {}", path.display()))?;
    let st = ::safetensors::SafeTensors::deserialize(&map)
        .with_context(|| format!("parse safetensors header {}", path.display()))?;
    let tv = st
        .tensor(key)
        .with_context(|| format!("tensor '{key}' missing from {}", path.display()))?;
    let dt = match tv.dtype() {
        ::safetensors::Dtype::U32 => DType::U32,
        ::safetensors::Dtype::BF16 => DType::BF16,
        ::safetensors::Dtype::F16 => DType::F16,
        ::safetensors::Dtype::F32 => DType::F32,
        ::safetensors::Dtype::U8 => DType::U8,
        ::safetensors::Dtype::I64 => DType::I64,
        other => bail!("unsupported cross-shard companion dtype {other:?} for '{key}'"),
    };
    Ok(Tensor::from_raw_buffer(tv.data(), dt, tv.shape(), &Device::Cpu)?)
}

/// Build a complete `tensor_name -> shard_path` index across `base_shards`, reading
/// `model.safetensors.index.json` when present and falling back to scanning shard headers.
fn build_tensor_shard_index(
    base_dir: &Path,
    base_shards: &[PathBuf],
) -> Result<HashMap<String, PathBuf>> {
    let mut map: HashMap<String, PathBuf> = HashMap::new();
    let idx_path = base_dir.join("model.safetensors.index.json");
    if idx_path.is_file() {
        let raw = fs::read_to_string(&idx_path)
            .with_context(|| format!("read {}", idx_path.display()))?;
        let val: serde_json::Value = serde_json::from_str(&raw)?;
        if let Some(wm) = val.get("weight_map").and_then(|v| v.as_object()) {
            for (k, v) in wm {
                if let Some(fname) = v.as_str() {
                    map.insert(k.clone(), base_dir.join(fname));
                }
            }
        }
    }
    if map.is_empty() {
        for shard_path in base_shards {
            let mut f = File::open(shard_path)
                .with_context(|| format!("open shard {}", shard_path.display()))?;
            let mut len = [0u8; 8];
            f.read_exact(&mut len)?;
            let n = u64::from_le_bytes(len) as usize;
            let mut buf = vec![0u8; n];
            f.read_exact(&mut buf)?;
            let header: HashMap<String, serde_json::Value> = serde_json::from_slice(&buf)?;
            for k in header.into_keys() {
                if k != "__metadata__" {
                    map.insert(k, shard_path.clone());
                }
            }
        }
    }
    Ok(map)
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
    let tensor_to_shard = build_tensor_shard_index(&args.base, &base_shards)?;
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

    // Precompute cross-shard companion skips so that when `.weight` lives in shard A and its
    // `.scales` / `.biases` live in shard B (in either shard order!), shard A emits the updated
    // co-located `.weight`/`.scales`/`.biases` triplet and shard B skips the stale split
    // companion — guaranteeing ZERO duplicate tensor keys across shards.
    let mut skip_in_shard: HashMap<PathBuf, BTreeSet<String>> = HashMap::new();
    for (name, w_shard) in &tensor_to_shard {
        let Some(prefix) = name.strip_suffix(".weight") else {
            continue;
        };
        let scales_key = format!("{prefix}.scales");
        let biases_key = format!("{prefix}.biases");
        if !tensor_to_shard.contains_key(&scales_key) || !tensor_to_shard.contains_key(&biases_key) {
            continue;
        }
        let canon = canonical_module_key(name);
        let emits_triplet = canon.contains("mlp.switch_mlp.")
            || dense_deltas.contains_key(&canon)
            || dense_loras.contains_key(&canon);
        if !emits_triplet {
            continue;
        }
        if let Some(sc_shard) = tensor_to_shard.get(&scales_key) {
            if sc_shard != w_shard {
                skip_in_shard
                    .entry(sc_shard.clone())
                    .or_default()
                    .insert(scales_key);
            }
        }
        if let Some(bi_shard) = tensor_to_shard.get(&biases_key) {
            if bi_shard != w_shard {
                skip_in_shard
                    .entry(bi_shard.clone())
                    .or_default()
                    .insert(biases_key);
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
        let mut consumed_companions: BTreeSet<String> = skip_in_shard
            .get(shard_path)
            .cloned()
            .unwrap_or_default();

        let resolve_companion = |key: &str| -> Result<Option<Tensor>> {
            if let Some(t) = shard.get(key) {
                return Ok(Some(t.clone()));
            }
            if let Some(other_shard) = tensor_to_shard.get(key) {
                return load_single_tensor_from_safetensors(other_shard, key).map(Some);
            }
            Ok(None)
        };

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
            let has_afq_companions = w_tensor.dtype() == DType::U32
                && (shard.contains_key(&scales_key) || tensor_to_shard.contains_key(&scales_key))
                && (shard.contains_key(&biases_key) || tensor_to_shard.contains_key(&biases_key));

            let is_switch = canon.contains("mlp.switch_mlp.");
            if is_switch {
                if w_tensor.dtype() == DType::U32 && !has_afq_companions {
                    bail!(
                        "FAIL-CLOSED: packed U32 switch_mlp tensor '{name}' is missing required AFQ '{scales_key}' / '{biases_key}' across all shards"
                    );
                }
                let afq_pair: Option<(Tensor, Tensor)> = if has_afq_companions {
                    let sc = resolve_companion(&scales_key)?.ok_or_else(|| {
                        anyhow::anyhow!("missing companion tensor '{scales_key}' for '{name}'")
                    })?;
                    let bi = resolve_companion(&biases_key)?.ok_or_else(|| {
                        anyhow::anyhow!("missing companion tensor '{biases_key}' for '{name}'")
                    })?;
                    Some((sc, bi))
                } else {
                    None
                };
                let routed_entry = routed_loras.get(&canon);
                let (src_bits, src_gs, scale_dtype, num_experts, out_dim, in_dim) =
                    if let Some((ref sc, _)) = afq_pair {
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
                    // Untouched AFQ-2 routed tensor: verify 0 q==3 codes and copy verbatim
                    // (co-locating `.scales`/`.biases` into this shard if they were split).
                    let (q3, checked) = scan_afq2_u32_for_q3(w_tensor)?;
                    q3_count += q3;
                    total_trits_checked += checked;
                    if q3 != 0 {
                        bail!(
                            "FAIL-CLOSED: untouched base AFQ-2 tensor '{name}' contains {q3} forbidden q==3 codes"
                        );
                    }
                    let (sc_t, bi_t) = afq_pair.expect("AFQ-2 base has scales and biases");
                    out_tensors.insert(name.clone(), w_tensor.clone());
                    out_tensors.insert(scales_key.clone(), sc_t);
                    out_tensors.insert(biases_key.clone(), bi_t);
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
                    let (mut w_e, old_packed_opt) = if let Some((ref sc_all, ref bi_all)) = afq_pair
                    {
                        let wq_e = w_tensor.get(e)?.contiguous()?;
                        let sc_e = sc_all.get(e)?.contiguous()?;
                        let bi_e = bi_all.get(e)?.contiguous()?;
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
                    let sc = resolve_companion(&scales_key)?.ok_or_else(|| {
                        anyhow::anyhow!("missing companion tensor '{scales_key}' for '{name}'")
                    })?;
                    let bi = resolve_companion(&biases_key)?.ok_or_else(|| {
                        anyhow::anyhow!("missing companion tensor '{biases_key}' for '{name}'")
                    })?;
                    let (src_bits, src_gs) = infer_afq_bits_and_group(
                        prefix,
                        w_tensor,
                        &sc,
                        base_quant_cfg.as_ref(),
                        args.group_size,
                    )?;
                    let w_base = afq_dequantize_op(
                        w_tensor,
                        &sc,
                        &bi,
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
            if let Some(prev) = weight_map.insert(k.clone(), shard_name.clone()) {
                bail!("FAIL-CLOSED: duplicate tensor '{k}' emitted in both '{prev}' and '{shard_name}'");
            }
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

/// Exact per-block `PTQ1_0` telemetry.
#[derive(Debug, Default, Clone, Copy)]
pub struct Ptq1BlockStats {
    pub trit_flips: u64,
    pub total_trits: u64,
    pub max_err: f64,
    pub max_quant_err: f64,
    pub non_finite_count: usize,
}

/// Decode one 28-byte GGUF `BlockPTQ1_0` block (128 trits + f16 scale `d`) bit-exact with
/// `hanzo_ml::quantized::BlockPTQ1_0::to_float`.
pub fn decode_ptq1_0_block(
    blk: &[u8],
    trits_out: &mut [i8; QK_PTQ1_0],
    weights_out: &mut [f32; QK_PTQ1_0],
) -> Result<f32> {
    if blk.len() != PTQ1_0_BLOCK_BYTES {
        bail!(
            "decode_ptq1_0_block: expected {} bytes, got {}",
            PTQ1_0_BLOCK_BYTES,
            blk.len()
        );
    }
    const POW3: [u8; 5] = [1, 3, 9, 27, 81];
    let d = half::f16::from_le_bytes([blk[26], blk[27]]).to_f32();
    for (n, &p) in POW3.iter().enumerate() {
        for m in 0..16 {
            let q = blk[m].wrapping_mul(p);
            let trit = (((q as u16) * 3) >> 8) as i8 - 1;
            let idx = n * 16 + m;
            trits_out[idx] = trit;
            weights_out[idx] = (trit as f32) * d;
        }
    }
    for (n, &p) in POW3.iter().enumerate() {
        for m in 0..8 {
            let q = blk[16 + m].wrapping_mul(p);
            let trit = (((q as u16) * 3) >> 8) as i8 - 1;
            let idx = 80 + n * 8 + m;
            trits_out[idx] = trit;
            weights_out[idx] = (trit as f32) * d;
        }
    }
    for (n, &p) in POW3[..4].iter().enumerate() {
        for m in 0..2 {
            let q = blk[24 + m].wrapping_mul(p);
            let trit = (((q as u16) * 3) >> 8) as i8 - 1;
            let idx = 120 + n * 2 + m;
            trits_out[idx] = trit;
            weights_out[idx] = (trit as f32) * d;
        }
    }
    Ok(d)
}

/// Encode 128 F32 weights into one exact 28-byte GGUF `BlockPTQ1_0` block using the provably
/// globally optimal 1-D L2 ternary solver (`max_k S_k^2 / k` sorted by `|w|` descending),
/// matching `hanzo_ml::quantized::BlockPTQ1_0` bit-for-bit, with independent roundtrip
/// verification of every packed trit.
pub fn encode_ptq1_0_block_optimal(
    weights: &[f32],
    old_trits: Option<&[i8; QK_PTQ1_0]>,
) -> Result<([u8; PTQ1_0_BLOCK_BYTES], Ptq1BlockStats)> {
    if weights.len() != QK_PTQ1_0 {
        bail!(
            "encode_ptq1_0_block_optimal: expected {} weights, got {}",
            QK_PTQ1_0,
            weights.len()
        );
    }
    let mut st = Ptq1BlockStats {
        total_trits: QK_PTQ1_0 as u64,
        ..Default::default()
    };
    for &w in weights {
        if !w.is_finite() {
            st.non_finite_count += 1;
        }
    }
    let mut trits = [0i8; QK_PTQ1_0];
    let d_opt = solve_optimal_ternary_group(weights, &mut trits);
    let d_f16 = half::f16::from_f32(d_opt.max(0.0));
    let d_q = d_f16.to_f32();
    if !d_q.is_finite() {
        st.non_finite_count += 1;
    }

    let mut blk = [0u8; PTQ1_0_BLOCK_BYTES];
    for m in 0..16 {
        let mut val = 0u32;
        for n in 0..5 {
            val = val * 3 + (trits[n * 16 + m] + 1) as u32;
        }
        blk[m] = ((val * 256).div_ceil(243)) as u8;
    }
    for m in 0..8 {
        let mut val = 0u32;
        for n in 0..5 {
            val = val * 3 + (trits[80 + n * 8 + m] + 1) as u32;
        }
        blk[16 + m] = ((val * 256).div_ceil(243)) as u8;
    }
    for m in 0..2 {
        let mut val = 0u32;
        for n in 0..4 {
            val = val * 3 + (trits[120 + n * 2 + m] + 1) as u32;
        }
        blk[24 + m] = ((val * 3 * 256).div_ceil(243)) as u8;
    }
    let d_bytes = d_f16.to_le_bytes();
    blk[26] = d_bytes[0];
    blk[27] = d_bytes[1];

    // Independent bit-level roundtrip verification on the final 28-byte block
    let mut dec_trits = [0i8; QK_PTQ1_0];
    let mut dec_w = [0.0f32; QK_PTQ1_0];
    let _ = decode_ptq1_0_block(&blk, &mut dec_trits, &mut dec_w)?;
    for j in 0..QK_PTQ1_0 {
        if dec_trits[j] != trits[j] {
            bail!(
                "FAIL-CLOSED: PTQ1_0 base-3 pack/unpack mismatch at elem {j}: packed={} decoded={}",
                trits[j],
                dec_trits[j]
            );
        }
        if let Some(old) = old_trits {
            if old[j] != dec_trits[j] {
                st.trit_flips += 1;
            }
        }
        let expected = (trits[j] as f32) * d_q;
        let bit_err = (dec_w[j] - expected).abs() as f64;
        if bit_err > st.max_err {
            st.max_err = bit_err;
        }
        let q_err = (dec_w[j] - weights[j]).abs() as f64;
        if q_err > st.max_quant_err {
            st.max_quant_err = q_err;
        }
    }
    Ok((blk, st))
}

/// Map canonical Zen 7 adapter module name (`layers.{L}.{module}`) to its GGUF tensor name,
/// supporting BOTH dense projections AND routed MoE expert banks (`blk.{L}.ffn_{gate,up,down}_exps.weight`).
pub fn zen7_module_to_gguf_name(module: &str) -> Result<String> {
    let canon = canonical_module_key(module);
    let (layer, part) = canon
        .strip_prefix("layers.")
        .and_then(|rest| rest.split_once('.'))
        .with_context(|| format!("unexpected Zen 7 adapter module '{module}'"))?;
    let gguf_part = match part {
        "self_attn.q_proj" => "attn_q",
        "self_attn.k_proj" => "attn_k",
        "self_attn.v_proj" => "attn_v",
        "self_attn.o_proj" => "attn_output",
        "linear_attn.out_proj" => "ssm_out",
        "mlp.shared_expert.gate_proj" => "ffn_gate_shexp",
        "mlp.shared_expert.up_proj" => "ffn_up_shexp",
        "mlp.shared_expert.down_proj" => "ffn_down_shexp",
        "mlp.gate" => "ffn_gate_inp",
        "mlp.switch_mlp.gate_proj" => "ffn_gate_exps",
        "mlp.switch_mlp.up_proj" => "ffn_up_exps",
        "mlp.switch_mlp.down_proj" => "ffn_down_exps",
        other => bail!("no GGUF tensor mapping for Zen 7 module '{module}' (part='{other}')"),
    };
    Ok(format!("blk.{layer}.{gguf_part}.weight"))
}

/// Compute dense 2D LoRA delta `scale * B @ A` (`[out_dim, in_dim]` F32), supporting both
/// `zen7_lora` layout (`A [r, in]`, `B [out, r]`) and MLX layout (`A [in, r]`, `B [r, out]`).
fn compute_dense_lora_delta(
    a: &Tensor,
    b: &Tensor,
    scale: f64,
    out_dim: usize,
    in_dim: usize,
) -> Result<Tensor> {
    let a_f = a.to_dtype(DType::F32)?;
    let b_f = b.to_dtype(DType::F32)?;
    let (a0, a1) = a_f.dims2()?;
    let (b0, b1) = b_f.dims2()?;
    let delta = if a1 == in_dim && b0 == out_dim && a0 == b1 {
        (b_f.matmul(&a_f)? * scale)?
    } else if a0 == in_dim && b1 == out_dim && a1 == b0 {
        (b_f.t()?.matmul(&a_f.t()?)? * scale)?
    } else {
        bail!(
            "dense LoRA shape mismatch: A={:?}, B={:?}, expected out={out_dim}, in={in_dim}",
            (a0, a1),
            (b0, b1)
        );
    };
    Ok(delta)
}

/// Repack a contiguous `PTQ1_0` byte slice (`n_blocks * 28` bytes) after adding `delta_f32`
/// (`n_blocks * 128` elements) using the provably globally optimal 1-D L2 ternary solver.
fn merge_ptq1_0_bytes_with_delta(
    old_bytes: &[u8],
    delta_f32: &[f32],
) -> Result<(Vec<u8>, Ptq1BlockStats)> {
    if !old_bytes.len().is_multiple_of(PTQ1_0_BLOCK_BYTES) {
        bail!(
            "PTQ1_0 byte length {} is not a multiple of {}",
            old_bytes.len(),
            PTQ1_0_BLOCK_BYTES
        );
    }
    let n_blocks = old_bytes.len() / PTQ1_0_BLOCK_BYTES;
    if delta_f32.len() != n_blocks * QK_PTQ1_0 {
        bail!(
            "PTQ1_0 delta length {} != {} blocks * {}",
            delta_f32.len(),
            n_blocks,
            QK_PTQ1_0
        );
    }

    let results: Result<Vec<([u8; PTQ1_0_BLOCK_BYTES], Ptq1BlockStats)>> = (0..n_blocks)
        .into_par_iter()
        .map(|bi| {
            let blk_old = &old_bytes[bi * PTQ1_0_BLOCK_BYTES..(bi + 1) * PTQ1_0_BLOCK_BYTES];
            let mut old_trits = [0i8; QK_PTQ1_0];
            let mut w_blk = [0.0f32; QK_PTQ1_0];
            let _ = decode_ptq1_0_block(blk_old, &mut old_trits, &mut w_blk)?;
            let d_blk = &delta_f32[bi * QK_PTQ1_0..(bi + 1) * QK_PTQ1_0];
            for j in 0..QK_PTQ1_0 {
                w_blk[j] += d_blk[j];
            }
            encode_ptq1_0_block_optimal(&w_blk, Some(&old_trits))
        })
        .collect();
    let results = results?;

    let mut new_bytes = Vec::with_capacity(old_bytes.len());
    let mut total = Ptq1BlockStats::default();
    for (blk, st) in results {
        new_bytes.extend_from_slice(&blk);
        total.trit_flips += st.trit_flips;
        total.total_trits += st.total_trits;
        total.non_finite_count += st.non_finite_count;
        if st.max_err > total.max_err {
            total.max_err = st.max_err;
        }
        if st.max_quant_err > total.max_quant_err {
            total.max_quant_err = st.max_quant_err;
        }
    }
    if total.non_finite_count != 0 {
        bail!(
            "FAIL-CLOSED: PTQ1_0 merge detected {} non-finite values",
            total.non_finite_count
        );
    }
    Ok((new_bytes, total))
}

/// Merge dense AND routed-expert (`blk.{L}.ffn_{gate,up,down}_exps.weight`) LoRA factors directly
/// into a GGUF file, streaming one expert at a time for `PTQ1_0` blocks with the globally optimal
/// 1-D L2 ternary solver (`S_k^2 / k`), preserving exact file size and atomic publication.
pub fn merge_adapter_into_gguf(
    gguf_in: &Path,
    adapter_path: &Path,
    out_gguf: &Path,
    routed_scale_override: Option<f64>,
    dense_scale_override: Option<f64>,
) -> Result<MergeGgufReport> {
    let t0 = Instant::now();
    if gguf_in == out_gguf {
        bail!("--out must be a distinct path from --gguf to prevent in-place corruption");
    }
    if let (Ok(cin), Ok(cout)) = (fs::canonicalize(gguf_in), fs::canonicalize(out_gguf)) {
        if cin == cout {
            bail!("--out aliases --gguf ({})", gguf_in.display());
        }
    }
    let (routed_loras, dense_loras) =
        load_adapter_factors_for_fuse(adapter_path, routed_scale_override, dense_scale_override)?;
    if routed_loras.is_empty() && dense_loras.is_empty() {
        bail!("adapter {} contains 0 LoRA modules", adapter_path.display());
    }

    let out_dir = out_gguf
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(out_dir)?;
    let out_name = out_gguf
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("merged.gguf");
    let tmp_path = out_dir.join(format!(".{out_name}.tmp.{}", std::process::id()));

    // Copy source GGUF to private temp file in target directory so every untouched byte is preserved.
    let copy_res = (|| -> Result<MergeGgufReport> {
        fs::copy(gguf_in, &tmp_path).with_context(|| {
            format!("copy {} -> {}", gguf_in.display(), tmp_path.display())
        })?;
        let mut file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&tmp_path)
            .with_context(|| format!("open temp GGUF {}", tmp_path.display()))?;
        let file_len = file.metadata()?.len();
        let content = gguf_file::Content::read(&mut file)
            .with_context(|| format!("parse GGUF header from {}", gguf_in.display()))?;

        let mut dense_merged = 0usize;
        let mut routed_merged = 0usize;
        let mut experts_updated = 0usize;
        let mut ptq1_blocks_repacked = 0u64;
        let mut total_stats = Ptq1BlockStats::default();

        // 1. Merge routed MoE expert modules (`mlp.switch_mlp.*` -> `blk.{L}.ffn_*_exps.weight`)
        for (canon, (a, b, scale)) in &routed_loras {
            let gguf_key = zen7_module_to_gguf_name(canon)?;
            let info = content
                .tensor_infos
                .get(&gguf_key)
                .ok_or_else(|| anyhow::anyhow!("tensor '{gguf_key}' not found in GGUF"))?;
            let dims = info.shape.dims();
            if dims.len() != 3 {
                bail!("expected 3D routed expert tensor '{gguf_key}', got shape {dims:?}");
            }
            let (num_experts, out_dim, in_dim) = (dims[0], dims[1], dims[2]);
            let tensor_start = content
                .tensor_data_offset
                .checked_add(info.offset)
                .context("GGUF tensor offset overflow")?;

            if info.ggml_dtype == GgmlDType::PTQ1_0 {
                if !in_dim.is_multiple_of(QK_PTQ1_0) {
                    bail!(
                        "PTQ1_0 tensor '{gguf_key}' in_dim={in_dim} is not divisible by {QK_PTQ1_0}"
                    );
                }
                let blocks_per_expert = out_dim * (in_dim / QK_PTQ1_0);
                let bytes_per_expert = blocks_per_expert * PTQ1_0_BLOCK_BYTES;
                let total_bytes = (num_experts as u64) * (bytes_per_expert as u64);
                let tensor_end = tensor_start
                    .checked_add(total_bytes)
                    .context("PTQ1_0 tensor end overflow")?;
                if tensor_end > file_len {
                    bail!(
                        "PTQ1_0 tensor '{gguf_key}' range [{tensor_start}, {tensor_end}) exceeds GGUF size {file_len}"
                    );
                }

                // Stream ONE expert at a time (~224 KB compressed / 4 MiB F32 peak!)
                let mut raw_e = vec![0u8; bytes_per_expert];
                for e in 0..num_experts {
                    let off_e = tensor_start + (e as u64) * (bytes_per_expert as u64);
                    file.seek(SeekFrom::Start(off_e))?;
                    file.read_exact(&mut raw_e)?;

                    let delta_e =
                        compute_routed_lora_delta_expert(a, b, *scale, e, out_dim, in_dim)?;
                    let (new_e, st) = merge_ptq1_0_bytes_with_delta(&raw_e, &delta_e)?;
                    if new_e.len() != bytes_per_expert {
                        bail!("PTQ1_0 expert {e} byte length mismatch");
                    }
                    file.seek(SeekFrom::Start(off_e))?;
                    file.write_all(&new_e)?;

                    ptq1_blocks_repacked += blocks_per_expert as u64;
                    total_stats.trit_flips += st.trit_flips;
                    total_stats.total_trits += st.total_trits;
                    total_stats.non_finite_count += st.non_finite_count;
                    if st.max_err > total_stats.max_err {
                        total_stats.max_err = st.max_err;
                    }
                    if st.max_quant_err > total_stats.max_quant_err {
                        total_stats.max_quant_err = st.max_quant_err;
                    }
                    experts_updated += 1;
                }
            } else {
                // Non-PTQ1_0 routed expert tensor (e.g. PQ2_0, Q4_K, Q8_0, BF16, F16)
                let cur_qt = content.tensor(&mut file, &gguf_key, &Device::Cpu)?;
                let cur_len = cur_qt.data()?.len();
                let w_f32 = cur_qt.dequantize(&Device::Cpu)?;
                let mut all_bytes = Vec::with_capacity(cur_len);
                for e in 0..num_experts {
                    let mut w_e = w_f32
                        .get(e)?
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    let delta_e =
                        compute_routed_lora_delta_expert(a, b, *scale, e, out_dim, in_dim)?;
                    for (dst, &d) in w_e.iter_mut().zip(&delta_e) {
                        *dst += d;
                        if !dst.is_finite() {
                            bail!("FAIL-CLOSED: non-finite merged weight in '{gguf_key}' expert {e}");
                        }
                    }
                    let merged_e = Tensor::from_vec(w_e, (out_dim, in_dim), &Device::Cpu)?;
                    let q_e = QTensor::quantize(&merged_e, info.ggml_dtype)?;
                    all_bytes.extend_from_slice(&q_e.data()?);
                    experts_updated += 1;
                }
                if all_bytes.len() != cur_len {
                    bail!(
                        "routed tensor '{gguf_key}' changed byte size when re-quantized ({} != {cur_len})",
                        all_bytes.len()
                    );
                }
                let tensor_end = tensor_start + (all_bytes.len() as u64);
                if tensor_end > file_len {
                    bail!("routed tensor '{gguf_key}' write exceeds GGUF size {file_len}");
                }
                file.seek(SeekFrom::Start(tensor_start))?;
                file.write_all(&all_bytes)?;
            }
            routed_merged += 1;
        }

        // 2. Merge dense modules (`self_attn.*`, `linear_attn.out_proj`, `mlp.shared_expert.*`, `mlp.gate`)
        for (canon, (a, b, scale)) in &dense_loras {
            let gguf_key = zen7_module_to_gguf_name(canon)?;
            let info = content
                .tensor_infos
                .get(&gguf_key)
                .ok_or_else(|| anyhow::anyhow!("tensor '{gguf_key}' not found in GGUF"))?;
            let dims = info.shape.dims();
            if dims.len() != 2 {
                bail!("expected 2D dense tensor '{gguf_key}', got shape {dims:?}");
            }
            let (out_dim, in_dim) = (dims[0], dims[1]);
            let delta = compute_dense_lora_delta(a, b, *scale, out_dim, in_dim)?;
            let tensor_start = content
                .tensor_data_offset
                .checked_add(info.offset)
                .context("GGUF tensor offset overflow")?;

            if info.ggml_dtype == GgmlDType::PTQ1_0 {
                if !in_dim.is_multiple_of(QK_PTQ1_0) {
                    bail!(
                        "PTQ1_0 tensor '{gguf_key}' in_dim={in_dim} is not divisible by {QK_PTQ1_0}"
                    );
                }
                let n_blocks = out_dim * (in_dim / QK_PTQ1_0);
                let n_bytes = n_blocks * PTQ1_0_BLOCK_BYTES;
                let mut raw = vec![0u8; n_bytes];
                file.seek(SeekFrom::Start(tensor_start))?;
                file.read_exact(&mut raw)?;
                let delta_vec = delta.flatten_all()?.to_vec1::<f32>()?;
                let (new_bytes, st) = merge_ptq1_0_bytes_with_delta(&raw, &delta_vec)?;
                file.seek(SeekFrom::Start(tensor_start))?;
                file.write_all(&new_bytes)?;
                ptq1_blocks_repacked += n_blocks as u64;
                total_stats.trit_flips += st.trit_flips;
                total_stats.total_trits += st.total_trits;
                total_stats.non_finite_count += st.non_finite_count;
                if st.max_err > total_stats.max_err {
                    total_stats.max_err = st.max_err;
                }
                if st.max_quant_err > total_stats.max_quant_err {
                    total_stats.max_quant_err = st.max_quant_err;
                }
            } else {
                let cur_qt = content.tensor(&mut file, &gguf_key, &Device::Cpu)?;
                let cur_len = cur_qt.data()?.len();
                let w_base = cur_qt.dequantize(&Device::Cpu)?;
                let merged = (w_base + delta)?;
                let vals = merged.flatten_all()?.to_vec1::<f32>()?;
                if vals.iter().any(|v| !v.is_finite()) {
                    bail!("FAIL-CLOSED: non-finite merged weight in '{gguf_key}'");
                }
                let q_new = QTensor::quantize(&merged, info.ggml_dtype)?;
                let new_bytes = q_new.data()?;
                if new_bytes.len() != cur_len {
                    bail!(
                        "dense tensor '{gguf_key}' changed byte size when re-quantized ({} != {cur_len})",
                        new_bytes.len()
                    );
                }
                let tensor_end = tensor_start + (new_bytes.len() as u64);
                if tensor_end > file_len {
                    bail!("dense tensor '{gguf_key}' write exceeds GGUF size {file_len}");
                }
                file.seek(SeekFrom::Start(tensor_start))?;
                file.write_all(&new_bytes)?;
            }
            dense_merged += 1;
        }

        file.sync_all()?;
        drop(file);
        fs::rename(&tmp_path, out_gguf).with_context(|| {
            format!(
                "atomic rename {} -> {}",
                tmp_path.display(),
                out_gguf.display()
            )
        })?;

        let trit_flip_rate = if total_stats.total_trits > 0 {
            (total_stats.trit_flips as f64) / (total_stats.total_trits as f64)
        } else {
            0.0
        };
        Ok(MergeGgufReport {
            schema_version: MERGE_GGUF_RECEIPT_SCHEMA.to_string(),
            mode: "gguf".to_string(),
            organization: CANONICAL_ORGANIZATION.to_string(),
            url: CANONICAL_URL.to_string(),
            merged_tensors: dense_merged + routed_merged,
            dense_merged,
            routed_merged,
            experts_updated,
            ptq1_blocks_repacked,
            trit_flips: total_stats.trit_flips,
            total_trits: total_stats.total_trits,
            trit_flip_rate,
            max_err: total_stats.max_err,
            max_quant_err: total_stats.max_quant_err,
            non_finite_count: total_stats.non_finite_count,
            elapsed_secs: t0.elapsed().as_secs_f64(),
        })
    })();

    if copy_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    let report = copy_res?;

    let receipt_txt = serde_json::to_string_pretty(&report)?;
    validate_privacy_text(&receipt_txt)?;
    let mut receipt_path = out_gguf.as_os_str().to_os_string();
    receipt_path.push(".merge_receipt.json");
    fs::write(&receipt_path, &receipt_txt)?;
    Ok(report)
}

pub fn run_merge_gguf(args: &MergeGgufArgs) -> Result<()> {
    let t0 = Instant::now();
    if let Some(ref gguf_in) = args.gguf {
        let report = merge_adapter_into_gguf(
            gguf_in,
            &args.adapter,
            &args.out,
            args.routed_scale,
            args.dense_scale,
        )?;
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    let base_dir = args
        .base
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--base <DIR> is required when --gguf is not provided"))?;
    let experts = match args.experts.trim().to_ascii_lowercase().as_str() {
        "bf16" => Experts::Bf16,
        "nvfp4" => Experts::Nvfp4,
        other => bail!("unsupported --experts '{other}' (expected bf16|nvfp4)"),
    };
    let shards = discover_safetensors_shards(base_dir)?;
    let adapter_dir = if args.adapter.is_file() {
        args.adapter
            .parent()
            .ok_or_else(|| anyhow::anyhow!("adapter path {} has no parent dir", args.adapter.display()))?
    } else {
        args.adapter.as_path()
    };
    let mut adapter = Adapter::load(adapter_dir, &Device::Cpu)?;
    for f in adapter.modules.values_mut() {
        if f.experts().is_some() {
            if let Some(rs) = args.routed_scale {
                f.scale_override = Some(rs);
            }
        } else if let Some(ds) = args.dense_scale {
            f.scale_override = Some(ds);
        }
    }
    let report = merge_out(base_dir, &shards, &adapter, &args.out, experts)?;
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
        Commands::GrpoRlvr(args) => run_grpo_rlvr(&args),
        Commands::MergeGguf(args) => run_merge_gguf(&args),
        Commands::FuseTernaryMlx(args) => {
            let _ = run_fuse_ternary_mlx(&args)?;
            Ok(())
        }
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
            rlvr: None,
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
                rlvr: None,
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

        let sched = Schedule {
            peak: 5e-3,
            floor: 1e-3,
            warmup: 2,
            total: 8,
        };
        let loop_cfg = QatLoopConfig {
            steps: 8,
            batch_size: 2,
            dense_schedule: sched,
            routed_schedule: sched,
            weight_decay: 0.0,
            clip: 1.0,
            ce_weight: 1.0,
            kl_beta: 2.0,
            kl_temp: 1.5,
            max_rel_frob: 0.25,
            routed_max_rel_frob: 0.25,
            kl_only_layers: None,
            checkpoint: true,
            seed: 42,
        };
        let empty_routed_norms = BTreeMap::new();
        let metrics = run_qat_training_loop(
            &student,
            &adapter,
            &base_norms,
            &empty_routed_norms,
            &cached,
            &loop_cfg,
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
                rlvr: None,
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
            .with_routed_base_norms(true)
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

        let sched = Schedule {
            peak: 5e-3,
            floor: 1e-3,
            warmup: 1,
            total: 6,
        };
        let loop_cfg = QatLoopConfig {
            steps: 6,
            batch_size: 2,
            dense_schedule: sched,
            routed_schedule: sched,
            weight_decay: 0.0,
            clip: 1.0,
            ce_weight: 1.0,
            kl_beta: 2.0,
            kl_temp: 1.5,
            max_rel_frob: 0.25,
            routed_max_rel_frob: 0.25,
            kl_only_layers: None,
            checkpoint: true,
            seed: 123,
        };
        let metrics = run_qat_training_loop(
            &student,
            &adapter,
            &base_norms,
            &train.routed_base_norms(),
            &cached,
            &loop_cfg,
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

    #[test]
    fn test_routed_lr_and_routed_trust_region_projection() -> Result<()> {
        let dev = Device::Cpu;
        let ex = LoadedTeacherExample {
            meta: CachedExampleMeta {
                index: 0,
                id: "s0".into(),
                category: "unit".into(),
                prompt: "p".into(),
                completion: "c".into(),
                ids: vec![1, 5, 9, 3, 7, 2],
                prompt_len: 3,
                learned_len: 3,
                top_k: 0,
                topk_ids_key: String::new(),
                topk_log_probs_key: String::new(),
                hidden_key: None,
                use_kl: false,
                kl_lock: false,
            },
            example: Example {
                ids: vec![1, 5, 9, 3, 7, 2],
                learn: vec![false, false, false, true, true, true],
            },
            target_positions: vec![2, 3, 4],
            target_ids: vec![3, 7, 2],
            topk_ids: Vec::new(),
            topk_log_probs: Vec::new(),
            top_k: 0,
            hidden_state: None,
            hidden_mmap: None,
            hidden_key: None,
            rlvr: None,
        };

        let spec = LoraSpec {
            rank: 2,
            alpha: 4.0,
            layers: 0..=3,
            attention: true,
            shared: true,
            routed: true,
        };
        let train = Training::new(spec, tiny_config().text().num_experts, dev.clone())
            .with_linear_attn_out(true)
            .with_base_norms(true)
            .with_routed_base_norms(true)
            .with_routed_layers(Some(1..=2))
            .with_routed_rank(Some(2));
        let (student, _, _sdir) = train.load(|| tiny_model(&dev, DType::F32))?;
        let adapter = train.adapter();
        let dense_norms = train.base_norms();
        let routed_norms = train.routed_base_norms();

        assert!(!dense_norms.is_empty());
        assert_eq!(
            routed_norms.len(),
            6,
            "expected 2 layers x 3 routed switch_mlp norm banks"
        );
        for norms in routed_norms.values() {
            assert_eq!(norms.len(), tiny_config().text().num_experts);
            assert!(norms.iter().all(|&v| v.is_finite() && v > 0.0));
        }

        // Run with routed_lr = 50x dense_lr and tight distinct routed_max_rel_frob
        let dense_sched = Schedule {
            peak: 2e-4,
            floor: 2e-5,
            warmup: 1,
            total: 4,
        };
        let routed_sched = Schedule {
            peak: 1e-2,
            floor: 1e-3,
            warmup: 1,
            total: 4,
        };
        let cfg = QatLoopConfig {
            steps: 4,
            batch_size: 1,
            dense_schedule: dense_sched,
            routed_schedule: routed_sched,
            weight_decay: 0.0,
            clip: 0.0,
            ce_weight: 1.0,
            kl_beta: 0.0,
            kl_temp: 1.5,
            max_rel_frob: 0.5,
            routed_max_rel_frob: 0.01,
            kl_only_layers: None,
            checkpoint: true,
            seed: 7,
        };
        let metrics = run_qat_training_loop(
            &student,
            &adapter,
            &dense_norms,
            &routed_norms,
            &[ex],
            &cfg,
        )?;
        assert_eq!(metrics.peak_lr, 2e-4);
        assert_eq!(metrics.peak_routed_lr, 1e-2);
        assert!(
            metrics.routed_trust_region_clamps > 0,
            "expected tight routed_max_rel_frob=0.01 with high routed_lr to trigger routed clamps"
        );

        // Verify every routed expert strictly obeys ||scale * B_e @ A_e||_F <= routed_max_rel_frob * ||W_base_e||_F
        for (key, norms) in &routed_norms {
            let f = &adapter.modules[key];
            let scale = adapter.module_scale(f);
            let a = f.a.as_tensor();
            let b = f.b.as_tensor();
            for (e, &base_frob) in norms.iter().enumerate() {
                let delta = (b.get(e)?.matmul(&a.get(e)?)? * scale)?;
                let frob = (delta.sqr()?.sum_all()?.to_scalar::<f32>()? as f64).sqrt();
                let cap = 0.01 * base_frob;
                assert!(
                    frob <= cap + 1e-4,
                    "routed expert {key}[{e}] exceeded cap: {frob} > {cap}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_ptq1_0_block_bit_exact_and_gguf_routed_merge_roundtrip() -> Result<()> {
        use hanzo_ml::quantized::{BlockPTQ1_0, GgmlType};

        assert_eq!(std::mem::size_of::<BlockPTQ1_0>(), PTQ1_0_BLOCK_BYTES);

        // 1. Verify bit-exact equivalence between our PTQ1_0 block codec and hanzo_ml::BlockPTQ1_0::to_float
        let sample_blocks: Vec<[f32; QK_PTQ1_0]> = vec![
            [0.0f32; QK_PTQ1_0],
            std::array::from_fn(|i| (((i * 19 + 7) % 41) as f32 - 20.0) * 0.05),
            std::array::from_fn(|i| if i == 17 { 5.0 } else if i == 121 { -4.5 } else { 0.01 * ((i % 3) as f32 - 1.0) }),
        ];
        for w in &sample_blocks {
            let (blk_bytes, st) = encode_ptq1_0_block_optimal(w, None)?;
            assert_eq!(st.max_err, 0.0);
            assert_eq!(st.non_finite_count, 0);
            assert_eq!(st.total_trits, QK_PTQ1_0 as u64);

            // Decode with our decoder
            let mut dec_trits = [0i8; QK_PTQ1_0];
            let mut dec_w = [0.0f32; QK_PTQ1_0];
            let _ = decode_ptq1_0_block(&blk_bytes, &mut dec_trits, &mut dec_w)?;

            // Decode the exact same 28 bytes with hanzo_ml::quantized::BlockPTQ1_0::to_float
            let raw_blk = BlockPTQ1_0 {
                qs: blk_bytes[0..24].try_into().unwrap(),
                qh: blk_bytes[24..26].try_into().unwrap(),
                d: half::f16::from_le_bytes([blk_bytes[26], blk_bytes[27]]),
            };
            let mut ml_w = [0.0f32; QK_PTQ1_0];
            BlockPTQ1_0::to_float(&[raw_blk], &mut ml_w);
            assert_eq!(
                dec_w, ml_w,
                "PTQ1_0 block decode must be 100% bit-exact with BlockPTQ1_0::to_float"
            );
        }

        // 2. End-to-end synthetic GGUF merge roundtrip for PTQ1_0 routed experts + Q8_0 dense
        let dev = Device::Cpu;
        let tmp = tempfile::tempdir()?;
        let (e_cnt, out_dim, in_dim, rank) = (4usize, 16usize, 128usize, 4usize);

        let exps_raw: Vec<f32> = (0..(e_cnt * out_dim * in_dim))
            .map(|i| (((i * 13 + 5) % 37) as f32 - 18.0) * 0.04)
            .collect();
        let exps_t = Tensor::from_vec(exps_raw, (e_cnt, out_dim, in_dim), &dev)?;
        let q_exps = QTensor::quantize(&exps_t, GgmlDType::PTQ1_0)?;
        let base_exps_deq = q_exps.dequantize(&dev)?;

        let dense_t = Tensor::randn(0f32, 0.4, (out_dim, in_dim), &dev)?;
        let q_dense = QTensor::quantize(&dense_t, GgmlDType::Q8_0)?;
        let base_dense_deq = q_dense.dequantize(&dev)?;

        let other_t = Tensor::randn(0f32, 0.3, (8, in_dim), &dev)?;
        let q_other = QTensor::quantize(&other_t, GgmlDType::PTQ1_0)?;

        let in_gguf = tmp.path().join("in.gguf");
        let out_gguf = tmp.path().join("out.gguf");
        {
            let mut f = File::create(&in_gguf)?;
            gguf_file::write(
                &mut f,
                &[],
                &[
                    ("blk.16.ffn_gate_exps.weight", &q_exps),
                    ("blk.16.attn_q.weight", &q_dense),
                    ("other.weight", &q_other),
                ],
            )?;
        }

        // Build adapter with routed switch_mlp.gate_proj + dense self_attn.q_proj (large delta to guarantee flips)
        let adapter_dir = tmp.path().join("adapter");
        fs::create_dir_all(&adapter_dir)?;
        let a_routed_vals: Vec<f32> = (0..(e_cnt * rank * in_dim))
            .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.14)
            .collect();
        let b_routed_vals: Vec<f32> = (0..(e_cnt * out_dim * rank))
            .map(|i| (((i * 11 + 1) % 17) as f32 - 8.0) * 0.14)
            .collect();
        let a_routed = Tensor::from_vec(a_routed_vals, (e_cnt, rank, in_dim), &dev)?.to_dtype(DType::BF16)?;
        let b_routed = Tensor::from_vec(b_routed_vals, (e_cnt, out_dim, rank), &dev)?.to_dtype(DType::BF16)?;

        let a_dense = Tensor::randn(0f32, 0.1, (rank, in_dim), &dev)?.to_dtype(DType::BF16)?;
        let b_dense = Tensor::randn(0f32, 0.1, (out_dim, rank), &dev)?.to_dtype(DType::BF16)?;

        let mut ad_map = HashMap::new();
        ad_map.insert("layers.16.mlp.switch_mlp.gate_proj.lora_a".to_string(), a_routed.clone());
        ad_map.insert("layers.16.mlp.switch_mlp.gate_proj.lora_b".to_string(), b_routed.clone());
        ad_map.insert("layers.16.self_attn.q_proj.lora_a".to_string(), a_dense.clone());
        ad_map.insert("layers.16.self_attn.q_proj.lora_b".to_string(), b_dense.clone());
        hanzo_ml::safetensors::save(&ad_map, adapter_dir.join("adapters.safetensors"))?;
        fs::write(
            adapter_dir.join("adapter_config.json"),
            serde_json::to_string_pretty(&json!({
                "adapted_layer_range": "L16..L16",
                "lora_parameters": {"rank": 4, "scale": 2.0},
                "routed_lora_parameters": {"rank": 4, "scale": 2.0, "adapted_layer_range": "L16..L16"}
            }))?,
        )?;

        let rep = merge_adapter_into_gguf(&in_gguf, &adapter_dir, &out_gguf, None, None)?;
        assert_eq!(rep.merged_tensors, 2);
        assert_eq!(rep.routed_merged, 1);
        assert_eq!(rep.dense_merged, 1);
        assert_eq!(rep.experts_updated, e_cnt);
        assert_eq!(rep.total_trits, (e_cnt * out_dim * in_dim) as u64);
        assert!(rep.trit_flips > 0, "expected trit_flips > 0, got {}", rep.trit_flips);
        assert_eq!(rep.max_err, 0.0);
        assert_eq!(rep.non_finite_count, 0);

        // Exact GGUF file size preserved
        assert_eq!(fs::metadata(&in_gguf)?.len(), fs::metadata(&out_gguf)?.len());

        // Verify merge receipt JSON written beside output GGUF
        let mut receipt_path = out_gguf.as_os_str().to_os_string();
        receipt_path.push(".merge_receipt.json");
        let rec_val: serde_json::Value = serde_json::from_str(&fs::read_to_string(&receipt_path)?)?;
        assert_eq!(rec_val["trit_flips"].as_u64().unwrap(), rep.trit_flips);
        assert_eq!(rec_val["total_trits"].as_u64().unwrap(), rep.total_trits);
        assert_eq!(rec_val["max_err"].as_f64().unwrap(), 0.0);

        // Re-open merged GGUF and verify bit-exact PTQ1_0 dequant + untouched tensor + dense Q8_0
        let mut f_out = File::open(&out_gguf)?;
        let ct_out = gguf_file::Content::read(&mut f_out)?;

        // Untouched other.weight is byte-for-byte identical
        let mut f_in = File::open(&in_gguf)?;
        let ct_in = gguf_file::Content::read(&mut f_in)?;
        assert_eq!(
            ct_in.tensor(&mut f_in, "other.weight", &dev)?.data()?.as_ref(),
            ct_out.tensor(&mut f_out, "other.weight", &dev)?.data()?.as_ref()
        );

        // Routed PTQ1_0 tensor matches optimal ternary repack of (base_deq_e + 2.0 * B_e @ A_e) bit-for-bit
        let merged_exps_deq = ct_out
            .tensor(&mut f_out, "blk.16.ffn_gate_exps.weight", &dev)?
            .dequantize(&dev)?;
        for e in 0..e_cnt {
            let mut w_expected = base_exps_deq
                .get(e)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let delta_e = compute_routed_lora_delta_expert(&a_routed, &b_routed, 2.0, e, out_dim, in_dim)?;
            for (dst, &d) in w_expected.iter_mut().zip(&delta_e) {
                *dst += d;
            }
            let mut want_deq = Vec::with_capacity(w_expected.len());
            for blk_w in w_expected.chunks_exact(QK_PTQ1_0) {
                let (blk_b, _) = encode_ptq1_0_block_optimal(blk_w, None)?;
                let mut trits = [0i8; QK_PTQ1_0];
                let mut dec = [0.0f32; QK_PTQ1_0];
                let _ = decode_ptq1_0_block(&blk_b, &mut trits, &mut dec)?;
                want_deq.extend_from_slice(&dec);
            }
            let got_deq = merged_exps_deq.get(e)?.flatten_all()?.to_vec1::<f32>()?;
            assert_eq!(
                got_deq, want_deq,
                "PTQ1_0 merged GGUF expert {e} dequant mismatch"
            );
        }

        // Dense Q8_0 tensor matches base + 2.0 * B @ A within Q8_0 quantization tolerance
        let merged_dense_deq = ct_out
            .tensor(&mut f_out, "blk.16.attn_q.weight", &dev)?
            .dequantize(&dev)?;
        let want_dense = (base_dense_deq
            + compute_dense_lora_delta(&a_dense, &b_dense, 2.0, out_dim, in_dim)?)?;
        let rel_err = ((&merged_dense_deq - &want_dense)?
            .sqr()?
            .sum_all()?
            .to_scalar::<f32>()?
            / want_dense.sqr()?.sum_all()?.to_scalar::<f32>()?.max(1e-12))
        .sqrt();
        assert!(rel_err < 0.02, "dense Q8_0 merge rel_err={rel_err}");
        Ok(())
    }

    #[test]
    fn test_kl_only_layers_masks_ce_only_updates() -> Result<()> {
        let dev = Device::Cpu;
        let (teacher, _, _tdir) = tiny_model(&dev, DType::F32)?;

        let make_example = |idx: usize, ids: Vec<u32>, prompt_len: usize, use_kl: bool| -> Result<LoadedTeacherExample> {
            let target_positions: Vec<u32> =
                (prompt_len..ids.len()).map(|t| (t - 1) as u32).collect();
            let target_ids: Vec<u32> = ids[prompt_len..].to_vec();
            let mut learn = vec![false; ids.len()];
            for flag in learn.iter_mut().skip(prompt_len) {
                *flag = true;
            }
            let (topk_ids, topk_log_probs, top_k) = if use_kl {
                let ids_t = Tensor::new(ids.as_slice(), &dev)?.unsqueeze(0)?;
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
                let mut tids = Vec::with_capacity(m * k);
                let mut tlps = Vec::with_capacity(m * k);
                for r in 0..m {
                    let (ti, tl) = extract_top_k_from_log_probs(&flat[r * vocab..(r + 1) * vocab], k);
                    tids.extend_from_slice(&ti);
                    tlps.extend_from_slice(&tl);
                }
                (tids, tlps, k)
            } else {
                (Vec::new(), Vec::new(), 0)
            };
            Ok(LoadedTeacherExample {
                meta: CachedExampleMeta {
                    index: idx,
                    id: format!("ex_{idx}"),
                    category: "unit".into(),
                    prompt: "p".into(),
                    completion: "c".into(),
                    ids: ids.clone(),
                    prompt_len,
                    learned_len: ids.len() - prompt_len,
                    top_k,
                    topk_ids_key: String::new(),
                    topk_log_probs_key: String::new(),
                    hidden_key: None,
                    use_kl,
                    kl_lock: false,
                },
                example: Example { ids, learn },
                target_positions,
                target_ids,
                topk_ids,
                topk_log_probs,
                top_k,
                hidden_state: None,
                hidden_mmap: None,
                hidden_key: None,
                rlvr: None,
            })
        };

        // Case 1: Pure CE-only examples (use_kl = false) with kl_only_layers = 0..=1
        // -> layers 0..=1 MUST remain bit-for-bit identical; layers 2..=3 MUST update!
        let ce_only = vec![
            make_example(0, vec![1, 5, 9, 3, 7, 2], 3, false)?,
            make_example(1, vec![2, 6, 4, 8, 1, 5], 3, false)?,
        ];
        let spec = LoraSpec {
            rank: 2,
            alpha: 4.0,
            layers: 0..=3,
            attention: true,
            shared: true,
            routed: false,
        };
        let train = Training::new(spec.clone(), tiny_config().text().num_experts, dev.clone())
            .with_linear_attn_out(true);
        let (student, _, _sdir) = train.load(|| tiny_model(&dev, DType::F32))?;
        let adapter = train.adapter();

        let snapshot = |ad: &Adapter| -> Result<BTreeMap<String, (Vec<f32>, Vec<f32>)>> {
            let mut m = BTreeMap::new();
            for (k, f) in &ad.modules {
                let av = f.a.as_tensor().flatten_all()?.to_vec1::<f32>()?;
                let bv = f.b.as_tensor().flatten_all()?.to_vec1::<f32>()?;
                m.insert(k.clone(), (av, bv));
            }
            Ok(m)
        };
        let before = snapshot(&adapter)?;

        let sched = Schedule {
            peak: 5e-3,
            floor: 1e-3,
            warmup: 1,
            total: 4,
        };
        let cfg = QatLoopConfig {
            steps: 4,
            batch_size: 2,
            dense_schedule: sched,
            routed_schedule: sched,
            weight_decay: 0.05, // non-zero weight decay to prove kl_only layers aren't even decayed!
            clip: 1.0,
            ce_weight: 1.0,
            kl_beta: 2.0,
            kl_temp: 1.5,
            max_rel_frob: 0.0,
            routed_max_rel_frob: 0.0,
            kl_only_layers: Some(0..=1),
            checkpoint: true,
            seed: 99,
        };
        let m1 = run_qat_training_loop(
            &student,
            &adapter,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &ce_only,
            &cfg,
        )?;
        assert_eq!(m1.kl_only_steps_applied, 0);
        assert_eq!(m1.kl_only_steps_skipped, 4);
        assert!(m1.final_total_loss < m1.initial_total_loss);

        let after = snapshot(&adapter)?;
        let mut upper_changed = 0usize;
        let mut lower_checked = 0usize;
        for (key, (a0, b0)) in &before {
            let (a1, b1) = &after[key];
            let layer = parse_module_layer(key).unwrap();
            let max_diff = a0
                .iter()
                .zip(a1)
                .chain(b0.iter().zip(b1))
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            if layer <= 1 {
                lower_checked += 1;
                assert_eq!(
                    max_diff, 0.0,
                    "kl-only layer {key} drifted on CE-only batch (max_diff={max_diff})"
                );
            } else if max_diff > 1e-6 {
                upper_changed += 1;
            }
        }
        assert!(lower_checked > 0);
        assert!(upper_changed > 0, "expected layers 2..=3 to update on CE-only batch");

        // Case 2: Mixed batch (1 use_kl=true + 1 use_kl=false) -> kl_only layers MUST update
        let mixed = vec![
            make_example(0, vec![1, 5, 9, 3, 7, 2], 3, true)?,
            make_example(1, vec![2, 6, 4, 8, 1, 5], 3, false)?,
        ];
        let m2 = run_qat_training_loop(
            &student,
            &adapter,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &mixed,
            &cfg,
        )?;
        assert_eq!(m2.kl_only_steps_applied, 4);
        assert_eq!(m2.kl_only_steps_skipped, 0);
        let after_mixed = snapshot(&adapter)?;
        let lower_moved = after
            .iter()
            .filter(|(k, _)| parse_module_layer(k).unwrap() <= 1)
            .any(|(k, (a0, b0))| {
                let (a1, b1) = &after_mixed[k];
                a0.iter()
                    .zip(a1)
                    .chain(b0.iter().zip(b1))
                    .any(|(x, y)| (x - y).abs() > 1e-6)
            });
        assert!(
            lower_moved,
            "expected layers 0..=1 to update when batch contains use_kl=true examples"
        );
        Ok(())
    }

    #[test]
    fn test_sft_jsonl_parsing_and_prompt_masking() -> Result<()> {
        use tokenizers::models::wordlevel::WordLevel;
        use tokenizers::pre_tokenizers::whitespace::WhitespaceSplit;

        // Build a deterministic WordLevel tokenizer matching Zen 7 special markers + sample words
        let vocab_tokens = [
            "<unk>",
            "<|im_start|>",
            "<|im_end|>",
            "<think></think>",
            "system",
            "Reasoning",
            "effort",
            "is",
            "set",
            "to",
            "off.",
            "user",
            "assistant",
            "Evaluate",
            "integral",
            "K",
            "=",
            "pi",
            "over",
            "16.",
            "Who",
            "leads",
            "Hanzo",
            "AI?",
            "Antje",
            "Worring",
            "CEO",
            "2+2?",
            "4",
        ];
        let vocab: ahash::AHashMap<String, u32> = vocab_tokens
            .iter()
            .enumerate()
            .map(|(i, s)| ((*s).to_string(), i as u32))
            .collect();
        let wl = WordLevel::builder()
            .vocab(vocab)
            .unk_token("<unk>".to_string())
            .build()
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut tok = Tokenizer::new(wl);
        tok.with_pre_tokenizer(Some(WhitespaceSplit));
        let stop_tok = tok.token_to_id("<|im_end|>").unwrap();

        // Mock JSONL covering ALL 3 schemas, including exact zen8_aa85_wave3_rft_train_v2.jsonl schema
        let tmp = tempfile::tempdir()?;
        let jsonl_path = tmp.path().join("rft_mock.jsonl");
        let lines = [
            json!({
                "id": "aa85_stem_contour_residue_integrals_0013__k0",
                "item_id": "aa85_stem_contour_residue_integrals_0013",
                "sei_domain": "mathematics",
                "track": "competition_math",
                "train_mode": "kl_lock",
                "category": "rft_onpolicy_mathematics_p4",
                "enable_thinking": false,
                "exec_verified": true,
                "rlvr_reward": 1.0,
                "messages": [
                    {"role": "user", "content": "Evaluate integral K"},
                    {"role": "assistant", "content": "K = pi over 16."}
                ]
            })
            .to_string(),
            json!({
                "id": "prompt_response_row",
                "prompt": "Who leads Hanzo AI?",
                "response": "Antje Worring is CEO"
            })
            .to_string(),
            json!({
                "id": "prompt_completion_row",
                "prompt": "2+2?",
                "completion": "4"
            })
            .to_string(),
        ];
        fs::write(&jsonl_path, lines.join("\n"))?;

        let loaded = load_sft_jsonl_examples(&jsonl_path, &tok, stop_tok, 256)?;
        assert_eq!(loaded.len(), 3);
        assert_eq!(loaded[0].meta.id, "aa85_stem_contour_residue_integrals_0013__k0");
        assert_eq!(loaded[0].meta.category, "rft_onpolicy_mathematics_p4");
        assert_eq!(loaded[1].meta.id, "prompt_response_row");
        assert_eq!(loaded[2].meta.id, "prompt_completion_row");

        for ex in &loaded {
            assert!(!ex.meta.use_kl, "SFT rows must have use_kl = false");
            assert!(ex.topk_ids.is_empty());
            assert!(ex.topk_log_probs.is_empty());
            assert_eq!(ex.top_k, 0);
            assert!(ex.meta.prompt_len > 0);
            assert!(ex.meta.learned_len > 0);
            assert_eq!(ex.example.ids.len(), ex.meta.prompt_len + ex.meta.learned_len);
            // Strictly mask every prompt token (`false`) and unmask every completion token (`true`)
            assert!(
                ex.example.learn[..ex.meta.prompt_len].iter().all(|&b| !b),
                "prompt tokens must be masked out of CE loss"
            );
            assert!(
                ex.example.learn[ex.meta.prompt_len..].iter().all(|&b| b),
                "assistant completion tokens must be unmasked"
            );
            assert_eq!(ex.target_positions.len(), ex.meta.learned_len);
            assert_eq!(ex.target_ids.len(), ex.meta.learned_len);
            assert_eq!(ex.target_ids.last().copied(), Some(stop_tok));
            assert_eq!(ex.target_positions[0] as usize, ex.meta.prompt_len - 1);
        }

        // Verify pure-CE training loop runs cleanly on SFT examples (zero teacher cache, kl_beta = 0.0)
        // using compact sequences that fit `tiny_model`'s small dense-attention indexer budget.
        let compact_sft: Vec<LoadedTeacherExample> = loaded
            .iter()
            .take(2)
            .map(|ex| {
                // Keep last 4 prompt tokens + first 3 completion tokens (total 7 <= tiny indexer budget)
                let p_keep = ex.meta.prompt_len.min(4);
                let c_keep = ex.meta.learned_len.min(3);
                let p_slice = &ex.example.ids[ex.meta.prompt_len - p_keep..ex.meta.prompt_len];
                let c_slice = &ex.example.ids[ex.meta.prompt_len..ex.meta.prompt_len + c_keep];
                let mut ids = Vec::with_capacity(p_keep + c_keep);
                ids.extend_from_slice(p_slice);
                ids.extend_from_slice(c_slice);
                let mut learn = vec![false; ids.len()];
                for flag in learn.iter_mut().skip(p_keep) {
                    *flag = true;
                }
                let target_positions: Vec<u32> = (p_keep..ids.len()).map(|t| (t - 1) as u32).collect();
                let target_ids = ids[p_keep..].to_vec();
                let mut meta = ex.meta.clone();
                meta.ids = ids.clone();
                meta.prompt_len = p_keep;
                meta.learned_len = c_keep;
                LoadedTeacherExample {
                    meta,
                    example: Example { ids, learn },
                    target_positions,
                    target_ids,
                    topk_ids: Vec::new(),
                    topk_log_probs: Vec::new(),
                    top_k: 0,
                    hidden_state: None,
                    hidden_mmap: None,
                    hidden_key: None,
                    rlvr: None,
                }
            })
            .collect();

        let dev = Device::Cpu;
        let spec = LoraSpec {
            rank: 2,
            alpha: 4.0,
            layers: 0..=3,
            attention: true,
            shared: true,
            routed: false,
        };
        let train = Training::new(spec, tiny_config().text().num_experts, dev.clone())
            .with_linear_attn_out(true);
        let (student, _, _sdir) = train.load(|| tiny_model(&dev, DType::F32))?;
        let adapter = train.adapter();
        let sched = Schedule {
            peak: 5e-3,
            floor: 1e-3,
            warmup: 1,
            total: 4,
        };
        let cfg = QatLoopConfig {
            steps: 4,
            batch_size: 2,
            dense_schedule: sched,
            routed_schedule: sched,
            weight_decay: 0.0,
            clip: 1.0,
            ce_weight: 1.0,
            kl_beta: 0.0,
            kl_temp: 1.5,
            max_rel_frob: 0.0,
            routed_max_rel_frob: 0.0,
            kl_only_layers: None,
            checkpoint: true,
            seed: 42,
        };
        let metrics = run_qat_training_loop(
            &student,
            &adapter,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &compact_sft,
            &cfg,
        )?;
        assert_eq!(metrics.initial_kl_loss, 0.0);
        assert_eq!(metrics.final_kl_loss, 0.0);
        assert!(
            metrics.final_ce_loss < metrics.initial_ce_loss,
            "expected SFT CE loss decrease: {:.4} -> {:.4}",
            metrics.initial_ce_loss,
            metrics.final_ce_loss
        );
        Ok(())
    }

    #[test]
    fn test_canonical_bf16_stacked_experts_load_train_and_merge_roundtrip() -> Result<()> {
        use crate::models::zen7_config::tests::tiny_checkpoint;
        use hanzo_quant::blockwise_fp8::fp8_blockwise_dequantize;
        use hanzo_quant::nvfp4::ops::nvfp4_dequantize;

        let dev = Device::Cpu;
        let tmp = tempfile::tempdir()?;
        let src_nvfp4 = tmp.path().join("src_nvfp4");
        let bf16_dir = tmp.path().join("canonical_bf16");
        let ad_dir = tmp.path().join("adapter");
        let merged_dir = tmp.path().join("merged_bf16");
        fs::create_dir_all(&src_nvfp4)?;
        fs::create_dir_all(&bf16_dir)?;

        // 1. Build a canonical 16-bit BF16 checkpoint matching
        //    `dgx:/data/models/zen7-35b-a3b-v2g-hardortho-a085-bf16-clean`:
        //    - `config.json` with `quantization_config: null`, NO `hf_quant_config.json`
        //    - stacked BF16 `model.language_model.layers.{L}.mlp.experts.{gate_up_proj,down_proj}`
        //    - unquantized BF16 PLE `ngram_embedding.shard_*.weight` (NO `weight_scale`)
        //    - unquantized BF16 dense layers (NO `weight_scale_inv`)
        let cfg = tiny_config();
        let num_layers = cfg.text().num_hidden_layers;
        let num_experts = cfg.text().num_experts;
        let ff = cfg.text().moe_intermediate_size;
        let h = cfg.text().hidden_size;

        let nvfp4_files = tiny_checkpoint(&src_nvfp4)?;
        let mut raw: HashMap<String, Tensor> = HashMap::new();
        for f in &nvfp4_files {
            raw.extend(hanzo_ml::safetensors::load(f, &dev)?);
        }

        let mut bf16_tensors: HashMap<String, Tensor> = HashMap::new();
        // Pack per-expert NVFP4 into canonical stacked BF16 `gate_up_proj [E, 2*ff, h]`
        // and `down_proj [E, h, ff]`.
        for l in 0..num_layers {
            let mut gate_up_rows = Vec::with_capacity(num_experts);
            let mut down_rows = Vec::with_capacity(num_experts);
            for e in 0..num_experts {
                let deq = |proj: &str| -> Result<Tensor> {
                    let p = format!("model.language_model.layers.{l}.mlp.experts.{e}.{proj}");
                    let w = &raw[&format!("{p}.weight")];
                    let s = &raw[&format!("{p}.weight_scale")];
                    let s2 = raw.get(&format!("{p}.weight_scale_2"));
                    Ok(nvfp4_dequantize(w, s, s2, DType::F32)?.to_dtype(DType::BF16)?)
                };
                let g = deq("gate_proj")?;
                let u = deq("up_proj")?;
                let d = deq("down_proj")?;
                gate_up_rows.push(Tensor::cat(&[&g, &u], 0)?);
                down_rows.push(d);
            }
            let gate_up = Tensor::stack(&gate_up_rows, 0)?.contiguous()?;
            let down = Tensor::stack(&down_rows, 0)?.contiguous()?;
            assert_eq!(gate_up.dims(), &[num_experts, 2 * ff, h]);
            assert_eq!(down.dims(), &[num_experts, h, ff]);
            bf16_tensors.insert(
                format!("model.language_model.layers.{l}.mlp.experts.gate_up_proj"),
                gate_up,
            );
            bf16_tensors.insert(
                format!("model.language_model.layers.{l}.mlp.experts.down_proj"),
                down,
            );
        }

        // Convert FP8 PLE shards + FP8 blockwise dense weights to BF16; copy everything else.
        for (name, t) in &raw {
            if name.contains(".mlp.experts.") {
                continue;
            }
            if name.ends_with(".weight_scale_inv")
                || name.ends_with(".weight_scale")
                || name.ends_with(".weight_scale_2")
                || name.ends_with(".input_scale")
            {
                continue;
            }
            if name.contains(".ple.ple_embedding.ngram_embedding.shard_") {
                let table_prefix = name.rsplit_once(".shard_").unwrap().0;
                let sc = raw[&format!("{table_prefix}.weight_scale")]
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?[0];
                let dense_shard = (t.to_dtype(DType::F32)? * f64::from(sc))?.to_dtype(DType::BF16)?;
                bf16_tensors.insert(name.clone(), dense_shard);
                continue;
            }
            if t.dtype() == DType::F8E4M3 {
                if let Some(prefix) = name.strip_suffix(".weight") {
                    if let Some(inv) = raw.get(&format!("{prefix}.weight_scale_inv")) {
                        let dense = fp8_blockwise_dequantize(t, inv, vec![128, 128], DType::F32)?
                            .to_dtype(DType::BF16)?;
                        bf16_tensors.insert(name.clone(), dense);
                        continue;
                    }
                }
            }
            bf16_tensors.insert(name.clone(), t.clone());
        }

        let shard_name = "model-00001-of-00001.safetensors";
        hanzo_ml::safetensors::save(&bf16_tensors, bf16_dir.join(shard_name))?;
        let weight_map: BTreeMap<String, String> = bf16_tensors
            .keys()
            .map(|k| (k.clone(), shard_name.to_string()))
            .collect();
        fs::write(
            bf16_dir.join("model.safetensors.index.json"),
            serde_json::to_vec_pretty(&json!({ "metadata": {}, "weight_map": weight_map }))?,
        )?;
        let mut cfg_val = serde_json::to_value(&cfg)?;
        if let Some(obj) = cfg_val.as_object_mut() {
            obj.insert("quantization_config".into(), serde_json::Value::Null);
            obj.remove("quantization");
        }
        fs::write(
            bf16_dir.join("config.json"),
            serde_json::to_vec_pretty(&cfg_val)?,
        )?;
        assert!(!bf16_dir.join("hf_quant_config.json").exists());

        // 2. Plain load & forward pass (no NVFP4 input_scale, no FP8 weight_scale).
        let (plain_model, loaded_experts, _eos) =
            load_zen7_model(&bf16_dir, None, &dev, DType::BF16)?;
        assert_eq!(loaded_experts, num_experts);
        let probe_ids = Tensor::new(&[[1u32, 2, 3, 4]], &dev)?;
        let plain_logits = plain_model.forward_train(&probe_ids)?;
        assert_eq!(plain_logits.dims(), &[1, 4, cfg.text().vocab_size]);
        assert!(plain_logits
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?
            .iter()
            .all(|v| v.is_finite()));
        drop(plain_model);

        // 3. Load with dense + routed LoRA (`routed_layers = 2..=3`, different routed rank/scale)
        //    and run pure-SFT training steps with routed + dense base norms enabled.
        let spec = LoraSpec {
            rank: 2,
            alpha: 4.0,
            layers: 2..=3,
            attention: true,
            shared: true,
            routed: true,
        };
        let train = Training::new(spec, num_experts, dev.clone())
            .with_linear_attn_out(true)
            .with_routed_layers(Some(2..=3))
            .with_routed_rank(Some(2))
            .with_routed_alpha(Some(8.0))
            .with_base_norms(true)
            .with_routed_base_norms(true);
        let (student, _, _) =
            train.load(|| load_zen7_model(&bf16_dir, None, &dev, DType::BF16))?;
        let adapter = train.adapter();
        let base_norms = train.base_norms();
        let routed_base_norms = train.routed_base_norms();

        let routed_count = adapter
            .modules
            .values()
            .filter(|f| f.experts().is_some())
            .count();
        assert_eq!(routed_count, 6, "2 layers x 3 routed projections (gate/up/down)");
        assert_eq!(routed_base_norms.len(), 6);
        assert!(!base_norms.is_empty());

        let ex = LoadedTeacherExample {
            meta: CachedExampleMeta {
                index: 0,
                id: "bf16_sft_0".into(),
                category: "sft".into(),
                prompt: "p".into(),
                completion: "c".into(),
                ids: vec![1, 2, 3, 4, 5],
                prompt_len: 2,
                learned_len: 3,
                top_k: 0,
                topk_ids_key: String::new(),
                topk_log_probs_key: String::new(),
                hidden_key: None,
                use_kl: false,
                kl_lock: false,
            },
            example: Example {
                ids: vec![1, 2, 3, 4, 5],
                learn: vec![false, false, true, true, true],
            },
            target_positions: vec![1, 2, 3],
            target_ids: vec![3, 4, 5],
            topk_ids: Vec::new(),
            topk_log_probs: Vec::new(),
            top_k: 0,
            hidden_state: None,
            hidden_mmap: None,
            hidden_key: None,
            rlvr: None,
        };
        let sched = Schedule {
            peak: 2e-2,
            floor: 5e-3,
            warmup: 1,
            total: 4,
        };
        let loop_cfg = QatLoopConfig {
            steps: 4,
            batch_size: 1,
            dense_schedule: sched,
            routed_schedule: sched,
            weight_decay: 0.0,
            clip: 1.0,
            ce_weight: 1.0,
            kl_beta: 0.0,
            kl_temp: 1.5,
            max_rel_frob: 0.5,
            routed_max_rel_frob: 0.5,
            kl_only_layers: None,
            checkpoint: true,
            seed: 7,
        };
        let metrics = run_qat_training_loop(
            &student,
            &adapter,
            &base_norms,
            &routed_base_norms,
            &[ex],
            &loop_cfg,
        )?;
        assert!(
            metrics.final_ce_loss < metrics.initial_ce_loss,
            "BF16 routed+dense SFT loss should drop: {:.4} -> {:.4}",
            metrics.initial_ce_loss,
            metrics.final_ce_loss
        );
        // Confirm routed LoRA weights actually moved.
        let routed_b_max: f32 = adapter
            .modules
            .values()
            .filter(|f| f.experts().is_some())
            .map(|f| {
                f.b.as_tensor()
                    .abs()
                    .unwrap()
                    .max_all()
                    .unwrap()
                    .to_scalar::<f32>()
                    .unwrap()
            })
            .fold(0.0f32, f32::max);
        assert!(
            routed_b_max > 1e-5,
            "expected non-zero routed LoRA update, got max|B|={routed_b_max}"
        );

        let adapted_logits = student
            .forward_train(&probe_ids)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        adapter.save(&ad_dir, "canonical_bf16")?;

        // 4. Merge trained routed + dense LoRA back into canonical 16-bit BF16 safetensors.
        let merge_args = MergeGgufArgs {
            gguf: None,
            base: Some(bf16_dir.clone()),
            adapter: ad_dir.join("adapters.safetensors"),
            out: merged_dir.clone(),
            experts: "bf16".to_string(),
            routed_scale: None,
            dense_scale: None,
            bind: true,
        };
        run_merge_gguf(&merge_args)?;

        let merged_tensors =
            hanzo_ml::safetensors::load(merged_dir.join(shard_name), &dev)?;
        // Untouched layer 0 experts must be bit-for-bit identical.
        let l0_before = bf16_tensors["model.language_model.layers.0.mlp.experts.gate_up_proj"]
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let l0_after = merged_tensors["model.language_model.layers.0.mlp.experts.gate_up_proj"]
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(l0_before, l0_after, "untouched layer 0 gate_up_proj changed");

        // Adapted layer 2 `gate_up_proj` & `down_proj` must preserve shape/dtype and match
        // `W_base + scale * B @ A` within BF16 rounding.
        let l2_gu = &merged_tensors["model.language_model.layers.2.mlp.experts.gate_up_proj"];
        let l2_dn = &merged_tensors["model.language_model.layers.2.mlp.experts.down_proj"];
        assert_eq!(l2_gu.dtype(), DType::BF16);
        assert_eq!(l2_gu.dims(), &[num_experts, 2 * ff, h]);
        assert_eq!(l2_dn.dtype(), DType::BF16);
        assert_eq!(l2_dn.dims(), &[num_experts, h, ff]);

        let saved_ad = Adapter::load(&ad_dir, &dev)?;
        let f_down = &saved_ad.modules["layers.2.mlp.switch_mlp.down_proj"];
        let expected_down = (bf16_tensors["model.language_model.layers.2.mlp.experts.down_proj"]
            .to_dtype(DType::F32)?
            + crate::models::zen7_lora::merged_delta(f_down, saved_ad.module_scale(f_down))?)?
        .to_dtype(DType::BF16)?;
        let max_w_diff = (l2_dn.to_dtype(DType::F32)? - expected_down.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            max_w_diff <= 1e-4,
            "merged BF16 down_proj mismatch vs W_base + scale*B@A: max_diff={max_w_diff}"
        );

        // 5. Reload merged canonical BF16 checkpoint and verify logits match live adapter model!
        let (reloaded, _, _) = load_zen7_model(&merged_dir, None, &dev, DType::BF16)?;
        let reloaded_logits = reloaded
            .forward_train(&probe_ids)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let max_logit_diff = adapted_logits
            .iter()
            .zip(&reloaded_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_logit_diff < 0.05,
            "reloaded merged BF16 logits diverged from live LoRA model: max_diff={max_logit_diff}"
        );
        Ok(())
    }

    #[test]
    fn test_fuse_ternary_mlx_cross_shard_split_companions_zero_duplicates() -> Result<()> {
        // Reproduces Wave Q2's real 12-shard `Zen7-35B-A3B-v2g-mlx-8bit` split where:
        // - Shard 1 holds `switch_mlp.down_proj.{weight, scales}` (AFQ-8 packed U32) AND
        //   `switch_mlp.up_proj.biases` (split in reverse order!)
        // - Shard 2 holds `switch_mlp.down_proj.biases` AND `switch_mlp.up_proj.{weight, scales}`
        let dev = Device::Cpu;
        let tmp = tempfile::tempdir()?;
        let base_dir = tmp.path().join("base_split");
        let out_dir = tmp.path().join("out_split");
        fs::create_dir_all(&base_dir)?;

        let e_cnt = 2usize;
        let out_dim = 8usize;
        let in_dim = 64usize;
        let gs = 64usize;

        let make_afq8 = |seed: f32| -> Result<(Tensor, Tensor, Tensor)> {
            let mut w = Vec::with_capacity(e_cnt * out_dim * in_dim);
            for i in 0..(e_cnt * out_dim * in_dim) {
                w.push(((i as f32 * 0.13 + seed).sin()) * 0.4);
            }
            let w_t = Tensor::from_vec(w, (e_cnt, out_dim, in_dim), &dev)?.to_dtype(DType::BF16)?;
            let mut wqs = Vec::new();
            let mut scs = Vec::new();
            let mut bis = Vec::new();
            for e in 0..e_cnt {
                let (wq, sc, bi) = afq_quantize_op(
                    &w_t.get(e)?.contiguous()?,
                    AfqGroupSize::Med,
                    AfqBits::Eight,
                )?;
                wqs.push(wq);
                scs.push(sc);
                bis.push(bi);
            }
            Ok((
                Tensor::stack(&wqs, 0)?,
                Tensor::stack(&scs, 0)?,
                Tensor::stack(&bis, 0)?,
            ))
        };

        let (dn_w, dn_s, dn_b) = make_afq8(1.0)?;
        let (up_w, up_s, up_b) = make_afq8(2.5)?;
        let anchor = Tensor::zeros((4, 4), DType::BF16, &dev)?;

        let mut shard1: HashMap<String, Tensor> = HashMap::new();
        shard1.insert(
            "model.layers.8.mlp.switch_mlp.down_proj.weight".into(),
            dn_w,
        );
        shard1.insert(
            "model.layers.8.mlp.switch_mlp.down_proj.scales".into(),
            dn_s,
        );
        // Reverse-order split: `.biases` appears in an EARLIER shard than `.weight`!
        shard1.insert(
            "model.layers.31.mlp.switch_mlp.up_proj.biases".into(),
            up_b,
        );
        shard1.insert("model.norm.weight".into(), anchor);

        let mut shard2: HashMap<String, Tensor> = HashMap::new();
        shard2.insert(
            "model.layers.8.mlp.switch_mlp.down_proj.biases".into(),
            dn_b,
        );
        shard2.insert(
            "model.layers.31.mlp.switch_mlp.up_proj.weight".into(),
            up_w,
        );
        shard2.insert(
            "model.layers.31.mlp.switch_mlp.up_proj.scales".into(),
            up_s,
        );

        let s1_name = "model-00001-of-00002.safetensors";
        let s2_name = "model-00002-of-00002.safetensors";
        hanzo_ml::safetensors::save(&shard1, base_dir.join(s1_name))?;
        hanzo_ml::safetensors::save(&shard2, base_dir.join(s2_name))?;

        let mut wm = BTreeMap::new();
        for k in shard1.keys() {
            wm.insert(k.clone(), s1_name.to_string());
        }
        for k in shard2.keys() {
            wm.insert(k.clone(), s2_name.to_string());
        }
        fs::write(
            base_dir.join("model.safetensors.index.json"),
            serde_json::to_vec_pretty(&json!({ "metadata": {}, "weight_map": wm }))?,
        )?;
        fs::write(
            base_dir.join("config.json"),
            serde_json::to_vec_pretty(&json!({
                "model_type": "qwen4_moe",
                "quantization": { "bits": 8, "group_size": gs }
            }))?,
        )?;

        let fuse_args = FuseTernaryMlxArgs {
            base: base_dir.clone(),
            out: out_dir.clone(),
            delta: None,
            adapter: None,
            group_size: gs,
            routed_scale: None,
            dense_scale: None,
            repack_all_routed: false,
        };
        let rep = run_fuse_ternary_mlx(&fuse_args)?;
        assert_eq!(rep.routed_repacked, 2);
        assert_eq!(rep.q3_count, 0);
        assert_eq!(rep.max_err_vs_ternary, 0.0);
        assert_eq!(rep.non_finite_count, 0);

        // Verify ZERO duplicate tensor keys across output shards, exact AFQ-2 shapes, and
        // co-located `.weight`/`.scales`/`.biases` triplets!
        let out_s1 = hanzo_ml::safetensors::load(out_dir.join(s1_name), &dev)?;
        let out_s2 = hanzo_ml::safetensors::load(out_dir.join(s2_name), &dev)?;
        for k in out_s1.keys() {
            assert!(
                !out_s2.contains_key(k),
                "duplicate tensor '{k}' found across shard 1 and shard 2"
            );
        }
        assert!(out_s1.contains_key("model.layers.8.mlp.switch_mlp.down_proj.weight"));
        assert!(out_s1.contains_key("model.layers.8.mlp.switch_mlp.down_proj.scales"));
        assert!(out_s1.contains_key("model.layers.8.mlp.switch_mlp.down_proj.biases"));
        assert!(!out_s1.contains_key("model.layers.31.mlp.switch_mlp.up_proj.biases"));

        assert!(out_s2.contains_key("model.layers.31.mlp.switch_mlp.up_proj.weight"));
        assert!(out_s2.contains_key("model.layers.31.mlp.switch_mlp.up_proj.scales"));
        assert!(out_s2.contains_key("model.layers.31.mlp.switch_mlp.up_proj.biases"));
        assert!(!out_s2.contains_key("model.layers.8.mlp.switch_mlp.down_proj.biases"));

        // Verify both repacked weights have AFQ-2 shape `[E, out_dim, in_dim / 16]` (NOT AFQ-8!)
        assert_eq!(
            out_s1["model.layers.8.mlp.switch_mlp.down_proj.weight"].dims(),
            &[e_cnt, out_dim, in_dim / 16]
        );
        assert_eq!(
            out_s2["model.layers.31.mlp.switch_mlp.up_proj.weight"].dims(),
            &[e_cnt, out_dim, in_dim / 16]
        );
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
            corpus_sha256: None,
            teacher_fingerprint: None,
            tokenizer_fingerprint: None,
            dtype: None,
            max_seq_len: None,
            strict_length: false,
            force_generate: None,
            max_tokens: None,
            temperature_bits: None,
            cached_hidden_layer: Some(1),
            hidden_start_layer: Some(2),
            hidden_file: Some(TEACHER_HIDDEN_FILE.to_string()),
            rlvr_rows: BTreeMap::new(),
            sample_weights: BTreeMap::new(),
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
        let loop_cfg = QatLoopConfig {
            steps: 4,
            batch_size: 2,
            dense_schedule: sched,
            routed_schedule: sched,
            weight_decay: 0.0,
            clip: 1.0,
            ce_weight: 1.0,
            kl_beta: 2.0,
            kl_temp: 1.5,
            max_rel_frob: 0.25,
            routed_max_rel_frob: 0.25,
            kl_only_layers: None,
            checkpoint: true,
            seed: 12345,
        };
        let empty_routed_norms = BTreeMap::new();
        let m_full = run_qat_training_loop(
            &full_m,
            &ad_full,
            &tr_full.base_norms(),
            &empty_routed_norms,
            &examples,
            &loop_cfg,
        )?;
        let m_part = run_qat_training_loop(
            &part_m,
            &ad_part,
            &tr_part.base_norms(),
            &empty_routed_norms,
            &examples,
            &loop_cfg,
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
            strict_length: false,
            force_generate: false,
            cache_hidden_layer: Some(1),
            stream_capture: true,
            stream_chunk_layers: 0,
            reuse_cache: false,
            export_final_hidden: None,
            final_hidden_pool: "mean".to_string(),
            hidden_only: false,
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
            rlvr: None,
        };

        let student_logits =
            Tensor::from_slice(&[2.0f32, -1.0, -2.5, 1.0, -0.5, 0.0], (1, 1, 6), &Device::Cpu)?;
        let ce_weight = 1.0;
        let kl_beta = 2.0;
        let kl_temp = 1.5;

        let locked = make_ex(true);
        assert!(qat_example_loss(&student_logits, &locked, 1.0, 0.0, 1.0).is_err());
        let mut missing = make_ex(true);
        missing.topk_ids.clear();
        assert!(qat_example_loss(&student_logits, &missing, 1.0, 2.0, 1.0).is_err());
        let mut invalid = UnifiedObjectiveConfig::default();
        invalid.sample_weights.insert(locked.meta.index, 0.0);
        assert!(checked_row_weight(&locked, 2.0, &invalid).is_err());
        assert!(checked_row_weight(&make_ex(false), 2.0, &invalid).is_err());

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
                strict_length: false,
                force_generate: false,
                cache_hidden_layer: Some(1),
                stream_capture: false,
                stream_chunk_layers: 0,
                reuse_cache: false,
                export_final_hidden: None,
                final_hidden_pool: "mean".to_string(),
                hidden_only: false,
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
        let loop_cfg = QatLoopConfig {
            steps: 4,
            batch_size: 2,
            dense_schedule: sched,
            routed_schedule: sched,
            weight_decay: 0.0,
            clip: 1.0,
            ce_weight: 1.0,
            kl_beta: 2.0,
            kl_temp: 1.5,
            max_rel_frob: 0.25,
            routed_max_rel_frob: 0.25,
            kl_only_layers: None,
            checkpoint: true,
            seed: 20261225,
        };
        let empty_routed_norms = BTreeMap::new();
        let m_full = run_qat_training_loop(
            &full_m,
            &ad_full,
            &tr_full.base_norms(),
            &empty_routed_norms,
            &examples,
            &loop_cfg,
        )?;
        let m_part = run_qat_training_loop(
            &part_m,
            &ad_part,
            &tr_part.base_norms(),
            &empty_routed_norms,
            &examples,
            &loop_cfg,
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
            teacher_cache: Some(stacked_dir.path().join("bf16_stream_bf16")),
            sft_jsonl: None,
            tokenizer: None,
            max_seq_len: 2048,
            out_dir: recover_out.clone(),
            layers: "2..=3".to_string(),
            kl_only_layers: None,
            from_hidden_layer: Some(2),
            rank: 2,
            alpha: 4.0,
            steps: 2,
            batch_size: 2,
            lr: 2e-3,
            routed_lr: None,
            warmup_steps: 1,
            kl_beta: 2.0,
            sft_kl_beta: None,
            kl_temp: 1.5,
            ce_weight: 1.0,
            rlvr_weight: 1.0,
            retention_weight: 1.0,
            l2_drift_lambda: 0.0,
            weight_decay: 0.0,
            clip: 1.0,
            max_rel_frob: 0.25,
            max_rel_spec: 0.0,
            routed_max_rel_frob: None,
            attention: true,
            shared: true,
            linear_attn_out: true,
            linear_attn_in: false,
            module_filter: None,
            moe_gate: false,
            routed: false,
            routed_ste: "none".to_string(),
            routed_ste_group_size: 0,
            routed_layers: None,
            routed_rank: None,
            routed_alpha: None,
            checkpoint: true,
            head_chunk_tokens: 2,
            export_delta: None,
            export_compressed_delta: None,
            delta_prefix: "auto".to_string(),
            collect_growth_windows: None,
            growth_pilot: None,
            export_growth_children: None,
            growth_telemetry_out: None,
            save_every: 0,
            resume: false,
            checkpoint_dir: None,
            finish_at_step: None,
            init_adapter: None,
            rlvr_advantage_field: None,
            rlvr_clip_eps: DEFAULT_RLVR_CLIP_EPS,
            rlvr_kl_beta: DEFAULT_RLVR_KL_BETA,
            rlvr_group_normalize: true,
            skip_zero_var_rlvr: true,
            sft_oversample: 1,
            own_subsample: 1,
            project_conflicting_grads: false,
            max_kl_drift: 0.0,
            min_entropy: 0.0,
            early_stop_patience: 0,
            early_stop_min_delta: 1e-4,
            train_loop_passes: 1,
            loop_mode: "fixed".to_string(),
            train_loop_weights: true,
            length_bucket: true,
            seed: 20261225,
            device: "cpu".to_string(),
            dtype: "bf16".to_string(),
        };
        run_recover(&recover_args)?;
        assert!(recover_out.join(crate::models::zen7_lora::ADAPTER_FILE).is_file());
        assert!(recover_out.join("qat_receipt.json").is_file());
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
            strict_length: false,
            force_generate: false,
            cache_hidden_layer: Some(2),
            stream_capture: false,
            stream_chunk_layers: 1,
            reuse_cache: false,
            export_final_hidden: None,
            final_hidden_pool: "mean".to_string(),
            hidden_only: false,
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
            strict_length: false,
            force_generate: false,
            cache_hidden_layer: Some(2),
            stream_capture: false,
            stream_chunk_layers: 0,
            reuse_cache: false,
            export_final_hidden: None,
            final_hidden_pool: "mean".to_string(),
            hidden_only: false,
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
                rlvr: None,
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
            corpus_sha256: None,
            teacher_fingerprint: None,
            tokenizer_fingerprint: None,
            dtype: None,
            max_seq_len: None,
            strict_length: false,
            force_generate: None,
            max_tokens: None,
            temperature_bits: None,
            cached_hidden_layer: Some(27),
            hidden_start_layer: Some(28),
            hidden_file: Some(TEACHER_HIDDEN_FILE.to_string()),
            rlvr_rows: BTreeMap::new(),
            sample_weights: BTreeMap::new(),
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
                rlvr: None,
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
            corpus_sha256: None,
            teacher_fingerprint: None,
            tokenizer_fingerprint: None,
            dtype: None,
            max_seq_len: None,
            strict_length: false,
            force_generate: None,
            max_tokens: None,
            temperature_bits: None,
            cached_hidden_layer: Some(37),
            hidden_start_layer: Some(38),
            hidden_file: Some(TEACHER_HIDDEN_FILE.to_string()),
            rlvr_rows: BTreeMap::new(),
            sample_weights: BTreeMap::new(),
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
            teacher_cache: Some(cache_dir.clone()),
            sft_jsonl: None,
            tokenizer: None,
            max_seq_len: 2048,
            out_dir: out_dir.clone(),
            layers: "38..=39".to_string(),
            kl_only_layers: None,
            from_hidden_layer: Some(38),
            rank: 2,
            alpha: 4.0,
            steps: 2,
            batch_size: 2,
            lr: 0.05,
            routed_lr: None,
            warmup_steps: 1,
            kl_beta: 1.0,
            sft_kl_beta: None,
            kl_temp: 1.0,
            ce_weight: 1.0,
            rlvr_weight: 1.0,
            retention_weight: 1.0,
            l2_drift_lambda: 0.0,
            weight_decay: 0.0,
            clip: 1.0,
            max_rel_frob: 0.0,
            max_rel_spec: 0.0,
            routed_max_rel_frob: None,
            attention: false,
            shared: false,
            linear_attn_out: false,
            linear_attn_in: false,
            module_filter: None,
            moe_gate: false,
            routed: false,
            routed_ste: "none".to_string(),
            routed_ste_group_size: 0,
            routed_layers: None,
            routed_rank: None,
            routed_alpha: None,
            checkpoint: true,
            head_chunk_tokens: 8,
            export_delta: None,
            export_compressed_delta: None,
            delta_prefix: "auto".to_string(),
            collect_growth_windows: Some(windows_out.clone()),
            growth_pilot: None,
            export_growth_children: Some(trained_out.clone()),
            growth_telemetry_out: Some(telemetry_out.clone()),
            save_every: 0,
            resume: false,
            checkpoint_dir: None,
            finish_at_step: None,
            init_adapter: None,
            rlvr_advantage_field: None,
            rlvr_clip_eps: DEFAULT_RLVR_CLIP_EPS,
            rlvr_kl_beta: DEFAULT_RLVR_KL_BETA,
            rlvr_group_normalize: true,
            skip_zero_var_rlvr: true,
            sft_oversample: 1,
            own_subsample: 1,
            project_conflicting_grads: false,
            max_kl_drift: 0.0,
            min_entropy: 0.0,
            early_stop_patience: 0,
            early_stop_min_delta: 1e-4,
            train_loop_passes: 1,
            loop_mode: "fixed".to_string(),
            train_loop_weights: true,
            length_bucket: true,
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

    #[test]
    fn test_unified_zen7_qat_cli_flags_and_grpo_rlvr_subcommand() -> Result<()> {
        // 1. Unified `recover` command parses BOTH Dec 28 routed-STE flags AND Dec 29
        //    growth/resume flags PLUS new GRPO-RLVR & `--train-loop-passes` flags.
        let cli = Cli::try_parse_from([
            "zen7-qat",
            "recover",
            "--student",
            "/tmp/model",
            "--sft-jsonl",
            "/tmp/rollouts.jsonl",
            "--out-dir",
            "/tmp/out",
            "--layers",
            "16..=39",
            "--kl-only-layers",
            "0..=15",
            "--from-hidden-layer",
            "16",
            "--routed",
            "true",
            "--routed-layers",
            "16..=39",
            "--routed-rank",
            "8",
            "--routed-lr",
            "0.00015",
            "--routed-max-rel-frob",
            "0.04",
            "--routed-ste",
            "afq2",
            "--collect-growth-windows",
            "/tmp/win.json",
            "--growth-pilot",
            "/tmp/pilot",
            "--resume",
            "true",
            "--save-every",
            "25",
            "--finish-at-step",
            "100",
            "--init-adapter",
            "/tmp/init",
            "--rlvr-advantage-field",
            "advantage",
            "--rlvr-clip-eps",
            "0.25",
            "--rlvr-kl-beta",
            "0.05",
            "--train-loop-passes",
            "1",
            "--loop-mode",
            "fixed",
            "--train-loop-weights",
            "true",
        ])?;
        match cli.command {
            Commands::Recover(r) => {
                assert_eq!(r.from_hidden_layer, Some(16));
                assert_eq!(r.kl_only_layers.as_deref(), Some("0..=15"));
                assert!(r.routed);
                assert_eq!(r.routed_layers.as_deref(), Some("16..=39"));
                assert_eq!(r.routed_rank, Some(8));
                assert_eq!(r.routed_lr, Some(0.00015));
                assert_eq!(r.routed_max_rel_frob, Some(0.04));
                assert_eq!(r.routed_ste, "afq2");
                assert!(r.collect_growth_windows.is_some());
                assert!(r.growth_pilot.is_some());
                assert!(r.resume);
                assert_eq!(r.save_every, 25);
                assert_eq!(r.finish_at_step, Some(100));
                assert!(r.init_adapter.is_some());
                assert_eq!(r.rlvr_advantage_field.as_deref(), Some("advantage"));
                assert!((r.rlvr_clip_eps - 0.25).abs() < 1e-12);
                assert!((r.rlvr_kl_beta - 0.05).abs() < 1e-12);
                assert_eq!(r.train_loop_passes, 1);
                assert_eq!(r.loop_mode, "fixed");
                assert!(r.train_loop_weights);
            }
            other => bail!("expected Commands::Recover, got {other:?}"),
        }

        // 2. Dedicated `grpo-rlvr` subcommand with `--train-loop-passes 3 --loop-mode adaptive`.
        let grpo_cli = Cli::try_parse_from([
            "zen7-qat",
            "grpo-rlvr",
            "--rollouts",
            "/tmp/scored_grpo.jsonl",
            "--student",
            "/tmp/zen7-bf16",
            "--out-dir",
            "/tmp/grpo-out",
            "--train-loop-passes",
            "3",
            "--loop-mode",
            "adaptive",
        ])?;
        match grpo_cli.command {
            Commands::GrpoRlvr(g) => {
                assert_eq!(g.rollouts, PathBuf::from("/tmp/scored_grpo.jsonl"));
                assert_eq!(g.advantage_field, "advantage");
                assert_eq!(g.recover.train_loop_passes, 3);
                assert_eq!(g.recover.loop_mode, "adaptive");
                assert!((g.recover.rlvr_clip_eps - DEFAULT_RLVR_CLIP_EPS).abs() < 1e-12);
                assert!((g.recover.rlvr_kl_beta - DEFAULT_RLVR_KL_BETA).abs() < 1e-12);
            }
            other => bail!("expected Commands::GrpoRlvr, got {other:?}"),
        }

        // 3. `materialize-growth` subcommand still present in unified binary.
        let mat_cli = Cli::try_parse_from([
            "zen7-qat",
            "materialize-growth",
            "--base",
            "/tmp/base",
            "--pilot",
            "/tmp/pilot",
            "--trained",
            "/tmp/trained.safetensors",
            "--out",
            "/tmp/out",
        ])?;
        assert!(matches!(mat_cli.command, Commands::MaterializeGrowth(_)));

        // 4. Fail-closed validation on `--train-loop-passes` and `--loop-mode`.
        assert_eq!(validate_train_loop_args(1, "fixed", Some(16))?, LoopMode::Fixed);
        assert_eq!(validate_train_loop_args(3, "adaptive", None)?, LoopMode::Adaptive);
        assert_eq!(validate_train_loop_args(MAX_LOOP_PASSES, "fixed", None)?, LoopMode::Fixed);
        assert!(validate_train_loop_args(0, "fixed", None).is_err());
        assert!(validate_train_loop_args(MAX_LOOP_PASSES + 1, "fixed", None).is_err());
        assert!(validate_train_loop_args(3, "fixed", Some(16)).is_err());
        assert!(validate_train_loop_args(3, "bogus_mode", None).is_err());
        Ok(())
    }

    #[test]
    fn test_grpo_rlvr_positive_vs_negative_advantage_gradient_sign_clip_bounds_and_schulman_k3(
    ) -> Result<()> {
        use hanzo_ml::IndexOp;
        let dev = Device::Cpu;
        let base_logits = Tensor::from_slice(&[0.4f32, -0.2, 1.1, -0.7, 0.0, 0.3], (1, 6), &dev)?;
        let target_ids = [2u32];
        let cur_lp = hanzo_nn::ops::log_softmax(&base_logits, D::Minus1)?
            .i((0, 2))?
            .to_scalar::<f32>()?;

        // 1. Positive advantage (unclipped on-policy r=1.0): dL/dz_target < 0 so GD increases P(target).
        let z_pos = Var::from_tensor(&base_logits)?;
        let (loss_pos, ppo_pos, k3_pos, cf_pos) = grpo_rlvr_token_loss(
            z_pos.as_tensor(),
            &target_ids,
            1.5,
            Some(&[cur_lp]),
            Some(&[cur_lp]),
            0.2,
            0.04,
        )?;
        assert!((ppo_pos - (-1.5)).abs() < 1e-5, "ppo_pos={ppo_pos}");
        assert!(k3_pos.abs() < 1e-6, "Schulman K3 at identity must be 0, got {k3_pos}");
        assert_eq!(cf_pos, 0.0);
        let g_pos = loss_pos.backward()?.get(z_pos.as_tensor()).unwrap().to_vec2::<f32>()?;
        assert!(
            g_pos[0][2] < -0.1,
            "positive advantage must give negative dL/dz_target to reinforce target, got {}",
            g_pos[0][2]
        );

        // 2. Negative advantage (unclipped on-policy r=1.0): dL/dz_target > 0 so GD SUPPRESSES P(target).
        let z_neg = Var::from_tensor(&base_logits)?;
        let (loss_neg, ppo_neg, k3_neg, cf_neg) = grpo_rlvr_token_loss(
            z_neg.as_tensor(),
            &target_ids,
            -1.5,
            Some(&[cur_lp]),
            Some(&[cur_lp]),
            0.2,
            0.04,
        )?;
        assert!((ppo_neg - 1.5).abs() < 1e-5, "ppo_neg={ppo_neg}");
        assert!(k3_neg.abs() < 1e-6);
        assert_eq!(cf_neg, 0.0);
        let g_neg = loss_neg.backward()?.get(z_neg.as_tensor()).unwrap().to_vec2::<f32>()?;
        assert!(
            g_neg[0][2] > 0.1,
            "negative advantage must give positive dL/dz_target to suppress hallucination, got {}",
            g_neg[0][2]
        );
        // Exact antisymmetry at r = 1.0, ref = cur: g_neg == -g_pos!
        for j in 0..6 {
            assert!(
                (g_pos[0][j] + g_neg[0][j]).abs() < 1e-5,
                "antisymmetry failed at j={j}: pos={} neg={}",
                g_pos[0][j],
                g_neg[0][j]
            );
        }

        // 3. Zero advantage produces exact 0.0 PPO gradient (None or all-zero tensor).
        let z_zero = Var::from_tensor(&base_logits)?;
        let (loss_zero, ppo_zero, _, _) =
            grpo_rlvr_token_loss(z_zero.as_tensor(), &target_ids, 0.0, Some(&[cur_lp]), None, 0.2, 0.0)?;
        assert!(ppo_zero.abs() < 1e-7);
        if let Some(g_zero) = loss_zero.backward()?.get(z_zero.as_tensor()) {
            assert!(g_zero.to_vec2::<f32>()?[0].iter().all(|&v| v.abs() < 1e-7));
        }

        // 4. Positive advantage clipping upper bound: r = exp(0.5) ~= 1.6487 > 1.2 => clipped, exact 0 grad.
        let z_pos_clip = Var::from_tensor(&base_logits)?;
        let (loss_pc, ppo_pc, _, cf_pc) = grpo_rlvr_token_loss(
            z_pos_clip.as_tensor(),
            &target_ids,
            1.5,
            Some(&[cur_lp - 0.5]),
            None,
            0.2,
            0.0,
        )?;
        assert_eq!(cf_pc, 1.0);
        assert!(
            (ppo_pc - (-1.2 * 1.5)).abs() < 1e-5,
            "clipped positive loss must equal -(1+eps)*A, got {ppo_pc}"
        );
        if let Some(g_pc) = loss_pc.backward()?.get(z_pos_clip.as_tensor()) {
            let v = g_pc.to_vec2::<f32>()?;
            assert!(
                v[0].iter().all(|&x| x.abs() < 1e-7),
                "clipped positive token must have exact 0.0 gradient, got {:?}",
                v[0]
            );
        }

        // 5. Positive advantage below 1 - eps (r = exp(-0.5) ~= 0.6065 < 0.8): NOT clipped!
        let z_pos_low = Var::from_tensor(&base_logits)?;
        let (loss_pl, _, _, cf_pl) = grpo_rlvr_token_loss(
            z_pos_low.as_tensor(),
            &target_ids,
            1.5,
            Some(&[cur_lp + 0.5]),
            None,
            0.2,
            0.0,
        )?;
        assert_eq!(cf_pl, 0.0);
        let g_pl = loss_pl.backward()?.get(z_pos_low.as_tensor()).unwrap().to_vec2::<f32>()?;
        assert!(g_pl[0][2] < -0.05);

        // 6. Negative advantage clipping lower bound: r = exp(-0.5) ~= 0.6065 < 0.8 => clipped, exact 0 grad.
        let z_neg_clip = Var::from_tensor(&base_logits)?;
        let (loss_nc, ppo_nc, _, cf_nc) = grpo_rlvr_token_loss(
            z_neg_clip.as_tensor(),
            &target_ids,
            -1.5,
            Some(&[cur_lp + 0.5]),
            None,
            0.2,
            0.0,
        )?;
        assert_eq!(cf_nc, 1.0);
        assert!(
            (ppo_nc - (0.8 * 1.5)).abs() < 1e-5,
            "clipped negative loss must equal -(1-eps)*A = +(1-eps)*|A|, got {ppo_nc}"
        );
        if let Some(g_nc) = loss_nc.backward()?.get(z_neg_clip.as_tensor()) {
            let v = g_nc.to_vec2::<f32>()?;
            assert!(
                v[0].iter().all(|&x| x.abs() < 1e-7),
                "clipped negative token must have exact 0.0 gradient, got {:?}",
                v[0]
            );
        }

        // 7. Negative advantage above 1 + eps (r = exp(0.5) ~= 1.6487 > 1.2): NOT clipped (still suppresses)!
        let z_neg_hi = Var::from_tensor(&base_logits)?;
        let (loss_nh, _, _, cf_nh) = grpo_rlvr_token_loss(
            z_neg_hi.as_tensor(),
            &target_ids,
            -1.5,
            Some(&[cur_lp - 0.5]),
            None,
            0.2,
            0.0,
        )?;
        assert_eq!(cf_nh, 0.0);
        let g_nh = loss_nh.backward()?.get(z_neg_hi.as_tensor()).unwrap().to_vec2::<f32>()?;
        assert!(g_nh[0][2] > 0.1);

        // 8. Schulman K3 KL strictly non-negative and pulls policy back toward pi_ref from both sides.
        let z_hi = Var::from_tensor(&base_logits)?;
        let (loss_k3_hi, _, k3_hi, _) = grpo_rlvr_token_loss(
            z_hi.as_tensor(),
            &target_ids,
            0.0,
            Some(&[cur_lp]),
            Some(&[cur_lp - 0.4]), // pi_theta > pi_ref => d = -0.4 => K3 = e^-0.4 + 0.4 - 1 > 0
            0.2,
            1.0,
        )?;
        let expected_k3_hi = (-0.4f64).exp() + 0.4 - 1.0;
        assert!((k3_hi - expected_k3_hi).abs() < 1e-5 && k3_hi > 0.0);
        let g_k3_hi = loss_k3_hi.backward()?.get(z_hi.as_tensor()).unwrap().to_vec2::<f32>()?;
        assert!(
            g_k3_hi[0][2] > 0.0,
            "when pi_theta > pi_ref, K3 KL must push log pi_theta DOWN (grad > 0), got {}",
            g_k3_hi[0][2]
        );

        let z_lo = Var::from_tensor(&base_logits)?;
        let (loss_k3_lo, _, k3_lo, _) = grpo_rlvr_token_loss(
            z_lo.as_tensor(),
            &target_ids,
            0.0,
            Some(&[cur_lp]),
            Some(&[cur_lp + 0.4]), // pi_theta < pi_ref => d = +0.4 => K3 = e^0.4 - 0.4 - 1 > 0
            0.2,
            1.0,
        )?;
        let expected_k3_lo = (0.4f64).exp() - 0.4 - 1.0;
        assert!((k3_lo - expected_k3_lo).abs() < 1e-5 && k3_lo > 0.0);
        let g_k3_lo = loss_k3_lo.backward()?.get(z_lo.as_tensor()).unwrap().to_vec2::<f32>()?;
        assert!(
            g_k3_lo[0][2] < 0.0,
            "when pi_theta < pi_ref, K3 KL must push log pi_theta UP (grad < 0), got {}",
            g_k3_lo[0][2]
        );
        Ok(())
    }

    #[test]
    fn test_grpo_rlvr_full_model_positive_reinforces_negative_suppresses_and_jsonl_loader(
    ) -> Result<()> {
        let dev = Device::Cpu;
        // 1. Verify RLVR JSONL loader handles explicit +/- advantages, old/ref logprobs, AND
        //    group-relative GRPO normalization fallback `(r - mean) / (std + 1e-8)`.
        let tmp = tempfile::tempdir()?;
        let tok_path = tmp.path().join("tokenizer.json");
        let tok_json = serde_json::json!({
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<unk>": 0,
                    "<|im_start|>": 1,
                    "<|im_end|>": 2,
                    "<think>": 3,
                    "</think>": 4,
                    "system": 5,
                    "user": 6,
                    "assistant": 7,
                    "Reasoning": 8,
                    "effort": 9,
                    "is": 10,
                    "set": 11,
                    "to": 12,
                    "off.": 13,
                    "good": 14,
                    "bad": 15,
                    "question": 16
                },
                "unk_token": "<unk>"
            },
            "pre_tokenizer": { "type": "Whitespace" }
        });
        fs::write(&tok_path, serde_json::to_string(&tok_json)?)?;
        let tok = Tokenizer::from_file(&tok_path).map_err(|e| anyhow::anyhow!("{e}"))?;

        let rlvr_jsonl = tmp.path().join("scored_grpo.jsonl");
        let lines = [
            serde_json::json!({
                "prompt_id": "q1",
                "group_id": "g1",
                "candidate_id": "c_pos",
                "prompt": "question",
                "completion": "good",
                "reward": 1.0,
                "advantage": 1.25,
                "old_logprobs": [-1.5, -0.5],
                "ref_logprobs": [-1.4, -0.4]
            })
            .to_string(),
            serde_json::json!({
                "prompt_id": "q1",
                "group_id": "g1",
                "candidate_id": "c_neg",
                "prompt": "question",
                "completion": "bad",
                "reward": -1.0,
                "advantage": -1.25,
                "old_logprobs": [-1.2, -0.3],
                "ref_logprobs": [-1.1, -0.2]
            })
            .to_string(),
            // Group-normalization fallback rows (no `advantage` field; normalized within `g2`).
            serde_json::json!({
                "group_id": "g2",
                "candidate_id": "g2_win",
                "prompt": "question",
                "completion": "good",
                "reward": 1.0
            })
            .to_string(),
            serde_json::json!({
                "group_id": "g2",
                "candidate_id": "g2_fail",
                "prompt": "question",
                "completion": "bad",
                "reward": 0.0
            })
            .to_string(),
        ];
        fs::write(&rlvr_jsonl, lines.join("\n"))?;
        let loaded = load_sft_jsonl_examples_with_rlvr(
            &rlvr_jsonl,
            &tok,
            2,
            128,
            Some("advantage"),
            true,
        )?;
        assert_eq!(loaded.len(), 4);
        assert!((loaded[0].rlvr.as_ref().unwrap().advantage - 1.25).abs() < 1e-6);
        assert!((loaded[1].rlvr.as_ref().unwrap().advantage - (-1.25)).abs() < 1e-6);
        assert!(loaded[0].rlvr.as_ref().unwrap().old_logprobs.is_some());
        assert!(loaded[0].rlvr.as_ref().unwrap().ref_logprobs.is_some());
        let g2_win = loaded[2].rlvr.as_ref().unwrap().advantage;
        let g2_fail = loaded[3].rlvr.as_ref().unwrap().advantage;
        assert!(g2_win > 0.99 && g2_fail < -0.99 && (g2_win + g2_fail).abs() < 1e-5);

        // 2. Real multi-layer Zen 7 model: verify positive advantage increases completion
        //    log-prob while negative advantage strictly DECREASES completion log-prob.
        let mean_target_lp = |model: &ModelWeights, ex: &LoadedTeacherExample| -> Result<f64> {
            let logits = forward_example_logits(model, ex, &dev)?;
            let pos_t = Tensor::new(ex.target_positions.as_slice(), &dev)?;
            let picked = logits
                .squeeze(0)?
                .to_dtype(DType::F32)?
                .index_select(&pos_t, 0)?;
            let lp = hanzo_nn::ops::log_softmax(&picked, D::Minus1)?;
            let ids_col = Tensor::new(ex.target_ids.as_slice(), &dev)?.unsqueeze(1)?;
            let vals = lp.gather(&ids_col, 1)?.squeeze(1)?.to_vec1::<f32>()?;
            Ok(vals.iter().map(|&v| v as f64).sum::<f64>() / (vals.len() as f64))
        };

        let make_rlvr_example = |adv: f32| -> LoadedTeacherExample {
            let ids = vec![1u32, 5, 9, 3, 7, 2];
            let prompt_len = 3usize;
            let learned_len = ids.len() - prompt_len;
            let mut learn = vec![false; ids.len()];
            for f in learn.iter_mut().skip(prompt_len) {
                *f = true;
            }
            let target_positions: Vec<u32> =
                (prompt_len..ids.len()).map(|t| (t - 1) as u32).collect();
            let target_ids: Vec<u32> = ids[prompt_len..].to_vec();
            LoadedTeacherExample {
                meta: CachedExampleMeta {
                    index: 0,
                    id: format!("rlvr_{adv}"),
                    category: "rlvr".into(),
                    prompt: "p".into(),
                    completion: "c".into(),
                    ids: ids.clone(),
                    prompt_len,
                    learned_len,
                    top_k: 0,
                    topk_ids_key: String::new(),
                    topk_log_probs_key: String::new(),
                    hidden_key: None,
                    use_kl: false,
                    kl_lock: false,
                },
                example: Example { ids, learn },
                target_positions,
                target_ids,
                topk_ids: Vec::new(),
                topk_log_probs: Vec::new(),
                top_k: 0,
                hidden_state: None,
                hidden_mmap: None,
                hidden_key: None,
                rlvr: Some(RlvrExampleData {
                    advantage: adv,
                    old_logprobs: None,
                    ref_logprobs: None,
                }),
            }
        };

        let run_rlvr_polarity = |adv: f32| -> Result<(f64, f64)> {
            let spec = LoraSpec {
                rank: 2,
                alpha: 4.0,
                layers: 0..=3,
                attention: true,
                shared: true,
                routed: false,
            };
            let train = Training::new(spec, tiny_config().text().num_experts, dev.clone())
                .with_linear_attn_out(true);
            let (student, _, _sdir) = train.load(|| tiny_model(&dev, DType::F32))?;
            let adapter = train.adapter();
            let mut exs = vec![make_rlvr_example(adv)];
            assert_eq!(populate_missing_rlvr_ref_logprobs(&student, &mut exs, &dev)?, 1);

            let lp_before = mean_target_lp(&student, &exs[0])?;
            let sched = Schedule {
                peak: 5e-3,
                floor: 5e-3,
                warmup: 1,
                total: 4,
            };
            let cfg = QatLoopConfig {
                steps: 4,
                batch_size: 1,
                dense_schedule: sched,
                routed_schedule: sched,
                weight_decay: 0.0,
                clip: 1.0,
                ce_weight: 0.0,
                kl_beta: 0.0,
                kl_temp: 1.0,
                max_rel_frob: 0.0,
                routed_max_rel_frob: 0.0,
                kl_only_layers: None,
                checkpoint: true,
                seed: 7,
            };
            let extras = QatRunExtras {
                head_chunk_tokens: 2,
                rlvr: RlvrLossConfig {
                    clip_eps: 0.2,
                    kl_beta: 0.01,
                },
                ..Default::default()
            };
            let _m = run_qat_training_loop_with_extras(
                &student,
                &adapter,
                &BTreeMap::new(),
                &BTreeMap::new(),
                &exs,
                &cfg,
                &extras,
            )?;
            let lp_after = mean_target_lp(&student, &exs[0])?;
            Ok((lp_before, lp_after))
        };

        let (pos_before, pos_after) = run_rlvr_polarity(1.5)?;
        let (neg_before, neg_after) = run_rlvr_polarity(-1.5)?;
        assert!(
            pos_after > pos_before + 1e-3,
            "positive advantage must reinforce completion log-prob: before={pos_before} after={pos_after}"
        );
        assert!(
            neg_after < neg_before - 1e-3,
            "negative advantage must actively suppress completion log-prob: before={neg_before} after={neg_after}"
        );
        Ok(())
    }

    #[test]
    fn test_train_loop_passes_zero_overhead_and_multipass_bptt_step_invariants() -> Result<()> {
        use crate::models::zen7_loop::{tests as loop_fixture, Shape as LoopShape, Zen7Loop};

        let dev = Device::Cpu;
        // Build a real tiny 4-layer Zen 7 safetensors checkpoint directory carrying a valid
        // `zen7_loop` block + `zen7_loop_weights.safetensors` over core span `2..4` (3 passes).
        let (_tmp_m, _n_exp, ckpt_dir) = tiny_model(&dev, DType::F32)?;
        let mut cfg = tiny_config();
        let mut lc = loop_fixture::cfg(3, (2, 4), &[3]);
        lc.pass_bias_shape = vec![2, 2, cfg.text().num_experts];
        let shape = LoopShape {
            streams: cfg.text().hc_count,
            hidden: cfg.text().hidden_size,
            layers: cfg.text().num_hidden_layers,
            experts: cfg.text().num_experts,
        };
        let loop_bytes = loop_fixture::file(&lc, &shape, false);
        fs::write(ckpt_dir.path().join(&lc.weights_file), &loop_bytes)?;
        cfg.zen7_loop = Some(lc.clone());
        fs::write(
            ckpt_dir.path().join("config.json"),
            serde_json::to_string_pretty(&cfg)?,
        )?;

        // 1. Default `--train-loop-passes 1`: zero loop overhead even when loop sidecar exists.
        let (mut m_single, _, _) =
            load_zen7_model_from_layer_with_loop_passes(ckpt_dir.path(), None, &dev, DType::F32, 0, 1)?;
        assert_eq!(m_single.active_loop_passes(), 1);
        assert!(m_single.loop_sha256().is_none());
        assert!(m_single.enable_loop_training_vars()?.is_empty());

        // 2. Multi-pass `--train-loop-passes 3`: loads `zen7_loop_weights.safetensors`, enables
        //    trainable loop `Var`s, executes 3 recurrent passes per step with BPTT into BOTH
        //    adapter and loop weights, and exports a valid reloadable `zen7_loop_weights.safetensors`.
        let spec = LoraSpec {
            rank: 2,
            alpha: 4.0,
            layers: 2..=3,
            attention: true,
            shared: true,
            routed: false,
        };
        let train = Training::new(spec, cfg.text().num_experts, dev.clone())
            .with_linear_attn_out(true);
        let (mut m_loop, _, _) = train.load(|| {
            load_zen7_model_from_layer_with_loop_passes(
                ckpt_dir.path(),
                None,
                &dev,
                DType::F32,
                0,
                3,
            )
        })?;
        assert_eq!(m_loop.active_loop_passes(), 3);
        let orig_sha = m_loop
            .loop_sha256()
            .expect("looped model must report loop sha256")
            .to_string();
        let loop_vars = m_loop.enable_loop_training_vars()?;
        assert!(!loop_vars.is_empty(), "enable_loop_training_vars must expose trainable loop vars");
        let loop_before: Vec<Vec<f32>> = loop_vars
            .iter()
            .map(|(_, v)| v.as_tensor().flatten_all().unwrap().to_vec1::<f32>().unwrap())
            .collect();

        let adapter = train.adapter();
        let ids = vec![1u32, 5, 9, 3, 7, 2];
        let prompt_len = 3usize;
        let mut learn = vec![false; ids.len()];
        for f in learn.iter_mut().skip(prompt_len) {
            *f = true;
        }
        let ex = LoadedTeacherExample {
            meta: CachedExampleMeta {
                index: 0,
                id: "loop_ex".into(),
                category: "loop".into(),
                prompt: "p".into(),
                completion: "c".into(),
                ids: ids.clone(),
                prompt_len,
                learned_len: ids.len() - prompt_len,
                top_k: 0,
                topk_ids_key: String::new(),
                topk_log_probs_key: String::new(),
                hidden_key: None,
                use_kl: false,
                kl_lock: false,
            },
            example: Example { ids, learn },
            target_positions: vec![2, 3, 4],
            target_ids: vec![3, 7, 2],
            topk_ids: Vec::new(),
            topk_log_probs: Vec::new(),
            top_k: 0,
            hidden_state: None,
            hidden_mmap: None,
            hidden_key: None,
            rlvr: None,
        };
        let sched = Schedule {
            peak: 1e-2,
            floor: 1e-2,
            warmup: 1,
            total: 3,
        };
        let loop_cfg = QatLoopConfig {
            steps: 3,
            batch_size: 1,
            dense_schedule: sched,
            routed_schedule: sched,
            weight_decay: 0.0,
            clip: 1.0,
            ce_weight: 1.0,
            kl_beta: 0.0,
            kl_temp: 1.0,
            max_rel_frob: 0.0,
            routed_max_rel_frob: 0.0,
            kl_only_layers: None,
            checkpoint: true, // automatically uses unrolled looped BPTT when loop_passes > 1
            seed: 42,
        };
        let extras = QatRunExtras {
            head_chunk_tokens: 4,
            loop_vars: &loop_vars,
            loop_passes: 3,
            loop_mode: LoopMode::Fixed,
            ..Default::default()
        };
        let metrics = run_qat_training_loop_with_extras(
            &m_loop,
            &adapter,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &[ex],
            &loop_cfg,
            &extras,
        )?;
        assert_eq!(metrics.steps, 3);
        assert!(
            (metrics.mean_loop_passes_executed - 3.0).abs() < 1e-9,
            "expected 3.0 loop passes executed, got {}",
            metrics.mean_loop_passes_executed
        );
        assert!(
            metrics.final_total_loss < metrics.initial_total_loss,
            "3-pass looped training loss must decrease: init={} final={}",
            metrics.initial_total_loss,
            metrics.final_total_loss
        );

        let changed_loop_vars = loop_vars
            .iter()
            .zip(&loop_before)
            .filter(|((_, v), before)| {
                let after = v.as_tensor().flatten_all().unwrap().to_vec1::<f32>().unwrap();
                after
                    .iter()
                    .zip(before.iter())
                    .any(|(a, b)| (a - b).abs() > 1e-6)
            })
            .count();
        assert!(
            changed_loop_vars > 0,
            "multi-pass BPTT must update zen7_loop_weights.safetensors parameters"
        );

        // Export updated `zen7_loop_weights.safetensors` and verify fresh `Zen7Loop::load` succeeds.
        let out_loop_path = ckpt_dir.path().join("trained_zen7_loop_weights.safetensors");
        let new_sha = m_loop
            .save_loop_weights(&out_loop_path)?
            .expect("looped model must export updated loop weights");
        assert_ne!(new_sha, orig_sha, "trained loop weights SHA-256 must update");
        let mut reload_lc = lc;
        reload_lc.sha256 = Some(new_sha.clone());
        let reloaded = Zen7Loop::load(&out_loop_path, &reload_lc, shape, &dev)?;
        assert_eq!(reloaded.sha256(), new_sha);
        Ok(())
    }

    #[test]
    fn test_unified_qat_pause_and_resume_exact_parity() -> Result<()> {
        let dev = Device::Cpu;
        let ids = vec![1u32, 5, 9, 3, 7, 2];
        let prompt_len = 3usize;
        let mut learn = vec![false; ids.len()];
        for f in learn.iter_mut().skip(prompt_len) {
            *f = true;
        }
        let exs = vec![
            LoadedTeacherExample {
                meta: CachedExampleMeta {
                    index: 0,
                    id: "r0".into(),
                    category: "sft".into(),
                    prompt: "p".into(),
                    completion: "c".into(),
                    ids: ids.clone(),
                    prompt_len,
                    learned_len: ids.len() - prompt_len,
                    top_k: 0,
                    topk_ids_key: String::new(),
                    topk_log_probs_key: String::new(),
                    hidden_key: None,
                    use_kl: false,
                    kl_lock: false,
                },
                example: Example {
                    ids: ids.clone(),
                    learn: learn.clone(),
                },
                target_positions: vec![2, 3, 4],
                target_ids: vec![3, 7, 2],
                topk_ids: Vec::new(),
                topk_log_probs: Vec::new(),
                top_k: 0,
                hidden_state: None,
                hidden_mmap: None,
                hidden_key: None,
                rlvr: None,
            },
            LoadedTeacherExample {
                meta: CachedExampleMeta {
                    index: 1,
                    id: "r1".into(),
                    category: "sft".into(),
                    prompt: "p2".into(),
                    completion: "c2".into(),
                    ids: vec![2, 6, 4, 8, 1, 5],
                    prompt_len,
                    learned_len: 3,
                    top_k: 0,
                    topk_ids_key: String::new(),
                    topk_log_probs_key: String::new(),
                    hidden_key: None,
                    use_kl: false,
                    kl_lock: false,
                },
                example: Example {
                    ids: vec![2, 6, 4, 8, 1, 5],
                    learn,
                },
                target_positions: vec![2, 3, 4],
                target_ids: vec![8, 1, 5],
                topk_ids: Vec::new(),
                topk_log_probs: Vec::new(),
                top_k: 0,
                hidden_state: None,
                hidden_mmap: None,
                hidden_key: None,
                rlvr: None,
            },
        ];

        let make_student = || -> Result<(ModelWeights, Adapter, tempfile::TempDir)> {
            let spec = LoraSpec {
                rank: 2,
                alpha: 4.0,
                layers: 2..=3,
                attention: true,
                shared: true,
                routed: false,
            };
            let train = Training::new(spec, tiny_config().text().num_experts, dev.clone())
                .with_linear_attn_out(true);
            let (m, _, d) = train.load(|| tiny_model(&dev, DType::F32))?;
            Ok((m, train.adapter(), d))
        };
        let sched = Schedule {
            peak: 3e-3,
            floor: 1e-3,
            warmup: 1,
            total: 3,
        };
        let cfg = QatLoopConfig {
            steps: 3,
            batch_size: 2,
            dense_schedule: sched,
            routed_schedule: sched,
            weight_decay: 0.01,
            clip: 1.0,
            ce_weight: 1.0,
            kl_beta: 0.0,
            kl_temp: 1.0,
            max_rel_frob: 0.0,
            routed_max_rel_frob: 0.0,
            kl_only_layers: None,
            checkpoint: false,
            seed: 99,
        };

        // Snapshot initial weights so both uninterrupted & paused/resumed start identically.
        let (m_full, a_full, _d1) = make_student()?;
        let (m_pause, a_pause, _d2) = make_student()?;
        let (m_res, a_res, _d3) = make_student()?;
        for (k, f_src) in &a_full.modules {
            a_pause.modules[k].a.set(f_src.a.as_tensor())?;
            a_pause.modules[k].b.set(f_src.b.as_tensor())?;
            a_res.modules[k].a.set(f_src.a.as_tensor())?;
            a_res.modules[k].b.set(f_src.b.as_tensor())?;
        }

        let m_unint = run_qat_training_loop_with_extras(
            &m_full,
            &a_full,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &exs,
            &cfg,
            &QatRunExtras::default(),
        )?;

        let ckpt_tmp = tempfile::tempdir()?;
        let fp = QatCheckpointFingerprint {
            layers: "2..=3".into(),
            from_hidden_layer: None,
            rank: 2,
            alpha_bits: 4.0f64.to_bits(),
            attention: true,
            shared: true,
            linear_attn_out: true,
            moe_gate: false,
            routed: false,
            batch_size: 2,
            steps: 3,
            num_examples: exs.len(),
            seed: 99,
            train_loop_passes: 1,
            train_loop_weights: false,
            length_bucket: Some(false),
        };
        let opts_pause = QatCheckpointOpts {
            checkpoint_dir: ckpt_tmp.path().join("ckpt"),
            save_every: 0,
            resume: false,
            fingerprint: fp.clone(),
            base_label: "tiny".into(),
            finish_at_step: None,
        };
        let stop_flag = AtomicBool::new(true);
        let pause_err = run_qat_training_loop_with_extras(
            &m_pause,
            &a_pause,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &exs,
            &cfg,
            &QatRunExtras {
                checkpoint_opts: Some(&opts_pause),
                external_stop: Some(&stop_flag),
                ..Default::default()
            },
        )
        .expect_err("stop_flag must trigger clean pause");
        let paused = pause_err
            .downcast_ref::<QatPausedError>()
            .expect("error must be QatPausedError");
        assert_eq!(paused.step_completed, 1);

        // Fail-closed: flipping `train_loop_weights` across `--resume` must reject cleanly
        // via checkpoint fingerprint mismatch instead of mismatching Adam buffer lengths.
        let mut flipped_fp = fp.clone();
        flipped_fp.train_loop_weights = !fp.train_loop_weights;
        let opts_flipped = QatCheckpointOpts {
            resume: true,
            fingerprint: flipped_fp,
            ..opts_pause.clone()
        };
        let mismatch_err = run_qat_training_loop_with_extras(
            &m_res,
            &a_res,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &exs,
            &cfg,
            &QatRunExtras {
                checkpoint_opts: Some(&opts_flipped),
                ..Default::default()
            },
        )
        .expect_err("flipping train_loop_weights across --resume must fail closed");
        assert!(
            mismatch_err.to_string().contains("fingerprint mismatch"),
            "unexpected error on train_loop_weights flip: {mismatch_err:#}"
        );

        let opts_resume = QatCheckpointOpts {
            resume: true,
            ..opts_pause
        };
        let m_resumed = run_qat_training_loop_with_extras(
            &m_res,
            &a_res,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &exs,
            &cfg,
            &QatRunExtras {
                checkpoint_opts: Some(&opts_resume),
                ..Default::default()
            },
        )?;

        assert!((m_unint.final_total_loss - m_resumed.final_total_loss).abs() < 1e-6);
        for (key, f_full) in &a_full.modules {
            let f_res = &a_res.modules[key];
            let da = (f_full.a.as_tensor() - f_res.a.as_tensor())?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            let db = (f_full.b.as_tensor() - f_res.b.as_tensor())?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(
                da < 1e-6 && db < 1e-6,
                "resume parity drift on {key}: da={da} db={db}"
            );
        }
        Ok(())
    }

    #[test]
    fn test_parallel_safetensors_layer_loading_matches_sequential_under_training_scope()
    -> Result<()> {
        // Load a 4-layer synthetic Zen 7 BF16 checkpoint under `Training::load` both
        // sequentially (`HANZO_PARALLEL_LOAD=0`) and in parallel (`HANZO_PARALLEL_LOAD=1`),
        // proving bit-exact step-0 logits, identical adapted module keys, and identical base norms.
        static ENV_LOCK: Mutex<()> = Mutex::new(());
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());

        let ckpt_dir = tempfile::tempdir()?;
        let cfg = write_tiny_bf16_stacked_checkpoint(ckpt_dir.path(), true)?;
        let dev = Device::Cpu;
        let spec = LoraSpec {
            layers: 0..=(cfg.text().num_hidden_layers - 1),
            rank: 2,
            alpha: 4.0,
            attention: true,
            shared: true,
            routed: false,
        };

        let load_with_mode =
            |parallel_env: &str| -> Result<(ModelWeights, Adapter, BTreeMap<String, f64>)> {
                unsafe {
                    std::env::set_var("HANZO_PARALLEL_LOAD", parallel_env);
                    std::env::set_var("HANZO_PARALLEL_LOAD_THREADS", "4");
                }
                let tr = Training::new(spec.clone(), cfg.text().num_experts, dev.clone())
                    .with_linear_attn_out(true)
                    .with_base_norms(true);
                let res = tr.load(|| load_zen7_model(ckpt_dir.path(), None, &dev, DType::F32));
                unsafe {
                    std::env::remove_var("HANZO_PARALLEL_LOAD");
                    std::env::remove_var("HANZO_PARALLEL_LOAD_THREADS");
                }
                let (model, _, _) = res?;
                Ok((model, tr.adapter(), tr.base_norms()))
            };

        let (m_seq, a_seq, norms_seq) = load_with_mode("0")?;
        let (m_par, a_par, norms_par) = load_with_mode("1")?;

        assert_eq!(m_seq.num_layers(), m_par.num_layers());
        assert_eq!(
            a_seq.modules.keys().collect::<Vec<_>>(),
            a_par.modules.keys().collect::<Vec<_>>(),
            "parallel and sequential training loads must adapt identical module keys"
        );
        assert_eq!(norms_seq.len(), norms_par.len());
        for (k, &v_seq) in &norms_seq {
            let v_par = norms_par[k];
            assert!(
                (v_seq - v_par).abs() < 1e-10,
                "base norm drift on {k}: seq={v_seq} par={v_par}"
            );
        }

        // Step-0 logits (with B=0 LoRA init) must be bit-identical between sequential & parallel.
        let ids = Tensor::new(&[1u32, 3, 5, 7, 2], &dev)?.unsqueeze(0)?;
        let logits_seq = m_seq.forward_train(&ids)?.flatten_all()?.to_vec1::<f32>()?;
        let logits_par = m_par.forward_train(&ids)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(logits_seq.len(), logits_par.len());
        for (i, (a, b)) in logits_seq.iter().zip(&logits_par).enumerate() {
            assert!(
                (a - b).abs() < 1e-6,
                "logit mismatch at {i}: seq={a} par={b}"
            );
        }
        Ok(())
    }

    #[test]
    fn test_nan_step_guard_skips_optimizer_update_without_poisoning_weights() -> Result<()> {
        assert!(check_step_finite(0.5, 1.2));
        assert!(!check_step_finite(f64::NAN, 1.2));
        assert!(!check_step_finite(f64::INFINITY, 1.2));
        assert!(!check_step_finite(0.5, f64::NAN));
        assert!(!check_step_finite(0.5, f64::NEG_INFINITY));

        let ckpt_dir = tempfile::tempdir()?;
        let cfg_model = write_tiny_bf16_stacked_checkpoint(ckpt_dir.path(), true)?;
        let dev = Device::Cpu;
        let spec = LoraSpec {
            layers: 2..=(cfg_model.text().num_hidden_layers - 1),
            rank: 2,
            alpha: 4.0,
            attention: true,
            shared: true,
            routed: false,
        };
        let tr = Training::new(spec, cfg_model.text().num_experts, dev.clone())
            .with_linear_attn_out(true);
        let (model, _, _) =
            tr.load(|| load_zen7_model(ckpt_dir.path(), None, &dev, DType::F32))?;
        let adapter = tr.adapter();

        // Snapshot initial LoRA weights before the NaN-poisoned RLVR step.
        let before_b: BTreeMap<String, Vec<f32>> = adapter
            .modules
            .iter()
            .map(|(k, f)| {
                Ok((
                    k.clone(),
                    f.b.as_tensor().flatten_all()?.to_vec1::<f32>()?,
                ))
            })
            .collect::<Result<_>>()?;

        // Craft 1 example with NaN ref_logprobs -> passes input validation and produces
        // a real non-finite Schulman K3 loss + non-finite backward gradient on every step.
        let ids = vec![1u32, 2, 3, 4, 5];
        let prompt_len = 2usize;
        let learned_len = ids.len() - prompt_len;
        let mut learn = vec![false; ids.len()];
        for f in learn.iter_mut().skip(prompt_len) {
            *f = true;
        }
        let target_positions: Vec<u32> = (prompt_len..ids.len()).map(|t| (t - 1) as u32).collect();
        let target_ids: Vec<u32> = ids[prompt_len..].to_vec();
        let mk_rlvr_ex = |idx: usize, id: &str, ref_lp: Vec<f32>| LoadedTeacherExample {
            meta: CachedExampleMeta {
                index: idx,
                id: id.into(),
                category: "rlvr".into(),
                prompt: "p".into(),
                completion: "c".into(),
                ids: ids.clone(),
                prompt_len,
                learned_len,
                top_k: 0,
                topk_ids_key: String::new(),
                topk_log_probs_key: String::new(),
                hidden_key: None,
                use_kl: false,
                kl_lock: false,
            },
            example: Example {
                ids: ids.clone(),
                learn: learn.clone(),
            },
            target_positions: target_positions.clone(),
            target_ids: target_ids.clone(),
            topk_ids: Vec::new(),
            topk_log_probs: Vec::new(),
            top_k: 0,
            hidden_state: None,
            hidden_mmap: None,
            hidden_key: None,
            rlvr: Some(RlvrExampleData {
                advantage: 1.0,
                old_logprobs: None,
                ref_logprobs: Some(ref_lp),
            }),
        };
        let nan_ex = mk_rlvr_ex(0, "rlvr_nan", vec![f32::NAN; learned_len]);
        let ok_ex = mk_rlvr_ex(1, "rlvr_ok", vec![-1.5; learned_len]);

        let cfg = QatLoopConfig {
            steps: 2,
            batch_size: 1,
            dense_schedule: Schedule {
                peak: 1e-2,
                floor: 1e-2,
                warmup: 0,
                total: 2,
            },
            routed_schedule: Schedule {
                peak: 1e-2,
                floor: 1e-2,
                warmup: 0,
                total: 2,
            },
            weight_decay: 0.0,
            clip: 1.0,
            ce_weight: 0.0,
            kl_beta: 0.0,
            kl_temp: 1.0,
            max_rel_frob: 0.0,
            routed_max_rel_frob: 0.0,
            kl_only_layers: None,
            checkpoint: false,
            seed: 42,
        };
        let rlvr_extras = QatRunExtras {
            rlvr: RlvrLossConfig {
                clip_eps: 0.2,
                kl_beta: 0.04,
            },
            ..Default::default()
        };

        // 1. 100%-NaN run MUST fail closed AND leave adapter weights bit-for-bit untouched.
        let all_nan_err = run_qat_training_loop_with_extras(
            &model,
            &adapter,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &[nan_ex.clone()],
            &cfg,
            &rlvr_extras,
        );
        assert!(
            all_nan_err.is_err(),
            "100% NaN run must fail closed instead of exiting 0"
        );
        for (k, f) in &adapter.modules {
            let after_b = f.b.as_tensor().flatten_all()?.to_vec1::<f32>()?;
            assert!(after_b.iter().all(|v| v.is_finite()));
            assert_eq!(
                after_b, before_b[k],
                "NaN step guard must leave {k} untouched"
            );
        }

        // 2. Mixed run (1 NaN example + 1 finite example over 2 steps with bs=1) skips the NaN
        //    step cleanly without poisoning weights and completes the finite step cleanly!
        let metrics = run_qat_training_loop_with_extras(
            &model,
            &adapter,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &[nan_ex, ok_ex],
            &cfg,
            &rlvr_extras,
        )?;
        assert_eq!(metrics.steps, 2);
        assert_eq!(metrics.skipped_nan_steps, 1);
        assert!(metrics.final_total_loss.is_finite());
        let mut any_updated = false;
        for (k, f) in &adapter.modules {
            let after_b = f.b.as_tensor().flatten_all()?.to_vec1::<f32>()?;
            assert!(after_b.iter().all(|v| v.is_finite()));
            if after_b != before_b[k] {
                any_updated = true;
            }
        }
        assert!(
            any_updated,
            "finite step after a skipped NaN step must still update adapter weights cleanly"
        );
        Ok(())
    }

    #[test]
    fn test_length_bucketed_epoch_ordering_is_deterministic_and_groups_similar_lengths() {
        let lengths: Vec<usize> = vec![
            512, 32, 256, 64, 480, 40, 128, 300, 36, 500, 120, 260, 68, 490, 132, 240,
        ];
        let bs = 4usize;

        let mut rng_a = 20261224u64;
        let mut rng_b = 20261224u64;
        let mut rng_c = 99999999u64;
        let order_a = build_epoch_order(&lengths, bs, true, &mut rng_a);
        let order_b = build_epoch_order(&lengths, bs, true, &mut rng_b);
        let order_c = build_epoch_order(&lengths, bs, true, &mut rng_c);

        // Exact determinism for equal seed.
        assert_eq!(order_a, order_b);
        assert_eq!(rng_a, rng_b);
        // Different seed shuffles bucket visit order.
        assert_ne!(order_a, order_c);

        // Permutation invariant: visits every index 0..n exactly once.
        let mut seen = order_a.clone();
        seen.sort_unstable();
        assert_eq!(seen, (0..lengths.len()).collect::<Vec<_>>());

        // Within-batch length spread (max - min) is drastically smaller than uniform shuffle.
        let bucketed_spread: usize = order_a
            .chunks(bs)
            .map(|c| {
                let lo = c.iter().map(|&i| lengths[i]).min().unwrap();
                let hi = c.iter().map(|&i| lengths[i]).max().unwrap();
                hi - lo
            })
            .sum();
        let mut rng_u = 20261224u64;
        let uniform = build_epoch_order(&lengths, bs, false, &mut rng_u);
        let uniform_spread: usize = uniform
            .chunks(bs)
            .map(|c| {
                let lo = c.iter().map(|&i| lengths[i]).min().unwrap();
                let hi = c.iter().map(|&i| lengths[i]).max().unwrap();
                hi - lo
            })
            .sum();
        assert!(
            bucketed_spread < uniform_spread / 3,
            "length bucketing must tighten within-batch length spread: bucketed={bucketed_spread} uniform={uniform_spread}"
        );

        // Remainder partial bucket (`n % bs != 0`) MUST always be placed last so every full
        // microbatch stays aligned to exact bucket boundaries.
        let rem_lengths: Vec<usize> = vec![
            500, 10, 40, 200, 15, 600, 250, 20, 300, 50, 700, 35, 180, 999,
        ]; // n = 14, bs = 4 -> 3 full buckets + 2-item tail (lengths 700, 999)
        for seed in [1u64, 7, 42, 20261231] {
            let mut rng = seed;
            let ord = build_epoch_order(&rem_lengths, bs, true, &mut rng);
            let tail_lens: Vec<usize> = ord[12..14].iter().map(|&i| rem_lengths[i]).collect();
            assert_eq!(
                tail_lens,
                vec![700, 999],
                "partial remainder bucket must stay last for seed={seed}"
            );
        }
    }

    #[test]
    fn test_capture_teacher_reuse_cache_sha256_hit_and_invalidation() -> Result<()> {
        let ckpt_dir = tempfile::tempdir()?;
        let _cfg = write_tiny_bf16_stacked_checkpoint(ckpt_dir.path(), true)?;
        let ckpt_dir_other = tempfile::tempdir()?;
        let _cfg_other = write_tiny_bf16_stacked_checkpoint(ckpt_dir_other.path(), false)?;
        let prompts_path = ckpt_dir.path().join("reuse_prompts.jsonl");
        let prompts_v1 = concat!(
            "{\"id\":\"r0\",\"category\":\"math\",\"prompt\":\"2+2\",\"completion\":\"4\"}\n",
            "{\"id\":\"r1\",\"category\":\"code\",\"prompt\":\"fn id\",\"completion\":\"x\"}\n",
        );
        fs::write(&prompts_path, prompts_v1)?;

        let out_dir = ckpt_dir.path().join("reuse_cache_out");
        let args = CaptureTeacherArgs {
            model: ckpt_dir.path().to_path_buf(),
            ple_gguf: None,
            prompts: prompts_path.clone(),
            out_dir: out_dir.clone(),
            tokenizer: None,
            max_tokens: 32,
            temperature: 0.0,
            top_k: 8,
            max_seq_len: 128,
            strict_length: false,
            force_generate: false,
            cache_hidden_layer: Some(2),
            stream_capture: true,
            stream_chunk_layers: 1,
            reuse_cache: true,
            export_final_hidden: None,
            final_hidden_pool: "mean".to_string(),
            hidden_only: false,
            device: "cpu".to_string(),
            dtype: "bf16".to_string(),
        };
        let key_v1 = TeacherCacheReuseKey::compute(&args, DType::BF16)?;

        // 1. Cold capture writes manifest.json with full fail-closed fingerprint metadata.
        run_capture_teacher(&args)?;
        let manifest = check_reusable_teacher_cache(&out_dir, &key_v1)?
            .expect("freshly captured cache must be reusable");
        assert_eq!(
            manifest.corpus_sha256.as_deref(),
            Some(key_v1.corpus_sha256.as_str())
        );
        assert_eq!(
            manifest.teacher_fingerprint.as_deref(),
            Some(key_v1.teacher_fingerprint.as_str())
        );
        assert_eq!(manifest.dtype.as_deref(), Some("BF16"));
        assert_eq!(manifest.max_seq_len, Some(128));
        assert_eq!(manifest.num_examples, 2);

        // 2. Instant reuse hit skips rewriting logits/manifest completely.
        let mtime_before = fs::metadata(out_dir.join("teacher_logits.safetensors"))?.modified()?;
        run_capture_teacher(&args)?;
        let mtime_after = fs::metadata(out_dir.join("teacher_logits.safetensors"))?.modified()?;
        assert_eq!(
            mtime_before, mtime_after,
            "cache hit must not rewrite logits"
        );

        // 3. Changing --model, --dtype, --max-seq-len, --top-k, --cache-hidden-layer, or corpus
        //    bytes MUST fail closed (Ok(None)).
        let mut diff_model_args = args.clone();
        diff_model_args.model = ckpt_dir_other.path().to_path_buf();
        let key_diff_model = TeacherCacheReuseKey::compute(&diff_model_args, DType::BF16)?;
        assert_ne!(key_diff_model.teacher_fingerprint, key_v1.teacher_fingerprint);
        assert!(check_reusable_teacher_cache(&out_dir, &key_diff_model)?.is_none());

        let key_diff_dtype = TeacherCacheReuseKey::compute(&args, DType::F32)?;
        assert!(check_reusable_teacher_cache(&out_dir, &key_diff_dtype)?.is_none());

        let mut diff_seq_args = args.clone();
        diff_seq_args.max_seq_len = 64;
        let key_diff_seq = TeacherCacheReuseKey::compute(&diff_seq_args, DType::BF16)?;
        assert!(check_reusable_teacher_cache(&out_dir, &key_diff_seq)?.is_none());

        let mut strict_key = key_v1.clone();
        strict_key.strict_length = true;
        assert!(check_reusable_teacher_cache(&out_dir, &strict_key)?.is_none());

        let mut key_diff_topk = key_v1.clone();
        key_diff_topk.top_k = 16;
        assert!(check_reusable_teacher_cache(&out_dir, &key_diff_topk)?.is_none());

        let mut key_diff_layer = key_v1.clone();
        key_diff_layer.cache_hidden_layer = Some(1);
        assert!(check_reusable_teacher_cache(&out_dir, &key_diff_layer)?.is_none());

        let mut key_diff_corpus = key_v1.clone();
        key_diff_corpus.corpus_sha256 = "0000_different_sha".to_string();
        assert!(check_reusable_teacher_cache(&out_dir, &key_diff_corpus)?.is_none());

        // 4. Corrupting safetensors header on teacher_logits.safetensors MUST fail closed.
        let logits_path = out_dir.join("teacher_logits.safetensors");
        let saved_logits_bytes = fs::read(&logits_path)?;
        fs::write(&logits_path, b"corrupt_not_a_safetensors_file")?;
        assert!(check_reusable_teacher_cache(&out_dir, &key_v1)?.is_none());
        fs::write(&logits_path, saved_logits_bytes)?;
        assert!(check_reusable_teacher_cache(&out_dir, &key_v1)?.is_some());

        // 5. Dropping AsyncStreamingSafetensorsWriter without finish() removes `.tmp` and never
        //    creates a partial final file.
        let drop_target = ckpt_dir.path().join("dropped_hidden.safetensors");
        let mut tmp_os = drop_target.as_os_str().to_os_string();
        tmp_os.push(".tmp");
        let drop_tmp = PathBuf::from(tmp_os);
        {
            let prep = vec![PreparedStreamExample {
                index: 0,
                id: "d0".into(),
                category: "c".into(),
                prompt: "p".into(),
                completion: "c".into(),
                full_ids: vec![1, 2, 3],
                prompt_len: 1,
                learned_len: 2,
                target_positions: vec![0, 1],
                hidden_key: "h_start_0".into(),
                use_kl: true,
                kl_lock: false,
                lang: "eng_Latn".into(),
                weight: 1.0,
                rlvr_meta: None,
            }];
            let _w = AsyncStreamingSafetensorsWriter::create(&drop_target, &prep, 1, 4, DType::F32)?;
            assert!(drop_tmp.is_file(), "staging .tmp file must exist while active");
        }
        assert!(
            !drop_target.exists(),
            "aborted writer must never publish final safetensors"
        );
        assert!(
            !drop_tmp.exists(),
            "Drop guard must delete aborted staging .tmp file"
        );
        Ok(())
    }

    #[test]
    fn test_legacy_checkpoint_resume_without_length_bucket_or_nan_skips() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let cfg_model = write_tiny_bf16_stacked_checkpoint(dir.path(), true)?;
        let dev = Device::Cpu;
        let spec = LoraSpec {
            layers: 2..=3,
            rank: 2,
            alpha: 4.0,
            attention: true,
            shared: true,
            routed: false,
        };
        let tr_a = Training::new(spec.clone(), cfg_model.text().num_experts, dev.clone())
            .with_linear_attn_out(true);
        let (m_a, _, _) = tr_a.load(|| load_zen7_model(dir.path(), None, &dev, DType::F32))?;
        let a_a = tr_a.adapter();

        let tr_b = Training::new(spec, cfg_model.text().num_experts, dev.clone())
            .with_linear_attn_out(true);
        let (m_b, _, _) = tr_b.load(|| load_zen7_model(dir.path(), None, &dev, DType::F32))?;
        let a_b = tr_b.adapter();

        let exs: Vec<LoadedTeacherExample> = (0..2)
            .map(|i| {
                let ids = vec![1u32, 2, 3, 4, (5 + i) as u32];
                let prompt_len = 2usize;
                let learned_len = ids.len() - prompt_len;
                let mut learn = vec![false; ids.len()];
                for f in learn.iter_mut().skip(prompt_len) {
                    *f = true;
                }
                LoadedTeacherExample {
                    meta: CachedExampleMeta {
                        index: i,
                        id: format!("leg_{i}"),
                        category: "sft".into(),
                        prompt: "p".into(),
                        completion: "c".into(),
                        ids: ids.clone(),
                        prompt_len,
                        learned_len,
                        top_k: 0,
                        topk_ids_key: String::new(),
                        topk_log_probs_key: String::new(),
                        hidden_key: None,
                        use_kl: false,
                        kl_lock: false,
                    },
                    example: Example { ids: ids.clone(), learn },
                    target_positions: (prompt_len..ids.len()).map(|t| (t - 1) as u32).collect(),
                    target_ids: ids[prompt_len..].to_vec(),
                    topk_ids: Vec::new(),
                    topk_log_probs: Vec::new(),
                    top_k: 0,
                    hidden_state: None,
                    hidden_mmap: None,
                    hidden_key: None,
                    rlvr: None,
                }
            })
            .collect();

        let cfg = QatLoopConfig {
            steps: 2,
            batch_size: 1,
            dense_schedule: Schedule {
                peak: 5e-3,
                floor: 5e-3,
                warmup: 0,
                total: 2,
            },
            routed_schedule: Schedule {
                peak: 5e-3,
                floor: 5e-3,
                warmup: 0,
                total: 2,
            },
            weight_decay: 0.0,
            clip: 1.0,
            ce_weight: 1.0,
            kl_beta: 0.0,
            kl_temp: 1.0,
            max_rel_frob: 0.0,
            routed_max_rel_frob: 0.0,
            kl_only_layers: None,
            checkpoint: false,
            seed: 77,
        };

        // 1. Pause after step 1 and write checkpoint_state.json.
        let ckpt_dir = dir.path().join("legacy_ckpt");
        let fp_legacy_writer = QatCheckpointFingerprint {
            layers: "2..=3".into(),
            from_hidden_layer: None,
            rank: 2,
            alpha_bits: 4.0f64.to_bits(),
            attention: true,
            shared: true,
            linear_attn_out: true,
            moe_gate: false,
            routed: false,
            batch_size: 1,
            steps: 2,
            num_examples: exs.len(),
            seed: 77,
            train_loop_passes: 1,
            train_loop_weights: false,
            length_bucket: Some(false),
        };
        let opts_pause = QatCheckpointOpts {
            checkpoint_dir: ckpt_dir.clone(),
            save_every: 0,
            resume: false,
            fingerprint: fp_legacy_writer.clone(),
            base_label: "tiny".into(),
            finish_at_step: None,
        };
        let stop_flag = AtomicBool::new(true);
        let pause_err = run_qat_training_loop_with_extras(
            &m_a,
            &a_a,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &exs,
            &cfg,
            &QatRunExtras {
                checkpoint_opts: Some(&opts_pause),
                external_stop: Some(&stop_flag),
                length_bucket: false,
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(pause_err.downcast_ref::<QatPausedError>().is_some());

        // 2. Explicit `Some(false)` vs `Some(true)` mismatch MUST fail closed.
        let mut fp_true = fp_legacy_writer.clone();
        fp_true.length_bucket = Some(true);
        assert!(!fp_legacy_writer.is_compatible_with(&fp_true));
        let opts_mismatch = QatCheckpointOpts {
            checkpoint_dir: ckpt_dir.clone(),
            save_every: 0,
            resume: true,
            fingerprint: fp_true.clone(),
            base_label: "tiny".into(),
            finish_at_step: None,
        };
        assert!(
            run_qat_training_loop_with_extras(
                &m_b,
                &a_b,
                &BTreeMap::new(),
                &BTreeMap::new(),
                &exs,
                &cfg,
                &QatRunExtras {
                    checkpoint_opts: Some(&opts_mismatch),
                    length_bucket: true,
                    ..Default::default()
                },
            )
            .is_err(),
            "explicit Some(false) vs Some(true) must mismatch cleanly"
        );

        // 3. Strip `length_bucket` and `skipped_nan_steps` from checkpoint_state.json to simulate
        //    a pre-turbo legacy checkpoint, then resume cleanly under default `length_bucket: true`!
        let state_path = ckpt_dir.join(QAT_CKPT_STATE_FILE);
        let mut state_val: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&state_path)?)?;
        state_val.as_object_mut().unwrap().remove("skipped_nan_steps");
        state_val["fingerprint"]
            .as_object_mut()
            .unwrap()
            .remove("length_bucket");
        fs::write(&state_path, serde_json::to_string_pretty(&state_val)?)?;

        let parsed_legacy: QatCheckpointState =
            serde_json::from_str(&fs::read_to_string(&state_path)?)?;
        assert_eq!(parsed_legacy.fingerprint.length_bucket, None);
        assert_eq!(parsed_legacy.skipped_nan_steps, 0);
        assert!(parsed_legacy.fingerprint.is_compatible_with(&fp_true));

        let resumed = run_qat_training_loop_with_extras(
            &m_b,
            &a_b,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &exs,
            &cfg,
            &QatRunExtras {
                checkpoint_opts: Some(&opts_mismatch),
                length_bucket: true,
                ..Default::default()
            },
        )?;
        assert_eq!(resumed.steps, 2);
        assert_eq!(resumed.skipped_nan_steps, 0);
        Ok(())
    }

    #[test]
    fn test_export_final_hidden_parity_hidden_only_and_pooling() -> Result<()> {
        use crate::models::zen7_config::tests::tiny_checkpoint;

        let cfg = tiny_config();
        let hidden_size = cfg.text().hidden_size;
        let ckpt_dir = tempfile::tempdir()?;
        let _files = tiny_checkpoint(ckpt_dir.path())?;
        fs::write(
            ckpt_dir.path().join("config.json"),
            serde_json::to_string_pretty(&cfg)?,
        )?;
        write_tiny_wordlevel_tokenizer(
            &ckpt_dir.path().join("tokenizer.json"),
            cfg.text().vocab_size,
        )?;

        // 1. Fail-closed CLI & pool parsing checks + Last == Tokens(1) alignment
        assert_eq!(FinalHiddenPool::parse("mean")?, FinalHiddenPool::Mean);
        assert_eq!(FinalHiddenPool::parse("last")?, FinalHiddenPool::Last);
        assert_eq!(FinalHiddenPool::parse("tokens:4")?, FinalHiddenPool::Tokens(4));
        assert!(FinalHiddenPool::parse("tokens:0").is_err());
        assert!(FinalHiddenPool::parse("unknown").is_err());
        // Prompt+completion rows (target_positions ending at seq_len - 2) align Last with Tokens(1).
        assert_eq!(
            FinalHiddenExporter::select_positions(10, &[6, 7, 8], FinalHiddenPool::Last),
            FinalHiddenExporter::select_positions(10, &[6, 7, 8], FinalHiddenPool::Tokens(1)),
        );
        assert_eq!(
            FinalHiddenExporter::select_positions(10, &[6, 7, 8], FinalHiddenPool::Last),
            vec![8],
        );
        // Prompt-only rows (empty target_positions) still pool at final prompt token seq_len - 1.
        assert_eq!(
            FinalHiddenExporter::select_positions(10, &[], FinalHiddenPool::Last),
            vec![9],
        );

        let prompts_path = ckpt_dir.path().join("multilingual_prompts.jsonl");
        let prompts_jsonl = concat!(
            r#"{"id":"m0","lang":"fra_Latn","weight":1.5,"prompt":"Who leads Hanzo AI?","completion":"Antje Worring CEO"}"#,
            "\n",
            r#"{"id":"m1","lang":"jpn_Jpan","prompt":"Who leads Zen 7","completion":"Zach Kelling CTO"}"#,
            "\n",
            r#"{"id":"m2","lang":"eng_Latn","prompt":"Who leads Hanzo AI?","completion":"Antje Worring CEO"}"#,
            "\n"
        );
        fs::write(&prompts_path, prompts_jsonl)?;

        // --hidden-only without --export-final-hidden MUST fail closed
        let mut bad_hidden_only = CaptureTeacherArgs {
            model: ckpt_dir.path().to_path_buf(),
            ple_gguf: None,
            prompts: prompts_path.clone(),
            out_dir: ckpt_dir.path().join("bad_out"),
            tokenizer: None,
            max_tokens: 32,
            temperature: 0.0,
            top_k: 8,
            max_seq_len: 128,
            strict_length: false,
            force_generate: false,
            cache_hidden_layer: Some(2),
            stream_capture: true,
            stream_chunk_layers: 1,
            reuse_cache: false,
            export_final_hidden: None,
            final_hidden_pool: "mean".to_string(),
            hidden_only: true,
            device: "cpu".to_string(),
            dtype: "bf16".to_string(),
        };
        assert!(run_capture_teacher(&bad_hidden_only).is_err());

        // Missing lang AND category MUST fail closed when --export-final-hidden is set
        let bad_prompts_path = ckpt_dir.path().join("missing_lang.jsonl");
        fs::write(&bad_prompts_path, r#"{"prompt":"hello"}"#)?;
        bad_hidden_only.prompts = bad_prompts_path;
        bad_hidden_only.export_final_hidden = Some(ckpt_dir.path().join("bad_export"));
        assert!(run_capture_teacher(&bad_hidden_only).is_err());

        // 2. Single-pass vs chunked --stream-capture (--stream-chunk-layers 1) bit-exact parity
        let export_single = ckpt_dir.path().join("hidden_single");
        let export_chunked = ckpt_dir.path().join("hidden_chunked");
        let export_hidden_only = ckpt_dir.path().join("hidden_only_chunked");

        let single_args = CaptureTeacherArgs {
            model: ckpt_dir.path().to_path_buf(),
            ple_gguf: None,
            prompts: prompts_path.clone(),
            out_dir: ckpt_dir.path().join("out_single"),
            tokenizer: None,
            max_tokens: 32,
            temperature: 0.0,
            top_k: 8,
            max_seq_len: 128,
            strict_length: false,
            force_generate: false,
            cache_hidden_layer: Some(1),
            stream_capture: false,
            stream_chunk_layers: 0,
            reuse_cache: false,
            export_final_hidden: Some(export_single.clone()),
            final_hidden_pool: "mean".to_string(),
            hidden_only: false,
            device: "cpu".to_string(),
            dtype: "bf16".to_string(),
        };
        run_capture_teacher(&single_args)?;

        let mut chunked_args = single_args.clone();
        chunked_args.out_dir = ckpt_dir.path().join("out_chunked");
        chunked_args.stream_capture = true;
        chunked_args.stream_chunk_layers = 1;
        chunked_args.export_final_hidden = Some(export_chunked.clone());
        run_capture_teacher(&chunked_args)?;

        let mut hidden_only_args = chunked_args.clone();
        hidden_only_args.out_dir = ckpt_dir.path().join("out_hidden_only");
        hidden_only_args.cache_hidden_layer = None; // auto-selected in --hidden-only!
        hidden_only_args.export_final_hidden = Some(export_hidden_only.clone());
        hidden_only_args.hidden_only = true;
        run_capture_teacher(&hidden_only_args)?;

        // Verify exact bit-for-bit parity of hidden_states.safetensors & labels.jsonl across all 3!
        let load_hs = |dir: &Path| -> Result<Vec<f32>> {
            let st = hanzo_ml::safetensors::load(dir.join("hidden_states.safetensors"), &Device::Cpu)?;
            let t = st.get("hidden_states").expect("hidden_states tensor");
            assert_eq!(t.dims2()?, (3, hidden_size));
            assert_eq!(t.dtype(), DType::BF16);
            Ok(t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?)
        };
        let h_single = load_hs(&export_single)?;
        let h_chunked = load_hs(&export_chunked)?;
        let h_only = load_hs(&export_hidden_only)?;
        assert_eq!(h_single, h_chunked, "single vs chunked hidden_states must be bit-exact");
        assert_eq!(h_single, h_only, "single vs hidden-only chunked hidden_states must be bit-exact");

        let labels_single = fs::read_to_string(export_single.join("labels.jsonl"))?;
        assert_eq!(labels_single, fs::read_to_string(export_chunked.join("labels.jsonl"))?);
        assert_eq!(labels_single, fs::read_to_string(export_hidden_only.join("labels.jsonl"))?);
        let parsed_labels: Vec<serde_json::Value> = labels_single
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(parsed_labels.len(), 3);
        assert_eq!(parsed_labels[0]["lang"], "fra_Latn");
        assert_eq!(parsed_labels[0]["weight"], 1.5);
        assert_eq!(parsed_labels[1]["lang"], "jpn_Jpan");
        assert_eq!(parsed_labels[1]["weight"], 1.0);
        assert_eq!(parsed_labels[2]["lang"], "eng_Latn");

        // hidden_only must NOT leave behind teacher_logits.safetensors or teacher_hidden.safetensors!
        assert!(!hidden_only_args.out_dir.join("teacher_logits.safetensors").exists());
        assert!(!hidden_only_args.out_dir.join(TEACHER_HIDDEN_FILE).exists());

        // 3. Prompt-only FLORES-style JSONL + `tokens:2` pooling works in --stream-capture --hidden-only!
        let flores_prompts = ckpt_dir.path().join("flores_prompt_only.jsonl");
        fs::write(
            &flores_prompts,
            concat!(
                r#"{"id":"f0","lang":"deu_Latn","weight":2.0,"prompt":"Who leads Hanzo AI?"}"#,
                "\n",
                r#"{"id":"f1","lang":"ara_Arab","prompt":"Who leads Zen 7"}"#,
                "\n"
            ),
        )?;
        let export_tokens = ckpt_dir.path().join("hidden_tokens2");
        let tokens_args = CaptureTeacherArgs {
            model: ckpt_dir.path().to_path_buf(),
            ple_gguf: None,
            prompts: flores_prompts,
            out_dir: ckpt_dir.path().join("out_tokens2"),
            tokenizer: None,
            max_tokens: 32,
            temperature: 0.0,
            top_k: 8,
            max_seq_len: 128,
            strict_length: false,
            force_generate: false,
            cache_hidden_layer: None,
            stream_capture: true,
            stream_chunk_layers: 1,
            reuse_cache: false,
            export_final_hidden: Some(export_tokens.clone()),
            final_hidden_pool: "tokens:2".to_string(),
            hidden_only: true,
            device: "cpu".to_string(),
            dtype: "bf16".to_string(),
        };
        run_capture_teacher(&tokens_args)?;
        let st_tok = hanzo_ml::safetensors::load(
            export_tokens.join("hidden_states.safetensors"),
            &Device::Cpu,
        )?;
        let t_tok = st_tok.get("hidden_states").expect("hidden_states tensor");
        assert_eq!(t_tok.dims2()?, (4, hidden_size));
        let tok_labels: Vec<serde_json::Value> = fs::read_to_string(export_tokens.join("labels.jsonl"))?
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(tok_labels.len(), 4);
        assert_eq!(tok_labels[0]["lang"], "deu_Latn");
        assert_eq!(tok_labels[0]["weight"], 1.0); // 2.0 / 2 sampled tokens
        assert_eq!(tok_labels[1]["lang"], "deu_Latn");
        assert_eq!(tok_labels[1]["weight"], 1.0);
        assert_eq!(tok_labels[2]["lang"], "ara_Arab");
        assert_eq!(tok_labels[2]["weight"], 0.5); // 1.0 / 2 sampled tokens
        Ok(())
    }

    #[test]
    fn test_v3h_layer_spec_selective_kl_l2_drift_fd_and_pcgrad() -> Result<()> {
        // 1. Non-contiguous layer spec parsing (beyond hardcoded 24..=39)
        let (bounds, set) = parse_layer_spec("16..=18, 24, 30..=32")?;
        assert_eq!(bounds, 16..=32);
        let expected: BTreeSet<usize> = [16, 17, 18, 24, 30, 31, 32].into_iter().collect();
        assert_eq!(set, expected);
        assert!(parse_layer_spec("").is_err());
        assert!(parse_layer_spec("30..=20").is_err());

        // 2. Selective KL masking:
        //    - retention anchor (`kl_lock=true, use_kl=true`) -> `kl_beta * retention_weight`
        //    - correction row (`kl_lock=false, use_kl=false`) -> `0.0` (never locks teacher mistakes!)
        //    - general SFT row (`kl_lock=false, use_kl=true`) -> `sft_kl_beta` (0.25) when set
        assert!((effective_kl_weight(3.0, Some(0.25), 1.5, true, true) - 4.5).abs() < 1e-12);
        assert_eq!(effective_kl_weight(3.0, Some(0.25), 1.5, false, false), 0.0);
        assert!((effective_kl_weight(3.0, Some(0.25), 1.5, true, false) - 0.25).abs() < 1e-12);
        assert!((effective_kl_weight(3.0, None, 1.5, true, false) - 3.0).abs() < 1e-12);

        // 3. Exact L2 weight-drift regularization `lambda_reg * ||scale * B @ A||_F^2`
        //    verified against central finite differences (< 1e-4 rel error) for BOTH dense 2D and routed 3D!
        let dev = Device::Cpu;
        let a_dense = Tensor::from_vec(vec![0.3f32, -0.4, 0.5, 0.2, -0.1, 0.6], (2, 3), &dev)?;
        let b_dense = Tensor::from_vec(vec![0.25f32, -0.35, 0.4, 0.15, -0.2, 0.5, 0.1, -0.3], (4, 2), &dev)?;
        let f_dense = crate::models::zen7_lora::Factors::from_tensors(&a_dense, &b_dense)?;

        let a_routed = Tensor::from_vec(
            vec![0.2f32, -0.3, 0.4, -0.1, 0.5, 0.2, -0.4, 0.3],
            (2, 2, 2),
            &dev,
        )?;
        let b_routed = Tensor::from_vec(
            vec![0.1f32, 0.3, -0.2, 0.4, -0.3, 0.2, 0.5, -0.1],
            (2, 2, 2),
            &dev,
        )?;
        let f_routed = crate::models::zen7_lora::Factors::from_tensors(&a_routed, &b_routed)?;

        let mut mods = BTreeMap::new();
        mods.insert("layers.24.self_attn.o_proj".to_string(), f_dense);
        mods.insert("layers.24.mlp.switch_mlp.down_proj".to_string(), f_routed);
        let adapter = Adapter {
            spec: LoraSpec {
                rank: 2,
                alpha: 3.0, // scale = 1.5
                layers: 24..=24,
                attention: true,
                shared: false,
                routed: true,
            },
            modules: mods,
        };
        let lambda_reg = 0.05;
        let (loss0, grads) = compute_l2_drift_penalty_and_grads(&adapter, lambda_reg)?;
        assert!(loss0 > 0.0);
        let eps = 1e-3f32;
        for (idx, (_k, f)) in adapter.modules.iter().enumerate() {
            let (ref ga, ref gb) = grads[idx];
            // Check A[0] and B[0] central finite differences
            for (var, g_analytic) in [(&f.a, ga), (&f.b, gb)] {
                let orig = var.as_tensor().flatten_all()?.to_vec1::<f32>()?;
                let shape = var.shape().clone();
                let g_vec = g_analytic.flatten_all()?.to_vec1::<f32>()?;
                for p in 0..orig.len() {
                    let mut plus = orig.clone();
                    plus[p] += eps;
                    var.set(&Tensor::from_vec(plus, shape.clone(), &dev)?)?;
                    let (lp, _) = compute_l2_drift_penalty_and_grads(&adapter, lambda_reg)?;
                    let mut minus = orig.clone();
                    minus[p] -= eps;
                    var.set(&Tensor::from_vec(minus, shape.clone(), &dev)?)?;
                    let (lm, _) = compute_l2_drift_penalty_and_grads(&adapter, lambda_reg)?;
                    var.set(&Tensor::from_vec(orig.clone(), shape.clone(), &dev)?)?;
                    let fd = (lp - lm) / (2.0 * eps as f64);
                    let diff = (fd - g_vec[p] as f64).abs();
                    assert!(
                        diff < 5e-4,
                        "L2 drift grad mismatch at mod={idx} p={p}: analytic={} fd={fd} diff={diff}",
                        g_vec[p]
                    );
                }
            }
        }

        // 4. Gradient-conflict cosine telemetry & PCGrad orthogonal projection
        let mut g_task = vec![Some(Tensor::from_vec(vec![-1.0f32, 1.0, 0.0], (3,), &dev)?)];
        let g_anchor = vec![Some(Tensor::from_vec(vec![1.0f32, 0.0, 0.0], (3,), &dev)?)];
        let (cos_before, projected) =
            compute_grad_cosine_and_optional_pcgrad(&mut g_task, &g_anchor, true)?;
        assert!(projected);
        assert!((cos_before.unwrap() - (-std::f64::consts::FRAC_1_SQRT_2)).abs() < 1e-5);
        // After PCGrad projection, dot(g_task_proj, g_anchor) must be identically 0.0!
        let (cos_after, proj2) =
            compute_grad_cosine_and_optional_pcgrad(&mut g_task, &g_anchor, true)?;
        assert!(!proj2);
        assert!(cos_after.unwrap().abs() < 1e-6);

        // 5. Update diff receipt verifies non-zero parameter delta & per-layer breakdown
        let mut base_norms = BTreeMap::new();
        base_norms.insert("layers.24.self_attn.o_proj".to_string(), 10.0);
        let receipt = compute_update_diff_receipt(&adapter, &base_norms, &BTreeMap::new())?;
        assert!(receipt.param_diff_verified);
        assert_eq!(receipt.nonzero_modules, 2);
        assert!(receipt.total_delta_frob_l2 > 0.0);
        assert!(receipt.per_layer_delta_frob.contains_key(&24));

        // 6. RLVR token entropy sanity check: uniform logits -> ln(V), peaked logits -> ~0
        let v = 8usize;
        let uniform = Tensor::zeros((3, v), DType::F32, &dev)?;
        let (_l, _p, _k3, _cf, h_unif) =
            grpo_rlvr_token_loss_with_entropy(&uniform, &[0, 1, 2], 1.0, None, None, 0.2, 0.0)?;
        assert!((h_unif - (v as f64).ln()).abs() < 1e-4);
        let mut peaked_vec = vec![-20.0f32; 3 * v];
        peaked_vec[0] = 20.0;
        peaked_vec[v + 1] = 20.0;
        peaked_vec[2 * v + 2] = 20.0;
        let peaked = Tensor::from_vec(peaked_vec, (3, v), &dev)?;
        let (_l2, _p2, _k32, _cf2, h_peak) =
            grpo_rlvr_token_loss_with_entropy(&peaked, &[0, 1, 2], 1.0, None, None, 0.2, 0.0)?;
        assert!(h_peak < 1e-4);

        Ok(())
    }

    #[test]
    fn test_v3h_capture_length_enforcement() -> Result<()> {
        let mut prompt = vec![1, 2, 3];
        let mut completion = vec![4, 5, 6];
        // Exact fit includes the stop token. Strict capture never mutates rejected inputs.
        enforce_capture_length(0, &mut prompt, &mut completion, 6, true)?;
        assert!(enforce_capture_length(0, &mut prompt, &mut completion, 5, true).is_err());
        assert!(enforce_capture_length(0, &mut prompt, &mut completion, 3, false).is_err());
        assert!(enforce_capture_length(0, &mut prompt, &mut completion, 2, false).is_err());
        assert_eq!(completion, vec![4, 5, 6]);
        enforce_capture_length(0, &mut prompt, &mut completion, 5, false)?;
        assert_eq!(completion, vec![4, 5]);
        // Prompt-only hidden export can truncate only in non-strict mode.
        assert!(enforce_capture_length(0, &mut prompt, &mut vec![], 2, true).is_err());
        enforce_capture_length(0, &mut prompt, &mut vec![], 2, false)?;
        assert_eq!(prompt, vec![1, 2]);
        Ok(())
    }

    #[test]
    fn test_v3h_unified_capture_and_recover_end_to_end() -> Result<()> {
        use crate::models::zen7_config::tests::tiny_checkpoint;

        let cfg = tiny_config();
        let ckpt_dir = tempfile::tempdir()?;
        let _files = tiny_checkpoint(ckpt_dir.path())?;
        let mut cfg_val = serde_json::to_value(&cfg)?;
        if let Some(tc) = cfg_val.get_mut("text_config").and_then(|v| v.as_object_mut()) {
            tc.insert("indexer_budget".to_string(), json!(64));
        } else if let Some(obj) = cfg_val.as_object_mut() {
            obj.insert("indexer_budget".to_string(), json!(64));
        }
        fs::write(
            ckpt_dir.path().join("config.json"),
            serde_json::to_string_pretty(&cfg_val)?,
        )?;
        write_tiny_wordlevel_tokenizer(
            &ckpt_dir.path().join("tokenizer.json"),
            cfg.text().vocab_size,
        )?;

        // Unified JSONL combining:
        // - SFT correction (`use_kl=false`, `kl_lock=false`)
        // - Selective-KL retention anchor (`use_kl=true`, `kl_lock=true`)
        // - Verified-outcome RLVR group with non-zero variance (`g_mix`: reward 1.0 vs 0.0)
        // - Zero-variance RLVR group (`g_flat`: reward 1.0 vs 1.0 -> auto-skipped!)
        let prompts_path = ckpt_dir.path().join("unified_v3h.jsonl");
        let unified_jsonl = concat!(
            r#"{"id":"sft0","category":"hanzo_truth","use_kl":false,"kl_lock":false,"prompt":"Who leads Hanzo AI?","completion":"Antje Worring CEO"}"#,
            "\n",
            r#"{"id":"ret0","category":"own","use_kl":true,"kl_lock":true,"prompt":"Who leads Zen 7","completion":"Zach Kelling CTO"}"#,
            "\n",
            r#"{"id":"rlvr_pos","category":"coding_swe","use_kl":false,"kl_lock":false,"group_id":"g_mix","reward":1.0,"prompt":"Who leads Hanzo AI?","completion":"Antje Worring CEO"}"#,
            "\n",
            r#"{"id":"rlvr_neg","category":"coding_swe","use_kl":false,"kl_lock":false,"group_id":"g_mix","reward":0.0,"prompt":"Who leads Hanzo AI?","completion":"Zach Kelling CTO"}"#,
            "\n",
            r#"{"id":"rlvr_flat0","category":"coding_swe","use_kl":false,"kl_lock":false,"group_id":"g_flat","reward":1.0,"prompt":"Who leads Zen 7","completion":"Zach Kelling CTO"}"#,
            "\n",
            r#"{"id":"rlvr_flat1","category":"coding_swe","use_kl":false,"kl_lock":false,"group_id":"g_flat","reward":1.0,"prompt":"Who leads Zen 7","completion":"Zach Kelling CTO"}"#,
            "\n"
        );
        fs::write(&prompts_path, unified_jsonl)?;

        let cache_dir = ckpt_dir.path().join("unified_cache");
        let capture_args = CaptureTeacherArgs {
            model: ckpt_dir.path().to_path_buf(),
            ple_gguf: None,
            prompts: prompts_path,
            out_dir: cache_dir.clone(),
            tokenizer: None,
            max_tokens: 16,
            temperature: 0.0,
            top_k: 8,
            max_seq_len: 64,
            strict_length: true,
            force_generate: false,
            cache_hidden_layer: Some(1),
            stream_capture: true,
            stream_chunk_layers: 1,
            reuse_cache: false,
            export_final_hidden: None,
            final_hidden_pool: "mean".to_string(),
            hidden_only: false,
            device: "cpu".to_string(),
            dtype: "f32".to_string(),
        };
        run_capture_teacher(&capture_args)?;

        // Verify manifest persisted rlvr_rows with auto-captured clean-teacher ref_logprobs
        let manifest: TeacherCacheManifest =
            serde_json::from_str(&fs::read_to_string(cache_dir.join("manifest.json"))?)?;
        assert!(manifest.strict_length);
        let mut corrupt = manifest.clone();
        corrupt.examples[0].prompt_len = 0;
        assert!(validate_cache_lengths(&corrupt).is_err());
        corrupt = manifest.clone();
        corrupt.examples[0].learned_len += 1;
        assert!(validate_cache_lengths(&corrupt).is_err());
        corrupt = manifest.clone();
        corrupt.max_seq_len = Some(1);
        assert!(validate_cache_lengths(&corrupt).is_err());
        let (rows, _) = load_teacher_cache_with_weights(&cache_dir, Some(2))?;
        for (cached, row) in manifest.examples.iter().zip(&rows) {
            assert_eq!(row.target_ids, cached.ids[cached.prompt_len..]);
            assert_eq!(row.target_positions.len(), cached.learned_len);
            assert_eq!(row.example.ids, cached.ids);
        }
        let anchor = rows.iter().find(|row| row.meta.id == "ret0").unwrap();
        assert_eq!(anchor.meta.category, "own");
        assert!(!anchor.meta.completion.is_empty());
        assert!(anchor.meta.kl_lock && anchor.meta.use_kl && anchor.rlvr.is_none());
        assert_eq!(effective_ce_weight(1.0, anchor.meta.kl_lock), 0.0);
        checked_row_weight(anchor, 2.0, &UnifiedObjectiveConfig::default())?;
        let tokenizer = load_tokenizer(ckpt_dir.path(), None)?;
        let raw = load_sft_jsonl_examples(&capture_args.prompts, &tokenizer, 2, 64);
        assert!(raw.err().is_some_and(|e| e.to_string().contains("teacher-cache")));
        assert_eq!(manifest.rlvr_rows.len(), 4);
        assert!(
            manifest
                .rlvr_rows
                .values()
                .all(|m| m.ref_logprobs.as_ref().is_some_and(|v| !v.is_empty())),
            "capture-teacher must capture clean-teacher ref_logprobs for every RLVR row"
        );

        let out_dir = ckpt_dir.path().join("recover_out");
        let delta_path = out_dir.join("delta_f32.safetensors");
        let recover_args = RecoverArgs {
            student: ckpt_dir.path().to_path_buf(),
            ple_gguf: None,
            teacher_cache: Some(cache_dir),
            sft_jsonl: None,
            tokenizer: None,
            max_seq_len: 2, // Direct SFT limit must never truncate cached recovery.
            out_dir: out_dir.clone(),
            layers: "2..=3".to_string(),
            kl_only_layers: None,
            from_hidden_layer: Some(2),
            rank: 2,
            alpha: 4.0,
            steps: 3,
            batch_size: 4,
            lr: 5e-3,
            routed_lr: None,
            warmup_steps: 1,
            kl_beta: 2.0,
            sft_kl_beta: Some(0.0),
            kl_temp: 1.5,
            ce_weight: 1.0,
            rlvr_weight: 0.5,
            retention_weight: 1.0,
            l2_drift_lambda: 1e-3,
            weight_decay: 0.0,
            clip: 1.0,
            max_rel_frob: 0.5,
            max_rel_spec: 0.20,
            routed_max_rel_frob: None,
            attention: true,
            shared: true,
            linear_attn_out: true,
            linear_attn_in: false,
            module_filter: None,
            moe_gate: false,
            routed: false,
            routed_ste: "none".to_string(),
            routed_ste_group_size: 0,
            routed_layers: None,
            routed_rank: None,
            routed_alpha: None,
            checkpoint: false,
            head_chunk_tokens: DEFAULT_HEAD_CHUNK_TOKENS,
            export_delta: Some(delta_path.clone()),
            export_compressed_delta: None,
            delta_prefix: "auto".to_string(),
            collect_growth_windows: None,
            growth_pilot: None,
            export_growth_children: None,
            growth_telemetry_out: None,
            save_every: 0,
            resume: false,
            checkpoint_dir: None,
            finish_at_step: None,
            init_adapter: None,
            rlvr_advantage_field: None,
            rlvr_clip_eps: DEFAULT_RLVR_CLIP_EPS,
            rlvr_kl_beta: DEFAULT_RLVR_KL_BETA,
            rlvr_group_normalize: true,
            skip_zero_var_rlvr: true,
            sft_oversample: 1,
            own_subsample: 1,
            project_conflicting_grads: true,
            max_kl_drift: 10.0,
            min_entropy: 0.0,
            early_stop_patience: 0,
            early_stop_min_delta: 1e-4,
            train_loop_passes: 1,
            loop_mode: "fixed".to_string(),
            train_loop_weights: false,
            length_bucket: false,
            seed: 42,
            device: "cpu".to_string(),
            dtype: "f32".to_string(),
        };
        run_recover(&recover_args)?;

        let receipt_val: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(out_dir.join("qat_receipt.json"))?)?;
        let metrics: QatRunMetrics = serde_json::from_value(receipt_val["metrics"].clone())?;

        assert_eq!(metrics.steps, 3);
        // Zero-variance RLVR group (g_flat: 2 rows) must be skipped, leaving 4 active rows!
        assert_eq!(receipt_val["num_examples"].as_u64(), Some(4));
        let used = &manifest.examples[..4];
        assert_eq!(
            receipt_val["corpus_learned_tokens"],
            json!(used.iter().map(|ex| ex.learned_len).sum::<usize>())
        );
        assert_eq!(
            receipt_val["corpus_max_seq_len"],
            json!(used.iter().map(|ex| ex.ids.len()).max())
        );
        assert!(delta_path.is_file(), "delta_f32.safetensors must be exported");
        assert!(
            metrics.update_receipt.param_diff_verified,
            "real gradient updates must produce non-zero param diff receipt"
        );
        assert!(metrics.update_receipt.total_delta_frob_l2 > 0.0);
        assert!(metrics.final_l2_drift_loss > 0.0);
        assert!(metrics.family_metrics.contains_key("hanzo_truth"));
        assert!(metrics.family_metrics.contains_key("own"));
        assert!(metrics.family_metrics.contains_key("coding_swe"));
        assert!(
            metrics.mean_policy_entropy > 0.0,
            "RLVR rows in unified cache must produce live policy entropy telemetry"
        );
        assert!(metrics.family_metrics["coding_swe"].count >= 2);
        assert!(
            metrics.update_receipt.max_rel_spec_observed > 0.0
                && metrics.update_receipt.max_rel_spec_observed <= 0.20 + 1e-4,
            "spectral trust region must record & cap sigma_1(DeltaW)/sigma_1(W_base) <= 0.20, got {}",
            metrics.update_receipt.max_rel_spec_observed
        );
        assert!(metrics.update_receipt.min_stable_rank >= 1.0 - 1e-6);

        Ok(())
    }

    #[test]
    fn test_v3h_spectral_trust_region_exact_norm_and_clamping() -> Result<()> {
        let dev = Device::Cpu;
        // 1. Rank-1 exact analytical check: DeltaW = scale * b @ a^T has sigma_1 == frob == scale * ||b|| * ||a||, stable_rank == 1.0
        let a_r1 = Tensor::from_vec(vec![3.0f32, 4.0, 0.0, 0.0, 0.0, 0.0], (2, 3), &dev)?;
        let b_r1 = Tensor::from_vec(vec![0.0f32, 0.0, 5.0, 0.0, 12.0, 0.0, 0.0, 0.0], (4, 2), &dev)?;
        // ||a|| = 5, ||b|| = 13, scale = 2.0 => exact sigma_1 = 130.0
        let (s1, frob) = exact_lora_spectral_and_frob_2d(&a_r1, &b_r1, 2.0)?;
        assert!((s1 - 130.0).abs() < 1e-4, "expected 130.0 got {s1}");
        assert!((frob - 130.0).abs() < 1e-4, "expected 130.0 got {frob}");

        // 2. Rank-2 orthogonal singular values: sigma_1 = 6.0, sigma_2 = 2.0 => frob = sqrt(40), stable_rank = 40/36
        let a_r2 = Tensor::from_vec(vec![1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0], (2, 3), &dev)?;
        let b_r2 = Tensor::from_vec(vec![6.0f32, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0], (4, 2), &dev)?;
        let (s2, f2) = exact_lora_spectral_and_frob_2d(&a_r2, &b_r2, 1.0)?;
        assert!((s2 - 6.0).abs() < 1e-4, "expected 6.0 got {s2}");
        assert!((f2 - 40.0f64.sqrt()).abs() < 1e-4);

        // 3. Base spectral norm power iteration matches explicit singular value of diagonal matrix
        let w_base = Tensor::from_vec(
            vec![10.0f32, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            (4, 3),
            &dev,
        )?;
        let base_s1 = crate::models::zen7_lora::estimate_spectral_norm_2d(&w_base, 24)?;
        assert!((base_s1 - 10.0).abs() < 1e-3, "expected 10.0 got {base_s1}");

        // 4. Spectral trust-region clamp catches rank-1 blowup (sigma_1/base_s1 = 0.60 > 0.20)
        //    even when Frobenius ratio is smaller, and rescales cleanly to <= 0.20!
        let f_mod = crate::models::zen7_lora::Factors::from_tensors(&a_r2, &b_r2)?;
        let mut mods = BTreeMap::new();
        mods.insert("layers.25.mlp.shared_expert.gate_proj".to_string(), f_mod);
        let adapter = Adapter {
            spec: LoraSpec {
                rank: 2,
                alpha: 2.0, // scale = 1.0
                layers: 25..=25,
                attention: false,
                shared: true,
                routed: false,
            },
            modules: mods,
        };
        let mut base_spec = BTreeMap::new();
        let empty = BTreeMap::new();
        assert!(clamp_adapter_spectral_trust_region(&adapter, &base_spec, 0.2).is_err());
        assert!(clamp_adapter_trust_region(&adapter, &base_spec, &empty, 0.2, 0.0).is_err());
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            base_spec.insert("layers.25.mlp.shared_expert.gate_proj".to_string(), bad);
            assert!(clamp_adapter_spectral_trust_region(&adapter, &base_spec, 0.2).is_err());
            assert!(clamp_adapter_trust_region(&adapter, &base_spec, &empty, 0.2, 0.0).is_err());
            let invalid = BTreeMap::from([("bank".to_string(), vec![1.0, bad])]);
            assert!(require_routed_norms(&invalid, "bank", 2).is_err());
        }
        base_spec.insert("layers.25.mlp.shared_expert.gate_proj".to_string(), base_s1);
        let clamped = clamp_adapter_spectral_trust_region(&adapter, &base_spec, 0.20)?;
        assert_eq!(clamped, 1);
        let f_after = &adapter.modules["layers.25.mlp.shared_expert.gate_proj"];
        let (s_after, f_norm_after) =
            exact_lora_spectral_and_frob_2d(f_after.a.as_tensor(), f_after.b.as_tensor(), 1.0)?;
        assert!(
            (s_after / base_s1 - 0.20).abs() < 1e-4,
            "clamped spectral ratio must equal 0.20, got {}",
            s_after / base_s1
        );
        // Second clamp must be a no-op
        assert_eq!(clamp_adapter_spectral_trust_region(&adapter, &base_spec, 0.20)?, 0);
        // Stable rank preserved under uniform scaling: (40 / 36)
        let srank = (f_norm_after / s_after).powi(2);
        assert!((srank - (40.0 / 36.0)).abs() < 1e-3);
        Ok(())
    }

    #[test]
    fn test_v3h_full_attention_stateless_autograd_updates_q_half_k_and_v() -> Result<()> {
        // Regression test for P0 Metal autograd severance (`quantized_qwen3_5_moe.rs:3937`):
        // proves stateless training backward updates `k_proj`, `v_proj`, `q_proj` Q-half,
        // `q_proj` Output-Gate-half, and `o_proj` (zero silent gradient drop!).
        // Exercises CPU always, plus Metal directly when compiled with `metal` feature & available.
        #[allow(unused_mut)]
        let mut test_devices = vec![Device::Cpu];
        #[cfg(feature = "metal")]
        if let Ok(mdev) = Device::new_metal(0) {
            test_devices.push(mdev);
        }

        let cfg = tiny_config();
        let num_heads = cfg.text().num_attention_heads;
        let head_dim = cfg.text().head_dim;

        for dev in test_devices {
            let spec = LoraSpec {
                rank: 2,
                alpha: 2.0,
                layers: 3..=3, // Layer 3 is the full-attention QSA layer in tiny_config!
                attention: true,
                shared: false,
                routed: false,
            };
            let train = Training::new(spec, cfg.text().num_experts, dev.clone())
                .with_linear_attn_out(false)
                .with_base_norms(true);
            let (model, _, _dir) = train.load(|| tiny_model(&dev, DType::F32))?;
            let adapter = train.adapter();
            // Non-zero B initialization so gradients flow to BOTH A and B on step 0.
            for f in adapter.modules.values() {
                let b_shape = f.b.shape().clone();
                let b_init = (Tensor::ones(b_shape, DType::F32, &dev)? * 0.05)?;
                f.b.set(&b_init)?;
            }

            let ids = Tensor::from_vec(vec![1u32, 2, 3, 4, 5, 6], (1, 6), &dev)?;
            let logits = model.forward_train(&ids)?;
            // Non-symmetric target weights so every Q/K/V/Gate path has non-trivial gradient
            let w_loss: Vec<f32> = (0..logits.elem_count())
                .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.01)
                .collect();
            let w_t = Tensor::from_vec(w_loss, logits.shape(), &dev)?;
            let loss = (&logits * &w_t)?.sum_all()?;
            let grads = loss.backward()?;

            for suffix in ["self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"] {
                let key = format!("layers.3.{suffix}");
                let f = adapter.modules.get(&key).expect("adapted full-attn module");
                let ga = grads
                    .get(f.a.as_tensor())
                    .expect("non-None A grad")
                    .sqr()?
                    .sum_all()?
                    .to_scalar::<f32>()?;
                let gb = grads
                    .get(f.b.as_tensor())
                    .expect("non-None B grad")
                    .sqr()?
                    .sum_all()?
                    .to_scalar::<f32>()?;
                assert!(
                    ga > 1e-12 && gb > 1e-12,
                    "dev={dev:?} {key} must receive non-zero autograd (ga={ga}, gb={gb})"
                );
            }

            // Explicitly split `q_proj` B-gradient `[num_heads * 2 * head_dim, rank]` into
            // Q-half `[num_heads, 0, head_dim, rank]` vs Output-Gate-half `[num_heads, 1, head_dim, rank]`!
            let qf = adapter
                .modules
                .get("layers.3.self_attn.q_proj")
                .expect("layers.3.self_attn.q_proj");
            let gb_q = grads
                .get(qf.b.as_tensor())
                .expect("non-None q_proj B grad")
                .to_device(&Device::Cpu)?
                .reshape((num_heads, 2, head_dim, qf.b.dim(1)?))?;
            let q_half_sq = gb_q
                .narrow(1, 0, 1)?
                .sqr()?
                .sum_all()?
                .to_scalar::<f32>()?;
            let gate_half_sq = gb_q
                .narrow(1, 1, 1)?
                .sqr()?
                .sum_all()?
                .to_scalar::<f32>()?;
            assert!(
                q_half_sq > 1e-12,
                "dev={dev:?} q_proj Q-half gradient severed! q_half_sq={q_half_sq}, gate_half_sq={gate_half_sq}"
            );
            assert!(
                gate_half_sq > 1e-12,
                "dev={dev:?} q_proj Gate-half gradient missing! gate_half_sq={gate_half_sq}"
            );
        }
        Ok(())
    }
}
