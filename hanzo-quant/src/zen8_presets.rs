//! Quantization policy presets and deterministic byte-budget estimator for
//! **Zen 8 / Zen 7 Mini (`35B-A3B`)** on consumer `4 GB` (`zen8-4gb`) and `8 GB` (`zen8-8gb`) GPUs.
//!
//! # Architecture Split
//! - **Routed MoE experts (`L0..39` / `L16..39`):** True 1.58-bit `5-trits/byte` ternary
//!   ([`crate::tq1_58::BlockTq1_58Super`] `1.640625 bpw`, or [`crate::tq1_58::BlockTq1_58`] `1.6875 bpw`),
//!   strictly `{-1, 0, +1} * d` with zero `q == 3` codes, SSD-streamed through a GPU hot-expert LRU cache.
//! - **Dense spine (Attention `q/k/v/o`, GDN linear-attention `ssm_*`, shared expert `shexp`,
//!   MoE router gate, `lm_head` / `output`):** `Q4_0` (`zen8-4gb`) or `Q4_K` (`zen8-8gb`), shrinking
//!   the GPU-resident dense spine from `~1.92 GiB` (`Q8_0`) to **`~1.02 GiB`** and freeing `~0.90 GiB`
//!   of hot-expert VRAM on 4 GB cards.
//! - **`token_embd` / `embed_tokens`:** Tagged for host-RAM / SSD-`mmap` placement (`0.0 GiB` GPU VRAM).
//! - **`PLE` (`Layer-2` / `ple.*` + `.plebank`):** Strictly external SSD-`mmap` (`0.0 GiB` GPU VRAM,
//!   unlimited SSD scale).

#![deny(warnings)]

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::tq1_58::{
    BLOCK_TQ1_58_BYTES, BLOCK_TQ1_58_SUPER_BYTES, QK_TQ1_58, QK_TQ1_58_SUPER,
};

/// Bytes per GiB (`2^30`).
pub const GIB: u64 = 1024 * 1024 * 1024;

/// Bytes per MiB (`2^20`).
pub const MIB: u64 = 1024 * 1024;

/// Hard peak GPU VRAM ceiling for `zen8-4gb` (`3.50 GiB`, leaving `0.50 GiB` OS/display headroom).
pub const ZEN8_4GB_VRAM_CEILING_BYTES: u64 = 3_758_096_384; // 3.50 * 1024^3

/// Hard peak GPU VRAM ceiling for `zen8-8gb` (`7.25 GiB`, leaving `0.75 GiB` OS/display headroom).
pub const ZEN8_8GB_VRAM_CEILING_BYTES: u64 = 7_784_628_224; // 7.25 * 1024^3

/// Quantization preset targeting consumer 4 GB or 8 GB GPUs (`zoo.network` nodes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Zen8QuantPreset {
    /// `zen8-4gb`: `TQ1_58Super` (`1.640625 bpw`) routed experts + `Q4_0` dense spine,
    /// `token_embd` on host-RAM/SSD-`mmap`, external SSD-`mmap` PLE (`0.0 GiB` VRAM),
    /// peak GPU VRAM `<= 3.50 GiB`.
    Zen8_4Gb,
    /// `zen8-8gb`: `TQ1_58Super` (`1.640625 bpw`) routed experts + `Q4_K` dense spine,
    /// `token_embd` on host-RAM/SSD-`mmap`, external SSD-`mmap` PLE (`0.0 GiB` VRAM),
    /// peak GPU VRAM `<= 7.25 GiB`.
    Zen8_8Gb,
}

impl Zen8QuantPreset {
    /// Canonical CLI slug.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Zen8_4Gb => "zen8-4gb",
            Self::Zen8_8Gb => "zen8-8gb",
        }
    }

    /// Peak GPU VRAM budget ceiling in bytes.
    pub const fn vram_ceiling_bytes(self) -> u64 {
        match self {
            Self::Zen8_4Gb => ZEN8_4GB_VRAM_CEILING_BYTES,
            Self::Zen8_8Gb => ZEN8_8GB_VRAM_CEILING_BYTES,
        }
    }

    /// Target tensor format for routed MoE experts (`{-1, 0, +1}*d`, zero `q == 3` codes).
    pub const fn routed_expert_format(self) -> Zen8TensorFormat {
        Zen8TensorFormat::Tq1_58Super
    }

    /// Target tensor format for the GPU-resident dense spine.
    pub const fn dense_spine_format(self) -> Zen8TensorFormat {
        match self {
            Self::Zen8_4Gb => Zen8TensorFormat::Q4_0,
            Self::Zen8_8Gb => Zen8TensorFormat::Q4K,
        }
    }

    /// Target tensor format for `token_embd` (stored on disk, mapped via host-RAM / SSD-`mmap`).
    pub const fn token_embedding_format(self) -> Zen8TensorFormat {
        match self {
            Self::Zen8_4Gb => Zen8TensorFormat::Q4_0,
            Self::Zen8_8Gb => Zen8TensorFormat::Q8_0,
        }
    }

    /// Reserved GPU VRAM for hybrid KV cache (10 full-attn GQA-2 layers + 30 GDN recurrent states)
    /// and runtime activation/scratch arena.
    pub const fn kv_and_runtime_vram_bytes(self) -> u64 {
        match self {
            // 4k-8k hybrid KV (~160 MiB) + 30 GDN states (~16 MiB) + scratch (~212 MiB) = 388 MiB
            Self::Zen8_4Gb => 388 * MIB,
            // 16k-32k hybrid KV (~320 MiB) + 30 GDN states (~16 MiB) + scratch (~256 MiB) = 592 MiB
            Self::Zen8_8Gb => 592 * MIB,
        }
    }

    /// Safety reserve kept strictly below [`Self::vram_ceiling_bytes`] so allocator fragmentation
    /// never crosses the ceiling.
    pub const fn allocator_headroom_bytes(self) -> u64 {
        match self {
            Self::Zen8_4Gb => 64 * MIB,
            Self::Zen8_8Gb => 128 * MIB,
        }
    }
}

impl fmt::Display for Zen8QuantPreset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Zen8QuantPreset {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "zen8-4gb" | "zen8_4gb" | "4gb" => Ok(Self::Zen8_4Gb),
            "zen8-8gb" | "zen8_8gb" | "8gb" => Ok(Self::Zen8_8Gb),
            other => Err(format!(
                "unknown Zen 8 quantization preset `{other}` (expected `zen8-4gb` or `zen8-8gb`)"
            )),
        }
    }
}

/// Logical tensor format tag emitted by Zen 8 quantization policies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Zen8TensorFormat {
    /// True 1.58-bit `5-trits/byte` 512-weight super-block (`105 B / 512 w = 1.640625 bpw`).
    Tq1_58Super,
    /// True 1.58-bit `5-trits/byte` 256-weight block (`54 B / 256 w = 1.6875 bpw`, `TQ1_0` size).
    Tq1_58,
    /// Legacy packed ternary (`28 B / 128 w = 1.75 bpw`).
    Ptq1_0,
    /// GGML `Q4_0` (`18 B / 32 w = 4.50 bpw`).
    Q4_0,
    /// GGML `Q4_K` (`144 B / 256 w = 4.50 bpw`).
    Q4K,
    /// GGML `Q8_0` (`34 B / 32 w = 8.50 bpw`).
    Q8_0,
    /// Unquantized 16-bit BFloat16 (vision tower & sensitive multimodal weights).
    Bf16,
    /// Unquantized 32-bit float (1-D norms, biases, small SSM scalars).
    F32,
    /// External SSD-`mmap` PLE table (`PLE-Q4_0.gguf` / `.plebank`, `0.0 GiB` GPU VRAM).
    ExternalPleQ4_0,
}

impl Zen8TensorFormat {
    /// Exact `(bytes_per_block, weights_per_block)` ratio for deterministic byte budgeting.
    pub const fn block_ratio(self) -> (u64, u64) {
        match self {
            Self::Tq1_58Super => (BLOCK_TQ1_58_SUPER_BYTES as u64, QK_TQ1_58_SUPER as u64),
            Self::Tq1_58 => (BLOCK_TQ1_58_BYTES as u64, QK_TQ1_58 as u64),
            Self::Ptq1_0 => (28, 128),
            Self::Q4_0 => (18, 32),
            Self::Q4K => (144, 256),
            Self::Q8_0 => (34, 32),
            Self::Bf16 => (2, 1),
            Self::F32 => (4, 1),
            Self::ExternalPleQ4_0 => (18, 32),
        }
    }

    /// Exact byte size for `weights` elements (rounding up to whole blocks).
    pub const fn bytes_for_weights(self, weights: u64) -> u64 {
        let (bpb, wpb) = self.block_ratio();
        weights.div_ceil(wpb) * bpb
    }

    /// Exact bits per weight.
    pub const fn bits_per_weight(self) -> f64 {
        let (bpb, wpb) = self.block_ratio();
        (bpb * 8) as f64 / wpb as f64
    }

    /// Whether this format is a strict true-ternary `{-1, 0, +1}*d` encoding (zero `q == 3` codes).
    pub const fn is_true_ternary(self) -> bool {
        matches!(self, Self::Tq1_58Super | Self::Tq1_58 | Self::Ptq1_0)
    }

    /// Short canonical format name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tq1_58Super => "TQ1_58_SUPER",
            Self::Tq1_58 => "TQ1_58",
            Self::Ptq1_0 => "PTQ1_0",
            Self::Q4_0 => "Q4_0",
            Self::Q4K => "Q4_K",
            Self::Q8_0 => "Q8_0",
            Self::Bf16 => "BF16",
            Self::F32 => "F32",
            Self::ExternalPleQ4_0 => "PLE_Q4_0_MMAP",
        }
    }
}

/// Functional tensor role within Zen 7 / Zen 8 hybrid MoE architectures.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TensorQuantRole {
    RoutedExpert,
    DenseAttention,
    DenseLinearAttn,
    DenseSharedExpert,
    DenseRouter,
    LmHead,
    TokenEmbedding,
    PerLayerEmbedding,
    NormOrBias,
    VisionTower,
}

/// Memory residency placement for a tensor under a Zen 8 preset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TensorPlacement {
    /// Pinned in GPU VRAM for zero-stall per-token execution.
    GpuResident,
    /// Stored on SSD and streamed into a bounded GPU Hot-Expert LRU cache.
    GpuHotLruSsdStream,
    /// Mapped in host RAM / SSD-`mmap` (`0.0 GiB` GPU VRAM).
    HostRamMmap,
    /// Strictly external SSD-`mmap` (`0.0 GiB` GPU VRAM, unlimited SSD scale).
    ExternalSsdMmap,
}

impl TensorPlacement {
    /// Whether this tensor consumes zero GPU VRAM.
    pub const fn is_zero_vram(self) -> bool {
        matches!(self, Self::HostRamMmap | Self::ExternalSsdMmap)
    }
}

/// Per-tensor quantization and placement assignment returned by [`classify_zen8_tensor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorQuantAssignment {
    pub role: TensorQuantRole,
    pub format: Zen8TensorFormat,
    pub placement: TensorPlacement,
}

/// Classify any Zen 7 / Zen 8 GGUF or HuggingFace safetensors weight name under a [`Zen8QuantPreset`].
///
/// Recognizes both GGUF naming (`blk.N.ffn_*_exps`, `blk.N.attn_*`, `blk.N.ssm_*`,
/// `blk.N.ffn_*_shexp`, `blk.N.ffn_gate_inp`, `token_embd`, `output`, `ple.*`) and HuggingFace
/// safetensors naming (`model.language_model.layers.N.mlp.switch_mlp.*`, `mlp.experts.*`,
/// `self_attn.*`, `linear_attn.*`, `shared_expert.*`, `embed_tokens`, `lm_head`, `ple.*`).
pub fn classify_zen8_tensor(name: &str, preset: Zen8QuantPreset) -> TensorQuantAssignment {
    // 0. Vision tower & multimodal projector tensors -> ALWAYS preserved unquantized in BF16.
    if crate::vision_policy::is_vision_tensor(name) {
        return TensorQuantAssignment {
            role: TensorQuantRole::VisionTower,
            format: Zen8TensorFormat::Bf16,
            placement: TensorPlacement::GpuResident,
        };
    }

    let lower = name.to_ascii_lowercase();

    // 1. Per-Layer Embeddings (PLE) & .plebank -> strictly external SSD-mmap (0.0 GiB GPU VRAM).
    if lower.starts_with("ple.")
        || lower.contains(".ple.")
        || lower.contains("per_layer_embed")
        || lower.contains("ngram_embedding")
        || lower.contains("ple_embedding")
    {
        return TensorQuantAssignment {
            role: TensorQuantRole::PerLayerEmbedding,
            format: Zen8TensorFormat::ExternalPleQ4_0,
            placement: TensorPlacement::ExternalSsdMmap,
        };
    }

    // 2. Token embeddings -> Host-RAM / SSD-mmap (0.0 GiB GPU VRAM).
    if lower == "token_embd.weight"
        || lower == "token_embd"
        || lower.ends_with(".token_embd.weight")
        || lower.contains("embed_tokens")
    {
        return TensorQuantAssignment {
            role: TensorQuantRole::TokenEmbedding,
            format: preset.token_embedding_format(),
            placement: TensorPlacement::HostRamMmap,
        };
    }

    // 3. 1-D Norms, biases, conv1d, SSM scalars, hyper-connection alphas -> F32 GPU resident.
    if lower.contains("norm")
        || lower.ends_with(".bias")
        || lower.contains("conv1d")
        || lower.ends_with(".ssm_a")
        || lower.ends_with(".ssm_d")
        || lower.ends_with(".ssm_dt.bias")
        || lower.ends_with(".a_log")
        || lower.ends_with(".dt_bias")
        || lower.contains("hc_alpha")
    {
        return TensorQuantAssignment {
            role: TensorQuantRole::NormOrBias,
            format: Zen8TensorFormat::F32,
            placement: TensorPlacement::GpuResident,
        };
    }

    // 4. Routed MoE experts -> True 1.58-bit 5-trits/byte ternary + GPU Hot-LRU / SSD streaming.
    if lower.contains("_exps.")
        || lower.ends_with("_exps")
        || lower.contains("switch_mlp.")
        || lower.starts_with("experts.")
        || lower.contains(".experts.")
    {
        return TensorQuantAssignment {
            role: TensorQuantRole::RoutedExpert,
            format: preset.routed_expert_format(),
            placement: TensorPlacement::GpuHotLruSsdStream,
        };
    }

    // 5. LM Head (`output.weight` / `lm_head.weight`) -> Q4_0 / Q4_K GPU resident.
    if lower == "output.weight"
        || lower == "output"
        || lower.ends_with(".lm_head.weight")
        || lower == "lm_head.weight"
        || lower == "lm_head"
    {
        return TensorQuantAssignment {
            role: TensorQuantRole::LmHead,
            format: preset.dense_spine_format(),
            placement: TensorPlacement::GpuResident,
        };
    }

    // 6. Shared expert (`ffn_*_shexp` / `shared_expert`) -> Q4_0 / Q4_K GPU resident.
    if lower.contains("_shexp") || lower.contains("shared_expert") {
        return TensorQuantAssignment {
            role: TensorQuantRole::DenseSharedExpert,
            format: preset.dense_spine_format(),
            placement: TensorPlacement::GpuResident,
        };
    }

    // 7. MoE router gate (`ffn_gate_inp` / `mlp.gate.weight`) -> Q4_0 / Q4_K GPU resident.
    if lower.contains("ffn_gate_inp")
        || lower.ends_with(".mlp.gate.weight")
        || lower.ends_with(".mlp.router.weight")
    {
        return TensorQuantAssignment {
            role: TensorQuantRole::DenseRouter,
            format: preset.dense_spine_format(),
            placement: TensorPlacement::GpuResident,
        };
    }

    // 8. GDN / linear attention (`ssm_*` / `linear_attn.*`) -> Q4_0 / Q4_K GPU resident.
    if lower.contains(".ssm_")
        || lower.starts_with("ssm_")
        || lower.contains("linear_attn.")
        || lower.contains("attn_qkv")
        || lower.contains("attn_gate")
    {
        return TensorQuantAssignment {
            role: TensorQuantRole::DenseLinearAttn,
            format: preset.dense_spine_format(),
            placement: TensorPlacement::GpuResident,
        };
    }

    // 9. Full attention & dense projections (`attn_*`, `self_attn.*`, hyper-connection dense) -> Q4_0 / Q4_K GPU resident.
    TensorQuantAssignment {
        role: TensorQuantRole::DenseAttention,
        format: preset.dense_spine_format(),
        placement: TensorPlacement::GpuResident,
    }
}

/// Exact Zen 7 / Zen 8 (`qwen4_moe` 35B-A3B) architecture dimensions for deterministic byte budgeting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Zen8ModelDims {
    pub hidden_size: u64,
    pub num_hidden_layers: u64,
    pub num_full_attention_layers: u64,
    pub num_linear_attention_layers: u64,
    pub num_attention_heads: u64,
    pub num_key_value_heads: u64,
    pub head_dim: u64,
    pub gated_q_proj: bool,
    pub linear_num_key_heads: u64,
    pub linear_key_head_dim: u64,
    pub linear_num_value_heads: u64,
    pub linear_value_head_dim: u64,
    pub num_experts: u64,
    pub num_experts_per_tok: u64,
    pub moe_intermediate_size: u64,
    pub shared_expert_intermediate_size: u64,
    pub vocab_size: u64,
}

impl Zen8ModelDims {
    /// Canonical Zen 7 / Zen 8 `35B-A3B` dimensions from `config.json` with configurable expert count
    /// (`256` baseline or `512` after `hanzo-evo grow-experts`).
    pub const fn zen7_35b_a3b(num_experts: u64) -> Self {
        Self {
            hidden_size: 2048,
            num_hidden_layers: 40,
            num_full_attention_layers: 10,
            num_linear_attention_layers: 30,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 256,
            gated_q_proj: true,
            linear_num_key_heads: 16,
            linear_key_head_dim: 128,
            linear_num_value_heads: 32,
            linear_value_head_dim: 128,
            num_experts,
            num_experts_per_tok: 8,
            moe_intermediate_size: 512,
            shared_expert_intermediate_size: 512,
            vocab_size: 248_320,
        }
    }

    /// Total routed MoE expert weights across all layers (`3` projections: gate, up, down).
    pub const fn routed_expert_weights(self) -> u64 {
        self.num_hidden_layers * self.num_experts * 3 * self.hidden_size * self.moe_intermediate_size
    }

    /// Total weights per single routed expert across all `3` matrices (`gate`, `up`, `down`) in one layer.
    pub const fn weights_per_layer_expert(self) -> u64 {
        3 * self.hidden_size * self.moe_intermediate_size
    }

    /// Total dense spine weights (full attn + GDN linear attn + shared experts + routers + `lm_head`).
    pub const fn dense_spine_weights(self) -> u64 {
        let q_mult = if self.gated_q_proj { 2 } else { 1 };
        let q_dim = self.num_attention_heads * self.head_dim;
        let kv_dim = self.num_key_value_heads * self.head_dim;
        let full_attn_per_layer =
            (q_mult * q_dim + 2 * kv_dim + q_dim) * self.hidden_size;

        let lin_k_dim = self.linear_num_key_heads * self.linear_key_head_dim;
        let lin_v_dim = self.linear_num_value_heads * self.linear_value_head_dim;
        // in_proj_qkvz: (k + k + v + v) * H, in_proj_ba: (2 * n_v_heads) * H, out_proj: v * H
        let linear_attn_per_layer =
            (2 * lin_k_dim + 2 * lin_v_dim + 2 * self.linear_num_value_heads + lin_v_dim)
                * self.hidden_size;

        let shared_expert_per_layer =
            3 * self.hidden_size * self.shared_expert_intermediate_size + self.hidden_size;
        let router_per_layer = self.num_experts * self.hidden_size;
        let lm_head = self.vocab_size * self.hidden_size;

        self.num_full_attention_layers * full_attn_per_layer
            + self.num_linear_attention_layers * linear_attn_per_layer
            + self.num_hidden_layers * (shared_expert_per_layer + router_per_layer)
            + lm_head
    }

    /// Total `token_embd` weights (`vocab_size * hidden_size`).
    pub const fn token_embedding_weights(self) -> u64 {
        self.vocab_size * self.hidden_size
    }

    /// Approximate 1-D norm / conv1d / SSM scalar parameter count across all 40 layers (~2M params).
    pub const fn norm_and_1d_weights(self) -> u64 {
        // ~12 norms/biases of width hidden_size per layer + conv1d kernels + output_norm
        self.num_hidden_layers * (12 * self.hidden_size + 4 * 8192) + self.hidden_size
    }
}

/// Deterministic disk and GPU VRAM budget estimate for a Zen 8 preset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Zen8BudgetEstimate {
    pub preset: Zen8QuantPreset,
    pub num_experts: u64,
    pub routed_expert_format: Zen8TensorFormat,
    pub dense_spine_format: Zen8TensorFormat,

    // --- Disk footprint (bytes) ---
    pub routed_experts_disk_bytes: u64,
    pub routed_experts_ptq1_0_baseline_bytes: u64,
    pub routed_experts_disk_savings_vs_ptq1_0_bytes: u64,
    pub dense_spine_disk_bytes: u64,
    pub dense_spine_q8_0_baseline_bytes: u64,
    pub dense_spine_savings_vs_q8_0_bytes: u64,
    pub token_embd_disk_bytes: u64,
    pub norms_disk_bytes: u64,
    /// Total main GGUF disk footprint (excluding external SSD-`mmap` PLE `.plebank`).
    pub total_main_disk_bytes: u64,

    // --- GPU VRAM footprint (bytes) ---
    pub dense_spine_vram_bytes: u64,
    pub norms_vram_bytes: u64,
    pub token_embd_vram_bytes: u64,
    pub ple_vram_bytes: u64,
    pub kv_and_runtime_vram_bytes: u64,
    pub hot_expert_lru_vram_bytes: u64,
    pub hot_expert_resident_fraction: f64,
    pub hot_experts_resident_per_layer: u64,
    pub peak_gpu_vram_bytes: u64,
    pub gpu_vram_ceiling_bytes: u64,
    pub fits_vram_budget: bool,
}

impl Zen8BudgetEstimate {
    /// Format a compact human-readable report suitable for CLI output.
    pub fn format_summary(&self) -> String {
        let gib = |b: u64| b as f64 / GIB as f64;
        format!(
            "Preset `{}` ({} experts, {} routed / {} dense spine):\n\
             - Routed MoE disk:  {:.3} GiB (vs {:.3} GiB PTQ1_0 -> saves {:.3} GiB / {:.2}%)\n\
             - Dense spine VRAM: {:.3} GiB (vs {:.3} GiB Q8_0   -> saves {:.3} GiB)\n\
             - token_embd VRAM:  {:.3} GiB (Host-RAM/SSD-mmap, {:.3} GiB on disk)\n\
             - PLE VRAM:         {:.3} GiB (External SSD-mmap .plebank)\n\
             - Hot-Expert LRU:   {:.3} GiB ({:.1}% resident, ~{}/{} experts/layer)\n\
             - KV + Runtime:     {:.3} GiB\n\
             - Total Main Disk:  {:.3} GiB\n\
             - Peak GPU VRAM:    {:.3} GiB / {:.3} GiB ceiling [{}]",
            self.preset,
            self.num_experts,
            self.routed_expert_format.as_str(),
            self.dense_spine_format.as_str(),
            gib(self.routed_experts_disk_bytes),
            gib(self.routed_experts_ptq1_0_baseline_bytes),
            gib(self.routed_experts_disk_savings_vs_ptq1_0_bytes),
            if self.routed_experts_ptq1_0_baseline_bytes > 0 {
                (self.routed_experts_disk_savings_vs_ptq1_0_bytes as f64
                    / self.routed_experts_ptq1_0_baseline_bytes as f64)
                    * 100.0
            } else {
                0.0
            },
            gib(self.dense_spine_vram_bytes),
            gib(self.dense_spine_q8_0_baseline_bytes),
            gib(self.dense_spine_savings_vs_q8_0_bytes),
            gib(self.token_embd_vram_bytes),
            gib(self.token_embd_disk_bytes),
            gib(self.ple_vram_bytes),
            gib(self.hot_expert_lru_vram_bytes),
            self.hot_expert_resident_fraction * 100.0,
            self.hot_experts_resident_per_layer,
            self.num_experts,
            gib(self.kv_and_runtime_vram_bytes),
            gib(self.total_main_disk_bytes),
            gib(self.peak_gpu_vram_bytes),
            gib(self.gpu_vram_ceiling_bytes),
            if self.fits_vram_budget { "PASS" } else { "EXCEEDS" },
        )
    }
}

/// Compute the deterministic disk and GPU VRAM budget for a [`Zen8QuantPreset`] and expert count
/// (`256` standard or `512` expanded via `hanzo-evo grow-experts`).
pub fn estimate_zen8_budget(preset: Zen8QuantPreset, num_experts: u64) -> Zen8BudgetEstimate {
    estimate_zen8_budget_for_dims(preset, Zen8ModelDims::zen7_35b_a3b(num_experts))
}

/// Compute the deterministic disk and GPU VRAM budget for arbitrary [`Zen8ModelDims`].
pub fn estimate_zen8_budget_for_dims(
    preset: Zen8QuantPreset,
    dims: Zen8ModelDims,
) -> Zen8BudgetEstimate {
    let expert_fmt = preset.routed_expert_format();
    let dense_fmt = preset.dense_spine_format();
    let embd_fmt = preset.token_embedding_format();

    let routed_w = dims.routed_expert_weights();
    let routed_disk = expert_fmt.bytes_for_weights(routed_w);
    let routed_ptq1_0 = Zen8TensorFormat::Ptq1_0.bytes_for_weights(routed_w);
    let routed_savings = routed_ptq1_0.saturating_sub(routed_disk);

    let dense_w = dims.dense_spine_weights();
    let dense_bytes = dense_fmt.bytes_for_weights(dense_w);
    let dense_q8_0 = Zen8TensorFormat::Q8_0.bytes_for_weights(dense_w);
    let dense_savings = dense_q8_0.saturating_sub(dense_bytes);

    let token_embd_disk = embd_fmt.bytes_for_weights(dims.token_embedding_weights());
    let norms_bytes = Zen8TensorFormat::F32.bytes_for_weights(dims.norm_and_1d_weights());
    let total_main_disk = routed_disk + dense_bytes + token_embd_disk + norms_bytes;

    let kv_runtime = preset.kv_and_runtime_vram_bytes();
    let ceiling = preset.vram_ceiling_bytes();
    let fixed_vram = dense_bytes + norms_bytes + kv_runtime;
    let max_expert_vram = ceiling
        .saturating_sub(fixed_vram)
        .saturating_sub(preset.allocator_headroom_bytes());
    let hot_expert_lru = max_expert_vram.min(routed_disk);

    let resident_fraction = if routed_disk > 0 {
        (hot_expert_lru as f64 / routed_disk as f64).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let bytes_per_layer_expert = expert_fmt.bytes_for_weights(dims.weights_per_layer_expert());
    let per_layer_cache_budget = hot_expert_lru / dims.num_hidden_layers.max(1);
    let hot_experts_per_layer = if bytes_per_layer_expert > 0 {
        (per_layer_cache_budget / bytes_per_layer_expert).min(dims.num_experts)
    } else {
        dims.num_experts
    };

    let peak_vram = fixed_vram + hot_expert_lru;

    Zen8BudgetEstimate {
        preset,
        num_experts: dims.num_experts,
        routed_expert_format: expert_fmt,
        dense_spine_format: dense_fmt,
        routed_experts_disk_bytes: routed_disk,
        routed_experts_ptq1_0_baseline_bytes: routed_ptq1_0,
        routed_experts_disk_savings_vs_ptq1_0_bytes: routed_savings,
        dense_spine_disk_bytes: dense_bytes,
        dense_spine_q8_0_baseline_bytes: dense_q8_0,
        dense_spine_savings_vs_q8_0_bytes: dense_savings,
        token_embd_disk_bytes: token_embd_disk,
        norms_disk_bytes: norms_bytes,
        total_main_disk_bytes: total_main_disk,
        dense_spine_vram_bytes: dense_bytes,
        norms_vram_bytes: norms_bytes,
        token_embd_vram_bytes: 0,
        ple_vram_bytes: 0,
        kv_and_runtime_vram_bytes: kv_runtime,
        hot_expert_lru_vram_bytes: hot_expert_lru,
        hot_expert_resident_fraction: resident_fraction,
        hot_experts_resident_per_layer: hot_experts_per_layer,
        peak_gpu_vram_bytes: peak_vram,
        gpu_vram_ceiling_bytes: ceiling,
        fits_vram_budget: peak_vram <= ceiling,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_parse_and_display_roundtrip() {
        for (raw, expected) in [
            ("zen8-4gb", Zen8QuantPreset::Zen8_4Gb),
            ("ZEN8-4GB", Zen8QuantPreset::Zen8_4Gb),
            ("zen8_4gb", Zen8QuantPreset::Zen8_4Gb),
            ("zen8-8gb", Zen8QuantPreset::Zen8_8Gb),
            ("ZEN8-8GB", Zen8QuantPreset::Zen8_8Gb),
            ("zen8_8gb", Zen8QuantPreset::Zen8_8Gb),
        ] {
            let parsed: Zen8QuantPreset = raw.parse().unwrap();
            assert_eq!(parsed, expected);
            assert_eq!(
                parsed.to_string().parse::<Zen8QuantPreset>().unwrap(),
                expected
            );
        }
        assert!("zen8-16gb".parse::<Zen8QuantPreset>().is_err());
    }

    #[test]
    fn classify_every_zen7_zen8_tensor_pattern() {
        for preset in [Zen8QuantPreset::Zen8_4Gb, Zen8QuantPreset::Zen8_8Gb] {
            let expected_dense = preset.dense_spine_format();
            let expected_expert = preset.routed_expert_format();
            assert!(expected_expert.is_true_ternary());

            // Routed MoE experts (GGUF + HF safetensors + bare relative prefix).
            for name in [
                "blk.0.ffn_gate_exps.weight",
                "blk.16.ffn_up_exps.weight",
                "blk.39.ffn_down_exps.weight",
                "model.language_model.layers.24.mlp.switch_mlp.gate_proj.weight",
                "model.layers.35.mlp.experts.12.down_proj.weight",
                "experts.0.gate_proj.weight",
            ] {
                let a = classify_zen8_tensor(name, preset);
                assert_eq!(a.role, TensorQuantRole::RoutedExpert, "name={name}");
                assert_eq!(a.format, expected_expert, "name={name}");
                assert_eq!(a.placement, TensorPlacement::GpuHotLruSsdStream, "name={name}");
            }

            // Full Attention projections.
            for name in [
                "blk.3.attn_q.weight",
                "blk.3.attn_k.weight",
                "blk.3.attn_v.weight",
                "blk.3.attn_output.weight",
                "model.language_model.layers.3.self_attn.q_proj.weight",
            ] {
                let a = classify_zen8_tensor(name, preset);
                assert_eq!(a.role, TensorQuantRole::DenseAttention, "name={name}");
                assert_eq!(a.format, expected_dense, "name={name}");
                assert_eq!(a.placement, TensorPlacement::GpuResident, "name={name}");
            }

            // GDN linear attention projections.
            for name in [
                "blk.0.ssm_in.weight",
                "blk.0.ssm_out.weight",
                "blk.0.attn_qkv.weight",
                "blk.0.attn_gate.weight",
                "model.language_model.layers.0.linear_attn.in_proj_qkvz.weight",
                "model.language_model.layers.0.linear_attn.out_proj.weight",
            ] {
                let a = classify_zen8_tensor(name, preset);
                assert_eq!(a.role, TensorQuantRole::DenseLinearAttn, "name={name}");
                assert_eq!(a.format, expected_dense, "name={name}");
                assert_eq!(a.placement, TensorPlacement::GpuResident, "name={name}");
            }

            // Shared experts + MoE routers + LM Head.
            for (name, role) in [
                ("blk.12.ffn_gate_shexp.weight", TensorQuantRole::DenseSharedExpert),
                ("blk.12.ffn_up_shexp.weight", TensorQuantRole::DenseSharedExpert),
                ("blk.12.ffn_down_shexp.weight", TensorQuantRole::DenseSharedExpert),
                ("model.layers.12.mlp.shared_expert.gate_proj.weight", TensorQuantRole::DenseSharedExpert),
                ("blk.12.ffn_gate_inp.weight", TensorQuantRole::DenseRouter),
                ("model.layers.12.mlp.gate.weight", TensorQuantRole::DenseRouter),
                ("output.weight", TensorQuantRole::LmHead),
                ("lm_head.weight", TensorQuantRole::LmHead),
            ] {
                let a = classify_zen8_tensor(name, preset);
                assert_eq!(a.role, role, "name={name}");
                assert_eq!(a.format, expected_dense, "name={name}");
                assert_eq!(a.placement, TensorPlacement::GpuResident, "name={name}");
            }

            // token_embd -> Host-RAM / SSD-mmap (0.0 GiB GPU VRAM).
            for name in [
                "token_embd.weight",
                "model.embed_tokens.weight",
                "model.language_model.embed_tokens.weight",
            ] {
                let a = classify_zen8_tensor(name, preset);
                assert_eq!(a.role, TensorQuantRole::TokenEmbedding, "name={name}");
                assert_eq!(a.placement, TensorPlacement::HostRamMmap, "name={name}");
                assert!(a.placement.is_zero_vram(), "name={name}");
            }

            // PLE -> External SSD-mmap (0.0 GiB GPU VRAM).
            for name in [
                "ple.table.weight",
                "ple.value_proj.weight",
                "model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_0.weight",
                "model.language_model.layers.2.ple.key_proj.weight",
            ] {
                let a = classify_zen8_tensor(name, preset);
                assert_eq!(a.role, TensorQuantRole::PerLayerEmbedding, "name={name}");
                assert_eq!(a.format, Zen8TensorFormat::ExternalPleQ4_0, "name={name}");
                assert_eq!(a.placement, TensorPlacement::ExternalSsdMmap, "name={name}");
                assert!(a.placement.is_zero_vram(), "name={name}");
            }

            // Norms / 1-D scalars -> F32 GPU resident.
            for name in [
                "blk.0.attn_norm.weight",
                "blk.0.ffn_norm.weight",
                "blk.0.ssm_conv1d.weight",
                "blk.0.ssm_a",
                "output_norm.weight",
            ] {
                let a = classify_zen8_tensor(name, preset);
                assert_eq!(a.role, TensorQuantRole::NormOrBias, "name={name}");
                assert_eq!(a.format, Zen8TensorFormat::F32, "name={name}");
                assert_eq!(a.placement, TensorPlacement::GpuResident, "name={name}");
            }

            // Vision tower & multimodal projector tensors -> preserved unquantized BF16.
            for name in [
                "model.visual.patch_embed.proj.weight",
                "model.visual.pos_embed.weight",
                "model.visual.blocks.0.attn.qkv.weight",
                "model.visual.merger.linear_fc1.weight",
                "vision_tower.blocks.2.mlp.linear_fc1.weight",
                "vision_model.embeddings.patch_embedding.weight",
                "multi_modal_projector.linear_1.weight",
                "mm_projector.0.weight",
            ] {
                let a = classify_zen8_tensor(name, preset);
                assert_eq!(a.role, TensorQuantRole::VisionTower, "name={name}");
                assert_eq!(a.format, Zen8TensorFormat::Bf16, "name={name}");
                assert_eq!(a.placement, TensorPlacement::GpuResident, "name={name}");
            }
        }
    }

    #[test]
    fn budget_estimator_fits_4gb_and_8gb_at_256_and_512_experts() {
        for num_experts in [256u64, 512u64] {
            let b4 = estimate_zen8_budget(Zen8QuantPreset::Zen8_4Gb, num_experts);
            assert!(b4.fits_vram_budget, "zen8-4gb ({num_experts}e) must fit");
            assert!(
                b4.peak_gpu_vram_bytes <= ZEN8_4GB_VRAM_CEILING_BYTES,
                "zen8-4gb ({num_experts}e) peak VRAM {} > 3.50 GiB ceiling",
                b4.peak_gpu_vram_bytes
            );
            assert_eq!(b4.token_embd_vram_bytes, 0);
            assert_eq!(b4.ple_vram_bytes, 0);
            assert!(b4.routed_experts_disk_savings_vs_ptq1_0_bytes > 0);
            assert!(b4.dense_spine_savings_vs_q8_0_bytes > 800 * MIB);
            assert!(b4.dense_spine_vram_bytes < 1_200 * MIB);
            assert!(b4.hot_expert_lru_vram_bytes >= 1_900 * MIB);

            let b8 = estimate_zen8_budget(Zen8QuantPreset::Zen8_8Gb, num_experts);
            assert!(b8.fits_vram_budget, "zen8-8gb ({num_experts}e) must fit");
            assert!(
                b8.peak_gpu_vram_bytes <= ZEN8_8GB_VRAM_CEILING_BYTES,
                "zen8-8gb ({num_experts}e) peak VRAM {} > 7.25 GiB ceiling",
                b8.peak_gpu_vram_bytes
            );
            assert_eq!(b8.token_embd_vram_bytes, 0);
            assert_eq!(b8.ple_vram_bytes, 0);
            assert!(b8.hot_expert_lru_vram_bytes >= 5_400 * MIB);
            if num_experts == 256 {
                assert!(
                    b8.hot_expert_resident_fraction > 0.85,
                    "zen8-8gb 256e should cache >85% experts in VRAM, got {:.3}",
                    b8.hot_expert_resident_fraction
                );
            }
            // Verify summary renders cleanly without panicking.
            let s4 = b4.format_summary();
            let s8 = b8.format_summary();
            assert!(s4.contains("PASS"));
            assert!(s8.contains("PASS"));
            println!("\n{s4}\n\n{s8}");
        }

        // Zero-expert degenerate dims must never divide by zero or print NaN%.
        let zero_est = estimate_zen8_budget(Zen8QuantPreset::Zen8_4Gb, 0);
        let zero_summary = zero_est.format_summary();
        assert!(!zero_summary.contains("NaN"));
        assert!(zero_summary.contains("0.00%"));
    }
}
