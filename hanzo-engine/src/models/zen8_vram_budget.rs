#![deny(warnings)]

//! Deterministic `< 8 GiB` and `< 4 GiB` discrete-GPU VRAM budget planner and runtime
//! placement controller for Zen 7 / Zen 8 (`35B-A3B` and grown `256 -> 320 -> 512` expert)
//! inference.
//!
//! Design contract:
//! - **Layer-2 PLE + `.plebank` = `0 B` GPU VRAM ALWAYS**: the arbitrarily large n-gram table
//!   (`16 GiB`, `64 GiB`, ...) remains 100% NVMe SSD `mmap`-backed on the host (`Device::Cpu`);
//!   only the tiny `~12 MiB` Layer-2 bridge projections live on GPU.
//! - **Host-resident `token_embd.weight` on `<= 8.5 GiB` discrete GPUs**: keeps the
//!   `[248320, 2048]` embedding table on host RAM / SSD-`mmap` (saving `0.50–0.95 GiB` VRAM at
//!   `< 0.05 ms/tok` PCIe copy for the gathered `[B, S, H]` activation slice).
//! - **Exact hot-expert GPU residency + bounded cold-expert streaming**: computes exact fixed
//!   GPU bytes (`dense_spine + lm_head + Q4 KV/GDN + runtime scratch`) and caps the GPU hot
//!   routed-expert cache strictly inside `vram_cap - fixed_gpu_bytes`, streaming cold experts
//!   on demand via `hanzo_ml::quantized::expert_stream` regardless of expert growth (`256 -> 512`).
//! - **Zero regression on `>= 12 GiB` GPUs**: `12 / 16 / 24 / 128 GiB` discrete GPUs resolve to
//!   [`GpuVramTier::FullVram`] (`embed_on_host = false`, no forced cold-expert offload).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

pub const KIB: u64 = 1024;
pub const MIB: u64 = 1024 * KIB;
pub const GIB: u64 = 1024 * MIB;

/// Upper discrete-VRAM detection threshold for the `4gb` (`gpu4g`) preset (`4.5 GiB`).
pub const GPU4G_MAX_DETECTED_VRAM_BYTES: u64 = 4 * GIB + 512 * MIB;

/// Upper discrete-VRAM detection threshold for the `8gb` (`gpu8g`) preset (`8.5 GiB`).
pub const GPU8G_MAX_DETECTED_VRAM_BYTES: u64 = 8 * GIB + 512 * MIB;

/// Strict peak GPU VRAM cap for `4gb` (`gpu4g`) cards: `3.50 GiB` (`3,584 MiB`), leaving
/// `>= 512 MiB` OS/driver headroom on a 4 GiB card.
pub const GPU4G_VRAM_CAP_BYTES: u64 = 3 * GIB + 512 * MIB;

/// Strict peak GPU VRAM cap for `8gb` (`gpu8g`) cards: `7.25 GiB` (`7,424 MiB`), leaving
/// `>= 768 MiB` (`>= 750 MiB`) OS/driver headroom on an 8 GiB card.
pub const GPU8G_VRAM_CAP_BYTES: u64 = 7 * GIB + 256 * MIB;

/// Minimum OS/driver headroom preserved on 4 GiB discrete cards (`512 MiB`).
pub const GPU4G_MIN_DRIVER_HEADROOM_BYTES: u64 = 512 * MIB;

/// Minimum OS/driver headroom preserved on 8 GiB discrete cards (`768 MiB`).
pub const GPU8G_MIN_DRIVER_HEADROOM_BYTES: u64 = 768 * MIB;

/// Layer-2 PLE non-table bridge projections (`ple_key`, `ple_value`, `ple_conv`, norms): `12 MiB`.
/// The `per_layer_token_embd.weight` + `.plebank` table itself ALWAYS stays `0 B` GPU VRAM.
pub const ZEN7_PLE_BRIDGE_BYTES: u64 = 12 * MIB;

/// Runtime flag: keep `token_embd.weight` on `Device::Cpu` (host RAM / SSD-mmap) and transfer
/// only the gathered `[B, S, H]` token embeddings to the compute GPU.
static HOST_EMBED_TOKENS: AtomicBool = AtomicBool::new(false);

/// Runtime explicit GPU VRAM budget cap in bytes (`0` = unset / unconstrained).
static VRAM_BUDGET_BYTES: AtomicU64 = AtomicU64::new(0);

/// Enable or disable host-RAM placement of `token_embd.weight`.
pub fn set_host_embed_tokens(enabled: bool) {
    HOST_EMBED_TOKENS.store(enabled, Ordering::Relaxed);
}

/// Returns `true` when `token_embd.weight` should remain on `Device::Cpu` instead of GPU VRAM.
pub fn host_embed_tokens_enabled() -> bool {
    HOST_EMBED_TOKENS.load(Ordering::Relaxed)
}

/// Set an explicit GPU VRAM budget cap in bytes (`None` or `Some(0)` clears it).
pub fn set_vram_budget_bytes(bytes: Option<u64>) {
    VRAM_BUDGET_BYTES.store(bytes.unwrap_or(0), Ordering::Relaxed);
}

/// Return the active explicit GPU VRAM budget cap in bytes, if configured.
pub fn vram_budget_bytes() -> Option<u64> {
    let b = VRAM_BUDGET_BYTES.load(Ordering::Relaxed);
    (b > 0).then_some(b)
}

/// Quantization format and exact block-level byte storage cost.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeightPrecision {
    /// 1.58-bit `5 trits/byte` (`1.60 bpw`, `26 B / 128 elems`: 2 B F16 scale + 24 B packed).
    Q1_58,
    /// `PTQ1_0` packed base-3 ternary (`1.75 bpw`, `28 B / 128 elems`).
    Ptq1_0,
    /// `PQ2_0` 2.125 bpw packed 2-bit/ternary (`34 B / 128 elems`).
    Pq2_0,
    /// `Q4_0` 4-bit block quantization (`4.5 bpw`, `18 B / 32 elems`).
    Q4_0,
    /// Blackwell `NVFP4` (`4.5 bpw`, `9 B / 16 elems`: 8 B E2M1 + 1 B E4M3 scale).
    Nvfp4,
    /// `Q6_K` 6-bit super-block quantization (`6.5625 bpw`, `210 B / 256 elems`).
    Q6K,
    /// `Q8_0` 8-bit block quantization (`8.5 bpw`, `34 B / 32 elems`).
    Q8_0,
    /// Unquantized 16-bit BF16 / F16 (`16.0 bpw`, `2 B / elem`).
    Bf16,
}

impl WeightPrecision {
    /// Exact `(block_elems, block_bytes)` storage ratio for this format.
    pub const fn block_layout(self) -> (u64, u64) {
        match self {
            Self::Q1_58 => (128, 26),
            Self::Ptq1_0 => (128, 28),
            Self::Pq2_0 => (128, 34),
            Self::Q4_0 => (32, 18),
            Self::Nvfp4 => (16, 9),
            Self::Q6K => (256, 210),
            Self::Q8_0 => (32, 34),
            Self::Bf16 => (1, 2),
        }
    }

    /// Exact byte size for `elems` parameters, rounded up to whole quantization blocks.
    pub const fn bytes_for_elems(self, elems: u64) -> u64 {
        let (blk_elems, blk_bytes) = self.block_layout();
        elems.div_ceil(blk_elems).saturating_mul(blk_bytes)
    }

    pub const fn bits_per_weight(self) -> f64 {
        let (blk_elems, blk_bytes) = self.block_layout();
        (blk_bytes as f64 * 8.0) / (blk_elems as f64)
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Q1_58 => "Q1_58",
            Self::Ptq1_0 => "PTQ1_0",
            Self::Pq2_0 => "PQ2_0",
            Self::Q4_0 => "Q4_0",
            Self::Nvfp4 => "NVFP4",
            Self::Q6K => "Q6_K",
            Self::Q8_0 => "Q8_0",
            Self::Bf16 => "BF16",
        }
    }
}

/// Discrete-GPU VRAM residency tier for Zen 7 / Zen 8 serving.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum GpuVramTier {
    /// 4 GiB discrete GPU (`VRAM <= 4.5 GiB`): strict `<= 3.50 GiB` GPU VRAM cap.
    Gpu4g,
    /// 8 GiB discrete GPU (`4.5 GiB < VRAM <= 8.5 GiB`): strict `<= 7.25 GiB` GPU VRAM cap.
    Gpu8g,
    /// `>= 12 GiB` GPU (`VRAM > 8.5 GiB`): full-VRAM fast path with zero forced offload.
    FullVram,
}

impl GpuVramTier {
    /// Classify a discrete GPU by total physical VRAM in bytes.
    pub const fn from_discrete_vram_bytes(total_vram_bytes: u64) -> Self {
        if total_vram_bytes == 0 || total_vram_bytes > GPU8G_MAX_DETECTED_VRAM_BYTES {
            Self::FullVram
        } else if total_vram_bytes <= GPU4G_MAX_DETECTED_VRAM_BYTES {
            Self::Gpu4g
        } else {
            Self::Gpu8g
        }
    }

    /// Classify an explicit `--vram-budget-gb` cap in bytes into a serving tier.
    pub const fn from_vram_budget_bytes(budget_bytes: u64) -> Self {
        if budget_bytes == 0 || budget_bytes > GPU8G_MAX_DETECTED_VRAM_BYTES {
            Self::FullVram
        } else if budget_bytes <= GPU4G_MAX_DETECTED_VRAM_BYTES {
            Self::Gpu4g
        } else {
            Self::Gpu8g
        }
    }

    pub const fn is_low_vram(self) -> bool {
        matches!(self, Self::Gpu4g | Self::Gpu8g)
    }

    pub const fn slug(self) -> &'static str {
        match self {
            Self::Gpu4g => "gpu4g",
            Self::Gpu8g => "gpu8g",
            Self::FullVram => "full-vram",
        }
    }

    /// Default hard peak GPU VRAM cap for this tier (`None` for [`Self::FullVram`]).
    pub const fn default_vram_cap_bytes(self) -> Option<u64> {
        match self {
            Self::Gpu4g => Some(GPU4G_VRAM_CAP_BYTES),
            Self::Gpu8g => Some(GPU8G_VRAM_CAP_BYTES),
            Self::FullVram => None,
        }
    }

    /// Default nominal card VRAM assumed when applying a CLI preset without hardware probing.
    pub const fn nominal_card_vram_bytes(self) -> u64 {
        match self {
            Self::Gpu4g => 4 * GIB,
            Self::Gpu8g => 8 * GIB,
            Self::FullVram => 24 * GIB,
        }
    }

    pub const fn min_driver_headroom_bytes(self) -> u64 {
        match self {
            Self::Gpu4g => GPU4G_MIN_DRIVER_HEADROOM_BYTES,
            Self::Gpu8g => GPU8G_MIN_DRIVER_HEADROOM_BYTES,
            Self::FullVram => 1024 * MIB,
        }
    }

    pub const fn recommended_max_seqs(self) -> usize {
        match self {
            Self::Gpu4g => 1,
            Self::Gpu8g => 2,
            Self::FullVram => 8,
        }
    }

    pub const fn recommended_pa_context_len(self) -> usize {
        match self {
            Self::Gpu4g => 8_192,
            Self::Gpu8g => 16_384,
            Self::FullVram => 65_536,
        }
    }

    pub const fn recommended_pa_memory_mb(self) -> usize {
        match self {
            Self::Gpu4g => 128,
            Self::Gpu8g => 320,
            Self::FullVram => 2048,
        }
    }

    /// Conservative CUDA/ROCm/Metal/Vulkan scratch + activation workspace reserve.
    pub const fn runtime_scratch_bytes(self) -> u64 {
        match self {
            Self::Gpu4g => 192 * MIB,
            Self::Gpu8g => 320 * MIB,
            Self::FullVram => 512 * MIB,
        }
    }
}

/// Exact Zen 7 / Zen 8 model geometry & per-component quantization recipe.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Zen8ArchSpec {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub full_attn_layers: usize,
    pub gdn_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub indexer_n_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_kv_heads: usize,
    pub linear_num_key_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_num_value_heads: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub embed_quant: WeightPrecision,
    pub lm_head_quant: WeightPrecision,
    pub dense_quant: WeightPrecision,
    pub expert_quant: WeightPrecision,
    /// Size of the host/NVMe SSD-mmapped PLE table + `.plebank` overlay (`0 B` GPU VRAM).
    pub ple_ssd_bytes: u64,
    /// Optional Zen 8 Koku (HIP-1657) shared global KV donor layer index.
    /// `None` accounts for all `full_attn_layers` independent global KV banks (zero regression).
    #[serde(default)]
    pub shared_global_kv_donor: Option<usize>,
    /// Bounded BF16 local rotating scratchpad window per Koku consumer layer (default `256`).
    #[serde(default)]
    pub shared_global_kv_local_window: usize,
}

impl Zen8ArchSpec {
    /// Canonical Zen 7 / Zen 8 `35B-A3B` (`256` experts, `PTQ1_0` 1.75 bpw routed experts,
    /// `Q8_0` dense spine / `token_embd` / `lm_head`).
    pub const fn zen8_256_ptq1(ple_ssd_bytes: u64) -> Self {
        Self {
            vocab_size: 248_320,
            hidden_size: 2_048,
            num_layers: 40,
            full_attn_layers: 10,
            gdn_layers: 30,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 256,
            indexer_n_heads: 4,
            indexer_head_dim: 128,
            indexer_kv_heads: 1,
            linear_num_key_heads: 16,
            linear_key_head_dim: 128,
            linear_num_value_heads: 32,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            num_experts: 256,
            num_experts_per_tok: 8,
            moe_intermediate_size: 512,
            shared_expert_intermediate_size: 512,
            hc_count: 4,
            hc_lowrank: 256,
            embed_quant: WeightPrecision::Q8_0,
            lm_head_quant: WeightPrecision::Q8_0,
            dense_quant: WeightPrecision::Q8_0,
            expert_quant: WeightPrecision::Ptq1_0,
            ple_ssd_bytes,
            shared_global_kv_donor: None,
            shared_global_kv_local_window: crate::models::zen8_shared_kv::DEFAULT_LOCAL_WINDOW,
        }
    }

    /// Enable Zen 8 Koku (HIP-1657) shared global KV accounting on this architecture spec.
    pub const fn with_shared_global_kv(mut self, donor_layer: usize, local_window: usize) -> Self {
        self.shared_global_kv_donor = Some(donor_layer);
        self.shared_global_kv_local_window = local_window;
        self
    }

    /// Effective number of full-context global KV banks (`1` when Koku is enabled, else `full_attn_layers`).
    pub const fn effective_global_kv_layers(&self) -> usize {
        if self.shared_global_kv_donor.is_some() && self.full_attn_layers > 0 {
            1
        } else {
            self.full_attn_layers
        }
    }

    /// Grown Zen 8 with `320` experts (`PTQ1_0` 1.75 bpw) + arbitrary SSD PLE.
    pub const fn zen8_320_ptq1(ple_ssd_bytes: u64) -> Self {
        let mut s = Self::zen8_256_ptq1(ple_ssd_bytes);
        s.num_experts = 320;
        s
    }

    /// Grown Zen 8 with `512` experts (`PTQ1_0` 1.75 bpw) + arbitrary SSD PLE.
    pub const fn zen8_512_ptq1(ple_ssd_bytes: u64) -> Self {
        let mut s = Self::zen8_256_ptq1(ple_ssd_bytes);
        s.num_experts = 512;
        s
    }

    /// Ultra-compact 4 GB GPU Zen 8 recipe (`Q4_0` dense spine `~0.80 GiB`, `Q8_0` or `Q4_0`
    /// `lm_head`, `Q8_0` host `token_embd`, `PTQ1_0` 1.75 bpw routed experts).
    pub const fn zen8_compact_4gb(num_experts: usize, ple_ssd_bytes: u64) -> Self {
        let mut s = Self::zen8_256_ptq1(ple_ssd_bytes);
        s.num_experts = num_experts;
        s.dense_quant = WeightPrecision::Q4_0;
        s.lm_head_quant = WeightPrecision::Q8_0;
        s
    }

    /// Exact byte size of `token_embd.weight` (`[vocab_size, hidden_size]`).
    pub const fn token_embd_bytes(&self) -> u64 {
        let elems = (self.vocab_size as u64).saturating_mul(self.hidden_size as u64);
        self.embed_quant.bytes_for_elems(elems)
    }

    /// Exact byte size of `output.weight` (`lm_head`, `[vocab_size, hidden_size]`).
    pub const fn lm_head_bytes(&self) -> u64 {
        let elems = (self.vocab_size as u64).saturating_mul(self.hidden_size as u64);
        self.lm_head_quant.bytes_for_elems(elems)
    }

    /// Exact byte size of the dense spine (`L0..39` attention + QSA indexers + GDN linear attn +
    /// shared experts + MoE routers + hyper-connection mixers + norms + 12 MiB PLE bridge).
    pub const fn dense_spine_bytes(&self) -> u64 {
        let h = self.hidden_size as u64;

        // 10 full-attention layers: gated Q (2*H_q*D), K (H_kv*D), V (H_kv*D), O (H_q*D),
        // plus QSA indexer (q_proj + k_proj + weights_proj).
        let q_out = 2u64
            .saturating_mul(self.num_attention_heads as u64)
            .saturating_mul(self.head_dim as u64);
        let kv_out = (self.num_key_value_heads as u64).saturating_mul(self.head_dim as u64);
        let o_in = (self.num_attention_heads as u64).saturating_mul(self.head_dim as u64);
        let qsa_q = (self.indexer_n_heads as u64).saturating_mul(self.indexer_head_dim as u64);
        let qsa_k = (self.indexer_kv_heads as u64).saturating_mul(self.indexer_head_dim as u64);
        let qsa_w = self.indexer_n_heads as u64;
        let full_attn_per_layer_elems = q_out
            .saturating_add(kv_out)
            .saturating_add(kv_out)
            .saturating_add(o_in)
            .saturating_add(qsa_q)
            .saturating_add(qsa_k)
            .saturating_add(qsa_w)
            .saturating_mul(h);
        let full_attn_elems =
            (self.full_attn_layers as u64).saturating_mul(full_attn_per_layer_elems);

        // 30 GDN linear-attention layers: in_proj_qkv, in_proj_z, in_proj_a/b, out_proj.
        let k_dim =
            (self.linear_num_key_heads as u64).saturating_mul(self.linear_key_head_dim as u64);
        let v_dim =
            (self.linear_num_value_heads as u64).saturating_mul(self.linear_value_head_dim as u64);
        let qkv_dim = k_dim.saturating_add(k_dim).saturating_add(v_dim);
        let ab_dim = 2u64.saturating_mul(self.linear_num_value_heads as u64);
        let gdn_linear_per_layer_elems = qkv_dim
            .saturating_add(v_dim)
            .saturating_add(ab_dim)
            .saturating_add(v_dim)
            .saturating_mul(h);
        let gdn_linear_elems =
            (self.gdn_layers as u64).saturating_mul(gdn_linear_per_layer_elems);

        // GDN Conv1D + small F32/BF16 state parameters (kept unquantized).
        let gdn_conv_bytes = (self.gdn_layers as u64)
            .saturating_mul(qkv_dim)
            .saturating_mul(self.linear_conv_kernel_dim as u64)
            .saturating_mul(2);

        // Shared experts across all layers: 3 projections (gate, up, down) + shared gate.
        let shared_per_layer = 3u64
            .saturating_mul(self.shared_expert_intermediate_size as u64)
            .saturating_mul(h)
            .saturating_add(h);
        let shared_elems = (self.num_layers as u64).saturating_mul(shared_per_layer);

        // MoE router gates across all layers (`[num_experts, hidden_size]`).
        let router_elems = (self.num_layers as u64)
            .saturating_mul(self.num_experts as u64)
            .saturating_mul(h);

        // Hyper-connection mixers (2 branches per layer + 1 output head mixer = 2*L + 1):
        // 2D projections `input_mix_weight_down` [rank, hc] + `input_mix_weight_up` [hc, rank]
        // (quantized at `dense_quant` in GGUF) plus 1D `hc_norm` [hc] & `block_inject_weight`
        // [hc_count, hc] in F16/BF16.
        let hc = (self.hc_count as u64).saturating_mul(h);
        let r = self.hc_lowrank as u64;
        let num_branches = (self.num_layers as u64).saturating_mul(2);
        let num_mixers = num_branches.saturating_add(1);
        let hc_2d_elems = num_mixers.saturating_mul(2u64.saturating_mul(r).saturating_mul(hc));
        let hc_1d_and_inject_bytes = num_mixers
            .saturating_mul(hc)
            .saturating_add(
                num_branches
                    .saturating_mul(self.hc_count as u64)
                    .saturating_mul(hc),
            )
            .saturating_mul(2);

        // Layer-2 PLE non-table bridge projections (`key_proj` [hc, h] + `value_proj` [h, h]):
        // quantized at `dense_quant` (~11.3 MiB in Q4_0, ~21.3 MiB in Q8_0). The multi-GB
        // `per_layer_token_embd.weight` + `.plebank` table ALWAYS stays 0 B GPU VRAM (SSD mmap).
        let ple_bridge_elems = hc.saturating_mul(h).saturating_add(h.saturating_mul(h));

        let total_quant_dense_elems = full_attn_elems
            .saturating_add(gdn_linear_elems)
            .saturating_add(shared_elems)
            .saturating_add(router_elems)
            .saturating_add(hc_2d_elems)
            .saturating_add(ple_bridge_elems);
        let quant_dense_bytes = self.dense_quant.bytes_for_elems(total_quant_dense_elems);

        quant_dense_bytes
            .saturating_add(gdn_conv_bytes)
            .saturating_add(hc_1d_and_inject_bytes)
    }

    /// Exact byte size of ONE routed expert (all 3 projections: `gate + up + down`) in one layer.
    pub const fn single_expert_bytes(&self) -> u64 {
        let per_proj = (self.moe_intermediate_size as u64).saturating_mul(self.hidden_size as u64);
        3u64.saturating_mul(self.expert_quant.bytes_for_elems(per_proj))
    }

    /// Total number of `(layer, expert)` slots across the entire model.
    pub const fn total_expert_slots(&self) -> usize {
        self.num_layers.saturating_mul(self.num_experts)
    }

    /// Exact total byte size of ALL routed MoE experts across all layers.
    pub const fn routed_experts_total_bytes(&self) -> u64 {
        (self.total_expert_slots() as u64).saturating_mul(self.single_expert_bytes())
    }

    /// Exact GPU bytes for KV cache + GDN recurrent state for `(max_seqs, context_len)`.
    ///
    /// - GDN state (`30` layers, `F32` recurrent + `BF16` conv1d): `61.875 MiB` per active sequence.
    /// - Full-attention KV (`10` layers × `2` K/V × `2` kv_heads × `256` head_dim):
    ///   - `Q4` (`9 B / 16 elems` = `4.5 bpw` incl. group-64 scales): `~5.625 KiB / tok`
    ///   - `BF16` (`2 B / elem`): `20 KiB / tok`
    pub const fn kv_and_gdn_bytes(&self, max_seqs: usize, context_len: usize, kv_q4: bool) -> u64 {
        let seqs = max_seqs as u64;
        let gdn_rec = (self.gdn_layers as u64)
            .saturating_mul(self.linear_num_value_heads as u64)
            .saturating_mul(self.linear_key_head_dim as u64)
            .saturating_mul(self.linear_value_head_dim as u64)
            .saturating_mul(4);
        let k_dim = (self.linear_num_key_heads as u64)
            .saturating_mul(self.linear_key_head_dim as u64);
        let v_dim = (self.linear_num_value_heads as u64)
            .saturating_mul(self.linear_value_head_dim as u64);
        let qkv_dim = k_dim.saturating_mul(2).saturating_add(v_dim);
        let gdn_conv = (self.gdn_layers as u64)
            .saturating_mul(qkv_dim)
            .saturating_mul(self.linear_conv_kernel_dim as u64)
            .saturating_mul(2);
        let gdn_total = seqs.saturating_mul(gdn_rec.saturating_add(gdn_conv));

        let global_kv_layers = self.effective_global_kv_layers() as u64;
        let kv_elems_per_tok = global_kv_layers
            .saturating_mul(2)
            .saturating_mul(self.num_key_value_heads as u64)
            .saturating_mul(self.head_dim as u64);
        let kv_bytes_per_tok = if kv_q4 {
            WeightPrecision::Q4_0.bytes_for_elems(kv_elems_per_tok)
        } else {
            WeightPrecision::Bf16.bytes_for_elems(kv_elems_per_tok)
        };
        let global_kv_total = seqs
            .saturating_mul(context_len as u64)
            .saturating_mul(kv_bytes_per_tok);

        let local_scratchpad_total = if self.shared_global_kv_donor.is_some()
            && self.full_attn_layers > 1
            && self.shared_global_kv_local_window > 0
        {
            let consumer_layers = (self.full_attn_layers - 1) as u64;
            let ctx_u64 = context_len as u64;
            let win_u64 = self.shared_global_kv_local_window as u64;
            let local_tokens = if ctx_u64 < win_u64 { ctx_u64 } else { win_u64 };
            let local_elems = consumer_layers
                .saturating_mul(local_tokens)
                .saturating_mul(2)
                .saturating_mul(self.num_key_value_heads as u64)
                .saturating_mul(self.head_dim as u64);
            seqs.saturating_mul(WeightPrecision::Bf16.bytes_for_elems(local_elems))
        } else {
            0
        };
        gdn_total
            .saturating_add(global_kv_total)
            .saturating_add(local_scratchpad_total)
    }
}

/// Complete deterministic GPU VRAM & host/SSD placement plan for Zen 7 / Zen 8.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Zen8VramPlan {
    pub tier: GpuVramTier,
    pub discrete_vram_bytes: u64,
    pub vram_cap_bytes: u64,
    /// Naive full-VRAM resident footprint before low-VRAM planning (for comparison tables).
    pub naive_full_resident_gpu_bytes: u64,
    pub embed_on_host: bool,
    pub token_embd_vram_bytes: u64,
    pub token_embd_host_bytes: u64,
    pub lm_head_vram_bytes: u64,
    pub dense_spine_vram_bytes: u64,
    /// Layer-2 PLE + `.plebank` GPU VRAM footprint — ALWAYS `0 B`!
    pub ple_vram_bytes: u64,
    /// Layer-2 PLE + `.plebank` NVMe SSD footprint (arbitrarily large, `0 B` GPU VRAM).
    pub ple_ssd_bytes: u64,
    pub kv_and_gdn_vram_bytes: u64,
    pub runtime_scratch_vram_bytes: u64,
    pub routed_experts_total_bytes: u64,
    pub hot_expert_cache_vram_bytes: u64,
    pub cold_experts_host_or_ssd_bytes: u64,
    pub hot_expert_slots: usize,
    pub total_expert_slots: usize,
    pub cold_expert_slots: usize,
    /// Hot expert residency share in basis points (`0..=10_000`, e.g. `7100` = `71.00%`).
    pub hot_expert_fraction_bps: u16,
    pub stream_cold_experts: bool,
    pub kv_cache_q4: bool,
    pub max_seqs: usize,
    pub pa_context_len: usize,
    pub pa_memory_mb: usize,
    pub total_peak_gpu_vram_bytes: u64,
    pub driver_headroom_bytes: u64,
    pub fits_within_cap: bool,
}

impl Zen8VramPlan {
    /// Fail-closed admission check ensuring fixed GPU-resident weights + KV + scratch never
    /// breach the configured VRAM cap (and that PLE never consumes GPU VRAM).
    pub fn validate_admission(&self) -> anyhow::Result<()> {
        if self.ple_vram_bytes != 0 {
            anyhow::bail!(
                "ERR_ZEN8_PLE_GPU_RESIDENCY_FORBIDDEN: PLE must stay 0 B GPU VRAM (NVMe SSD mmap), got {} B",
                self.ple_vram_bytes
            );
        }
        if !self.fits_within_cap {
            anyhow::bail!(
                "ERR_ZEN8_VRAM_BUDGET_EXCEEDED: fixed GPU footprint {:.2} GiB exceeds {} VRAM cap {:.2} GiB \
                 (dense_spine={:.2} GiB, lm_head={:.2} GiB, kv+gdn={:.2} GiB, scratch={:.2} GiB). \
                 Use a Q4_0 dense spine checkpoint or higher VRAM budget.",
                self.total_peak_gpu_vram_bytes as f64 / GIB as f64,
                self.tier.slug(),
                self.vram_cap_bytes as f64 / GIB as f64,
                self.dense_spine_vram_bytes as f64 / GIB as f64,
                self.lm_head_vram_bytes as f64 / GIB as f64,
                self.kv_and_gdn_vram_bytes as f64 / GIB as f64,
                self.runtime_scratch_vram_bytes as f64 / GIB as f64,
            );
        }
        Ok(())
    }

    /// Safe expert-stream cache byte budget derived from this plan: strictly bounded by
    /// `min(hot_expert_cache_vram_bytes, vram_cap_bytes)` and `0` when `!fits_within_cap` or
    /// cold-expert streaming is inactive (never inflates past a tight VRAM cap).
    pub const fn runtime_expert_stream_budget_bytes(&self) -> u64 {
        if !self.stream_cold_experts || !self.fits_within_cap {
            return 0;
        }
        if self.vram_cap_bytes > 0 && self.hot_expert_cache_vram_bytes > self.vram_cap_bytes {
            self.vram_cap_bytes
        } else {
            self.hot_expert_cache_vram_bytes
        }
    }

    /// Apply this plan to the process-wide runtime toggles (`host_embed_tokens`,
    /// `vram_budget_bytes`, and `hanzo_ml::quantized::expert_stream`).
    ///
    /// - For [`GpuVramTier::FullVram`] without explicit offload, preserves full-VRAM fast path.
    /// - For [`GpuVramTier::Gpu8g`] / [`GpuVramTier::Gpu4g`] (or any plan requiring cold expert
    ///   streaming), activates host `token_embd` placement and bounded hot-expert LRU caching
    ///   strictly capped at [`Self::runtime_expert_stream_budget_bytes`].
    pub fn apply_runtime(&self) {
        set_host_embed_tokens(self.embed_on_host);
        if self.tier.is_low_vram() {
            set_vram_budget_bytes(Some(self.vram_cap_bytes));
        } else {
            set_vram_budget_bytes(None);
        }
        if self.stream_cold_experts {
            hanzo_ml::quantized::expert_stream::set_enabled(true);
            let cache_budget = self.runtime_expert_stream_budget_bytes();
            if cache_budget > 0 {
                hanzo_ml::quantized::expert_stream::set_budget_bytes(Some(cache_budget));
            } else if self.vram_cap_bytes > 0 {
                // Keep a 1-byte floor rather than `0` (which means unconstrained host-RAM auto-size)
                // and never force 128 MiB when remaining budget is smaller or admission failed.
                hanzo_ml::quantized::expert_stream::set_budget_bytes(Some(1));
            }
            hanzo_ml::quantized::expert_stream::set_adaptive_memory(true);
            hanzo_ml::quantized::expert_stream::set_no_page_cache(true);
        }
    }
}

/// Deterministically compute the exact GPU VRAM & host/SSD placement plan for a Zen 7 / Zen 8
/// checkpoint on a discrete GPU of `discrete_vram_bytes` (optionally overridden by an explicit
/// `explicit_vram_cap_bytes`, e.g. `--vram-budget-gb 7.2` or `--vram-budget-gb 3.5`).
pub fn plan_zen8_vram_budget(
    spec: &Zen8ArchSpec,
    discrete_vram_bytes: u64,
    explicit_vram_cap_bytes: Option<u64>,
) -> Zen8VramPlan {
    let tier = match explicit_vram_cap_bytes {
        Some(cap) if cap > 0 => GpuVramTier::from_vram_budget_bytes(cap),
        _ => GpuVramTier::from_discrete_vram_bytes(discrete_vram_bytes),
    };

    let vram_cap_bytes = match explicit_vram_cap_bytes {
        Some(cap) if cap > 0 => {
            if discrete_vram_bytes > 0 {
                cap.min(discrete_vram_bytes)
            } else {
                cap
            }
        }
        _ => match tier.default_vram_cap_bytes() {
            Some(default_cap) => {
                let headroom_cap = discrete_vram_bytes
                    .saturating_sub(tier.min_driver_headroom_bytes());
                if discrete_vram_bytes > 0 && headroom_cap > 0 {
                    default_cap.min(headroom_cap)
                } else {
                    default_cap
                }
            }
            None => discrete_vram_bytes.saturating_sub(tier.min_driver_headroom_bytes()),
        },
    };

    let token_embd_total = spec.token_embd_bytes();
    let lm_head_vram_bytes = spec.lm_head_bytes();
    let dense_spine_vram_bytes = spec.dense_spine_bytes();
    let routed_experts_total_bytes = spec.routed_experts_total_bytes();
    let single_expert_bytes = spec.single_expert_bytes().max(1);
    let total_expert_slots = spec.total_expert_slots();

    // Naive full-resident GPU footprint before low-VRAM planning (BF16 KV across all
    // full-attention layers at 16K ctx, 2 seqs, token_embd on GPU, all routed experts resident
    // on GPU, PLE still 0 B GPU VRAM).
    let mut unshared_spec = *spec;
    unshared_spec.shared_global_kv_donor = None;
    let naive_kv_bytes = unshared_spec.kv_and_gdn_bytes(2, 16_384, false);
    let naive_full_resident_gpu_bytes = token_embd_total
        .saturating_add(lm_head_vram_bytes)
        .saturating_add(dense_spine_vram_bytes)
        .saturating_add(routed_experts_total_bytes)
        .saturating_add(naive_kv_bytes)
        .saturating_add(GpuVramTier::Gpu8g.runtime_scratch_bytes());

    let embed_on_host = tier.is_low_vram();
    let (token_embd_vram_bytes, token_embd_host_bytes) = if embed_on_host {
        (0, token_embd_total)
    } else {
        (token_embd_total, 0)
    };

    let kv_cache_q4 = tier.is_low_vram();
    let max_seqs = tier.recommended_max_seqs();
    let pa_context_len = tier.recommended_pa_context_len();
    let kv_and_gdn_vram_bytes = spec.kv_and_gdn_bytes(max_seqs, pa_context_len, kv_cache_q4);
    let pa_memory_mb = if tier.is_low_vram() {
        let computed_mb = kv_and_gdn_vram_bytes.div_ceil(MIB) as usize;
        computed_mb.min(tier.recommended_pa_memory_mb())
    } else {
        tier.recommended_pa_memory_mb()
    };
    let runtime_scratch_vram_bytes = tier.runtime_scratch_bytes();

    // PLE table + `.plebank` ALWAYS stay 0 B in GPU VRAM (100% NVMe SSD mmap).
    let ple_vram_bytes = 0u64;

    let fixed_gpu_bytes = token_embd_vram_bytes
        .saturating_add(lm_head_vram_bytes)
        .saturating_add(dense_spine_vram_bytes)
        .saturating_add(ple_vram_bytes)
        .saturating_add(kv_and_gdn_vram_bytes)
        .saturating_add(runtime_scratch_vram_bytes);

    let (
        hot_expert_slots,
        hot_expert_cache_vram_bytes,
        cold_expert_slots,
        cold_experts_host_or_ssd_bytes,
        stream_cold_experts,
        total_peak_gpu_vram_bytes,
        fits_within_cap,
    ) = if !tier.is_low_vram() {
        // 12 / 16 / 24 / 128 GB GPUs: full-VRAM fast path with zero forced cold offload.
        let peak = fixed_gpu_bytes.saturating_add(routed_experts_total_bytes);
        let fits = vram_cap_bytes == 0 || peak <= vram_cap_bytes;
        (
            total_expert_slots,
            routed_experts_total_bytes,
            0usize,
            0u64,
            false,
            peak,
            fits,
        )
    } else if fixed_gpu_bytes > vram_cap_bytes {
        (
            0usize,
            0u64,
            total_expert_slots,
            routed_experts_total_bytes,
            true,
            fixed_gpu_bytes,
            false,
        )
    } else {
        let remaining_for_experts = vram_cap_bytes.saturating_sub(fixed_gpu_bytes);
        if remaining_for_experts >= routed_experts_total_bytes {
            let peak = fixed_gpu_bytes.saturating_add(routed_experts_total_bytes);
            (
                total_expert_slots,
                routed_experts_total_bytes,
                0usize,
                0u64,
                false,
                peak,
                peak <= vram_cap_bytes,
            )
        } else {
            let slots = ((remaining_for_experts / single_expert_bytes) as usize)
                .min(total_expert_slots);
            let hot_bytes = (slots as u64).saturating_mul(single_expert_bytes);
            let cold_slots = total_expert_slots.saturating_sub(slots);
            let cold_bytes = routed_experts_total_bytes.saturating_sub(hot_bytes);
            let peak = fixed_gpu_bytes.saturating_add(hot_bytes);
            (
                slots,
                hot_bytes,
                cold_slots,
                cold_bytes,
                true,
                peak,
                peak <= vram_cap_bytes,
            )
        }
    };

    let hot_expert_fraction_bps = if total_expert_slots == 0 {
        0
    } else {
        (((hot_expert_slots as u128) * 10_000) / (total_expert_slots as u128)).min(10_000) as u16
    };

    let driver_headroom_bytes = discrete_vram_bytes.saturating_sub(total_peak_gpu_vram_bytes);

    Zen8VramPlan {
        tier,
        discrete_vram_bytes,
        vram_cap_bytes,
        naive_full_resident_gpu_bytes,
        embed_on_host,
        token_embd_vram_bytes,
        token_embd_host_bytes,
        lm_head_vram_bytes,
        dense_spine_vram_bytes,
        ple_vram_bytes,
        ple_ssd_bytes: spec.ple_ssd_bytes,
        kv_and_gdn_vram_bytes,
        runtime_scratch_vram_bytes,
        routed_experts_total_bytes,
        hot_expert_cache_vram_bytes,
        cold_experts_host_or_ssd_bytes,
        hot_expert_slots,
        total_expert_slots,
        cold_expert_slots,
        hot_expert_fraction_bps,
        stream_cold_experts,
        kv_cache_q4,
        max_seqs,
        pa_context_len,
        pa_memory_mb,
        total_peak_gpu_vram_bytes,
        driver_headroom_bytes,
        fits_within_cap,
    }
}

/// Plan and apply a low-VRAM Zen 8 runtime preset (`Gpu4g`, `Gpu8g`, or explicit VRAM budget).
pub fn apply_low_vram_preset(
    tier: GpuVramTier,
    explicit_vram_cap_bytes: Option<u64>,
) -> Zen8VramPlan {
    let spec = match tier {
        GpuVramTier::Gpu4g => Zen8ArchSpec::zen8_compact_4gb(256, 16 * GIB),
        GpuVramTier::Gpu8g | GpuVramTier::FullVram => Zen8ArchSpec::zen8_256_ptq1(16 * GIB),
    };
    let nominal_vram = match explicit_vram_cap_bytes {
        Some(cap) => tier.nominal_card_vram_bytes().max(cap),
        None => tier.nominal_card_vram_bytes(),
    };
    let plan = plan_zen8_vram_budget(&spec, nominal_vram, explicit_vram_cap_bytes);
    plan.apply_runtime();
    plan
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zen8_256_and_512_experts_fit_under_7_25_gib_on_8gb_gpu_with_zero_ple_vram() {
        for (experts, ple_gb) in [(256usize, 16u64), (320, 32), (512, 64)] {
            let mut spec = Zen8ArchSpec::zen8_256_ptq1(ple_gb * GIB);
            spec.num_experts = experts;

            let plan = plan_zen8_vram_budget(&spec, 8 * GIB, None);
            assert_eq!(plan.tier, GpuVramTier::Gpu8g, "experts={experts}");
            assert!(plan.fits_within_cap, "experts={experts} must fit <= 7.25 GiB");
            plan.validate_admission().expect("admission must pass");
            assert_eq!(plan.ple_vram_bytes, 0, "PLE must stay 0 B GPU VRAM");
            assert_eq!(plan.ple_ssd_bytes, ple_gb * GIB);
            assert!(plan.embed_on_host, "token_embd must offload to host RAM");
            assert_eq!(plan.token_embd_vram_bytes, 0);
            assert!(plan.token_embd_host_bytes > 500 * MIB);
            assert!(plan.stream_cold_experts, "cold experts must stream on 8 GB card");
            assert!(plan.kv_cache_q4, "Q4 KV cache must auto-activate");
            assert_eq!(plan.max_seqs, 2);
            assert_eq!(plan.pa_context_len, 16_384);
            assert!(
                plan.total_peak_gpu_vram_bytes <= GPU8G_VRAM_CAP_BYTES,
                "experts={experts}: peak {} B > cap {} B",
                plan.total_peak_gpu_vram_bytes,
                GPU8G_VRAM_CAP_BYTES
            );
            assert!(
                plan.driver_headroom_bytes >= GPU8G_MIN_DRIVER_HEADROOM_BYTES,
                "experts={experts}: headroom {} B < 768 MiB",
                plan.driver_headroom_bytes
            );
            // Hot-expert GPU cache should retain substantial capacity (~4.5+ GiB on 8 GB card).
            assert!(
                plan.hot_expert_cache_vram_bytes >= 4 * GIB,
                "experts={experts}: expected >= 4 GiB hot expert cache, got {:.2} GiB",
                plan.hot_expert_cache_vram_bytes as f64 / GIB as f64
            );
            assert!(plan.cold_expert_slots > 0);
            assert_eq!(
                plan.hot_expert_slots + plan.cold_expert_slots,
                plan.total_expert_slots
            );
            // Naive full-VRAM resident would have OOMed on 8 GB GPU!
            assert!(plan.naive_full_resident_gpu_bytes > 8 * GIB);
        }
    }

    #[test]
    fn zen8_256_and_512_experts_fit_under_3_50_gib_on_4gb_gpu_with_zero_ple_vram() {
        for (experts, ple_gb) in [(256usize, 16u64), (512, 64)] {
            let spec = Zen8ArchSpec::zen8_compact_4gb(experts, ple_gb * GIB);
            let plan = plan_zen8_vram_budget(&spec, 4 * GIB, None);
            assert_eq!(plan.tier, GpuVramTier::Gpu4g, "experts={experts}");
            assert!(plan.fits_within_cap, "experts={experts} must fit <= 3.50 GiB");
            plan.validate_admission().expect("4 GB admission must pass");
            assert_eq!(plan.ple_vram_bytes, 0, "PLE must stay 0 B GPU VRAM on 4 GB");
            assert_eq!(plan.ple_ssd_bytes, ple_gb * GIB);
            assert!(plan.embed_on_host, "token_embd must offload to host on 4 GB");
            assert_eq!(plan.token_embd_vram_bytes, 0);
            assert!(plan.stream_cold_experts);
            assert!(plan.kv_cache_q4);
            assert_eq!(plan.max_seqs, 1);
            assert_eq!(plan.pa_context_len, 8_192);
            assert!(
                plan.total_peak_gpu_vram_bytes <= GPU4G_VRAM_CAP_BYTES,
                "experts={experts}: peak {} B > cap {} B",
                plan.total_peak_gpu_vram_bytes,
                GPU4G_VRAM_CAP_BYTES
            );
            assert!(
                plan.driver_headroom_bytes >= GPU4G_MIN_DRIVER_HEADROOM_BYTES,
                "experts={experts}: headroom {} B < 512 MiB",
                plan.driver_headroom_bytes
            );
            // Q4_0 dense spine (~0.80 GiB) + Q8_0 lm_head (~0.50 GiB) + Q4 KV (~0.11 GiB) +
            // scratch (~0.19 GiB) leaves ~1.6-1.9+ GiB for hot-expert GPU cache!
            assert!(
                plan.hot_expert_cache_vram_bytes >= 1_600 * MIB,
                "experts={experts}: expected >= 1.6 GiB hot expert cache on 4 GB compact, got {:.2} GiB",
                plan.hot_expert_cache_vram_bytes as f64 / GIB as f64
            );
        }

        // Standard Q8_0 dense spine (~1.79 GiB) + Q8_0 lm_head (~0.50 GiB) also still fits
        // strictly <= 3.50 GiB on a 4 GB GPU (~0.91 GiB hot-expert cache, >= 512 MiB headroom).
        let std_spec = Zen8ArchSpec::zen8_256_ptq1(16 * GIB);
        let std_plan = plan_zen8_vram_budget(&std_spec, 4 * GIB, None);
        assert!(std_plan.fits_within_cap);
        assert!(std_plan.total_peak_gpu_vram_bytes <= GPU4G_VRAM_CAP_BYTES);
        assert!(std_plan.hot_expert_cache_vram_bytes >= 850 * MIB);
    }

    #[test]
    fn high_vram_gpus_12_16_24_128_gb_stay_on_full_vram_fast_path_zero_regression() {
        let spec = Zen8ArchSpec::zen8_256_ptq1(16 * GIB);
        for vram_gb in [12u64, 16, 24, 128] {
            let plan = plan_zen8_vram_budget(&spec, vram_gb * GIB, None);
            assert_eq!(plan.tier, GpuVramTier::FullVram, "vram_gb={vram_gb}");
            assert!(!plan.embed_on_host, "vram_gb={vram_gb}: no host embed offload");
            assert!(plan.token_embd_vram_bytes > 0);
            assert!(!plan.stream_cold_experts, "vram_gb={vram_gb}: full VRAM experts");
            assert_eq!(plan.cold_expert_slots, 0);
            assert_eq!(plan.hot_expert_slots, plan.total_expert_slots);
            assert_eq!(plan.ple_vram_bytes, 0, "PLE stays 0 B GPU VRAM everywhere");
            assert!(!plan.kv_cache_q4, "vram_gb={vram_gb}: no forced Q4 KV");
            assert_eq!(plan.max_seqs, 8);
        }
    }

    #[test]
    fn explicit_vram_budget_override_and_fail_closed_admission_work() {
        let spec = Zen8ArchSpec::zen8_256_ptq1(16 * GIB);
        // Explicit 7.0 GiB cap even on a 24 GiB workstation triggers Gpu8g budget cleanly.
        let capped = plan_zen8_vram_budget(&spec, 24 * GIB, Some(7 * GIB));
        assert_eq!(capped.tier, GpuVramTier::Gpu8g);
        assert!(capped.embed_on_host);
        assert!(capped.stream_cold_experts);
        assert!(capped.total_peak_gpu_vram_bytes <= 7 * GIB);
        capped.validate_admission().expect("7 GiB explicit cap fits");

        // Unquantized BF16 dense spine + BF16 lm_head (~3.65 GiB fixed) cannot fit in 3.5 GiB:
        // admission MUST fail closed cleanly instead of silently OOMing.
        let mut bf16_spec = Zen8ArchSpec::zen8_256_ptq1(16 * GIB);
        bf16_spec.dense_quant = WeightPrecision::Bf16;
        bf16_spec.lm_head_quant = WeightPrecision::Bf16;
        let impossible = plan_zen8_vram_budget(&bf16_spec, 4 * GIB, None);
        assert!(!impossible.fits_within_cap);
        assert!(impossible.validate_admission().is_err());
    }

    #[test]
    fn exact_ptq1_and_q1_58_block_math() {
        // 1 expert = 3 * 512 * 2048 = 3,145,728 params.
        // PTQ1_0: 28 B per 128 elems -> 688,128 B/expert -> 256*40 experts = 6.5625 GiB.
        let spec = Zen8ArchSpec::zen8_256_ptq1(0);
        assert_eq!(spec.single_expert_bytes(), 688_128);
        assert_eq!(spec.routed_experts_total_bytes(), 7_046_430_720);

        // 512 experts = exact 2x = 13.125 GiB.
        let spec512 = Zen8ArchSpec::zen8_512_ptq1(0);
        assert_eq!(spec512.routed_experts_total_bytes(), 14_092_861_440);

        // 1.58-bit (5 trits/byte = 26 B / 128 elems = 1.625 bpw incl. F16 scale) saves 7.1% vs PTQ1_0.
        let mut spec_q158 = Zen8ArchSpec::zen8_256_ptq1(0);
        spec_q158.expert_quant = WeightPrecision::Q1_58;
        assert_eq!(spec_q158.single_expert_bytes(), 638_976);
        assert!(spec_q158.routed_experts_total_bytes() < spec.routed_experts_total_bytes());
    }

    #[test]
    fn zero_vram_and_extreme_overflow_specs_never_panic_or_wrap() {
        // 0-VRAM falls back cleanly to FullVram without panicking or dividing by zero.
        let spec = Zen8ArchSpec::zen8_256_ptq1(16 * GIB);
        let zero_plan = plan_zen8_vram_budget(&spec, 0, None);
        assert_eq!(zero_plan.tier, GpuVramTier::FullVram);
        assert_eq!(zero_plan.ple_vram_bytes, 0);

        // Extreme / saturating Zen8ArchSpec values must never panic or wrap on u64/usize math.
        let extreme = Zen8ArchSpec {
            vocab_size: usize::MAX / 2,
            hidden_size: usize::MAX / 2,
            num_layers: usize::MAX / 4,
            full_attn_layers: usize::MAX / 4,
            gdn_layers: usize::MAX / 4,
            num_attention_heads: usize::MAX / 4,
            num_key_value_heads: usize::MAX / 4,
            head_dim: usize::MAX / 4,
            indexer_n_heads: usize::MAX / 4,
            indexer_head_dim: usize::MAX / 4,
            indexer_kv_heads: usize::MAX / 4,
            linear_num_key_heads: usize::MAX / 4,
            linear_key_head_dim: usize::MAX / 4,
            linear_num_value_heads: usize::MAX / 4,
            linear_value_head_dim: usize::MAX / 4,
            linear_conv_kernel_dim: usize::MAX / 4,
            num_experts: usize::MAX / 4,
            num_experts_per_tok: 8,
            moe_intermediate_size: usize::MAX / 4,
            shared_expert_intermediate_size: usize::MAX / 4,
            hc_count: 4,
            hc_lowrank: 256,
            embed_quant: WeightPrecision::Bf16,
            lm_head_quant: WeightPrecision::Bf16,
            dense_quant: WeightPrecision::Bf16,
            expert_quant: WeightPrecision::Ptq1_0,
            ple_ssd_bytes: u64::MAX,
            shared_global_kv_donor: None,
            shared_global_kv_local_window: 256,
        };
        assert_eq!(extreme.dense_spine_bytes(), u64::MAX);
        assert_eq!(extreme.kv_and_gdn_bytes(usize::MAX, usize::MAX, false), u64::MAX);
        let extreme_plan = plan_zen8_vram_budget(&extreme, 8 * GIB, None);
        assert!(!extreme_plan.fits_within_cap);
        assert_eq!(extreme_plan.ple_vram_bytes, 0);
        assert_eq!(extreme_plan.runtime_expert_stream_budget_bytes(), 0);
        assert!(extreme_plan.hot_expert_fraction_bps <= 10_000);
    }

    #[test]
    fn tight_cap_never_inflated_to_128_mib_and_explicit_4_2_and_8_2_caps_preserved() {
        // 1. Tight cap leaving only ~32 MiB for hot experts must NOT inflate budget to 128 MiB.
        let compact = Zen8ArchSpec::zen8_compact_4gb(256, 16 * GIB);
        let base_fixed = compact.lm_head_bytes()
            + compact.dense_spine_bytes()
            + compact.kv_and_gdn_bytes(1, 8_192, true)
            + GpuVramTier::Gpu4g.runtime_scratch_bytes();
        let tight_cap = base_fixed + 32 * MIB;
        let tight_plan = plan_zen8_vram_budget(&compact, 4 * GIB, Some(tight_cap));
        assert!(tight_plan.fits_within_cap);
        assert!(tight_plan.stream_cold_experts);
        let stream_budget = tight_plan.runtime_expert_stream_budget_bytes();
        assert!(stream_budget > 0);
        assert!(
            stream_budget <= 32 * MIB,
            "stream budget {stream_budget} B must never be inflated past 32 MiB headroom"
        );
        assert!(base_fixed + stream_budget <= tight_cap);

        // Unfittable cap (< fixed) yields 0 runtime_expert_stream_budget_bytes (never 128 MiB).
        let impossible = plan_zen8_vram_budget(&compact, 4 * GIB, Some(512 * MIB));
        assert!(!impossible.fits_within_cap);
        assert_eq!(impossible.runtime_expert_stream_budget_bytes(), 0);

        // 2. Explicit 4.2 GiB and 8.2 GiB caps in apply_low_vram_preset must NOT be clamped down
        //    to nominal 4.0 GiB / 8.0 GiB card sizes.
        let cap_4_2 = (4.2 * (GIB as f64)) as u64;
        let plan_4_2 = apply_low_vram_preset(GpuVramTier::Gpu4g, Some(cap_4_2));
        assert_eq!(plan_4_2.vram_cap_bytes, cap_4_2);
        assert!(plan_4_2.total_peak_gpu_vram_bytes <= cap_4_2);

        let cap_8_2 = (8.2 * (GIB as f64)) as u64;
        let plan_8_2 = apply_low_vram_preset(GpuVramTier::Gpu8g, Some(cap_8_2));
        assert_eq!(plan_8_2.vram_cap_bytes, cap_8_2);
        assert!(plan_8_2.total_peak_gpu_vram_bytes <= cap_8_2);
    }
}
