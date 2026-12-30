//! Research-driven auto-optimal hardware profiles, zero-env-var speculative decoding
//! auto-discovery (DFlash 2 + Prompt-Lookup/SA fallback), and speculative encoding telemetry.

use hanzo_engine::{
    classify_wgpu_device, LsaConfig, PagedCacheType, PrefixMode, PrefixStats, RocmDeviceInfo,
    SparseKvTierConfig, VulkanDeviceInfo, WgpuDeviceInfo, WgpuMemoryTier,
};
use hanzo_ml::Device;
use hanzo_quant::rocm_dispatch::RocmCompiledKernels;
use serde::{Deserialize, Serialize};
use tracing::info;

/// Resolved zero-config QSA/LSA sparse KV tiering & idle-session flexing summary exposed in
/// `/health` and startup logs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparseKvTierProfile {
    pub enabled: bool,
    pub page_size: usize,
    pub hot_pages_per_session: usize,
    pub gpu_hot_budget_mib: usize,
    pub idle_flex_threshold_ms: u64,
    pub min_offload_context_tokens: usize,
    pub nvme_cold_tier: bool,
    pub radix_prefix_sharing: bool,
}

impl SparseKvTierProfile {
    pub fn from_config(cfg: &SparseKvTierConfig) -> Self {
        Self {
            enabled: cfg.enabled,
            page_size: cfg.page_size,
            hot_pages_per_session: cfg.hot_pages_per_session,
            gpu_hot_budget_mib: cfg.gpu_hot_budget_bytes / (1024 * 1024),
            idle_flex_threshold_ms: cfg.idle_flex_threshold_ms,
            min_offload_context_tokens: cfg.min_offload_context_tokens,
            nvme_cold_tier: cfg.nvme_cold_dir.is_some(),
            radix_prefix_sharing: cfg.radix_prefix_sharing,
        }
    }
}

/// Vulkan adapter capability summary attached to [`AutoHardwareProfile`] on Vulkan devices.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VulkanHardwareSummary {
    pub device_name: String,
    pub vendor: String,
    pub architecture: String,
    pub unified_memory: bool,
    pub vram_mib: u64,
    pub subgroup_size: u32,
    pub native_subgroup_size: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pinned_subgroup_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coopmat_f16_tile: Option<(u32, u32, u32)>,
    pub coopmat_bf16_ready: bool,
    pub int_dot8: bool,
    /// Storage float dtype used by `hanzo-ml` Vulkan buffers (`"F32"` until native F16/BF16 storage lands).
    pub storage_dtype: String,
    /// Active matrix-core / dot-product compute path (`f16->f32(16x16x16)`, `dp4a-int8`, `f32-scalar`).
    pub matrix_core_dtype: String,
}

impl VulkanHardwareSummary {
    pub fn from_device_info(info: &VulkanDeviceInfo) -> Self {
        Self {
            device_name: info.name.clone(),
            vendor: info.vendor.as_str().to_string(),
            architecture: info.architecture_tag().to_string(),
            unified_memory: info.is_unified_memory(),
            vram_mib: info.vram_mib(),
            subgroup_size: info.subgroup_size,
            native_subgroup_size: info.native_subgroup_size,
            pinned_subgroup_size: info.required_subgroup_size,
            coopmat_f16_tile: info.coopmat.active_f16_tile,
            coopmat_bf16_ready: info.coopmat.bf16_16x16x16,
            int_dot8: info.coopmat.int_dot8,
            storage_dtype: "F32".to_string(),
            matrix_core_dtype: info.matrix_core_summary().to_string(),
        }
    }
}

/// AMD ROCm / Instinct hardware capability summary attached to [`AutoHardwareProfile`] on ROCm devices.
///
/// Explicitly separates hardware capability readiness (`fp8_mfma_ready`, `mxfp4_mfma_ready`,
/// `bf16_mfma_ready`) from compiled HIP kernel availability (`fp8_kernel_compiled`,
/// `mxfp4_kernel_compiled`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RocmHardwareSummary {
    pub device_name: String,
    pub gcn_arch: String,
    pub arch_family: String,
    pub unified_memory: bool,
    pub vram_mib: u64,
    pub wavefront_size: u32,
    pub recommended_max_context_len: usize,
    pub fp8_mfma_ready: bool,
    pub mxfp4_mfma_ready: bool,
    pub bf16_mfma_ready: bool,
    /// `true` only when a native ROCm FP8 MFMA or rocBLASLt FP8 kernel is compiled into this binary.
    pub fp8_kernel_compiled: bool,
    /// `true` only when a native CDNA4 MXFP4 MFMA kernel is compiled into this binary.
    pub mxfp4_kernel_compiled: bool,
}

impl RocmHardwareSummary {
    pub fn from_device_info(info: &RocmDeviceInfo) -> Self {
        let compiled = RocmCompiledKernels::current();
        Self {
            device_name: info.name.clone(),
            gcn_arch: info.short_gcn_arch().to_string(),
            arch_family: info.arch.family_name().to_string(),
            unified_memory: info.is_unified_memory(),
            vram_mib: info.vram_mib(),
            wavefront_size: info.wavefront_size,
            recommended_max_context_len: info.recommended_max_context_len(),
            fp8_mfma_ready: info.fp8_mfma_ready,
            mxfp4_mfma_ready: info.mxfp4_mfma_ready,
            bf16_mfma_ready: info.bf16_mfma_ready,
            fp8_kernel_compiled: compiled.hip_fp8_mfma || compiled.hip_rocblaslt_fp8,
            mxfp4_kernel_compiled: compiled.hip_mxfp4_mfma,
        }
    }
}

/// `wgpu` (DX12 / Xbox Series X|S Dev Mode / Vulkan / Metal / WebGPU) adapter capability summary
/// attached to [`AutoHardwareProfile`] on `Device::Wgpu` devices.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WgpuHardwareSummary {
    pub adapter_name: String,
    pub graphics_backend: String,
    pub memory_tier: WgpuMemoryTier,
    pub unified_memory: bool,
    pub vram_mib: u64,
    pub shader_f16: bool,
    pub compute_dtype: String,
    pub recommended_prefill_chunk: usize,
}

impl WgpuHardwareSummary {
    pub fn from_device_info(info: &WgpuDeviceInfo) -> Self {
        Self {
            adapter_name: info.name.clone(),
            graphics_backend: info.backend.clone(),
            memory_tier: info.tier,
            unified_memory: info.is_unified_memory(),
            vram_mib: info.vram_mib(),
            shader_f16: info.shader_f16,
            compute_dtype: info.compute_dtype().to_string(),
            recommended_prefill_chunk: info.recommended_prefill_chunk(),
        }
    }
}

/// Active Latent Sparse Attention (Paged-LSA) summary for `/health` and startup logs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LsaProfile {
    pub enabled: bool,
    pub min_seq_len: usize,
    pub top_k: usize,
    pub top_p: usize,
    pub dispatches: u64,
}

/// Active speculative encoding / prefill acceleration summary exposed in `/health`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeculativeEncodingStatus {
    pub qsa_sparse_prefill: bool,
    pub lsa: LsaProfile,
    pub sparse_kv_tier: SparseKvTierProfile,
    pub prefix_cache_enabled: bool,
    pub prefix_cache_mode: String,
    pub prefix_cache_hit_rate: Option<f64>,
    pub chunked_wy_gdn: bool,
}

/// Low-VRAM discrete-GPU serving budget (`<= 8.5 GiB` -> `gpu8g` `<= 7.25 GiB` cap;
/// `<= 4.5 GiB` -> `gpu4g` `<= 3.50 GiB` cap) auto-attached to [`AutoHardwareProfile`].
///
/// Guarantees Layer-2 PLE + `.plebank` = `0 B` GPU VRAM (100% NVMe SSD `mmap`), host-offloaded
/// `token_embd.weight`, Q4 KV cache, bounded concurrency, and a capped GPU hot-expert LRU cache
/// with zero user flags required.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LowVramGpuSummary {
    pub tier: String,
    pub detected_vram_mib: u64,
    pub vram_cap_mib: u64,
    pub embed_on_host: bool,
    pub ple_vram_bytes: u64,
    pub hot_expert_cache_mib: u64,
    pub recommended_pa_context_len: usize,
    pub recommended_pa_memory_mb: usize,
    pub recommended_max_seqs: usize,
}

impl LowVramGpuSummary {
    pub fn from_plan(plan: &hanzo_engine::Zen8VramPlan) -> Self {
        const MIB: u64 = 1024 * 1024;
        Self {
            tier: plan.tier.slug().to_string(),
            detected_vram_mib: plan.discrete_vram_bytes / MIB,
            vram_cap_mib: plan.vram_cap_bytes / MIB,
            embed_on_host: plan.embed_on_host,
            ple_vram_bytes: plan.ple_vram_bytes,
            hot_expert_cache_mib: plan.hot_expert_cache_vram_bytes / MIB,
            recommended_pa_context_len: plan.pa_context_len,
            recommended_pa_memory_mb: plan.pa_memory_mb,
            recommended_max_seqs: plan.max_seqs,
        }
    }
}

/// Resolved zero-env-var hardware optimization profile for the active device/platform.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoHardwareProfile {
    pub profile_name: String,
    pub backend: String,
    pub kv_cache_dtype: String,
    pub paged_attn_default: bool,
    pub recommended_max_seqs: usize,
    pub lsa: LsaProfile,
    pub sparse_kv_tier: SparseKvTierProfile,
    pub dflash_auto_discover: bool,
    pub decode_graphs: bool,
    pub chunked_wy_gdn: bool,
    pub qsa_sparse_prefill: bool,
    pub effort_loops: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vulkan: Option<VulkanHardwareSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rocm: Option<RocmHardwareSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wgpu: Option<WgpuHardwareSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub low_vram_gpu: Option<LowVramGpuSummary>,
}

/// Default long-context LSA activation threshold (tokens) when auto-enabled.
pub const DEFAULT_LSA_MIN_SEQ_LEN: usize = 16_384;
/// Default long-range unpacked key budget `top_k` for LSA.
pub const DEFAULT_LSA_TOP_K: usize = 4_096;
/// Default bucket count `top_p` for LSA.
pub const DEFAULT_LSA_TOP_P: usize = 1_024;

/// Default context length threshold (tokens) above which zero-config auto-selection promotes
/// KV cache precision to 4-bit `Q4` (`~5.31 GiB` per 1M tokens on Zen 7).
pub const DEFAULT_AUTO_Q4_CONTEXT_LEN: usize = 131_072;
/// Default aggregate concurrent token demand (`context_len * max_seqs`) above which zero-config
/// auto-selection promotes KV cache precision to 4-bit `Q4`.
pub const DEFAULT_AUTO_Q4_TOTAL_TOKENS: usize = 262_144;
/// Default aggregate concurrent token demand (`context_len * max_seqs`) above which zero-config
/// auto-selection promotes KV cache precision to 3-bit Polar/TurboQuant `Q3` (`~3.59 GiB` / 1M).
pub const DEFAULT_AUTO_Q3_TOTAL_TOKENS: usize = 1_048_576;

mod dflash;
pub use dflash::*;
mod env;
pub use env::*;

pub(crate) const GIB: usize = 1024 * 1024 * 1024;

/// Unified-memory headroom below which zero-flag `max_seqs` clamps to 4 and KV cache promotes
/// to compact 4-bit `Q4` (8 GiB).
pub const TIGHT_UNIFIED_HEADROOM_BYTES: usize = 8 * GIB;

/// Unified-memory headroom below which zero-flag `max_seqs` clamps to 8 (16 GiB).
pub const MODERATE_UNIFIED_HEADROOM_BYTES: usize = 16 * GIB;

pub(crate) fn bytes_to_gib(bytes: usize) -> f64 {
    bytes as f64 / GIB as f64
}

/// Build the current `LsaProfile` snapshot from the engine-wide LSA slot.
pub fn active_lsa_profile() -> LsaProfile {
    match LsaConfig::global() {
        Some(cfg) => LsaProfile {
            enabled: true,
            min_seq_len: cfg.min_seq_len,
            top_k: cfg.top_k,
            top_p: cfg.top_p,
            dispatches: LsaConfig::dispatches(),
        },
        None => LsaProfile {
            enabled: false,
            min_seq_len: DEFAULT_LSA_MIN_SEQ_LEN,
            top_k: DEFAULT_LSA_TOP_K,
            top_p: DEFAULT_LSA_TOP_P,
            dispatches: LsaConfig::dispatches(),
        },
    }
}

/// Build the `speculative_encoding` telemetry object for `/health`.
pub fn speculative_encoding_summary(
    prefix: &PrefixStats,
    profile: &AutoHardwareProfile,
) -> SpeculativeEncodingStatus {
    let (prefix_cache_enabled, prefix_cache_mode) = match prefix.mode {
        PrefixMode::Off => (false, "off".to_string()),
        PrefixMode::Sequence => (true, "sequences".to_string()),
        PrefixMode::Blocks(bs) => (true, format!("blocks({bs})")),
    };
    let total_lookups = prefix.hits + prefix.misses;
    let prefix_cache_hit_rate = if total_lookups > 0 {
        Some(((prefix.hits as f64 / total_lookups as f64) * 1000.0).round() / 1000.0)
    } else {
        None
    };
    SpeculativeEncodingStatus {
        qsa_sparse_prefill: profile.qsa_sparse_prefill,
        lsa: active_lsa_profile(),
        sparse_kv_tier: profile.sparse_kv_tier.clone(),
        prefix_cache_enabled,
        prefix_cache_mode,
        prefix_cache_hit_rate,
        chunked_wy_gdn: profile.chunked_wy_gdn,
    }
}

// Cached active hardware profile per initialized device location so `/health`
// reports the actual probed adapter (e.g. Mali-G720, Adreno, Radeon 780M, Intel Arc)
// without recreating a Vulkan instance on every health poll.
static ACTIVE_PROFILES: std::sync::LazyLock<
    std::sync::RwLock<std::collections::HashMap<hanzo_ml::DeviceLocation, AutoHardwareProfile>>,
> = std::sync::LazyLock::new(Default::default);

/// Pure, platform-independent `wgpu` profile classifier testable on macOS/Linux/Windows without
/// attaching a physical DX12/Xbox/Vulkan GPU:
/// - Detects Xbox Series S / low-VRAM Dev Mode (`<= 8 GiB` unified/budget -> Zen Nano tier,
///   conservative KV/seqs, eager attention to save VRAM)
/// - Detects Xbox Series X / AMD BC-250 Oberon / 13.5–16 GiB unified (`<= 16 GiB` -> Zen 7 Mini
///   tier, bounded KV budget)
/// - Detects Desktop/Handheld DX12/Vulkan/Metal `wgpu` GPUs (`>= 24 GiB`, or `>= 20 GiB` runtime
///   unified budget -> full tier)
/// - Never forces CUDA/ROCm/Metal-only decode graphs or flash/paged-attention flags on `wgpu`.
pub fn classify_wgpu_profile(
    adapter_name: &str,
    backend_name: &str,
    total_mem_bytes: usize,
    is_unified: bool,
    supports_f16: bool,
) -> AutoHardwareProfile {
    let info = classify_wgpu_device(
        adapter_name,
        backend_name,
        total_mem_bytes,
        is_unified,
        supports_f16,
    );
    AutoHardwareProfile::for_wgpu_device(&info)
}

impl AutoHardwareProfile {
    /// Return the cached probed hardware profile for `device` (populated at startup by
    /// [`Self::apply_runtime_defaults`]), probing once and caching for GPU devices on a cache miss.
    pub(crate) fn for_health(device: &Device) -> Self {
        let profiles = ACTIVE_PROFILES.read().unwrap_or_else(|e| e.into_inner());
        if let Some(profile) = profiles.get(&device.location()) {
            return profile.clone();
        }
        drop(profiles);
        let detected = Self::detect_for_device(device);
        if !device.is_cpu() {
            ACTIVE_PROFILES
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .insert(device.location(), detected.clone());
        }
        detected
    }

    fn backend_name(device: &Device) -> &'static str {
        if device.is_cuda() {
            "cuda"
        } else if device.is_metal() {
            "metal"
        } else if device.is_rocm() {
            "rocm"
        } else if device.is_vulkan() {
            "vulkan"
        } else if device.is_wgpu() {
            "wgpu"
        } else {
            "cpu"
        }
    }

    /// Detect the optimal hardware profile for a concrete runtime [`Device`].
    pub fn detect_for_device(device: &Device) -> Self {
        let mut profile = if device.is_rocm() {
            if let Some(info) = hanzo_engine::rocm_device_info(device) {
                Self::for_rocm_device(&info)
            } else {
                Self::for_backend("rocm", None, cfg!(target_os = "ios"))
            }
        } else if device.is_vulkan() {
            if let Some(info) = hanzo_engine::vulkan_device_info(device) {
                Self::for_vulkan_device(&info)
            } else {
                Self::for_backend("vulkan", None, cfg!(target_os = "ios"))
            }
        } else {
            #[cfg(feature = "wgpu")]
            if let Device::Wgpu(dev) = device {
                let info = dev.adapter_info();
                let mem = hanzo_engine::MemoryUsage.query(device).ok();
                let total_mem_bytes = mem.map(|m| m.total()).unwrap_or(0);
                let is_unified = mem
                    .map(|m| m.is_unified())
                    .unwrap_or_else(|| dev.is_integrated());
                let mut p = classify_wgpu_profile(
                    &info.name,
                    &info.backend,
                    total_mem_bytes,
                    is_unified,
                    dev.supports_shader_f16(),
                );
                if let Some(cap) = hanzo_engine::vram_budget_bytes() {
                    p.apply_explicit_vram_budget(cap);
                }
                return p;
            }
            let backend = Self::backend_name(device);
            let sm_cap = hanzo_engine::cuda_device_compute_cap(device).or_else(|| {
                std::env::var("CUDA_COMPUTE_CAP")
                    .ok()
                    .and_then(|v| v.trim().parse::<u32>().ok())
            });
            let mut p = Self::for_backend(backend, sm_cap, cfg!(target_os = "ios"));
            if !device.is_cpu() && !device.is_metal() {
                if let Ok(mem) = hanzo_engine::MemoryUsage.query(device) {
                    if !mem.is_unified() && mem.total() > 0 {
                        p.apply_discrete_vram_tier(mem.total() as u64, false);
                    }
                }
            }
            p
        };
        if let Some(cap) = hanzo_engine::vram_budget_bytes() {
            profile.apply_explicit_vram_budget(cap);
        }
        profile
    }

    /// Apply automatic low-VRAM discrete-GPU Zen 8 budget planning (`<= 4.5 GiB` -> `gpu4g`
    /// `<= 3.50 GiB` cap; `4.5 < VRAM <= 8.5 GiB` -> `gpu8g` `<= 7.25 GiB` cap; `> 8.5 GiB` ->
    /// `FullVram` with zero changes). Never triggers on unified memory or CPU.
    pub fn apply_discrete_vram_tier(&mut self, total_vram_bytes: u64, is_unified: bool) {
        if is_unified || total_vram_bytes == 0 {
            return;
        }
        let tier = hanzo_engine::GpuVramTier::from_discrete_vram_bytes(total_vram_bytes);
        if !tier.is_low_vram() {
            return;
        }
        let spec = match tier {
            hanzo_engine::GpuVramTier::Gpu4g => {
                hanzo_engine::Zen8ArchSpec::zen8_compact_4gb(256, 16 * hanzo_engine::zen8_vram_budget::GIB)
            }
            hanzo_engine::GpuVramTier::Gpu8g | hanzo_engine::GpuVramTier::FullVram => {
                hanzo_engine::Zen8ArchSpec::zen8_256_ptq1(16 * hanzo_engine::zen8_vram_budget::GIB)
            }
        };
        let plan = hanzo_engine::plan_zen8_vram_budget(&spec, total_vram_bytes, None);
        self.apply_low_vram_plan(&plan);
    }

    /// Apply an explicit VRAM budget cap (from `--vram-budget-gb`, `--zen8-8gb`, `--zen8-4gb`,
    /// or `--low-mem 8gb|4gb`).
    pub fn apply_explicit_vram_budget(&mut self, vram_cap_bytes: u64) {
        if vram_cap_bytes == 0 {
            return;
        }
        let tier = hanzo_engine::GpuVramTier::from_vram_budget_bytes(vram_cap_bytes);
        if !tier.is_low_vram() {
            return;
        }
        let spec = match tier {
            hanzo_engine::GpuVramTier::Gpu4g => {
                hanzo_engine::Zen8ArchSpec::zen8_compact_4gb(256, 16 * hanzo_engine::zen8_vram_budget::GIB)
            }
            hanzo_engine::GpuVramTier::Gpu8g | hanzo_engine::GpuVramTier::FullVram => {
                hanzo_engine::Zen8ArchSpec::zen8_256_ptq1(16 * hanzo_engine::zen8_vram_budget::GIB)
            }
        };
        let plan = hanzo_engine::plan_zen8_vram_budget(
            &spec,
            tier.nominal_card_vram_bytes().max(vram_cap_bytes),
            Some(vram_cap_bytes),
        );
        self.apply_low_vram_plan(&plan);
    }

    fn apply_low_vram_plan(&mut self, plan: &hanzo_engine::Zen8VramPlan) {
        if !plan.tier.is_low_vram() {
            return;
        }
        self.kv_cache_dtype = "Q4".to_string();
        self.recommended_max_seqs = self.recommended_max_seqs.min(plan.max_seqs).max(1);
        self.dflash_auto_discover = false;
        self.low_vram_gpu = Some(LowVramGpuSummary::from_plan(plan));
    }

    /// Convenience deterministic constructor for discrete CUDA/ROCm/Vulkan/wgpu GPUs with known
    /// physical VRAM bytes (unit-tested for 4 GB, 8 GB, 12 GB, 16 GB, 24 GB, and 128 GB cards).
    pub fn for_discrete_gpu(
        backend: &str,
        cuda_sm_cap: Option<u32>,
        total_vram_bytes: u64,
    ) -> Self {
        let mut profile = Self::for_backend(backend, cuda_sm_cap, false);
        profile.apply_discrete_vram_tier(total_vram_bytes, false);
        profile
    }

    /// Build a tuned `wgpu` (DX12 / Xbox Series X|S Dev Mode / Vulkan / Metal / WebGPU) hardware
    /// profile from probed or classified adapter metadata.
    ///
    /// Never forces CUDA/ROCm/Metal-only decode graphs or flash/paged-attention flags on `wgpu`.
    pub fn for_wgpu_device(info: &WgpuDeviceInfo) -> Self {
        let lsa = active_lsa_profile();
        let dflash_auto_discover = info.dflash_auto_discover_default() && !dflash_env_disabled();
        let effort_loops = hanzo_engine::recurrence::effort_loops_enabled();
        let sparse_cfg = SparseKvTierConfig::for_wgpu_tier(
            info.tier,
            info.is_unified_memory(),
            info.total_mem_bytes,
        );
        let sparse_kv_tier = SparseKvTierProfile::from_config(&sparse_cfg);

        let mut profile = Self {
            profile_name: info.recommended_profile_name(),
            backend: "wgpu".to_string(),
            kv_cache_dtype: info.recommended_kv_cache_dtype().to_string(),
            paged_attn_default: info.paged_attn_default(),
            recommended_max_seqs: info.recommended_max_seqs(),
            lsa,
            sparse_kv_tier,
            dflash_auto_discover,
            decode_graphs: info.decode_graphs_default(),
            chunked_wy_gdn: true,
            qsa_sparse_prefill: info.qsa_sparse_prefill_default(),
            effort_loops,
            vulkan: None,
            rocm: None,
            wgpu: Some(WgpuHardwareSummary::from_device_info(info)),
            low_vram_gpu: None,
        };
        profile.apply_discrete_vram_tier(info.total_mem_bytes as u64, info.is_unified_memory());
        profile
    }

    /// Build a tuned Vulkan hardware profile from probed adapter identity and `VK_KHR_cooperative_matrix`
    /// capabilities (covers Intel Arc B580 / Arc Pro B50 / Arc Pro B60 discrete VRAM cards, Core Ultra
    /// Xe2/Xe3 unified-memory iGPUs, AMD RDNA APUs/dGPUs, NVIDIA, and Apple/MoltenVK).
    pub fn for_vulkan_device(info: &VulkanDeviceInfo) -> Self {
        let lsa = active_lsa_profile();
        let dflash_auto_discover = !dflash_env_disabled();
        let effort_loops = hanzo_engine::recurrence::effort_loops_enabled();
        let sparse_cfg = SparseKvTierConfig::for_backend("vulkan", None, false);
        let sparse_kv_tier = SparseKvTierProfile::from_config(&sparse_cfg);

        let mut profile = Self {
            profile_name: info.recommended_profile_name().to_string(),
            backend: "vulkan".to_string(),
            kv_cache_dtype: "Auto".to_string(),
            paged_attn_default: info.paged_attn_default(),
            recommended_max_seqs: info.recommended_max_seqs(),
            lsa,
            sparse_kv_tier,
            dflash_auto_discover,
            decode_graphs: !vulkan_graphs_env_disabled(),
            chunked_wy_gdn: true,
            qsa_sparse_prefill: true,
            effort_loops,
            vulkan: Some(VulkanHardwareSummary::from_device_info(info)),
            rocm: None,
            wgpu: None,
            low_vram_gpu: None,
        };
        profile.apply_discrete_vram_tier(info.device_local_bytes, info.is_unified_memory());
        profile
    }

    /// Build a tuned AMD ROCm / Instinct hardware profile from probed device identity and
    /// architecture capabilities (covers Instinct CDNA4 MI355X/MI350X `gfx950`, CDNA3
    /// MI325X/MI300X/MI300A `gfx942`, CDNA2 MI250X/MI210 `gfx90a`, RDNA4 `gfx120x`,
    /// Strix Halo RDNA3.5 `gfx115x`, and RDNA3 `gfx110x`).
    pub fn for_rocm_device(info: &RocmDeviceInfo) -> Self {
        let lsa = active_lsa_profile();
        let dflash_auto_discover = !dflash_env_disabled();
        let effort_loops = hanzo_engine::recurrence::effort_loops_enabled();
        let sparse_cfg = SparseKvTierConfig::for_backend("rocm", None, false);
        let sparse_kv_tier = SparseKvTierProfile::from_config(&sparse_cfg);

        let mut profile = Self {
            profile_name: info.recommended_profile_name().to_string(),
            backend: "rocm".to_string(),
            kv_cache_dtype: info.recommended_kv_cache_dtype().to_string(),
            paged_attn_default: info.paged_attn_default(),
            recommended_max_seqs: info.recommended_max_seqs(),
            lsa,
            sparse_kv_tier,
            dflash_auto_discover,
            decode_graphs: true,
            chunked_wy_gdn: true,
            qsa_sparse_prefill: true,
            effort_loops,
            vulkan: None,
            rocm: Some(RocmHardwareSummary::from_device_info(info)),
            wgpu: None,
            low_vram_gpu: None,
        };
        profile.apply_discrete_vram_tier(info.vram_bytes, info.is_unified_memory());
        profile
    }

    /// Detect the optimal hardware profile from compiled backend features and host platform.
    pub fn detect_host() -> Self {
        let backend = if cfg!(feature = "cuda") {
            "cuda"
        } else if cfg!(feature = "metal") {
            "metal"
        } else if cfg!(feature = "rocm") {
            "rocm"
        } else if cfg!(feature = "vulkan") {
            "vulkan"
        } else if cfg!(feature = "wgpu") {
            "wgpu"
        } else {
            "cpu"
        };
        let sm_cap = std::env::var("CUDA_COMPUTE_CAP")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok());
        Self::for_backend(backend, sm_cap, cfg!(target_os = "ios"))
    }

    /// Pure deterministic profile constructor (unit-tested across all 6 hardware classes).
    pub fn for_backend(backend: &str, cuda_sm_cap: Option<u32>, is_ios: bool) -> Self {
        let lsa = active_lsa_profile();
        let dflash_auto_discover = !dflash_env_disabled();
        let effort_loops = hanzo_engine::recurrence::effort_loops_enabled();
        let sparse_cfg = SparseKvTierConfig::for_backend(backend, cuda_sm_cap, is_ios);
        let sparse_kv_tier = SparseKvTierProfile::from_config(&sparse_cfg);

        match backend {
            "cuda" => {
                let sm = cuda_sm_cap.unwrap_or(121);
                let (profile_name, kv_cache_dtype, recommended_max_seqs) = if sm >= 100 {
                    ("nvidia-blackwell-cuda", "F8E4M3", 16)
                } else if sm >= 89 {
                    ("nvidia-ada-hopper-cuda", "F8E4M3", 16)
                } else {
                    ("nvidia-ampere-cuda", "Auto", 8)
                };
                Self {
                    profile_name: profile_name.to_string(),
                    backend: "cuda".to_string(),
                    kv_cache_dtype: kv_cache_dtype.to_string(),
                    paged_attn_default: true,
                    recommended_max_seqs,
                    lsa,
                    sparse_kv_tier,
                    dflash_auto_discover,
                    decode_graphs: !cuda_graphs_env_disabled(),
                    chunked_wy_gdn: true,
                    qsa_sparse_prefill: true,
                    effort_loops,
                    vulkan: None,
                    rocm: None,
                    wgpu: None,
                    low_vram_gpu: None,
                }
            }
            "metal" if is_ios => Self {
                profile_name: "ios-mobile-metal".to_string(),
                backend: "metal".to_string(),
                kv_cache_dtype: "Auto".to_string(),
                paged_attn_default: true,
                recommended_max_seqs: 2,
                lsa,
                sparse_kv_tier,
                dflash_auto_discover,
                decode_graphs: false,
                chunked_wy_gdn: true,
                qsa_sparse_prefill: true,
                effort_loops,
                vulkan: None,
                rocm: None,
                wgpu: None,
                low_vram_gpu: None,
            },
            "metal" => Self {
                profile_name: "apple-silicon-metal".to_string(),
                backend: "metal".to_string(),
                kv_cache_dtype: "Auto".to_string(),
                paged_attn_default: true,
                recommended_max_seqs: 8,
                lsa,
                sparse_kv_tier,
                dflash_auto_discover,
                decode_graphs: !metal_graphs_env_disabled(),
                chunked_wy_gdn: true,
                qsa_sparse_prefill: true,
                effort_loops,
                vulkan: None,
                rocm: None,
                wgpu: None,
                low_vram_gpu: None,
            },
            "rocm" => Self {
                profile_name: "amd-strix-halo-rocm".to_string(),
                backend: "rocm".to_string(),
                kv_cache_dtype: "Auto".to_string(),
                paged_attn_default: true,
                recommended_max_seqs: 16,
                lsa,
                sparse_kv_tier,
                dflash_auto_discover,
                decode_graphs: true,
                chunked_wy_gdn: true,
                qsa_sparse_prefill: true,
                effort_loops,
                vulkan: None,
                rocm: None,
                wgpu: None,
                low_vram_gpu: None,
            },
            "vulkan" => Self {
                // Without a probed Vulkan adapter (e.g. fallback or compile-time host check),
                // never mislabel arbitrary Vulkan GPUs (ARM Mali, Qualcomm Adreno, AMD, etc.)
                // as Intel Arc Xe2.
                profile_name: "vulkan-generic".to_string(),
                backend: "vulkan".to_string(),
                kv_cache_dtype: "Auto".to_string(),
                paged_attn_default: true,
                recommended_max_seqs: 8,
                lsa,
                sparse_kv_tier,
                dflash_auto_discover,
                decode_graphs: !vulkan_graphs_env_disabled(),
                chunked_wy_gdn: true,
                qsa_sparse_prefill: true,
                effort_loops,
                vulkan: None,
                rocm: None,
                wgpu: None,
                low_vram_gpu: None,
            },
            "wgpu" => Self {
                // Generic wgpu fallback without a probed adapter: bounded concurrency, eager
                // attention, and never forces CUDA/ROCm/Metal-only graphs or flash-attn flags.
                profile_name: "wgpu-generic".to_string(),
                backend: "wgpu".to_string(),
                kv_cache_dtype: "Auto".to_string(),
                paged_attn_default: false,
                recommended_max_seqs: 4,
                lsa,
                sparse_kv_tier,
                dflash_auto_discover,
                decode_graphs: false,
                chunked_wy_gdn: true,
                qsa_sparse_prefill: true,
                effort_loops,
                vulkan: None,
                rocm: None,
                wgpu: None,
                low_vram_gpu: None,
            },
            _ => Self {
                profile_name: "cpu-portable".to_string(),
                backend: "cpu".to_string(),
                kv_cache_dtype: "Auto".to_string(),
                paged_attn_default: false,
                recommended_max_seqs: 4,
                lsa,
                sparse_kv_tier,
                dflash_auto_discover,
                decode_graphs: false,
                chunked_wy_gdn: false,
                qsa_sparse_prefill: false,
                effort_loops,
                vulkan: None,
                rocm: None,
                wgpu: None,
                low_vram_gpu: None,
            },
        }
    }

    /// Resolve the effective [`PagedCacheType`] for this hardware profile and workload:
    /// 1. Explicit non-`Auto` CLI/API `requested` (`--pa-cache-type q4|q3|fp8|int8`) always wins.
    /// 2. Explicit `ENGINE_KV_CACHE_DTYPE` / `HANZO_KV_CACHE_DTYPE` env override wins next.
    /// 3. Zero-config auto-selection for high-concurrency / long-context workloads:
    ///    - `total_tokens >= 1M` (e.g. multi-session 512K+ or 1M+ aggregate) -> `Q3` (3-bit Polar/TurboQuant)
    ///    - `context_len >= 128K` or `total_tokens >= 256K` -> `Q4` (4-bit RHT + group-64 LM4)
    ///    - Otherwise preserves `Auto` (full precision / backend default).
    pub fn resolve_kv_cache_type(
        &self,
        requested: PagedCacheType,
        target_context_len: Option<usize>,
        max_seqs: usize,
    ) -> PagedCacheType {
        self.resolve_kv_cache_type_with_headroom(
            requested,
            kv_cache_dtype_env_override(),
            target_context_len,
            max_seqs,
            None,
        )
    }

    /// Headroom-aware variant of [`Self::resolve_kv_cache_type`]: when unified-memory headroom
    /// after primary weights + overhead + `infra_reserve` is tight (`< 8 GiB`), automatically
    /// promotes `Auto` KV cache to 4-bit `Q4` so bare `hanzo-engine serve -m <model>` fits
    /// without `--pa-cache-type` or `ENGINE_KV_CACHE_DTYPE`.
    pub fn resolve_kv_cache_type_for_headroom(
        &self,
        requested: PagedCacheType,
        target_context_len: Option<usize>,
        max_seqs: usize,
        available_headroom_bytes: Option<usize>,
    ) -> PagedCacheType {
        self.resolve_kv_cache_type_with_headroom(
            requested,
            kv_cache_dtype_env_override(),
            target_context_len,
            max_seqs,
            available_headroom_bytes,
        )
    }

    /// Resolve effective concurrent sequence limit without requiring `--max-seqs`:
    /// - Explicit `--max-seqs N` (`Some(n)`) always wins (`n.max(1)`).
    /// - Otherwise starts from the hardware profile's `recommended_max_seqs` and clamps cleanly
    ///   on tight unified-memory hosts (`< 8 GiB` headroom -> `<= 4`, `< 16 GiB` -> `<= 8`).
    pub fn resolve_max_seqs(
        &self,
        explicit: Option<usize>,
        available_headroom_bytes: Option<usize>,
    ) -> usize {
        if let Some(n) = explicit {
            return n.max(1);
        }
        let base = self.recommended_max_seqs.max(1);
        match available_headroom_bytes {
            Some(h) if h < TIGHT_UNIFIED_HEADROOM_BYTES => base.min(4),
            Some(h) if h < MODERATE_UNIFIED_HEADROOM_BYTES => base.min(8),
            _ => base,
        }
    }

    /// Record the KV cache type the engine will actually use, so the startup banner
    /// and `/observe` report it instead of the hardware recommendation. Below the
    /// Q4/Q3 tiers `resolve_kv_cache_type` returns `Auto` (full precision), while
    /// `kv_cache_dtype` may still hold the profile's recommendation (`F8E4M3` on
    /// sm >= 89).
    pub fn set_effective_kv_cache_type(&mut self, effective: PagedCacheType) {
        self.kv_cache_dtype = kv_cache_type_label(effective).to_string();
    }

    /// Record the resolved `max_seqs` so startup logs and `/health` reflect the active limit.
    pub fn set_effective_max_seqs(&mut self, max_seqs: usize) {
        self.recommended_max_seqs = max_seqs.max(1);
    }

    /// Record whether DFlash 2 was actually attached.
    pub fn set_effective_dflash_auto(&mut self, enabled: bool) {
        self.dflash_auto_discover = enabled;
    }

    /// Deterministic testable core of [`Self::resolve_kv_cache_type`].
    pub fn resolve_kv_cache_type_with_env(
        &self,
        requested: PagedCacheType,
        env_override: Option<PagedCacheType>,
        target_context_len: Option<usize>,
        max_seqs: usize,
    ) -> PagedCacheType {
        self.resolve_kv_cache_type_with_headroom(
            requested,
            env_override,
            target_context_len,
            max_seqs,
            None,
        )
    }

    /// Deterministic testable core of [`Self::resolve_kv_cache_type_for_headroom`].
    pub fn resolve_kv_cache_type_with_headroom(
        &self,
        requested: PagedCacheType,
        env_override: Option<PagedCacheType>,
        target_context_len: Option<usize>,
        max_seqs: usize,
        available_headroom_bytes: Option<usize>,
    ) -> PagedCacheType {
        if requested != PagedCacheType::Auto {
            return requested;
        }
        if let Some(ov) = env_override {
            return ov;
        }
        let ctx = target_context_len.unwrap_or(0);
        let seqs = max_seqs.max(1);
        let total_tokens = ctx.saturating_mul(seqs);

        if ctx >= 524_288 && seqs >= 2 || total_tokens >= DEFAULT_AUTO_Q3_TOTAL_TOKENS {
            return PagedCacheType::Q3;
        }
        if ctx >= DEFAULT_AUTO_Q4_CONTEXT_LEN || total_tokens >= DEFAULT_AUTO_Q4_TOTAL_TOKENS {
            return PagedCacheType::Q4;
        }
        if available_headroom_bytes.is_some_and(|h| h < TIGHT_UNIFIED_HEADROOM_BYTES) {
            return PagedCacheType::Q4;
        }
        if self.low_vram_gpu.is_some() {
            return PagedCacheType::Q4;
        }
        PagedCacheType::Auto
    }

    /// Install the zero-config [`SparseKvTierConfig`] resolved for this hardware profile into
    /// the engine-wide active config slot (unless explicitly opted out via
    /// `ENGINE_SPARSE_KV_TIER=0`), and auto-activate `< 8 GiB` / `< 4 GiB` Zen 8 host-embedding
    /// + bounded hot-expert LRU caching when a low-VRAM discrete GPU is detected.
    pub fn apply_runtime_defaults(&self, device: &Device) {
        self.apply_sparse_kv_defaults(device);
        self.record_active_profile(device);
    }

    pub(crate) fn apply_sparse_kv_defaults(&self, device: &Device) {
        let cfg = if let Some(wgpu) = &self.wgpu {
            SparseKvTierConfig::for_wgpu_tier(
                wgpu.memory_tier,
                wgpu.unified_memory,
                wgpu.vram_mib.saturating_mul(1024 * 1024),
            )
        } else {
            let sm_cap = hanzo_engine::cuda_device_compute_cap(device).or_else(|| {
                std::env::var("CUDA_COMPUTE_CAP")
                    .ok()
                    .and_then(|v| v.trim().parse::<u32>().ok())
            });
            SparseKvTierConfig::for_backend(&self.backend, sm_cap, cfg!(target_os = "ios"))
        };
        SparseKvTierConfig::set_global(cfg);
        if let Some(low) = &self.low_vram_gpu {
            hanzo_engine::set_host_embed_tokens(low.embed_on_host);
            let cap_bytes = low.vram_cap_mib.saturating_mul(1024 * 1024);
            if hanzo_engine::vram_budget_bytes().is_none() && cap_bytes > 0 {
                hanzo_engine::set_vram_budget_bytes(Some(cap_bytes));
            }
            if !hanzo_ml::quantized::expert_stream::enabled() {
                hanzo_ml::quantized::expert_stream::set_enabled(true);
            }
            if hanzo_ml::quantized::expert_stream::budget_bytes().is_none() {
                let cache_bytes = low
                    .hot_expert_cache_mib
                    .min(low.vram_cap_mib)
                    .saturating_mul(1024 * 1024);
                if cache_bytes > 0 {
                    hanzo_ml::quantized::expert_stream::set_budget_bytes(Some(cache_bytes));
                } else if cap_bytes > 0 {
                    hanzo_ml::quantized::expert_stream::set_budget_bytes(Some(1));
                }
                hanzo_ml::quantized::expert_stream::set_adaptive_memory(true);
                hanzo_ml::quantized::expert_stream::set_no_page_cache(true);
            }
        }
    }

    /// Publish the final configuration to health after loading the selected drafter.
    pub(crate) fn record_active_profile(&self, device: &Device) {
        ACTIVE_PROFILES
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(device.location(), self.clone());
    }

    /// Log a concise one-line startup banner summarizing all active zero-env-var optimizations.
    pub fn log_startup(&self) {
        if let Some(rocm) = &self.rocm {
            info!(
                "AutoHardwareProfile [{}] backend={} arch={}({}) vram_mib={} unified={} wave={} \
                 fp8_mfma_ready={} mxfp4_mfma_ready={} kv_cache={} max_ctx={} paged_attn_default={} \
                 max_seqs={} lsa={}(min_seq={},k={},p={}) dflash_auto={} graphs={} chunked_wy={} \
                 qsa_sparse={} effort_loops={}",
                self.profile_name,
                self.backend,
                rocm.gcn_arch,
                rocm.arch_family,
                rocm.vram_mib,
                rocm.unified_memory,
                rocm.wavefront_size,
                rocm.fp8_mfma_ready,
                rocm.mxfp4_mfma_ready,
                self.kv_cache_dtype,
                rocm.recommended_max_context_len,
                self.paged_attn_default,
                self.recommended_max_seqs,
                self.lsa.enabled,
                self.lsa.min_seq_len,
                self.lsa.top_k,
                self.lsa.top_p,
                self.dflash_auto_discover,
                self.decode_graphs,
                self.chunked_wy_gdn,
                self.qsa_sparse_prefill,
                self.effort_loops,
            );
            return;
        }
        if let Some(vk) = &self.vulkan {
            info!(
                "AutoHardwareProfile [{}] backend={} arch={} vram_mib={} unified={} sg={} coopmat={} \
                 kv_cache={} paged_attn_default={} max_seqs={} lsa={}(min_seq={},k={},p={}) \
                 dflash_auto={} graphs={} chunked_wy={} qsa_sparse={} effort_loops={}",
                self.profile_name,
                self.backend,
                vk.architecture,
                vk.vram_mib,
                vk.unified_memory,
                vk.subgroup_size,
                vk.matrix_core_dtype,
                self.kv_cache_dtype,
                self.paged_attn_default,
                self.recommended_max_seqs,
                self.lsa.enabled,
                self.lsa.min_seq_len,
                self.lsa.top_k,
                self.lsa.top_p,
                self.dflash_auto_discover,
                self.decode_graphs,
                self.chunked_wy_gdn,
                self.qsa_sparse_prefill,
                self.effort_loops,
            );
            return;
        }
        if let Some(wgpu) = &self.wgpu {
            info!(
                "AutoHardwareProfile [{}] backend={} gfx={} adapter=\"{}\" tier={} vram_mib={} \
                 unified={} shader_f16={} prefill_chunk={} kv_cache={} paged_attn_default={} \
                 max_seqs={} lsa={}(min_seq={},k={},p={}) dflash_auto={} graphs={} chunked_wy={} \
                 qsa_sparse={} effort_loops={}",
                self.profile_name,
                self.backend,
                wgpu.graphics_backend,
                wgpu.adapter_name,
                wgpu.memory_tier.as_str(),
                wgpu.vram_mib,
                wgpu.unified_memory,
                wgpu.shader_f16,
                wgpu.recommended_prefill_chunk,
                self.kv_cache_dtype,
                self.paged_attn_default,
                self.recommended_max_seqs,
                self.lsa.enabled,
                self.lsa.min_seq_len,
                self.lsa.top_k,
                self.lsa.top_p,
                self.dflash_auto_discover,
                self.decode_graphs,
                self.chunked_wy_gdn,
                self.qsa_sparse_prefill,
                self.effort_loops,
            );
            return;
        }
        info!(
            "AutoHardwareProfile [{}] backend={} kv_cache={} paged_attn_default={} max_seqs={} \
             lsa={}(min_seq={},k={},p={}) sparse_kv_tier={}(page={},hot={},idle_flex_ms={},radix={}) \
             dflash_auto={} graphs={} chunked_wy={} qsa_sparse={} effort_loops={}",
            self.profile_name,
            self.backend,
            self.kv_cache_dtype,
            self.paged_attn_default,
            self.recommended_max_seqs,
            self.lsa.enabled,
            self.lsa.min_seq_len,
            self.lsa.top_k,
            self.lsa.top_p,
            self.sparse_kv_tier.enabled,
            self.sparse_kv_tier.page_size,
            self.sparse_kv_tier.hot_pages_per_session,
            self.sparse_kv_tier.idle_flex_threshold_ms,
            self.sparse_kv_tier.radix_prefix_sharing,
            self.dflash_auto_discover,
            self.decode_graphs,
            self.chunked_wy_gdn,
            self.qsa_sparse_prefill,
            self.effort_loops,
        );
    }
}

#[cfg(test)]
mod tests;
