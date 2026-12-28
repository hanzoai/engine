/// This is the lower-level manager of the cache. It manages swapping and copying the blocks and
/// actually allocates the KV cache for the CPU and GPU. It is used by the LLMEngine to execute
/// operations issued by the scheduler.
mod attention_backend;
/// Content-addressable block hashing for prefix caching (a chain hash per block).
pub mod block_hash;
/// Flat block pool with LRU free list for KV cache block management.
pub mod block_pool;
mod cache_engine;
mod config;
/// Disaggregated prefill/decode KV block snapshot export & hydration (`HZHS` v1).
pub mod disagg_snapshot;
/// Encoder output cache for multimodal models (vision/audio encoder outputs).
pub mod encoder_cache;
/// KV Cache Manager: high-level block allocation, prefix cache lookups, per-request tracking.
pub mod kv_cache_manager;
#[cfg(test)]
mod kv_isolation;
pub(crate) mod layers;
mod scheduler;
pub const _PAD_SLOT_ID: i64 = -1;

pub(crate) use attention_backend::supports_flashinfer_fp8_kv_for_model;
pub use attention_backend::AttentionBackendKind;
#[cfg(any(
    all(feature = "cuda", target_family = "unix"),
    feature = "metal",
    feature = "rocm",
    feature = "vulkan"
))]
pub use attention_backend::{
    FLASHINFER_DECODE_MAX_HEAD_SIZE, STANDARD_PAGED_ATTENTION_MAX_HEAD_SIZE,
};
#[cfg(all(feature = "cuda", target_family = "unix"))]
pub use attention_backend::{
    FLASHINFER_PREFILL_MAX_HEAD_SIZE, FLASHINFER_TENSOR_CORE_DECODE_ENABLED,
    FLASHINFER_TENSOR_CORE_DECODE_MAX_HEAD_SIZE,
};
pub(crate) use cache_engine::KV_GENERATION;
pub use cache_engine::{CacheConfig, CacheEngine, PagedCacheType, STARTING_KV_TOKENS};
pub use config::{IndexEntries, KvCacheLayout, KvLayers, ModelConfigLike, ModelConfigMetadata};
pub use disagg_snapshot::{
    allocate_and_import_paged_kv_blocks, export_paged_kv_blocks, import_paged_kv_blocks,
    ml_dtype_to_state_dtype, tensor_from_le_bytes, tensor_to_le_bytes,
};
use hanzo_ml::{DType, Device};
pub use kv_cache_manager::KVCacheManager;
pub use layers::PagedAttention;
pub use scheduler::{
    PagedAttentionScheduler, PagedAttentionSchedulerConfig, PagedAttentionSchedulerOutput,
};

use crate::MemoryUsage;
use tracing::info;

pub const DEFAULT_PAGED_ATTENTION_BLOCK_SIZE: usize = 32;

/// Parse `ENGINE_KV_CACHE_DTYPE` / `HANZO_KV_CACHE_DTYPE` (`bf16`/`fp8`/`q8_0`/`int8`/`auto`, plus
/// `q4`/`q3`) into a [`PagedCacheType`], returning `None` on empty or unrecognized input.
pub fn parse_kv_cache_dtype_env(raw: Option<&str>) -> Option<PagedCacheType> {
    let trimmed = raw?.trim();
    if trimmed.is_empty() {
        return None;
    }
    trimmed.parse::<PagedCacheType>().ok()
}

fn resolve_kv_cache_dtype_from_raw(requested: PagedCacheType, raw: Option<&str>) -> PagedCacheType {
    if !matches!(requested, PagedCacheType::Auto) {
        return requested;
    }
    parse_kv_cache_dtype_env(raw).unwrap_or(PagedCacheType::Auto)
}

/// Resolve the effective [`PagedCacheType`]: any explicit non-`Auto` value always wins; when
/// `PagedCacheType::Auto`, honors `ENGINE_KV_CACHE_DTYPE` (fallback `HANZO_KV_CACHE_DTYPE`).
pub fn resolve_kv_cache_dtype(requested: PagedCacheType) -> PagedCacheType {
    if !matches!(requested, PagedCacheType::Auto) {
        return requested;
    }
    let raw = crate::engine_env_var("ENGINE_KV_CACHE_DTYPE", "HANZO_KV_CACHE_DTYPE").ok();
    resolve_kv_cache_dtype_from_raw(requested, raw.as_deref())
}

/// Parse `ENGINE_PAGED_BLOCK_SIZE` / `HANZO_PAGED_BLOCK_SIZE`, accepting valid power-of-two block
/// sizes (`8 | 16 | 32 | 64`) and returning `None` on invalid values.
pub fn parse_paged_block_size_env(raw: Option<&str>) -> Option<usize> {
    let v = raw?.trim().parse::<usize>().ok()?;
    matches!(v, 8 | 16 | 32 | 64).then_some(v)
}

fn resolve_paged_block_size_env_opt() -> Option<usize> {
    let raw = crate::engine_env_var("ENGINE_PAGED_BLOCK_SIZE", "HANZO_PAGED_BLOCK_SIZE").ok();
    parse_paged_block_size_env(raw.as_deref())
}

/// Resolve the effective paged-attention block size: an explicit `Some(sz)` always wins; when
/// `None`, honors `ENGINE_PAGED_BLOCK_SIZE` (fallback `HANZO_PAGED_BLOCK_SIZE`, valid power-of-two
/// `8 | 16 | 32 | 64`), defaulting to [`DEFAULT_PAGED_ATTENTION_BLOCK_SIZE`] (`32`).
pub fn resolve_paged_block_size(explicit: Option<usize>) -> usize {
    explicit
        .or_else(resolve_paged_block_size_env_opt)
        .unwrap_or(DEFAULT_PAGED_ATTENTION_BLOCK_SIZE)
}

/// All memory counts in MB. Default for block size is 32.
#[derive(Clone, Copy)]
pub struct PagedAttentionConfig {
    pub(crate) block_size: Option<usize>,
    pub(crate) mem_gpu: MemoryGpuConfig,
    pub(crate) cache_type: PagedCacheType,
}

impl PagedAttentionConfig {
    pub fn new(
        block_size: Option<usize>,
        mem_gpu: MemoryGpuConfig,
        cache_type: PagedCacheType,
    ) -> anyhow::Result<Self> {
        let block_size = block_size.or_else(|| {
            let resolved = resolve_paged_block_size_env_opt()?;
            Some(if SUPPORTED_BLOCK_SIZE.contains(&resolved) {
                resolved
            } else {
                DEFAULT_PAGED_ATTENTION_BLOCK_SIZE
            })
        });
        let cache_type = resolve_kv_cache_dtype(cache_type);
        Ok(Self {
            block_size,
            mem_gpu,
            cache_type,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AttentionImplementation {
    Eager,
    PagedAttention,
}

#[derive(Clone, Copy)]
#[cfg_attr(feature = "pyo3_macros", pyo3::pyclass)]
pub enum MemoryGpuConfig {
    MbAmount(usize),
    Utilization(f32),
    ContextSize(usize),
}

// See `pagedattention.cu` CALL_V1_LAUNCHER_BLOCK_SIZE
const SUPPORTED_BLOCK_SIZE: &[usize] = &[8, 16, 32];

const SIZE_IN_MB: usize = 1024 * 1024;

#[cfg(test)]
macro_rules! ctxt_to_blocks {
    ($context_len:expr, $dtype_size:expr, $block_size:expr, $config:expr) => {
        $context_len * $dtype_size * $config.kv_cache_elements_per_token()
    };
}

/// What a unified-memory plan is asked to size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KvRequest {
    /// The automatic path: the working set (`demand` tokens), at least one context (`floor`
    /// tokens), within what fits.
    Auto { demand: usize, floor: usize },
    /// An explicit context of this many tokens: it fits or it is an error.
    Tokens(usize),
    /// An explicit KV budget in bytes: it fits or it is an error.
    Bytes(usize),
}

/// The KV cache bytes a unified-memory device gives the paged cache. The ceiling is the device's
/// budget (`IGPU_MEMORY_FRACTION` of physical RAM, already applied by [`MemoryUsage`]); charged
/// against it are the weights, the fixed non-KV memory (recurrent states, prefix snapshots,
/// activations, runtime) and the KV. There is no second reserve on top of the fraction. An
/// explicit request that does not fit is an error naming the shortfall, never a silent cap.
pub(crate) fn plan_unified(
    ceiling: usize,
    weights: usize,
    fixed: usize,
    request: KvRequest,
    per_token: usize,
) -> anyhow::Result<usize> {
    const GIB: f64 = (1u64 << 30) as f64;
    let room = ceiling as i128 - weights as i128 - fixed as i128;
    let short = |need: usize| {
        anyhow::anyhow!(
            "unified memory: {:.2} GiB of KV does not fit; the {:.2} GiB ceiling holds {:.2} GiB of weights and {:.2} GiB fixed, {:.2} GiB short (raise IGPU_MEMORY_FRACTION or ask for less)",
            need as f64 / GIB,
            ceiling as f64 / GIB,
            weights as f64 / GIB,
            fixed as f64 / GIB,
            (need as i128 - room) as f64 / GIB,
        )
    };
    let need = match request {
        KvRequest::Tokens(t) => t * per_token,
        KvRequest::Bytes(b) => b,
        KvRequest::Auto { demand, floor } => {
            let room_bytes = room.max(0) as usize;
            let want = (demand * per_token).min(room_bytes).max(floor * per_token);
            if (want as i128) > room {
                return Err(short(want));
            }
            return Ok(want);
        }
    };
    // The cache takes its memory as it is used, so only its start has to fit now.
    let now = need.min(STARTING_KV_TOKENS * per_token);
    if (now as i128) > room {
        return Err(short(now));
    }
    Ok(need)
}

/// Memory values are in MBs or a percentage in [0,1]. Specify block size or the default is 32.
///
/// `model_weight_size_in_bytes`: total model weight footprint. When provided, the per-device
/// share (divided by number of devices for tensor parallelism) is subtracted from the KV cache
/// memory budget. Pass `Some(total_model_size_in_bytes)` when calling **before** model loading
/// (e.g. during device mapping) so the KV cache estimate reflects memory that will actually
/// remain after the weights are loaded. Post-loading callers should pass `None` since
/// `get_memory_available()` already reflects the loaded model.
///
/// `max_num_tokens`: on UNIFIED-memory devices (Metal, ROCm/Vulkan APUs, integrated/coherent
/// CUDA), caps the KV cache to this many tokens = the actual concurrent working set
/// (`max_seq_len * max_batch_size` = context * concurrency). Unlike discrete VRAM where unused
/// memory is otherwise wasted, wired KV buffers here compete with the model, OS, and compute for
/// one shared physical pool, so KV is sized to DEMAND, not capacity -- more concurrent
/// sessions/agents raise `max_batch_size` and grow KV automatically, always bounded by the
/// post-model/OS-reserve ceiling. On discrete CUDA this is ignored. Falls back to one context.
/// Resolves `PagedCacheType::Auto` using the hardware memory budget: constrained Vulkan devices
/// (`<= 16.5 GiB`, e.g. 16 GB unified-memory consoles/laptops or 8–12 GB discrete GPUs) auto-select
/// `Int8` KV cache out of the box without any env vars or manual config flags.
pub(crate) fn resolve_cache_type_for_budget(
    requested: PagedCacheType,
    is_vulkan: bool,
    total_vram_gib: f64,
) -> PagedCacheType {
    if matches!(requested, PagedCacheType::Auto) && is_vulkan {
        crate::kv_cache::KvPhasePolicy::recommended_for_vulkan_budget(total_vram_gib)
            .paged_cache_type_for_decode(0)
    } else {
        requested
    }
}

#[allow(clippy::too_many_arguments)]
pub fn calculate_cache_config(
    mem_gpu: MemoryGpuConfig,
    block_size: Option<usize>,
    dtype: DType,
    cache_type: PagedCacheType,
    config: &dyn ModelConfigLike,
    device: &Device,
    layer_devices: &[Option<Device>],
    silent: bool,
    model_weight_size_in_bytes: Option<usize>,
    max_num_tokens: Option<usize>,
) -> anyhow::Result<CacheConfig> {
    let block_size = match block_size {
        Some(explicit) => {
            if !SUPPORTED_BLOCK_SIZE.contains(&explicit) {
                anyhow::bail!("Block size must be in {SUPPORTED_BLOCK_SIZE:?}, got {explicit}");
            }
            explicit
        }
        None => {
            let resolved = resolve_paged_block_size(None);
            if SUPPORTED_BLOCK_SIZE.contains(&resolved) {
                resolved
            } else {
                DEFAULT_PAGED_ATTENTION_BLOCK_SIZE
            }
        }
    };
    if config.kv_layers().is_empty() {
        anyhow::bail!("Model has no layer that holds a KV cache; disable PagedAttention.");
    }
    let env_kv_raw = crate::engine_env_var("ENGINE_KV_CACHE_DTYPE", "HANZO_KV_CACHE_DTYPE").ok();
    let explicit_bf16_env = matches!(cache_type, PagedCacheType::Auto)
        && env_kv_raw
            .as_deref()
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("bf16"));
    let cache_type = resolve_kv_cache_dtype_from_raw(cache_type, env_kv_raw.as_deref());
    let cache_type = if matches!(cache_type, PagedCacheType::Auto)
        && !explicit_bf16_env
        && device.is_vulkan()
    {
        let total_gib = MemoryUsage
            .query(device)
            .map(|m| m.total() as f64 / (1024.0 * 1024.0 * 1024.0))
            .unwrap_or(f64::INFINITY);
        let resolved = resolve_cache_type_for_budget(cache_type, true, total_gib);
        if !matches!(resolved, PagedCacheType::Auto) && !silent {
            info!(
                "Vulkan memory budget {total_gib:.1} GiB <= 16.5 GiB: auto-selected {resolved:?} KV cache."
            );
        }
        resolved
    } else {
        cache_type
    };
    let act_dtype = dtype;
    let dtype = cache_type.to_dtype(act_dtype);
    let per_token_bytes = cache_type.bytes_per_token(config, act_dtype);
    if per_token_bytes == 0 {
        anyhow::bail!("Model KV cache bytes per token is 0; disable PagedAttention.");
    }

    // For tensor parallelism, each device holds a fraction of the model weights. Approximate it like this.
    let num_devices = layer_devices.len().max(1);
    let model_weight_per_device_mb =
        model_weight_size_in_bytes.unwrap_or(0) / num_devices / SIZE_IN_MB;

    // A budget the caller named is an instruction, not a hint: the demand floor below applies only
    // to the automatic path.
    let mem_gpu_request = mem_gpu;

    let mut min_mem_gpu = usize::MAX;
    for dev in layer_devices {
        let device = dev.as_ref().unwrap_or(device);

        #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
        let mem_gpu = match mem_gpu {
            MemoryGpuConfig::MbAmount(v) => v,
            MemoryGpuConfig::Utilization(f) => {
                let mem = MemoryUsage.query(device)?;
                let total = mem.total() as f32 / SIZE_IN_MB as f32;
                if model_weight_size_in_bytes.is_some() {
                    // Pre-loading: compute budget from total memory and known model size.
                    (total * f - model_weight_per_device_mb as f32).max(0.0) as usize
                } else {
                    let used = (mem.total() - mem.available()) as f32 / SIZE_IN_MB as f32;
                    (total * f - used).max(0.0) as usize
                }
            }
            MemoryGpuConfig::ContextSize(toks) => {
                // ContextSize is demand-driven (bytes needed for N tokens), not a memory budget, so model weight does not apply here.
                (toks * per_token_bytes) / SIZE_IN_MB
            }
        };
        min_mem_gpu = min_mem_gpu.min(mem_gpu);
    }

    // Unified-memory devices share physical RAM with the OS/CPU, so KV-cache wired buffers compete
    // for it: grabbing ~90% (the discrete-VRAM default) hangs or thrashes the allocation
    // (ROCm/WSL: an 88 GB alloc never returns; the Grace-Blackwell GB10 over-commits its 128 GB
    // unified pool). Cap KV to the model context instead. This covers Metal, the ROCm/Vulkan APUs,
    // AND integrated/coherent CUDA -- `is_integrated_gpu` reads CU_DEVICE_ATTRIBUTE_INTEGRATED, which
    // is 1 on Jetson and Grace-class parts (GB10/GH200). Discrete-VRAM CUDA keeps the ~90% path
    // (unused VRAM is otherwise wasted, so max request concurrency is the right default there).
    // `is_integrated_gpu` covers Metal, integrated/coherent CUDA (GB10/GH200/Jetson), AND
    // integrated/unified Vulkan iGPUs/APUs (Core Ultra Xe2/Xe3, AMD 8060S) while keeping discrete
    // Vulkan VRAM cards (Intel Arc B580 12GB, Arc Pro B50 16GB, Arc Pro B60 24GB) on the discrete
    // VRAM path.
    #[allow(unused_mut, unused_variables)]
    let mut mem_gpu = min_mem_gpu;
    // `is_integrated_gpu` distinguishes unified-memory ROCm APUs (MI300A, Strix Halo gfx1151)
    // from discrete Instinct HBM cards (MI210/MI250X/MI300X/MI325X/MI350X/MI355X) and discrete
    // Radeon cards so discrete HBM stays on the discrete-VRAM allocation path.
    let unified_memory = crate::utils::normal::is_integrated_gpu(device);
    // `is_integrated_gpu` accurately distinguishes unified APUs/iGPUs (Metal, CUDA GB10/GH200,
    // ROCm MI300A & Strix Halo, Vulkan Core Ultra Xe2/Xe3 & AMD 8060S) from discrete HBM/VRAM GPUs.
    if unified_memory {
        // One pool holds the weights, the fixed working set and the KV, so the KV is planned
        // against the device budget (the fraction), sized to demand on the automatic path.
        let per_token = per_token_bytes;
        let mem = MemoryUsage.query(device)?;
        let (ceiling, weights) = match model_weight_size_in_bytes {
            Some(w) => (mem.total(), w / num_devices),
            // After loading, what is allocated already holds the weights.
            None => (mem.available(), 0),
        };
        let request = match mem_gpu_request {
            MemoryGpuConfig::ContextSize(t) => KvRequest::Tokens(t),
            MemoryGpuConfig::MbAmount(mb) => KvRequest::Bytes(mb * SIZE_IN_MB),
            MemoryGpuConfig::Utilization(_) => KvRequest::Auto {
                demand: max_num_tokens
                    .unwrap_or(config.max_seq_len())
                    .max(config.max_seq_len()),
                floor: max_num_tokens.map_or(config.max_seq_len(), |m| m.min(config.max_seq_len())),
            },
        };
        let kv = plan_unified(ceiling, weights, 0, request, per_token)?;
        let target = kv / SIZE_IN_MB;
        if target != mem_gpu && !silent {
            info!(
                "Unified memory: KV cache {} MB -> {} MB ({} max-context sequences).",
                mem_gpu,
                target,
                (kv / (per_token * config.max_seq_len()).max(1)).max(1),
            );
        }
        mem_gpu = target;
    }

    let num_gpu_blocks = (mem_gpu * SIZE_IN_MB) / (block_size * per_token_bytes);
    if num_gpu_blocks == 0 {
        anyhow::bail!("Num GPU blocks is 0. This means there is not enough memory. Either reduce the memory amount/utilization/context size or disable PagedAttention.");
    }

    if model_weight_size_in_bytes.is_none() {
        // Post-weight-load actual KV cache allocation: atomically enforce physical-memory
        // admission (never counting swap) and update the process lease BEFORE allocating tensors.
        // The cache starts small; what is taken now is what is admitted now.
        let starting = (STARTING_KV_TOKENS * per_token_bytes).min(mem_gpu * SIZE_IN_MB);
        crate::utils::memory_admission::admit_kv_allocation(device, starting)?;
    }

    if !silent {
        info!("Allocating {mem_gpu} MB for PagedAttention KV cache per GPU");
        info!("PagedAttention KV cache type is {cache_type:?} (storage {dtype:?}, {per_token_bytes} B/tok)");
        info!("Using PagedAttention with block size {block_size} and {num_gpu_blocks} GPU blocks: available context length is {} tokens", num_gpu_blocks*block_size);
    }
    Ok(CacheConfig {
        block_size,
        num_gpu_blocks,
        cache_type,
        backing: Default::default(),
    })
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
