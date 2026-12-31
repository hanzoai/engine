//! PagedAttention configuration options
//!
//! Unified design replacing the confusing 5-flag system with clear semantics.

use clap::{Args, ValueEnum};
use hanzo_engine::PagedCacheType;
use serde::Deserialize;

/// Cache and attention configuration
#[derive(Args, Clone, Deserialize, Default)]
pub struct CacheOptions {
    #[command(flatten)]
    #[serde(default)]
    pub paged_attn: PagedAttentionOptions,

    /// Device / memory preset (`auto`, `4gb`/`gpu4g` [<=3.5 GiB GPU VRAM + SSD PLE],
    /// `8gb`/`gpu8g` [<=7.25 GiB GPU VRAM + SSD PLE], `nano` [256M SSD], `mobile` [1G SSD],
    /// `mini` [2G SSD], `pro` [8G SSD], `console` [16G UMA], `handheld` [24G UMA], `desktop`;
    /// aliases `ultra`, `laptop`, `workstation`). Overridden by explicit `--mem-budget`.
    #[arg(long = "low-mem", default_value = "auto", value_parser = parse_low_mem_profile)]
    #[serde(default)]
    pub low_mem: LowMemPreset,

    /// Explicit GPU VRAM budget ceiling in GiB (e.g. `7.2` for 8 GB GPU, `3.5` for 4 GB GPU;
    /// minimum `0.5` GiB). Keeps Layer-2 PLE on NVMe SSD (`0 B` GPU VRAM), offloads `token_embd`
    /// to host RAM, and bounds the GPU hot-expert LRU cache strictly inside this cap.
    #[arg(long = "vram-budget-gb", value_parser = parse_vram_budget_gb)]
    #[serde(default, deserialize_with = "deserialize_opt_vram_budget_gb")]
    pub vram_budget_gb: Option<f64>,

    /// Shorthand for the `< 8 GiB` discrete-GPU Zen 8 profile (`<= 7.25 GiB` GPU VRAM, `0 B` PLE
    /// GPU VRAM, host `token_embd`, bounded hot-expert LRU cache, Q4 KV).
    #[arg(long = "zen8-8gb", default_value_t = false)]
    #[serde(default)]
    pub zen8_8gb: bool,

    /// Shorthand for the `< 4 GiB` discrete-GPU Zen 8 profile (`<= 3.50 GiB` GPU VRAM, `0 B` PLE
    /// GPU VRAM, host `token_embd`, bounded hot-expert LRU cache, Q4 KV).
    #[arg(long = "zen8-4gb", default_value_t = false)]
    #[serde(default)]
    pub zen8_4gb: bool,

    /// Explicit expert-cache RAM budget for extreme low-memory MoE streaming (e.g. `256M`, `512M`, `2G`).
    /// Setting this automatically enables disk-streaming routed experts under a bounded LRU cache.
    #[arg(long = "mem-budget", value_parser = parse_byte_size)]
    #[serde(default, deserialize_with = "deserialize_opt_byte_size")]
    pub mem_budget: Option<u64>,

    /// Stream routed MoE expert banks from disk through a bounded cache (auto-enabled by `--mem-budget`).
    #[arg(long = "stream-experts", default_value_t = false)]
    #[serde(default)]
    pub stream_experts: bool,

    /// Eviction/admission policy for streamed MoE expert caches (`w-tinylfu` [default] or `lru`).
    #[arg(long = "expert-cache-policy", default_value = "w-tinylfu", value_enum)]
    #[serde(default)]
    pub expert_cache_policy: ExpertCachePolicyArg,

    /// Disable cross-layer `L+1` predictive router lookahead prefetching when streaming experts.
    #[arg(long = "no-expert-prefetch", default_value_t = false)]
    #[serde(default)]
    pub no_expert_prefetch: bool,

    /// Bypass OS file page cache (`F_NOCACHE` / `MADV_DONTNEED`) for deterministic low-RAM runs & benchmarks.
    #[arg(long = "no-page-cache", default_value_t = false)]
    #[serde(default)]
    pub no_page_cache: bool,

    /// Evict model weight files from the OS page cache before load (rootless cold-cache benchmarking).
    #[arg(long = "evict-page-cache", default_value_t = false)]
    #[serde(default)]
    pub evict_page_cache: bool,

    /// Dynamically shrink/grow SSD expert LRU cache under live OS RAM pressure (consumer APUs).
    #[arg(long = "adaptive-memory", default_value_t = false)]
    #[serde(default)]
    pub adaptive_memory: bool,

    /// Execute cold (non-VRAM-resident) MoE experts directly on CPU/mmap with DFlash batched
    /// cross-token deduplication, transferring only `[m, hidden]` outputs over PCIe.
    #[arg(long = "hybrid-cold-cpu", default_value_t = false)]
    #[serde(default)]
    pub hybrid_cold_cpu: bool,

    /// Cauchy-Schwarz bucketed vocabulary head tolerance (`0` = lossless exact greedy/top-k early
    /// exit; `0 < eps <= 0.5` = certified TV-bounded softmax `TV(p_approx, p_exact) <= eps`).
    #[arg(long = "vocab-prune-eps", value_parser = parse_vocab_prune_eps)]
    #[serde(default)]
    pub vocab_prune_eps: Option<f32>,
}

impl CacheOptions {
    /// Apply low-memory expert streaming, `< 8 GiB` / `< 4 GiB` discrete-GPU Zen 8 VRAM budget,
    /// page-cache, and vocab-head pruning flags.
    pub fn apply_low_memory_settings(&self) {
        self.low_mem.into_ml().apply();
        let explicit_cap_bytes = self.vram_budget_gb.and_then(|gb| {
            if gb.is_finite() && gb >= MIN_VRAM_BUDGET_GB {
                let b = (gb * (hanzo_engine::zen8_vram_budget::GIB as f64)) as u64;
                (b > 0).then_some(b)
            } else {
                None
            }
        });
        let low_vram_tier = if self.zen8_4gb || matches!(self.low_mem, LowMemPreset::Gpu4g) {
            Some(hanzo_engine::GpuVramTier::Gpu4g)
        } else if self.zen8_8gb || matches!(self.low_mem, LowMemPreset::Gpu8g) {
            Some(hanzo_engine::GpuVramTier::Gpu8g)
        } else {
            explicit_cap_bytes
                .map(hanzo_engine::GpuVramTier::from_vram_budget_bytes)
                .filter(|t| t.is_low_vram())
        };
        if let Some(tier) = low_vram_tier {
            hanzo_engine::apply_low_vram_preset(tier, explicit_cap_bytes);
        } else if let Some(cap) = explicit_cap_bytes {
            hanzo_engine::set_vram_budget_bytes(Some(cap));
        }
        if self.no_page_cache {
            hanzo_ml::quantized::expert_stream::set_no_page_cache(true);
        }
        if self.evict_page_cache {
            hanzo_ml::quantized::expert_stream::set_evict_page_cache(true);
        }
        if self.adaptive_memory {
            hanzo_ml::quantized::expert_stream::set_adaptive_memory(true);
            hanzo_ml::quantized::expert_stream::set_enabled(true);
        }
        if let Some(bytes) = self.mem_budget {
            hanzo_ml::quantized::expert_stream::set_budget_bytes(Some(bytes));
            hanzo_ml::quantized::expert_stream::set_enabled(true);
            hanzo_engine::set_expert_cache_budget_bytes(Some(bytes));
        } else if self.stream_experts {
            hanzo_ml::quantized::expert_stream::set_enabled(true);
        }
        hanzo_engine::set_expert_cache_policy(self.expert_cache_policy.into_engine());
        hanzo_engine::set_expert_prefetch_enabled(!self.no_expert_prefetch);
        if self.hybrid_cold_cpu {
            hanzo_engine::set_hybrid_cold_cpu(true);
        }
        hanzo_engine::set_vocab_prune_eps(self.vocab_prune_eps);
    }
}

/// CLI / config selector for streamed MoE expert cache policy.
#[derive(Clone, Copy, Debug, ValueEnum, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ExpertCachePolicyArg {
    /// Zipf-aware W-TinyLFU + SLRU (Probation ~20% / Protected ~80% + 4-bit CMS with aging).
    #[default]
    #[value(name = "w-tinylfu", alias = "w-tiny-lfu", alias = "wtinylfu", alias = "slru")]
    #[serde(rename = "w-tinylfu", alias = "w-tiny-lfu", alias = "wtinylfu", alias = "slru")]
    WTinyLfu,
    /// Classic single-queue LRU eviction baseline.
    Lru,
}

impl ExpertCachePolicyArg {
    pub const fn into_engine(self) -> hanzo_engine::ExpertCachePolicy {
        match self {
            Self::WTinyLfu => hanzo_engine::ExpertCachePolicy::WTinyLfu,
            Self::Lru => hanzo_engine::ExpertCachePolicy::Lru,
        }
    }
}

/// Minimum allowed `--vram-budget-gb` value (`0.5 GiB`) so float-to-byte conversion can never
/// truncate to `0` and accidentally disable the VRAM cap.
pub const MIN_VRAM_BUDGET_GB: f64 = 0.5;

pub fn parse_vram_budget_gb(raw: &str) -> Result<f64, String> {
    let v: f64 = raw
        .trim()
        .parse()
        .map_err(|_| format!("invalid --vram-budget-gb `{raw}` (expected positive GiB float)"))?;
    if !v.is_finite() || v < MIN_VRAM_BUDGET_GB || v > 1024.0 {
        return Err(format!(
            "--vram-budget-gb must be finite in [{MIN_VRAM_BUDGET_GB}, 1024.0], got {v}"
        ));
    }
    Ok(v)
}

fn deserialize_opt_vram_budget_gb<'de, D>(deserializer: D) -> Result<Option<f64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    match Option::<f64>::deserialize(deserializer)? {
        None => Ok(None),
        Some(v) if v.is_finite() && (MIN_VRAM_BUDGET_GB..=1024.0).contains(&v) => Ok(Some(v)),
        Some(v) => Err(serde::de::Error::custom(format!(
            "vram_budget_gb must be finite in [{MIN_VRAM_BUDGET_GB}, 1024.0], got {v}"
        ))),
    }
}

pub fn parse_vocab_prune_eps(raw: &str) -> Result<f32, String> {
    let v: f32 = raw
        .trim()
        .parse()
        .map_err(|_| format!("invalid --vocab-prune-eps `{raw}` (expected float in 0.0..=0.5)"))?;
    if !v.is_finite() || !(0.0..=0.5).contains(&v) {
        return Err(format!(
            "--vocab-prune-eps must be finite and in 0.0..=0.5, got {v}"
        ));
    }
    Ok(v)
}

/// Parse human-readable byte sizes (`256M`, `512MiB`, `2G`, `1.5GB`, or raw bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LowMemPreset {
    #[default]
    Auto,
    /// Discrete 4 GiB GPU preset (`<= 3.50 GiB` GPU VRAM, `0 B` PLE GPU VRAM, host `token_embd`).
    #[serde(alias = "4gb", alias = "4g", alias = "zen8-4gb")]
    Gpu4g,
    /// Discrete 8 GiB GPU preset (`<= 7.25 GiB` GPU VRAM, `0 B` PLE GPU VRAM, host `token_embd`).
    #[serde(alias = "8gb", alias = "zen8-8gb")]
    Gpu8g,
    #[serde(alias = "nano")]
    Ultra,
    Mobile,
    #[serde(alias = "mini")]
    Laptop,
    #[serde(alias = "pro")]
    Workstation,
    Console,
    Handheld,
    Desktop,
}

impl LowMemPreset {
    pub const fn into_ml(self) -> hanzo_ml::quantized::expert_stream::LowMemoryProfile {
        use hanzo_ml::quantized::expert_stream::LowMemoryProfile;
        match self {
            Self::Auto => LowMemoryProfile::Auto,
            Self::Gpu4g => LowMemoryProfile::Mobile,
            Self::Gpu8g => LowMemoryProfile::Laptop,
            Self::Ultra => LowMemoryProfile::Ultra,
            Self::Mobile => LowMemoryProfile::Mobile,
            Self::Laptop => LowMemoryProfile::Laptop,
            Self::Workstation => LowMemoryProfile::Workstation,
            Self::Console => LowMemoryProfile::Console,
            Self::Handheld => LowMemoryProfile::Handheld,
            Self::Desktop => LowMemoryProfile::Desktop,
        }
    }
}

pub fn parse_low_mem_profile(raw: &str) -> Result<LowMemPreset, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "4gb" | "gpu4g" | "4g" | "4gb-gpu" | "zen8-4gb" => return Ok(LowMemPreset::Gpu4g),
        "8gb" | "gpu8g" | "8gb-gpu" | "zen8-8gb" => return Ok(LowMemPreset::Gpu8g),
        _ => {}
    }
    use hanzo_ml::quantized::expert_stream::LowMemoryProfile;
    Ok(match LowMemoryProfile::parse(raw)? {
        LowMemoryProfile::Auto => LowMemPreset::Auto,
        LowMemoryProfile::Ultra => LowMemPreset::Ultra,
        LowMemoryProfile::Mobile => LowMemPreset::Mobile,
        LowMemoryProfile::Laptop => LowMemPreset::Laptop,
        LowMemoryProfile::Workstation => LowMemPreset::Workstation,
        LowMemoryProfile::Console => LowMemPreset::Console,
        LowMemoryProfile::Handheld => LowMemPreset::Handheld,
        LowMemoryProfile::Desktop => LowMemPreset::Desktop,
    })
}

pub fn parse_byte_size(raw: &str) -> Result<u64, String> {
    let s = raw.trim().to_ascii_uppercase();
    if s.is_empty() {
        return Err("memory budget cannot be empty".into());
    }
    let (num_str, mult): (&str, f64) = if let Some(v) = s.strip_suffix("GIB").or_else(|| s.strip_suffix("GB")).or_else(|| s.strip_suffix('G')) {
        (v, 1024.0 * 1024.0 * 1024.0)
    } else if let Some(v) = s.strip_suffix("MIB").or_else(|| s.strip_suffix("MB")).or_else(|| s.strip_suffix('M')) {
        (v, 1024.0 * 1024.0)
    } else if let Some(v) = s.strip_suffix("KIB").or_else(|| s.strip_suffix("KB")).or_else(|| s.strip_suffix('K')) {
        (v, 1024.0)
    } else if let Some(v) = s.strip_suffix('B') {
        (v, 1.0)
    } else {
        (s.as_str(), 1.0)
    };
    let val: f64 = num_str
        .trim()
        .parse()
        .map_err(|_| format!("invalid byte size `{raw}` (expected e.g. `256M`, `2G`)"))?;
    if !val.is_finite() || val <= 0.0 {
        return Err(format!("byte size `{raw}` must be > 0"));
    }
    Ok((val * mult) as u64)
}

fn deserialize_opt_byte_size<'de, D>(deserializer: D) -> Result<Option<u64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum ByteSizeInput {
        Num(u64),
        Text(String),
    }

    match Option::<ByteSizeInput>::deserialize(deserializer)? {
        None => Ok(None),
        Some(ByteSizeInput::Num(v)) => Ok(Some(v)),
        Some(ByteSizeInput::Text(s)) => parse_byte_size(&s).map(Some).map_err(serde::de::Error::custom),
    }
}

/// PagedAttention configuration
#[derive(Args, Clone, Deserialize)]
pub struct PagedAttentionOptions {
    /// PagedAttention mode
    /// - auto: enabled on CUDA, disabled on Metal/CPU (default)
    /// - on: force enable (fails if unsupported)
    /// - off: force disable
    #[arg(long = "paged-attn", default_value = "auto", value_enum)]
    #[serde(default)]
    pub mode: PagedAttnMode,

    /// Allocate KV cache for this context length.
    /// If not specified, defaults to using 90% of available VRAM.
    #[arg(long = "pa-context-len")]
    pub context_len: Option<usize>,

    /// GPU memory to allocate in MBs (alternative to context-len)
    #[arg(long = "pa-memory-mb", conflicts_with = "context_len")]
    pub memory_mb: Option<usize>,

    /// GPU memory utilization fraction 0.0-1.0 (alternative to context-len/memory-mb)
    #[arg(long = "pa-memory-fraction", conflicts_with_all = ["context_len", "memory_mb"])]
    pub memory_fraction: Option<f32>,

    /// Tokens per block (default: 32 on CUDA)
    #[arg(long = "pa-block-size")]
    pub block_size: Option<usize>,

    /// KV cache quantization type (`auto`, `fp8`/`f8e4m3`, `int8`, `q4`/`int4`, `q3`/`turboquant`/`polar`)
    #[arg(
        long = "pa-cache-type",
        visible_alias = "kv-cache-dtype",
        default_value = "auto",
        value_parser = parse_cache_type
    )]
    #[serde(default, alias = "kv_cache_dtype")]
    pub cache_type: PagedCacheType,
}

impl Default for PagedAttentionOptions {
    fn default() -> Self {
        Self {
            mode: PagedAttnMode::Auto,
            context_len: None,
            memory_mb: None,
            memory_fraction: None,
            block_size: None,
            cache_type: PagedCacheType::Auto,
        }
    }
}

/// PagedAttention operation mode
#[derive(Clone, Copy, ValueEnum, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PagedAttnMode {
    /// Automatic: enabled on CUDA, disabled on Metal/CPU
    #[default]
    Auto,
    /// Force enable (error if device doesn't support it)
    On,
    /// Force disable
    Off,
}

impl PagedAttentionOptions {
    /// Convert to the flags expected by ServerBuilder
    pub fn into_builder_flags(self) -> PagedAttnBuilderFlags {
        let enable = match self.mode {
            PagedAttnMode::Auto => None,
            PagedAttnMode::On => Some(true),
            PagedAttnMode::Off => Some(false),
        };

        (
            enable,
            self.memory_mb,
            self.memory_fraction,
            self.context_len,
            self.block_size,
            self.cache_type,
        )
    }
}

fn parse_cache_type(s: &str) -> Result<PagedCacheType, String> {
    s.parse()
}

/// PagedAttention builder flags type alias
pub type PagedAttnBuilderFlags = (
    Option<bool>,   // paged_attn enable flag
    Option<usize>,  // gpu_mem (MBs)
    Option<f32>,    // gpu_mem_usage (fraction)
    Option<usize>,  // context_len
    Option<usize>,  // block_size
    PagedCacheType, // cache_type
);

#[cfg(test)]
mod byte_size_tests {
    use super::{parse_byte_size, parse_low_mem_profile, parse_vram_budget_gb, LowMemPreset};

    #[test]
    fn parse_byte_size_handles_units() {
        assert_eq!(parse_byte_size("256M").unwrap(), 256 * 1024 * 1024);
        assert_eq!(parse_byte_size("2G").unwrap(), 2 * 1024 * 1024 * 1024);
        assert_eq!(parse_byte_size("1.5GB").unwrap(), 1_610_612_736);
        assert_eq!(parse_byte_size("4096").unwrap(), 4096);
        assert!(parse_byte_size("0G").is_err());
        assert!(parse_byte_size("abc").is_err());
    }

    #[test]
    fn parse_low_mem_supports_gpu8g_and_gpu4g_without_breaking_existing_presets() {
        assert_eq!(parse_low_mem_profile("8gb").unwrap(), LowMemPreset::Gpu8g);
        assert_eq!(parse_low_mem_profile("gpu8g").unwrap(), LowMemPreset::Gpu8g);
        assert_eq!(
            parse_low_mem_profile("zen8-8gb").unwrap(),
            LowMemPreset::Gpu8g
        );
        assert_eq!(parse_low_mem_profile("4gb").unwrap(), LowMemPreset::Gpu4g);
        assert_eq!(parse_low_mem_profile("gpu4g").unwrap(), LowMemPreset::Gpu4g);
        assert_eq!(
            parse_low_mem_profile("zen8-4gb").unwrap(),
            LowMemPreset::Gpu4g
        );
        // Existing presets preserved.
        assert_eq!(parse_low_mem_profile("auto").unwrap(), LowMemPreset::Auto);
        assert_eq!(parse_low_mem_profile("nano").unwrap(), LowMemPreset::Ultra);
        assert_eq!(parse_low_mem_profile("mobile").unwrap(), LowMemPreset::Mobile);
        assert_eq!(parse_low_mem_profile("mini").unwrap(), LowMemPreset::Laptop);
        assert_eq!(
            parse_low_mem_profile("pro").unwrap(),
            LowMemPreset::Workstation
        );
        assert_eq!(
            parse_low_mem_profile("desktop").unwrap(),
            LowMemPreset::Desktop
        );
    }

    #[test]
    fn parse_vram_budget_gb_validates_bounds() {
        assert!((parse_vram_budget_gb("0.5").unwrap() - 0.5).abs() < 1e-6);
        assert!((parse_vram_budget_gb("3.5").unwrap() - 3.5).abs() < 1e-6);
        assert!((parse_vram_budget_gb("4.2").unwrap() - 4.2).abs() < 1e-6);
        assert!((parse_vram_budget_gb("7.25").unwrap() - 7.25).abs() < 1e-6);
        assert!((parse_vram_budget_gb("8.2").unwrap() - 8.2).abs() < 1e-6);
        // Tiny sub-0.5 GiB values (which could truncate to 0 B and fail open) MUST be rejected.
        assert!(parse_vram_budget_gb("1e-10").is_err());
        assert!(parse_vram_budget_gb("0.1").is_err());
        assert!(parse_vram_budget_gb("0.49").is_err());
        assert!(parse_vram_budget_gb("0").is_err());
        assert!(parse_vram_budget_gb("-4").is_err());
        assert!(parse_vram_budget_gb("NaN").is_err());
        assert!(parse_vram_budget_gb("2048").is_err());
    }
}
