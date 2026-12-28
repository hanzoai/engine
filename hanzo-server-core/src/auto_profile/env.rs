//! Environment variable overrides for [`super::AutoHardwareProfile`].

use hanzo_engine::{PagedCacheType, SparseKvTierConfig};

/// Parse an explicit `ENGINE_KV_CACHE_DTYPE` / `HANZO_KV_CACHE_DTYPE` override
/// (`"q4" | "int4" | "q3" | "turboquant" | "polar" | "fp8" | "f8e4m3" | "int8" | "auto"`).
pub fn kv_cache_dtype_env_override() -> Option<PagedCacheType> {
    let raw = std::env::var("ENGINE_KV_CACHE_DTYPE")
        .ok()
        .or_else(|| std::env::var("HANZO_KV_CACHE_DTYPE").ok())?;
    raw.parse::<PagedCacheType>().ok()
}

/// Format a [`PagedCacheType`] concisely for startup logs and `/health` hardware profiles.
pub fn kv_cache_type_label(ct: PagedCacheType) -> &'static str {
    match ct {
        PagedCacheType::Auto => "Auto",
        PagedCacheType::F8E4M3 => "F8E4M3",
        PagedCacheType::Int8 => "Int8",
        PagedCacheType::Q4 => "Q4",
        PagedCacheType::Q3 => "Q3",
    }
}

/// Returns `true` when `ENGINE_LSA` or `HANZO_LSA` explicitly disables LSA.
pub fn lsa_env_disabled() -> bool {
    env_is_explicitly_disabled("ENGINE_LSA", "HANZO_LSA")
}

/// Returns `true` when `ENGINE_ZEN6_CUDA_GRAPHS` or `HANZO_ZEN6_CUDA_GRAPHS` explicitly disables CUDA graphs.
pub fn cuda_graphs_env_disabled() -> bool {
    env_is_explicitly_disabled("ENGINE_ZEN6_CUDA_GRAPHS", "HANZO_ZEN6_CUDA_GRAPHS")
}

/// Returns `true` when `ENGINE_SPARSE_KV_TIER` explicitly disables sparse KV cold-page tiering.
pub fn sparse_kv_tier_env_disabled() -> bool {
    SparseKvTierConfig::env_disabled()
}

pub(crate) fn graphs_env_disabled_from(
    keys: &[&str],
    lookup: impl Fn(&str) -> Option<String>,
) -> bool {
    for key in keys {
        if let Some(val) = lookup(key) {
            match val.trim().to_ascii_lowercase().as_str() {
                "0" | "false" | "no" | "off" => return true,
                "1" | "true" | "yes" | "on" => return false,
                _ => {}
            }
        }
    }
    false
}

pub(crate) const METAL_GRAPHS_ENV_KEYS: &[&str] = &[
    "ENGINE_METAL_GRAPHS",
    "METAL_GRAPHS",
    "HANZO_METAL_GRAPHS",
    "ENGINE_GRAPHS",
    "GRAPHS",
    "HANZO_GRAPHS",
    "ENGINE_PERF",
    "PERF",
    "HANZO_PERF",
];

/// Returns `true` when `ENGINE_VK_GRAPHS` / `VK_GRAPHS` / `HANZO_VK_GRAPHS` (or generic `GRAPHS`)
/// explicitly disables Vulkan decode command graphs.
pub fn vulkan_graphs_env_disabled() -> bool {
    graphs_env_disabled_from(
        &[
            "ENGINE_VK_GRAPHS",
            "VK_GRAPHS",
            "HANZO_VK_GRAPHS",
            "ENGINE_GRAPHS",
            "GRAPHS",
            "HANZO_GRAPHS",
        ],
        |k| std::env::var(k).ok(),
    )
}

/// Returns `true` when `ENGINE_METAL_GRAPHS` / `METAL_GRAPHS` / `HANZO_METAL_GRAPHS` (or generic
/// `GRAPHS` / `PERF`) explicitly disables Metal decode graphs.
pub fn metal_graphs_env_disabled() -> bool {
    graphs_env_disabled_from(METAL_GRAPHS_ENV_KEYS, |k| std::env::var(k).ok())
}

pub(crate) fn env_is_explicitly_disabled(primary: &str, legacy: &str) -> bool {
    let val = std::env::var(primary)
        .ok()
        .or_else(|| std::env::var(legacy).ok());
    matches!(
        val.as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("0" | "false" | "no" | "off")
    )
}
