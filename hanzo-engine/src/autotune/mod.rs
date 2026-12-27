//! Closed-loop runtime hardware autodiscovery, profile caching, and parity-gated autotuning.
//!
//! This module discovers live silicon (`CUDA`, `ROCm`, `Metal`, `Vulkan`, `CPU`), computes a
//! deterministic hardware fingerprint `hw_fp`, runs a fast `<250 ms` micro-probe to seed search
//! brackets without hardcoded SKU tables, runs a fail-closed 2-stage parity-verified search,
//! and atomically caches the winning [`AutotuneProfile`] at
//! `~/.cache/hanzo-engine/autotune/<hw_fp>.json` for `<1 ms` zero-env-var startup loading.

pub mod discovery;
pub mod profile;
pub mod search;

#[cfg(test)]
mod tests;

pub use discovery::{
    compute_hw_fingerprint, compute_safe_pa_context_len, discover_hardware,
    discover_hardware_identity, discover_hardware_with_device, engine_revision_tag,
    unified_memory_safe_pa_context_len, BackendKind, HwDiscovery, HwIdentity, HwMicroProbe,
    SearchBrackets,
};
pub use profile::{
    apply_cached_profile_defaults, apply_cached_profile_defaults_with_overrides,
    clear_cached_profile, default_cache_dir, load_cached_profile, profile_path,
    save_cached_profile, AppliedProfileReport, AutotuneEntry, AutotuneProfile, AutotuneSettings,
    CliOverrides, GraphMode, KvCacheDtype, ProfileKey, PROFILE_SCHEMA_VERSION,
};
pub use search::{
    compute_disagg_prompt_threshold, compute_text_parity_hash, compute_token_hash,
    AutotuneCandidate, AutotuneConfig, AutotuneEvalResult, AutotuneEvaluator, AutotuneObjective,
    AutotuneReport, AutotuneSearch, CandidateOutcome, DryRunEvaluator, ParityVerdict, SearchStage,
};
