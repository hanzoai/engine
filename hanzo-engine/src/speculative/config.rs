use std::path::{Path, PathBuf};

use hf_hub::{
    api::sync::{ApiBuilder, ApiRepo},
    Cache, Repo, RepoType,
};

use crate::{
    pipeline::{
        hf::{get_file, hf_hub_cache_dir, list_repo_files, try_get_file},
        TokenSource,
    },
    utils::tokens::get_token,
    GLOBAL_HF_CACHE,
};

use super::draft::DraftPipeline;
use super::prompt_lookup::Lookup;

/// Minimum allowed speculative draft length (`ENGINE_SPECULATIVE_DRAFT_K` /
/// `HANZO_SPECULATIVE_DRAFT_K`).
pub const SPECULATIVE_DRAFT_K_MIN: usize = 1;

/// Maximum allowed speculative draft length (`ENGINE_SPECULATIVE_DRAFT_K` /
/// `HANZO_SPECULATIVE_DRAFT_K`).
pub const SPECULATIVE_DRAFT_K_MAX: usize = 16;

/// Parse a raw speculative draft length override (`ENGINE_SPECULATIVE_DRAFT_K` /
/// `HANZO_SPECULATIVE_DRAFT_K`). Values `0` or non-numeric strings return `None` (leaving model /
/// caller defaults intact); positive integers are clamped to `1..=16`.
pub fn parse_speculative_draft_k(raw: Option<&str>) -> Option<usize> {
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .map(|v| v.clamp(SPECULATIVE_DRAFT_K_MIN, SPECULATIVE_DRAFT_K_MAX))
}

/// Resolve the runtime speculative draft length (`ENGINE_SPECULATIVE_DRAFT_K` with fallback to
/// `HANZO_SPECULATIVE_DRAFT_K`), returning `default_k` when unset/zero/invalid, clamped to
/// `1..=16`.
pub fn resolve_speculative_draft_k(default_k: usize) -> usize {
    resolve_speculative_draft_k_opt()
        .unwrap_or_else(|| default_k.clamp(SPECULATIVE_DRAFT_K_MIN, SPECULATIVE_DRAFT_K_MAX))
}

fn resolve_speculative_draft_k_opt() -> Option<usize> {
    let raw = crate::engine_env_var("ENGINE_SPECULATIVE_DRAFT_K", "HANZO_SPECULATIVE_DRAFT_K").ok();
    parse_speculative_draft_k(raw.as_deref())
}

#[derive(Clone)]
pub enum SpeculativeConfig {
    Off,
    Mtp(MtpConfig),
    DraftModel {
        draft: DraftPipeline,
        gamma: usize,
    },
    /// DSpark parallel-block draft (Qwen3). `path` is the draft checkpoint directory
    /// (`config.json` + `model.safetensors`); `confidence_threshold` gates the confident
    /// draft prefix (`0.0` ⇒ the full block).
    Dspark {
        path: String,
        confidence_threshold: f32,
    },
    /// DFlash2 block-diffusion draft (Qwen3). `path` is the draft checkpoint
    /// directory; `block_size` overrides the checkpoint's own `dflash_config.block_size`
    /// when non-zero. Drafts the whole block in one pass over five layers whose
    /// two-tap dynamic convolutions keep the tail of the block from decaying, then a
    /// codebook selector traces one coherent path through the per-slot candidates.
    Dflash {
        path: String,
        block_size: usize,
    },
    /// Prompt-lookup / n-gram drafting: no draft model. The tail n-gram of the sequence's
    /// own history (lengths `ngram_max` down to `ngram_min`) is matched against earlier
    /// context and the ≤`gamma` tokens that followed the match become the draft. The target
    /// verifier corrects every token, so this is lossless; it excels on grounded, repetitive
    /// decoding (code edits, RAG, "repeat back"). See `speculative::prompt_lookup`.
    PromptLookup {
        ngram_min: usize,
        ngram_max: usize,
        gamma: usize,
    },
}

impl SpeculativeConfig {
    /// Resolve speculative `gamma` / `draft_k`: an explicit CLI/config override always wins; when
    /// `None`, honors `ENGINE_SPECULATIVE_DRAFT_K` / `HANZO_SPECULATIVE_DRAFT_K` (clamped to
    /// `1..=16`), falling back to `default_k` (clamped to `1..=16`).
    pub fn resolve_gamma(explicit: Option<usize>, default_k: usize) -> usize {
        explicit.unwrap_or_else(|| resolve_speculative_draft_k(default_k))
    }

    /// Construct a `DraftModel` config whose `gamma` honors an explicit override first and falls
    /// back to `ENGINE_SPECULATIVE_DRAFT_K` / `HANZO_SPECULATIVE_DRAFT_K` -> `default_gamma`.
    pub fn draft_model_with_default_gamma(
        draft: DraftPipeline,
        explicit_gamma: Option<usize>,
        default_gamma: usize,
    ) -> Self {
        Self::DraftModel {
            draft,
            gamma: Self::resolve_gamma(explicit_gamma, default_gamma),
        }
    }

    /// Construct a `PromptLookup` config whose `gamma` honors an explicit override first and falls
    /// back to `ENGINE_SPECULATIVE_DRAFT_K` / `HANZO_SPECULATIVE_DRAFT_K` -> `default_gamma`.
    pub fn prompt_lookup_with_default_gamma(
        ngram_min: usize,
        ngram_max: usize,
        explicit_gamma: Option<usize>,
        default_gamma: usize,
    ) -> Self {
        Self::PromptLookup {
            ngram_min,
            ngram_max,
            gamma: Self::resolve_gamma(explicit_gamma, default_gamma),
        }
    }

    /// Construct a `Dflash` config whose `block_size` honors an explicit override (`Some(b)` with
    /// `b > 0`) first, falling back to `ENGINE_SPECULATIVE_DRAFT_K` / `HANZO_SPECULATIVE_DRAFT_K`
    /// or `0` (checkpoint default).
    pub fn dflash_with_default_block_size(
        path: String,
        explicit_block_size: Option<usize>,
    ) -> Self {
        let block_size = explicit_block_size
            .filter(|&b| b > 0)
            .or_else(resolve_speculative_draft_k_opt)
            .unwrap_or(0);
        Self::Dflash { path, block_size }
    }

    /// Resolve effective draft length `k` for this config, honoring any explicit non-zero value
    /// before consulting `ENGINE_SPECULATIVE_DRAFT_K` / `HANZO_SPECULATIVE_DRAFT_K` -> `default_k`.
    pub fn resolved_draft_k(&self, default_k: usize) -> usize {
        match self {
            Self::Off => 0,
            Self::Mtp(cfg) => cfg.resolved_n_predict(default_k),
            Self::DraftModel { gamma, .. } | Self::PromptLookup { gamma, .. } => {
                if *gamma > 0 {
                    *gamma
                } else {
                    resolve_speculative_draft_k(default_k)
                }
            }
            Self::Dflash { block_size, .. } => {
                if *block_size > 0 {
                    *block_size
                } else {
                    resolve_speculative_draft_k(default_k)
                }
            }
            Self::Dspark { .. } => resolve_speculative_draft_k(default_k),
        }
    }
}

impl std::fmt::Debug for SpeculativeConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Off => f.write_str("Off"),
            Self::Mtp(config) => f.debug_tuple("Mtp").field(config).finish(),
            Self::DraftModel { gamma, .. } => {
                f.debug_struct("DraftModel").field("gamma", gamma).finish()
            }
            Self::Dspark {
                path,
                confidence_threshold,
            } => f
                .debug_struct("Dspark")
                .field("path", path)
                .field("confidence_threshold", confidence_threshold)
                .finish(),
            Self::Dflash { path, block_size } => f
                .debug_struct("Dflash")
                .field("path", path)
                .field("block_size", block_size)
                .finish(),
            Self::PromptLookup {
                ngram_min,
                ngram_max,
                gamma,
            } => f
                .debug_struct("PromptLookup")
                .field("ngram_min", ngram_min)
                .field("ngram_max", ngram_max)
                .field("gamma", gamma)
                .finish(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct MtpConfig {
    pub model: String,
    pub n_predict: Option<usize>,
    /// Prompt lookup continuing each head draft, when set.
    pub lookup: Option<Lookup>,
    /// SA_SPEC bypass threshold: when greedy context n-gram match length reaches
    /// this threshold, propose directly from suffix automaton and skip the MTP
    /// draft forward pass.
    pub sa_bypass_threshold: Option<usize>,
    /// Wrap the MTP head in [`crate::speculative::GuardedDraft`] (default `true`) so low
    /// acceptance cools down MTP and restores CUDA/ROCm/Vulkan decode graphs.
    pub adaptive_guard: bool,
}

impl MtpConfig {
    /// Construct an [`MtpConfig`]. Explicit `n_predict: Some(k)` always takes precedence; when
    /// `None`, honors `ENGINE_SPECULATIVE_DRAFT_K` / `HANZO_SPECULATIVE_DRAFT_K` (clamped to
    /// `1..=16`) if set to a positive integer, otherwise keeps `None` (checkpoint default).
    pub fn new(model: impl Into<String>, n_predict: Option<usize>) -> Self {
        Self {
            model: model.into(),
            n_predict: n_predict.or_else(resolve_speculative_draft_k_opt),
            lookup: None,
            sa_bypass_threshold: None,
            adaptive_guard: true,
        }
    }

    /// Resolve effective `n_predict` for this MTP config: explicit `self.n_predict` always wins,
    /// otherwise resolves via [`resolve_speculative_draft_k`].
    pub fn resolved_n_predict(&self, default_k: usize) -> usize {
        self.n_predict
            .unwrap_or_else(|| resolve_speculative_draft_k(default_k))
    }

    /// Continue each head draft by `lookup`.
    pub fn with_lookup(mut self, lookup: Option<Lookup>) -> Self {
        self.lookup = lookup;
        self
    }

    /// Skip the MTP draft forward pass when greedy context match length reaches `threshold`.
    pub fn with_sa_bypass_threshold(mut self, threshold: Option<usize>) -> Self {
        self.sa_bypass_threshold = threshold;
        self
    }

    /// Enable or disable the [`crate::speculative::GuardedDraft`] cooldown wrapper.
    pub fn with_adaptive_guard(mut self, enabled: bool) -> Self {
        self.adaptive_guard = enabled;
        self
    }

    pub fn resolve_path(&self) -> hanzo_ml::Result<PathBuf> {
        let path = PathBuf::from(&self.model);
        if path.exists() || self.model.starts_with('.') || self.model.starts_with('/') {
            Ok(path)
        } else {
            resolve_hf_mtp_path(&self.model)
        }
    }
}

fn build_hf_api(id: &str, revision: &str) -> hanzo_ml::Result<ApiRepo> {
    let cache = GLOBAL_HF_CACHE
        .get()
        .cloned()
        .unwrap_or_else(|| hf_hub_cache_dir().map(Cache::new).unwrap_or_default());
    let mut api = ApiBuilder::from_cache(cache)
        .with_progress(true)
        .with_token(get_token(&TokenSource::CacheToken).map_err(hanzo_ml::Error::msg)?);
    if let Some(cache_dir) = hf_hub_cache_dir() {
        api = api.with_cache_dir(cache_dir);
    }
    Ok(api
        .build()
        .map_err(hanzo_ml::Error::msg)?
        .repo(Repo::with_revision(
            id.to_string(),
            RepoType::Model,
            revision.to_string(),
        )))
}

fn resolve_hf_mtp_path(id: &str) -> hanzo_ml::Result<PathBuf> {
    let revision = "main";
    let api = build_hf_api(id, revision)?;
    let model_id = Path::new(id);

    let config_path =
        get_file(&api, model_id, "config.json", revision).map_err(hanzo_ml::Error::msg)?;
    let files = list_repo_files(&api, model_id, true, revision).map_err(hanzo_ml::Error::msg)?;
    let mut weight_files = files
        .iter()
        .filter(|file| file.ends_with(".safetensors"))
        .cloned()
        .collect::<Vec<_>>();
    weight_files.sort();
    if weight_files.is_empty() {
        hanzo_ml::bail!("MTP model `{id}` does not contain safetensors weights");
    }
    for file in weight_files {
        get_file(&api, model_id, &file, revision).map_err(hanzo_ml::Error::msg)?;
    }

    try_get_file(&api, model_id, "generation_config.json", revision)
        .map_err(|err| hanzo_ml::Error::Msg(err.to_string()))?;

    config_path
        .parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| hanzo_ml::Error::Msg(format!("config path has no parent: {config_path:?}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn parse_speculative_draft_k_clamps_and_handles_invalid() {
        assert_eq!(parse_speculative_draft_k(None), None);
        assert_eq!(parse_speculative_draft_k(Some("")), None);
        assert_eq!(parse_speculative_draft_k(Some("0")), None);
        assert_eq!(parse_speculative_draft_k(Some("abc")), None);
        assert_eq!(parse_speculative_draft_k(Some("-2")), None);
        assert_eq!(parse_speculative_draft_k(Some("1")), Some(1));
        assert_eq!(parse_speculative_draft_k(Some(" 6 ")), Some(6));
        assert_eq!(parse_speculative_draft_k(Some("16")), Some(16));
        assert_eq!(parse_speculative_draft_k(Some("99")), Some(16));
    }

    #[test]
    fn resolve_speculative_draft_k_env_precedence_and_explicit_override() {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_e = std::env::var_os("ENGINE_SPECULATIVE_DRAFT_K");
        let prev_h = std::env::var_os("HANZO_SPECULATIVE_DRAFT_K");

        std::env::remove_var("ENGINE_SPECULATIVE_DRAFT_K");
        std::env::remove_var("HANZO_SPECULATIVE_DRAFT_K");
        assert_eq!(resolve_speculative_draft_k(4), 4);
        assert_eq!(resolve_speculative_draft_k(0), 1);
        assert_eq!(resolve_speculative_draft_k(32), 16);
        assert_eq!(MtpConfig::new("m", None).n_predict, None);
        assert_eq!(MtpConfig::new("m", Some(3)).n_predict, Some(3));

        // Legacy HANZO_SPECULATIVE_DRAFT_K applies when ENGINE_* is unset.
        std::env::set_var("HANZO_SPECULATIVE_DRAFT_K", "5");
        assert_eq!(resolve_speculative_draft_k(4), 5);
        assert_eq!(MtpConfig::new("m", None).n_predict, Some(5));
        assert_eq!(MtpConfig::new("m", Some(2)).n_predict, Some(2));

        // Canonical ENGINE_SPECULATIVE_DRAFT_K overrides HANZO_*.
        std::env::set_var("ENGINE_SPECULATIVE_DRAFT_K", "7");
        assert_eq!(resolve_speculative_draft_k(4), 7);
        assert_eq!(MtpConfig::new("m", None).n_predict, Some(7));
        // Explicit CLI / config override ALWAYS wins over env.
        assert_eq!(MtpConfig::new("m", Some(3)).n_predict, Some(3));
        assert_eq!(SpeculativeConfig::resolve_gamma(Some(2), 4), 2);
        assert_eq!(SpeculativeConfig::resolve_gamma(None, 4), 7);
        assert_eq!(
            SpeculativeConfig::prompt_lookup_with_default_gamma(2, 4, Some(3), 5)
                .resolved_draft_k(5),
            3
        );
        assert_eq!(
            SpeculativeConfig::prompt_lookup_with_default_gamma(2, 4, None, 5).resolved_draft_k(5),
            7
        );
        assert_eq!(
            SpeculativeConfig::dflash_with_default_block_size("p".into(), Some(12))
                .resolved_draft_k(4),
            12
        );
        assert_eq!(
            SpeculativeConfig::dflash_with_default_block_size("p".into(), None).resolved_draft_k(4),
            7
        );

        // Clamping > 16 and ignoring 0 / invalid.
        std::env::set_var("ENGINE_SPECULATIVE_DRAFT_K", "64");
        assert_eq!(resolve_speculative_draft_k(4), 16);
        assert_eq!(MtpConfig::new("m", None).n_predict, Some(16));

        std::env::set_var("ENGINE_SPECULATIVE_DRAFT_K", "0");
        assert_eq!(resolve_speculative_draft_k(4), 4);
        assert_eq!(MtpConfig::new("m", None).n_predict, None);

        std::env::set_var("ENGINE_SPECULATIVE_DRAFT_K", "not_a_num");
        assert_eq!(resolve_speculative_draft_k(4), 4);
        assert_eq!(MtpConfig::new("m", None).n_predict, None);

        match prev_e {
            Some(v) => std::env::set_var("ENGINE_SPECULATIVE_DRAFT_K", v),
            None => std::env::remove_var("ENGINE_SPECULATIVE_DRAFT_K"),
        }
        match prev_h {
            Some(v) => std::env::set_var("HANZO_SPECULATIVE_DRAFT_K", v),
            None => std::env::remove_var("HANZO_SPECULATIVE_DRAFT_K"),
        }
    }
}
