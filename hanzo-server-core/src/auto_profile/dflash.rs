use std::path::{Path, PathBuf};

use hanzo_ml::Device;
use tracing::info;

use super::{bytes_to_gib, env_is_explicitly_disabled, GIB};

/// Minimum extra unified-memory headroom required above the DFlash 2 drafter's weight footprint
/// before auto-enabling an opportunistically discovered drafter (4 GiB).
pub const DFLASH_AUTO_HEADROOM_MARGIN_BYTES: usize = 4 * GIB;

fn is_truthy_env_value(val: &str) -> bool {
    matches!(
        val.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

fn is_falsy_env_value(val: &str) -> bool {
    matches!(
        val.trim().to_ascii_lowercase().as_str(),
        "0" | "false" | "no" | "off"
    )
}

/// Deterministic core of [`dflash_env_disabled`] for unit tests.
pub fn dflash_env_disabled_from(
    engine_dflash: Option<&str>,
    hanzo_dflash: Option<&str>,
    engine_no_dflash: Option<&str>,
    hanzo_no_dflash: Option<&str>,
) -> bool {
    let flag_off = engine_dflash
        .or(hanzo_dflash)
        .is_some_and(is_falsy_env_value);
    let no_flag_on = engine_no_dflash
        .or(hanzo_no_dflash)
        .is_some_and(is_truthy_env_value);
    flag_off || no_flag_on
}

/// Returns `true` when `ENGINE_DFLASH` / `HANZO_DFLASH` is explicitly falsy (`0|false|no|off`)
/// OR `ENGINE_NO_DFLASH` / `HANZO_NO_DFLASH` is explicitly truthy (`1|true|yes|on`).
pub fn dflash_env_disabled() -> bool {
    if env_is_explicitly_disabled("ENGINE_DFLASH", "HANZO_DFLASH") {
        return true;
    }
    let no_dflash = std::env::var("ENGINE_NO_DFLASH")
        .ok()
        .or_else(|| std::env::var("HANZO_NO_DFLASH").ok());
    no_dflash.as_deref().is_some_and(is_truthy_env_value)
}

/// Returns `true` when a model identifier or checkpoint path refers to a Zen 7 model family.
pub fn is_zen7_model_id(model_id: &str) -> bool {
    let lower = model_id.to_ascii_lowercase();
    lower.contains("zen7") || lower.contains("zen-7") || lower.contains("zen_7")
}

fn is_valid_dflash_dir(dir: &Path) -> bool {
    dir.is_dir() && dir.join("config.json").is_file() && dir.join("model.safetensors").is_file()
}

/// Estimates the on-disk weight footprint (bytes) of a DFlash 2 checkpoint directory or `.gguf`
/// file so unified-memory headroom checks can decide whether the drafter fits without crashing
/// the primary model load.
pub fn estimate_dflash_checkpoint_bytes(path: &Path) -> usize {
    if path.is_file() {
        return std::fs::metadata(path)
            .map(|m| m.len() as usize)
            .unwrap_or(0);
    }
    if !path.is_dir() {
        return 0;
    }
    let Ok(entries) = std::fs::read_dir(path) else {
        return 0;
    };
    entries
        .flatten()
        .filter_map(|ent| {
            let p = ent.path();
            if !p.is_file() {
                return None;
            }
            let is_weight = p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                e.eq_ignore_ascii_case("safetensors") || e.eq_ignore_ascii_case("gguf")
            });
            is_weight
                .then(|| std::fs::metadata(&p).ok().map(|m| m.len() as usize))
                .flatten()
        })
        .fold(0usize, usize::saturating_add)
}

/// Candidate local directories searched for a `zen7-dflash2` checkpoint in priority order:
/// 1. `<model_dir>/../zen7-dflash2` (when `model_id` points to a local directory or file)
/// 2. `~/.hanzo/models/zen7-dflash2`
/// 3. `/data/models/zen7-dflash2`
pub fn dflash_candidate_dirs(model_id: &str, home_dir: Option<&Path>) -> Vec<PathBuf> {
    let mut candidates = Vec::with_capacity(3);
    let model_path = Path::new(model_id);
    if model_path.exists() {
        let model_dir = if model_path.is_file() {
            model_path.parent()
        } else {
            Some(model_path)
        };
        if let Some(parent) = model_dir.and_then(Path::parent) {
            candidates.push(parent.join("zen7-dflash2"));
        }
    }
    if let Some(home) = home_dir {
        candidates.push(home.join(".hanzo").join("models").join("zen7-dflash2"));
    }
    candidates.push(PathBuf::from("/data/models/zen7-dflash2"));
    candidates
}

/// Resolve the DFlash 2 drafter `(path, block_size)` for `model_id` without unified-memory
/// headroom constraints (discrete VRAM GPU or CPU path).
///
/// Prefer [`resolve_dflash_for_model_with_headroom`] when running on unified-memory devices so
/// auto-discovered DFlash automatically skips when physical headroom is tight (requiring zero
/// `ENGINE_DFLASH=0` env vars).
pub fn auto_discover_dflash_for_model(
    model_id: &str,
    explicit: Option<&(String, usize)>,
    disabled: bool,
) -> Option<(String, usize)> {
    resolve_dflash_for_model_with_headroom(model_id, explicit, disabled, None).unwrap_or(None)
}

/// Headroom-aware DFlash 2 drafter resolver for `model_id`:
/// - If `disabled` (`--no-dflash`, TOML `no_dflash = true`, `ENGINE_DFLASH=0`, `HANZO_DFLASH=0`,
///   `ENGINE_NO_DFLASH=1`, or `HANZO_NO_DFLASH=1`), returns `Ok(None)`.
/// - If `explicit` (`--dflash <path>`) is `Some(...)`:
///   - On unified-memory hosts (`available_headroom_bytes = Some(h)`), **fails closed** with
///     `ERR_UNIFIED_MEMORY_ADMISSION_DENIED` if `h < drafter_bytes` (no silent surprise when the
///     operator explicitly requested DFlash without sufficient room).
///   - Otherwise returns `Ok(Some(explicit))`.
/// - Otherwise, for Zen 7 models, auto-discovers a local `zen7-dflash2` directory containing both
///   `config.json` and `model.safetensors` regardless of `max_seqs` (the speculative driver stands
///   down cleanly during concurrent `batch > 1` steps and runs full DFlash 2 at `batch == 1`):
///   - On unified-memory hosts (`Some(h)`), auto-enables seamlessly iff
///     `h >= drafter_bytes + 4 GiB` ([`DFLASH_AUTO_HEADROOM_MARGIN_BYTES`]); when headroom is
///     tight, cleanly logs `INFO` and returns `Ok(None)` so the primary model boots cleanly with
///     zero `ENGINE_DFLASH=0` env var and zero crash.
pub fn resolve_dflash_for_model_with_headroom(
    model_id: &str,
    explicit: Option<&(String, usize)>,
    disabled: bool,
    available_headroom_bytes: Option<usize>,
) -> anyhow::Result<Option<(String, usize)>> {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    resolve_dflash_with_roots_and_headroom(
        model_id,
        explicit,
        disabled || dflash_env_disabled(),
        available_headroom_bytes,
        home.as_deref(),
        &[],
    )
}

/// Testable core of [`auto_discover_dflash_for_model`] allowing custom candidate roots.
pub fn auto_discover_dflash_with_roots(
    model_id: &str,
    explicit: Option<&(String, usize)>,
    disabled: bool,
    home_dir: Option<&Path>,
    extra_candidates: &[PathBuf],
) -> Option<(String, usize)> {
    resolve_dflash_with_roots_and_headroom(
        model_id,
        explicit,
        disabled,
        None,
        home_dir,
        extra_candidates,
    )
    .unwrap_or(None)
}

/// Testable core of [`resolve_dflash_for_model_with_headroom`] allowing custom candidate roots
/// and injected unified-memory headroom.
pub fn resolve_dflash_with_roots_and_headroom(
    model_id: &str,
    explicit: Option<&(String, usize)>,
    disabled: bool,
    available_headroom_bytes: Option<usize>,
    home_dir: Option<&Path>,
    extra_candidates: &[PathBuf],
) -> anyhow::Result<Option<(String, usize)>> {
    if disabled {
        return Ok(None);
    }
    if let Some(exp) = explicit {
        if let Some(headroom) = available_headroom_bytes {
            let drafter_path = Path::new(&exp.0);
            let drafter_bytes = estimate_dflash_checkpoint_bytes(drafter_path);
            if (drafter_bytes > 0 && headroom < drafter_bytes)
                || (drafter_path.exists() && headroom == 0)
            {
                anyhow::bail!(
                    "ERR_UNIFIED_MEMORY_ADMISSION_DENIED: explicit --dflash `{}` requires {:.2} GiB, \
                     but only {:.2} GiB unified-memory headroom remains after primary model + infra \
                     reserve + peer leases. Free host memory or omit --dflash.",
                    exp.0,
                    bytes_to_gib(drafter_bytes),
                    bytes_to_gib(headroom),
                );
            }
        }
        return Ok(Some(exp.clone()));
    }
    if !is_zen7_model_id(model_id) {
        return Ok(None);
    }
    let mut candidates = dflash_candidate_dirs(model_id, home_dir);
    candidates.extend(extra_candidates.iter().cloned());
    for dir in candidates {
        if is_valid_dflash_dir(&dir) {
            let resolved = dir.to_string_lossy().to_string();
            if let Some(headroom) = available_headroom_bytes {
                let drafter_bytes = estimate_dflash_checkpoint_bytes(&dir);
                let required = drafter_bytes.saturating_add(DFLASH_AUTO_HEADROOM_MARGIN_BYTES);
                if headroom < required {
                    info!(
                        "Auto-skipping optional Zen 7 DFlash 2 drafter at `{resolved}` for model \
                         `{model_id}`: unified-memory headroom {:.2} GiB < required {:.2} GiB \
                         (drafter {:.2} GiB + {:.2} GiB safety margin); primary model will boot \
                         cleanly without DFlash.",
                        bytes_to_gib(headroom),
                        bytes_to_gib(required),
                        bytes_to_gib(drafter_bytes),
                        bytes_to_gib(DFLASH_AUTO_HEADROOM_MARGIN_BYTES),
                    );
                    return Ok(None);
                }
                info!(
                    "Auto-discovered Zen 7 DFlash 2 drafter at `{resolved}` for model `{model_id}` \
                     (headroom {:.2} GiB >= required {:.2} GiB; pass --no-dflash to opt out).",
                    bytes_to_gib(headroom),
                    bytes_to_gib(required),
                );
                return Ok(Some((resolved, 0)));
            }
            info!(
                "Auto-discovered Zen 7 DFlash 2 drafter at `{resolved}` for model `{model_id}` \
                 (pass --no-dflash to opt out)."
            );
            return Ok(Some((resolved, 0)));
        }
    }
    Ok(None)
}

fn should_attach_dflash(explicit: bool, unavailable: Option<&str>) -> anyhow::Result<bool> {
    let Some(reason) = unavailable else {
        return Ok(true);
    };
    if explicit {
        anyhow::bail!("{reason}");
    }
    tracing::warn!("Skipping automatic DFlash. {reason}");
    Ok(false)
}

pub(crate) async fn attach_dflash(
    pipeline: &crate::types::LoadedPipeline,
    (path, block_size): (String, usize),
    explicit: bool,
) -> anyhow::Result<bool> {
    let mut pipeline = pipeline.lock().await;
    if !should_attach_dflash(explicit, pipeline.dflash_unavailable_reason())? {
        return Ok(false);
    }
    pipeline.attach_speculative(hanzo_engine::SpeculativeConfig::Dflash { path, block_size })?;
    Ok(true)
}

/// Resolve effective PagedAttention enablement when a DFlash drafter is attached.
///
/// Leaving `paged_attn=off` silently disables DFlash 2 verification on Metal/Vulkan and costs
/// ~50% decode speed at 4K context. When `dflash_attached` is `true` and the caller did NOT
/// explicitly disable PagedAttention (`explicit_paged_attn != Some(false)`), this enables
/// PagedAttention on any paged-capable accelerator (`CUDA`, `Metal`, `ROCm`, `Vulkan`, `NCCL`).
pub fn auto_paged_attn_for_dflash(
    device: &Device,
    explicit_paged_attn: Option<bool>,
    dflash_attached: bool,
) -> bool {
    let paged_path = device.is_cuda()
        || hanzo_engine::distributed::use_nccl()
        || device.is_metal()
        || device.is_rocm()
        || device.is_vulkan();
    if !paged_path {
        return false;
    }
    if let Some(explicit) = explicit_paged_attn {
        return explicit;
    }
    if dflash_attached && hanzo_engine::paged_attn_supported() {
        info!(
            "Auto-enabling PagedAttention for DFlash 2 speculative decoding \
             (pass --paged-attn off to opt out)."
        );
        return true;
    }
    hanzo_engine::paged_attn_default(device)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_known_blocker_can_skip_automatic_dflash() {
        let blocker = Some("PagedAttention required");
        assert!(should_attach_dflash(true, blocker).is_err());
        assert!(!should_attach_dflash(false, blocker).unwrap());
        assert!(should_attach_dflash(true, None).unwrap());
        assert!(should_attach_dflash(false, None).unwrap());
    }

    #[test]
    fn dflash_auto_discovery_finds_sibling_and_respects_opt_out_and_model_family() {
        let tmp = tempfile::tempdir().unwrap();
        let model_dir = tmp.path().join("zen7-35b-a3b-nvfp4-v2f");
        let dflash_dir = tmp.path().join("zen7-dflash2");
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::create_dir_all(&dflash_dir).unwrap();
        std::fs::write(dflash_dir.join("config.json"), "{}").unwrap();
        std::fs::write(dflash_dir.join("model.safetensors"), "stub").unwrap();

        let model_str = model_dir.to_string_lossy().to_string();
        let found = auto_discover_dflash_with_roots(&model_str, None, false, None, &[]);
        assert_eq!(found, Some((dflash_dir.to_string_lossy().to_string(), 0)));

        // Disabled via --no-dflash / ENGINE_DFLASH=0 / HANZO_NO_DFLASH=1 -> None
        assert_eq!(
            auto_discover_dflash_with_roots(&model_str, None, true, None, &[]),
            None
        );

        // Explicit --dflash always wins when not disabled
        let explicit = ("/custom/dflash".to_string(), 8usize);
        assert_eq!(
            auto_discover_dflash_with_roots(&model_str, Some(&explicit), false, None, &[]),
            Some(explicit.clone())
        );

        // Non-Zen7 model never auto-attaches zen7-dflash2
        let non_zen = tmp.path().join("llama3-8b");
        std::fs::create_dir_all(&non_zen).unwrap();
        assert_eq!(
            auto_discover_dflash_with_roots(&non_zen.to_string_lossy(), None, false, None, &[]),
            None
        );
    }

    #[test]
    fn dflash_auto_discovery_is_headroom_aware_and_explicit_fails_closed() {
        let tmp = tempfile::tempdir().unwrap();
        let model_dir = tmp.path().join("zen7-35b-a3b-nvfp4-v2f");
        let dflash_dir = tmp.path().join("zen7-dflash2");
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::create_dir_all(&dflash_dir).unwrap();
        std::fs::write(dflash_dir.join("config.json"), "{}").unwrap();
        let weights = dflash_dir.join("model.safetensors");
        std::fs::File::create(&weights)
            .unwrap()
            .set_len((2 * GIB) as u64)
            .unwrap();

        let model_str = model_dir.to_string_lossy().to_string();
        let dflash_str = dflash_dir.to_string_lossy().to_string();
        assert_eq!(estimate_dflash_checkpoint_bytes(&dflash_dir), 2 * GIB);

        // Ample headroom (10 GiB >= 2 GiB drafter + 4 GiB margin = 6 GiB) -> auto-enabled.
        let ample = resolve_dflash_with_roots_and_headroom(
            &model_str,
            None,
            false,
            Some(10 * GIB),
            None,
            &[],
        )
        .expect("ample headroom must succeed");
        assert_eq!(ample, Some((dflash_str.clone(), 0)));

        // Exact boundary (6 GiB == 2 GiB drafter + 4 GiB margin) -> auto-enabled.
        let boundary = resolve_dflash_with_roots_and_headroom(
            &model_str,
            None,
            false,
            Some(6 * GIB),
            None,
            &[],
        )
        .expect("boundary headroom must succeed");
        assert_eq!(boundary, Some((dflash_str.clone(), 0)));

        // Tight headroom -> cleanly skipped.
        let tight = resolve_dflash_with_roots_and_headroom(
            &model_str,
            None,
            false,
            Some(5 * GIB),
            None,
            &[],
        )
        .expect("tight headroom must cleanly skip optional auto-discovered DFlash");
        assert_eq!(tight, None);

        let very_tight = resolve_dflash_with_roots_and_headroom(
            &model_str,
            None,
            false,
            Some(1 * GIB),
            None,
            &[],
        )
        .expect("very tight headroom must cleanly skip optional auto-discovered DFlash");
        assert_eq!(very_tight, None);

        // Explicit --dflash with insufficient headroom fails closed.
        let explicit = (dflash_str.clone(), 8usize);
        let err = resolve_dflash_with_roots_and_headroom(
            &model_str,
            Some(&explicit),
            false,
            Some(1 * GIB),
            None,
            &[],
        )
        .expect_err("explicit --dflash without enough headroom must fail closed")
        .to_string();
        assert!(err.contains("ERR_UNIFIED_MEMORY_ADMISSION_DENIED"), "{err}");

        // Explicit --dflash when headroom covers the drafter succeeds.
        let explicit_ok = resolve_dflash_with_roots_and_headroom(
            &model_str,
            Some(&explicit),
            false,
            Some(3 * GIB),
            None,
            &[],
        )
        .expect("explicit --dflash with headroom >= drafter_bytes must succeed");
        assert_eq!(explicit_ok, Some(explicit.clone()));

        // Explicit --no-dflash / HANZO_NO_DFLASH=1 overrides both auto-discovery and explicit path.
        let opted_out = resolve_dflash_with_roots_and_headroom(
            &model_str,
            Some(&explicit),
            true,
            Some(32 * GIB),
            None,
            &[],
        )
        .expect("--no-dflash must succeed");
        assert_eq!(opted_out, None);
    }

    #[test]
    fn dflash_auto_stays_enabled_for_default_concurrent_profiles_with_headroom() {
        let tmp = tempfile::tempdir().unwrap();
        let model_dir = tmp
            .path()
            .join("zen7-35b-a3b-v2g-hardortho-a085-nvfp4-clean");
        let dflash_dir = tmp.path().join("zen7-dflash2");
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::create_dir_all(&dflash_dir).unwrap();
        std::fs::write(dflash_dir.join("config.json"), "{}").unwrap();
        std::fs::write(dflash_dir.join("model.safetensors"), "stub").unwrap();

        let model_str = model_dir.to_string_lossy().to_string();
        let dflash_str = dflash_dir.to_string_lossy().to_string();

        // Standard Blackwell/Metal/ROCm profiles default to max_seqs >= 8; DFlash 2 stays
        // auto-enabled at boot when headroom suffices (batch > 1 is handled safely per-step in
        // `capture.rs` and `driver.rs`).
        let blackwell =
            crate::auto_profile::AutoHardwareProfile::for_backend("cuda", Some(121), false);
        assert!(blackwell.recommended_max_seqs >= 8);
        assert_eq!(blackwell.resolve_max_seqs(Some(8), Some(32 * GIB)), 8);
        let found = resolve_dflash_with_roots_and_headroom(
            &model_str,
            None,
            false,
            Some(32 * GIB),
            None,
            &[],
        )
        .expect("concurrent profile with ample headroom must auto-discover DFlash 2");
        assert_eq!(found, Some((dflash_str, 0)));
    }

    #[test]
    fn dflash_env_disabled_honors_hanzo_no_dflash_and_engine_dflash() {
        assert!(!dflash_env_disabled_from(None, None, None, None));
        assert!(!dflash_env_disabled_from(Some("1"), None, Some("0"), None));
        assert!(!dflash_env_disabled_from(
            None,
            Some("true"),
            None,
            Some("false")
        ));

        // Legacy/primary falsy `ENGINE_DFLASH` / `HANZO_DFLASH`
        assert!(dflash_env_disabled_from(Some("0"), None, None, None));
        assert!(dflash_env_disabled_from(None, Some("off"), None, None));
        assert!(dflash_env_disabled_from(Some(" FALSE "), None, None, None));

        // Explicit `HANZO_NO_DFLASH=1` and `ENGINE_NO_DFLASH=1`
        assert!(dflash_env_disabled_from(None, None, None, Some("1")));
        assert!(dflash_env_disabled_from(None, None, Some("1"), None));
        assert!(dflash_env_disabled_from(None, None, None, Some(" true ")));
        assert!(dflash_env_disabled_from(None, None, Some("yes"), None));
        assert!(dflash_env_disabled_from(None, None, None, Some("ON")));

        // `HANZO_NO_DFLASH=1` disables even if `ENGINE_DFLASH=1` was also set.
        assert!(dflash_env_disabled_from(Some("1"), None, None, Some("1")));
    }

    #[test]
    fn dflash_auto_enables_paged_attn_unless_explicitly_disabled() {
        // On CPU, paged_attn stays false even with dflash_attached.
        assert!(!auto_paged_attn_for_dflash(&Device::Cpu, None, true));
        assert!(!auto_paged_attn_for_dflash(&Device::Cpu, Some(false), true));
    }
}
