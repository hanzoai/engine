//! Generic single-stream recurrent span loop for Zen 6 dense & MoE models (`Qwen3.5` / `Qwen3.8`),
//! backed by [`crate::recurrence::LowRank`].
//!
//! Pass 0 is the stock network (`T = 1` bypasses the mixer completely — bit-exact with unlooped).
//! On pass `p >= 1`, the span `core_start..core_end` is re-entered via:
//!
//! ```text
//! h_{p+1} = RMSMatch(h_p + g_p ⊙ B_p A_p h_p, h_p)
//! ```
//!
//! Passes beyond the trained depth `cfg.num_passes` up to [`MAX_LOOP_PASSES`] reuse the deepest
//! trained pass parameters (fixed-point clamping) with dedicated KV and GDN recurrent state banks
//! via [`crate::recurrence::Unroll`].

#[cfg(test)]
use std::collections::HashMap;
use std::path::Path;

use hanzo_ml::{DType, Device, Result, Tensor};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::kv_cache::{HybridCache, HybridCacheConfig, HybridLayerType, RecurrentLayerConfig};
use crate::models::zen7_loop::MAX_LOOP_PASSES;
use crate::recurrence::{self, AdaptiveGateConfig, Limits, LoopMode, LowRank, Mixer, Unroll};

const PREFIX: &str = "zen6_loop.";

/// `config.json["zen6_loop"]` or `extras/loop_manifest.json["zen6_loop"]`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub(crate) struct Zen6LoopConfig {
    pub(crate) weights_file: String,
    pub(crate) num_passes: usize,
    pub(crate) core_start: usize,
    pub(crate) core_end: usize,
    pub(crate) rank: usize,
    #[serde(default)]
    pub(crate) sha256: Option<String>,
}

/// Model dimensions that [`Zen6LoopConfig`] and its safetensors file must agree with.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Zen6LoopShape {
    pub(crate) hidden: usize,
    pub(crate) layers: usize,
}

/// Loaded single-stream loop mixer with fixed-point clamping above `cfg.num_passes`.
pub(crate) struct Zen6Loop {
    cfg: Zen6LoopConfig,
    max_passes: usize,
    inner: LowRank,
    sha256: String,
}

impl Zen6Loop {
    pub(crate) fn load(
        path: &Path,
        cfg: &Zen6LoopConfig,
        shape: Zen6LoopShape,
        device: &Device,
    ) -> Result<Self> {
        if cfg.num_passes < 2 || cfg.num_passes > MAX_LOOP_PASSES {
            hanzo_ml::bail!(
                "zen6_loop num_passes={} must be in 2..={MAX_LOOP_PASSES}",
                cfg.num_passes
            );
        }
        if cfg.core_start >= cfg.core_end || cfg.core_end > shape.layers {
            hanzo_ml::bail!(
                "zen6_loop span {}..{} invalid for {} layers",
                cfg.core_start,
                cfg.core_end,
                shape.layers
            );
        }
        if cfg.rank == 0 {
            hanzo_ml::bail!("zen6_loop rank must be positive");
        }
        let bytes = std::fs::read(path).map_err(|e| {
            hanzo_ml::Error::Msg(format!(
                "failed to read zen6_loop weights {}: {e}",
                path.display()
            ))
        })?;
        let digest = format!("{:x}", Sha256::digest(&bytes));
        if let Some(expected) = cfg.sha256.as_deref() {
            if !expected.eq_ignore_ascii_case(&digest) {
                hanzo_ml::bail!(
                    "zen6_loop sha256 mismatch for {}: expected {expected}, got {digest}",
                    path.display()
                );
            }
        }
        let loaded = hanzo_ml::safetensors::load_buffer(&bytes, device)?;
        let extra = cfg.num_passes - 1;
        let mut a = Vec::with_capacity(extra);
        let mut b = Vec::with_capacity(extra);
        let mut g = Vec::with_capacity(extra);
        for p in 1..=extra {
            let ka = format!("{PREFIX}pass_{p}.a");
            let kb = format!("{PREFIX}pass_{p}.b");
            let kg = format!("{PREFIX}pass_{p}.g");
            let ta = loaded
                .get(&ka)
                .ok_or_else(|| hanzo_ml::Error::Msg(format!("missing tensor `{ka}`")))?
                .to_dtype(DType::F32)?;
            let tb = loaded
                .get(&kb)
                .ok_or_else(|| hanzo_ml::Error::Msg(format!("missing tensor `{kb}`")))?
                .to_dtype(DType::F32)?;
            let tg = loaded
                .get(&kg)
                .ok_or_else(|| hanzo_ml::Error::Msg(format!("missing tensor `{kg}`")))?
                .to_dtype(DType::F32)?;
            if ta.dims2()? != (cfg.rank, shape.hidden)
                || tb.dims2()? != (shape.hidden, cfg.rank)
                || tg.dims1()? != shape.hidden
            {
                hanzo_ml::bail!(
                    "zen6_loop pass {p} shapes A={:?} B={:?} g={:?} do not match rank={} hidden={}",
                    ta.dims(),
                    tb.dims(),
                    tg.dims(),
                    cfg.rank,
                    shape.hidden
                );
            }
            a.push(ta);
            b.push(tb);
            g.push(tg);
        }
        let inner = LowRank::new(a, b, g)?;
        Ok(Self {
            cfg: cfg.clone(),
            max_passes: cfg.num_passes,
            inner,
            sha256: digest,
        })
    }

    pub(crate) fn with_max_passes(mut self, max_passes: usize) -> Self {
        self.max_passes = max_passes.clamp(self.cfg.num_passes, MAX_LOOP_PASSES);
        self
    }

    pub(crate) fn trained_passes(&self) -> usize {
        self.cfg.num_passes
    }

    pub(crate) fn span_layers(&self) -> usize {
        self.cfg.core_end - self.cfg.core_start
    }

    #[allow(dead_code)]
    pub(crate) fn span(&self) -> (usize, usize) {
        (self.cfg.core_start, self.cfg.core_end)
    }

    #[allow(dead_code)]
    pub(crate) fn sha256(&self) -> &str {
        &self.sha256
    }

    /// Save a [`LowRank`] mixer in the canonical `zen6_loop_weights.safetensors` schema and return
    /// its SHA-256 hex digest.
    #[cfg(test)]
    pub(crate) fn save_identity_safetensors(
        path: &Path,
        cfg: &Zen6LoopConfig,
        hidden: usize,
    ) -> Result<String> {
        let extra = cfg.num_passes - 1;
        let mut tensors: HashMap<String, Tensor> = HashMap::new();
        for p in 1..=extra {
            tensors.insert(
                format!("{PREFIX}pass_{p}.a"),
                Tensor::zeros((cfg.rank, hidden), DType::F32, &Device::Cpu)?,
            );
            tensors.insert(
                format!("{PREFIX}pass_{p}.b"),
                Tensor::zeros((hidden, cfg.rank), DType::F32, &Device::Cpu)?,
            );
            tensors.insert(
                format!("{PREFIX}pass_{p}.g"),
                Tensor::zeros(hidden, DType::F32, &Device::Cpu)?,
            );
        }
        hanzo_ml::safetensors::save(&tensors, path)?;
        let bytes = std::fs::read(path)?;
        Ok(format!("{:x}", Sha256::digest(&bytes)))
    }
}

impl Mixer for Zen6Loop {
    fn passes(&self) -> usize {
        self.max_passes
    }

    fn enter(&self, anchor: &Tensor, prev: &Tensor, pass: usize) -> Result<Tensor> {
        let clamped = pass.min(self.cfg.num_passes - 1);
        self.inner.enter(anchor, prev, clamped)
    }
}

/// Active loop state held by a Zen 6 model when loop weights are attached.
pub(crate) struct Zen6Looped {
    pub(crate) mixer: Zen6Loop,
    pub(crate) unroll: Unroll,
    pub(crate) limits: Limits,
}

#[derive(Deserialize)]
struct ManifestWrapper {
    zen6_loop: Option<Zen6LoopConfig>,
}

/// Discover `zen6_loop` config from `dir/config.json` or `dir/extras/loop_manifest.json`.
/// Returns `Ok(None)` when neither file declares `"zen6_loop"`.
pub(crate) fn discover_in_dir(dir: &Path) -> Result<Option<Zen6LoopConfig>> {
    for rel in ["config.json", "extras/loop_manifest.json"] {
        let p = dir.join(rel);
        if !p.is_file() {
            continue;
        }
        let text = std::fs::read_to_string(&p).map_err(|e| {
            hanzo_ml::Error::Msg(format!("failed to read {}: {e}", p.display()))
        })?;
        let parsed: ManifestWrapper = serde_json::from_str(&text).map_err(|e| {
            hanzo_ml::Error::Msg(format!("failed to parse {}: {e}", p.display()))
        })?;
        if let Some(cfg) = parsed.zen6_loop {
            return Ok(Some(cfg));
        }
    }
    Ok(None)
}

/// Resolve loop pass limits matching Zen 7 (`default=1`, `max=MAX_LOOP_PASSES` when loop weights
/// exist unless overridden by `--num-loops` / `ENGINE_ZEN7_MAX_PASSES` / `ENGINE_ZEN6_MAX_PASSES`).
pub(crate) fn resolve_pass_limits(has_loop_weights: bool) -> Result<Limits> {
    let read_opt = |names: &[&str]| -> Option<usize> {
        for name in names {
            if let Ok(v) = std::env::var(name) {
                if let Ok(n) = v.trim().parse::<usize>() {
                    return Some(n);
                }
            }
        }
        None
    };
    let explicit_max = read_opt(&["ENGINE_ZEN6_MAX_PASSES", "ENGINE_ZEN7_MAX_PASSES"]);
    let explicit_def = read_opt(&["ENGINE_ZEN6_DEFAULT_PASSES", "ENGINE_ZEN7_DEFAULT_PASSES"]);
    let max = match explicit_max {
        Some(n) => n,
        None if has_loop_weights => MAX_LOOP_PASSES,
        None => 1,
    };
    let default = explicit_def.unwrap_or(1);
    if max > MAX_LOOP_PASSES {
        hanzo_ml::bail!("requested max_passes={max} exceeds MAX_LOOP_PASSES={MAX_LOOP_PASSES}");
    }
    if default == 0 || default > max.max(1) {
        hanzo_ml::bail!("invalid loop limits: default={default} max={max}");
    }
    Ok(Limits { default, max })
}

/// Resolve per-sequence pass depths for a batch of size `b`, checking against attached capacity.
pub(crate) fn row_passes(looped: Option<&Zen6Looped>, passes: &[usize], b: usize) -> Result<Vec<usize>> {
    let default = looped.map_or(1, |l| l.limits.default);
    let rows = if passes.is_empty() {
        vec![default; b]
    } else if passes.len() == b {
        passes.to_vec()
    } else {
        hanzo_ml::bail!("{} pass counts for {b} sequences", passes.len());
    };
    let held = looped.map_or(1, |l| l.unroll.passes);
    if let Some(p) = rows.iter().find(|&&p| p == 0 || p > held) {
        hanzo_ml::bail!("{p} passes requested; this model holds cache for {held}");
    }
    Ok(rows)
}

/// Build the active adaptive early-exit gate from thread-local step state, if enabled.
pub(crate) fn adaptive_gate_from_step() -> Option<AdaptiveGateConfig> {
    if recurrence::step_auto_halt() {
        Some(match recurrence::step_loop_mode() {
            LoopMode::Adaptive => AdaptiveGateConfig::from_env(),
            LoopMode::Fixed => AdaptiveGateConfig::legacy_auto(recurrence::auto_halt_threshold()),
        })
    } else {
        None
    }
}

/// Expand per-decoder-layer device assignments across extra pass cache banks.
pub(crate) fn expand_layer_devices(
    looped: Option<&Zen6Looped>,
    base: &[Option<Device>],
) -> Vec<Option<Device>> {
    let Some(u) = looped.map(|l| l.unroll) else {
        return base.to_vec();
    };
    let mut out = base.to_vec();
    for c in u.layers..u.total() {
        let phys = u.start + (c - u.layers) % u.width();
        out.push(base.get(phys).cloned().flatten());
    }
    out
}

/// Map each cache layer index `0..total` to its paged-KV ordinal (`Some(kv_idx)` for attention
/// layers, `None` for recurrent layers), in the exact order of `unroll.expand(is_attn)`.
pub(crate) fn kv_ordinals(
    num_layers: usize,
    unroll: Option<&Unroll>,
    is_attn: impl Fn(usize) -> bool,
) -> Vec<Option<usize>> {
    let total = unroll.map_or(num_layers, |u| u.total());
    let mut out = vec![None; total];
    let order: Vec<usize> = match unroll {
        Some(u) => u.expand(&is_attn),
        None => (0..num_layers).filter(|&i| is_attn(i)).collect(),
    };
    for (ord, cache_idx) in order.into_iter().enumerate() {
        out[cache_idx] = Some(ord);
    }
    out
}

/// Build an unrolled `HybridCache` covering `unroll.total()` layers (stock + extra pass banks).
pub(crate) fn build_unrolled_hybrid_cache(
    unroll: &Unroll,
    is_attn: impl Fn(usize) -> bool,
    max_seq_len: usize,
    recurrent_cfg: RecurrentLayerConfig,
    device: &Device,
) -> Result<HybridCache> {
    let types: Vec<HybridLayerType> = (0..unroll.total())
        .map(|c| {
            let phys = if c >= unroll.layers {
                unroll.start + (c - unroll.layers) % unroll.width()
            } else {
                c
            };
            if is_attn(phys) {
                HybridLayerType::Attention
            } else {
                HybridLayerType::Recurrent
            }
        })
        .collect();
    let cfg = HybridCacheConfig::uniform(types, max_seq_len, recurrent_cfg);
    HybridCache::new(cfg, device)
        .map_err(|e| hanzo_ml::Error::Msg(format!("Failed to create unrolled hybrid cache: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recurrence::run_observed;

    #[test]
    fn zen6_loop_loads_verifies_sha_and_clamps_to_9_passes() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let extras = dir.path().join("extras");
        std::fs::create_dir_all(&extras)?;
        let weights_path = extras.join("zen6_loop_weights.safetensors");
        let mut cfg = Zen6LoopConfig {
            weights_file: "extras/zen6_loop_weights.safetensors".into(),
            num_passes: 3,
            core_start: 6,
            core_end: 18,
            rank: 8,
            sha256: None,
        };
        let digest = Zen6Loop::save_identity_safetensors(&weights_path, &cfg, 16)?;
        cfg.sha256 = Some(digest.clone());
        let manifest = serde_json::json!({ "zen6_loop": &cfg });
        std::fs::write(
            extras.join("loop_manifest.json"),
            serde_json::to_string_pretty(&manifest).unwrap(),
        )?;

        let found = discover_in_dir(dir.path())?.expect("manifest discovered");
        let loop_mixer = Zen6Loop::load(
            &dir.path().join(&found.weights_file),
            &found,
            Zen6LoopShape {
                hidden: 16,
                layers: 24,
            },
            &Device::Cpu,
        )?
        .with_max_passes(9);
        assert_eq!(loop_mixer.passes(), 9);
        assert_eq!(loop_mixer.trained_passes(), 3);
        assert_eq!(loop_mixer.sha256(), digest);

        // Tampered sha256 fails closed.
        let mut bad_cfg = found.clone();
        bad_cfg.sha256 = Some("0".repeat(64));
        assert!(Zen6Loop::load(
            &dir.path().join(&bad_cfg.weights_file),
            &bad_cfg,
            Zen6LoopShape {
                hidden: 16,
                layers: 24,
            },
            &Device::Cpu,
        )
        .is_err());

        // Identity mixer: pass 1..9 runs cleanly and auto-halts early.
        let u = Unroll::new(24, 6, 18, 9)?;
        let anchor = Tensor::ones((1, 2, 16), DType::F32, &Device::Cpu)?;
        let (states, trace) = run_observed(
            Some(&loop_mixer),
            &u,
            9,
            anchor.clone(),
            Some(0.08),
            true,
            |_call, h| Ok(h),
        )?;
        assert_eq!(states.len(), 2);
        assert!(trace.halted_early);

        // Full 9-pass unroll without early halt executes all 9 passes cleanly.
        let (states9, trace9) =
            run_observed(Some(&loop_mixer), &u, 9, anchor, None, true, |_call, h| {
                Ok(h)
            })?;
        assert_eq!(states9.len(), 9);
        assert_eq!(trace9.passes_executed, 9);
        Ok(())
    }
}
