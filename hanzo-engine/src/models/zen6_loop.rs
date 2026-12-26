//! Single-stream recurrent span loop mixer for Zen 6 dense & MoE models (`Qwen3.5` / `Qwen3.8`),
//! implementing [`crate::recurrence::Mixer`] via [`crate::recurrence::LowRank`].
//!
//! All pass scheduling, cache unrolling, device expansion, SHA-256 verification, and telemetry
//! live orthogonally in [`crate::recurrence`]; this module owns only the `zen6_loop` safetensors
//! schema and config discovery.

#[cfg(test)]
use std::collections::HashMap;
use std::path::Path;

use hanzo_ml::{DType, Device, Result, Tensor};
use serde::{Deserialize, Serialize};
#[cfg(test)]
use sha2::{Digest, Sha256};

use crate::recurrence::{self, LowRank, Mixer, MAX_PASSES};

const PREFIX: &str = "zen6_loop.";

/// `config.json["zen6_loop"]` (or generic `"loop"`) / `extras/loop_manifest.json`.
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

/// Loaded single-stream low-rank loop mixer with fixed-point clamping above `cfg.num_passes`.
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
        if cfg.num_passes < 2 || cfg.num_passes > MAX_PASSES {
            hanzo_ml::bail!(
                "zen6_loop num_passes={} must be in 2..={MAX_PASSES}",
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
        let (bytes, digest) =
            recurrence::read_verified_bytes(path, cfg.sha256.as_deref(), "zen6_loop")?;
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
        self.max_passes = max_passes.clamp(self.cfg.num_passes, MAX_PASSES);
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

#[derive(Deserialize)]
struct ManifestWrapper {
    #[serde(alias = "loop")]
    zen6_loop: Option<Zen6LoopConfig>,
}

/// Discover `zen6_loop` (or generic `loop`) config from `dir/config.json` or
/// `dir/extras/loop_manifest.json`. Returns `Ok(None)` when neither file declares one.
pub(crate) fn discover_in_dir(dir: &Path) -> Result<Option<Zen6LoopConfig>> {
    for rel in ["config.json", "extras/loop_manifest.json"] {
        let p = dir.join(rel);
        if !p.is_file() {
            continue;
        }
        let raw = hanzo_quant::pinned::read(&p)
            .map_err(|e| hanzo_ml::Error::Msg(format!("failed to read {}: {e}", p.display())))?;
        let text = String::from_utf8(raw).map_err(|e| {
            hanzo_ml::Error::Msg(format!("invalid UTF-8 in {}: {e}", p.display()))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recurrence::{run_observed, Unroll};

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
