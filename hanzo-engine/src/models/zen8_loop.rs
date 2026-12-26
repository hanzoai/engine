//! **Zen 8 Loop (`Zen8Loop`)** — evolvable continual-learning depth-recurrence mixer.
//!
//! Keeps [`crate::models::zen7_loop::Zen7Loop`] 100% locked for published Zen 7 checkpoints while
//! giving Zen 8 an independent, versioned evolution surface (`config.json["zen8_loop"]`,
//! `zen8_loop.json`, `zen8_loop_weights.safetensors`) that composes cleanly on top of
//! [`crate::recurrence::Mixer`] and [`crate::zen8`]:
//!
//! - **Zero duplication**: delegates multi-stream open-channel + MoE router `pass_bias` tensor
//!   loading and math directly to [`Zen7Loop`], accepting either native `"zen8_loop."` tensors or
//!   locked `"zen7_loop."` tensors when bootstrapping Zen 8 from a Zen 7 checkpoint.
//! - **Evolvable surface**: versioned `schema_version`, per-pass `pass_residual_scales` gain
//!   modulation (`anchor + scale * (entry - anchor)` on passes `p >= 1`), `adaptive_ttt_coupling`
//!   for coordinating loop passes with [`crate::zen8`] TTT-E2E / DeltaProduct state, and optional
//!   `continual_delta_budget` norm caps.
//! - **Orthogonal dispatch**: [`HybridLoop`] composes `Zen7(Zen7Loop)` (locked) and
//!   `Zen8(Zen8Loop)` (evolvable) behind a single [`Mixer`] implementation for
//!   `recurrence::LoopedState<HybridLoop>`.

use std::path::{Path, PathBuf};

use hanzo_ml::{Device, Result, Tensor};
use serde::{Deserialize, Serialize};

use crate::models::zen7_loop::{self, LoopConfig, Shape, Zen7Loop};
use crate::recurrence::{Mixer, MAX_PASSES};

/// Native tensor prefix for Zen 8 loop checkpoints.
pub(crate) const PREFIX: &str = "zen8_loop.";
const ZEN7_PREFIX: &str = "zen7_loop.";

/// Current Zen 8 loop schema version.
pub(crate) const SCHEMA_VERSION: u32 = 1;

/// Maximum number of recurrent span passes supported by Zen 8 (`crate::recurrence::MAX_PASSES`).
pub(crate) const MAX_LOOP_PASSES: usize = MAX_PASSES;

fn default_schema_version() -> u32 {
    SCHEMA_VERSION
}

/// `config.json["zen8_loop"]` or sibling `zen8_loop.json`.
///
/// Flattens the proven multi-stream open-channel [`LoopConfig`] foundation and layers Zen 8's
/// evolvable schema and continual-learning loop parameters on top without modifying Zen 7.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub(crate) struct Zen8LoopConfig {
    /// Monotonic Zen 8 loop schema version (`>= 1`).
    #[serde(default = "default_schema_version")]
    pub(crate) schema_version: u32,
    /// Shared open-channel span, pass count, mixer layers, and router `pass_bias` metadata.
    #[serde(flatten)]
    pub(crate) base: LoopConfig,
    /// Optional per-pass residual modulation applied to [`Zen8Loop::entry`] on passes `p >= 1`
    /// (`anchor + scale * (entry_out - anchor)`). Empty = exact `1.0` pass-through.
    #[serde(default)]
    pub(crate) pass_residual_scales: Vec<f32>,
    /// Whether recurrent passes may couple with `crate::zen8` TTT-E2E / DeltaProduct adaptation.
    #[serde(default)]
    pub(crate) adaptive_ttt_coupling: bool,
    /// Optional per-pass continual fast-weight norm cap (`> 0.0` when set).
    #[serde(default)]
    pub(crate) continual_delta_budget: Option<f32>,
}

impl Zen8LoopConfig {
    pub(crate) fn check(&self, shape: &Shape) -> Result<()> {
        if self.schema_version == 0 || self.schema_version > SCHEMA_VERSION {
            hanzo_ml::bail!(
                "zen8_loop.schema_version {} is unsupported (supported: 1..={SCHEMA_VERSION})",
                self.schema_version
            );
        }
        self.base.check(shape)?;
        for (i, &s) in self.pass_residual_scales.iter().enumerate() {
            if !s.is_finite() {
                hanzo_ml::bail!("zen8_loop.pass_residual_scales[{i}] is non-finite ({s})");
            }
        }
        if let Some(budget) = self.continual_delta_budget {
            if !budget.is_finite() || budget <= 0.0 {
                hanzo_ml::bail!(
                    "zen8_loop.continual_delta_budget must be finite and > 0, got {budget}"
                );
            }
        }
        Ok(())
    }

    pub(crate) fn residual_scale_for_pass(&self, pass: usize) -> f32 {
        if self.pass_residual_scales.is_empty() || pass == 0 {
            return 1.0;
        }
        let idx = (pass - 1).min(self.pass_residual_scales.len() - 1);
        self.pass_residual_scales[idx]
    }
}

/// Default Zen 8 35B-A3B loop schema (40 layers, 256 experts, 3 passes over core `12..28`).
pub(crate) fn default_zen8_35b_config(weights_file: String) -> Zen8LoopConfig {
    Zen8LoopConfig {
        schema_version: SCHEMA_VERSION,
        base: zen7_loop::default_zen7_35b_config(weights_file),
        pass_residual_scales: Vec::new(),
        adaptive_ttt_coupling: true,
        continual_delta_budget: None,
    }
}

fn read_text(path: &Path) -> std::io::Result<String> {
    String::from_utf8(hanzo_quant::pinned::read(path)?)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
}

/// Detect whether `path` stores native `"zen8_loop."` tensors or locked `"zen7_loop."` tensors
/// (allowing Zen 8 checkpoints to bootstrap directly from locked Zen 7 loop weights).
fn detect_tensor_prefix(path: &Path) -> Result<&'static str> {
    let bytes = hanzo_quant::pinned::read(path).map_err(|e| {
        hanzo_ml::Error::Msg(format!("zen8 loop weights {}: {e}", path.display()))
    })?;
    let st = safetensors::SafeTensors::deserialize(&bytes)
        .map_err(|e| hanzo_ml::Error::Msg(format!("zen8 loop weights: {e}")))?;
    if st.names().iter().any(|n| n.starts_with(PREFIX)) {
        Ok(PREFIX)
    } else if st.names().iter().any(|n| n.starts_with(ZEN7_PREFIX)) {
        Ok(ZEN7_PREFIX)
    } else {
        Ok(PREFIX)
    }
}

/// Discover a sibling `zen8_loop` config in `dir`:
/// 1. `dir/config.json["zen8_loop"]`,
/// 2. `dir/zen8_loop.json`,
/// 3. Zen 8 35B default schema when `dir/zen8_loop_weights.safetensors` sits beside a 40-layer,
///    256-expert model.
pub(crate) fn discover_in_dir(dir: &Path, shape: &Shape) -> Result<Option<Zen8LoopConfig>> {
    let config_json = dir.join("config.json");
    if config_json.is_file() {
        let raw = read_text(&config_json).map_err(|e| {
            hanzo_ml::Error::Msg(format!("zen8 loop config {}: {e}", config_json.display()))
        })?;
        let val: serde_json::Value = serde_json::from_str(&raw).map_err(|e| {
            hanzo_ml::Error::Msg(format!("zen8 loop config {}: {e}", config_json.display()))
        })?;
        if let Some(loop_val) = val.get("zen8_loop") {
            if !loop_val.is_null() {
                let cfg: Zen8LoopConfig = serde_json::from_value(loop_val.clone()).map_err(|e| {
                    hanzo_ml::Error::Msg(format!(
                        "zen8_loop section in {}: {e}",
                        config_json.display()
                    ))
                })?;
                return Ok(Some(cfg));
            }
        }
    }

    let sidecar_json = dir.join("zen8_loop.json");
    if sidecar_json.is_file() {
        let raw = read_text(&sidecar_json).map_err(|e| {
            hanzo_ml::Error::Msg(format!("zen8 loop config {}: {e}", sidecar_json.display()))
        })?;
        let cfg: Zen8LoopConfig = serde_json::from_str(&raw).map_err(|e| {
            hanzo_ml::Error::Msg(format!("zen8 loop config {}: {e}", sidecar_json.display()))
        })?;
        return Ok(Some(cfg));
    }

    if dir.join("zen8_loop_weights.safetensors").is_file()
        && shape.layers == 40
        && shape.experts == 256
    {
        return Ok(Some(default_zen8_35b_config(
            "zen8_loop_weights.safetensors".into(),
        )));
    }

    Ok(None)
}

/// Discover a [`Zen8LoopConfig`] matching an explicit Zen 8 loop weights `.safetensors` path.
pub(crate) fn discover_for_weights_file(
    weights_path: &Path,
    shape: &Shape,
) -> Result<Option<Zen8LoopConfig>> {
    if weights_path.is_dir() {
        return discover_in_dir(weights_path, shape);
    }
    if !weights_path.is_file() {
        hanzo_ml::bail!(
            "zen8 loop weights file does not exist: {}",
            weights_path.display()
        );
    }
    let file_name = weights_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("zen8_loop_weights.safetensors")
        .to_string();
    if let Some(parent) = weights_path.parent() {
        if let Some(mut cfg) = discover_in_dir(parent, shape)? {
            if cfg.base.weights_file != file_name {
                cfg.base.weights_file = file_name;
                cfg.base.sha256 = None;
            }
            return Ok(Some(cfg));
        }
    }
    if file_name.starts_with("zen8_loop") && shape.layers == 40 && shape.experts == 256 {
        return Ok(Some(default_zen8_35b_config(file_name)));
    }
    Ok(None)
}

/// Existing Zen 8 loop sidecar files in `dir` for cryptographic boot measurement.
pub(crate) fn sidecar_files(dir: &Path) -> Vec<PathBuf> {
    let named = |file: &str, key: &[&str]| -> Option<String> {
        let raw = read_text(&dir.join(file)).ok()?;
        let mut v: serde_json::Value = serde_json::from_str(&raw).ok()?;
        for k in key {
            v = v.get(*k)?.clone();
        }
        v.as_str().map(str::to_string)
    };
    let mut names = vec![
        "zen8_loop.json".to_string(),
        "zen8_loop_weights.safetensors".to_string(),
    ];
    names.extend(named("config.json", &["zen8_loop", "weights_file"]));
    names.extend(named("zen8_loop.json", &["weights_file"]));
    names
        .into_iter()
        .map(|n| dir.join(n))
        .filter(|p| p.is_file())
        .collect()
}

/// Evolvable Zen 8 recurrent span mixer composing [`Zen7Loop`]'s open-channel engine with
/// Zen 8's versioned continual-loop controls.
pub(crate) struct Zen8Loop {
    cfg: Zen8LoopConfig,
    inner: Zen7Loop,
}

impl Zen8Loop {
    /// Load and validate `path` against `cfg` and `shape` onto `device`.
    /// Accepts native `"zen8_loop."` tensor names or locked `"zen7_loop."` tensor names.
    pub(crate) fn load(
        path: &Path,
        cfg: &Zen8LoopConfig,
        shape: Shape,
        device: &Device,
    ) -> Result<Self> {
        cfg.check(&shape)?;
        let prefix = detect_tensor_prefix(path)?;
        let inner =
            Zen7Loop::load_with_prefix(path, &cfg.base, shape, device, prefix, "zen8 loop")?;
        Ok(Self {
            cfg: cfg.clone(),
            inner,
        })
    }

    pub(crate) fn with_max_passes(mut self, max_passes: usize) -> Self {
        self.inner = self.inner.with_max_passes(max_passes);
        self
    }

    pub(crate) fn trained_passes(&self) -> usize {
        self.inner.trained_passes()
    }

    pub(crate) fn span_layers(&self) -> usize {
        self.inner.span_layers()
    }

    pub(crate) fn sha256(&self) -> &str {
        self.inner.sha256()
    }

    pub(crate) fn span(&self) -> (usize, usize) {
        self.inner.span()
    }

    #[allow(dead_code)]
    pub(crate) fn schema_version(&self) -> u32 {
        self.cfg.schema_version
    }

    #[allow(dead_code)]
    pub(crate) fn adaptive_ttt_coupling(&self) -> bool {
        self.cfg.adaptive_ttt_coupling
    }

    #[allow(dead_code)]
    pub(crate) fn continual_delta_budget(&self) -> Option<f32> {
        self.cfg.continual_delta_budget
    }
}

impl Mixer for Zen8Loop {
    fn passes(&self) -> usize {
        self.inner.passes()
    }

    fn enter(&self, anchor: &Tensor, prev: &Tensor, pass: usize) -> Result<Tensor> {
        let out = self.inner.enter(anchor, prev, pass)?;
        let scale = self.cfg.residual_scale_for_pass(pass);
        if (scale - 1.0).abs() <= f32::EPSILON {
            return Ok(out);
        }
        let delta = out.broadcast_sub(anchor)?;
        anchor.broadcast_add(&(delta * f64::from(scale))?)
    }

    fn carry(
        &self,
        layer: usize,
        h: &Tensor,
        prev: &Tensor,
        pass: usize,
    ) -> Result<Option<Tensor>> {
        self.inner.carry(layer, h, prev, pass)
    }

    fn router_bias(&self, layer: usize, pass: usize) -> Option<&Tensor> {
        self.inner.router_bias(layer, pass)
    }
}

/// Composable hybrid-MoE loop mixer dispatching strictly between locked [`Zen7Loop`] and
/// evolvable [`Zen8Loop`] with zero runtime overhead.
pub(crate) enum HybridLoop {
    Zen7(Zen7Loop),
    Zen8(Zen8Loop),
}

impl HybridLoop {
    pub(crate) fn kind(&self) -> &'static str {
        match self {
            Self::Zen7(_) => "zen7",
            Self::Zen8(_) => "zen8",
        }
    }

    pub(crate) fn trained_passes(&self) -> usize {
        match self {
            Self::Zen7(m) => m.trained_passes(),
            Self::Zen8(m) => m.trained_passes(),
        }
    }

    pub(crate) fn span_layers(&self) -> usize {
        match self {
            Self::Zen7(m) => m.span_layers(),
            Self::Zen8(m) => m.span_layers(),
        }
    }

    pub(crate) fn sha256(&self) -> &str {
        match self {
            Self::Zen7(m) => m.sha256(),
            Self::Zen8(m) => m.sha256(),
        }
    }

    pub(crate) fn span(&self) -> (usize, usize) {
        match self {
            Self::Zen7(m) => m.span(),
            Self::Zen8(m) => m.span(),
        }
    }
}

impl Mixer for HybridLoop {
    fn passes(&self) -> usize {
        match self {
            Self::Zen7(m) => m.passes(),
            Self::Zen8(m) => m.passes(),
        }
    }

    fn enter(&self, anchor: &Tensor, prev: &Tensor, pass: usize) -> Result<Tensor> {
        match self {
            Self::Zen7(m) => m.enter(anchor, prev, pass),
            Self::Zen8(m) => m.enter(anchor, prev, pass),
        }
    }

    fn carry(
        &self,
        layer: usize,
        h: &Tensor,
        prev: &Tensor,
        pass: usize,
    ) -> Result<Option<Tensor>> {
        match self {
            Self::Zen7(m) => m.carry(layer, h, prev, pass),
            Self::Zen8(m) => m.carry(layer, h, prev, pass),
        }
    }

    fn router_bias(&self, layer: usize, pass: usize) -> Option<&Tensor> {
        match self {
            Self::Zen7(m) => m.router_bias(layer, pass),
            Self::Zen8(m) => m.router_bias(layer, pass),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::zen7_loop::tests as zen7_fixture;
    use hanzo_ml::DType;

    fn tiny_zen7_fixture(dir: &Path) -> Result<(LoopConfig, Shape, PathBuf)> {
        let shape = Shape {
            streams: zen7_fixture::N,
            hidden: zen7_fixture::H,
            layers: 8,
            experts: zen7_fixture::EXPERTS,
        };
        let lc = zen7_fixture::cfg(3, (2, 6), &[3, 5]);
        let bytes = zen7_fixture::file(&lc, &shape, false);
        let path = dir.join(&lc.weights_file);
        std::fs::write(&path, bytes)?;
        Ok((lc, shape, path))
    }

    fn rewrite_prefix_safetensors(src: &Path, dst: &Path, from: &str, to: &str) -> Result<()> {
        let raw = std::fs::read(src)?;
        let loaded = hanzo_ml::safetensors::load_buffer(&raw, &Device::Cpu)?;
        let renamed: std::collections::HashMap<String, Tensor> = loaded
            .into_iter()
            .map(|(k, v)| (k.replace(from, to), v))
            .collect();
        hanzo_ml::safetensors::save(&renamed, dst)?;
        Ok(())
    }

    #[test]
    fn zen8_loop_loads_native_zen8_prefix_and_evolves_residual_scale() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (zen7_cfg, shape, zen7_path) = tiny_zen7_fixture(dir.path())?;
        let zen8_path = dir.path().join("zen8_loop_weights.safetensors");
        rewrite_prefix_safetensors(&zen7_path, &zen8_path, ZEN7_PREFIX, PREFIX)?;

        let mut base_cfg = zen7_cfg.clone();
        base_cfg.weights_file = "zen8_loop_weights.safetensors".into();
        base_cfg.sha256 = None;

        let zen7 = Zen7Loop::load(&zen7_path, &zen7_cfg, shape, &Device::Cpu)?;
        let cfg_id = Zen8LoopConfig {
            schema_version: SCHEMA_VERSION,
            base: base_cfg.clone(),
            pass_residual_scales: vec![],
            adaptive_ttt_coupling: true,
            continual_delta_budget: Some(0.25),
        };
        let zen8_id = Zen8Loop::load(&zen8_path, &cfg_id, shape, &Device::Cpu)?;
        assert_eq!(zen8_id.schema_version(), SCHEMA_VERSION);
        assert!(zen8_id.adaptive_ttt_coupling());
        assert_eq!(zen8_id.continual_delta_budget(), Some(0.25));

        let anchor = Tensor::arange(0f32, (shape.streams * shape.hidden) as f32, &Device::Cpu)?
            .reshape((1, 1, shape.streams, shape.hidden))?
            .to_dtype(DType::F32)?;
        let prev = ((&anchor * 0.5)? + 0.25)?;

        let out7 = zen7.enter(&anchor, &prev, 1)?;
        let out8_id = zen8_id.enter(&anchor, &prev, 1)?;
        let max_diff = (&out8_id - &out7)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        assert!(
            max_diff < 1e-6,
            "identity Zen8Loop must match Zen7Loop: {max_diff}"
        );

        // Evolving pass_residual_scales = [0.5] halves the residual delta cleanly while Zen 7 stays untouched.
        let cfg_scaled = Zen8LoopConfig {
            pass_residual_scales: vec![0.5, 0.25],
            ..cfg_id
        };
        let zen8_scaled = Zen8Loop::load(&zen8_path, &cfg_scaled, shape, &Device::Cpu)?;
        let out8_half = zen8_scaled.enter(&anchor, &prev, 1)?;
        let delta = (&out7 - &anchor)?;
        let scaled = (&delta * 0.5)?;
        let expected = (&anchor + &scaled)?;
        let scale_diff = (&out8_half - &expected)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        assert!(scale_diff < 1e-5, "scaled Zen8Loop mismatch: {scale_diff}");
        Ok(())
    }

    #[test]
    fn zen8_loop_bootstraps_from_locked_zen7_weights_and_discovers_independently() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (zen7_cfg, shape, zen7_path) = tiny_zen7_fixture(dir.path())?;
        let cfg = Zen8LoopConfig {
            schema_version: SCHEMA_VERSION,
            base: zen7_cfg.clone(),
            pass_residual_scales: vec![1.0],
            adaptive_ttt_coupling: true,
            continual_delta_budget: None,
        };
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::json!({ "zen8_loop": cfg }).to_string(),
        )?;

        let discovered = discover_in_dir(dir.path(), &shape)?.expect("zen8_loop discovered");
        assert_eq!(discovered.schema_version, SCHEMA_VERSION);
        assert!(zen7_loop::discover_in_dir(dir.path(), &shape)?.is_none());

        let mixer = HybridLoop::Zen8(Zen8Loop::load(&zen7_path, &discovered, shape, &Device::Cpu)?);
        assert_eq!(mixer.kind(), "zen8");
        assert_eq!(mixer.trained_passes(), zen7_cfg.num_passes);
        assert_eq!(mixer.span(), (zen7_cfg.core_start, zen7_cfg.core_end));
        Ok(())
    }

    #[test]
    fn zen8_loop_rejects_invalid_schema_or_non_finite_evolution_params() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (zen7_cfg, shape, _) = tiny_zen7_fixture(dir.path())?;

        let bad_schema = Zen8LoopConfig {
            schema_version: 99,
            base: zen7_cfg.clone(),
            pass_residual_scales: vec![],
            adaptive_ttt_coupling: false,
            continual_delta_budget: None,
        };
        assert!(bad_schema.check(&shape).is_err());

        let bad_scale = Zen8LoopConfig {
            schema_version: SCHEMA_VERSION,
            base: zen7_cfg.clone(),
            pass_residual_scales: vec![f32::NAN],
            adaptive_ttt_coupling: false,
            continual_delta_budget: None,
        };
        assert!(bad_scale.check(&shape).is_err());

        let bad_budget = Zen8LoopConfig {
            schema_version: SCHEMA_VERSION,
            base: zen7_cfg,
            pass_residual_scales: vec![],
            adaptive_ttt_coupling: false,
            continual_delta_budget: Some(0.0),
        };
        assert!(bad_budget.check(&shape).is_err());
        Ok(())
    }
}
