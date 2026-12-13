//! Native Loop-in-Middle recurrent execution runtime.
//!
//! Defines a lightweight, architecture-agnostic recurrence interface ([`RecurrentLoopConfig`] and
//! [`RecurrentPassHook`]) together with the concrete multi-stream hyper-connection + MoE router
//! `pass_bias` runtime ([`LoopRuntime`], [`LoopConfig`], [`LoopWeights`]).
//!
//! Checkpoint files use the `zen7_loop` JSON/safetensors schema (`config.json["zen7_loop"]`,
//! `zen7_loop_weights.safetensors`, tensor keys `zen7_loop.open_channel.*` and
//! `zen7_loop.pass_bias`).
//!
//! ## Single-pass bypass invariant
//! When `active_passes == 1` (or no loop runtime is attached), callers MUST bypass all recurrence
//! hooks — including `RMSMatch` normalization and `pass_bias` — so single-pass execution is
//! bit-identical to running without loop weights.
//!
//! ## Per-pass cache semantics
//! Prelude (`0..core_start`), Pass 0 (`core_start..core_end`), and Coda (`core_end..num_layers`)
//! use the model's primary [`crate::kv_cache::HybridCache`] (and PagedAttention when active).
//! Extra passes `p = 1..T` each own independent per-slot KV, QSA-index, and GDN recurrent state
//! pools inside [`LoopPassCaches`], preventing duplicate KV token insertions and cross-pass GDN
//! state corruption while preserving per-request isolation across concurrent sequences.

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use hanzo_ml::{DType, Device, IndexOp, Result, Tensor, D};
use serde::{Deserialize, Serialize};

use crate::kv_cache::{KvCache, RecurrentLayerConfig, RecurrentStatePool};

/// RMSNorm / RMSMatch epsilon matching Open-Channel v4 (`1e-6`).
pub const RMS_EPS: f64 = 1e-6;

/// Canonical sidecar safetensors filename referenced by `config.json["zen7_loop"]`.
pub const DEFAULT_WEIGHTS_FILE: &str = "zen7_loop_weights.safetensors";

/// Maximum recurrent passes supported natively (`1..=3`).
pub const MAX_SUPPORTED_PASSES: usize = 3;

/// Primary environment variable overriding the runtime default pass count (`1`, `2`, or `3`).
pub const ENV_LOOP_PASSES: &str = "HANZO_LOOP_PASSES";

/// Legacy/checkpoint-aligned environment variable alias for `HANZO_LOOP_PASSES`.
pub const ENV_ZEN7_LOOP_PASSES: &str = "HANZO_ZEN7_LOOP_PASSES";

// ---------------------------------------------------------------------------
// Architecture-agnostic recurrence traits
// ---------------------------------------------------------------------------

/// Configuration contract for any Loop-in-Middle recurrent architecture.
pub trait RecurrentLoopConfig: Send + Sync {
    /// Inclusive-exclusive decoder layer range `[core_start, core_end)` executed recurrently.
    fn core_range(&self) -> Range<usize>;

    /// Runtime default number of passes (`1..=max_passes()`).
    fn default_passes(&self) -> usize;

    /// Maximum number of passes supported by the loaded recurrence weights.
    fn max_passes(&self) -> usize;
}

/// Architecture-agnostic hook invoked by a decoder forward loop across recurrent passes.
///
/// Future single-stream architectures (`zen6-nano`, `zen6`, `zen5`) can implement this trait
/// without modifying scheduler or cache-manager plumbing.
pub trait RecurrentPassHook: RecurrentLoopConfig {
    /// Resolve and validate the effective pass count for one forward (`None` uses runtime default).
    fn resolve_passes(&self, override_passes: Option<usize>) -> Result<usize>;

    /// Compute Core entry state `x_p` for pass `pass_id >= 1` from Prelude output `anchor` and
    /// previous pass Core exit `s_prev`.
    fn on_core_entry(&self, anchor: &Tensor, s_prev: &Tensor, pass_id: usize) -> Result<Tensor>;

    /// Optionally mix hidden state `x` before executing Core layer `layer_idx` during pass
    /// `pass_id >= 1`, using the previous pass Core exit `s_prev`.
    fn on_layer_entry(
        &self,
        layer_idx: usize,
        x: &Tensor,
        s_prev: &Tensor,
        pass_id: usize,
    ) -> Result<Tensor>;

    /// Optional MoE router logit bias `[num_experts]` (F32) for `(pass_id >= 1, layer_idx)`.
    fn router_bias(&self, pass_id: usize, layer_idx: usize) -> Result<Option<Tensor>>;
}

// ---------------------------------------------------------------------------
// LoopConfig (parsed from `config.json["zen7_loop"]`)
// ---------------------------------------------------------------------------

/// Strategy used by [`HCWorkspaceEntry`] to scale normalized `s_prev` (`ns`) before blending with
/// `anchor`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SHatMode {
    /// Match per-stream RMS of `ns` to `anchor` (`rms_match(ns, af)`).
    #[default]
    RmsMatch,
    /// Multiply `ns` directly by `rms(anchor)` (`ns * ref_rms`).
    MulRefRms,
}

fn default_architecture() -> String {
    "Zen7-35B-A3B-Loop".to_string()
}

fn default_weights_file() -> String {
    DEFAULT_WEIGHTS_FILE.to_string()
}

fn default_num_passes() -> usize {
    3
}

fn default_delta_rms_match() -> bool {
    true
}

/// Declarative Loop-in-Middle configuration stored under `config.json["zen7_loop"]`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct LoopConfig {
    #[serde(default = "default_architecture")]
    pub architecture: String,
    #[serde(default = "default_weights_file")]
    pub weights_file: String,
    #[serde(default = "default_num_passes")]
    pub num_passes: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub mixer_layers: Vec<usize>,
    #[serde(default)]
    pub s_hat_mode: SHatMode,
    #[serde(default = "default_delta_rms_match")]
    pub delta_rms_match: bool,
    pub pass_bias_shape: [usize; 3],
}

impl LoopConfig {
    /// Canonical default schema matching `zenlm/zen7-35b-a3b`.
    pub fn zen7_35b_default() -> Self {
        Self {
            architecture: default_architecture(),
            weights_file: default_weights_file(),
            num_passes: 3,
            core_start: 12,
            core_end: 28,
            mixer_layers: vec![15, 19, 23, 27],
            s_hat_mode: SHatMode::RmsMatch,
            delta_rms_match: true,
            pass_bias_shape: [2, 16, 256],
        }
    }

    /// Number of Core layers (`core_end - core_start`).
    pub fn core_layers(&self) -> usize {
        self.core_end.saturating_sub(self.core_start)
    }

    /// Number of trained extra passes stored in the sidecar (`pass_bias_shape[0]`).
    pub fn num_extra_passes(&self) -> usize {
        self.pass_bias_shape[0]
    }

    /// Maximum passes supported by the checkpoint (`1 + num_extra_passes`).
    pub fn max_trained_passes(&self) -> usize {
        1 + self.num_extra_passes()
    }

    /// Number of routed experts declared by `pass_bias_shape[2]`.
    pub fn num_experts(&self) -> usize {
        self.pass_bias_shape[2]
    }

    /// Exact number of safetensors entries expected in `weights_file`.
    ///
    /// For `num_extra_passes = 2` and `4` mixer layers: `4 + 6 + 12 + 32 + 1 = 55`.
    pub fn expected_tensor_count(&self) -> usize {
        let p = self.num_extra_passes();
        let m = self.mixer_layers.len();
        4 + 3 * p + 3 * m + 4 * m * p + 1
    }

    /// Validate invariants against the host model's `num_layers` and `num_experts`.
    pub fn validate(&self, num_layers: usize, num_experts: usize) -> Result<()> {
        if self.weights_file.trim().is_empty() {
            hanzo_ml::bail!("loop config: weights_file must not be empty");
        }
        if self.num_passes == 0 || self.num_passes > MAX_SUPPORTED_PASSES {
            hanzo_ml::bail!(
                "loop config: num_passes must be in 1..={MAX_SUPPORTED_PASSES}, got {}",
                self.num_passes
            );
        }
        if self.core_start >= self.core_end || self.core_end > num_layers {
            hanzo_ml::bail!(
                "loop config: invalid core range {}..{} for {num_layers}-layer model",
                self.core_start,
                self.core_end
            );
        }
        let mut seen = HashSet::with_capacity(self.mixer_layers.len());
        for &lid in &self.mixer_layers {
            if lid < self.core_start || lid >= self.core_end {
                hanzo_ml::bail!(
                    "loop config: mixer layer {lid} outside core range {}..{}",
                    self.core_start,
                    self.core_end
                );
            }
            if !seen.insert(lid) {
                hanzo_ml::bail!("loop config: duplicate mixer layer {lid}");
            }
        }
        let [extra_passes, core_len, pb_experts] = self.pass_bias_shape;
        if extra_passes == 0 || extra_passes > MAX_SUPPORTED_PASSES - 1 {
            hanzo_ml::bail!(
                "loop config: pass_bias_shape[0] (extra passes) must be in 1..={}, got {extra_passes}",
                MAX_SUPPORTED_PASSES - 1
            );
        }
        if self.num_passes > 1 + extra_passes {
            hanzo_ml::bail!(
                "loop config: num_passes {} exceeds trained pass capacity {}",
                self.num_passes,
                1 + extra_passes
            );
        }
        if core_len != self.core_layers() {
            hanzo_ml::bail!(
                "loop config: pass_bias_shape[1] ({core_len}) != core_end - core_start ({})",
                self.core_layers()
            );
        }
        if pb_experts != num_experts {
            hanzo_ml::bail!(
                "loop config: pass_bias_shape[2] ({pb_experts}) != model num_experts ({num_experts})"
            );
        }
        Ok(())
    }
}

/// Parse an environment pass-count string (`"1"`, `"2"`, `"3"`) bounded by `max_passes`.
pub fn parse_pass_count(raw: &str, max_passes: usize) -> Result<usize> {
    let parsed: usize = raw
        .trim()
        .parse()
        .map_err(|e| hanzo_ml::Error::Msg(format!("invalid loop pass count `{raw}`: {e}")))?;
    if parsed == 0 || parsed > max_passes || parsed > MAX_SUPPORTED_PASSES {
        hanzo_ml::bail!(
            "loop pass count {parsed} out of supported range 1..={}",
            max_passes.min(MAX_SUPPORTED_PASSES)
        );
    }
    Ok(parsed)
}

fn env_pass_override(max_passes: usize) -> Result<Option<usize>> {
    for key in [ENV_LOOP_PASSES, ENV_ZEN7_LOOP_PASSES] {
        if let Ok(val) = std::env::var(key) {
            if !val.trim().is_empty() {
                return Ok(Some(parse_pass_count(&val, max_passes)?));
            }
        }
    }
    Ok(None)
}

// ---------------------------------------------------------------------------
// Exact Open-Channel v4 Mathematical Operators
// ---------------------------------------------------------------------------

/// Per-stream FP32 RMSNorm with `(1.0 + weight)` zero-centered parameterization:
/// `xf * rsqrt(mean(xf^2, -1) + eps) * (1.0 + weight)`.
pub fn grouped_rms_norm_zero_centered(x4: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let xf = x4.to_dtype(DType::F32)?;
    let mean_sq = xf.sqr()?.mean_keepdim(D::Minus1)?;
    let inv_rms = (mean_sq + eps)?.sqrt()?.recip()?;
    let w = (weight.to_dtype(DType::F32)? + 1.0)?;
    xf.broadcast_mul(&inv_rms)?.broadcast_mul(&w)
}

/// Match per-stream RMS of `src` to `ref_t` along the last axis in FP32:
/// `src_f * (sqrt(mean(ref_f^2) + eps) / sqrt(mean(src_f^2) + eps))`.
pub fn rms_match(src: &Tensor, ref_t: &Tensor, eps: f64) -> Result<Tensor> {
    let src_f = src.to_dtype(DType::F32)?;
    let ref_f = ref_t.to_dtype(DType::F32)?;
    let src_rms = (src_f.sqr()?.mean_keepdim(D::Minus1)? + eps)?.sqrt()?;
    let ref_rms = (ref_f.sqr()?.mean_keepdim(D::Minus1)? + eps)?.sqrt()?;
    src_f.broadcast_mul(&(ref_rms / src_rms)?)
}

/// Low-rank two-stage BF16 projection `((x.to(BF16) @ a_bf16) @ b_bf16).to(F32)`.
///
/// On CPU, `hanzo_ml` executes BF16-rounded F32 matmul stages so BF16 rounding semantics match
/// GPU/MLX BF16 GEMMs without requiring a native CPU BF16 BLAS kernel.
fn low_rank_bf16_proj(x_f32: &Tensor, a_bf16: &Tensor, b_bf16: &Tensor) -> Result<Tensor> {
    if x_f32.device().is_cpu() {
        let x_q = x_f32.to_dtype(DType::BF16)?.to_dtype(DType::F32)?;
        let a_f32 = a_bf16.to_dtype(DType::F32)?;
        let mid = x_q
            .matmul(&a_f32)?
            .to_dtype(DType::BF16)?
            .to_dtype(DType::F32)?;
        let b_f32 = b_bf16.to_dtype(DType::F32)?;
        mid.matmul(&b_f32)?
            .to_dtype(DType::BF16)?
            .to_dtype(DType::F32)
    } else {
        let x_bf16 = x_f32.to_dtype(DType::BF16)?;
        x_bf16.matmul(a_bf16)?.matmul(b_bf16)?.to_dtype(DType::F32)
    }
}

fn on_device(t: &Tensor, dev: &Device) -> Result<Tensor> {
    if t.device().same_device(dev) {
        Ok(t.clone())
    } else {
        t.to_device(dev)
    }
}

/// Open-Channel v4 4-stream Hyper-Connection workspace entry applied before `core_start`
/// (`L12`) on recurrent passes `p = 1..T-1`.
#[derive(Debug, Clone)]
pub struct HCWorkspaceEntry {
    pub hc_count: usize,
    pub hidden_size: usize,
    pub s_hat_mode: SHatMode,
    pub delta_rms_match: bool,
    /// `[hc, hidden]` F32
    pub norm_a_weight: Tensor,
    /// `[hc, hidden]` F32
    pub norm_s_weight: Tensor,
    /// `[2 * hc * hidden, entry_rank]` BF16
    pub entry_a_t: Tensor,
    /// `[entry_rank, hc * hidden]` BF16
    pub entry_b_t: Tensor,
    /// Indexed by `pass_id - 1` (`0` for pass 1, `1` for pass 2), each `[hc, hidden]` F32.
    pub gs_tanh: Vec<Tensor>,
    pub gm: Vec<Tensor>,
    pub gm_tanh: Vec<Tensor>,
}

impl HCWorkspaceEntry {
    /// Blend `anchor` and `s_prev` (`[B, S, hc, d]`) for 1-based recurrent pass `pass_id >= 1`.
    pub fn apply(&self, anchor: &Tensor, s_prev: &Tensor, pass_id: usize) -> Result<Tensor> {
        if pass_id == 0 {
            return Ok(anchor.clone());
        }
        let max_p = self.gs_tanh.len();
        if max_p == 0 {
            hanzo_ml::bail!("HCWorkspaceEntry has no per-pass gate tensors");
        }
        let p_idx = pass_id.saturating_sub(1).min(max_p - 1);
        let (b, s, hc, d) = anchor.dims4()?;
        if hc != self.hc_count || d != self.hidden_size {
            hanzo_ml::bail!(
                "HCWorkspaceEntry shape mismatch: expected (*, *, {}, {}), got ({b}, {s}, {hc}, {d})",
                self.hc_count,
                self.hidden_size
            );
        }
        let orig_dtype = anchor.dtype();
        let dev = anchor.device();
        let sdim = hc * d;

        let af = anchor.to_dtype(DType::F32)?;
        let sf = on_device(s_prev, dev)?.to_dtype(DType::F32)?;

        let norm_a_w = on_device(&self.norm_a_weight, dev)?;
        let norm_s_w = on_device(&self.norm_s_weight, dev)?;
        let na = grouped_rms_norm_zero_centered(&af, &norm_a_w, RMS_EPS)?;
        let ns = grouped_rms_norm_zero_centered(&sf, &norm_s_w, RMS_EPS)?;

        let s_hat = match self.s_hat_mode {
            SHatMode::MulRefRms => {
                let ref_rms = (af.sqr()?.mean_keepdim(D::Minus1)? + RMS_EPS)?.sqrt()?;
                ns.broadcast_mul(&ref_rms)?
            }
            SHatMode::RmsMatch => rms_match(&ns, &af, RMS_EPS)?,
        };

        // Exact reference concatenation order: `[ns, na]`.
        let ns_flat = ns.reshape((b * s, sdim))?;
        let na_flat = na.reshape((b * s, sdim))?;
        let cat_flat = Tensor::cat(&[&ns_flat, &na_flat], D::Minus1)?;

        let entry_a = on_device(&self.entry_a_t, dev)?;
        let entry_b = on_device(&self.entry_b_t, dev)?;
        let mut delta =
            low_rank_bf16_proj(&cat_flat, &entry_a, &entry_b)?.reshape((b, s, hc, d))?;
        if self.delta_rms_match {
            delta = rms_match(&delta, &af, RMS_EPS)?;
        }

        let gs = on_device(&self.gs_tanh[p_idx], dev)?;
        let gm = if self.delta_rms_match {
            on_device(&self.gm_tanh[p_idx], dev)?
        } else {
            on_device(&self.gm[p_idx], dev)?
        };

        let out =
            ((af.clone() + gs.broadcast_mul(&(s_hat - af)?)?)? + gm.broadcast_mul(&delta)?)?;
        out.to_dtype(orig_dtype)
    }
}

/// Open-Channel v4 QSA-boundary cross-pass mixer applied before each layer in `mixer_layers`
/// (`[15, 19, 23, 27]`) on recurrent passes `p = 1..T-1`.
#[derive(Debug, Clone)]
pub struct HCCrossPassMixer {
    pub layer_idx: usize,
    pub hc_count: usize,
    pub hidden_size: usize,
    pub delta_rms_match: bool,
    /// `[hc, hidden]` F32
    pub norm_weight: Tensor,
    /// `[hc * hidden, mixer_rank]` BF16
    pub mix_a_t: Tensor,
    /// `[mixer_rank, hc * hidden]` BF16
    pub mix_b_t: Tensor,
    /// Indexed by `pass_id - 1` (`0` for pass 1, `1` for pass 2), each `[hc, hidden]` F32.
    pub gamma: Vec<Tensor>,
    pub gamma_tanh: Vec<Tensor>,
    pub one_plus_dkappa: Vec<Tensor>,
    pub one_plus_dkappa_tanh: Vec<Tensor>,
}

impl HCCrossPassMixer {
    /// Mix current stream `x` (`[B, S, hc, d]`) with previous pass Core exit `m_prev`
    /// (`[B, S, hc, d]`) for 1-based recurrent pass `pass_id >= 1`.
    pub fn apply(&self, x: &Tensor, m_prev: &Tensor, pass_id: usize) -> Result<Tensor> {
        if pass_id == 0 {
            return Ok(x.clone());
        }
        let max_p = self.gamma_tanh.len();
        if max_p == 0 {
            hanzo_ml::bail!(
                "HCCrossPassMixer(layer={}) has no per-pass gate tensors",
                self.layer_idx
            );
        }
        let p_idx = pass_id.saturating_sub(1).min(max_p - 1);
        let (b, s, hc, d) = x.dims4()?;
        if hc != self.hc_count || d != self.hidden_size {
            hanzo_ml::bail!(
                "HCCrossPassMixer(layer={}) shape mismatch: expected (*, *, {}, {}), got ({b}, {s}, {hc}, {d})",
                self.layer_idx,
                self.hc_count,
                self.hidden_size
            );
        }
        let orig_dtype = x.dtype();
        let dev = x.device();
        let sdim = hc * d;

        let m4 = on_device(m_prev, dev)?.to_dtype(DType::F32)?;
        let norm_w = on_device(&self.norm_weight, dev)?;
        let u_flat =
            grouped_rms_norm_zero_centered(&m4, &norm_w, RMS_EPS)?.reshape((b * s, sdim))?;

        let mix_a = on_device(&self.mix_a_t, dev)?;
        let mix_b = on_device(&self.mix_b_t, dev)?;
        let mut delta4 = low_rank_bf16_proj(&u_flat, &mix_a, &mix_b)?.reshape((b, s, hc, d))?;
        let x4 = x.to_dtype(DType::F32)?;
        if self.delta_rms_match {
            delta4 = rms_match(&delta4, &x4, RMS_EPS)?;
        }

        let g = if self.delta_rms_match {
            on_device(&self.gamma_tanh[p_idx], dev)?
        } else {
            on_device(&self.gamma[p_idx], dev)?
        };
        let scale = if self.delta_rms_match {
            on_device(&self.one_plus_dkappa_tanh[p_idx], dev)?
        } else {
            on_device(&self.one_plus_dkappa[p_idx], dev)?
        };

        let out4 = (scale.broadcast_mul(&x4)? + g.broadcast_mul(&delta4)?)?;
        out4.to_dtype(orig_dtype)
    }
}

// ---------------------------------------------------------------------------
// Strict 55-tensor Safetensors Loader (`LoopWeights`)
// ---------------------------------------------------------------------------

/// Loaded and validated Loop-in-Middle recurrence weights (55 tensors for Zen7-35B `T = 3`).
#[derive(Debug, Clone)]
pub struct LoopWeights {
    pub workspace_entry: HCWorkspaceEntry,
    pub mixers: HashMap<usize, HCCrossPassMixer>,
    /// `[num_extra_passes, core_layers, num_experts]` F32.
    pub pass_bias: Tensor,
    pub tensor_count: usize,
}

fn verify_finite_cpu(name: &str, t: &Tensor) -> Result<()> {
    let vals = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    if let Some((idx, &bad)) = vals.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        hanzo_ml::bail!("loop weight `{name}` contains non-finite value {bad} at flat index {idx}");
    }
    Ok(())
}

fn take_exact_tensor(
    raw: &mut HashMap<String, Tensor>,
    loaded: &mut usize,
    path: &Path,
    name: &str,
    expected_dtype: DType,
    expected_shape: &[usize],
    device: &Device,
) -> Result<Tensor> {
    let t = raw.remove(name).ok_or_else(|| {
        hanzo_ml::Error::Msg(format!(
            "loop weights `{}` missing required tensor `{name}`",
            path.display()
        ))
    })?;
    if t.dtype() != expected_dtype {
        hanzo_ml::bail!(
            "loop weight `{name}` dtype mismatch: expected {:?}, got {:?}",
            expected_dtype,
            t.dtype()
        );
    }
    if t.dims() != expected_shape {
        hanzo_ml::bail!(
            "loop weight `{name}` shape mismatch: expected {:?}, got {:?}",
            expected_shape,
            t.dims()
        );
    }
    verify_finite_cpu(name, &t)?;
    *loaded += 1;
    t.to_device(device)
}

fn take_proj_a_tensor(
    raw: &mut HashMap<String, Tensor>,
    loaded: &mut usize,
    path: &Path,
    name: &str,
    expected_in: usize,
    device: &Device,
) -> Result<(Tensor, usize)> {
    let t = raw.remove(name).ok_or_else(|| {
        hanzo_ml::Error::Msg(format!(
            "loop weights `{}` missing required tensor `{name}`",
            path.display()
        ))
    })?;
    if t.dtype() != DType::BF16 {
        hanzo_ml::bail!(
            "loop weight `{name}` dtype mismatch: expected BF16, got {:?}",
            t.dtype()
        );
    }
    if t.rank() != 2 || t.dim(0)? != expected_in || t.dim(1)? == 0 {
        hanzo_ml::bail!(
            "loop weight `{name}` shape mismatch: expected [{expected_in}, rank>0], got {:?}",
            t.dims()
        );
    }
    let rank = t.dim(1)?;
    verify_finite_cpu(name, &t)?;
    *loaded += 1;
    Ok((t.to_device(device)?, rank))
}

impl LoopWeights {
    /// Load and strictly validate all tensors from `zen7_loop_weights.safetensors`.
    ///
    /// Validation checks:
    /// 1. Exact key match (every expected tensor present; zero unexpected extra tensors).
    /// 2. Exact dtype (`BF16` for low-rank projections `*_a_t`/`*_b_t`; `F32` for norms, gates,
    ///    and `pass_bias`).
    /// 3. Exact tensor shape (positive rank, consistent `*_a_t`/`*_b_t` inner rank, exact
    ///    `[hc, hidden]` and `pass_bias_shape`).
    /// 4. Strict finiteness (rejects any NaN / ±Inf element before uploading to `device`).
    pub fn load_safetensors(
        path: &Path,
        cfg: &LoopConfig,
        hc_count: usize,
        hidden_size: usize,
        device: &Device,
    ) -> Result<Self> {
        // Load onto CPU first so finiteness checks never force GPU syncs or miss host-side NaNs.
        let mut raw = hanzo_ml::safetensors::load(path, &Device::Cpu).map_err(|e| {
            hanzo_ml::Error::Msg(format!(
                "failed to load loop weights from `{}`: {e}",
                path.display()
            ))
        })?;

        let sdim = hc_count * hidden_size;
        let num_extra = cfg.num_extra_passes();
        let mut loaded = 0usize;

        // 1. Workspace entry shared weights (4 tensors).
        let norm_a_weight = take_exact_tensor(
            &mut raw,
            &mut loaded,
            path,
            "zen7_loop.open_channel.workspace_entry.norm_a.weight",
            DType::F32,
            &[hc_count, hidden_size],
            device,
        )?;
        let norm_s_weight = take_exact_tensor(
            &mut raw,
            &mut loaded,
            path,
            "zen7_loop.open_channel.workspace_entry.norm_s.weight",
            DType::F32,
            &[hc_count, hidden_size],
            device,
        )?;
        let (entry_a_t, entry_rank) = take_proj_a_tensor(
            &mut raw,
            &mut loaded,
            path,
            "zen7_loop.open_channel.workspace_entry.entry_a_t",
            2 * sdim,
            device,
        )?;
        let entry_b_t = take_exact_tensor(
            &mut raw,
            &mut loaded,
            path,
            "zen7_loop.open_channel.workspace_entry.entry_b_t",
            DType::BF16,
            &[entry_rank, sdim],
            device,
        )?;

        // 2. Per-pass workspace entry gates (3 * num_extra tensors).
        let mut gs_tanh = Vec::with_capacity(num_extra);
        let mut gm = Vec::with_capacity(num_extra);
        let mut gm_tanh = Vec::with_capacity(num_extra);
        for p in 1..=num_extra {
            gs_tanh.push(take_exact_tensor(
                &mut raw,
                &mut loaded,
                path,
                &format!("zen7_loop.open_channel.pass.{p}.workspace_entry.gs_tanh"),
                DType::F32,
                &[hc_count, hidden_size],
                device,
            )?);
            gm.push(take_exact_tensor(
                &mut raw,
                &mut loaded,
                path,
                &format!("zen7_loop.open_channel.pass.{p}.workspace_entry.gm"),
                DType::F32,
                &[hc_count, hidden_size],
                device,
            )?);
            gm_tanh.push(take_exact_tensor(
                &mut raw,
                &mut loaded,
                path,
                &format!("zen7_loop.open_channel.pass.{p}.workspace_entry.gm_tanh"),
                DType::F32,
                &[hc_count, hidden_size],
                device,
            )?);
        }

        let workspace_entry = HCWorkspaceEntry {
            hc_count,
            hidden_size,
            s_hat_mode: cfg.s_hat_mode,
            delta_rms_match: cfg.delta_rms_match,
            norm_a_weight,
            norm_s_weight,
            entry_a_t,
            entry_b_t,
            gs_tanh,
            gm,
            gm_tanh,
        };

        // 3. Cross-pass mixers at `cfg.mixer_layers` (3 + 4*num_extra tensors per mixer).
        let mut mixers = HashMap::with_capacity(cfg.mixer_layers.len());
        for &lid in &cfg.mixer_layers {
            let norm_weight = take_exact_tensor(
                &mut raw,
                &mut loaded,
                path,
                &format!("zen7_loop.open_channel.mixer.{lid}.norm.weight"),
                DType::F32,
                &[hc_count, hidden_size],
                device,
            )?;
            let (mix_a_t, mixer_rank) = take_proj_a_tensor(
                &mut raw,
                &mut loaded,
                path,
                &format!("zen7_loop.open_channel.mixer.{lid}.mix_a_t"),
                sdim,
                device,
            )?;
            let mix_b_t = take_exact_tensor(
                &mut raw,
                &mut loaded,
                path,
                &format!("zen7_loop.open_channel.mixer.{lid}.mix_b_t"),
                DType::BF16,
                &[mixer_rank, sdim],
                device,
            )?;

            let mut gamma = Vec::with_capacity(num_extra);
            let mut gamma_tanh = Vec::with_capacity(num_extra);
            let mut one_plus_dkappa = Vec::with_capacity(num_extra);
            let mut one_plus_dkappa_tanh = Vec::with_capacity(num_extra);
            for p in 1..=num_extra {
                gamma.push(take_exact_tensor(
                    &mut raw,
                    &mut loaded,
                    path,
                    &format!("zen7_loop.open_channel.pass.{p}.mixer.{lid}.gamma"),
                    DType::F32,
                    &[hc_count, hidden_size],
                    device,
                )?);
                gamma_tanh.push(take_exact_tensor(
                    &mut raw,
                    &mut loaded,
                    path,
                    &format!("zen7_loop.open_channel.pass.{p}.mixer.{lid}.gamma_tanh"),
                    DType::F32,
                    &[hc_count, hidden_size],
                    device,
                )?);
                one_plus_dkappa.push(take_exact_tensor(
                    &mut raw,
                    &mut loaded,
                    path,
                    &format!("zen7_loop.open_channel.pass.{p}.mixer.{lid}.one_plus_dkappa"),
                    DType::F32,
                    &[hc_count, hidden_size],
                    device,
                )?);
                one_plus_dkappa_tanh.push(take_exact_tensor(
                    &mut raw,
                    &mut loaded,
                    path,
                    &format!("zen7_loop.open_channel.pass.{p}.mixer.{lid}.one_plus_dkappa_tanh"),
                    DType::F32,
                    &[hc_count, hidden_size],
                    device,
                )?);
            }

            mixers.insert(
                lid,
                HCCrossPassMixer {
                    layer_idx: lid,
                    hc_count,
                    hidden_size,
                    delta_rms_match: cfg.delta_rms_match,
                    norm_weight,
                    mix_a_t,
                    mix_b_t,
                    gamma,
                    gamma_tanh,
                    one_plus_dkappa,
                    one_plus_dkappa_tanh,
                },
            );
        }

        // 4. Pass-specific MoE router bias (1 tensor).
        let pass_bias = take_exact_tensor(
            &mut raw,
            &mut loaded,
            path,
            "zen7_loop.pass_bias",
            DType::F32,
            &cfg.pass_bias_shape,
            device,
        )?;

        // Reject any unexpected extra tensors so corrupt/mismatched sidecars fail cleanly.
        if !raw.is_empty() {
            let mut unexpected: Vec<String> = raw.into_keys().collect();
            unexpected.sort();
            hanzo_ml::bail!(
                "loop weights `{}` contains unexpected tensor(s): {:?}",
                path.display(),
                unexpected
            );
        }

        let expected_count = cfg.expected_tensor_count();
        if loaded != expected_count {
            hanzo_ml::bail!(
                "loop weights `{}` loaded {loaded} tensors, expected {expected_count}",
                path.display()
            );
        }

        Ok(Self {
            workspace_entry,
            mixers,
            pass_bias,
            tensor_count: loaded,
        })
    }

    /// Return the 1D `[num_experts]` F32 router bias for `(pass_id >= 1, layer_idx)`.
    /// Returns `None` for `pass_id == 0` or layers outside `core_start..core_end`.
    pub fn router_bias(
        &self,
        pass_id: usize,
        layer_idx: usize,
        cfg: &LoopConfig,
    ) -> Result<Option<Tensor>> {
        if pass_id == 0 || layer_idx < cfg.core_start || layer_idx >= cfg.core_end {
            return Ok(None);
        }
        let max_extra = self.pass_bias.dim(0)?;
        let p_idx = (pass_id - 1).min(max_extra - 1);
        let rel_i = layer_idx - cfg.core_start;
        Ok(Some(self.pass_bias.i((p_idx, rel_i))?))
    }
}

// ---------------------------------------------------------------------------
// Independent Per-Pass Core Cache (`LoopPassCaches`)
// ---------------------------------------------------------------------------

/// Shape specification for constructing independent per-pass Core caches (`p = 1..max_passes`).
#[derive(Debug, Clone)]
pub struct LoopCacheSpec {
    /// For each Core layer `rel_i = lid - core_start`, `true` if full attention, `false` if GDN.
    pub core_is_attention: Vec<bool>,
    /// Whether attention layers also carry QSA index caches.
    pub has_qsa: bool,
    /// Maximum sequence length for eager KV cache pre-allocation bounds.
    pub max_seq_len: usize,
    /// Recurrent state pool config for Core GDN layers.
    pub gdn_config: RecurrentLayerConfig,
    /// Optional n-gram conv pool config if a model places its PLE n-gram block inside Core.
    pub ngram_pool_config: Option<RecurrentLayerConfig>,
}

/// Per-sequence eager KV + QSA-index caches for all Core attention layers in one extra pass.
#[derive(Debug)]
pub struct SlotAttnCache {
    pub kv: Vec<KvCache>,
    pub index: Vec<KvCache>,
}

impl SlotAttnCache {
    fn new(num_core_attn: usize, has_qsa: bool, max_seq_len: usize) -> Self {
        let make = |n: usize| {
            (0..n)
                .map(|_| {
                    KvCache::new_normal(
                        2,
                        max_seq_len,
                        crate::kv_cache::HybridCache::CACHE_GROW_SIZE,
                    )
                })
                .collect()
        };
        Self {
            kv: make(num_core_attn),
            index: make(if has_qsa { num_core_attn } else { 0 }),
        }
    }

    fn reset(&mut self) {
        for kv in &mut self.kv {
            kv.reset();
        }
        for idx in &mut self.index {
            idx.reset();
        }
    }

    fn truncate_if_longer(&mut self, len: usize) -> Result<()> {
        for kv in &mut self.kv {
            if kv.current_seq_len() > len {
                kv.set_len(len)?;
            }
        }
        for idx in &mut self.index {
            if idx.current_seq_len() > len {
                idx.set_len(len)?;
            }
        }
        Ok(())
    }
}

/// Independent caches for ONE extra recurrent pass (`p >= 1`) across Core layers.
#[derive(Debug)]
pub struct CorePassCache {
    /// `Some(pool)` for Core GDN layers, `None` for Core attention layers; indexed by `lid - core_start`.
    pub gdn_pools: Vec<Option<RecurrentStatePool>>,
    /// Maps Core `rel_i = lid - core_start` to ordinal in `SlotAttnCache::{kv, index}`.
    pub attn_ordinals: Vec<Option<usize>>,
    /// Per-sequence slot (`recurrent_state_idx`) eager attention + QSA-index caches.
    pub attn_slots: HashMap<usize, SlotAttnCache>,
    /// Optional independent n-gram pool if PLE is inside Core.
    pub ngram_pool: Option<RecurrentStatePool>,
    num_core_attn: usize,
    has_qsa: bool,
    max_seq_len: usize,
}

impl CorePassCache {
    fn new(spec: &LoopCacheSpec, device: &Device) -> Result<Self> {
        let mut gdn_pools = Vec::with_capacity(spec.core_is_attention.len());
        let mut attn_ordinals = Vec::with_capacity(spec.core_is_attention.len());
        let mut attn_ord = 0usize;
        for &is_attn in &spec.core_is_attention {
            if is_attn {
                gdn_pools.push(None);
                attn_ordinals.push(Some(attn_ord));
                attn_ord += 1;
            } else {
                gdn_pools.push(Some(RecurrentStatePool::new(
                    spec.gdn_config.clone(),
                    device,
                )?));
                attn_ordinals.push(None);
            }
        }
        let ngram_pool = spec
            .ngram_pool_config
            .as_ref()
            .map(|c| RecurrentStatePool::new(c.clone(), device))
            .transpose()?;
        Ok(Self {
            gdn_pools,
            attn_ordinals,
            attn_slots: HashMap::new(),
            ngram_pool,
            num_core_attn: attn_ord,
            has_qsa: spec.has_qsa,
            max_seq_len: spec.max_seq_len,
        })
    }

    /// Prepare per-slot GDN and KV/QSA caches before running this pass for `slot_ids` at
    /// `seqlen_offsets`.
    ///
    /// - Grows GDN pools as needed to accommodate every `slot_id`.
    /// - Resets any slot with `offset == 0` so reused slots never inherit stale cross-request state.
    /// - Truncates attention/index KV if a sequence was rewound below the stored pass KV length.
    pub fn prepare_slots(&mut self, slot_ids: &[u32], seqlen_offsets: &[usize]) -> Result<()> {
        if let Some(&max_slot) = slot_ids.iter().max() {
            let min_cap = max_slot as usize + 1;
            for pool in self.gdn_pools.iter_mut().flatten() {
                pool.ensure_capacity(min_cap)?;
            }
            if let Some(pool) = self.ngram_pool.as_mut() {
                pool.ensure_capacity(min_cap)?;
            }
        }
        for (b, &slot_u32) in slot_ids.iter().enumerate() {
            let slot = slot_u32 as usize;
            let offset = seqlen_offsets.get(b).copied().unwrap_or(0);
            let entry = self.attn_slots.entry(slot).or_insert_with(|| {
                SlotAttnCache::new(self.num_core_attn, self.has_qsa, self.max_seq_len)
            });
            if offset == 0 {
                entry.reset();
                for pool in self.gdn_pools.iter_mut().flatten() {
                    pool.reset_slot(slot)?;
                }
                if let Some(pool) = self.ngram_pool.as_mut() {
                    pool.reset_slot(slot)?;
                }
            } else {
                entry.truncate_if_longer(offset)?;
            }
        }
        Ok(())
    }

    /// Borrow `(kv_cache, optional_qsa_index_cache)` for `(slot, core_rel_idx)`.
    pub fn attn_caches_mut(
        &mut self,
        slot: usize,
        core_rel: usize,
    ) -> Result<(&mut KvCache, Option<&mut KvCache>)> {
        let Some(ord) = self.attn_ordinals.get(core_rel).copied().flatten() else {
            hanzo_ml::bail!("loop pass cache: core offset {core_rel} is not an attention layer");
        };
        let entry = self.attn_slots.entry(slot).or_insert_with(|| {
            SlotAttnCache::new(self.num_core_attn, self.has_qsa, self.max_seq_len)
        });
        let kv = &mut entry.kv[ord];
        let index = if self.has_qsa {
            Some(&mut entry.index[ord])
        } else {
            None
        };
        Ok((kv, index))
    }

    pub fn reset(&mut self) {
        for pool in self.gdn_pools.iter_mut().flatten() {
            let _ = pool.reset();
        }
        if let Some(pool) = self.ngram_pool.as_mut() {
            let _ = pool.reset();
        }
        self.attn_slots.clear();
    }
}

/// Collection of independent Core caches for extra passes `p = 1..=num_extra_passes`.
#[derive(Debug)]
pub struct LoopPassCaches {
    /// Indexed by `pass_id - 1` (`0` = pass 1, `1` = pass 2).
    pub passes: Vec<CorePassCache>,
}

impl LoopPassCaches {
    pub fn new(num_extra_passes: usize, spec: &LoopCacheSpec, device: &Device) -> Result<Self> {
        let mut passes = Vec::with_capacity(num_extra_passes);
        for _ in 0..num_extra_passes {
            passes.push(CorePassCache::new(spec, device)?);
        }
        Ok(Self { passes })
    }

    pub fn pass_mut(&mut self, pass_id: usize) -> Result<&mut CorePassCache> {
        let Some(idx) = pass_id.checked_sub(1) else {
            hanzo_ml::bail!("loop pass caches are only indexed for extra passes pass_id >= 1");
        };
        let num_passes = self.passes.len();
        self.passes.get_mut(idx).ok_or_else(|| {
            hanzo_ml::Error::Msg(format!(
                "loop pass {pass_id} exceeds allocated extra passes ({num_passes})"
            ))
        })
    }

    pub fn pass(&self, pass_id: usize) -> Option<&CorePassCache> {
        pass_id.checked_sub(1).and_then(|idx| self.passes.get(idx))
    }

    pub fn reset(&mut self) {
        for pass in &mut self.passes {
            pass.reset();
        }
    }

    /// Current KV sequence length for `(pass_id >= 1, slot, core_rel)` (diagnostic / tests).
    pub fn attn_kv_len(&self, pass_id: usize, slot: usize, core_rel: usize) -> Option<usize> {
        let pass = self.pass(pass_id)?;
        let ord = pass.attn_ordinals.get(core_rel).copied().flatten()?;
        Some(pass.attn_slots.get(&slot)?.kv.get(ord)?.current_seq_len())
    }

    /// Current QSA index sequence length for `(pass_id >= 1, slot, core_rel)` (diagnostic / tests).
    pub fn attn_index_len(&self, pass_id: usize, slot: usize, core_rel: usize) -> Option<usize> {
        let pass = self.pass(pass_id)?;
        let ord = pass.attn_ordinals.get(core_rel).copied().flatten()?;
        Some(
            pass.attn_slots
                .get(&slot)?
                .index
                .get(ord)?
                .current_seq_len(),
        )
    }

    /// Current GDN recurrent offset for `(pass_id >= 1, slot, core_rel)` (diagnostic / tests).
    pub fn gdn_offset(&self, pass_id: usize, slot: usize, core_rel: usize) -> Option<usize> {
        let pass = self.pass(pass_id)?;
        let pool = pass.gdn_pools.get(core_rel)?.as_ref()?;
        Some(pool.get_seqlen_offset(slot))
    }
}

// ---------------------------------------------------------------------------
// LoopRuntime
// ---------------------------------------------------------------------------

/// Concrete Loop-in-Middle runtime combining [`LoopConfig`], [`LoopWeights`], configurable
/// pass-count control, and independent per-pass Core caches.
pub struct LoopRuntime {
    config: LoopConfig,
    weights: LoopWeights,
    default_passes: AtomicUsize,
    caches: Mutex<LoopPassCaches>,
}

impl LoopRuntime {
    /// Build a runtime from already validated config and weights.
    pub fn new(
        config: LoopConfig,
        weights: LoopWeights,
        cache_spec: LoopCacheSpec,
        device: &Device,
    ) -> Result<Self> {
        let max_passes = config.max_trained_passes().min(MAX_SUPPORTED_PASSES);
        let initial_passes = match env_pass_override(max_passes)? {
            Some(p) => p,
            None => config.num_passes.clamp(1, max_passes),
        };
        let caches = LoopPassCaches::new(config.num_extra_passes(), &cache_spec, device)?;
        Ok(Self {
            config,
            weights,
            default_passes: AtomicUsize::new(initial_passes),
            caches: Mutex::new(caches),
        })
    }

    /// Discover and load Loop-in-Middle config + sidecar safetensors from `dir`.
    ///
    /// Behavior:
    /// - If `explicit_cfg` is `Some(cfg)`: validates `cfg`, resolves `dir.join(&cfg.weights_file)`.
    ///   - If the sidecar file exists: strictly loads and validates all tensors (errors on corrupt
    ///     or incomplete sidecar).
    ///   - If the sidecar file is absent: returns `Ok(None)` (sidecar is optional when absent).
    /// - If `explicit_cfg` is `None` (e.g. GGUF sibling discovery):
    ///   1. Checks `dir/config.json` for a `"zen7_loop"` object.
    ///   2. Otherwise checks `dir/zen7_loop.json`.
    ///   3. Otherwise, if `dir/zen7_loop_weights.safetensors` exists and the model matches
    ///      Zen7-35B dimensions (`40` layers, `256` experts), uses [`LoopConfig::zen7_35b_default`].
    ///   Returns `Ok(None)` when neither config nor sidecar exists; errors cleanly on malformed
    ///   config or corrupt/incomplete sidecar.
    #[allow(clippy::too_many_arguments)]
    pub fn try_load_from_dir(
        dir: &Path,
        explicit_cfg: Option<&LoopConfig>,
        num_layers: usize,
        num_experts: usize,
        hc_count: usize,
        hidden_size: usize,
        build_cache_spec: impl FnOnce(&LoopConfig) -> LoopCacheSpec,
        device: &Device,
    ) -> Result<Option<Self>> {
        let discovered: Option<LoopConfig> = match explicit_cfg {
            Some(cfg) => Some(cfg.clone()),
            None => discover_sibling_config(dir, num_layers, num_experts)?,
        };
        let Some(cfg) = discovered else {
            return Ok(None);
        };
        cfg.validate(num_layers, num_experts)?;

        let weights_path = resolve_weights_path(dir, &cfg.weights_file);
        if !weights_path.is_file() {
            tracing::warn!(
                "loop config declared `{}` in `{}`, but sidecar file is absent; running single-pass",
                cfg.weights_file,
                dir.display()
            );
            return Ok(None);
        }

        let weights =
            LoopWeights::load_safetensors(&weights_path, &cfg, hc_count, hidden_size, device)?;
        let cache_spec = build_cache_spec(&cfg);
        let rt = Self::new(cfg, weights, cache_spec, device)?;
        tracing::info!(
            "loop_runtime: loaded {} tensors from `{}` (core={}..{}, mixers={:?}, default_passes={}/{})",
            rt.weights.tensor_count,
            weights_path.display(),
            rt.config.core_start,
            rt.config.core_end,
            rt.config.mixer_layers,
            rt.default_passes(),
            rt.max_passes(),
        );
        Ok(Some(rt))
    }

    pub fn config(&self) -> &LoopConfig {
        &self.config
    }

    pub fn weights(&self) -> &LoopWeights {
        &self.weights
    }

    /// Update the runtime default pass count (`1..=max_passes()`).
    pub fn set_default_passes(&self, passes: usize) -> Result<()> {
        let max_p = self.max_passes();
        if passes == 0 || passes > max_p {
            hanzo_ml::bail!("loop pass count {passes} out of supported range 1..={max_p}");
        }
        self.default_passes.store(passes, Ordering::SeqCst);
        Ok(())
    }

    /// Access the independent per-pass Core caches mutex.
    pub fn caches(&self) -> std::sync::MutexGuard<'_, LoopPassCaches> {
        self.caches
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Reset all extra-pass Core KV/QSA/GDN caches.
    pub fn reset_caches(&self) {
        self.caches().reset();
    }
}

impl RecurrentLoopConfig for LoopRuntime {
    fn core_range(&self) -> Range<usize> {
        self.config.core_start..self.config.core_end
    }

    fn default_passes(&self) -> usize {
        self.default_passes.load(Ordering::SeqCst)
    }

    fn max_passes(&self) -> usize {
        self.config.max_trained_passes().min(MAX_SUPPORTED_PASSES)
    }
}

impl RecurrentPassHook for LoopRuntime {
    fn resolve_passes(&self, override_passes: Option<usize>) -> Result<usize> {
        let max_p = self.max_passes();
        let p = override_passes.unwrap_or_else(|| self.default_passes());
        if p == 0 || p > max_p {
            hanzo_ml::bail!("requested loop pass count {p} out of supported range 1..={max_p}");
        }
        Ok(p)
    }

    fn on_core_entry(&self, anchor: &Tensor, s_prev: &Tensor, pass_id: usize) -> Result<Tensor> {
        self.weights.workspace_entry.apply(anchor, s_prev, pass_id)
    }

    fn on_layer_entry(
        &self,
        layer_idx: usize,
        x: &Tensor,
        s_prev: &Tensor,
        pass_id: usize,
    ) -> Result<Tensor> {
        if pass_id == 0 {
            return Ok(x.clone());
        }
        match self.weights.mixers.get(&layer_idx) {
            Some(mixer) => mixer.apply(x, s_prev, pass_id),
            None => Ok(x.clone()),
        }
    }

    fn router_bias(&self, pass_id: usize, layer_idx: usize) -> Result<Option<Tensor>> {
        self.weights.router_bias(pass_id, layer_idx, &self.config)
    }
}

fn resolve_weights_path(dir: &Path, weights_file: &str) -> PathBuf {
    let p = Path::new(weights_file);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        dir.join(p)
    }
}

fn discover_sibling_config(
    dir: &Path,
    num_layers: usize,
    num_experts: usize,
) -> Result<Option<LoopConfig>> {
    let config_json = dir.join("config.json");
    if config_json.is_file() {
        let raw = std::fs::read_to_string(&config_json).map_err(|e| {
            hanzo_ml::Error::Msg(format!("failed to read `{}`: {e}", config_json.display()))
        })?;
        let val: serde_json::Value = serde_json::from_str(&raw).map_err(|e| {
            hanzo_ml::Error::Msg(format!("failed to parse `{}`: {e}", config_json.display()))
        })?;
        if let Some(loop_val) = val.get("zen7_loop") {
            if !loop_val.is_null() {
                let cfg: LoopConfig = serde_json::from_value(loop_val.clone()).map_err(|e| {
                    hanzo_ml::Error::Msg(format!(
                        "invalid `zen7_loop` section in `{}`: {e}",
                        config_json.display()
                    ))
                })?;
                return Ok(Some(cfg));
            }
        }
    }

    let standalone_json = dir.join("zen7_loop.json");
    if standalone_json.is_file() {
        let raw = std::fs::read_to_string(&standalone_json).map_err(|e| {
            hanzo_ml::Error::Msg(format!(
                "failed to read `{}`: {e}",
                standalone_json.display()
            ))
        })?;
        let cfg: LoopConfig = serde_json::from_str(&raw).map_err(|e| {
            hanzo_ml::Error::Msg(format!("invalid `{}`: {e}", standalone_json.display()))
        })?;
        return Ok(Some(cfg));
    }

    // Fallback when a GGUF directory ships `zen7_loop_weights.safetensors` alongside a Zen7-35B
    // checkpoint without a sibling config.json.
    if dir.join(DEFAULT_WEIGHTS_FILE).is_file() && num_layers == 40 && num_experts == 256 {
        return Ok(Some(LoopConfig::zen7_35b_default()));
    }

    Ok(None)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    fn seeded_f32(rng: &mut StdRng, shape: &[usize], scale: f32) -> Result<Tensor> {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n).map(|_| rng.random_range(-scale..scale)).collect();
        Tensor::from_vec(data, shape, &Device::Cpu)
    }

    fn seeded_bf16(rng: &mut StdRng, shape: &[usize], scale: f32) -> Result<Tensor> {
        seeded_f32(rng, shape, scale)?.to_dtype(DType::BF16)
    }

    /// Build a complete synthetic safetensors map matching the exact `zen7_loop_weights.safetensors`
    /// key/dtype/shape schema for any [`LoopConfig`].
    pub(crate) fn build_synthetic_loop_tensors(
        cfg: &LoopConfig,
        hc_count: usize,
        hidden_size: usize,
        entry_rank: usize,
        mixer_rank: usize,
        seed: u64,
    ) -> Result<HashMap<String, Tensor>> {
        let mut rng = StdRng::seed_from_u64(seed);
        let sdim = hc_count * hidden_size;
        let num_extra = cfg.num_extra_passes();
        let mut map = HashMap::with_capacity(cfg.expected_tensor_count());

        map.insert(
            "zen7_loop.open_channel.workspace_entry.norm_a.weight".into(),
            seeded_f32(&mut rng, &[hc_count, hidden_size], 0.1)?,
        );
        map.insert(
            "zen7_loop.open_channel.workspace_entry.norm_s.weight".into(),
            seeded_f32(&mut rng, &[hc_count, hidden_size], 0.1)?,
        );
        map.insert(
            "zen7_loop.open_channel.workspace_entry.entry_a_t".into(),
            seeded_bf16(&mut rng, &[2 * sdim, entry_rank], 0.05)?,
        );
        map.insert(
            "zen7_loop.open_channel.workspace_entry.entry_b_t".into(),
            seeded_bf16(&mut rng, &[entry_rank, sdim], 0.05)?,
        );

        for p in 1..=num_extra {
            map.insert(
                format!("zen7_loop.open_channel.pass.{p}.workspace_entry.gs_tanh"),
                seeded_f32(&mut rng, &[hc_count, hidden_size], 0.3)?,
            );
            map.insert(
                format!("zen7_loop.open_channel.pass.{p}.workspace_entry.gm"),
                seeded_f32(&mut rng, &[hc_count, hidden_size], 0.25)?,
            );
            map.insert(
                format!("zen7_loop.open_channel.pass.{p}.workspace_entry.gm_tanh"),
                seeded_f32(&mut rng, &[hc_count, hidden_size], 0.2)?,
            );
        }

        for &lid in &cfg.mixer_layers {
            map.insert(
                format!("zen7_loop.open_channel.mixer.{lid}.norm.weight"),
                seeded_f32(&mut rng, &[hc_count, hidden_size], 0.1)?,
            );
            map.insert(
                format!("zen7_loop.open_channel.mixer.{lid}.mix_a_t"),
                seeded_bf16(&mut rng, &[sdim, mixer_rank], 0.05)?,
            );
            map.insert(
                format!("zen7_loop.open_channel.mixer.{lid}.mix_b_t"),
                seeded_bf16(&mut rng, &[mixer_rank, sdim], 0.05)?,
            );
            for p in 1..=num_extra {
                map.insert(
                    format!("zen7_loop.open_channel.pass.{p}.mixer.{lid}.gamma"),
                    seeded_f32(&mut rng, &[hc_count, hidden_size], 0.25)?,
                );
                map.insert(
                    format!("zen7_loop.open_channel.pass.{p}.mixer.{lid}.gamma_tanh"),
                    seeded_f32(&mut rng, &[hc_count, hidden_size], 0.2)?,
                );
                let mut dkappa = seeded_f32(&mut rng, &[hc_count, hidden_size], 0.15)?;
                dkappa = (dkappa + 1.0)?;
                map.insert(
                    format!("zen7_loop.open_channel.pass.{p}.mixer.{lid}.one_plus_dkappa"),
                    dkappa,
                );
                let mut dkappa_t = seeded_f32(&mut rng, &[hc_count, hidden_size], 0.12)?;
                dkappa_t = (dkappa_t + 1.0)?;
                map.insert(
                    format!("zen7_loop.open_channel.pass.{p}.mixer.{lid}.one_plus_dkappa_tanh"),
                    dkappa_t,
                );
            }
        }

        map.insert(
            "zen7_loop.pass_bias".into(),
            seeded_f32(&mut rng, &cfg.pass_bias_shape, 0.5)?,
        );

        assert_eq!(map.len(), cfg.expected_tensor_count());
        Ok(map)
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
        let av = a.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let bv = b.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(av.len(), bv.len());
        Ok(av
            .iter()
            .zip(&bv)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max))
    }

    // Plain f64 reference implementations transcribing `_archive/zen7_qwen4.py` verbatim.
    fn ref_grouped_rms_norm(x: &[f32], w: &[f32], hc: usize, d: usize, eps: f64) -> Vec<f32> {
        let mut out = vec![0.0f32; x.len()];
        let stride = hc * d;
        for tok in 0..(x.len() / stride) {
            for s in 0..hc {
                let off = tok * stride + s * d;
                let ms: f64 = x[off..off + d]
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum::<f64>()
                    / d as f64;
                let inv = 1.0 / (ms + eps).sqrt();
                for j in 0..d {
                    let wi = f64::from(w[s * d + j]);
                    out[off + j] = (f64::from(x[off + j]) * inv * (1.0 + wi)) as f32;
                }
            }
        }
        out
    }

    fn ref_rms_match(src: &[f32], ref_v: &[f32], hc: usize, d: usize, eps: f64) -> Vec<f32> {
        let mut out = vec![0.0f32; src.len()];
        let stride = hc * d;
        for tok in 0..(src.len() / stride) {
            for s in 0..hc {
                let off = tok * stride + s * d;
                let s_rms = (src[off..off + d]
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum::<f64>()
                    / d as f64
                    + eps)
                    .sqrt();
                let r_rms = (ref_v[off..off + d]
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum::<f64>()
                    / d as f64
                    + eps)
                    .sqrt();
                let ratio = r_rms / s_rms;
                for j in 0..d {
                    out[off + j] = (f64::from(src[off + j]) * ratio) as f32;
                }
            }
        }
        out
    }

    fn ref_bf16_matmul(a: &[f32], m: usize, k: usize, b: &[f32], n: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f64;
                for kk in 0..k {
                    let av = half::bf16::from_f32(a[i * k + kk]).to_f32();
                    let bv = half::bf16::from_f32(b[kk * n + j]).to_f32();
                    acc += f64::from(av) * f64::from(bv);
                }
                out[i * n + j] = half::bf16::from_f32(acc as f32).to_f32();
            }
        }
        out
    }

    #[test]
    fn load_and_validate_exact_55_tensor_zen7_35b_schema_and_reject_corrupt() -> Result<()> {
        // Exact config from `zenlm/zen7-35b-a3b@559c0f2e3eee955f94af85ef81b134dd8cc2f8b0/config.json`.
        let cfg_json = r#"{
            "architecture": "Zen7-35B-A3B-Loop",
            "weights_file": "zen7_loop_weights.safetensors",
            "num_passes": 3,
            "core_start": 12,
            "core_end": 28,
            "mixer_layers": [15, 19, 23, 27],
            "s_hat_mode": "rms_match",
            "delta_rms_match": true,
            "pass_bias_shape": [2, 16, 256]
        }"#;
        let cfg: LoopConfig = serde_json::from_str(cfg_json).unwrap();
        cfg.validate(40, 256)?;
        assert_eq!(cfg.expected_tensor_count(), 55);

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(&cfg.weights_file);

        // Full 1:1 55-tensor schema with exact Zen7-35B dimensions (`hc=4, hidden=2048, rank=128`).
        // Use small rank=4 for fast test execution? No — test the EXACT [16384, 128] / [8192, 128]
        // shapes (~23 MB) directly with zeros/constants to verify 100% shape/dtype fidelity!
        let mut full_55 = HashMap::with_capacity(55);
        let z_f32 = |shape: &[usize]| Tensor::zeros(shape, DType::F32, &Device::Cpu);
        let z_bf16 = |shape: &[usize]| Tensor::zeros(shape, DType::BF16, &Device::Cpu);
        full_55.insert(
            "zen7_loop.open_channel.workspace_entry.norm_a.weight".into(),
            z_f32(&[4, 2048])?,
        );
        full_55.insert(
            "zen7_loop.open_channel.workspace_entry.norm_s.weight".into(),
            z_f32(&[4, 2048])?,
        );
        full_55.insert(
            "zen7_loop.open_channel.workspace_entry.entry_a_t".into(),
            z_bf16(&[16384, 128])?,
        );
        full_55.insert(
            "zen7_loop.open_channel.workspace_entry.entry_b_t".into(),
            z_bf16(&[128, 8192])?,
        );
        for p in 1..=2 {
            full_55.insert(
                format!("zen7_loop.open_channel.pass.{p}.workspace_entry.gs_tanh"),
                z_f32(&[4, 2048])?,
            );
            full_55.insert(
                format!("zen7_loop.open_channel.pass.{p}.workspace_entry.gm"),
                z_f32(&[4, 2048])?,
            );
            full_55.insert(
                format!("zen7_loop.open_channel.pass.{p}.workspace_entry.gm_tanh"),
                z_f32(&[4, 2048])?,
            );
        }
        for lid in [15usize, 19, 23, 27] {
            full_55.insert(
                format!("zen7_loop.open_channel.mixer.{lid}.norm.weight"),
                z_f32(&[4, 2048])?,
            );
            full_55.insert(
                format!("zen7_loop.open_channel.mixer.{lid}.mix_a_t"),
                z_bf16(&[8192, 128])?,
            );
            full_55.insert(
                format!("zen7_loop.open_channel.mixer.{lid}.mix_b_t"),
                z_bf16(&[128, 8192])?,
            );
            for p in 1..=2 {
                full_55.insert(
                    format!("zen7_loop.open_channel.pass.{p}.mixer.{lid}.gamma"),
                    z_f32(&[4, 2048])?,
                );
                full_55.insert(
                    format!("zen7_loop.open_channel.pass.{p}.mixer.{lid}.gamma_tanh"),
                    z_f32(&[4, 2048])?,
                );
                full_55.insert(
                    format!("zen7_loop.open_channel.pass.{p}.mixer.{lid}.one_plus_dkappa"),
                    Tensor::ones(&[4, 2048], DType::F32, &Device::Cpu)?,
                );
                full_55.insert(
                    format!("zen7_loop.open_channel.pass.{p}.mixer.{lid}.one_plus_dkappa_tanh"),
                    Tensor::ones(&[4, 2048], DType::F32, &Device::Cpu)?,
                );
            }
        }
        full_55.insert("zen7_loop.pass_bias".into(), z_f32(&[2, 16, 256])?);
        assert_eq!(full_55.len(), 55);

        hanzo_ml::safetensors::save(&full_55, &path)?;
        let loaded = LoopWeights::load_safetensors(&path, &cfg, 4, 2048, &Device::Cpu)?;
        assert_eq!(loaded.tensor_count, 55);
        assert_eq!(loaded.mixers.len(), 4);
        assert_eq!(loaded.pass_bias.dims(), &[2, 16, 256]);
        assert!(loaded.router_bias(0, 12, &cfg)?.is_none());
        assert!(loaded.router_bias(1, 11, &cfg)?.is_none());
        assert_eq!(loaded.router_bias(1, 12, &cfg)?.unwrap().dims(), &[256]);
        assert_eq!(loaded.router_bias(2, 27, &cfg)?.unwrap().dims(), &[256]);
        assert!(loaded.router_bias(2, 28, &cfg)?.is_none());

        // Negative tests on compact 55-tensor fixture (fast saves).
        let small_cfg = LoopConfig {
            architecture: "Zen7-Small-Loop".into(),
            weights_file: "small_loop.safetensors".into(),
            num_passes: 3,
            core_start: 12,
            core_end: 28,
            mixer_layers: vec![15, 19, 23, 27],
            s_hat_mode: SHatMode::RmsMatch,
            delta_rms_match: true,
            pass_bias_shape: [2, 16, 8],
        };
        small_cfg.validate(40, 8)?;
        let base_map = build_synthetic_loop_tensors(&small_cfg, 4, 16, 4, 4, 7)?;
        assert_eq!(base_map.len(), 55);

        // (a) Missing tensor rejected.
        let mut missing = base_map.clone();
        missing.remove("zen7_loop.open_channel.pass.2.mixer.27.gamma_tanh");
        let p_missing = dir.path().join("missing.safetensors");
        hanzo_ml::safetensors::save(&missing, &p_missing)?;
        let err = LoopWeights::load_safetensors(&p_missing, &small_cfg, 4, 16, &Device::Cpu)
            .unwrap_err()
            .to_string();
        assert!(err.contains("missing required tensor"), "got: {err}");

        // (b) Unexpected extra tensor rejected.
        let mut extra = base_map.clone();
        extra.insert(
            "zen7_loop.unexpected".into(),
            Tensor::zeros(&[4], DType::F32, &Device::Cpu)?,
        );
        let p_extra = dir.path().join("extra.safetensors");
        hanzo_ml::safetensors::save(&extra, &p_extra)?;
        let err = LoopWeights::load_safetensors(&p_extra, &small_cfg, 4, 16, &Device::Cpu)
            .unwrap_err()
            .to_string();
        assert!(err.contains("unexpected tensor"), "got: {err}");

        // (c) Wrong shape rejected.
        let mut bad_shape = base_map.clone();
        bad_shape.insert(
            "zen7_loop.pass_bias".into(),
            Tensor::zeros(&[2, 16, 7], DType::F32, &Device::Cpu)?,
        );
        let p_shape = dir.path().join("bad_shape.safetensors");
        hanzo_ml::safetensors::save(&bad_shape, &p_shape)?;
        let err = LoopWeights::load_safetensors(&p_shape, &small_cfg, 4, 16, &Device::Cpu)
            .unwrap_err()
            .to_string();
        assert!(err.contains("shape mismatch"), "got: {err}");

        // (d) Wrong dtype rejected.
        let mut bad_dtype = base_map.clone();
        bad_dtype.insert(
            "zen7_loop.open_channel.mixer.15.mix_a_t".into(),
            Tensor::zeros(&[64, 4], DType::F32, &Device::Cpu)?,
        );
        let p_dtype = dir.path().join("bad_dtype.safetensors");
        hanzo_ml::safetensors::save(&bad_dtype, &p_dtype)?;
        let err = LoopWeights::load_safetensors(&p_dtype, &small_cfg, 4, 16, &Device::Cpu)
            .unwrap_err()
            .to_string();
        assert!(err.contains("dtype mismatch"), "got: {err}");

        // (e) NaN tensor rejected.
        let mut nan_map = base_map.clone();
        let mut pb_vec = vec![0.0f32; 2 * 16 * 8];
        pb_vec[17] = f32::NAN;
        nan_map.insert(
            "zen7_loop.pass_bias".into(),
            Tensor::from_vec(pb_vec, &[2, 16, 8], &Device::Cpu)?,
        );
        let p_nan = dir.path().join("nan.safetensors");
        hanzo_ml::safetensors::save(&nan_map, &p_nan)?;
        let err = LoopWeights::load_safetensors(&p_nan, &small_cfg, 4, 16, &Device::Cpu)
            .unwrap_err()
            .to_string();
        assert!(err.contains("non-finite"), "got: {err}");

        // (f) +Inf tensor rejected.
        let mut inf_map = base_map;
        let mut g_vec = vec![0.0f32; 4 * 16];
        g_vec[3] = f32::INFINITY;
        inf_map.insert(
            "zen7_loop.open_channel.pass.1.workspace_entry.gs_tanh".into(),
            Tensor::from_vec(g_vec, &[4, 16], &Device::Cpu)?,
        );
        let p_inf = dir.path().join("inf.safetensors");
        hanzo_ml::safetensors::save(&inf_map, &p_inf)?;
        let err = LoopWeights::load_safetensors(&p_inf, &small_cfg, 4, 16, &Device::Cpu)
            .unwrap_err()
            .to_string();
        assert!(err.contains("non-finite"), "got: {err}");

        Ok(())
    }

    #[test]
    fn reference_math_parity_workspace_entry_and_mixer_and_pass_bias() -> Result<()> {
        let hc = 4usize;
        let d = 16usize;
        let sdim = hc * d;
        let rank = 6usize;
        let b = 2usize;
        let s = 3usize;

        for (s_hat_mode, delta_rms_match) in [
            (SHatMode::RmsMatch, true),
            (SHatMode::RmsMatch, false),
            (SHatMode::MulRefRms, true),
        ] {
            let cfg = LoopConfig {
                architecture: "Zen7-Math-Test".into(),
                weights_file: "math.safetensors".into(),
                num_passes: 3,
                core_start: 2,
                core_end: 6,
                mixer_layers: vec![3, 5],
                s_hat_mode,
                delta_rms_match,
                pass_bias_shape: [2, 4, 8],
            };
            cfg.validate(8, 8)?;
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join(&cfg.weights_file);
            let map = build_synthetic_loop_tensors(&cfg, hc, d, rank, rank, 42)?;
            hanzo_ml::safetensors::save(&map, &path)?;
            let weights = LoopWeights::load_safetensors(&path, &cfg, hc, d, &Device::Cpu)?;

            let mut rng = StdRng::seed_from_u64(99);
            let anchor = seeded_f32(&mut rng, &[b, s, hc, d], 1.5)?;
            let s_prev = seeded_f32(&mut rng, &[b, s, hc, d], 1.5)?;
            let x_mid = seeded_f32(&mut rng, &[b, s, hc, d], 1.5)?;

            let anchor_v = anchor.flatten_all()?.to_vec1::<f32>()?;
            let s_prev_v = s_prev.flatten_all()?.to_vec1::<f32>()?;
            let x_mid_v = x_mid.flatten_all()?.to_vec1::<f32>()?;

            for pass_id in [1usize, 2] {
                // --- WorkspaceEntry reference check ---
                let got_entry = weights.workspace_entry.apply(&anchor, &s_prev, pass_id)?;
                let na_w = weights
                    .workspace_entry
                    .norm_a_weight
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let ns_w = weights
                    .workspace_entry
                    .norm_s_weight
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let na = ref_grouped_rms_norm(&anchor_v, &na_w, hc, d, RMS_EPS);
                let ns = ref_grouped_rms_norm(&s_prev_v, &ns_w, hc, d, RMS_EPS);
                let s_hat = match s_hat_mode {
                    SHatMode::RmsMatch => ref_rms_match(&ns, &anchor_v, hc, d, RMS_EPS),
                    SHatMode::MulRefRms => {
                        let mut sh = vec![0.0f32; ns.len()];
                        for tok in 0..(b * s) {
                            for st in 0..hc {
                                let off = tok * sdim + st * d;
                                let r_rms = (anchor_v[off..off + d]
                                    .iter()
                                    .map(|&v| f64::from(v) * f64::from(v))
                                    .sum::<f64>()
                                    / d as f64
                                    + RMS_EPS)
                                    .sqrt();
                                for j in 0..d {
                                    sh[off + j] = (f64::from(ns[off + j]) * r_rms) as f32;
                                }
                            }
                        }
                        sh
                    }
                };
                // Concat order `[ns, na]` per token.
                let mut cat = Vec::with_capacity(b * s * 2 * sdim);
                for tok in 0..(b * s) {
                    cat.extend_from_slice(&ns[tok * sdim..(tok + 1) * sdim]);
                    cat.extend_from_slice(&na[tok * sdim..(tok + 1) * sdim]);
                }
                let a_v = weights
                    .workspace_entry
                    .entry_a_t
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let b_v = weights
                    .workspace_entry
                    .entry_b_t
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let mid = ref_bf16_matmul(&cat, b * s, 2 * sdim, &a_v, rank);
                let mut delta = ref_bf16_matmul(&mid, b * s, rank, &b_v, sdim);
                if delta_rms_match {
                    delta = ref_rms_match(&delta, &anchor_v, hc, d, RMS_EPS);
                }
                let gs = weights.workspace_entry.gs_tanh[pass_id - 1]
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let gm = if delta_rms_match {
                    &weights.workspace_entry.gm_tanh[pass_id - 1]
                } else {
                    &weights.workspace_entry.gm[pass_id - 1]
                }
                .flatten_all()?
                .to_vec1::<f32>()?;
                let mut expected_entry = vec![0.0f32; anchor_v.len()];
                for tok in 0..(b * s) {
                    for idx in 0..sdim {
                        let k = tok * sdim + idx;
                        expected_entry[k] =
                            anchor_v[k] + gs[idx] * (s_hat[k] - anchor_v[k]) + gm[idx] * delta[k];
                    }
                }
                let exp_t = Tensor::from_vec(expected_entry, &[b, s, hc, d], &Device::Cpu)?;
                let diff = max_abs_diff(&got_entry, &exp_t)?;
                assert!(
                    diff <= 1e-5,
                    "workspace_entry mismatch (mode={s_hat_mode:?}, drm={delta_rms_match}, p={pass_id}): {diff}"
                );

                // --- CrossPassMixer reference check ---
                let mixer = &weights.mixers[&3];
                let got_mix = mixer.apply(&x_mid, &s_prev, pass_id)?;
                let nw = mixer.norm_weight.flatten_all()?.to_vec1::<f32>()?;
                let u = ref_grouped_rms_norm(&s_prev_v, &nw, hc, d, RMS_EPS);
                let ma = mixer
                    .mix_a_t
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let mb = mixer
                    .mix_b_t
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let mmid = ref_bf16_matmul(&u, b * s, sdim, &ma, rank);
                let mut mdelta = ref_bf16_matmul(&mmid, b * s, rank, &mb, sdim);
                if delta_rms_match {
                    mdelta = ref_rms_match(&mdelta, &x_mid_v, hc, d, RMS_EPS);
                }
                let g = if delta_rms_match {
                    &mixer.gamma_tanh[pass_id - 1]
                } else {
                    &mixer.gamma[pass_id - 1]
                }
                .flatten_all()?
                .to_vec1::<f32>()?;
                let sc = if delta_rms_match {
                    &mixer.one_plus_dkappa_tanh[pass_id - 1]
                } else {
                    &mixer.one_plus_dkappa[pass_id - 1]
                }
                .flatten_all()?
                .to_vec1::<f32>()?;
                let mut expected_mix = vec![0.0f32; x_mid_v.len()];
                for tok in 0..(b * s) {
                    for idx in 0..sdim {
                        let k = tok * sdim + idx;
                        expected_mix[k] = sc[idx] * x_mid_v[k] + g[idx] * mdelta[k];
                    }
                }
                let exp_m = Tensor::from_vec(expected_mix, &[b, s, hc, d], &Device::Cpu)?;
                let mdiff = max_abs_diff(&got_mix, &exp_m)?;
                assert!(
                    mdiff <= 1e-5,
                    "mixer mismatch (mode={s_hat_mode:?}, drm={delta_rms_match}, p={pass_id}): {mdiff}"
                );

                // --- pass_bias slice check ---
                for (rel_i, lid) in (cfg.core_start..cfg.core_end).enumerate() {
                    let b_slice = weights.router_bias(pass_id, lid, &cfg)?.unwrap();
                    let direct = weights.pass_bias.i((pass_id - 1, rel_i))?;
                    assert_eq!(max_abs_diff(&b_slice, &direct)?, 0.0);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn config_validation_and_pass_count_control() -> Result<()> {
        let mut cfg = LoopConfig::zen7_35b_default();
        assert!(cfg.validate(40, 256).is_ok());

        cfg.num_passes = 0;
        assert!(cfg.validate(40, 256).is_err());
        cfg.num_passes = 4;
        assert!(cfg.validate(40, 256).is_err());
        cfg.num_passes = 3;

        cfg.core_start = 28;
        assert!(cfg.validate(40, 256).is_err());
        cfg.core_start = 12;

        cfg.mixer_layers = vec![11, 15];
        assert!(cfg.validate(40, 256).is_err());
        cfg.mixer_layers = vec![15, 15];
        assert!(cfg.validate(40, 256).is_err());
        cfg.mixer_layers = vec![15, 19, 23, 27];

        cfg.pass_bias_shape = [2, 15, 256];
        assert!(cfg.validate(40, 256).is_err());
        cfg.pass_bias_shape = [2, 16, 128];
        assert!(cfg.validate(40, 256).is_err());

        assert_eq!(parse_pass_count("1", 3)?, 1);
        assert_eq!(parse_pass_count("2", 3)?, 2);
        assert_eq!(parse_pass_count("3", 3)?, 3);
        assert!(parse_pass_count("0", 3).is_err());
        assert!(parse_pass_count("4", 3).is_err());
        assert!(parse_pass_count("3", 2).is_err());
        assert!(parse_pass_count("abc", 3).is_err());
        Ok(())
    }
}
