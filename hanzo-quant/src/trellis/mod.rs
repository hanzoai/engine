//! Native Hadamard-Rotated Trellis Quantization (`oQh v2` / `trellis` 3-bit, 3.5-bit,
//! 4-bit, 6-bit with per-row scales and device-accelerated `hadamard_fwht` activation rotation).

use std::{
    collections::HashMap,
    sync::{atomic::AtomicUsize, Arc},
};

use hanzo_ml::{bail, DType, Device, Result, Tensor};
use hanzo_nn::Linear;
use serde::{Deserialize, Serialize};

use crate::{
    afq::AfqLayer, matches_module_pattern, recipe_entry, IsqType, QuantMethod, QuantMethodConfig,
    QuantizeOntoGuard, QuantizedConfig, QuantizedSerde, ShardedVarBuilder, UnquantLinear,
};

pub mod codebook;
#[cfg(feature = "cuda")]
pub mod cuda_ops;
#[cfg(feature = "metal")]
pub mod metal_ops;
#[cfg(all(test, feature = "metal"))]
mod moe_tests;
pub mod ops;
#[cfg(test)]
mod tests;

pub use codebook::{
    codebook_for_bits, dequantize_row16, gaussian_codebook_256, pack_tile_16x16, pack_tile_row,
    unpack_tile_16x16, unpack_tile_row, viterbi_quantize_row16, TrellisBits, CODEBOOK_SIZE,
    TILE_DIM, TILE_ELEMS,
};
#[cfg(feature = "cuda")]
pub use cuda_ops::{trellis_moe_decode_mv_cuda, trellis_prefill_mm_cuda};
#[cfg(feature = "metal")]
pub use metal_ops::trellis_moe_decode_mv_metal;
pub use ops::{
    apply_hadamard_rotation, deterministic_hadamard_signs, trellis_dequantize,
    trellis_dequantize_rotated, trellis_matmul, trellis_quantize, TrellisQuantizedTensor,
};

fn default_hadamard_block() -> usize {
    64
}

fn default_row_scale() -> bool {
    true
}

fn default_oqh_version() -> u32 {
    2
}

/// Configuration for a Hadamard-rotated trellis quantized linear layer (`oQh v2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrellisConfig {
    /// Target trellis bit-rate (`3`, `3.5`, `4`, or `6`).
    pub bits: TrellisBits,
    /// Orthogonal Walsh-Hadamard block size (`0` disables rotation; power of two when enabled).
    #[serde(default = "default_hadamard_block")]
    pub hadamard_block: usize,
    /// Deterministic Rademacher sign vector seed.
    #[serde(default)]
    pub hadamard_seed: u64,
    /// Enable per-output-row RMS/LS scale factors (recommended for `oQh v2`).
    #[serde(default = "default_row_scale")]
    pub row_scale: bool,
    /// `omlx_oqh` checkpoint schema version (`2` for `oQh v2`).
    #[serde(default = "default_oqh_version")]
    pub omlx_oqh_version: u32,
}

impl TrellisConfig {
    pub fn new(bits: TrellisBits) -> Self {
        Self {
            bits,
            hadamard_block: default_hadamard_block(),
            hadamard_seed: 0,
            row_scale: true,
            omlx_oqh_version: 2,
        }
    }

    pub fn with_hadamard(mut self, block: usize, seed: u64) -> Self {
        self.hadamard_block = block;
        self.hadamard_seed = seed;
        self
    }

    pub fn with_row_scale(mut self, enabled: bool) -> Self {
        self.row_scale = enabled;
        self
    }
}

/// Per-module recipe entry in an `omlx_oqh` v2 `config.json` quantization block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum OqhModuleRecipe {
    /// `false` leaves the module unquantized; `true` inherits the top-level trellis defaults.
    Flag(bool),
    /// Trellis-coded quantization override (3, 3.5, 4, or 6 bits).
    Trellis {
        bits: TrellisBits,
        #[serde(default, alias = "block")]
        hadamard_block: Option<usize>,
        #[serde(default)]
        hadamard_seed: Option<u64>,
        #[serde(default)]
        row_scale: Option<bool>,
    },
    /// Affine (AFQ) fallback override (e.g., 4-bit, 6-bit, or 8-bit for routers / embeddings / lm_head).
    Affine {
        bits: usize,
        group_size: usize,
        #[serde(default, alias = "block")]
        hadamard_block: usize,
    },
}

/// Resolved per-module quantization plan returned by `QuantizedConfig::oqh_at`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OqhResolvedModule {
    Trellis(TrellisConfig),
    Affine {
        bits: usize,
        group_size: usize,
        hadamard_block: usize,
    },
}

/// Parsed top-level fields + per-module map for `QuantizedConfig::OqhTrellis`.
pub(crate) struct ParsedOqhRest {
    pub hadamard_block: usize,
    pub hadamard_seed: u64,
    pub row_scale: bool,
    pub omlx_oqh_version: u32,
    pub modules: HashMap<String, OqhModuleRecipe>,
}

fn parse_single_oqh_module<E: serde::de::Error>(
    key: &str,
    value: serde_json::Value,
    default_group_size: usize,
) -> std::result::Result<OqhModuleRecipe, E> {
    match value {
        serde_json::Value::Bool(b) => Ok(OqhModuleRecipe::Flag(b)),
        serde_json::Value::Object(obj) => {
            let mode = obj
                .get("mode")
                .and_then(|v| v.as_str())
                .map(|s| s.to_ascii_lowercase());
            if matches!(
                mode.as_deref(),
                Some("bf16" | "f16" | "fp16" | "f32" | "none" | "unquantized" | "dense")
            ) {
                return Ok(OqhModuleRecipe::Flag(false));
            }
            let bits_val = obj.get("bits").ok_or_else(|| {
                E::custom(format!("omlx_oqh module `{key}` missing `bits` field"))
            })?;
            let is_affine = matches!(mode.as_deref(), Some("affine" | "afq"))
                || (mode.is_none()
                    && (obj.contains_key("group_size") || bits_val.as_u64() == Some(8)));
            if is_affine {
                let bits = bits_val.as_u64().ok_or_else(|| {
                    E::custom(format!(
                        "omlx_oqh affine module `{key}` requires integer `bits`"
                    ))
                })? as usize;
                let group_size = obj
                    .get("group_size")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize)
                    .unwrap_or(default_group_size);
                let hadamard_block = obj
                    .get("hadamard_block")
                    .or_else(|| obj.get("block"))
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize)
                    .unwrap_or(0);
                return Ok(OqhModuleRecipe::Affine {
                    bits,
                    group_size,
                    hadamard_block,
                });
            }
            if let Some(m) = mode.as_deref() {
                if !matches!(m, "trellis" | "oqh" | "omlx_oqh" | "oqh_trellis") {
                    return Err(E::custom(format!(
                        "omlx_oqh module `{key}` has unsupported mode `{m}`"
                    )));
                }
            }
            let bits = TrellisBits::from_json_value(bits_val).map_err(E::custom)?;
            let hadamard_block = obj
                .get("hadamard_block")
                .or_else(|| obj.get("block"))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize);
            let hadamard_seed = obj.get("hadamard_seed").and_then(|v| v.as_u64());
            let row_scale = obj.get("row_scale").and_then(|v| v.as_bool());
            Ok(OqhModuleRecipe::Trellis {
                bits,
                hadamard_block,
                hadamard_seed,
                row_scale,
            })
        }
        other => Err(E::custom(format!(
            "omlx_oqh module `{key}` must be bool or object, got {other}"
        ))),
    }
}

/// Parse extra keys in an `omlx_oqh` v2 JSON block into defaults and per-module recipes.
pub(crate) fn parse_oqh_rest<E: serde::de::Error>(
    rest: HashMap<String, serde_json::Value>,
    default_group_size: usize,
) -> std::result::Result<ParsedOqhRest, E> {
    let mut hadamard_block = default_hadamard_block();
    let mut hadamard_seed = 0u64;
    let mut row_scale = true;
    let mut omlx_oqh_version = 2u32;
    let mut modules = HashMap::new();

    for (key, value) in rest {
        match key.as_str() {
            "hadamard_block" | "block" => {
                if let Some(b) = value.as_u64() {
                    hadamard_block = b as usize;
                }
            }
            "hadamard_seed" => {
                if let Some(s) = value.as_u64() {
                    hadamard_seed = s;
                }
            }
            "row_scale" => {
                if let Some(rs) = value.as_bool() {
                    row_scale = rs;
                }
            }
            "omlx_oqh_version" | "omlx_oqh" | "version" => {
                if let Some(v) = value.as_u64() {
                    omlx_oqh_version = v as u32;
                }
            }
            "mode" | "tile_size" | "codebook" => {}
            "modules" => {
                if let serde_json::Value::Object(map) = value {
                    for (mkey, mval) in map {
                        let parsed = parse_single_oqh_module(&mkey, mval, default_group_size)?;
                        modules.insert(mkey, parsed);
                    }
                }
            }
            _ => {
                if matches!(
                    value,
                    serde_json::Value::Bool(_) | serde_json::Value::Object(_)
                ) {
                    let is_module_entry = match &value {
                        serde_json::Value::Bool(_) => true,
                        serde_json::Value::Object(o) => {
                            o.contains_key("bits") || o.contains_key("mode")
                        }
                        _ => false,
                    };
                    if is_module_entry {
                        let parsed = parse_single_oqh_module(&key, value, default_group_size)?;
                        modules.insert(key, parsed);
                    }
                }
            }
        }
    }

    Ok(ParsedOqhRest {
        hadamard_block,
        hadamard_seed,
        row_scale,
        omlx_oqh_version,
        modules,
    })
}

/// Resolve per-module recipe entry, supporting exact/suffix paths plus glob/regex patterns.
pub(crate) fn resolve_oqh_module(
    defaults: &TrellisConfig,
    modules: &HashMap<String, OqhModuleRecipe>,
    prefix: &str,
) -> Option<OqhResolvedModule> {
    let entry = recipe_entry(modules, prefix).or_else(|| {
        modules
            .iter()
            .find(|(pat, _)| {
                (pat.contains('*') || pat.starts_with("re:")) && matches_module_pattern(pat, prefix)
            })
            .map(|(_, v)| v)
    });

    match entry {
        Some(OqhModuleRecipe::Flag(false)) => None,
        Some(OqhModuleRecipe::Flag(true)) | None => {
            Some(OqhResolvedModule::Trellis(defaults.clone()))
        }
        Some(OqhModuleRecipe::Trellis {
            bits,
            hadamard_block,
            hadamard_seed,
            row_scale,
        }) => Some(OqhResolvedModule::Trellis(TrellisConfig {
            bits: *bits,
            hadamard_block: hadamard_block.unwrap_or(defaults.hadamard_block),
            hadamard_seed: hadamard_seed.unwrap_or(defaults.hadamard_seed),
            row_scale: row_scale.unwrap_or(defaults.row_scale),
            omlx_oqh_version: defaults.omlx_oqh_version,
        })),
        Some(OqhModuleRecipe::Affine {
            bits,
            group_size,
            hadamard_block,
        }) => Some(OqhResolvedModule::Affine {
            bits: *bits,
            group_size: *group_size,
            hadamard_block: *hadamard_block,
        }),
    }
}

/// Linear layer backed by Hadamard-rotated trellis quantization (`oQh v2`).
#[derive(Debug, Clone)]
pub struct TrellisLayer {
    qt: TrellisQuantizedTensor,
    bias: Option<Tensor>,
    config: TrellisConfig,
    dtype: DType,
}

impl TrellisLayer {
    /// Quantize a dense `[out_dim, in_dim]` weight tensor into a `TrellisLayer`.
    pub fn from_weight(
        weight: &Tensor,
        bias: Option<Tensor>,
        config: TrellisConfig,
    ) -> Result<Self> {
        let dtype = weight.dtype();
        let qt = trellis_quantize(weight, &config)?;
        let bias = bias.map(|b| b.to_device(qt.device())).transpose()?;
        Ok(Self {
            qt,
            bias,
            config,
            dtype,
        })
    }

    /// Construct directly from pre-quantized trellis tensors.
    pub fn from_quantized(
        qt: TrellisQuantizedTensor,
        bias: Option<Tensor>,
        config: TrellisConfig,
        dtype: DType,
    ) -> Self {
        Self {
            qt,
            bias,
            config,
            dtype,
        }
    }

    pub fn config(&self) -> &TrellisConfig {
        &self.config
    }

    pub fn quantized_tensor(&self) -> &TrellisQuantizedTensor {
        &self.qt
    }

    pub fn effective_bpw(&self) -> f64 {
        self.qt.effective_bpw()
    }

    /// Forward pass preserving input activation dtype (autocast-compatible wrapper).
    pub fn forward_autocast(&self, x: &Tensor) -> Result<Tensor> {
        QuantMethod::forward(self, x)
    }

    /// Load a linear projection configured by `QuantizedConfig::OqhTrellis`, dispatching
    /// trellis modules, affine fallback modules, or unquantized modules per `omlx_oqh` v2 recipe.
    pub fn trellis_linear_b(
        in_dim: usize,
        out_dim: usize,
        config: &QuantizedConfig,
        bias: bool,
        vb: ShardedVarBuilder,
    ) -> Result<Arc<dyn QuantMethod>> {
        if !matches!(config, QuantizedConfig::OqhTrellis { .. }) {
            bail!("Expected QuantizedConfig::OqhTrellis in TrellisLayer::trellis_linear_b");
        }
        let prefix = vb.prefix();
        match config.oqh_at(&prefix) {
            None => {
                let weight = vb.get_with_hints((out_dim, in_dim), "weight", Default::default())?;
                let b = if bias {
                    Some(vb.get((out_dim,), "bias")?)
                } else {
                    None
                };
                Ok(Arc::new(UnquantLinear::new(
                    QuantMethodConfig::Unquantized(Linear::new(weight, b)),
                )?))
            }
            Some(OqhResolvedModule::Affine {
                bits,
                group_size,
                hadamard_block,
            }) => {
                let afq_cfg = QuantizedConfig::Afq {
                    bits,
                    group_size,
                    hadamard_block,
                    modules: HashMap::new(),
                    hadamard_blocks: HashMap::new(),
                };
                AfqLayer::afq_linear_b(in_dim, out_dim, &afq_cfg, bias, vb)
            }
            Some(OqhResolvedModule::Trellis(tcfg)) => {
                let b = if bias && vb.contains_tensor("bias") {
                    Some(vb.get((out_dim,), "bias")?)
                } else {
                    None
                };
                if vb.contains_tensor("trellis_tiles") && vb.contains_tensor("row_scales") {
                    let tiles_n = out_dim.div_ceil(TILE_DIM);
                    let tiles_k = in_dim.div_ceil(TILE_DIM);
                    let tiles = vb.get_with_hints_dtype(
                        (tiles_n, tiles_k, tcfg.bits.tile_bytes()),
                        "trellis_tiles",
                        Default::default(),
                        DType::U8,
                    )?;
                    let row_scales = vb.get_with_hints_dtype(
                        (out_dim,),
                        "row_scales",
                        Default::default(),
                        DType::F32,
                    )?;
                    let signs = if tcfg.hadamard_block > 0 {
                        if vb.contains_tensor("signs") {
                            Some(vb.get_with_hints_dtype(
                                (in_dim,),
                                "signs",
                                Default::default(),
                                DType::F32,
                            )?)
                        } else {
                            Some(deterministic_hadamard_signs(
                                in_dim,
                                tcfg.hadamard_seed,
                                tiles.device(),
                            )?)
                        }
                    } else {
                        None
                    };
                    let qt = TrellisQuantizedTensor::from_parts(
                        tiles,
                        row_scales,
                        signs,
                        out_dim,
                        in_dim,
                        tcfg.bits,
                        tcfg.hadamard_block,
                    )?;
                    let out_dtype = vb.dtype();
                    Ok(Arc::new(Self::from_quantized(qt, b, tcfg, out_dtype)))
                } else {
                    let weight =
                        vb.get_with_hints((out_dim, in_dim), "weight", Default::default())?;
                    Ok(Arc::new(Self::from_weight(&weight, b, tcfg)?))
                }
            }
        }
    }
}

impl QuantizedSerde for TrellisLayer {
    fn name(&self) -> &'static str {
        "omlx_oqh_trellis"
    }
}

impl QuantMethod for TrellisLayer {
    fn new(_method: QuantMethodConfig) -> Result<Self>
    where
        Self: Sized,
    {
        bail!(
            "TrellisLayer should be constructed via TrellisLayer::from_weight or trellis_linear_b"
        )
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        trellis_dequantize(&self.qt, self.dtype)
    }

    fn forward_raw(&self, a: &Tensor) -> Result<Tensor> {
        let mut out = trellis_matmul(a, &self.qt)?;
        if let Some(ref b) = self.bias {
            let b_cast = if b.dtype() == out.dtype() {
                b.clone()
            } else {
                b.to_dtype(out.dtype())?
            };
            out = out.broadcast_add(&b_cast)?;
        }
        Ok(out)
    }

    fn quantized_act_type(&self) -> Option<DType> {
        None
    }

    fn dtype_and_device(&self) -> (DType, Device) {
        (self.dtype, self.qt.device().clone())
    }

    fn has_bias(&self) -> bool {
        self.bias.is_some()
    }

    fn add_delta_w(&self, delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        let w = self.dequantize_w()?;
        let delta_cast = if delta.dtype() == w.dtype() {
            delta.clone()
        } else {
            delta.to_dtype(w.dtype())?
        };
        let merged = (w + delta_cast)?;
        Ok(Arc::new(Self::from_weight(
            &merged,
            self.bias.clone(),
            self.config.clone(),
        )?))
    }

    fn apply_isq(
        self: Arc<Self>,
        dtype: Option<IsqType>,
        device: Device,
        n_quantized: &AtomicUsize,
        imatrix_weight: Option<Vec<f32>>,
        guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        if dtype.is_none() {
            return Ok(self);
        }
        let w = self.dequantize_w()?.to_device(&device)?;
        let b = self
            .bias
            .as_ref()
            .map(|b| b.to_device(&device))
            .transpose()?;
        let unquant = Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
            Linear::new(w, b),
        ))?);
        unquant.apply_isq(dtype, device, n_quantized, imatrix_weight, guard)
    }
}
