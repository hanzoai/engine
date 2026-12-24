// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Zero-materialization loader and runtime mounter for compressed low-rank + sparse behavioral
//! corrections (`ΔW_i = U_{r_i} V_{r_i}^T + S_i`) stored as compact `.safetensors` bundles.
//!
//! Supported factor encodings (per module, adaptive heterogeneous ranks `r_i` supported):
//! - **BF16**: `<module>.u.data` (`BF16 [N, r]`), `<module>.v.data` (`BF16 [r, K]`)
//! - **INT8 per-row symmetric**: `<module>.u.q` (`I8 [N, r]`) + `<module>.u.scale` (`F16 [N]`),
//!   `<module>.v.q` (`I8 [r, K]`) + `<module>.v.scale` (`F16 [r]`)
//! - **FP8 E4M3FN per-row**: `<module>.u.q` (`U8 [N, r]`) + `<module>.u.scale` (`F16 [N]`),
//!   `<module>.v.q` (`U8 [r, K]`) + `<module>.v.scale` (`F16 [r]`)
//! - **BitDelta 1-bit signed**: `<module>.bd.bits` (`U8 [N, ceil(K/8)]`, LSB-first bit=1 -> `+1`,
//!   bit=0 -> `-1`) + `<module>.bd.scale` (`F16 [N]`)
//!
//! Supported sparse residual encoding (optional per module):
//! - **Delta-encoded CSR**: `<module>.s.row_ptr` (`I32 [N+1]`), `<module>.s.col_delta` (`U16 [nnz]`),
//!   `<module>.s.vals` (`BF16 [nnz]`)
//!
//! All modules mount directly onto [`LowBitResidualLinear`] (`set_low_rank` / `set_sparse` /
//! `set_bitdelta`) and execute `y = Q(W)x + U_r(V_r^T x) + S x + (diag(α)·sign(ΔW)) x` without
//! ever materializing a dense `[N, K]` delta tensor. Unmounting (`unmount_from`) restores exact
//! zero-delta base execution.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::Read;
use std::path::Path;

use ::safetensors::tensor::TensorView;
use ::safetensors::{Dtype as StDtype, SafeTensors};
use half::{bf16, f16};
use hanzo_ml::{bail, DType, Device, Result, Tensor};

use crate::lowbit_residual::{
    BitDeltaResidual, LowBitResidualLinear, LowRankResidual, SparseCsrResidual,
};

/// Encoding format detected for a module's residual factors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FactorEncoding {
    Bf16,
    Int8PerRow,
    Fp8E4M3PerRow,
    BitDelta1Bit,
}

/// Canonical dense projection slot inside a Zen 7 / Qwen3.5 decoder layer targeted by a
/// [`CompressedDeltaBundle`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CompressedDeltaTarget {
    AttnQ,
    AttnK,
    AttnV,
    AttnO,
    LinearAttnOut,
    SharedExpertGate,
    SharedExpertUp,
    SharedExpertDown,
    MoeGate,
}

impl CompressedDeltaTarget {
    pub fn suffix(self) -> &'static str {
        match self {
            Self::AttnQ => "self_attn.q_proj",
            Self::AttnK => "self_attn.k_proj",
            Self::AttnV => "self_attn.v_proj",
            Self::AttnO => "self_attn.o_proj",
            Self::LinearAttnOut => "linear_attn.out_proj",
            Self::SharedExpertGate => "mlp.shared_expert.gate_proj",
            Self::SharedExpertUp => "mlp.shared_expert.up_proj",
            Self::SharedExpertDown => "mlp.shared_expert.down_proj",
            Self::MoeGate => "mlp.gate",
        }
    }

    /// Parses a normalized module name (e.g. `model.layers.24.linear_attn.out_proj.delta`,
    /// `layers.27.self_attn.q_proj`, `model.language_model.layers.24.mlp.shared_expert.down_proj.delta`,
    /// `model.language_model.layers.24.mlp.gate.delta`) into `(layer_idx, CompressedDeltaTarget)`.
    pub fn parse_module_name(name: &str) -> Option<(usize, Self)> {
        let stripped = name
            .strip_suffix(".delta")
            .or_else(|| name.strip_suffix(".weight"))
            .unwrap_or(name);
        let after_layers = stripped
            .strip_prefix("layers.")
            .or_else(|| stripped.split_once(".layers.").map(|(_, tail)| tail))?;
        let (layer_str, rest) = after_layers.split_once('.')?;
        let layer_idx = layer_str.parse::<usize>().ok()?;
        let target = match rest {
            "self_attn.q_proj" => Self::AttnQ,
            "self_attn.k_proj" => Self::AttnK,
            "self_attn.v_proj" => Self::AttnV,
            "self_attn.o_proj" => Self::AttnO,
            "linear_attn.out_proj" => Self::LinearAttnOut,
            "mlp.shared_expert.gate_proj" => Self::SharedExpertGate,
            "mlp.shared_expert.up_proj" => Self::SharedExpertUp,
            "mlp.shared_expert.down_proj" => Self::SharedExpertDown,
            "mlp.gate" => Self::MoeGate,
            _ => return None,
        };
        Some((layer_idx, target))
    }
}

/// One decoded compact correction module ready for zero-materialization execution.
#[derive(Clone, Debug)]
pub struct CompressedDeltaModule {
    pub module_name: String,
    pub n_out: usize,
    pub k_in: usize,
    pub rank: usize,
    pub nnz: usize,
    pub factor_encoding: FactorEncoding,
    pub low_rank: Option<LowRankResidual>,
    pub sparse: Option<SparseCsrResidual>,
    pub bitdelta: Option<BitDeltaResidual>,
}

impl CompressedDeltaModule {
    /// Exact device-resident byte footprint of this module's low-rank `(U^T, V)`, 1-bit BitDelta
    /// `(packed_bits, row_scales)`, and optional CSR sparse buffers (never materializing dense `[N, K]`).
    pub fn resident_bytes(&self) -> usize {
        let lr = self
            .low_rank
            .as_ref()
            .map_or(0, |r| r.param_count().saturating_mul(4)); // F32 U^T + V
        let sp = self.sparse.as_ref().map_or(0, |s| {
            // row_ptr (u32 [N+1]) + col_idx (u32 [nnz]) + values (f32 [nnz]) + row_idx (u32 [nnz])
            (s.n_out + 1)
                .saturating_mul(4)
                .saturating_add(s.nnz().saturating_mul(12))
        });
        let bd = self
            .bitdelta
            .as_ref()
            .map_or(0, BitDeltaResidual::resident_bytes);
        lr.saturating_add(sp).saturating_add(bd)
    }

    /// Evaluates `(x @ V) @ U^T + x @ S^T + x @ (diag(α)·sign(ΔW))^T` in F32 without materializing
    /// dense `[N, K]`, returning a tensor matching `x`'s leading shape `[..., n_out]` in `out_dtype`
    /// on `x.device()`.
    pub fn apply_residual(&self, x: &Tensor, out_dtype: DType) -> Result<Tensor> {
        let dims = x.dims();
        if dims.len() < 2 {
            bail!(
                "CompressedDeltaModule '{}' expected rank >= 2 input, got shape {:?}",
                self.module_name,
                dims
            );
        }
        let k_in = *dims.last().unwrap();
        if k_in != self.k_in {
            bail!(
                "CompressedDeltaModule '{}' input dim mismatch: x has K={k_in}, module expects K={}",
                self.module_name,
                self.k_in
            );
        }
        let leading = &dims[..dims.len() - 1];
        let m_rows: usize = leading.iter().product();
        let mut out_shape = leading.to_vec();
        out_shape.push(self.n_out);
        if m_rows == 0 {
            return Tensor::zeros(out_shape.as_slice(), out_dtype, x.device());
        }

        let x_dev = x.device();
        let w_dev = self
            .low_rank
            .as_ref()
            .map(|lr| lr.v.device())
            .or_else(|| self.bitdelta.as_ref().map(|bd| bd.packed_bits.device()))
            .unwrap_or(x_dev);
        // On CUDA, cuBLAS SGEMM selects different tile/split-K kernels as `m` crosses small
        // thresholds (e.g. m=16), which would introduce ~1e-6 divergence between batch=1,
        // uniform batch=B, and mixed-SKU batch=B (where only a subset of rows call this module).
        // Because `r <= 64`, evaluating each batch row `[1, ..., K]` independently is negligible
        // overhead and guarantees bit-exact batch invariance.
        if dims.len() >= 3 && dims[0] > 1 && w_dev.is_cuda() {
            let batch = dims[0];
            let mut rows = Vec::with_capacity(batch);
            for b in 0..batch {
                rows.push(self.apply_residual(&x.narrow(0, b, 1)?, out_dtype)?);
            }
            return Tensor::cat(&rows, 0);
        }
        let x_2d = x.contiguous()?.reshape((m_rows, k_in))?;
        let x_2d = if x_2d.device().same_device(w_dev) {
            x_2d
        } else {
            x_2d.to_device(w_dev)?
        };

        let mut delta = if let Some(lr) = &self.low_rank {
            let d = lr.forward_2d(&x_2d, DType::F32)?;
            if let Some(bd) = &self.bitdelta {
                bd.add_to_output_2d(&x_2d, &d)?
            } else {
                d
            }
        } else if let Some(bd) = &self.bitdelta {
            bd.forward_2d(&x_2d, DType::F32)?
        } else {
            Tensor::zeros((m_rows, self.n_out), DType::F32, w_dev)?
        };
        if let Some(sp) = &self.sparse {
            delta = sp.add_to_output_2d(&x_2d, &delta)?;
        }
        let delta = if delta.device().same_device(x_dev) {
            delta
        } else {
            delta.to_device(x_dev)?
        };
        let delta = if delta.dtype() != out_dtype {
            delta.to_dtype(out_dtype)?
        } else {
            delta
        };
        delta.reshape(out_shape.as_slice())
    }

    /// Computes `y_base + (x @ V) @ U^T + x @ S^T` accumulating in F32 and rounding once back to
    /// `y_base.dtype()`, without materializing a dense `[N, K]` matrix.
    pub fn apply_residual_into(&self, x: &Tensor, y_base: &Tensor) -> Result<Tensor> {
        let out_dtype = y_base.dtype();
        let delta_f32 = self.apply_residual(x, DType::F32)?;
        let y_f32 = if out_dtype == DType::F32 {
            y_base.clone()
        } else {
            y_base.to_dtype(DType::F32)?
        };
        let sum = (y_f32 + delta_f32)?;
        if out_dtype == DType::F32 {
            Ok(sum)
        } else {
            sum.to_dtype(out_dtype)
        }
    }
}

/// Multi-module compact behavioral correction bundle (`ΔW_i = U_{r_i} V_{r_i}^T + S_i`).
#[derive(Clone, Debug)]
pub struct CompressedDeltaBundle {
    modules: BTreeMap<String, CompressedDeltaModule>,
    /// Precomputed O(1) `(layer_idx, target) -> module_name` lookup table (zero hot-path allocs).
    target_index: HashMap<(usize, CompressedDeltaTarget), String>,
    /// Layers carrying at least one indexed projection delta.
    covered_layers: BTreeSet<usize>,
    source_bytes: usize,
    resident_bytes: usize,
}

impl CompressedDeltaBundle {
    /// Construct a bundle directly from decoded modules (useful for unit tests and in-memory
    /// compilation).
    pub fn from_modules(
        modules: BTreeMap<String, CompressedDeltaModule>,
        source_bytes: usize,
    ) -> Self {
        let mut target_index = HashMap::with_capacity(modules.len());
        let mut covered_layers = BTreeSet::new();
        let mut resident_bytes = 0usize;
        for (name, m) in &modules {
            resident_bytes = resident_bytes.saturating_add(m.resident_bytes());
            if let Some((layer_idx, target)) = CompressedDeltaTarget::parse_module_name(name) {
                covered_layers.insert(layer_idx);
                target_index.insert((layer_idx, target), name.clone());
            }
        }
        Self {
            modules,
            target_index,
            covered_layers,
            source_bytes,
            resident_bytes,
        }
    }

    /// Load a compact correction `.safetensors` file directly into device-ready residuals
    /// without materializing dense `[N, K]` delta matrices.
    pub fn load(path: impl AsRef<Path>, dev: &Device) -> Result<Self> {
        let bytes = crate::pinned::read(path.as_ref()).map_err(|e| {
            hanzo_ml::Error::msg(format!(
                "failed to read compressed delta bundle {}: {e}",
                path.as_ref().display()
            ))
        })?;
        Self::from_safetensors_bytes(&bytes, dev)
    }

    /// Parse a compact correction bundle from raw `.safetensors` bytes.
    pub fn from_safetensors_bytes(bytes: &[u8], dev: &Device) -> Result<Self> {
        let (_, meta) = SafeTensors::read_metadata(bytes).map_err(|e| {
            hanzo_ml::Error::msg(format!("invalid compressed delta safetensors metadata: {e}"))
        })?;
        let header_meta = meta.metadata();
        let st = SafeTensors::deserialize(bytes).map_err(|e| {
            hanzo_ml::Error::msg(format!("invalid compressed delta safetensors: {e}"))
        })?;

        let mut lr_module_names: BTreeSet<String> = BTreeSet::new();
        let mut bd_module_names: BTreeSet<String> = BTreeSet::new();
        for name in st.names() {
            if let Some(prefix) = name
                .strip_suffix(".u.data")
                .or_else(|| name.strip_suffix(".u.q"))
            {
                lr_module_names.insert(prefix.to_string());
            } else if let Some(prefix) = name.strip_suffix(".bd.bits") {
                bd_module_names.insert(prefix.to_string());
            }
        }
        if lr_module_names.is_empty() && bd_module_names.is_empty() {
            bail!(
                "compressed delta bundle contains no `<module>.u.data`, `<module>.u.q`, or `<module>.bd.bits` tensors"
            );
        }

        let all_names: BTreeSet<String> = lr_module_names
            .iter()
            .chain(bd_module_names.iter())
            .cloned()
            .collect();

        let mut modules = BTreeMap::new();
        for mname in all_names {
            let has_lr = lr_module_names.contains(&mname);
            let has_bd = bd_module_names.contains(&mname);

            let (n_out, k_in, rank, factor_encoding, low_rank, bitdelta) = if has_bd && !has_lr {
                let bd = decode_bitdelta(&st, &mname, header_meta.as_ref(), dev)?;
                let (n_out, k_in) = (bd.n_out, bd.k_in);
                (n_out, k_in, 0usize, FactorEncoding::BitDelta1Bit, None, Some(bd))
            } else {
                let (u_f32, n_out, r_u, enc_u) = decode_factor(&st, &format!("{mname}.u"))?;
                let (v_rk_f32, r_v, k_in, enc_v) = decode_factor(&st, &format!("{mname}.v"))?;
                if r_u != r_v || r_u == 0 {
                    bail!(
                        "compressed delta module {mname}: rank mismatch U=({n_out},{r_u}), V=({r_v},{k_in})"
                    );
                }
                if enc_u != enc_v {
                    bail!(
                        "compressed delta module {mname}: mismatched factor encodings U={enc_u:?}, V={enc_v:?}"
                    );
                }
                // Python stores V as [rank, k_in]; LowRankResidual expects V as [k_in, rank].
                let v_kr_f32 = transpose_2d(&v_rk_f32, r_v, k_in);
                let lr =
                    LowRankResidual::from_slices(&u_f32, &v_kr_f32, n_out, k_in, r_u, 1.0, dev)?;
                let bd = if has_bd {
                    let b = decode_bitdelta(&st, &mname, header_meta.as_ref(), dev)?;
                    if b.n_out != n_out || b.k_in != k_in {
                        bail!(
                            "compressed delta module {mname}: bitdelta dims ({},{}) != low_rank ({n_out},{k_in})",
                            b.n_out,
                            b.k_in
                        );
                    }
                    Some(b)
                } else {
                    None
                };
                (n_out, k_in, r_u, enc_u, Some(lr), bd)
            };

            let sparse = if st.tensor(&format!("{mname}.s.row_ptr")).is_ok() {
                decode_delta_csr(&st, &mname, n_out, k_in, dev)?
            } else {
                None
            };
            let nnz = sparse.as_ref().map_or(0, SparseCsrResidual::nnz);

            modules.insert(
                mname.clone(),
                CompressedDeltaModule {
                    module_name: mname,
                    n_out,
                    k_in,
                    rank,
                    nnz,
                    factor_encoding,
                    low_rank,
                    sparse,
                    bitdelta,
                },
            );
        }

        Ok(Self::from_modules(modules, bytes.len()))
    }

    pub fn len(&self) -> usize {
        self.modules.len()
    }

    pub fn is_empty(&self) -> bool {
        self.modules.is_empty()
    }

    pub fn source_bytes(&self) -> usize {
        self.source_bytes
    }

    /// Total device-resident bytes across all low-rank and CSR sparse buffers in this bundle.
    pub fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }

    pub fn module_names(&self) -> impl Iterator<Item = &str> {
        self.modules.keys().map(String::as_str)
    }

    pub fn get(&self, module_name: &str) -> Option<&CompressedDeltaModule> {
        self.modules.get(module_name)
    }

    /// O(1) check whether `layer_idx` has any dense projection deltas in this bundle.
    #[inline]
    pub fn has_layer(&self, layer_idx: usize) -> bool {
        self.covered_layers.contains(&layer_idx)
    }

    /// Sorted list of decoder layer indices covered by this bundle.
    pub fn covered_layers(&self) -> Vec<usize> {
        self.covered_layers.iter().copied().collect()
    }

    /// O(1) zero-allocation lookup for `(layer_idx, target)` across all supported module name
    /// prefixes (`model.layers.{L}.{suffix}[.delta]`, `layers.{L}.{suffix}[.delta]`, etc.).
    #[inline]
    pub fn get_target(
        &self,
        layer_idx: usize,
        target: CompressedDeltaTarget,
    ) -> Option<&CompressedDeltaModule> {
        let name = self.target_index.get(&(layer_idx, target))?;
        self.modules.get(name)
    }

    /// Mount this bundle's low-rank, sparse, and/or 1-bit BitDelta residuals for `module_name`
    /// onto `linear` without modifying the quantized base weight or materializing dense `[N, K]`
    /// tensors. Returns `Ok(true)` if the module was present and mounted, `Ok(false)` if not in bundle.
    pub fn mount_into(&self, module_name: &str, linear: &LowBitResidualLinear) -> Result<bool> {
        let Some(m) = self.modules.get(module_name) else {
            return Ok(false);
        };
        linear.set_low_rank(m.low_rank.clone())?;
        linear.set_sparse(m.sparse.clone())?;
        linear.set_bitdelta(m.bitdelta.clone())?;
        Ok(true)
    }

    /// Unmount residuals from `linear`, restoring exact zero-delta base execution.
    pub fn unmount_from(linear: &LowBitResidualLinear) -> Result<()> {
        linear.clear_residuals()
    }
}

/// Fast header-only check returning `true` when `path` is a `.safetensors` compressed delta bundle
/// carrying `<module>.u.{data,q}` + `<module>.v.{data,q}` factors or `<module>.bd.bits` + `<module>.bd.scale`
/// BitDelta tensors (zero tensor payload reads).
pub fn is_compressed_delta_safetensors(path: &Path) -> bool {
    if !path.is_file()
        || !path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
    {
        return false;
    }
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut len_buf = [0u8; 8];
    if file.read_exact(&mut len_buf).is_err() {
        return false;
    }
    let header_len = u64::from_le_bytes(len_buf) as usize;
    if header_len == 0 || header_len > 64 * 1024 * 1024 {
        return false;
    }
    let mut header = vec![0u8; header_len];
    if file.read_exact(&mut header).is_err() {
        return false;
    }
    let Ok(root) = serde_json::from_slice::<serde_json::Map<String, serde_json::Value>>(&header)
    else {
        return false;
    };
    let mut has_u = false;
    let mut has_v = false;
    let mut has_bd_bits = false;
    let mut has_bd_scale = false;
    for k in root.keys() {
        if k.ends_with(".u.data") || k.ends_with(".u.q") {
            has_u = true;
        } else if k.ends_with(".v.data") || k.ends_with(".v.q") {
            has_v = true;
        } else if k.ends_with(".bd.bits") {
            has_bd_bits = true;
        } else if k.ends_with(".bd.scale") {
            has_bd_scale = true;
        }
        if (has_u && has_v) || (has_bd_bits && has_bd_scale) {
            return true;
        }
    }
    false
}

/// Decode a 1-bit BitDelta residual (`<module>.bd.bits` `U8 [N, ceil(K/8)]`, `<module>.bd.scale` `F16 [N]`).
fn decode_bitdelta(
    st: &SafeTensors<'_>,
    mname: &str,
    header_meta: Option<&HashMap<String, String>>,
    dev: &Device,
) -> Result<BitDeltaResidual> {
    let bits_name = format!("{mname}.bd.bits");
    let scale_name = format!("{mname}.bd.scale");
    let bits_tv = st
        .tensor(&bits_name)
        .map_err(|_| hanzo_ml::Error::msg(format!("missing BitDelta tensor {bits_name}")))?;
    let scale_tv = st
        .tensor(&scale_name)
        .map_err(|_| hanzo_ml::Error::msg(format!("missing BitDelta scale tensor {scale_name}")))?;

    let (n_out, packed_cols) = dims2(&bits_tv, &bits_name)?;
    if bits_tv.dtype() != StDtype::U8 {
        bail!(
            "{bits_name}: expected U8 bit-packed tensor, got {:?}",
            bits_tv.dtype()
        );
    }
    let k_in = if let Some(raw_k) = header_meta.and_then(|m| m.get(&format!("bd_k_in.{mname}"))) {
        let parsed = raw_k.parse::<usize>().map_err(|_| {
            hanzo_ml::Error::msg(format!("invalid bd_k_in.{mname} metadata value '{raw_k}'"))
        })?;
        if parsed == 0 || parsed.div_ceil(8) != packed_cols {
            bail!(
                "{bits_name}: metadata bd_k_in={parsed} incompatible with packed_cols={packed_cols}"
            );
        }
        parsed
    } else {
        packed_cols
            .checked_mul(8)
            .ok_or_else(|| hanzo_ml::Error::msg(format!("{bits_name}: packed_cols overflow")))?
    };

    let scale_sh = scale_tv.shape();
    if scale_sh.len() != 1 || scale_sh[0] != n_out {
        bail!("{scale_name}: expected 1D shape [{n_out}], got {scale_sh:?}");
    }
    let scales_f16: Vec<f16> = match scale_tv.dtype() {
        StDtype::F16 => scale_tv
            .data()
            .chunks_exact(2)
            .map(|c| f16::from_le_bytes([c[0], c[1]]))
            .collect(),
        StDtype::BF16 | StDtype::F32 => view_to_f32_scale(&scale_tv, &scale_name)?
            .into_iter()
            .map(f16::from_f32)
            .collect(),
        other => bail!("{scale_name}: expected F16/BF16/F32 scale tensor, got {other:?}"),
    };

    BitDeltaResidual::from_packed(bits_tv.data().to_vec(), scales_f16, n_out, k_in, 1.0, dev)
}

/// Decode a 2D factor matrix (`BF16`, `INT8` per-row, or `FP8 E4M3FN` per-row) into row-major `Vec<f32>`.
fn decode_factor(
    st: &SafeTensors<'_>,
    prefix: &str,
) -> Result<(Vec<f32>, usize, usize, FactorEncoding)> {
    if let Ok(tv) = st.tensor(&format!("{prefix}.data")) {
        let (rows, cols) = dims2(&tv, &format!("{prefix}.data"))?;
        let vals = view_to_f32_bf16_or_f32(&tv, &format!("{prefix}.data"))?;
        return Ok((vals, rows, cols, FactorEncoding::Bf16));
    }
    let q_name = format!("{prefix}.q");
    let s_name = format!("{prefix}.scale");
    let q_tv = st.tensor(&q_name).map_err(|_| {
        hanzo_ml::Error::msg(format!("missing factor tensor {prefix}.data or {q_name}"))
    })?;
    let s_tv = st
        .tensor(&s_name)
        .map_err(|_| hanzo_ml::Error::msg(format!("missing factor scale tensor {s_name}")))?;
    let (rows, cols) = dims2(&q_tv, &q_name)?;
    let scales = view_to_f32_scale(&s_tv, &s_name)?;
    if scales.len() != rows {
        bail!("{s_name} len {} != rows {rows}", scales.len());
    }
    let raw = q_tv.data();
    let mut out = Vec::with_capacity(rows * cols);
    match q_tv.dtype() {
        StDtype::I8 => {
            for r in 0..rows {
                let sc = scales[r];
                let row_slice = &raw[r * cols..(r + 1) * cols];
                for &b in row_slice {
                    out.push(f32::from(b as i8) * sc);
                }
            }
            Ok((out, rows, cols, FactorEncoding::Int8PerRow))
        }
        StDtype::U8 | StDtype::F8_E4M3 => {
            for r in 0..rows {
                let sc = scales[r];
                let row_slice = &raw[r * cols..(r + 1) * cols];
                for &b in row_slice {
                    out.push(decode_fp8_e4m3fn(b) * sc);
                }
            }
            Ok((out, rows, cols, FactorEncoding::Fp8E4M3PerRow))
        }
        other => bail!("{q_name}: unsupported quantized factor dtype {other:?}"),
    }
}

/// Decode IEEE-like FP8 E4M3FN byte (1 sign, 4 exponent bias=7, 3 mantissa, no Inf, 0x7F/0xFF=NaN).
#[inline]
fn decode_fp8_e4m3fn(bits: u8) -> f32 {
    let sign = if (bits & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((bits >> 3) & 0x0F) as i32;
    let mant = (bits & 0x07) as u32;
    if exp == 0 {
        if mant == 0 {
            return if sign < 0.0 { -0.0 } else { 0.0 };
        }
        // Subnormal: (-1)^s * 2^-6 * (mant / 8)
        return sign * (mant as f32) * (1.0f32 / 512.0f32);
    }
    if exp == 15 && mant == 7 {
        return f32::NAN;
    }
    let frac = 1.0f32 + (mant as f32) / 8.0f32;
    sign * frac * 2.0f32.powi(exp - 7)
}

/// Decode delta-encoded `uint16` CSR sparse residual (`row_ptr`, `col_delta`, `vals`).
fn decode_delta_csr(
    st: &SafeTensors<'_>,
    mname: &str,
    n_out: usize,
    k_in: usize,
    dev: &Device,
) -> Result<Option<SparseCsrResidual>> {
    let rp_name = format!("{mname}.s.row_ptr");
    let cd_name = format!("{mname}.s.col_delta");
    let v_name = format!("{mname}.s.vals");

    let rp_tv = st
        .tensor(&rp_name)
        .map_err(|_| hanzo_ml::Error::msg(format!("missing {rp_name}")))?;
    let cd_tv = st
        .tensor(&cd_name)
        .map_err(|_| hanzo_ml::Error::msg(format!("missing {cd_name}")))?;
    let v_tv = st
        .tensor(&v_name)
        .map_err(|_| hanzo_ml::Error::msg(format!("missing {v_name}")))?;

    let row_ptr = view_to_u32_from_i32_or_u32(&rp_tv, &rp_name)?;
    if row_ptr.len() != n_out + 1 {
        bail!(
            "{rp_name} len {} != n_out + 1 ({})",
            row_ptr.len(),
            n_out + 1
        );
    }
    let col_deltas = view_to_u16(&cd_tv, &cd_name)?;
    let vals = view_to_f32_bf16_or_f32(&v_tv, &v_name)?;
    let nnz = vals.len();
    if col_deltas.len() != nnz {
        bail!("{cd_name} len {} != {v_name} len {nnz}", col_deltas.len());
    }
    if nnz == 0 {
        return Ok(None);
    }

    let mut col_idx = vec![0u32; nnz];
    for r in 0..n_out {
        let s = row_ptr[r] as usize;
        let e = row_ptr[r + 1] as usize;
        if e < s || e > nnz {
            bail!("{rp_name} invalid range {s}..{e} at row {r} (nnz={nnz})");
        }
        let mut acc: u32 = 0;
        for p in s..e {
            acc = acc
                .checked_add(u32::from(col_deltas[p]))
                .ok_or_else(|| hanzo_ml::Error::msg("CSR column delta overflow"))?;
            if acc as usize >= k_in {
                bail!("{cd_name} decoded col {acc} >= k_in {k_in} at row {r}");
            }
            col_idx[p] = acc;
        }
    }

    let sp = SparseCsrResidual::new(n_out, k_in, row_ptr, col_idx, vals, 1.0, dev)?;
    Ok(Some(sp))
}

fn dims2(tv: &TensorView<'_>, name: &str) -> Result<(usize, usize)> {
    let sh = tv.shape();
    if sh.len() != 2 {
        bail!("{name}: expected 2D tensor, got shape {sh:?}");
    }
    Ok((sh[0], sh[1]))
}

fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    dst
}

fn view_to_f32_bf16_or_f32(tv: &TensorView<'_>, name: &str) -> Result<Vec<f32>> {
    let raw = tv.data();
    match tv.dtype() {
        StDtype::BF16 => Ok(raw
            .chunks_exact(2)
            .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()),
        StDtype::F16 => Ok(raw
            .chunks_exact(2)
            .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()),
        StDtype::F32 => Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        other => bail!("{name}: expected BF16/F16/F32, got {other:?}"),
    }
}

fn view_to_f32_scale(tv: &TensorView<'_>, name: &str) -> Result<Vec<f32>> {
    view_to_f32_bf16_or_f32(tv, name)
}

fn view_to_u32_from_i32_or_u32(tv: &TensorView<'_>, name: &str) -> Result<Vec<u32>> {
    let raw = tv.data();
    match tv.dtype() {
        StDtype::I32 => {
            let mut out = Vec::with_capacity(raw.len() / 4);
            for c in raw.chunks_exact(4) {
                let v = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if v < 0 {
                    bail!("{name}: negative row_ptr entry {v}");
                }
                out.push(v as u32);
            }
            Ok(out)
        }
        StDtype::U32 => Ok(raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        other => bail!("{name}: expected I32/U32, got {other:?}"),
    }
}

fn view_to_u16(tv: &TensorView<'_>, name: &str) -> Result<Vec<u16>> {
    let raw = tv.data();
    match tv.dtype() {
        StDtype::U16 => Ok(raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()),
        StDtype::I16 => {
            let mut out = Vec::with_capacity(raw.len() / 2);
            for c in raw.chunks_exact(2) {
                let v = i16::from_le_bytes([c[0], c[1]]);
                if v < 0 {
                    bail!("{name}: negative u16 delta {v}");
                }
                out.push(v as u16);
            }
            Ok(out)
        }
        other => bail!("{name}: expected U16, got {other:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ::safetensors::serialize;
    use hanzo_ml::quantized::{GgmlDType, QTensor};
    use hanzo_ml::Tensor;

    fn make_bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        out
    }

    fn make_f16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        }
        out
    }

    fn make_i32_bytes(vals: &[i32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn make_u16_bytes(vals: &[u16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn bf16_and_int8_adaptive_bundle_zero_mat_parity_and_unmount() -> Result<()> {
        let n_out = 64usize;
        let k_in = 128usize;
        let r_bf16 = 4usize;
        let r_int8 = 8usize;

        // Deterministic synthetic factors
        let u_bf16_f32: Vec<f32> = (0..n_out * r_bf16)
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.01)
            .collect();
        let v_bf16_f32: Vec<f32> = (0..r_bf16 * k_in)
            .map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.01)
            .collect();

        // INT8 per-row factors
        let u_i8_raw: Vec<u8> = (0..n_out * r_int8)
            .map(|i| ((((i * 23 + 5) % 199) as i32 - 99) as i8) as u8)
            .collect();
        let u_i8_sc: Vec<f32> = (0..n_out).map(|r| 0.002 + (r as f32) * 1e-4).collect();
        let v_i8_raw: Vec<u8> = (0..r_int8 * k_in)
            .map(|i| ((((i * 11 + 2) % 199) as i32 - 99) as i8) as u8)
            .collect();
        let v_i8_sc: Vec<f32> = (0..r_int8).map(|r| 0.003 + (r as f32) * 2e-4).collect();

        // Delta-encoded sparse residual for module A: 2 entries in row 1 (cols 5, 19 -> deltas 5, 14) and 1 in row 3 (col 100 -> delta 100)
        let mut row_ptr = vec![0i32; n_out + 1];
        for r in 2..=n_out {
            row_ptr[r] = 2;
        }
        for r in 4..=n_out {
            row_ptr[r] = 3;
        }
        let col_deltas = vec![5u16, 14u16, 100u16];
        let sp_vals = vec![0.25f32, -0.125f32, 0.5f32];

        let u_bf16_bytes = make_bf16_bytes(&u_bf16_f32);
        let v_bf16_bytes = make_bf16_bytes(&v_bf16_f32);
        let u_sc_bytes = make_f16_bytes(&u_i8_sc);
        let v_sc_bytes = make_f16_bytes(&v_i8_sc);
        let rp_bytes = make_i32_bytes(&row_ptr);
        let cd_bytes = make_u16_bytes(&col_deltas);
        let sp_val_bytes = make_bf16_bytes(&sp_vals);

        let tensors: Vec<(String, TensorView<'_>)> = vec![
            (
                "layer.24.proj_a.u.data".into(),
                TensorView::new(StDtype::BF16, vec![n_out, r_bf16], &u_bf16_bytes).unwrap(),
            ),
            (
                "layer.24.proj_a.v.data".into(),
                TensorView::new(StDtype::BF16, vec![r_bf16, k_in], &v_bf16_bytes).unwrap(),
            ),
            (
                "layer.24.proj_a.s.row_ptr".into(),
                TensorView::new(StDtype::I32, vec![n_out + 1], &rp_bytes).unwrap(),
            ),
            (
                "layer.24.proj_a.s.col_delta".into(),
                TensorView::new(StDtype::U16, vec![3], &cd_bytes).unwrap(),
            ),
            (
                "layer.24.proj_a.s.vals".into(),
                TensorView::new(StDtype::BF16, vec![3], &sp_val_bytes).unwrap(),
            ),
            (
                "layer.25.proj_b.u.q".into(),
                TensorView::new(StDtype::I8, vec![n_out, r_int8], &u_i8_raw).unwrap(),
            ),
            (
                "layer.25.proj_b.u.scale".into(),
                TensorView::new(StDtype::F16, vec![n_out], &u_sc_bytes).unwrap(),
            ),
            (
                "layer.25.proj_b.v.q".into(),
                TensorView::new(StDtype::I8, vec![r_int8, k_in], &v_i8_raw).unwrap(),
            ),
            (
                "layer.25.proj_b.v.scale".into(),
                TensorView::new(StDtype::F16, vec![r_int8], &v_sc_bytes).unwrap(),
            ),
        ];

        let st_bytes = serialize(tensors, None)
            .map_err(|e| hanzo_ml::Error::msg(format!("serialize failed: {e}")))?;

        let dev = Device::Cpu;
        let bundle = CompressedDeltaBundle::from_safetensors_bytes(&st_bytes, &dev)?;
        assert_eq!(bundle.len(), 2);
        let mod_a = bundle.get("layer.24.proj_a").unwrap();
        assert_eq!(mod_a.rank, r_bf16);
        assert_eq!(mod_a.nnz, 3);
        assert_eq!(mod_a.factor_encoding, FactorEncoding::Bf16);
        let mod_b = bundle.get("layer.25.proj_b").unwrap();
        assert_eq!(mod_b.rank, r_int8);
        assert_eq!(mod_b.nnz, 0);
        assert_eq!(mod_b.factor_encoding, FactorEncoding::Int8PerRow);

        // Quantized Q8_0 base weight wrapped in LowBitResidualLinear
        let base_w_vec: Vec<f32> = (0..n_out * k_in)
            .map(|i| (((i * 7 + 11) % 37) as f32 - 18.0) * 0.02)
            .collect();
        let base_w = Tensor::from_vec(base_w_vec, (n_out, k_in), &dev)?;
        let qt = QTensor::quantize(&base_w, GgmlDType::Q8_0)?;
        let linear = LowBitResidualLinear::new(qt, None, None, None, None)?;

        let x_vec: Vec<f32> = (0..2 * k_in)
            .map(|i| (((i * 19 + 1) % 41) as f32 - 20.0) * 0.05)
            .collect();
        let x = Tensor::from_vec(x_vec, (2, k_in), &dev)?;

        let y_base = linear.forward(&x)?;
        assert!(bundle.mount_into("layer.24.proj_a", &linear)?);
        let y_mounted = linear.forward(&x)?;

        // Compute exact dense reference: y_base + x @ (U_bf16 @ V_bf16 + S)^T
        let u_q = Tensor::from_vec(
            u_bf16_f32
                .iter()
                .map(|&v| bf16::from_f32(v).to_f32())
                .collect(),
            (n_out, r_bf16),
            &dev,
        )?;
        let v_q = Tensor::from_vec(
            v_bf16_f32
                .iter()
                .map(|&v| bf16::from_f32(v).to_f32())
                .collect(),
            (r_bf16, k_in),
            &dev,
        )?;
        let mut s_dense = vec![0.0f32; n_out * k_in];
        s_dense[1 * k_in + 5] = bf16::from_f32(0.25).to_f32();
        s_dense[1 * k_in + 19] = bf16::from_f32(-0.125).to_f32();
        s_dense[3 * k_in + 100] = bf16::from_f32(0.5).to_f32();
        let s_t = Tensor::from_vec(s_dense, (n_out, k_in), &dev)?;
        let delta_dense = u_q.matmul(&v_q)?.add(&s_t)?;
        let y_expected = y_base.add(&x.matmul(&delta_dense.t()?)?)?;

        let max_err: f32 = y_mounted
            .sub(&y_expected)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar()?;
        assert!(
            max_err < 1e-5,
            "zero-materialization parity err {max_err} >= 1e-5"
        );

        // Verify bit-exact unmount restores y_base with 0.0 diff!
        CompressedDeltaBundle::unmount_from(&linear)?;
        let y_unmounted = linear.forward(&x)?;
        let unmount_diff: f32 = y_unmounted
            .sub(&y_base)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar()?;
        assert_eq!(unmount_diff, 0.0, "unmount must be bit-exact 0.0");

        // Verify INT8 per-row module mounts cleanly and matches dequantized dense reference
        assert!(bundle.mount_into("layer.25.proj_b", &linear)?);
        let y_i8 = linear.forward(&x)?;
        let u_ref: &[u8] = &u_i8_raw;
        let u_i8_f32: Vec<f32> = (0..n_out)
            .flat_map(|r| {
                let sc = f16::from_f32(u_i8_sc[r]).to_f32();
                (0..r_int8).map(move |c| f32::from(u_ref[r * r_int8 + c] as i8) * sc)
            })
            .collect();
        let v_ref: &[u8] = &v_i8_raw;
        let v_i8_f32: Vec<f32> = (0..r_int8)
            .flat_map(|r| {
                let sc = f16::from_f32(v_i8_sc[r]).to_f32();
                (0..k_in).map(move |c| f32::from(v_ref[r * k_in + c] as i8) * sc)
            })
            .collect();
        let delta_i8 = Tensor::from_vec(u_i8_f32, (n_out, r_int8), &dev)?
            .matmul(&Tensor::from_vec(v_i8_f32, (r_int8, k_in), &dev)?)?;
        let y_i8_expected = y_base.add(&x.matmul(&delta_i8.t()?)?)?;
        let i8_err: f32 = y_i8
            .sub(&y_i8_expected)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar()?;
        assert!(i8_err < 1e-5, "INT8 factor parity err {i8_err} >= 1e-5");

        Ok(())
    }

    #[test]
    fn fp8_e4m3fn_decoder_matches_exact_values() {
        assert_eq!(decode_fp8_e4m3fn(0x00), 0.0);
        assert_eq!(decode_fp8_e4m3fn(0x38), 1.0); // exp=7, mant=0 -> 1.0
        assert_eq!(decode_fp8_e4m3fn(0xB8), -1.0);
        assert_eq!(decode_fp8_e4m3fn(0x7E), 448.0); // max finite E4M3FN = 448.0
        assert!(decode_fp8_e4m3fn(0x7F).is_nan());
        assert_eq!(decode_fp8_e4m3fn(0x01), 1.0 / 512.0); // smallest subnormal
    }

    #[test]
    fn real_zen7_compact_bundles_load_if_present() -> Result<()> {
        let dir = std::path::Path::new("/data/models/patches/nullspace_compressed");
        if !dir.exists() {
            return Ok(());
        }
        let dev = Device::Cpu;
        for (fname, expected_enc) in [
            (
                "zen7_nullspace_l24_35_svd_r64_s1_bf16_compact.safetensors",
                FactorEncoding::Bf16,
            ),
            (
                "zen7_nullspace_l24_35_svd_r64_s1_int8_compact.safetensors",
                FactorEncoding::Int8PerRow,
            ),
            (
                "zen7_nullspace_l24_35_adaptive_e995_s05_int8_compact.safetensors",
                FactorEncoding::Int8PerRow,
            ),
            (
                "zen7_nullspace_l24_35_adaptive_e995_s10_int8_compact.safetensors",
                FactorEncoding::Int8PerRow,
            ),
        ] {
            let p = dir.join(fname);
            if !p.exists() {
                continue;
            }
            let t0 = std::time::Instant::now();
            let bundle = CompressedDeltaBundle::load(&p, &dev)?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(bundle.len(), 57, "{fname} must contain 57 L24-35 modules");
            assert!(is_compressed_delta_safetensors(&p));
            assert_eq!(bundle.covered_layers(), (24..=35).collect::<Vec<_>>());
            assert!(bundle.has_layer(24));
            assert!(!bundle.has_layer(23));
            assert!(bundle
                .get_target(24, CompressedDeltaTarget::LinearAttnOut)
                .is_some());
            assert!(bundle
                .get_target(24, CompressedDeltaTarget::SharedExpertGate)
                .is_some());
            assert!(bundle
                .get_target(27, CompressedDeltaTarget::AttnQ)
                .is_some());
            assert!(bundle
                .get_target(27, CompressedDeltaTarget::AttnO)
                .is_some());
            let first = bundle
                .module_names()
                .next()
                .and_then(|k| bundle.get(k))
                .unwrap();
            assert_eq!(first.factor_encoding, expected_enc);
            // Smoke zero-materialization forward on the first module (decode M=1)
            let x = Tensor::ones((1, 1, first.k_in), hanzo_ml::DType::F32, &dev)?;
            let y_base = Tensor::zeros((1, 1, first.n_out), hanzo_ml::DType::F32, &dev)?;
            let y_tot = first.apply_residual_into(&x, &y_base)?;
            assert_eq!(y_tot.dims3()?, (1, 1, first.n_out));
            eprintln!(
                "[real_bundle] {fname}: 57 modules ({:.2} MiB file, {:.2} MiB resident) loaded in {:.1} ms (first mod {}x{} r={} nnz={})",
                bundle.source_bytes() as f64 / (1024.0 * 1024.0),
                bundle.resident_bytes() as f64 / (1024.0 * 1024.0),
                elapsed_ms,
                first.n_out,
                first.k_in,
                first.rank,
                first.nnz
            );
        }
        Ok(())
    }

    #[test]
    fn compressed_delta_target_parse_and_3d_residual_parity() -> Result<()> {
        assert_eq!(
            CompressedDeltaTarget::parse_module_name("model.layers.24.linear_attn.out_proj.delta"),
            Some((24, CompressedDeltaTarget::LinearAttnOut))
        );
        assert_eq!(
            CompressedDeltaTarget::parse_module_name("layers.27.self_attn.q_proj"),
            Some((27, CompressedDeltaTarget::AttnQ))
        );
        assert_eq!(
            CompressedDeltaTarget::parse_module_name(
                "model.language_model.layers.35.mlp.shared_expert.down_proj.delta"
            ),
            Some((35, CompressedDeltaTarget::SharedExpertDown))
        );
        assert_eq!(
            CompressedDeltaTarget::parse_module_name("model.layers.24.mlp.experts.gate_proj"),
            None
        );

        let dev = Device::Cpu;
        let (n_out, k_in, rank) = (6usize, 8usize, 2usize);
        let u: Vec<f32> = (0..n_out * rank)
            .map(|i| ((i as f32) * 0.17 - 0.5).sin() * 0.4)
            .collect();
        let v_kr: Vec<f32> = (0..k_in * rank)
            .map(|i| ((i as f32) * 0.23 - 0.3).cos() * 0.35)
            .collect();
        let low_rank = LowRankResidual::from_slices(&u, &v_kr, n_out, k_in, rank, 1.0, &dev)?;
        let sparse = SparseCsrResidual::new(
            n_out,
            k_in,
            vec![0, 1, 1, 2, 2, 3, 3],
            vec![1, 4, 7],
            vec![0.75, -1.25, 0.5],
            1.0,
            &dev,
        )?;
        let module = CompressedDeltaModule {
            module_name: "model.layers.27.self_attn.o_proj.delta".to_string(),
            n_out,
            k_in,
            rank,
            nnz: sparse.nnz(),
            factor_encoding: FactorEncoding::Bf16,
            low_rank: Some(low_rank),
            sparse: Some(sparse),
            bitdelta: None,
        };
        let mut map = BTreeMap::new();
        map.insert(module.module_name.clone(), module);
        let bundle = CompressedDeltaBundle::from_modules(map, 0);
        assert!(bundle.has_layer(27));
        assert!(!bundle.has_layer(26));
        let m = bundle
            .get_target(27, CompressedDeltaTarget::AttnO)
            .expect("indexed AttnO");

        // Build exact dense reference W_delta = U V^T + S
        let mut dense = vec![0.0f32; n_out * k_in];
        for n in 0..n_out {
            for k in 0..k_in {
                let mut s = 0.0f32;
                for r in 0..rank {
                    s += u[n * rank + r] * v_kr[k * rank + r];
                }
                dense[n * k_in + k] = s;
            }
        }
        dense[0 * k_in + 1] += 0.75;
        dense[2 * k_in + 4] += -1.25;
        dense[4 * k_in + 7] += 0.5;
        let w_delta = Tensor::from_vec(dense, (n_out, k_in), &dev)?;

        let x_vec: Vec<f32> = (0..2 * 3 * k_in)
            .map(|i| ((i as f32) * 0.13).sin())
            .collect();
        let x = Tensor::from_vec(x_vec, (2, 3, k_in), &dev)?;
        let y_base_vec: Vec<f32> = (0..2 * 3 * n_out)
            .map(|i| ((i as f32) * 0.09).cos())
            .collect();
        let y_base = Tensor::from_vec(y_base_vec, (2, 3, n_out), &dev)?;

        let got = m.apply_residual_into(&x, &y_base)?;
        let expected = (y_base.clone()
            + x.reshape((6, k_in))?
                .matmul(&w_delta.t()?)?
                .reshape((2, 3, n_out))?)?;
        let max_err: f32 = (got - expected)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar()?;
        assert!(max_err < 1e-5, "3D residual parity max_err={max_err}");

        // Batch=1 vs batch=2 row parity: each row in a batched call must match a standalone
        // batch=1 call identically.
        let r0_b1 = m.apply_residual_into(&x.narrow(0, 0, 1)?, &y_base.narrow(0, 0, 1)?)?;
        let r1_b1 = m.apply_residual_into(&x.narrow(0, 1, 1)?, &y_base.narrow(0, 1, 1)?)?;
        let b2 = m.apply_residual_into(&x, &y_base)?;
        let d0: f32 = (b2.narrow(0, 0, 1)? - r0_b1)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar()?;
        let d1: f32 = (b2.narrow(0, 1, 1)? - r1_b1)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar()?;
        assert!(
            d0 < 1e-6 && d1 < 1e-6,
            "batch parity drifted: d0={d0} d1={d1}"
        );
        Ok(())
    }

    #[test]
    fn bitdelta_roundtrip_safetensors_load_mount_accuracy_unmount_and_compression_ratio()
    -> Result<()> {
        let dev = Device::Cpu;
        let n_out = 256usize;
        let k_in = 512usize;
        let packed_cols = k_in.div_ceil(8);

        // Deterministic synthetic FP32 delta matrix ΔW [256, 512]
        let mut state: u64 = 0x517C_C1B7_2722_0A95;
        let mut next_u = || -> f32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32) / ((1u64 << 24) as f32)
        };
        let delta_f32: Vec<f32> = (0..n_out * k_in)
            .map(|_| {
                let mut g = -3.0f32;
                for _ in 0..6 {
                    g += next_u();
                }
                g * 0.02
            })
            .collect();

        // Encode BitDelta: optimal per-row L1 scale α_i = mean(|ΔW_{i,:}|) + packed sign bits
        let encoded = BitDeltaResidual::encode_from_f32(&delta_f32, n_out, k_in, 1.0, &dev)?;
        let bits_bytes = encoded.packed_bits_host().to_vec();
        let scale_bytes = make_f16_bytes(
            &encoded
                .row_scales_f16_host()
                .iter()
                .map(|s| s.to_f32())
                .collect::<Vec<_>>(),
        );

        let mname = "model.layers.24.self_attn.q_proj.delta";
        let tensors: Vec<(String, TensorView<'_>)> = vec![
            (
                format!("{mname}.bd.bits"),
                TensorView::new(StDtype::U8, vec![n_out, packed_cols], &bits_bytes).unwrap(),
            ),
            (
                format!("{mname}.bd.scale"),
                TensorView::new(StDtype::F16, vec![n_out], &scale_bytes).unwrap(),
            ),
        ];
        let mut metadata = HashMap::new();
        metadata.insert("format".into(), "hanzo-compressed-delta-v1".into());
        metadata.insert("encoding".into(), "bitdelta_1bit".into());

        let st_bytes = serialize(tensors, Some(metadata))
            .map_err(|e| hanzo_ml::Error::msg(format!("bitdelta serialize failed: {e}")))?;

        // Write to temp safetensors file to verify is_compressed_delta_safetensors + ::load
        let tmp_path = std::env::temp_dir().join(format!(
            "hanzo_quant_bitdelta_test_{}.safetensors",
            std::process::id()
        ));
        std::fs::write(&tmp_path, &st_bytes)
            .map_err(|e| hanzo_ml::Error::msg(format!("write tmp bitdelta: {e}")))?;
        assert!(
            is_compressed_delta_safetensors(&tmp_path),
            "header-only detector must recognize BitDelta .safetensors bundle"
        );
        let bundle = CompressedDeltaBundle::load(&tmp_path, &dev)?;
        let _ = std::fs::remove_file(&tmp_path);

        assert_eq!(bundle.len(), 1);
        assert!(bundle.has_layer(24));
        let m = bundle
            .get_target(24, CompressedDeltaTarget::AttnQ)
            .expect("BitDelta module must be indexed by target");
        assert_eq!(m.factor_encoding, FactorEncoding::BitDelta1Bit);
        assert_eq!(m.n_out, n_out);
        assert_eq!(m.k_in, k_in);
        assert_eq!(m.rank, 0);
        assert_eq!(m.nnz, 0);
        assert!(m.low_rank.is_none());
        assert!(m.bitdelta.is_some());

        // Verify 31x byte compression ratio: (N*K/8 + 2*N) vs 4*N*K
        let dense_fp32_bytes = 4 * n_out * k_in;
        let expected_bd_bytes = (n_out * k_in / 8) + 2 * n_out;
        assert_eq!(bundle.resident_bytes(), expected_bd_bytes);
        let compression_ratio = (dense_fp32_bytes as f64) / (bundle.resident_bytes() as f64);
        assert!(
            compression_ratio > 31.0,
            "expected >31x BitDelta byte compression ratio, got {compression_ratio:.2}x ({dense_fp32_bytes} vs {expected_bd_bytes})"
        );

        // Mount onto LowBitResidualLinear and verify forward accuracy vs exact diag(α) * sign(ΔW)
        let base_w_vec: Vec<f32> = (0..n_out * k_in)
            .map(|i| (((i * 11 + 5) % 43) as f32 - 21.0) * 0.015)
            .collect();
        let base_w = Tensor::from_vec(base_w_vec, (n_out, k_in), &dev)?;
        let qt = QTensor::quantize(&base_w, GgmlDType::Q8_0)?;
        let linear = LowBitResidualLinear::new(qt, None, None, None, None)?;

        let x_vec: Vec<f32> = (0..4 * k_in)
            .map(|i| (((i * 23 + 3) % 53) as f32 - 26.0) * 0.04)
            .collect();
        let x = Tensor::from_vec(x_vec, (4, k_in), &dev)?;
        let y_base = linear.forward(&x)?;

        assert!(bundle.mount_into(mname, &linear)?);
        let y_mounted = linear.forward(&x)?;

        // Exact reference W_bd = diag(f16(α)) * sign(ΔW)
        let mut w_bd_dense = vec![0.0f32; n_out * k_in];
        for r in 0..n_out {
            let row = &delta_f32[r * k_in..(r + 1) * k_in];
            let mean_abs =
                (row.iter().map(|v| f64::from(v.abs())).sum::<f64>() / (k_in as f64)) as f32;
            let alpha = f16::from_f32(mean_abs).to_f32();
            for c in 0..k_in {
                w_bd_dense[r * k_in + c] = if row[c] >= 0.0 { alpha } else { -alpha };
            }
        }
        let w_bd_t = Tensor::from_vec(w_bd_dense, (n_out, k_in), &dev)?;
        let y_expected = y_base.add(&x.matmul(&w_bd_t.t()?)?)?;

        let max_err: f32 = y_mounted
            .sub(&y_expected)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar()?;
        assert!(
            max_err < 1e-3,
            "BitDelta mounted forward max abs err {max_err} >= 1e-3"
        );

        // Also verify apply_residual_into on 3D batch [2, 2, K]
        let x_3d = x.reshape((2, 2, k_in))?;
        let y_base_3d = y_base.reshape((2, 2, n_out))?;
        let y_3d = m.apply_residual_into(&x_3d, &y_base_3d)?;
        let err_3d: f32 = y_3d
            .sub(&y_expected.reshape((2, 2, n_out))?)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar()?;
        assert!(err_3d < 1e-3, "BitDelta 3D apply_residual_into err {err_3d}");

        // Verify unmount restores exact zero-delta base (0.0 diff)
        CompressedDeltaBundle::unmount_from(&linear)?;
        let y_unmounted = linear.forward(&x)?;
        let unmount_diff: f32 = y_unmounted
            .sub(&y_base)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar()?;
        assert_eq!(unmount_diff, 0.0, "unmount must restore exact base (0.0)");

        Ok(())
    }
}
