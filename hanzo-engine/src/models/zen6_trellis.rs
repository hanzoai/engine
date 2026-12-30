//! End-to-end `omlx_oqh` v2 Hadamard-rotated trellis checkpoint loader and routed MoE
//! expert bank for Zen 6 / Zen 7 checkpoints.

use std::sync::{atomic::AtomicUsize, Arc};

use hanzo_ml::{bail, DType, Device, IndexOp, Result, Shape, Tensor, D};
#[cfg(any(feature = "metal", feature = "cuda"))]
use hanzo_quant::trellis::apply_hadamard_rotation;
#[cfg(feature = "cuda")]
use hanzo_quant::trellis::trellis_moe_decode_mv_cuda;
#[cfg(feature = "metal")]
use hanzo_quant::trellis::trellis_moe_decode_mv_metal;
pub use hanzo_quant::trellis::OqhResolvedModule;
use hanzo_quant::trellis::{
    deterministic_hadamard_signs, trellis_dequantize, trellis_matmul, trellis_quantize,
    TrellisBits, TrellisConfig, TrellisLayer, TrellisQuantizedTensor, TILE_DIM,
};
use hanzo_quant::{
    AfqLayer, IsqType, QuantMethod, QuantMethodConfig, QuantizeOntoGuard, QuantizedConfig,
    QuantizedSerde, ShardedVarBuilder,
};

/// Parse an `omlx_oqh` v2 `QuantizedConfig::OqhTrellis` block from `config.json`.
pub fn parse_oqh_config(config_json: &str) -> Result<Option<QuantizedConfig>> {
    let q = crate::pipeline::QuantizationConfigShim::parse_quant_config(config_json)
        .map_err(hanzo_ml::Error::msg)?;
    Ok(q.filter(QuantizedConfig::is_oqh_trellis))
}

/// Resolve the per-module `oQh v2` recipe (`Some(Trellis)`, `Some(Affine)`, or `None` for BF16).
pub fn resolve_oqh_plan(qcfg: &QuantizedConfig, path: &str) -> Option<OqhResolvedModule> {
    match qcfg {
        QuantizedConfig::OqhTrellis { .. } => qcfg.oqh_at(path),
        QuantizedConfig::Afq { .. } => {
            let (bits, group_size) = qcfg.afq_at(path)?;
            let hadamard_block = qcfg.afq_hadamard_block_at(path).unwrap_or(0);
            Some(OqhResolvedModule::Affine {
                bits,
                group_size,
                hadamard_block,
            })
        }
        _ => None,
    }
}

pub fn resolve_affine_recipe(q: Option<&QuantizedConfig>, pfx: &str) -> Option<(usize, usize)> {
    q.and_then(|c| c.afq_at(pfx))
}
pub fn has_trellis_tensors(vb: &ShardedVarBuilder) -> bool {
    vb.contains_tensor("trellis_tiles") && vb.contains_tensor("row_scales")
}
pub fn has_oqh_quant_tensors(vb: &ShardedVarBuilder) -> bool {
    has_trellis_tensors(vb) || vb.contains_tensor("scales")
}
/// Load `embed_tokens` under BF16, AFQ, or `omlx_oqh` v2 (affine or trellis).
pub fn load_oqh_embed(
    v: usize,
    h: usize,
    q: Option<&QuantizedConfig>,
    vb: ShardedVarBuilder,
) -> Result<Tensor> {
    if let Some(q) = q {
        if resolve_affine_recipe(Some(q), &vb.prefix()).is_some() && vb.contains_tensor("scales") {
            return AfqLayer::afq_embed(v, h, q, vb)?.dequantize_w();
        }
        if q.is_oqh_trellis() && has_trellis_tensors(&vb) {
            return TrellisLayer::trellis_linear_b(h, v, q, false, vb)?.dequantize_w();
        }
    }
    vb.get((v, h), "weight")
}

/// Load a linear projection configured by `omlx_oqh` v2 (`Trellis`, `Affine`, or BF16 unquantized).
pub fn load_oqh_linear(
    k: usize,
    n: usize,
    bias: bool,
    quant: &Option<QuantizedConfig>,
    vb: ShardedVarBuilder,
) -> Result<Arc<dyn QuantMethod>> {
    let Some(q @ QuantizedConfig::OqhTrellis { group_size, .. }) = quant.as_ref() else {
        return hanzo_quant::linear_b(k, n, bias, quant, vb);
    };
    let (has_sc, has_w) = (vb.contains_tensor("scales"), vb.contains_tensor("weight"));
    match resolve_oqh_plan(q, &vb.prefix()) {
        Some(OqhResolvedModule::Affine { .. }) if !has_sc => {
            hanzo_quant::linear_b(k, n, bias, &None, vb)
        }
        Some(OqhResolvedModule::Trellis(_)) if !has_trellis_tensors(&vb) && !has_w && has_sc => {
            Ok(AfqLayer::afq_linear_typed(k, n, 4, *group_size, bias, vb)?)
        }
        _ => TrellisLayer::trellis_linear_b(k, n, q, bias, vb),
    }
}

fn get_t(vb: &ShardedVarBuilder, sh: impl Into<Shape>, name: &str, dt: DType) -> Result<Tensor> {
    vb.get_with_hints_dtype(sh, name, Default::default(), dt)
}
fn signs_1d(
    vb: &ShardedVarBuilder,
    k: usize,
    c: &TrellisConfig,
    dev: &Device,
) -> Result<Option<Tensor>> {
    if c.hadamard_block == 0 {
        return Ok(None);
    }
    let s = if vb.contains_tensor("signs") {
        get_t(vb, (k,), "signs", DType::F32)?
    } else {
        deterministic_hadamard_signs(k, c.hadamard_seed, dev)?
    };
    Ok(Some(s))
}

/// Contiguous GPU-resident stacked trellis bank for homogeneous experts (`bits`, `n_out`,
/// `k_in`, `hadamard_block`, `hadamard_signs`) enabling zero-host-sync Metal MoE dispatch.
#[derive(Debug, Clone)]
struct StackedTrellisBank {
    packed: Tensor,
    row_scales: Tensor,
    codebook: Tensor,
    hadamard_signs: Option<Tensor>,
    bits: TrellisBits,
    hadamard_block: usize,
}

impl StackedTrellisBank {
    fn try_build(
        experts: &[TrellisQuantizedTensor],
        prestacked: Option<(Tensor, Tensor)>,
        known_shared_signs: bool,
    ) -> Result<Option<Self>> {
        let Some(f) = experts.first() else {
            return Ok(None);
        };
        let same_meta = experts[1..].iter().all(|q| {
            q.bits == f.bits
                && q.n_out == f.n_out
                && q.k_in == f.k_in
                && q.hadamard_block == f.hadamard_block
                && q.device().same_device(f.device())
                && q.signs.is_some() == f.signs.is_some()
        });
        if !same_meta {
            return Ok(None);
        }
        if !known_shared_signs {
            if let Some(ref s0) = f.signs {
                let to_v = |t: &Tensor| {
                    t.to_device(&Device::Cpu)?
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()
                };
                let r0 = to_v(s0)?;
                for q in &experts[1..] {
                    if to_v(q.signs.as_ref().unwrap())? != r0 {
                        return Ok(None);
                    }
                }
            }
        }
        let e_cnt = experts.len();
        let e_bytes = f.tiles_n() * f.tiles_k() * f.bits.tile_bytes();
        let (packed, row_scales) = match prestacked {
            Some((t, s)) => (
                t.reshape((e_cnt, e_bytes))?.contiguous()?,
                s.to_dtype(DType::F32)?
                    .reshape((e_cnt, f.n_out))?
                    .contiguous()?,
            ),
            None => {
                let st = |g: fn(&TrellisQuantizedTensor) -> Tensor| {
                    Tensor::stack(&experts.iter().map(g).collect::<Vec<_>>(), 0)
                };
                (
                    st(|q| q.tiles.clone())?
                        .reshape((e_cnt, e_bytes))?
                        .contiguous()?,
                    st(|q| q.row_scales.clone())?.contiguous()?,
                )
            }
        };
        let hadamard_signs = f
            .signs
            .as_ref()
            .map(|s| s.to_dtype(DType::F32)?.contiguous())
            .transpose()?;
        Ok(Some(Self {
            packed,
            row_scales,
            codebook: f.codebook.contiguous()?,
            hadamard_signs,
            bits: f.bits,
            hadamard_block: f.hadamard_block,
        }))
    }
}

/// Stacked `[E, N, K]` routed MoE expert projection backed by per-expert Hadamard-rotated
/// `TrellisQuantizedTensor`s. Implements [`QuantMethod`] (`gather_forward_raw`) for `FusedMoe`.
#[derive(Debug, Clone)]
pub struct TrellisExpertProj {
    experts: Vec<TrellisQuantizedTensor>,
    stacked: Option<StackedTrellisBank>,
    n_out: usize,
    k_in: usize,
    dtype: DType,
}

impl TrellisExpertProj {
    pub fn from_dense_stacked(weight: &Tensor, cfg: TrellisConfig) -> Result<Self> {
        let (e_cnt, n_out, k_in) = weight.dims3()?;
        let experts = (0..e_cnt)
            .map(|e| trellis_quantize(&weight.i(e)?.contiguous()?, &cfg))
            .collect::<Result<Vec<_>>>()?;
        let stacked = StackedTrellisBank::try_build(&experts, None, true)?;
        Ok(Self {
            experts,
            stacked,
            n_out,
            k_in,
            dtype: weight.dtype(),
        })
    }

    /// Load stacked 3D (`switch_mlp.*`) or per-expert (`experts.{i}.*`) trellis weights.
    pub fn load(
        vb: &ShardedVarBuilder,
        per_expert: Option<&str>,
        (e_cnt, k, n): (usize, usize, usize),
        c: TrellisConfig,
        dtype: DType,
    ) -> Result<Self> {
        let (tn, tk, tb) = (
            n.div_ceil(TILE_DIM),
            k.div_ceil(TILE_DIM),
            c.bits.tile_bytes(),
        );
        let stacked_raw = per_expert
            .is_none()
            .then(|| -> Result<_> {
                let t = get_t(vb, (e_cnt, tn, tk, tb), "trellis_tiles", DType::U8)?;
                let s = get_t(vb, (e_cnt, n), "row_scales", DType::F32)?;
                let s2d = (c.hadamard_block > 0 && vb.contains_tensor("signs"))
                    .then(|| get_t(vb, (e_cnt, k), "signs", DType::F32).ok())
                    .flatten();
                let s1d = if s2d.is_none() {
                    signs_1d(vb, k, &c, t.device())?
                } else {
                    None
                };
                Ok((t, s, s2d, s1d))
            })
            .transpose()?;
        let experts = (0..e_cnt)
            .map(|e| {
                let (t, s, sg) = if let Some(proj) = per_expert {
                    let p = vb.pp(e).pp(proj);
                    let t = get_t(&p, (tn, tk, tb), "trellis_tiles", DType::U8)?;
                    let s = get_t(&p, (n,), "row_scales", DType::F32)?;
                    let sg = signs_1d(&p, k, &c, t.device())?;
                    (t, s, sg)
                } else {
                    let (tiles, scales, s2d, s1d) = stacked_raw.as_ref().unwrap();
                    let sg = s2d
                        .as_ref()
                        .map(|s| s.i(e)?.contiguous())
                        .transpose()?
                        .or_else(|| s1d.clone());
                    (tiles.i(e)?.contiguous()?, scales.i(e)?.contiguous()?, sg)
                };
                TrellisQuantizedTensor::from_parts(t, s, sg, n, k, c.bits, c.hadamard_block)
            })
            .collect::<Result<Vec<_>>>()?;
        let (prestacked, known_shared) = match stacked_raw {
            Some((t, s, s2d, _)) => (Some((t, s)), s2d.is_none()),
            None => (None, false),
        };
        let stacked = StackedTrellisBank::try_build(&experts, prestacked, known_shared)?;
        Ok(Self {
            experts,
            stacked,
            n_out: n,
            k_in: k,
            dtype,
        })
    }

    pub fn experts(&self) -> &[TrellisQuantizedTensor] {
        &self.experts
    }
    pub fn has_stacked_bank(&self) -> bool {
        self.stacked.is_some()
    }
    pub fn effective_bpw(&self) -> f64 {
        let s: f64 = self.experts.iter().map(|e| e.effective_bpw()).sum();
        s / self.experts.len().max(1) as f64
    }
    pub fn dequantize_stacked(&self, dt: DType) -> Result<Tensor> {
        let mats = self
            .experts
            .iter()
            .map(|q| trellis_dequantize(q, dt))
            .collect::<Result<Vec<_>>>()?;
        Tensor::stack(&mats, 0)?.contiguous()
    }

    /// Routed forward for `a` (`[T, 1, K]` or `[T, topk, K]`) and `indices` (`[T, topk]`).
    pub fn routed_forward(&self, a: &Tensor, indices: &Tensor) -> Result<Tensor> {
        let ((t_len, slots_a, k_in), (idx_t, topk)) = (a.dims3()?, indices.dims2()?);
        if k_in != self.k_in || idx_t != t_len || (slots_a != 1 && slots_a != topk) {
            bail!(
                "TrellisExpertProj shape mismatch: {:?} vs {:?}",
                a.dims(),
                indices.dims()
            );
        }
        let (dev, total) = (a.device(), t_len * topk);
        if total == 0 {
            return Tensor::zeros((t_len, topk, self.n_out), a.dtype(), dev);
        }
        #[cfg(any(feature = "metal", feature = "cuda"))]
        if ((cfg!(feature = "metal") && dev.is_metal())
            || (cfg!(feature = "cuda") && dev.is_cuda()))
            && matches!(a.dtype(), DType::F32 | DType::F16 | DType::BF16)
        {
            if let Some(ref b) = self
                .stacked
                .as_ref()
                .filter(|b| b.packed.device().same_device(dev))
            {
                let per_slot = slots_a != 1;
                let a2 = a
                    .reshape((if per_slot { total } else { t_len }, k_in))?
                    .contiguous()?;
                let xr = match b.hadamard_signs {
                    Some(ref s) => apply_hadamard_rotation(&a2, s, b.hadamard_block, false)?,
                    None => a2,
                };
                let id_f = indices.flatten_all()?;
                let id_u = if id_f.dtype() == DType::U32 && id_f.is_contiguous() {
                    id_f
                } else {
                    id_f.to_dtype(DType::U32)?.contiguous()?
                };
                let y = match dev {
                    #[cfg(feature = "metal")]
                    Device::Metal(_) => trellis_moe_decode_mv_metal(
                        &xr,
                        &b.packed,
                        &b.row_scales,
                        &b.codebook,
                        &id_u,
                        t_len,
                        topk,
                        self.n_out,
                        self.k_in,
                        b.bits,
                        per_slot,
                    )?,
                    #[cfg(feature = "cuda")]
                    Device::Cuda(_) => trellis_moe_decode_mv_cuda(
                        &xr,
                        &b.packed,
                        &b.row_scales,
                        &b.codebook,
                        &id_u,
                        t_len,
                        topk,
                        self.n_out,
                        self.k_in,
                        b.bits,
                        per_slot,
                    )?,
                    _ => unreachable!(),
                };
                return y.reshape((t_len, topk, self.n_out));
            }
        }
        self.routed_forward_per_expert(a, indices, (t_len, slots_a, k_in, topk))
    }

    fn routed_forward_per_expert(
        &self,
        a: &Tensor,
        indices: &Tensor,
        (t_len, slots_a, k_in, topk): (usize, usize, usize, usize),
    ) -> Result<Tensor> {
        let (dev, total) = (a.device(), t_len * topk);
        let iv = indices
            .to_dtype(DType::U32)?
            .flatten_all()?
            .to_vec1::<u32>()?;
        let mut buckets = vec![Vec::new(); self.experts.len()];
        for (slot, e) in iv.into_iter().enumerate() {
            let ei = e as usize;
            if ei >= self.experts.len() {
                bail!("expert id {ei} >= {}", self.experts.len());
            }
            buckets[ei].push(slot);
        }
        let a_flat = a
            .reshape((if slots_a == 1 { t_len } else { total }, k_in))?
            .contiguous()?;
        let (mut chunks, mut perm) = (Vec::new(), Vec::with_capacity(total));
        for (e, slots) in buckets.iter().enumerate().filter(|(_, s)| !s.is_empty()) {
            let src: Vec<u32> = slots
                .iter()
                .map(|&s| (if slots_a == 1 { s / topk } else { s }) as u32)
                .collect();
            let x_e = a_flat.index_select(&Tensor::from_vec(src, (slots.len(),), dev)?, 0)?;
            chunks.push(trellis_matmul(&x_e.contiguous()?, &self.experts[e])?);
            perm.extend_from_slice(slots);
        }
        let mut inv = vec![0u32; total];
        for (pos, &orig) in perm.iter().enumerate() {
            inv[orig] = pos as u32;
        }
        Tensor::cat(&chunks, 0)?
            .index_select(&Tensor::from_vec(inv, (total,), dev)?, 0)?
            .reshape((t_len, topk, self.n_out))
    }
}

impl QuantizedSerde for TrellisExpertProj {
    fn name(&self) -> &'static str {
        "omlx_oqh_trellis_experts"
    }
}

impl QuantMethod for TrellisExpertProj {
    fn new(_: QuantMethodConfig) -> Result<Self> {
        bail!("construct via TrellisExpertBank")
    }
    fn dequantize_w(&self) -> Result<Tensor> {
        self.dequantize_stacked(self.dtype)
    }
    fn forward_raw(&self, _: &Tensor) -> Result<Tensor> {
        bail!("use gather_forward")
    }
    fn gather_forward_raw(&self, a: &Tensor, idx: &Tensor) -> Result<Tensor> {
        self.routed_forward(a, idx)
    }
    fn quantized_act_type(&self) -> Option<DType> {
        None
    }
    fn dtype_and_device(&self) -> (DType, Device) {
        let dev = self
            .experts
            .first()
            .map_or(Device::Cpu, |e| e.device().clone());
        (self.dtype, dev)
    }
    fn add_delta_w(&self, _: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        bail!("unsupported")
    }
    fn apply_isq(
        self: Arc<Self>,
        _: Option<IsqType>,
        _: Device,
        _: &AtomicUsize,
        _: Option<Vec<f32>>,
        _: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        Ok(self)
    }
}

/// Routed MoE expert bank (`gate_proj`, `up_proj`, `down_proj`) in `omlx_oqh` v2 trellis format.
#[derive(Debug, Clone)]
pub struct TrellisExpertBank {
    pub gate_proj: Arc<TrellisExpertProj>,
    pub up_proj: Arc<TrellisExpertProj>,
    pub down_proj: Arc<TrellisExpertProj>,
}

impl TrellisExpertBank {
    pub fn from_dense_weights(w: [&Tensor; 3], cfg: [TrellisConfig; 3]) -> Result<Self> {
        let ([g, u, d], [gc, uc, dc]) = (w, cfg);
        Ok(Self {
            gate_proj: Arc::new(TrellisExpertProj::from_dense_stacked(g, gc)?),
            up_proj: Arc::new(TrellisExpertProj::from_dense_stacked(u, uc)?),
            down_proj: Arc::new(TrellisExpertProj::from_dense_stacked(d, dc)?),
        })
    }

    /// Try to load stacked (`switch_mlp.*`) or per-expert (`experts.{i}.*`) trellis banks.
    pub fn try_load(
        mlp_vb: &ShardedVarBuilder,
        e: usize,
        h: usize,
        ff: usize,
        quant: &QuantizedConfig,
        dt: DType,
    ) -> Result<Option<Self>> {
        if !quant.is_oqh_trellis() {
            return Ok(None);
        }
        let (sw, exp_vb) = (mlp_vb.pp("switch_mlp"), mlp_vb.pp("experts"));
        let exp0 = exp_vb.pp(0);
        let all_t = |v: &ShardedVarBuilder| {
            ["gate_proj", "up_proj", "down_proj"]
                .iter()
                .all(|n| has_trellis_tensors(&v.pp(n)))
        };
        let (base, per_exp) = if all_t(&sw) {
            (&sw, false)
        } else if all_t(&exp0) {
            (&exp_vb, true)
        } else {
            return Ok(None);
        };
        let load = |n: &str, k: usize, o: usize| -> Result<Arc<TrellisExpertProj>> {
            let pfx = if per_exp { exp0.pp(n) } else { base.pp(n) };
            let Some(OqhResolvedModule::Trellis(c)) = resolve_oqh_plan(quant, &pfx.prefix()) else {
                bail!("expected trellis recipe for `{}`", pfx.prefix());
            };
            let target = if per_exp { base } else { &pfx };
            let tag = per_exp.then_some(n);
            Ok(Arc::new(TrellisExpertProj::load(
                target,
                tag,
                (e, k, o),
                c,
                dt,
            )?))
        };
        Ok(Some(Self {
            gate_proj: load("gate_proj", h, ff)?,
            up_proj: load("up_proj", h, ff)?,
            down_proj: load("down_proj", ff, h)?,
        }))
    }

    pub fn into_quant_banks(self) -> [Arc<dyn QuantMethod>; 3] {
        [self.gate_proj, self.up_proj, self.down_proj]
    }
    pub fn effective_bpw(&self) -> f64 {
        let g = self.gate_proj.effective_bpw();
        let u = self.up_proj.effective_bpw();
        (g + u + self.down_proj.effective_bpw()) / 3.0
    }

    /// Routed SwiGLU MoE forward (`xs: [T, H]`, `topk_ids/topk_weights: [T, K]`).
    pub fn forward(&self, xs: &Tensor, ids: &Tensor, wts: &Tensor) -> Result<Tensor> {
        let (dt, (t, h)) = (xs.dtype(), xs.dims2()?);
        let xs_e = xs.reshape((t, 1, h))?;
        let g = self.gate_proj.routed_forward(&xs_e, ids)?;
        let u = self.up_proj.routed_forward(&xs_e, ids)?;
        let act = (hanzo_nn::ops::silu(&g.to_dtype(DType::F32)?)? * u.to_dtype(DType::F32)?)?;
        let routed = self.down_proj.routed_forward(&act.to_dtype(dt)?, ids)?;
        let w = wts.to_dtype(DType::F32)?.unsqueeze(D::Minus1)?;
        let out = routed.to_dtype(DType::F32)?.broadcast_mul(&w)?.sum(1)?;
        out.to_dtype(dt)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::pipeline::QuantizationConfigShim;
    use hanzo_quant::{trellis::TrellisBits, ShardedSafeTensors};

    fn mk(n: usize, sh: impl Into<Shape>, mut s: u64, sc: f32) -> Result<Tensor> {
        s ^= 0x517c_c1b7_2722_0a95;
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            v.push((((s >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0) * 1.732 * sc);
        }
        Tensor::from_vec(v, sh, &Device::Cpu)
    }
    fn f32v(t: &Tensor) -> Result<Vec<f32>> {
        let c = t.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
        c.flatten_all()?.to_vec1::<f32>()
    }
    fn diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0, f32::max)
    }
    fn cos(a: &[f32], b: &[f32]) -> f64 {
        let (mut d, mut na, mut nb) = (0.0, 0.0, 0.0);
        for (&x, &y) in a.iter().zip(b) {
            d += x as f64 * y as f64;
            na += (x * x) as f64;
            nb += (y * y) as f64;
        }
        d / (na.sqrt() * nb.sqrt()).max(1e-15)
    }
    fn dense_ref(xs: &Tensor, w: [&Tensor; 3], ids: &Tensor, wts: &Tensor) -> Result<Vec<f32>> {
        let ((t_len, h), (_, topk)) = (xs.dims2()?, ids.dims2()?);
        let iv = ids.to_dtype(DType::U32)?.to_vec2::<u32>()?;
        let wv = wts.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        let mut rows = Vec::with_capacity(t_len);
        for t in 0..t_len {
            let xt = xs.narrow(0, t, 1)?;
            let mut acc = Tensor::zeros((1, h), DType::F32, xs.device())?;
            for k in 0..topk {
                let e = iv[t][k] as usize;
                let g = hanzo_nn::ops::silu(&xt.matmul(&w[0].i(e)?.t()?)?)?;
                let act = (g * xt.matmul(&w[1].i(e)?.t()?)?)?;
                acc = (acc + (act.matmul(&w[2].i(e)?.t()?)? * f64::from(wv[t][k]))?)?;
            }
            rows.push(acc);
        }
        f32v(&Tensor::cat(&rows, 0)?)
    }
    fn moe_w(e: usize, h: usize, ff: usize, s: u64) -> Result<[Tensor; 3]> {
        let (sh, sf) = (1.0 / (h as f32).sqrt(), 1.0 / (ff as f32).sqrt());
        Ok([
            mk(e * ff * h, (e, ff, h), s, sh)?,
            mk(e * ff * h, (e, ff, h), s + 1, sh)?,
            mk(e * h * ff, (e, h, ff), s + 2, sf)?,
        ])
    }
    fn put_qt(map: &mut HashMap<String, Tensor>, p: &str, qt: &TrellisQuantizedTensor) {
        map.insert(format!("{p}.trellis_tiles"), qt.tiles.clone());
        map.insert(format!("{p}.row_scales"), qt.row_scales.clone());
        map.insert(format!("{p}.signs"), qt.signs.clone().unwrap());
    }

    #[test]
    fn test_omlx_oqh_v2_config_mixed_precision_resolution() -> Result<()> {
        let cfg = r#"{"architectures":["Zen7ForCausalLM"],"quantization":{
            "omlx_oqh":2,"bits":3.5,"group_size":64,"hadamard_block":64,"hadamard_seed":17,
            "model.layers.0.mlp.switch_mlp.down_proj":{"bits":3,"mode":"trellis","hadamard_block":128},
            "model.layers.0.mlp.switch_mlp.gate_proj":{"bits":3.5,"mode":"trellis"},
            "model.layers.0.mlp.switch_mlp.up_proj":{"bits":4,"mode":"trellis"},
            "model.layers.0.self_attn.q_proj":{"bits":6,"mode":"trellis"},
            "model.embed_tokens":{"bits":4,"group_size":64,"mode":"affine"},
            "model.layers.1.ple.ple_embedding.ngram_embedding.*":{"bits":4,"group_size":64,"mode":"affine"},
            "lm_head":{"bits":6,"group_size":64,"mode":"affine"},
            "model.layers.0.mlp.gate":{"bits":8,"group_size":64},
            "model.layers.0.attn_hyper_connection.input_mix_weight_down":false,
            "model.norm":{"mode":"bf16"}}}"#;
        let q = parse_oqh_config(cfg)?.expect("omlx_oqh: 2 must parse");
        assert!(q.is_oqh_trellis() && q.name() == "omlx_oqh");
        let pf = QuantizationConfigShim::get_quant_config_pack_factor(cfg, DType::BF16)
            .map_err(hanzo_ml::Error::msg)?;
        assert_eq!(pf, 4);
        let sw = |s| format!("model.layers.0.mlp.switch_mlp.{s}");
        let tc = |b, k| {
            Some(OqhResolvedModule::Trellis(
                TrellisConfig::new(b).with_hadamard(k, 17),
            ))
        };
        let af = |bits| {
            Some(OqhResolvedModule::Affine {
                bits,
                group_size: 64,
                hadamard_block: 0,
            })
        };
        let ple = "model.layers.1.ple.ple_embedding.ngram_embedding.0";
        let q_path = "model.layers.0.self_attn.q_proj";
        let hc_path = "model.layers.0.attn_hyper_connection.input_mix_weight_down";
        for (p, exp) in [
            (sw("down_proj"), tc(TrellisBits::B3, 128)),
            (sw("gate_proj"), tc(TrellisBits::B3_5, 64)),
            (sw("up_proj"), tc(TrellisBits::B4, 64)),
            (q_path.into(), tc(TrellisBits::B6, 64)),
            ("model.embed_tokens".into(), af(4)),
            (ple.into(), af(4)),
            ("lm_head".into(), af(6)),
            ("model.layers.0.mlp.gate".into(), af(8)),
            (hc_path.into(), None),
            ("model.norm".into(), None),
        ] {
            assert_eq!(resolve_oqh_plan(&q, &p), exp);
        }
        assert_eq!(resolve_affine_recipe(Some(&q), ple), Some((4, 64)));
        assert_eq!(resolve_affine_recipe(Some(&q), "model.norm"), None);
        Ok(())
    }

    #[test]
    fn test_trellis_expert_bank_routed_moe_parity_cpu_and_metal() -> Result<()> {
        let (e, h, ff) = (4, 128, 64);
        let [gw, uw, dw] = moe_w(e, h, ff, 101)?;
        let cfgs = [
            TrellisConfig::new(TrellisBits::B3_5).with_hadamard(64, 11),
            TrellisConfig::new(TrellisBits::B4).with_hadamard(64, 22),
            TrellisConfig::new(TrellisBits::B3).with_hadamard(64, 33),
        ];
        let bank = TrellisExpertBank::from_dense_weights([&gw, &uw, &dw], cfgs.clone())?;
        let dg = bank.gate_proj.dequantize_stacked(DType::F32)?;
        let du = bank.up_proj.dequantize_stacked(DType::F32)?;
        let dd = bank.down_proj.dequantize_stacked(DType::F32)?;
        assert!((3.0..4.5).contains(&bank.effective_bpw()));
        #[cfg(feature = "metal")]
        let mbank = match Device::new_metal(0) {
            Ok(d) => {
                let (gm, um, dm) = (gw.to_device(&d)?, uw.to_device(&d)?, dw.to_device(&d)?);
                Some((
                    d,
                    TrellisExpertBank::from_dense_weights([&gm, &um, &dm], cfgs)?,
                ))
            }
            Err(_) => None,
        };
        let r1: (&[u32], &[f32]) = (&[2, 0], &[0.65, 0.35]);
        let r4: (&[u32], &[f32]) = (
            &[0, 3, 1, 2, 3, 0, 2, 1],
            &[0.6, 0.4, 0.7, 0.3, 0.55, 0.45, 0.8, 0.2],
        );
        for (m, (iv, wv)) in [(1, r1), (4, r4)] {
            let x = mk(m * h, (m, h), 400 + m as u64, 1.0)?;
            let ids = Tensor::from_slice(iv, (m, 2), &Device::Cpu)?;
            let wts = Tensor::from_slice(wv, (m, 2), &Device::Cpu)?;
            let yd = dense_ref(&x, [&dg, &du, &dd], &ids, &wts)?;
            let yo = dense_ref(&x, [&gw, &uw, &dw], &ids, &wts)?;
            assert!(cos(&f32v(&bank.forward(&x, &ids, &wts)?)?, &yo) > 0.94);
            for (dt, ct, _mt) in [
                (DType::F32, 1e-4, 1e-3),
                (DType::F16, 1e-2, 1e-2),
                (DType::BF16, 2e-2, 1e-2),
            ] {
                let xc = x.to_dtype(dt)?;
                let y = bank.forward(&xc, &ids, &wts)?;
                assert_eq!(y.dtype(), dt);
                let yv = f32v(&y)?;
                assert!(diff(&yv, &yd) < ct);
                #[cfg(feature = "metal")]
                if let Some((ref d, ref mb)) = mbank {
                    let (xm, im, wm) = (xc.to_device(d)?, ids.to_device(d)?, wts.to_device(d)?);
                    assert!(diff(&yv, &f32v(&mb.forward(&xm, &im, &wm)?)?) < mt);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_safetensors_end_to_end_load_and_trellis_forward_roundtrip() -> Result<()> {
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        let st = dir.path().join("model.safetensors");
        let (e, h, ff) = (4, 128, 64);
        let [gw, uw, dw] = moe_w(e, h, ff, 601)?;
        let (gc, dc) = (
            TrellisConfig::new(TrellisBits::B3_5).with_hadamard(64, 7),
            TrellisConfig::new(TrellisBits::B3).with_hadamard(64, 7),
        );
        let lin_ref = TrellisLayer::from_weight(
            &mk(ff * h, (ff, h), 501, 0.1)?,
            None,
            TrellisConfig::new(TrellisBits::B4).with_hadamard(64, 7),
        )?;
        let bref = TrellisExpertBank::from_dense_weights([&gw, &uw, &dw], [gc.clone(), gc, dc])?;
        let mut map = HashMap::new();
        let qp = "model.layers.0.self_attn.q_proj";
        put_qt(&mut map, qp, lin_ref.quantized_tensor());
        map.insert(
            "model.layers.0.mlp.gate.weight".into(),
            mk(ff * h, (ff, h), 502, 0.1)?,
        );
        for (n, p) in [
            ("gate_proj", &bref.gate_proj),
            ("up_proj", &bref.up_proj),
            ("down_proj", &bref.down_proj),
        ] {
            let (ex, sw) = (p.experts(), format!("model.layers.0.mlp.switch_mlp.{n}"));
            let sv = |f: fn(&TrellisQuantizedTensor) -> Tensor| {
                Tensor::stack(&ex.iter().map(f).collect::<Vec<_>>(), 0)
            };
            map.insert(format!("{sw}.trellis_tiles"), sv(|q| q.tiles.clone())?);
            map.insert(format!("{sw}.row_scales"), sv(|q| q.row_scales.clone())?);
            map.insert(format!("{sw}.signs"), sv(|q| q.signs.clone().unwrap())?);
            for (ei, q) in ex.iter().enumerate() {
                put_qt(&mut map, &format!("model.layers.1.mlp.experts.{ei}.{n}"), q);
            }
        }
        hanzo_ml::safetensors::save(&map, &st)?;
        let cfg = r#"{"quantization":{"omlx_oqh":2,"bits":3.5,"group_size":64,"hadamard_block":64,"hadamard_seed":7,
            "model.layers.0.self_attn.q_proj":{"bits":4,"mode":"trellis"},
            "model.layers.0.mlp.switch_mlp.down_proj":{"bits":3,"mode":"trellis"},
            "model.layers.1.mlp.experts.0.down_proj":{"bits":3,"mode":"trellis"},
            "model.layers.0.mlp.gate":false}}"#;
        let q = parse_oqh_config(cfg)?.unwrap();
        let vb = unsafe {
            ShardedSafeTensors::sharded(&[st], DType::F32, &Device::Cpu, None, Arc::new(|_| true))?
        };
        let load_l = |p| load_oqh_linear(h, ff, false, &Some(q.clone()), vb.pp(p));
        let (lq, lg) = (load_l(qp)?, load_l("model.layers.0.mlp.gate")?);
        let x = mk(2 * h, (2, h), 777, 1.0)?;
        assert!(lq.name() == "omlx_oqh_trellis" && lg.name() != "omlx_oqh_trellis");
        assert!(diff(&f32v(&lin_ref.forward(&x)?)?, &f32v(&lq.forward(&x)?)?) < 1e-6);
        let b0 =
            TrellisExpertBank::try_load(&vb.pp("model.layers.0.mlp"), e, h, ff, &q, DType::F32)?
                .unwrap();
        let b1 =
            TrellisExpertBank::try_load(&vb.pp("model.layers.1.mlp"), e, h, ff, &q, DType::F32)?
                .unwrap();
        let ids = Tensor::from_slice(&[0u32, 2, 3, 1], (2, 2), &Device::Cpu)?;
        let wts = Tensor::from_slice(&[0.6f32, 0.4, 0.7, 0.3], (2, 2), &Device::Cpu)?;
        let yr = f32v(&bref.forward(&x, &ids, &wts)?)?;
        assert!(diff(&yr, &f32v(&b0.forward(&x, &ids, &wts)?)?) < 1e-6);
        assert!(diff(&yr, &f32v(&b1.forward(&x, &ids, &wts)?)?) < 1e-6);
        let [gb, _, _] = b0.into_quant_banks();
        let (x3, g0) = (
            x.unsqueeze(1)?,
            bref.gate_proj.routed_forward(&x.unsqueeze(1)?, &ids)?,
        );
        assert!(diff(&f32v(&gb.gather_forward(&x3, &ids)?)?, &f32v(&g0)?) < 1e-6);
        assert!(b1.gate_proj.has_stacked_bank());
        Ok(())
    }

    #[cfg(feature = "metal")]
    #[test]
    fn test_metal_trellis_expert_proj_stacked_parity_and_speedup() -> Result<()> {
        use std::time::Instant;
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let chk = |p: &TrellisExpertProj, x: &Tensor, id: &Tensor, dims| -> Result<f32> {
            let a = f32v(&p.gather_forward_raw(x, id)?)?;
            let b = f32v(&p.routed_forward_per_expert(x, id, dims)?)?;
            Ok(diff(&a, &b))
        };
        let (ep, tk, np, kp) = (16, 4, 128, 128);
        let wp = mk(ep * np * kp, (ep, np, kp), 901, 1.0 / (kp as f32).sqrt())?.to_device(&dev)?;
        let plans = [
            TrellisBits::B3,
            TrellisBits::B3_5,
            TrellisBits::B4,
            TrellisBits::B6,
        ];
        for bits in plans {
            let cfg = TrellisConfig::new(bits).with_hadamard(64, 42);
            let p = TrellisExpertProj::from_dense_stacked(&wp, cfg)?;
            assert!(p.has_stacked_bank());
            for t in [1usize, 4] {
                let iv: Vec<u32> = (0..t * tk).map(|s| ((s * 3 + 1) % ep) as u32).collect();
                let ids = Tensor::from_slice(&iv, (t, tk), &dev)?;
                for sa in [1, tk] {
                    let xf = mk(t * sa * kp, (t, sa, kp), 950 + t as u64, 1.0)?.to_device(&dev)?;
                    for (dt, tol) in [(DType::F32, 1e-4), (DType::F16, 1e-2), (DType::BF16, 1e-2)] {
                        let d = chk(&p, &xf.to_dtype(dt)?, &ids, (t, sa, kp, tk))?;
                        assert!(d < tol, "bits={bits:?} T={t} sa={sa} dt={dt:?} diff={d}");
                    }
                }
            }
        }
        let (ec, topk, n, k) = (64, 8, 1024, 1024);
        let w = mk(ec * n * k, (ec, n, k), 7001, 1.0 / (k as f32).sqrt())?.to_device(&dev)?;
        let proj = TrellisExpertProj::from_dense_stacked(
            &w,
            TrellisConfig::new(TrellisBits::B3_5).with_hadamard(128, 7),
        )?;
        let xg = mk(k, (1, 1, k), 7002, 1.0)?
            .to_dtype(DType::F16)?
            .to_device(&dev)?;
        let xd = mk(topk * k, (1, topk, k), 7003, 1.0)?
            .to_dtype(DType::F16)?
            .to_device(&dev)?;
        let ids = Tensor::from_slice(&[2u32, 9, 17, 23, 31, 42, 51, 60], (1, topk), &dev)?;
        let (dg, dd) = (
            chk(&proj, &xg, &ids, (1, 1, k, topk))?,
            chk(&proj, &xd, &ids, (1, topk, k, topk))?,
        );
        assert!(dg < 1e-2 && dd < 1e-2, "bench diff gate={dg} down={dd}");
        dev.synchronize()?;
        let bench = |f: &dyn Fn() -> Result<Tensor>| -> Result<f64> {
            let t0 = Instant::now();
            for _ in 0..30 {
                let _ = f()?;
            }
            dev.synchronize()?;
            Ok(t0.elapsed().as_secs_f64() * 1e3 / 30.0)
        };
        let (gf, go) = (
            bench(&|| proj.gather_forward_raw(&xg, &ids))?,
            bench(&|| proj.routed_forward_per_expert(&xg, &ids, (1, 1, k, topk)))?,
        );
        let (df, do_) = (
            bench(&|| proj.gather_forward_raw(&xd, &ids))?,
            bench(&|| proj.routed_forward_per_expert(&xd, &ids, (1, topk, k, topk)))?,
        );
        eprintln!(
            "[metal trellis moe bench E={ec} topk={topk} N={n} K={k} T=1 B3_5 F16] gate/up: stacked={gf:.3}ms vs old={go:.3}ms ({:.2}x, diff={dg:.2e}) | down: stacked={df:.3}ms vs old={do_:.3}ms ({:.2}x, diff={dd:.2e})",
            go / gf.max(1e-6), do_ / df.max(1e-6),
        );
        Ok(())
    }
}
