//! LoRA over Zen 7's serving projections: a `QuantMethod` wrapper with a frozen quantized base.
//! Dense: A [r,in], B [out,r]. Switch (routed experts): A [E,r,in], B [E,out,r]. delta = scale * (x A^T) B^T.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::ops::RangeInclusive;
use std::path::Path;
use std::str::FromStr;
use std::sync::{Arc, Mutex};

use hanzo_ml::{CpuStorage, CustomOp1, DType, Device, Layout, Result, Shape, Tensor, Var};
use hanzo_quant::projection::{self, SharedHook};
use hanzo_quant::{
    IsqType, QuantMethod, QuantMethodConfig, QuantizeOntoGuard, QuantizedSerde, UnquantLinear,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::json;

pub const ADAPTER_FILE: &str = "adapters.safetensors";
pub const CONFIG_FILE: &str = "adapter_config.json";

/// Straight-Through Estimator (STE) mode for routed MoE experts (`mlp.switch_mlp.*`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoutedSteMode {
    /// Standard continuous routed LoRA (`y_base + scale * x A^T B^T`).
    #[default]
    None,
    /// Exact `PTQ1_0` blockwise ternary `{-1, 0, +1} * d` using the provably globally optimal
    /// 1-D L2 solver (`S_k^2 / k`), default group size `128`.
    Ternary,
    /// Lossless Apple MLX AFQ-2 ternary (`bias = -d, scale = +d, q in {0, 1, 2}`, strictly zero
    /// `q == 3` codes) using the provably globally optimal 1-D L2 solver (`S_k^2 / k`),
    /// default group size `64`.
    Afq2,
}

impl RoutedSteMode {
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" | "off" => Ok(Self::None),
            "ternary" | "ptq1" | "ptq1_0" | "ternary_ptq1" | "ternary-ptq1" => Ok(Self::Ternary),
            "afq2" | "mlx2" | "mlx-2bit" | "ternary_afq2" | "ternary-afq2" => Ok(Self::Afq2),
            other => anyhow::bail!(
                "invalid --routed-ste '{other}' (expected one of: none, ternary, afq2)"
            ),
        }
    }

    pub fn default_group_size(self) -> usize {
        match self {
            Self::None => 0,
            Self::Ternary => 128,
            Self::Afq2 => 64,
        }
    }

    pub fn is_enabled(self) -> bool {
        !matches!(self, Self::None)
    }
}

impl FromStr for RoutedSteMode {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl fmt::Display for RoutedSteMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => write!(f, "none"),
            Self::Ternary => write!(f, "ternary"),
            Self::Afq2 => write!(f, "afq2"),
        }
    }
}

/// Provably globally optimal 1-D L2 ternary quantization solver for a single group of weights.
///
/// Minimizes `sum_i (w_i - d * q_i)^2` over ALL `q in {-1, 0, +1}^n` and `d >= 0`:
/// sorting magnitudes `a_1 >= a_2 >= ... >= a_n` with prefix sums `S_k = sum_{j=1}^k a_j`,
/// the exact global optimum is `k* = argmax_{k=1..=n} (S_k^2 / k)` with scale `d* = S_{k*} / k*`,
/// assigning `q_i = sign(w_i)` to the top `k*` entries and `0` to the rest.
pub fn solve_optimal_ternary_group(group: &[f32], trits_out: &mut [i8]) -> f32 {
    let n = group.len();
    debug_assert_eq!(n, trits_out.len());
    trits_out.fill(0i8);
    if n == 0 {
        return 0.0;
    }

    let solve_sorted = |pairs: &mut [(f32, usize)], trits: &mut [i8]| -> f32 {
        pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        if pairs[0].0 <= 0.0 {
            return 0.0;
        }
        let mut sum_abs = 0.0f64;
        let mut best_obj = -1.0f64;
        let mut best_k = 0usize;
        let mut best_sum = 0.0f64;
        for (idx, &(a, _)) in pairs.iter().enumerate() {
            if a <= 0.0 {
                break;
            }
            sum_abs += a as f64;
            let k = idx + 1;
            let obj = (sum_abs * sum_abs) / (k as f64);
            if obj > best_obj {
                best_obj = obj;
                best_k = k;
                best_sum = sum_abs;
            }
        }
        if best_k == 0 {
            return 0.0;
        }
        let d_opt = (best_sum / (best_k as f64)) as f32;
        for &(_, orig_idx) in &pairs[..best_k] {
            trits[orig_idx] = if group[orig_idx] >= 0.0 { 1i8 } else { -1i8 };
        }
        d_opt
    };

    if n <= 256 {
        let mut stack_buf = [(0.0f32, 0usize); 256];
        let slice = &mut stack_buf[..n];
        for (i, &v) in group.iter().enumerate() {
            let a = if v.is_finite() { v.abs() } else { 0.0 };
            slice[i] = (a, i);
        }
        solve_sorted(slice, trits_out)
    } else {
        let mut heap_buf: Vec<(f32, usize)> = group
            .iter()
            .enumerate()
            .map(|(i, &v)| (if v.is_finite() { v.abs() } else { 0.0 }, i))
            .collect();
        solve_sorted(&mut heap_buf, trits_out)
    }
}

/// Quantize a 2D weight tensor `[out_dim, in_dim]` into exact discrete ternary `{-d, 0, +d}`
/// per group of `group_size` using [`solve_optimal_ternary_group`] (`S_k^2 / k`).
pub fn quantize_ternary_optimal_2d(w: &Tensor, group_size: usize) -> Result<Tensor> {
    let orig_dtype = w.dtype();
    let dev = w.device().clone();
    let (out_dim, in_dim) = w.dims2()?;
    let gs = if group_size > 0 && in_dim.is_multiple_of(group_size) {
        group_size
    } else {
        in_dim
    };
    let mut vals = w
        .detach()
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;

    let quantize_row = |row: &mut [f32]| {
        let mut trits_stack = [0i8; 256];
        let mut trits_heap = if gs > 256 { vec![0i8; gs] } else { Vec::new() };
        let trits: &mut [i8] = if gs > 256 {
            &mut trits_heap
        } else {
            &mut trits_stack[..gs]
        };
        for grp in row.chunks_exact_mut(gs) {
            let d = solve_optimal_ternary_group(grp, trits);
            for (dst, &q) in grp.iter_mut().zip(trits.iter()) {
                *dst = match q {
                    -1 => -d,
                    1 => d,
                    _ => 0.0,
                };
            }
        }
    };

    if out_dim >= 32 {
        vals.par_chunks_exact_mut(in_dim).for_each(quantize_row);
    } else {
        vals.chunks_exact_mut(in_dim).for_each(quantize_row);
    }

    let q_t = Tensor::from_vec(vals, (out_dim, in_dim), &dev)?;
    if orig_dtype != DType::F32 {
        q_t.to_dtype(orig_dtype)
    } else {
        Ok(q_t)
    }
}

/// Which modules get factors.
#[derive(Clone, Debug, PartialEq)]
pub struct LoraSpec {
    pub rank: usize,
    pub alpha: f64,
    /// Layer-range mask.
    pub layers: RangeInclusive<usize>,
    pub attention: bool,
    pub shared: bool,
    pub routed: bool,
}

impl LoraSpec {
    pub fn scale(&self) -> f64 {
        self.alpha / self.rank as f64
    }

    pub fn covers(&self, layer: usize) -> bool {
        self.layers.contains(&layer)
    }
}

#[derive(Clone, Debug)]
pub struct Factors {
    pub a: Var,
    pub b: Var,
    /// Optional per-module LoRA scale override (e.g. when routed experts use a distinct
    /// rank/alpha from dense projections). `None` inherits `Adapter::spec.scale()`.
    pub scale_override: Option<f64>,
}

impl Factors {
    /// A uniform in +-1/sqrt(in), B zero, so the adapter starts as the base. `experts` is Some(E) for the switch shape.
    pub fn init(
        experts: Option<usize>,
        rank: usize,
        in_dim: usize,
        out_dim: usize,
        device: &Device,
    ) -> Result<Self> {
        let bound = 1.0f32 / (in_dim as f32).sqrt();
        let (a_shape, b_shape) = match experts {
            None => (vec![rank, in_dim], vec![out_dim, rank]),
            Some(e) => (vec![e, rank, in_dim], vec![e, out_dim, rank]),
        };
        let a = Tensor::rand(-bound, bound, a_shape, device)?.to_dtype(DType::F32)?;
        Ok(Self {
            a: Var::from_tensor(&a)?,
            b: Var::zeros(b_shape, DType::F32, device)?,
            scale_override: None,
        })
    }

    pub fn from_tensors(a: &Tensor, b: &Tensor) -> Result<Self> {
        Ok(Self {
            a: Var::from_tensor(&a.to_dtype(DType::F32)?)?,
            b: Var::from_tensor(&b.to_dtype(DType::F32)?)?,
            scale_override: None,
        })
    }

    pub fn with_scale_override(mut self, scale: Option<f64>) -> Self {
        self.scale_override = scale;
        self
    }

    pub fn experts(&self) -> Option<usize> {
        (self.a.rank() == 3).then(|| self.a.dims()[0])
    }
}

/// dx = dy W, with W dequantized on demand so no layer keeps a dense copy between forward and backward.
struct DenseBwd(Arc<dyn QuantMethod>);

impl CustomOp1 for DenseBwd {
    fn name(&self) -> &'static str {
        "zen7-lora-frozen-dense"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        hanzo_ml::bail!("the frozen base forward runs outside autograd")
    }
    fn bwd(&self, _arg: &Tensor, _res: &Tensor, grad: &Tensor) -> Result<Option<Tensor>> {
        let w = self.0.dequantize_w()?.to_dtype(grad.dtype())?;
        Ok(Some(grad.broadcast_matmul(&w)?))
    }
}

/// dx = dy W_e per routed expert, summed over slots when the input was shared across them.
struct GatherBwd {
    base: Arc<dyn QuantMethod>,
    ids: Tensor,
}

impl CustomOp1 for GatherBwd {
    fn name(&self) -> &'static str {
        "zen7-lora-frozen-gather"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        hanzo_ml::bail!("the frozen base forward runs outside autograd")
    }
    fn bwd(&self, arg: &Tensor, _res: &Tensor, grad: &Tensor) -> Result<Option<Tensor>> {
        let (t, k, _) = grad.dims3()?;
        let in_dim = arg.dim(2)?;
        let rows = by_expert(&self.ids)?;
        let g = grad.reshape((t * k, ()))?;
        let mut dx = Tensor::zeros((t * k, in_dim), grad.dtype(), grad.device())?;
        if self.base.supports_single_expert_dequant() {
            for (e, pos) in &rows {
                let w_e = self.base.dequantize_expert(*e)?.to_dtype(grad.dtype())?;
                let rows_e = g.index_select(pos, 0)?.matmul(&w_e)?;
                dx = dx.index_add(pos, &rows_e, 0)?;
            }
        } else {
            let w = self.base.dequantize_w()?.to_dtype(grad.dtype())?;
            for (e, pos) in &rows {
                let rows_e = g.index_select(pos, 0)?.matmul(&w.get(*e)?)?;
                dx = dx.index_add(pos, &rows_e, 0)?;
            }
        }
        let dx = dx.reshape((t, k, in_dim))?;
        Ok(Some(if arg.dim(1)? == 1 {
            dx.sum_keepdim(1)?
        } else {
            dx
        }))
    }
}

/// (expert, positions in the flattened [t*k] routing) for each routed expert.
fn by_expert(ids: &Tensor) -> Result<Vec<(usize, Tensor)>> {
    let flat = ids.to_dtype(DType::U32)?.flatten_all()?.to_vec1::<u32>()?;
    let mut rows: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
    for (i, &e) in flat.iter().enumerate() {
        rows.entry(e as usize).or_default().push(i as u32);
    }
    rows.into_iter()
        .map(|(e, pos)| Ok((e, Tensor::new(pos, ids.device())?)))
        .collect()
}

#[derive(Debug)]
pub struct LoraQuant {
    base: Arc<dyn QuantMethod>,
    factors: Option<Factors>,
    scale: f64,
    routed_ste: RoutedSteMode,
    routed_ste_group_size: usize,
}

impl LoraQuant {
    pub fn new(base: Arc<dyn QuantMethod>, factors: Factors, scale: f64) -> Arc<dyn QuantMethod> {
        Self::new_with_routed_ste(base, factors, scale, RoutedSteMode::None, 0)
    }

    /// Build a LoRA-wrapped projection with optional memory-optimal STE ternary quantization on
    /// active routed experts (`y_q + (y_lora - y_lora.detach())`).
    pub fn new_with_routed_ste(
        base: Arc<dyn QuantMethod>,
        factors: Factors,
        scale: f64,
        routed_ste: RoutedSteMode,
        routed_ste_group_size: usize,
    ) -> Arc<dyn QuantMethod> {
        Arc::new(Self {
            base,
            factors: Some(factors),
            scale,
            routed_ste,
            routed_ste_group_size,
        })
    }

    /// A frozen base that passes its input gradient through, with no factors.
    pub fn frozen(base: Arc<dyn QuantMethod>) -> Arc<dyn QuantMethod> {
        Arc::new(Self {
            base,
            factors: None,
            scale: 0.0,
            routed_ste: RoutedSteMode::None,
            routed_ste_group_size: 0,
        })
    }

    /// scale * (x A^T) B^T, dense shape.
    fn delta(&self, f: &Factors, x: &Tensor) -> Result<Tensor> {
        let a = f.a.as_tensor().to_dtype(x.dtype())?;
        let b = f.b.as_tensor().to_dtype(x.dtype())?;
        x.broadcast_matmul(&a.t()?)?.broadcast_matmul(&b.t()?)? * self.scale
    }
}

impl QuantizedSerde for LoraQuant {
    fn name(&self) -> &'static str {
        "zen7-lora"
    }
}

impl QuantMethod for LoraQuant {
    fn new(_: QuantMethodConfig) -> Result<Self> {
        hanzo_ml::bail!("a LoraQuant wraps a loaded projection; build it with LoraQuant::new")
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        let w = self.base.dequantize_w()?;
        match &self.factors {
            Some(f) => w.clone() + merged_delta(f, self.scale)?.to_dtype(w.dtype())?,
            None => Ok(w),
        }
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if self.factors.as_ref().is_some_and(|f| f.experts().is_some()) {
            hanzo_ml::bail!("a switch LoRA runs through gather_forward");
        }
        let y = if x.track_op() {
            let y = self.base.forward(&x.detach())?;
            let y_dt = y.dtype();
            if y_dt == x.dtype() {
                x.with_bwd(&y, Arc::new(Box::new(DenseBwd(self.base.clone()))))?
            } else {
                let y_same = y.to_dtype(x.dtype())?;
                x.with_bwd(&y_same, Arc::new(Box::new(DenseBwd(self.base.clone()))))?
                    .to_dtype(y_dt)?
            }
        } else {
            self.base.forward(x)?
        };
        match &self.factors {
            Some(f) => {
                let d = self.delta(f, x)?.to_dtype(y.dtype())?;
                y + d
            }
            None => Ok(y),
        }
    }

    fn forward_raw(&self, x: &Tensor) -> Result<Tensor> {
        QuantMethod::forward(self, x)
    }

    fn gather_forward(&self, x: &Tensor, ids: &Tensor) -> Result<Tensor> {
        if self.factors.as_ref().is_some_and(|f| f.experts().is_none()) {
            hanzo_ml::bail!("a dense LoRA runs through forward");
        }

        // Memory-optimal STE ternary routed-expert path:
        // Forward computes exact discrete ternary `{-1, 0, +1} * d` per active expert using the
        // globally optimal 1-D L2 solver (`S_k^2 / k`), materializing only ONE active expert
        // `[out, in]` (~4 MiB) at a time — NEVER all 256 experts at once!
        // Backward passes gradients cleanly into `A`/`B` via `y_q + (y_lora - y_lora.detach())`
        // and into upstream `x` via `GatherBwd` + `y_lora`.
        if let Some(f) = &self.factors {
            if self.routed_ste.is_enabled() {
                let gs = if self.routed_ste_group_size > 0 {
                    self.routed_ste_group_size
                } else {
                    self.routed_ste.default_group_size()
                };
                let (t, k) = ids.dims2()?;
                let in_dim = x.dim(2)?;
                let out_dim = f.b.dim(1)?;
                let xs = x
                    .broadcast_as((t, k, in_dim))?
                    .contiguous()?
                    .reshape((t * k, in_dim))?;
                let xs_det_f32 = xs.detach().to_dtype(DType::F32)?;
                let rows = by_expert(ids)?;

                let a_det_f32 = f.a.as_tensor().detach().to_dtype(DType::F32)?;
                let b_det_f32 = f.b.as_tensor().detach().to_dtype(DType::F32)?;
                let full_base = if self.base.supports_single_expert_dequant() {
                    None
                } else {
                    Some(self.base.dequantize_w()?.to_dtype(DType::F32)?)
                };

                let track_x = x.track_op();
                let track_lora =
                    track_x || f.a.as_tensor().track_op() || f.b.as_tensor().track_op();
                let a_grad = if track_lora {
                    Some(f.a.as_tensor().to_dtype(x.dtype())?)
                } else {
                    None
                };
                let b_grad = if track_lora {
                    Some(f.b.as_tensor().to_dtype(x.dtype())?)
                } else {
                    None
                };

                let mut y_q = Tensor::zeros((t * k, out_dim), x.dtype(), x.device())?;
                let mut y_lora = if track_lora {
                    Some(Tensor::zeros((t * k, out_dim), x.dtype(), x.device())?)
                } else {
                    None
                };

                for (e, pos) in &rows {
                    let w_base_e = match &full_base {
                        Some(w) => w.get(*e)?,
                        None => self.base.dequantize_expert(*e)?.to_dtype(DType::F32)?,
                    };
                    let delta_e = (b_det_f32.get(*e)?.matmul(&a_det_f32.get(*e)?)? * self.scale)?;
                    let w_eff_e = (w_base_e + delta_e)?;
                    let w_q_e = quantize_ternary_optimal_2d(&w_eff_e, gs)?;

                    let rows_det = xs_det_f32.index_select(pos, 0)?;
                    let y_q_e = rows_det.matmul(&w_q_e.t()?)?.to_dtype(x.dtype())?;
                    y_q = y_q.index_add(pos, &y_q_e, 0)?;

                    if let (Some(a), Some(b), Some(yl)) = (&a_grad, &b_grad, y_lora.as_mut()) {
                        let rows_g = xs.index_select(pos, 0)?;
                        let d = rows_g.matmul(&a.get(*e)?.t()?)?.matmul(&b.get(*e)?.t()?)?;
                        *yl = yl.index_add(pos, &d, 0)?;
                    }
                }

                let y_q = y_q.reshape((t, k, out_dim))?;
                let y_q_with_x = if track_x {
                    let bwd = GatherBwd {
                        base: self.base.clone(),
                        ids: ids.clone(),
                    };
                    let y_dt = y_q.dtype();
                    if y_dt == x.dtype() {
                        x.with_bwd(&y_q, Arc::new(Box::new(bwd)))?
                    } else {
                        let y_same = y_q.to_dtype(x.dtype())?;
                        x.with_bwd(&y_same, Arc::new(Box::new(bwd)))?
                            .to_dtype(y_dt)?
                    }
                } else {
                    y_q
                };

                if let Some(yl) = y_lora {
                    let y_lora_scaled = (yl.reshape((t, k, out_dim))? * self.scale)?;
                    let ste_zero = (&y_lora_scaled - &y_lora_scaled.detach())?;
                    return y_q_with_x + ste_zero;
                }
                return Ok(y_q_with_x);
            }
        }

        let base_gather = |x_in: &Tensor| -> Result<Tensor> {
            // AFQ `gather_forward` treats dims before the last two as batch dims, so a 3D
            // `[t, 1|k, in_dim]` input must be unsqueezed to `[t, 1|k, 1, in_dim]` and its
            // `[t, k, 1, out_dim]` output squeezed back to 3D `[t, k, out_dim]`.
            if self.base.afq_inner().is_some() && x_in.rank() == 3 {
                self.base.gather_forward(&x_in.unsqueeze(2)?, ids)?.squeeze(2)
            } else {
                self.base.gather_forward(x_in, ids)
            }
        };
        let y = if x.track_op() {
            let y = base_gather(&x.detach())?;
            let bwd = GatherBwd {
                base: self.base.clone(),
                ids: ids.clone(),
            };
            let y_dt = y.dtype();
            if y_dt == x.dtype() {
                x.with_bwd(&y, Arc::new(Box::new(bwd)))?
            } else {
                let y_same = y.to_dtype(x.dtype())?;
                x.with_bwd(&y_same, Arc::new(Box::new(bwd)))?
                    .to_dtype(y_dt)?
            }
        } else {
            base_gather(x)?
        };
        let Some(f) = &self.factors else {
            return Ok(y);
        };
        let (t, k) = ids.dims2()?;
        let in_dim = x.dim(2)?;
        let out_dim = y.dim(2)?;
        let xs = x
            .broadcast_as((t, k, in_dim))?
            .contiguous()?
            .reshape((t * k, in_dim))?;
        let a = f.a.as_tensor().to_dtype(x.dtype())?;
        let b = f.b.as_tensor().to_dtype(x.dtype())?;
        let mut delta = Tensor::zeros((t * k, out_dim), x.dtype(), x.device())?;
        for (e, pos) in by_expert(ids)? {
            let rows = xs.index_select(&pos, 0)?;
            let d = rows.matmul(&a.get(e)?.t()?)?.matmul(&b.get(e)?.t()?)?;
            delta = delta.index_add(&pos, &d, 0)?;
        }
        y.clone() + (delta.reshape((t, k, out_dim))? * self.scale)?.to_dtype(y.dtype())?
    }

    fn quantized_act_type(&self) -> Option<DType> {
        None
    }

    fn dtype_and_device(&self) -> (DType, Device) {
        self.base.dtype_and_device()
    }

    fn add_delta_w(&self, delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        self.base.add_delta_w(delta)
    }

    fn apply_isq(
        self: Arc<Self>,
        _dtype: Option<IsqType>,
        _device: Device,
        _n_quantized: &std::sync::atomic::AtomicUsize,
        _imatrix_weight: Option<Vec<f32>>,
        _guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        hanzo_ml::bail!("a LoRA-wrapped projection is not re-quantized")
    }
}

/// scale * B A: [out,in], or [E,out,in] for the switch shape.
pub fn merged_delta(f: &Factors, scale: f64) -> Result<Tensor> {
    let (a, b) = (f.a.as_tensor(), f.b.as_tensor());
    b.matmul(a)? * scale
}

/// W + scale * B A in W's dtype, the merge-out of one module.
pub fn merge_weight(w: &Tensor, f: &Factors, scale: f64) -> Result<Tensor> {
    let delta = merged_delta(f, scale)?;
    if delta.dims() != w.dims() {
        hanzo_ml::bail!(
            "adapter delta {:?} does not fit weight {:?}",
            delta.dims(),
            w.dims()
        );
    }
    (w.to_dtype(DType::F32)? + delta)?.to_dtype(w.dtype())
}

/// Builds the hook a model load runs under so its projections come out trainable.
pub struct Training {
    spec: LoraSpec,
    experts: usize,
    device: Device,
    exact: bool,
    layer_set: Option<BTreeSet<usize>>,
    routed_layer_set: Option<BTreeSet<usize>>,
    linear_attn_out: bool,
    linear_attn_in: bool,
    moe_gate: bool,
    ple_value: bool,
    ple_key: bool,
    module_filter: Option<Vec<String>>,
    record_base_norms: bool,
    record_routed_base_norms: bool,
    routed_layers: Option<RangeInclusive<usize>>,
    routed_rank: Option<usize>,
    routed_alpha: Option<f64>,
    routed_ste: RoutedSteMode,
    routed_ste_group_size: usize,
    modules: Arc<Mutex<BTreeMap<String, Factors>>>,
    bases: Arc<Mutex<BTreeMap<String, Tensor>>>,
    base_norms: Arc<Mutex<BTreeMap<String, f64>>>,
    base_spec_norms: Arc<Mutex<BTreeMap<String, f64>>>,
    routed_base_norms: Arc<Mutex<BTreeMap<String, Vec<f64>>>>,
}

// Move each Metal weight once, before expanding BF16 to F32. Repeated scalar
// readbacks inside power iteration otherwise drain Metal's temporary buffer pool.
fn norm_weights(w: Tensor) -> Result<Tensor> {
    let w = if w.device().is_metal() {
        w.to_device(&Device::Cpu)?
    } else {
        w
    };
    w.to_dtype(DType::F32)
}

/// Fast deterministic power-iteration estimate of the top singular value `sigma_1(W)` of a
/// 2D weight matrix `[out, in]` (`F32`), used for per-module spectral / operator-norm trust-region
/// bounds (`sigma_1(Delta W) / sigma_1(W_base) <= max_rel_spec`).
pub fn estimate_spectral_norm_2d(w: &Tensor, iters: usize) -> Result<f64> {
    let (out_dim, in_dim) = w.dims2()?;
    if out_dim == 0 || in_dim == 0 {
        return Ok(0.0);
    }
    let w_f32 = norm_weights(w.detach())?;
    let dev = w_f32.device();
    // Deterministic non-uniform initial vector (avoids accidental orthogonality to v_1).
    let init_v: Vec<f32> = (0..in_dim)
        .map(|i| {
            let x = (i as f64 + 1.0) * 0.371_91;
            (1.0 + 0.5 * x.cos() + 0.25 * (2.3 * x).sin()) as f32
        })
        .collect();
    let v_norm = init_v
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt()
        .max(1e-12);
    let init_v: Vec<f32> = init_v.into_iter().map(|v| (v as f64 / v_norm) as f32).collect();
    let mut v = Tensor::from_vec(init_v, (in_dim, 1), dev)?;
    let wt = w_f32.t()?;
    let n_iters = iters.max(4);
    let mut sigma = 0.0f64;
    for _ in 0..n_iters {
        let u_raw = w_f32.matmul(&v)?;
        let u_sq = u_raw.sqr()?.sum_all()?.to_scalar::<f32>()? as f64;
        let u_norm = u_sq.sqrt();
        if !u_norm.is_finite() || u_norm <= 1e-12 {
            return Ok(0.0);
        }
        sigma = u_norm;
        let u = (&u_raw * (1.0 / u_norm))?;
        let v_raw = wt.matmul(&u)?;
        let v_sq = v_raw.sqr()?.sum_all()?.to_scalar::<f32>()? as f64;
        let vn = v_sq.sqrt();
        if !vn.is_finite() || vn <= 1e-12 {
            return Ok(0.0);
        }
        v = (&v_raw * (1.0 / vn))?;
    }
    Ok(sigma)
}

impl Training {
    pub fn new(spec: LoraSpec, experts: usize, device: Device) -> Self {
        Self {
            spec,
            experts,
            device,
            exact: false,
            layer_set: None,
            routed_layer_set: None,
            linear_attn_out: false,
            linear_attn_in: false,
            moe_gate: false,
            ple_value: false,
            ple_key: false,
            module_filter: None,
            record_base_norms: false,
            record_routed_base_norms: false,
            routed_layers: None,
            routed_rank: None,
            routed_alpha: None,
            routed_ste: RoutedSteMode::None,
            routed_ste_group_size: 0,
            modules: Arc::default(),
            bases: Arc::default(),
            base_norms: Arc::default(),
            base_spec_norms: Arc::default(),
            routed_base_norms: Arc::default(),
        }
    }

    /// Optional explicit non-contiguous set of dense layers to adapt (e.g. `{16..=23} U {28..=39}`).
    /// When `Some`, supersedes `spec.layers` for dense layer selection.
    pub fn with_layer_set(mut self, layers: Option<BTreeSet<usize>>) -> Self {
        self.layer_set = layers;
        self
    }

    /// Optional explicit non-contiguous set of routed MoE layers to adapt.
    pub fn with_routed_layer_set(mut self, layers: Option<BTreeSet<usize>>) -> Self {
        self.routed_layer_set = layers;
        self
    }

    /// Also adapt GDN linear-attention input projections (`linear_attn.in_proj_*`) inside the
    /// active layer set.
    pub fn with_linear_attn_in(mut self, enabled: bool) -> Self {
        self.linear_attn_in = enabled;
        self
    }

    /// Optional explicit allowlist of canonical module suffixes (e.g. `["self_attn.o_proj",
    /// "mlp.shared_expert.down_proj"]`) enabling arbitrary module selection beyond presets.
    pub fn with_module_filter(mut self, filters: Option<Vec<String>>) -> Self {
        self.module_filter = filters;
        self
    }

    /// Optional separate layer range for routed MoE experts (`mlp.switch_mlp.*`), e.g. `16..=39`
    /// or `24..=35`, keeping memory small even while dense layers adapt across `0..=39`.
    pub fn with_routed_layers(mut self, layers: Option<RangeInclusive<usize>>) -> Self {
        self.routed_layers = layers;
        self
    }

    /// Optional separate LoRA rank for routed MoE experts (`mlp.switch_mlp.*`).
    pub fn with_routed_rank(mut self, rank: Option<usize>) -> Self {
        self.routed_rank = rank;
        self
    }

    /// Optional separate LoRA alpha for routed MoE experts (`mlp.switch_mlp.*`). When `None`,
    /// preserves the same effective scale `spec.scale()` (`alpha / rank`) as dense modules.
    pub fn with_routed_alpha(mut self, alpha: Option<f64>) -> Self {
        self.routed_alpha = alpha;
        self
    }

    /// Configure memory-optimal STE ternary fake-quantization on routed MoE experts
    /// (`RoutedSteMode::Ternary` for `PTQ1_0` gs=128 or `RoutedSteMode::Afq2` for MLX AFQ-2 gs=64).
    pub fn with_routed_ste(mut self, mode: RoutedSteMode, group_size: usize) -> Self {
        self.routed_ste = mode;
        self.routed_ste_group_size = group_size;
        self
    }

    /// Wrap every frozen quantized / 3D projection in [`LoraQuant::frozen`] with ZERO LoRA
    /// modules so 100% of base checkpoint weights remain frozen while autograd gradients still
    /// flow backward to opt-in sidecars (e.g. Zen 8 single-layer child growth).
    pub fn frozen_only(experts: usize, device: Device) -> Self {
        #[allow(clippy::reversed_empty_ranges)]
        let empty_layers = 1..=0;
        Self::new(
            LoraSpec {
                rank: 1,
                alpha: 0.0,
                layers: empty_layers,
                attention: false,
                shared: false,
                routed: false,
            },
            experts,
            device,
        )
    }

    /// Record exact Frobenius norms `||W_base||_F` for each adapted dense module during `load`
    /// without retaining any dequantized base tensor in memory (used for relative trust-region clipping).
    pub fn with_base_norms(mut self, enabled: bool) -> Self {
        self.record_base_norms = enabled;
        self
    }

    /// Record exact per-expert Frobenius norms `||W_base_e||_F` for each adapted routed MoE
    /// module during `load` (materializing at most one expert at a time when supported) for
    /// `--routed-max-rel-frob` trust-region projection.
    pub fn with_routed_base_norms(mut self, enabled: bool) -> Self {
        self.record_routed_base_norms = enabled;
        self
    }

    /// Dequantizes every frozen base once to dense F32, so the forward is smooth and carries no
    /// activation quantization: the model a finite-difference check can differentiate.
    pub fn exact(mut self) -> Self {
        self.exact = true;
        self
    }

    /// Also adapt `layers.{L}.linear_attn.out_proj` inside `spec.layers` (dense target supported
    /// directly by [`hanzo_quant::CompressedDeltaBundle`]).
    pub fn with_linear_attn_out(mut self, enabled: bool) -> Self {
        self.linear_attn_out = enabled;
        self
    }

    /// Also adapt `layers.{L}.mlp.gate` inside `spec.layers` (dense target supported directly by
    /// [`hanzo_quant::CompressedDeltaBundle`]).
    pub fn with_moe_gate(mut self, enabled: bool) -> Self {
        self.moe_gate = enabled;
        self
    }

    /// Also adapt the Layer-1 PLE `ple.value_proj` projection directly via autograd so trained
    /// low-rank factors can be exported directly into a [`crate::memory::MemoryBank`].
    pub fn with_ple_value(mut self, enabled: bool) -> Self {
        self.ple_value = enabled;
        self
    }

    /// Also adapt the Layer-1 PLE `ple.key_proj` projection directly via autograd.
    pub fn with_ple_key(mut self, enabled: bool) -> Self {
        self.ple_key = enabled;
        self
    }

    /// Runs `load` with every projection wrapped: adapted ones get factors, the rest pass gradients.
    pub fn load<R>(&self, load: impl FnOnce() -> R) -> R {
        let (spec, experts, device) = (self.spec.clone(), self.experts, self.device.clone());
        let (
            modules,
            exact,
            bases,
            base_norms,
            base_spec_norms,
            record_base_norms,
            routed_base_norms,
            record_routed_base_norms,
        ) = (
            self.modules.clone(),
            self.exact,
            self.bases.clone(),
            self.base_norms.clone(),
            self.base_spec_norms.clone(),
            self.record_base_norms,
            self.routed_base_norms.clone(),
            self.record_routed_base_norms,
        );
        let (linear_attn_out, linear_attn_in, moe_gate, ple_value, ple_key) = (
            self.linear_attn_out,
            self.linear_attn_in,
            self.moe_gate,
            self.ple_value,
            self.ple_key,
        );
        let (layer_set, routed_layer_set, module_filter) = (
            self.layer_set.clone(),
            self.routed_layer_set.clone(),
            self.module_filter.clone(),
        );
        let (routed_layers, routed_rank, routed_alpha, routed_ste, routed_ste_group_size) = (
            self.routed_layers.clone(),
            self.routed_rank,
            self.routed_alpha,
            self.routed_ste,
            self.routed_ste_group_size,
        );
        let hook: SharedHook = Arc::new(move |prefix, in_dim, out_dim, base| {
            let base = if exact && base.unquant_weight_bias().is_none() {
                let w = base
                    .dequantize_w()
                    .and_then(|w| w.to_dtype(DType::F32))
                    .expect("a frozen base dequantizes");
                if let Some((_, rest)) = prefix.split_once("layers.") {
                    bases
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(format!("layers.{rest}"), w.clone());
                }
                UnquantLinear::new(QuantMethodConfig::Unquantized(hanzo_nn::Linear::new(
                    w, None,
                )))
                .map(|l| Arc::new(l) as Arc<dyn QuantMethod>)
                .expect("a dense base builds")
            } else {
                base
            };
            let adapted = prefix.split_once("layers.").and_then(|(_, rest)| {
                let (l, module) = rest.split_once('.')?;
                let l: usize = l.parse().ok()?;
                let switch = module.starts_with("mlp.switch_mlp.");
                let in_dense_mask = layer_set
                    .as_ref()
                    .map(|set| set.contains(&l))
                    .unwrap_or_else(|| spec.covers(l));
                let in_routed_mask = routed_layer_set
                    .as_ref()
                    .map(|set| set.contains(&l))
                    .or_else(|| routed_layers.as_ref().map(|r| r.contains(&l)))
                    .unwrap_or(in_dense_mask);
                let dense_preset_on = (spec.attention
                    && module.starts_with("self_attn.")
                    && module.ends_with("_proj"))
                    || (linear_attn_out && module == "linear_attn.out_proj")
                    || (linear_attn_in && module.starts_with("linear_attn.in_proj"))
                    || (spec.shared && module.starts_with("mlp.shared_expert."))
                    || (moe_gate && module == "mlp.gate");
                let dense_filter_ok = module_filter.as_ref().map(|filters| {
                    filters.iter().any(|f| {
                        let f = f.trim();
                        !f.is_empty() && (module == f || module.ends_with(f))
                    })
                });
                let dense_on = match dense_filter_ok {
                    Some(matched) => in_dense_mask && !switch && matched,
                    None => in_dense_mask && dense_preset_on,
                };
                let on = dense_on
                    || (spec.routed && switch && in_routed_mask)
                    || (ple_value && module == "ple.value_proj")
                    || (ple_key && module == "ple.key_proj");
                on.then(|| (format!("layers.{l}.{module}"), switch))
            });
            match adapted {
                Some((key, switch)) => {
                    if record_base_norms && !switch {
                        if let Ok(w) = base.dequantize_w().and_then(norm_weights) {
                            if let Ok(sq) = w.sqr().and_then(|t| t.sum_all()).and_then(|s| s.to_scalar::<f32>()) {
                                let frob = (sq.max(0.0) as f64).sqrt();
                                if frob.is_finite() && frob > 0.0 {
                                    base_norms
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner())
                                        .insert(key.clone(), frob);
                                }
                            }
                            if let Ok(spec_norm) = estimate_spectral_norm_2d(&w, 20) {
                                if spec_norm.is_finite() && spec_norm > 0.0 {
                                    base_spec_norms
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner())
                                        .insert(key.clone(), spec_norm);
                                }
                            }
                        }
                    }
                    if record_routed_base_norms && switch {
                        let mut norms: Vec<f64> = Vec::with_capacity(experts);
                        if base.supports_single_expert_dequant() {
                            for e in 0..experts {
                                let frob = base
                                    .dequantize_expert(e)
                                    .and_then(norm_weights)
                                    .and_then(|t| t.sqr())
                                    .and_then(|t| t.sum_all())
                                    .and_then(|s| s.to_scalar::<f32>())
                                    .map(|sq| (sq.max(0.0) as f64).sqrt())
                                    .unwrap_or(0.0);
                                norms.push(if frob.is_finite() { frob } else { 0.0 });
                            }
                        } else if let Ok(w) = base.dequantize_w().and_then(norm_weights) {
                            if let Ok(sq_vec) = w
                                .sqr()
                                .and_then(|t| t.sum(2))
                                .and_then(|t| t.sum(1))
                                .and_then(|t| t.to_device(&Device::Cpu))
                                .and_then(|t| t.to_vec1::<f32>())
                            {
                                for sq in sq_vec {
                                    let frob = (sq.max(0.0) as f64).sqrt();
                                    norms.push(if frob.is_finite() { frob } else { 0.0 });
                                }
                            }
                        }
                        if norms.len() == experts {
                            routed_base_norms
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .insert(key.clone(), norms);
                        }
                    }
                    let mod_rank = if switch {
                        routed_rank.unwrap_or(spec.rank)
                    } else {
                        spec.rank
                    };
                    let mod_scale = if switch {
                        routed_alpha
                            .map(|a| a / mod_rank as f64)
                            .unwrap_or_else(|| spec.scale())
                    } else {
                        spec.scale()
                    };
                    let scale_override =
                        ((mod_scale - spec.scale()).abs() > 1e-12).then_some(mod_scale);
                    let f = Factors::init(
                        switch.then_some(experts),
                        mod_rank,
                        in_dim,
                        out_dim,
                        &device,
                    )
                    .expect("LoRA factors allocate")
                    .with_scale_override(scale_override);
                    let first = modules
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(key.clone(), f.clone());
                    assert!(
                        first.is_none(),
                        "{key} was built twice under one training scope"
                    );
                    if switch && routed_ste.is_enabled() {
                        LoraQuant::new_with_routed_ste(
                            base,
                            f,
                            mod_scale,
                            routed_ste,
                            routed_ste_group_size,
                        )
                    } else {
                        LoraQuant::new(base, f, mod_scale)
                    }
                }
                None if base.unquant_weight_bias().is_some()
                    && !prefix.contains("switch_mlp.") =>
                {
                    base
                }
                None => LoraQuant::frozen(base),
            }
        });
        projection::scope_shared(hook, load)
    }

    /// The dense F32 bases an [`Self::exact`] load built, keyed `layers.{L}.{module}`.
    pub fn bases(&self) -> BTreeMap<String, Tensor> {
        self.bases.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Recorded `||W_base||_F` per adapted dense module when [`Self::with_base_norms`] was enabled.
    pub fn base_norms(&self) -> BTreeMap<String, f64> {
        self.base_norms
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Recorded spectral / operator norm `sigma_1(W_base)` per adapted dense module when
    /// [`Self::with_base_norms`] was enabled (computed once at load time via 20-step power iteration).
    pub fn base_spec_norms(&self) -> BTreeMap<String, f64> {
        self.base_spec_norms
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Recorded per-expert `||W_base_e||_F` per adapted routed MoE module when
    /// [`Self::with_routed_base_norms`] was enabled.
    pub fn routed_base_norms(&self) -> BTreeMap<String, Vec<f64>> {
        self.routed_base_norms
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn adapter(&self) -> Adapter {
        Adapter {
            spec: self.spec.clone(),
            modules: self
                .modules
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone(),
        }
    }
}

/// Options controlling zero-materialization [`hanzo_quant::CompressedDeltaBundle`] export.
#[derive(Clone, Debug)]
pub struct CompressedDeltaExportOptions {
    /// Target on-disk factor encoding (`FactorEncoding::Bf16` or `FactorEncoding::Int8PerRow`).
    pub encoding: hanzo_quant::FactorEncoding,
    /// Optional 64-hex SHA-256 of the parent base checkpoint embedded in safetensors `__metadata__`.
    pub parent_base_sha256: Option<String>,
    /// Optional human-readable base model identifier embedded in `__metadata__`.
    pub base_model: Option<String>,
    /// When `linear_attn.out_proj` was trained on a GGUF checkpoint (`out_v_grouped == false`),
    /// supply `(num_k_heads, num_v_heads, head_v_dim)` so exported `V` columns are transposed from
    /// tiled GGUF order into HuggingFace grouped V-head order expected by `CompressedDeltaBundle`.
    pub gdn_tiled_v_heads: Option<(usize, usize, usize)>,
}

impl Default for CompressedDeltaExportOptions {
    fn default() -> Self {
        Self {
            encoding: hanzo_quant::FactorEncoding::Bf16,
            parent_base_sha256: None,
            base_model: None,
            gdn_tiled_v_heads: None,
        }
    }
}

/// Receipt returned by [`export_lora_to_compressed_delta_bundle`].
#[derive(Clone, Debug)]
pub struct CompressedDeltaExportReport {
    pub path: std::path::PathBuf,
    pub modules_exported: usize,
    pub skipped_modules: Vec<String>,
    pub file_bytes: usize,
    pub encoding: hanzo_quant::FactorEncoding,
    pub content_sha256: String,
    pub parent_base_sha256: Option<String>,
}

/// Symmetric per-row INT8 quantization matching `hanzo_quant::compressed_delta::decode_factor`
/// (`val ≈ q_i8 * f16_scale`), returning `(raw_i8_as_u8, scales_f16)`.
pub fn quantize_factor_per_row_i8(
    vals: &[f32],
    rows: usize,
    cols: usize,
) -> (Vec<u8>, Vec<half::f16>) {
    let mut q_out = Vec::with_capacity(rows * cols);
    let mut scales = Vec::with_capacity(rows);
    for r in 0..rows {
        let row = &vals[r * cols..(r + 1) * cols];
        let max_abs = row.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let raw_scale = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
        let scale_f16 = half::f16::from_f32(raw_scale);
        let eff_scale = scale_f16.to_f32();
        scales.push(scale_f16);
        if eff_scale <= 0.0 {
            q_out.resize(q_out.len() + cols, 0u8);
        } else {
            let inv = 1.0 / eff_scale;
            for &v in row {
                let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                q_out.push(q as u8);
            }
        }
    }
    (q_out, scales)
}

/// Detached quantization-aware target tensor `Q(t)` in F32 on `t.device()` matching `encoding`,
/// used by `L_quantization = ||t - stop_grad(Q(t))||^2`.
pub fn fake_quantize_factor(t: &Tensor, encoding: hanzo_quant::FactorEncoding) -> Result<Tensor> {
    let det = t.detach().to_dtype(DType::F32)?;
    match encoding {
        hanzo_quant::FactorEncoding::Bf16 => det.to_dtype(DType::BF16)?.to_dtype(DType::F32),
        hanzo_quant::FactorEncoding::Int8PerRow => {
            let (rows, cols) = det.dims2()?;
            let dev = det.device().clone();
            let host = det
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let (q, scales) = quantize_factor_per_row_i8(&host, rows, cols);
            let mut dq = Vec::with_capacity(rows * cols);
            for r in 0..rows {
                let sc = scales[r].to_f32();
                let row = &q[r * cols..(r + 1) * cols];
                for &b in row {
                    dq.push(f32::from(b as i8) * sc);
                }
            }
            Tensor::from_vec(dq, (rows, cols), &dev)
        }
        hanzo_quant::FactorEncoding::Fp8E4M3PerRow
        | hanzo_quant::FactorEncoding::BitDelta1Bit => {
            det.to_dtype(DType::BF16)?.to_dtype(DType::F32)
        }
    }
}

/// Permutes `V` (`[rank, value_dim]`) columns from GGUF tiled `[v_per_group, num_k_heads, head_v_dim]`
/// into HuggingFace grouped `[num_k_heads, v_per_group, head_v_dim]` order.
fn reorder_gdn_tiled_to_grouped(
    v: &[f32],
    rank: usize,
    num_k_heads: usize,
    num_v_heads: usize,
    head_v_dim: usize,
) -> Result<Vec<f32>> {
    let value_dim = num_v_heads * head_v_dim;
    if v.len() != rank * value_dim || num_k_heads == 0 || !num_v_heads.is_multiple_of(num_k_heads) {
        hanzo_ml::bail!(
            "invalid GDN V-head reorder shape: len={}, rank={rank}, k={num_k_heads}, v={num_v_heads}, d={head_v_dim}",
            v.len()
        );
    }
    let v_per_group = num_v_heads / num_k_heads;
    if v_per_group == 1 {
        return Ok(v.to_vec());
    }
    let mut out = vec![0.0f32; v.len()];
    for r in 0..rank {
        let src_row = &v[r * value_dim..(r + 1) * value_dim];
        let dst_row = &mut out[r * value_dim..(r + 1) * value_dim];
        for kh in 0..num_k_heads {
            for g in 0..v_per_group {
                let src_h = g * num_k_heads + kh;
                let dst_h = kh * v_per_group + g;
                dst_row[dst_h * head_v_dim..(dst_h + 1) * head_v_dim]
                    .copy_from_slice(&src_row[src_h * head_v_dim..(src_h + 1) * head_v_dim]);
            }
        }
    }
    Ok(out)
}

/// Converts a trained Zen 7 LoRA [`Adapter`] directly into a zero-materialization
/// [`hanzo_quant::CompressedDeltaBundle`] `.safetensors` file (`U = scale * B` `[N, r]`,
/// `V = A` `[r, K]`) with `parent_base_sha256` provenance in `__metadata__`.
///
/// Supports both `FactorEncoding::Bf16` and `FactorEncoding::Int8PerRow`. Only dense projections
/// recognized by [`hanzo_quant::CompressedDeltaTarget`] (`self_attn.*_proj`,
/// `linear_attn.out_proj`, `mlp.shared_expert.*`, `mlp.gate`) are exported; any routed-expert or
/// PLE modules are listed in [`CompressedDeltaExportReport::skipped_modules`].
pub fn export_lora_to_compressed_delta_bundle(
    adapter: &Adapter,
    out_path: &Path,
    opts: &CompressedDeltaExportOptions,
) -> Result<CompressedDeltaExportReport> {
    use ::safetensors::tensor::{Dtype as StDtype, TensorView};
    use half::bf16;
    use sha2::{Digest, Sha256};

    if matches!(
        opts.encoding,
        hanzo_quant::FactorEncoding::Fp8E4M3PerRow | hanzo_quant::FactorEncoding::BitDelta1Bit
    ) {
        hanzo_ml::bail!(
            "export_lora_to_compressed_delta_bundle supports Bf16 and Int8PerRow encodings"
        );
    }

    let scale = adapter.spec.scale() as f32;
    let mut owned: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut exported = 0usize;
    let mut skipped = Vec::new();

    for (key, factors) in &adapter.modules {
        if factors.experts().is_some() {
            skipped.push(key.clone());
            continue;
        }
        let Some((_layer_idx, target)) = hanzo_quant::CompressedDeltaTarget::parse_module_name(key)
        else {
            skipped.push(key.clone());
            continue;
        };

        let a_t = factors
            .a
            .as_tensor()
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?;
        let b_t = factors
            .b
            .as_tensor()
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?;
        let (rank_a, k_in) = a_t.dims2()?;
        let (n_out, rank_b) = b_t.dims2()?;
        if rank_a != rank_b || rank_a == 0 {
            hanzo_ml::bail!(
                "export_lora_to_compressed_delta_bundle: rank mismatch in {key}: A=({rank_a},{k_in}), B=({n_out},{rank_b})"
            );
        }

        // Exact zero-materialization algebraic identity:
        // LoRA delta(x) = scale * (x @ A^T) @ B^T = (x @ V^T) @ U^T where U = scale * B, V = A.
        let u_vals: Vec<f32> = b_t
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(|v| v * scale)
            .collect();
        let mut v_vals: Vec<f32> = a_t.flatten_all()?.to_vec1::<f32>()?;
        if target == hanzo_quant::CompressedDeltaTarget::LinearAttnOut {
            if let Some((nk, nv, hd)) = opts.gdn_tiled_v_heads {
                v_vals = reorder_gdn_tiled_to_grouped(&v_vals, rank_a, nk, nv, hd)?;
            }
        }

        let mod_prefix = format!("model.{key}.delta");
        match opts.encoding {
            hanzo_quant::FactorEncoding::Bf16 => {
                let to_bf16 = |src: &[f32]| -> Vec<u8> {
                    let mut bytes = Vec::with_capacity(src.len() * 2);
                    for &x in src {
                        bytes.extend_from_slice(&bf16::from_f32(x).to_le_bytes());
                    }
                    bytes
                };
                owned.push((
                    format!("{mod_prefix}.u.data"),
                    StDtype::BF16,
                    vec![n_out, rank_a],
                    to_bf16(&u_vals),
                ));
                owned.push((
                    format!("{mod_prefix}.v.data"),
                    StDtype::BF16,
                    vec![rank_a, k_in],
                    to_bf16(&v_vals),
                ));
            }
            hanzo_quant::FactorEncoding::Int8PerRow => {
                let to_f16_bytes = |src: &[half::f16]| -> Vec<u8> {
                    let mut bytes = Vec::with_capacity(src.len() * 2);
                    for &s in src {
                        bytes.extend_from_slice(&s.to_le_bytes());
                    }
                    bytes
                };
                let (u_q, u_sc) = quantize_factor_per_row_i8(&u_vals, n_out, rank_a);
                let (v_q, v_sc) = quantize_factor_per_row_i8(&v_vals, rank_a, k_in);
                owned.push((
                    format!("{mod_prefix}.u.q"),
                    StDtype::I8,
                    vec![n_out, rank_a],
                    u_q,
                ));
                owned.push((
                    format!("{mod_prefix}.u.scale"),
                    StDtype::F16,
                    vec![n_out],
                    to_f16_bytes(&u_sc),
                ));
                owned.push((
                    format!("{mod_prefix}.v.q"),
                    StDtype::I8,
                    vec![rank_a, k_in],
                    v_q,
                ));
                owned.push((
                    format!("{mod_prefix}.v.scale"),
                    StDtype::F16,
                    vec![rank_a],
                    to_f16_bytes(&v_sc),
                ));
            }
            hanzo_quant::FactorEncoding::Fp8E4M3PerRow
            | hanzo_quant::FactorEncoding::BitDelta1Bit => unreachable!(),
        }
        exported += 1;
    }

    if exported == 0 {
        hanzo_ml::bail!(
            "export_lora_to_compressed_delta_bundle: adapter has no dense CompressedDeltaTarget modules (skipped: {:?})",
            skipped
        );
    }

    let mut metadata: HashMap<String, String> = HashMap::new();
    metadata.insert("format".into(), "hanzo-compressed-delta-v1".into());
    metadata.insert(
        "encoding".into(),
        match opts.encoding {
            hanzo_quant::FactorEncoding::Bf16 => "bf16".into(),
            hanzo_quant::FactorEncoding::Int8PerRow => "int8_per_row".into(),
            hanzo_quant::FactorEncoding::Fp8E4M3PerRow => "fp8_e4m3_per_row".into(),
            hanzo_quant::FactorEncoding::BitDelta1Bit => "bitdelta_1bit".into(),
        },
    );
    metadata.insert("rank".into(), adapter.spec.rank.to_string());
    metadata.insert("alpha".into(), format!("{}", adapter.spec.alpha));
    metadata.insert("scale".into(), format!("{}", adapter.spec.scale()));
    metadata.insert(
        "adapted_layer_range".into(),
        format!(
            "L{}..L{}",
            adapter.spec.layers.start(),
            adapter.spec.layers.end()
        ),
    );
    if let Some(ref sha) = opts.parent_base_sha256 {
        metadata.insert("parent_base_sha256".into(), sha.clone());
    }
    if let Some(ref bm) = opts.base_model {
        metadata.insert("base_model".into(), bm.clone());
    }

    let views: Vec<(&str, TensorView<'_>)> = owned
        .iter()
        .map(|(k, dt, sh, data)| {
            Ok((
                k.as_str(),
                TensorView::new(*dt, sh.clone(), data).map_err(hanzo_ml::Error::msg)?,
            ))
        })
        .collect::<Result<_>>()?;
    let bytes = ::safetensors::serialize(views, Some(metadata)).map_err(hanzo_ml::Error::msg)?;

    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(hanzo_ml::Error::msg)?;
    }
    std::fs::write(out_path, &bytes).map_err(hanzo_ml::Error::msg)?;

    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    let content_sha256 = hex::encode(hasher.finalize());

    Ok(CompressedDeltaExportReport {
        path: out_path.to_path_buf(),
        modules_exported: exported,
        skipped_modules: skipped,
        file_bytes: bytes.len(),
        encoding: opts.encoding,
        content_sha256,
        parent_base_sha256: opts.parent_base_sha256.clone(),
    })
}

/// Converts any trained Layer-1 `ple.value_proj` LoRA factors in `adapter` into a
/// [`crate::memory::LowRankWeightDelta`] (`u: [d_out, r]`, `v: [d_in, r]`) mountable onto a
/// [`crate::memory::MemoryBank`] (`.hmem`).
pub fn export_ple_value_lora_to_low_rank_delta(
    adapter: &Adapter,
) -> Result<Option<crate::memory::LowRankWeightDelta>> {
    let Some((_, factors)) = adapter
        .modules
        .iter()
        .find(|(k, _)| k.ends_with(".ple.value_proj"))
    else {
        return Ok(None);
    };
    let scale = adapter.spec.scale() as f32;
    let a = factors
        .a
        .as_tensor()
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?;
    let b = factors
        .b
        .as_tensor()
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?;
    let (rank, embed_dim) = a.dims2()?;
    let (hidden, rank_b) = b.dims2()?;
    if rank != rank_b || rank == 0 {
        hanzo_ml::bail!(
            "ple.value_proj rank mismatch: A=({rank},{embed_dim}), B=({hidden},{rank_b})"
        );
    }
    let u: Vec<f32> = b
        .flatten_all()?
        .to_vec1::<f32>()?
        .into_iter()
        .map(|x| x * scale)
        .collect();
    // LowRankWeightDelta expects V row-major [d_in, rank] (= A^T).
    let v = a.t()?.contiguous()?.flatten_all()?.to_vec1::<f32>()?;
    let lr = crate::memory::LowRankWeightDelta {
        d_out: hidden,
        d_in: embed_dim,
        rank,
        u,
        v,
    };
    lr.validate()?;
    Ok(Some(lr))
}

/// Trained modules keyed `layers.{L}.{module}`, e.g. `layers.24.mlp.switch_mlp.down_proj`.
#[derive(Debug, Clone)]
pub struct Adapter {
    pub spec: LoraSpec,
    pub modules: BTreeMap<String, Factors>,
}

impl Adapter {
    pub fn module_scale(&self, f: &Factors) -> f64 {
        f.scale_override.unwrap_or_else(|| self.spec.scale())
    }

    pub fn params(&self) -> Vec<Var> {
        self.modules
            .values()
            .flat_map(|f| [f.a.clone(), f.b.clone()])
            .collect()
    }

    pub fn trainable_params(&self) -> usize {
        self.params().iter().map(|v| v.elem_count()).sum()
    }

    /// Exports dense modules of this adapter directly into a zero-materialization
    /// [`hanzo_quant::CompressedDeltaBundle`] safetensors file.
    pub fn export_compressed_delta_bundle(
        &self,
        out_path: &Path,
        opts: &CompressedDeltaExportOptions,
    ) -> Result<CompressedDeltaExportReport> {
        export_lora_to_compressed_delta_bundle(self, out_path, opts)
    }

    /// Writes BF16 `adapters.safetensors` and an mlx_lm-shaped `adapter_config.json`.
    pub fn save(&self, dir: &Path, base_model: &str) -> Result<()> {
        std::fs::create_dir_all(dir).map_err(hanzo_ml::Error::msg)?;
        let mut tensors = HashMap::new();
        let mut routed_rank: Option<usize> = None;
        let mut routed_scale: Option<f64> = None;
        let mut routed_min_layer: Option<usize> = None;
        let mut routed_max_layer: Option<usize> = None;
        for (key, f) in &self.modules {
            tensors.insert(
                format!("{key}.lora_a"),
                f.a.as_tensor().to_dtype(DType::BF16)?,
            );
            tensors.insert(
                format!("{key}.lora_b"),
                f.b.as_tensor().to_dtype(DType::BF16)?,
            );
            if f.experts().is_some() {
                routed_rank.get_or_insert(f.a.dims()[1]);
                routed_scale.get_or_insert(self.module_scale(f));
                if let Some(l) = key
                    .strip_prefix("layers.")
                    .and_then(|s| s.split('.').next())
                    .and_then(|n| n.parse::<usize>().ok())
                {
                    routed_min_layer = Some(routed_min_layer.map_or(l, |m| m.min(l)));
                    routed_max_layer = Some(routed_max_layer.map_or(l, |m| m.max(l)));
                }
            }
        }
        hanzo_ml::safetensors::save(&tensors, dir.join(ADAPTER_FILE))?;
        let keys: Vec<String> = self
            .modules
            .keys()
            .filter_map(|k| k.split_once('.').and_then(|(_, rest)| rest.split_once('.')))
            .map(|(_, module)| module.to_string())
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        let mut cfg = json!({
            "fine_tune_type": "lora",
            "num_layers": self.spec.layers.end() - self.spec.layers.start() + 1,
            "adapted_layer_range": format!("L{}..L{}", self.spec.layers.start(), self.spec.layers.end()),
            "lora_parameters": {
                "rank": self.spec.rank,
                "scale": self.spec.scale(),
                "dropout": 0.0,
                "keys": keys,
            },
            "base_model": base_model,
            "trainable_params": self.trainable_params(),
            "adapter_dtype": "bfloat16",
        });
        if let (Some(rr), Some(rs), Some(lo), Some(hi)) =
            (routed_rank, routed_scale, routed_min_layer, routed_max_layer)
        {
            cfg["routed_lora_parameters"] = json!({
                "rank": rr,
                "scale": rs,
                "adapted_layer_range": format!("L{lo}..L{hi}"),
            });
        }
        let text = serde_json::to_string_pretty(&cfg).map_err(hanzo_ml::Error::msg)?;
        std::fs::write(dir.join(CONFIG_FILE), text).map_err(hanzo_ml::Error::msg)
    }

    /// Reads an adapter back as trainable F32 factors.
    pub fn load(dir: &Path, device: &Device) -> Result<Self> {
        let text = std::fs::read_to_string(dir.join(CONFIG_FILE)).map_err(hanzo_ml::Error::msg)?;
        let cfg: serde_json::Value = serde_json::from_str(&text).map_err(hanzo_ml::Error::msg)?;
        let p = &cfg["lora_parameters"];
        let rank = p["rank"]
            .as_u64()
            .ok_or_else(|| hanzo_ml::Error::msg("no rank"))? as usize;
        let scale = p["scale"]
            .as_f64()
            .ok_or_else(|| hanzo_ml::Error::msg("no scale"))?;
        let routed_scale = cfg
            .get("routed_lora_parameters")
            .and_then(|rp| rp.get("scale"))
            .and_then(|v| v.as_f64());
        let range = cfg["adapted_layer_range"]
            .as_str()
            .and_then(|r| r.strip_prefix('L')?.split_once("..L"))
            .and_then(|(a, b)| Some(a.parse().ok()?..=b.parse().ok()?))
            .ok_or_else(|| hanzo_ml::Error::msg("no adapted_layer_range"))?;
        let tensors = hanzo_ml::safetensors::load(dir.join(ADAPTER_FILE), device)?;
        let mut modules = BTreeMap::new();
        for (name, a) in &tensors {
            let Some(key) = name.strip_suffix(".lora_a") else {
                continue;
            };
            let b = tensors
                .get(&format!("{key}.lora_b"))
                .ok_or_else(|| hanzo_ml::Error::msg(format!("{key} has no lora_b")))?;
            let mut f = Factors::from_tensors(a, b)?;
            if f.experts().is_some() {
                if let Some(rs) = routed_scale {
                    if (rs - scale).abs() > 1e-12 {
                        f.scale_override = Some(rs);
                    }
                }
            }
            modules.insert(key.to_string(), f);
        }
        Ok(Self {
            spec: LoraSpec {
                rank,
                alpha: scale * rank as f64,
                layers: range,
                attention: modules.keys().any(|k| k.contains("self_attn")),
                shared: modules.keys().any(|k| k.contains("shared_expert")),
                routed: modules.keys().any(|k| k.contains("switch_mlp")),
            },
            modules,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_quant::{QuantMethodConfig, UnquantLinear};

    fn dense_base(out: usize, inp: usize, dev: &Device) -> Arc<dyn QuantMethod> {
        let w = Tensor::randn(0f32, 0.5, (out, inp), dev).unwrap();
        Arc::new(
            UnquantLinear::new(QuantMethodConfig::Unquantized(hanzo_nn::Linear::new(
                w, None,
            )))
            .unwrap(),
        )
    }

    fn rand_factors(experts: Option<usize>, r: usize, i: usize, o: usize) -> Factors {
        let dev = Device::Cpu;
        let (a, b) = match experts {
            None => (vec![r, i], vec![o, r]),
            Some(e) => (vec![e, r, i], vec![e, o, r]),
        };
        Factors::from_tensors(
            &Tensor::randn(0f32, 0.5, a, &dev).unwrap(),
            &Tensor::randn(0f32, 0.5, b, &dev).unwrap(),
        )
        .unwrap()
    }

    /// d(loss)/d(A, B, x) against central differences, through the frozen base's own backward.
    #[test]
    fn dense_gradients_match_finite_differences() -> Result<()> {
        let dev = Device::Cpu;
        let (inp, out, r) = (6, 5, 3);
        let base = dense_base(out, inp, &dev);
        let f = rand_factors(None, r, inp, out);
        let layer = LoraQuant::new(base, f.clone(), 2.0);
        let x = Var::from_tensor(&Tensor::randn(0f32, 1.0, (4, inp), &dev)?)?;
        let loss = |layer: &Arc<dyn QuantMethod>| -> Result<f32> {
            layer
                .forward(x.as_tensor())?
                .sqr()?
                .sum_all()?
                .to_scalar::<f32>()
        };
        let grads = layer.forward(x.as_tensor())?.sqr()?.sum_all()?.backward()?;
        for (name, var) in [("a", &f.a), ("b", &f.b), ("x", &x)] {
            let g = grads
                .get(var.as_tensor())
                .expect("grad")
                .flatten_all()?
                .to_vec1::<f32>()?;
            let base_vals = var.as_tensor().flatten_all()?.to_vec1::<f32>()?;
            for i in [0, base_vals.len() / 2, base_vals.len() - 1] {
                let eps = 1e-2f32;
                let set = |d: f32| -> Result<()> {
                    let mut v = base_vals.clone();
                    v[i] += d;
                    var.set(&Tensor::from_vec(v, var.shape().clone(), &dev)?)
                };
                set(eps)?;
                let up = loss(&layer)?;
                set(-eps)?;
                let down = loss(&layer)?;
                set(0.0)?;
                let fd = (up - down) / (2.0 * eps);
                assert!(
                    (g[i] - fd).abs() <= 2e-2 * (1.0 + fd.abs()),
                    "{name}[{i}]: analytic {} vs finite difference {fd}",
                    g[i]
                );
            }
        }
        Ok(())
    }

    fn switch_base(e: usize, out: usize, inp: usize, dev: &Device) -> Arc<dyn QuantMethod> {
        let w = Tensor::randn(0f32, 0.5, (e, out, inp), dev).unwrap();
        Arc::new(
            UnquantLinear::new(QuantMethodConfig::Unquantized(hanzo_nn::Linear::new(
                w, None,
            )))
            .unwrap(),
        )
    }

    fn gather_reference(
        w: &Tensor,
        f: &Factors,
        scale: f64,
        x: &Tensor,
        ids: &[Vec<u32>],
    ) -> Result<Vec<f32>> {
        let mut out = vec![];
        for (t, row) in ids.iter().enumerate() {
            for (k, &e) in row.iter().enumerate() {
                let xi = if x.dim(1)? == 1 {
                    x.get(t)?.get(0)?
                } else {
                    x.get(t)?.get(k)?
                };
                let xi = xi.unsqueeze(0)?;
                let e = e as usize;
                let base = xi.matmul(&w.get(e)?.t()?)?;
                let d = xi
                    .matmul(&f.a.as_tensor().get(e)?.t()?)?
                    .matmul(&f.b.as_tensor().get(e)?.t()?)?;
                out.extend((base + (d * scale)?)?.flatten_all()?.to_vec1::<f32>()?);
            }
        }
        Ok(out)
    }

    #[test]
    fn switch_forward_equals_per_expert_reference_and_its_gradients_flow() -> Result<()> {
        let dev = Device::Cpu;
        let (e, inp, out, r) = (4, 6, 5, 2);
        let base = switch_base(e, out, inp, &dev);
        let w = base.dequantize_w()?;
        let f = rand_factors(Some(e), r, inp, out);
        let layer = LoraQuant::new(base, f.clone(), 1.5);
        let ids = vec![vec![0u32, 2], vec![2, 3], vec![1, 1]];
        let idt = Tensor::new(ids.clone(), &dev)?;
        let x = Var::from_tensor(&Tensor::randn(0f32, 1.0, (3, 1, inp), &dev)?)?;
        let y = layer.gather_forward(x.as_tensor(), &idt)?;
        let got = y.flatten_all()?.to_vec1::<f32>()?;
        let want = gather_reference(&w, &f, 1.5, x.as_tensor(), &ids)?;
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-4, "{g} vs {w}");
        }
        let loss = || -> Result<f32> {
            layer
                .gather_forward(x.as_tensor(), &idt)?
                .sqr()?
                .sum_all()?
                .to_scalar::<f32>()
        };
        let grads = layer
            .gather_forward(x.as_tensor(), &idt)?
            .sqr()?
            .sum_all()?
            .backward()?;
        for var in [&x, &f.b] {
            let g = grads
                .get(var.as_tensor())
                .expect("grad")
                .flatten_all()?
                .to_vec1::<f32>()?;
            let vals = var.as_tensor().flatten_all()?.to_vec1::<f32>()?;
            for i in [1, vals.len() / 2, vals.len() - 2] {
                let eps = 1e-2f32;
                let set = |d: f32| -> Result<()> {
                    let mut v = vals.clone();
                    v[i] += d;
                    var.set(&Tensor::from_vec(v, var.shape().clone(), &dev)?)
                };
                set(eps)?;
                let up = loss()?;
                set(-eps)?;
                let down = loss()?;
                set(0.0)?;
                let fd = (up - down) / (2.0 * eps);
                assert!(
                    (g[i] - fd).abs() <= 2e-2 * (1.0 + fd.abs()),
                    "[{i}] {} vs {fd}",
                    g[i]
                );
            }
        }
        Ok(())
    }

    /// Merged weights give the adapter-applied forward, dense and switch.
    #[test]
    fn merged_weights_equal_adapter_applied_forward() -> Result<()> {
        let dev = Device::Cpu;
        let (inp, out, r) = (6, 5, 3);
        let base = dense_base(out, inp, &dev);
        let f = rand_factors(None, r, inp, out);
        let layer = LoraQuant::new(base.clone(), f.clone(), 2.0);
        let x = Tensor::randn(0f32, 1.0, (4, inp), &dev)?;
        let merged = merge_weight(&base.dequantize_w()?, &f, 2.0)?;
        let want = layer.forward(&x)?;
        let got = x.matmul(&merged.t()?)?;
        let d = (want - got)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(d < 1e-4, "dense merge differs by {d}");

        let (e, inp, out, r) = (3, 4, 5, 2);
        let base = switch_base(e, out, inp, &dev);
        let f = rand_factors(Some(e), r, inp, out);
        let layer = LoraQuant::new(base.clone(), f.clone(), 0.5);
        let merged = merge_weight(&base.dequantize_w()?, &f, 0.5)?;
        let ids = vec![vec![0u32, 2], vec![1, 2]];
        let idt = Tensor::new(ids.clone(), &dev)?;
        let x = Tensor::randn(0f32, 1.0, (2, 1, inp), &dev)?;
        let got = layer
            .gather_forward(&x, &idt)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let plain = switch_base_from(merged);
        let want = plain
            .gather_forward(&x, &idt)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-4, "{g} vs {w}");
        }
        Ok(())
    }

    fn switch_base_from(w: Tensor) -> Arc<dyn QuantMethod> {
        Arc::new(
            UnquantLinear::new(QuantMethodConfig::Unquantized(hanzo_nn::Linear::new(
                w, None,
            )))
            .unwrap(),
        )
    }

    #[test]
    fn adapter_round_trips_in_the_served_layout() -> Result<()> {
        let dev = Device::Cpu;
        let spec = LoraSpec {
            rank: 2,
            alpha: 4.0,
            layers: 24..=25,
            attention: false,
            shared: false,
            routed: true,
        };
        let mut modules = BTreeMap::new();
        for l in 24..=25 {
            for p in ["gate_proj", "up_proj", "down_proj"] {
                modules.insert(
                    format!("layers.{l}.mlp.switch_mlp.{p}"),
                    rand_factors(Some(4), 2, 8, 6),
                );
            }
        }
        let adapter = Adapter { spec, modules };
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        adapter.save(dir.path(), "zen7-35b-a3b-bf16")?;
        let served = crate::models::zen7_adapters::LoadedSwitchLinearAdapter::load_safetensors(
            crate::models::zen7_adapters::SwitchLinearAdapterSpec {
                name: "t".into(),
                sku: "zen7".into(),
                safetensors_path: dir.path().join(ADAPTER_FILE),
                rank: 2,
                scale: 2.0,
                layers: 24..=25,
                num_experts: 4,
                parent_base_sha256: None,
                content_sha256: None,
            },
            &dev,
            DType::F32,
        )?;
        assert_eq!(served.module_count(), 6);
        let back = Adapter::load(dir.path(), &dev)?;
        assert_eq!(back.spec.rank, 2);
        assert_eq!(back.spec.scale(), 2.0);
        assert_eq!(back.spec.layers, 24..=25);
        assert_eq!(back.trainable_params(), adapter.trainable_params());
        let key = "layers.25.mlp.switch_mlp.down_proj";
        let (x, y) = (&adapter.modules[key].a, &back.modules[key].a);
        let want = x.as_tensor().to_dtype(DType::BF16)?.to_dtype(DType::F32)?;
        let d = (want - y.as_tensor())?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert_eq!(d, 0.0);
        Ok(())
    }
}
