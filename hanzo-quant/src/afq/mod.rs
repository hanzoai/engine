use std::{
    borrow::Cow,
    sync::{atomic::AtomicUsize, Arc},
};

use hanzo_ml::{DType, Device, Result, Tensor, D};
use hanzo_nn::Linear;

use crate::{
    IsqType, QuantMethod, QuantMethodConfig, QuantizeOntoGuard, QuantizedConfig, ShardedVarBuilder,
    UnquantLinear,
};

mod cpu_ops;
#[cfg(feature = "cuda")]
mod cuda_ops;
pub mod export;
#[cfg(feature = "metal")]
mod metal_hc_ops;
#[cfg(feature = "metal")]
mod metal_moe_ops;
pub mod ops;
#[cfg(all(test, feature = "metal"))]
mod ops_tests;
mod serde;
#[cfg(test)]
mod tests;

#[cfg(feature = "cuda")]
pub(crate) mod ffi;

/// Snapshot of AFQ packed expert bank registry counters.
pub fn afq_expert_bank_registry_stats() -> crate::resident_registry::RegistryStats {
    crate::resident_registry::RegistryStats::default()
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AfqBits {
    Two = 2,
    Three = 3,
    Four = 4,
    Six = 6,
    Eight = 8,
    Mxfp4 = 40,
}

impl TryFrom<usize> for AfqBits {
    type Error = hanzo_ml::Error;
    fn try_from(value: usize) -> Result<Self> {
        match value {
            2 => Ok(Self::Two),
            3 => Ok(Self::Three),
            4 => Ok(Self::Four),
            6 => Ok(Self::Six),
            8 => Ok(Self::Eight),
            40 => Ok(Self::Mxfp4),
            x => hanzo_ml::bail!("Invalid AFQ bits {x}."),
        }
    }
}

impl TryFrom<u8> for AfqBits {
    type Error = hanzo_ml::Error;
    fn try_from(value: u8) -> Result<Self> {
        Self::try_from(value as usize)
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum AfqGroupSize {
    Low = 32,
    #[default]
    Med = 64,
    High = 128,
}

impl TryFrom<usize> for AfqGroupSize {
    type Error = hanzo_ml::Error;
    fn try_from(value: usize) -> Result<Self> {
        match value {
            32 => Ok(Self::Low),
            64 => Ok(Self::Med),
            128 => Ok(Self::High),
            x => hanzo_ml::bail!("Invalid AFQ group size {x}."),
        }
    }
}

impl TryFrom<u8> for AfqGroupSize {
    type Error = hanzo_ml::Error;
    fn try_from(value: u8) -> Result<Self> {
        Self::try_from(value as usize)
    }
}

const MAX_CUDA_FWHT_BLOCK: usize = 8192;

fn cpu_fwht_blocks(
    data: &mut [f32],
    width: usize,
    block: usize,
    signs: Option<&[f32]>,
    inverse: bool,
) {
    let scale = 1.0f32 / (block as f32).sqrt();
    for row in data.chunks_exact_mut(width) {
        if !inverse {
            if let Some(s) = signs {
                for (v, &sv) in row.iter_mut().zip(s.iter()) {
                    *v *= sv;
                }
            }
        }
        for blk in row.chunks_exact_mut(block) {
            let mut stride = 1usize;
            while stride < block {
                let step = stride * 2;
                let mut base = 0usize;
                while base < block {
                    for j in 0..stride {
                        let a = blk[base + j];
                        let b = blk[base + j + stride];
                        blk[base + j] = a + b;
                        blk[base + j + stride] = a - b;
                    }
                    base += step;
                }
                stride = step;
            }
            for v in blk.iter_mut() {
                *v *= scale;
            }
        }
        if inverse {
            if let Some(s) = signs {
                for (v, &sv) in row.iter_mut().zip(s.iter()) {
                    *v *= sv;
                }
            }
        }
    }
}

pub(super) fn fwht_typed(
    x: &Tensor,
    block: usize,
    signs: &Tensor,
    inverse: bool,
    out_dtype: DType,
) -> Result<Tensor> {
    if block == 0 || !block.is_power_of_two() {
        hanzo_ml::bail!("Hadamard block size must be a power of two, got {block}");
    }
    let orig_shape = x.shape().clone();
    let last_dim = x.dim(D::Minus1)?;
    if last_dim == 0 || !last_dim.is_multiple_of(block) {
        hanzo_ml::bail!("fwht expects last dim ({last_dim}) divisible by block ({block})");
    }
    if (2..=MAX_CUDA_FWHT_BLOCK).contains(&block) {
        let xin = match x.dtype() {
            DType::F32 | DType::F16 | DType::BF16 => Cow::Borrowed(x),
            _ => Cow::Owned(x.to_dtype(DType::F32)?),
        };
        let out = hanzo_ml::quantized::hadamard_fwht(xin.as_ref(), Some(signs), block, inverse)?;
        return if out.dtype() != out_dtype {
            out.to_dtype(out_dtype)
        } else {
            Ok(out)
        };
    }
    let mut data = x.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let signs_vec = signs
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    if signs_vec.len() != last_dim {
        hanzo_ml::bail!(
            "fwht sign width ({}) does not match last dim ({last_dim})",
            signs_vec.len()
        );
    }
    cpu_fwht_blocks(&mut data, last_dim, block, Some(&signs_vec), inverse);
    let out = Tensor::from_vec(data, orig_shape, x.device())?;
    if out.dtype() != out_dtype {
        out.to_dtype(out_dtype)
    } else {
        Ok(out)
    }
}

#[derive(Clone, Copy)]
struct AfqLinearSpec {
    in_dim: usize,
    out_dim: usize,
    bits: usize,
    group_size: usize,
    hadamard_block: usize,
    bias: bool,
}

#[derive(Debug)]
pub struct AfqLayer {
    pub(super) w_q: Tensor,
    pub(super) scales: Tensor,
    pub(super) biases: Tensor,
    pub(super) bias: Option<Tensor>,
    pub(super) signs: Option<Tensor>,
    pub(super) hadamard_block: usize,
    pub(super) bits: AfqBits,
    pub(super) group_size: AfqGroupSize,
}

/// View of an AfqLayer's storage tensors, used by fused QKV/gate-up paths.
#[derive(Clone)]
pub struct AfqInner<'a> {
    pub w_q: &'a Tensor,
    pub scales: &'a Tensor,
    pub biases: &'a Tensor,
    pub bias: Option<&'a Tensor>,
    pub bits: AfqBits,
    pub group_size: AfqGroupSize,
}

impl QuantMethod for AfqLayer {
    fn new(method: QuantMethodConfig) -> Result<Self>
    where
        Self: Sized,
    {
        match method {
            QuantMethodConfig::Gguf { .. }
            | QuantMethodConfig::GptqAwq { .. }
            | QuantMethodConfig::Hqq { .. }
            | QuantMethodConfig::Dummy
            | QuantMethodConfig::FP8 { .. }
            | QuantMethodConfig::Bnb { .. }
            | QuantMethodConfig::BlockwiseFP8 { .. }
            | QuantMethodConfig::PerTensorFP8 { .. }
            | QuantMethodConfig::Unquantized(_)
            | QuantMethodConfig::MXFP4 { .. }
            | QuantMethodConfig::NVFP4 { .. } => unreachable!(),
            QuantMethodConfig::Afq {
                weight,
                bias,
                bits,
                group_size,
            } => {
                let (w_q, scales, biases) = ops::afq_quantize_op(&weight, group_size, bits)?;
                let mm_dtype = scales.dtype();
                let bias = bias
                    .map(|b| {
                        if b.dtype() == mm_dtype {
                            Ok(b)
                        } else {
                            b.to_dtype(mm_dtype)
                        }
                    })
                    .transpose()?;

                Ok(Self {
                    w_q,
                    scales,
                    biases,
                    bias,
                    signs: None,
                    hadamard_block: 0,
                    bits,
                    group_size,
                })
            }
        }
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        let w = ops::afq_dequantize_op(
            &self.w_q,
            &self.scales,
            &self.biases,
            self.group_size,
            self.bits,
        )?;
        if let Some(ref signs) = self.signs {
            fwht_typed(&w, self.hadamard_block, signs, true, w.dtype())
        } else {
            Ok(w)
        }
    }

    fn supports_single_expert_dequant(&self) -> bool {
        self.w_q.rank() == 3
    }

    fn dequantize_expert(&self, expert: usize) -> Result<hanzo_ml::Tensor> {
        if self.w_q.rank() != 3 {
            return self.dequantize_w()?.get(expert);
        }
        let idx = Tensor::new(&[expert as u32], self.w_q.device())?;
        let w_q_e = self.w_q.index_select(&idx, 0)?.squeeze(0)?;
        let sc_e = self.scales.index_select(&idx, 0)?.squeeze(0)?;
        let bi_e = self.biases.index_select(&idx, 0)?.squeeze(0)?;
        let w = ops::afq_dequantize_op(&w_q_e, &sc_e, &bi_e, self.group_size, self.bits)?;
        if let Some(ref signs) = self.signs {
            fwht_typed(&w, self.hadamard_block, signs, true, w.dtype())
        } else {
            Ok(w)
        }
    }

    fn forward_raw(&self, x: &Tensor) -> Result<Tensor> {
        let orig_dtype = x.dtype();
        let mm_dtype = self.scales.dtype();
        let x_mm: Cow<'_, Tensor> = if let Some(ref signs) = self.signs {
            Cow::Owned(fwht_typed(x, self.hadamard_block, signs, false, mm_dtype)?)
        } else if x.dtype() != mm_dtype {
            Cow::Owned(x.to_dtype(mm_dtype)?)
        } else {
            Cow::Borrowed(x)
        };

        let mut out = if self.w_q.rank() == 2 && x_mm.rank() > 2 {
            let k_in = x_mm.dim(D::Minus1)?;
            let mut out_dims = x_mm.dims()[..x_mm.rank() - 1].to_vec();
            let x_2d = x_mm.reshape(((), k_in))?;
            let out_2d = ops::afq_mm_op(
                &x_2d,
                &self.w_q,
                &self.scales,
                &self.biases,
                None,
                None,
                self.group_size,
                self.bits,
                true,
            )?;
            out_dims.push(out_2d.dim(D::Minus1)?);
            out_2d.reshape(out_dims)?
        } else {
            ops::afq_mm_op(
                x_mm.as_ref(),
                &self.w_q,
                &self.scales,
                &self.biases,
                None,
                None,
                self.group_size,
                self.bits,
                true,
            )?
        };

        if let Some(ref b) = self.bias {
            if b.dtype() == out.dtype() {
                out = out.broadcast_add(b)?;
            } else {
                out = out.broadcast_add(&b.to_dtype(out.dtype())?)?;
            }
        }
        if out.dtype() != orig_dtype {
            out.to_dtype(orig_dtype)
        } else {
            Ok(out)
        }
    }

    fn gather_forward_raw(&self, x: &Tensor, indices: &Tensor) -> Result<Tensor> {
        let orig_dtype = x.dtype();
        let mm_dtype = self.scales.dtype();
        let x_mm: Cow<'_, Tensor> = if let Some(ref signs) = self.signs {
            Cow::Owned(fwht_typed(x, self.hadamard_block, signs, false, mm_dtype)?)
        } else if x.dtype() != mm_dtype {
            Cow::Owned(x.to_dtype(mm_dtype)?)
        } else {
            Cow::Borrowed(x)
        };
        let out = ops::afq_mm_op(
            x_mm.as_ref(),
            &self.w_q,
            &self.scales,
            &self.biases,
            None,
            Some(indices),
            self.group_size,
            self.bits,
            true,
        )?;
        if out.dtype() != orig_dtype {
            out.to_dtype(orig_dtype)
        } else {
            Ok(out)
        }
    }

    fn quantized_act_type(&self) -> Option<DType> {
        None
    }

    fn afq_inner(&self) -> Option<crate::AfqInner<'_>> {
        if self.signs.is_some() {
            return None;
        }
        Some(crate::AfqInner {
            w_q: &self.w_q,
            scales: &self.scales,
            biases: &self.biases,
            bias: self.bias.as_ref(),
            bits: self.bits,
            group_size: self.group_size,
        })
    }

    fn add_delta_w(&self, delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        let dequant = self.dequantize_w()?;
        Ok(Arc::new(Self::new(QuantMethodConfig::Afq {
            weight: (dequant + delta)?,
            bias: self.bias.clone(),
            bits: self.bits,
            group_size: self.group_size,
        })?))
    }

    fn has_bias(&self) -> bool {
        self.bias.is_some()
    }

    fn dtype_and_device(&self) -> (DType, Device) {
        (self.scales.dtype(), self.scales.device().clone())
    }

    fn apply_isq(
        self: Arc<Self>,
        dtype: Option<IsqType>,
        device: Device,
        n_quantized: &AtomicUsize,
        imatrix_weight: Option<Vec<f32>>,
        guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        let w = self.dequantize_w()?;
        let unquant = Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
            Linear::new(w, self.bias.clone()),
        ))?);
        unquant.apply_isq(dtype, device, n_quantized, imatrix_weight, guard)
    }
}

impl AfqLayer {
    pub fn hadamard_block(&self) -> usize {
        self.hadamard_block
    }

    pub fn afq_linear_b(
        in_dim: usize,
        out_dim: usize,
        config: &QuantizedConfig,
        bias: bool,
        vb: ShardedVarBuilder,
    ) -> Result<Arc<dyn QuantMethod>> {
        if !matches!(config, QuantizedConfig::Afq { .. }) {
            hanzo_ml::bail!("Unexpected quantization config.")
        }
        let prefix = vb.prefix();
        let Some((bits, group_size)) = config
            .afq_at(&prefix)
            .filter(|_| vb.contains_tensor("scales"))
        else {
            let weight = vb.get_with_hints((out_dim, in_dim), "weight", Default::default())?;
            let bias = if bias {
                Some(vb.get((out_dim,), "bias")?)
            } else {
                None
            };
            return Ok(Arc::new(UnquantLinear::new(
                QuantMethodConfig::Unquantized(Linear::new(weight, bias)),
            )?));
        };
        let hadamard_block = config.afq_hadamard_block_at(&prefix).unwrap_or(0);

        Ok(Self::load_typed(
            AfqLinearSpec {
                in_dim,
                out_dim,
                bits,
                group_size,
                hadamard_block,
                bias,
            },
            vb,
        )?)
    }

    pub fn afq_embed(
        vocab_size: usize,
        hidden_size: usize,
        config: &QuantizedConfig,
        vb: ShardedVarBuilder,
    ) -> Result<Arc<Self>> {
        let prefix = vb.prefix();
        let Some((bits, group_size)) = config.afq_at(&prefix) else {
            hanzo_ml::bail!("AFQ embedding {} excluded from quantization recipe", prefix);
        };
        let hadamard_block = config.afq_hadamard_block_at(&prefix).unwrap_or(0);
        Self::load_typed(
            AfqLinearSpec {
                in_dim: hidden_size,
                out_dim: vocab_size,
                bits,
                group_size,
                hadamard_block,
                bias: false,
            },
            vb,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn afq_linear_typed(
        in_dim: usize,
        out_dim: usize,
        bits: usize,
        group_size: usize,
        bias: bool,
        vb: ShardedVarBuilder,
    ) -> Result<Arc<Self>> {
        Self::load_typed(
            AfqLinearSpec {
                in_dim,
                out_dim,
                bits,
                group_size,
                hadamard_block: 0,
                bias,
            },
            vb,
        )
    }

    fn load_typed(spec: AfqLinearSpec, vb: ShardedVarBuilder) -> Result<Arc<Self>> {
        let AfqLinearSpec {
            in_dim,
            out_dim,
            bits,
            group_size,
            hadamard_block,
            bias,
        } = spec;
        let w_q = vb.get_with_hints_dtype(
            (out_dim, in_dim * bits / 32),
            "weight",
            Default::default(),
            DType::U32,
        )?;
        let signs = if vb.contains_tensor("signs") {
            Some(vb.get_with_hints_dtype((in_dim,), "signs", Default::default(), DType::F32)?)
        } else {
            None
        };
        if signs.is_some() && hadamard_block == 0 {
            hanzo_ml::bail!(
                "AFQ layer {} carries Hadamard signs on disk while hadamard_block is 0",
                vb.prefix()
            );
        }
        if hadamard_block > 0 {
            if !hadamard_block.is_power_of_two() {
                hanzo_ml::bail!(
                    "AFQ layer {} has non-power-of-two hadamard_block {hadamard_block}",
                    vb.prefix()
                );
            }
            if !in_dim.is_multiple_of(hadamard_block) {
                hanzo_ml::bail!(
                    "AFQ layer {} input dim {in_dim} is not divisible by hadamard_block {hadamard_block}",
                    vb.prefix()
                );
            }
            if signs.is_none() {
                hanzo_ml::bail!(
                    "AFQ layer {} specifies hadamard_block {hadamard_block} without a signs tensor",
                    vb.prefix()
                );
            }
        }
        let (scales, biases) = if signs.is_some() {
            (
                vb.get_with_hints_dtype(
                    (out_dim, in_dim / group_size),
                    "scales",
                    Default::default(),
                    DType::F16,
                )?,
                vb.get_with_hints_dtype(
                    (out_dim, in_dim / group_size),
                    "biases",
                    Default::default(),
                    DType::F16,
                )?,
            )
        } else {
            (
                vb.get_with_hints((out_dim, in_dim / group_size), "scales", Default::default())?,
                vb.get_with_hints((out_dim, in_dim / group_size), "biases", Default::default())?,
            )
        };

        let mm_dtype = scales.dtype();
        let bias = if bias {
            let b = vb.get((out_dim,), "bias")?;
            Some(if b.dtype() == mm_dtype {
                b
            } else {
                b.to_dtype(mm_dtype)?
            })
        } else {
            None
        };

        Ok(Arc::new(Self {
            w_q,
            scales,
            bias,
            biases,
            signs,
            hadamard_block,
            bits: AfqBits::try_from(bits)?,
            group_size: AfqGroupSize::try_from(group_size)?,
        }))
    }

    /// Token embedding lookup directly from quantized rows (without dequantizing the full vocab).
    pub fn embed(&self, ids: &Tensor, out_dtype: DType) -> Result<Tensor> {
        let orig_dims = ids.dims().to_vec();
        let flat_ids = ids.flatten_all()?;
        let flat_ids = match flat_ids.dtype() {
            DType::U32 | DType::I64 => flat_ids,
            _ => flat_ids.to_dtype(DType::U32)?,
        };
        let w_sel = self.w_q.index_select(&flat_ids, 0)?;
        let s_sel = self.scales.index_select(&flat_ids, 0)?;
        let b_sel = self.biases.index_select(&flat_ids, 0)?;
        let deq = ops::afq_dequantize_op(&w_sel, &s_sel, &b_sel, self.group_size, self.bits)?;
        let emb = if let Some(ref signs) = self.signs {
            fwht_typed(&deq, self.hadamard_block, signs, true, out_dtype)?
        } else if deq.dtype() != out_dtype {
            deq.to_dtype(out_dtype)?
        } else {
            deq
        };
        let mut out_dims = orig_dims;
        out_dims.push(emb.dim(D::Minus1)?);
        emb.reshape(out_dims)
    }

    pub fn afq_packed_linear_b(
        num_local_experts: usize,
        in_dim: usize,
        out_dim: usize,
        config: &QuantizedConfig,
        bias: bool,
        vb: ShardedVarBuilder,
    ) -> Result<Arc<dyn QuantMethod>> {
        let Some((bits, group_size)) = config.afq_at(&vb.prefix()) else {
            hanzo_ml::bail!("{} is not an AFQ-quantized expert bank", vb.prefix())
        };

        let w_q = vb.get_with_hints_dtype(
            (num_local_experts, out_dim, in_dim * bits / 32),
            "weight",
            Default::default(),
            DType::U32,
        )?;
        let scales = vb.get_with_hints(
            (num_local_experts, out_dim, in_dim / group_size),
            "scales",
            Default::default(),
        )?;
        let biases = vb.get_with_hints(
            (num_local_experts, out_dim, in_dim / group_size),
            "biases",
            Default::default(),
        )?;

        let bias = if bias {
            Some(vb.get((num_local_experts, out_dim), "bias")?)
        } else {
            None
        };

        Ok(Arc::new(Self {
            w_q,
            scales,
            bias,
            biases,
            signs: None,
            hadamard_block: 0,
            bits: AfqBits::try_from(bits)?,
            group_size: AfqGroupSize::try_from(group_size)?,
        }))
    }

    pub fn from_parts(
        w_q: Tensor,
        scales: Tensor,
        biases: Tensor,
        bias: Option<Tensor>,
        bits: usize,
        group_size: usize,
    ) -> Result<Arc<Self>> {
        let zero_offset = |t: Tensor| -> Result<Tensor> {
            let t = t.contiguous()?;
            if t.layout().start_offset() == 0 {
                return Ok(t);
            }
            // Device-local copy resets start_offset to 0 without any CPU round-trip.
            t.copy()
        };
        Ok(Arc::new(Self {
            w_q: zero_offset(w_q)?,
            scales: zero_offset(scales)?,
            bias,
            biases: zero_offset(biases)?,
            signs: None,
            hadamard_block: 0,
            bits: AfqBits::try_from(bits)?,
            group_size: AfqGroupSize::try_from(group_size)?,
        }))
    }
}
