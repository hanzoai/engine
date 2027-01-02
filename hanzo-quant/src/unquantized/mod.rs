use std::{
    borrow::Cow,
    io::Cursor,
    sync::{atomic::AtomicUsize, Arc},
};

use byteorder::{LittleEndian, ReadBytesExt};
use hanzo_ml::{quantized::GgmlDType, DType, Device, DeviceLocation, Result, Tensor};
use hanzo_nn::Linear;

use crate::{
    generate_isq, generate_isq_imatrix,
    hqq::{HqqAxis, HqqBits, HqqConfig, HqqLayer, ISQ_HQQ_DEFAULT_OPT_STEPS, ISQ_HQQ_GROUP_SIZE},
    utils::{deserialize_tensor, serialize_tensor, version_is_compatible, UQFF_VERSION},
    AfqBits, AfqGroupSize, AfqLayer, FP8Linear, GgufMatMul, ImatrixLayerStats, IsqType,
    QuantMethod, QuantMethodConfig, QuantizeOntoGuard, QuantizedSerde, QuantizedSerdeType,
};

/// Maximum activation/output element budget per token tile inside [`grouped_moe_linear_tiled`].
/// Keeps every intermediate tensor strictly `<< i32::MAX` (`2,147,483,647`) and `<= 256 MiB` BF16.
const GROUPED_MOE_MAX_TILE_ELEMS: usize = 128_000_000;

/// Differentiable, zero-weight-copy grouped routed MoE projection (`y[slot] = x[row] @ w[e]^T`)
/// with bounded token-axis tiling.
///
/// Never materializes `[num_tokens * k, out_features, in_features]`. Instead, for each token tile
/// (bounded so `tile_slots * max(in_features, out_features) <= max_tile_elems`), routes are
/// grouped by active expert ID, multiplied against zero-copy `w.narrow(0, e, 1)` views, concatenated
/// once, and unpermuted via `index_select`. Every tensor op (`index_select`, `narrow`, `transpose`,
/// `matmul`, `cat`) has a full backward pass in `hanzo-ml`, preserving exact `dL/da` and `dL/dw`.
fn grouped_moe_linear_tiled(
    a_2d: &Tensor,
    w: &Tensor,
    indices_2d: &Tensor,
    in_slots: usize,
    max_tile_elems: usize,
) -> Result<Tensor> {
    let (_num_experts, out_features, in_features) = w.dims3()?;
    let (num_tokens, k) = indices_2d.dims2()?;
    let total_slots = num_tokens * k;
    let dev = a_2d.device();
    if total_slots == 0 {
        return Tensor::zeros((0, out_features), a_2d.dtype(), dev);
    }

    let elems_per_token = k.saturating_mul(in_features.max(out_features)).max(1);
    let tile_tokens = (max_tile_elems / elems_per_token).max(1);
    if num_tokens <= tile_tokens {
        return grouped_moe_linear_chunk(a_2d, w, indices_2d, in_slots);
    }

    let mut tiles = Vec::with_capacity(num_tokens.div_ceil(tile_tokens));
    let mut start = 0usize;
    while start < num_tokens {
        let len = (num_tokens - start).min(tile_tokens);
        let a_tile = if in_slots == 1 {
            a_2d.narrow(0, start, len)?
        } else {
            a_2d.narrow(0, start * k, len * k)?
        };
        let ids_tile = indices_2d.narrow(0, start, len)?;
        tiles.push(grouped_moe_linear_chunk(&a_tile, w, &ids_tile, in_slots)?);
        start += len;
    }
    if tiles.len() == 1 {
        Ok(tiles.pop().unwrap())
    } else {
        Tensor::cat(&tiles, 0)
    }
}

fn grouped_moe_linear_chunk(
    a_2d: &Tensor,
    w: &Tensor,
    indices_2d: &Tensor,
    in_slots: usize,
) -> Result<Tensor> {
    let (num_experts, out_features, _in_features) = w.dims3()?;
    let (num_tokens, k) = indices_2d.dims2()?;
    let total_slots = num_tokens * k;
    let dev = a_2d.device();
    if total_slots == 0 {
        return Tensor::zeros((0, out_features), a_2d.dtype(), dev);
    }

    let flat_ids = indices_2d
        .to_device(&Device::Cpu)?
        .to_dtype(DType::U32)?
        .flatten_all()?
        .to_vec1::<u32>()?;
    let mut by_expert: std::collections::BTreeMap<usize, Vec<u32>> =
        std::collections::BTreeMap::new();
    for (slot, &e) in flat_ids.iter().enumerate() {
        let eid = e as usize;
        if eid >= num_experts {
            hanzo_ml::bail!(
                "UnquantLinear::gather_forward: expert index {eid} out of bounds for num_experts={num_experts}"
            );
        }
        by_expert.entry(eid).or_default().push(slot as u32);
    }

    let work_dtype = a_2d.dtype();
    let w_work = if w.dtype() != work_dtype {
        w.to_dtype(work_dtype)?
    } else {
        w.clone()
    };

    let mut ys = Vec::with_capacity(by_expert.len());
    let mut inv_perm = vec![0u32; total_slots];
    let mut sorted_pos = 0u32;
    for (eid, out_slots) in by_expert {
        let rows_e = if in_slots == 1 {
            let tok_slots: Vec<u32> = out_slots.iter().map(|&s| s / k as u32).collect();
            let tok_pos = Tensor::from_vec(tok_slots, (out_slots.len(),), dev)?;
            a_2d.index_select(&tok_pos, 0)?
        } else {
            let out_pos = Tensor::from_vec(out_slots.clone(), (out_slots.len(),), dev)?;
            a_2d.index_select(&out_pos, 0)?
        };
        let w_e_t = w_work.narrow(0, eid, 1)?.squeeze(0)?.t()?;
        ys.push(rows_e.matmul(&w_e_t)?);
        for slot in out_slots {
            inv_perm[slot as usize] = sorted_pos;
            sorted_pos += 1;
        }
    }

    let stacked = if ys.len() == 1 {
        ys.pop().unwrap()
    } else {
        Tensor::cat(&ys, 0)?
    };
    let inv_perm_t = Tensor::from_vec(inv_perm, (total_slots,), dev)?;
    stacked.index_select(&inv_perm_t, 0)
}

#[derive(Debug)]
pub struct UnquantLinear {
    w: Tensor,
    b: Option<Tensor>,
    stats: Option<ImatrixLayerStats>,
}

impl QuantMethod for UnquantLinear {
    fn new(method: QuantMethodConfig) -> hanzo_ml::Result<Self>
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
            | QuantMethodConfig::Afq { .. }
            | QuantMethodConfig::MXFP4 { .. }
            | QuantMethodConfig::NVFP4 { .. } => unreachable!(),
            QuantMethodConfig::Unquantized(l) => Ok(Self {
                w: l.weight().clone(),
                b: l.bias().cloned(),
                stats: None,
            }),
        }
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        Ok(self.w.clone())
    }

    fn supports_single_expert_dequant(&self) -> bool {
        self.w.rank() == 3
    }

    fn dequantize_expert(&self, expert: usize) -> Result<Tensor> {
        self.w.get(expert)
    }

    fn forward_raw(&self, a: &Tensor) -> Result<Tensor> {
        // Align activation dtype to weight dtype when callers pass mixed precision
        // (e.g. BF16 hidden states into F32 GDN alpha/beta projections, or F32 GDN
        // prefill output into BF16 out_proj). Zero-cost when dtypes already match.
        let a_cast;
        let a = if a.dtype() != self.w.dtype() {
            a_cast = a.to_dtype(self.w.dtype())?;
            &a_cast
        } else {
            a
        };

        // Try custom GEMV for small-batch decode (batch_size <= MAX_GEMV_BATCH_SIZE)
        #[cfg(feature = "cuda")]
        if !a.track_op() && !self.w.track_op() && crate::gemv::should_use_gemv(a, &self.w) {
            return crate::gemv::gemv(a, &self.w, self.b.as_ref());
        }

        if let Some(stats) = &self.stats {
            stats.process(a)?;
        }

        // Flatten leading batch/sequence dimensions of `a` into a single 2D `[M, K]` GEMM against
        // `self.w [N, K]` instead of calling `self.w.broadcast_left(bsize)`.
        //
        // Broadcasting `self.w` by `bsize` both:
        // 1. Overflows CUDA's 32-bit element limit (`i32::MAX`) on large projections like
        //    `lm_head [248320, 2048]` whenever `bsize >= 5` (e.g. `10 * 248320 * 2048 =
        //    5,085,593,600 > 2,147,483,647`), and
        // 2. Forces degenerate B-way strided batched GEMMs instead of one coalesced 2D GEMM.
        let (a_mat, out_dims): (Tensor, Option<Vec<usize>>) = if self.w.rank() == 2 && a.rank() >= 3
        {
            let dims = a.dims();
            let k = dims[dims.len() - 1];
            let m: usize = dims[..dims.len() - 1].iter().product();
            let out_features = self.w.dim(0)?;
            let mut out_dims = dims.to_vec();
            out_dims[dims.len() - 1] = out_features;
            if m == 0 {
                return Tensor::zeros(out_dims, a.dtype(), a.device());
            }
            let a_2d = a.contiguous()?.reshape((m, k))?;
            (a_2d, Some(out_dims))
        } else {
            (a.clone(), None)
        };

        let y = match a_mat.device().location() {
            DeviceLocation::Cpu => {
                #[cfg(feature = "accelerate")]
                {
                    let original_dtype = a_mat.dtype();
                    let a_f32 = a_mat.to_dtype(DType::F32)?;
                    let w_f32 = self.w.t()?.to_dtype(DType::F32)?;
                    let res = a_f32.matmul(&w_f32)?;
                    let res = match self.b.as_ref() {
                        Some(b) => res.broadcast_add(&b.to_dtype(DType::F32)?)?,
                        None => res,
                    };
                    res.to_dtype(original_dtype)?
                }
                #[cfg(not(feature = "accelerate"))]
                {
                    let res = a_mat.matmul(&self.w.t()?)?;
                    match self.b.as_ref() {
                        Some(b) => res.broadcast_add(b)?,
                        None => res,
                    }
                }
            }
            _ => {
                let res = a_mat.matmul(&self.w.t()?)?;
                match self.b.as_ref() {
                    Some(b) => res.broadcast_add(b)?,
                    None => res,
                }
            }
        };

        match out_dims {
            Some(dims) => y.reshape(dims),
            None => Ok(y),
        }
    }

    fn gather_forward_raw(&self, a: &Tensor, indices: &Tensor) -> Result<Tensor> {
        // Weights are [num_experts, out_features, in_features].
        // Avoid materializing a `[total_routes, out_features, in_features]` weight gather buffer,
        // which overflows CUDA's 32-bit element limit (`i32::MAX = 2,147,483,647`) and wastes
        // >12 GiB VRAM on long-sequence 35B MoE prefill/QAT runs (e.g. `788*8*512*2048 = 6.61B`).
        let w = &self.w;
        let (_num_experts, out_features, in_features) = w.dims3()?;
        let out_dtype = a.dtype();
        let work_dtype = w.dtype();

        let (num_tokens, k, in_slots, out_shape): (usize, usize, usize, Vec<usize>) = match a.dims()
        {
            // Metal path: 5D input (b_size, seq_len, 1, 1, hidden_dim)
            &[b_size, seq_len, 1, 1, hidden_dim] => {
                if hidden_dim != in_features {
                    hanzo_ml::bail!(
                        "UnquantLinear::gather_forward: input hidden_dim {hidden_dim} != weight in_features {in_features}"
                    );
                }
                let (_b, _s, num_experts_per_tok) = indices.dims3()?;
                (
                    b_size * seq_len,
                    num_experts_per_tok,
                    1,
                    vec![b_size, seq_len, num_experts_per_tok, out_features],
                )
            }
            // CUDA/3D shared-input path: (num_tokens, 1, hidden_dim)
            &[num_tokens, 1, hidden_dim] => {
                if hidden_dim != in_features {
                    hanzo_ml::bail!(
                        "UnquantLinear::gather_forward: input hidden_dim {hidden_dim} != weight in_features {in_features}"
                    );
                }
                let (idx_tokens, num_experts_per_tok) = indices.dims2()?;
                if num_tokens != idx_tokens {
                    hanzo_ml::bail!(
                        "UnquantLinear::gather_forward: input tokens {num_tokens} != indices tokens {idx_tokens}"
                    );
                }
                (
                    num_tokens,
                    num_experts_per_tok,
                    1,
                    vec![num_tokens, num_experts_per_tok, out_features],
                )
            }
            // 3D per-route path: (num_tokens, num_experts_per_tok, hidden_dim)
            &[num_tokens, num_experts_per_tok, hidden_dim] => {
                if hidden_dim != in_features {
                    hanzo_ml::bail!(
                        "UnquantLinear::gather_forward: input hidden_dim {hidden_dim} != weight in_features {in_features}"
                    );
                }
                let (indices_num_tokens, indices_num_experts_per_tok) = indices.dims2()?;
                if num_tokens != indices_num_tokens
                    || num_experts_per_tok != indices_num_experts_per_tok
                {
                    hanzo_ml::bail!(
                        "UnquantLinear::gather_forward: input shape {:?} does not match indices shape {:?}",
                        a.dims(),
                        indices.dims()
                    );
                }
                (
                    num_tokens,
                    num_experts_per_tok,
                    num_experts_per_tok,
                    vec![num_tokens, num_experts_per_tok, out_features],
                )
            }
            dims => {
                hanzo_ml::bail!(
                    "UnquantLinear::gather_forward: unsupported input shape {:?}",
                    dims
                );
            }
        };

        let total_slots = num_tokens * k;
        if total_slots == 0 {
            return Tensor::zeros(out_shape, out_dtype, a.device());
        }

        let a_aligned = if a.dtype() != work_dtype {
            a.to_dtype(work_dtype)?
        } else {
            a.clone()
        };

        // Keep tiny non-autograd decode batches (e.g. 1..3 tokens) on the zero-host-sync direct
        // gather fast path so CUDA graph capture remains capture-clean, while routing all larger
        // prefill/training tensors through the differentiable, tiled per-expert grouped path.
        const DIRECT_GATHER_MAX_ELEMS: usize = 32_000_000;
        let direct_elems = total_slots
            .saturating_mul(out_features)
            .saturating_mul(in_features);
        let result = if !a_aligned.track_op()
            && !w.track_op()
            && direct_elems <= DIRECT_GATHER_MAX_ELEMS
        {
            let flat_indices = indices.reshape((total_slots,))?;
            let selected_w = w.index_select(&flat_indices, 0)?;
            let a_routes = if in_slots == 1 {
                a_aligned
                    .reshape((num_tokens, 1, in_features))?
                    .broadcast_as((num_tokens, k, in_features))?
                    .reshape((total_slots, in_features))?
            } else {
                a_aligned.reshape((total_slots, in_features))?
            };
            a_routes
                .unsqueeze(1)?
                .matmul(&selected_w.transpose(1, 2)?)?
                .squeeze(1)?
        } else {
            let a_2d = if in_slots == 1 {
                a_aligned.contiguous()?.reshape((num_tokens, in_features))?
            } else {
                a_aligned.contiguous()?.reshape((total_slots, in_features))?
            };
            let indices_2d = indices.reshape((num_tokens, k))?;
            grouped_moe_linear_tiled(&a_2d, w, &indices_2d, in_slots, GROUPED_MOE_MAX_TILE_ELEMS)?
        };

        let result = if result.dtype() != out_dtype {
            result.to_dtype(out_dtype)?
        } else {
            result
        };
        result.reshape(out_shape)
    }

    fn quantized_act_type(&self) -> Option<DType> {
        None
    }

    fn add_delta_w(&self, delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        Ok(Arc::new(Self {
            w: (&self.w + delta)?,
            b: self.b.clone(),
            stats: self.stats.clone(),
        }))
    }

    fn dtype_and_device(&self) -> (DType, hanzo_ml::Device) {
        (self.w.dtype(), self.w.device().clone())
    }

    fn apply_isq(
        self: Arc<Self>,
        dtype: Option<IsqType>,
        device: Device,
        n_quantized: &AtomicUsize,
        imatrix_weight: Option<Vec<f32>>,
        guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        match dtype {
            /*Some(IsqType::HQQ1 | IsqType::HQQ2 | IsqType::HQQ3 | */
            Some(IsqType::HQQ4 | IsqType::HQQ8) => {
                let _acquired_quantize_guard = guard.acquire(&device);
                if imatrix_weight.is_some() {
                    // TODO just warn?
                    hanzo_ml::bail!("HQQ does not support imatrix.");
                }

                n_quantized.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let bits = match dtype.unwrap() {
                    IsqType::HQQ8 => HqqBits::Eight,
                    IsqType::HQQ4 => HqqBits::Four,
                    // IsqType::HQQ3 => HqqBits::Three,
                    // IsqType::HQQ2 => HqqBits::Two,
                    // IsqType::HQQ1 => HqqBits::One,
                    _ => unreachable!(),
                };
                let cfg = HqqConfig {
                    bits,
                    group_size: ISQ_HQQ_GROUP_SIZE.try_into()?,
                    axis: HqqAxis::Zero,
                    optimization_steps: ISQ_HQQ_DEFAULT_OPT_STEPS,
                    round_zeros: false,
                    channel_wise: true,
                };
                let res = HqqLayer::quantize(&self.w.to_device(&device)?, &device, cfg)?;
                if let Some(bias) = &self.b {
                    let bias = bias
                        .to_device(&device)?
                        .to_dtype(res.dtype_and_device().0)?;
                    Ok(Arc::new(res.with_bias(bias)))
                } else {
                    Ok(Arc::new(res))
                }
            }
            Some(IsqType::AFQ2 | IsqType::AFQ3 | IsqType::AFQ4 | IsqType::AFQ6 | IsqType::AFQ8) => {
                let _acquired_quantize_guard = guard.acquire(&device);
                if imatrix_weight.is_some() {
                    // TODO just warn?
                    hanzo_ml::bail!("AFQ does not support imatrix.");
                }

                n_quantized.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let bits = match dtype.unwrap() {
                    IsqType::AFQ8 => AfqBits::Eight,
                    IsqType::AFQ6 => AfqBits::Six,
                    IsqType::AFQ4 => AfqBits::Four,
                    IsqType::AFQ3 => AfqBits::Three,
                    IsqType::AFQ2 => AfqBits::Two,
                    _ => unreachable!(),
                };

                Ok(Arc::new(AfqLayer::new(QuantMethodConfig::Afq {
                    weight: self.w.to_device(&device)?,
                    bias: self.b.as_ref().map(|b| b.to_device(&device).unwrap()),
                    bits,
                    group_size: AfqGroupSize::default(),
                })?))
            }
            Some(
                IsqType::Q2K
                | IsqType::Q3K
                | IsqType::Q4K
                | IsqType::Q4_0
                | IsqType::Q4_1
                | IsqType::Q5K
                | IsqType::Q5_0
                | IsqType::Q5_1
                | IsqType::Q6K
                | IsqType::Q8K
                | IsqType::Q8_0
                | IsqType::Q8_1,
            ) => {
                let dtype: GgmlDType = dtype.unwrap().try_into()?;
                let res = if let Some(imatrix_weight) = imatrix_weight {
                    generate_isq_imatrix!(self.w, imatrix_weight, device, dtype, n_quantized, guard)
                } else {
                    generate_isq!(self.w, device, dtype, n_quantized, guard)
                };
                Ok(Arc::new(GgufMatMul::new(QuantMethodConfig::Gguf {
                    q_weight: res,
                    b: self
                        .b
                        .as_ref()
                        .map(|b| b.to_dtype(DType::F32).unwrap().to_device(&device).unwrap()),
                })?))
            }
            Some(IsqType::F8E4M3) => {
                let _acquired_quantize_guard = guard.acquire(&device);
                if imatrix_weight.is_some() {
                    // TODO just warn?
                    hanzo_ml::bail!("F8E4M3 does not support imatrix.");
                }

                let w = self.w.to_device(&device)?;
                let b = if let Some(b) = &self.b {
                    Some(b.to_device(&device)?)
                } else {
                    None
                };
                Ok(Arc::new(FP8Linear::new(QuantMethodConfig::FP8 {
                    lin: Linear::new(w, b),
                    dtype: DType::F8E4M3,
                })?))
            }
            Some(IsqType::MXFP4) => {
                let _acquired_quantize_guard = guard.acquire(&device);
                if imatrix_weight.is_some() {
                    hanzo_ml::bail!("MXFP4 does not support imatrix.");
                }

                n_quantized.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let w = self.w.to_device(&device)?;
                let b = self.b.as_ref().map(|b| b.to_device(&device)).transpose()?;
                crate::MXFP4Layer::quantize(&w, b, &device)
            }
            Some(IsqType::F8Q8) => {
                let _acquired_quantize_guard = guard.acquire(&device);
                if imatrix_weight.is_some() {
                    hanzo_ml::bail!("F8Q8 does not support imatrix.");
                }

                let w = self.w.to_device(&device)?;
                let b = if let Some(b) = &self.b {
                    Some(b.to_device(&device)?)
                } else {
                    None
                };
                Ok(Arc::new(crate::F8Q8Linear::from_weight(&w, b)?))
            }
            None => {
                let _acquired_quantize_guard = guard.acquire(&device);
                // Ignore imatrix altogether

                let w = self.w.to_device(&device)?;
                let b = if let Some(b) = &self.b {
                    Some(b.to_device(&device)?)
                } else {
                    None
                };
                Ok(Arc::new(UnquantLinear::new(
                    QuantMethodConfig::Unquantized(Linear::new(w, b)),
                )?))
            }
        }
    }

    fn unquant_weight_bias(&self) -> Option<(Tensor, Option<Tensor>)> {
        Some((self.w.clone(), self.b.clone()))
    }

    fn begin_track_stats(&mut self) -> Result<()> {
        self.stats = Some(ImatrixLayerStats::new(&self.w, self.w.device())?);
        Ok(())
    }

    fn end_track_stats(&self) -> Result<Tensor> {
        if let Some(stats) = &self.stats {
            let imatrix = stats.compute_imatrix()?;
            stats.clear()?;
            Ok(imatrix)
        } else {
            hanzo_ml::bail!("`{}` does not support tracking stats.", self.name())
        }
    }
}

// Serialization structure:
//
// -----------------------
// UQFF version, u32, little endian
// -----------------------
// ISQ type (1 for unquantized), u8, little endian
// -----------------------
// Whether bias data is included, u8 boolean
// -----------------------
// Weight tensor data generated by `serialize_tensor`. Refer to its docs for layout.
// -----------------------
// [OPTIONAL] Bias tensor data generated by `serialize_tensor`. Refer to its docs for layout.
// -----------------------

impl QuantizedSerde for UnquantLinear {
    fn isq_serde_supported(&self) -> bool {
        true
    }
    fn name(&self) -> &'static str {
        "unquant-linear"
    }
    fn serialize(&self) -> Result<Cow<'_, [u8]>> {
        self.serialize_with_bias(self.b.clone())
    }
    fn serialize_with_bias(&self, bias: Option<Tensor>) -> Result<Cow<'_, [u8]>> {
        let mut buffer = Vec::new();

        // Version is always first!

        buffer.extend(&UQFF_VERSION.to_le_bytes());

        // ISQ type for unquant is 1
        buffer.push(QuantizedSerdeType::Unquant as u8);

        // Has bias
        buffer.push(bias.is_some() as u8);

        // Weight
        serialize_tensor(&mut buffer, &self.w)?;

        if let Some(bias) = &bias {
            // Bias
            serialize_tensor(&mut buffer, bias)?;
        }

        Ok(Cow::from(buffer))
    }

    fn deserialize(
        data: Cow<[u8]>,
        device: &Device,
        _comm: &Arc<crate::Comm>,
        guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>>
    where
        Self: Sized,
    {
        let mut buffer = Cursor::new(data);

        let version = buffer.read_u32::<LittleEndian>()?;
        if let Err(e) = version_is_compatible(version) {
            return Err(hanzo_ml::Error::wrap(e));
        }

        let isq_type = buffer.read_u8()? as usize;
        if isq_type != QuantizedSerdeType::Unquant as usize {
            hanzo_ml::bail!(
                "ISQ type ({isq_type}) doesn't match expected type {}",
                QuantizedSerdeType::Unquant as usize
            );
        }

        let has_bias = buffer.read_u8()? != 0;

        let _acquired_load_guard = guard.acquire(device);
        let w = deserialize_tensor(&mut buffer, device)?;

        let b = if has_bias {
            Some(deserialize_tensor(&mut buffer, device)?)
        } else {
            None
        };

        Ok(Arc::new(Self { w, b, stats: None }))
    }
    fn deserialize_ext_bias(
        data: Cow<[u8]>,
        device: &Device,
        guard: QuantizeOntoGuard,
    ) -> Result<(Arc<dyn QuantMethod>, Option<Tensor>)>
    where
        Self: Sized,
    {
        let mut buffer = Cursor::new(data);

        let version = buffer.read_u32::<LittleEndian>()?;
        if let Err(e) = version_is_compatible(version) {
            return Err(hanzo_ml::Error::wrap(e));
        }

        let isq_type = buffer.read_u8()? as usize;
        if isq_type != QuantizedSerdeType::Unquant as usize {
            hanzo_ml::bail!(
                "ISQ type ({isq_type}) doesn't match expected type {}",
                QuantizedSerdeType::Unquant as usize
            );
        }

        let has_bias = buffer.read_u8()? != 0;

        let _acquired_load_guard = guard.acquire(device);
        let w = deserialize_tensor(&mut buffer, device)?;

        let b = if has_bias {
            Some(deserialize_tensor(&mut buffer, device)?)
        } else {
            None
        };

        Ok((
            Arc::new(Self {
                w,
                b: None,
                stats: None,
            }),
            b,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_layer(device: &Device) -> Result<UnquantLinear> {
        let weight = Tensor::from_vec(
            vec![1f32, 0., 0., 0., 1., 0., 0., 0., 1., 1., 1., 1.],
            (2, 2, 3),
            device,
        )?;
        <UnquantLinear as QuantMethod>::new(QuantMethodConfig::Unquantized(Linear::new(
            weight, None,
        )))
    }

    #[test]
    fn gather_forward_expands_single_route_input() -> Result<()> {
        let device = Device::Cpu;
        let layer = test_layer(&device)?;
        let input = Tensor::from_vec(vec![1f32, 2., 3., 4., 5., 6.], (2, 1, 3), &device)?;
        let indices = Tensor::from_vec(vec![0u32, 1, 1, 0], (2, 2), &device)?;

        let output = layer.gather_forward(&input, &indices)?;

        assert_eq!(output.dims(), &[2, 2, 2]);
        assert_eq!(
            output.flatten_all()?.to_vec1::<f32>()?,
            &[1., 2., 3., 6., 6., 15., 4., 5.]
        );
        Ok(())
    }

    #[test]
    fn gather_forward_accepts_per_route_input() -> Result<()> {
        let device = Device::Cpu;
        let layer = test_layer(&device)?;
        let input = Tensor::from_vec(vec![1f32, 2., 3., 4., 5., 6.], (1, 2, 3), &device)?;
        let indices = Tensor::from_vec(vec![0u32, 1], (1, 2), &device)?;

        let output = layer.gather_forward(&input, &indices)?;

        assert_eq!(output.dims(), &[1, 2, 2]);
        assert_eq!(output.flatten_all()?.to_vec1::<f32>()?, &[1., 2., 6., 15.]);
        Ok(())
    }

    #[test]
    fn forward_aligns_mixed_bf16_and_f32_dtypes() -> Result<()> {
        let device = Device::Cpu;
        // BF16 activation into F32 weights (GDN in_proj_a / in_proj_b path).
        let w_f32 = Tensor::from_vec(vec![1f32, 2., 3., 4.], (2, 2), &device)?;
        let lin_f32 = UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(w_f32, None)))?;
        let x_bf16 = Tensor::from_vec(vec![2f32, 3.], (1, 1, 2), &device)?.to_dtype(DType::BF16)?;
        let out_f32 = lin_f32.forward(&x_bf16)?;
        assert_eq!(out_f32.dtype(), DType::F32);
        assert_eq!(out_f32.flatten_all()?.to_vec1::<f32>()?, &[8., 18.]);

        // F32 activation into BF16 weights (GDN prefill out_proj path).
        let w_bf16 =
            Tensor::from_vec(vec![1f32, 2., 3., 4.], (2, 2), &device)?.to_dtype(DType::BF16)?;
        let lin_bf16 =
            UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(w_bf16, None)))?;
        let x_f32 = Tensor::from_vec(vec![2f32, 3.], (1, 1, 2), &device)?;
        let out_bf16 = lin_bf16.forward(&x_f32)?;
        assert_eq!(out_bf16.dtype(), DType::BF16);
        assert_eq!(
            out_bf16
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?,
            &[8., 18.]
        );
        Ok(())
    }

    #[test]
    fn forward_flattens_3d_and_4d_batches_without_broadcasting_weight() -> Result<()> {
        let device = Device::Cpu;
        // Weight [4, 3] with and without bias [4], tested on 3D [10, 1, 3] (mirrors B=10 lm_head
        // decode that previously overflowed i32::MAX via w.broadcast_left(10)), non-contiguous
        // 3D, and 4D [2, 5, 2, 3].
        let w = Tensor::from_vec(
            vec![1f32, 2., 3., 4., 5., 6., -1., 0., 1., 2., -2., 0.5],
            (4, 3),
            &device,
        )?;
        let b = Tensor::from_vec(vec![0.5f32, -1.0, 2.0, 0.25], (4,), &device)?;

        let lin_no_bias =
            UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(w.clone(), None)))?;
        let lin_bias = UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(
            w.clone(),
            Some(b.clone()),
        )))?;

        // 3D [10, 1, 3]
        let x3_vals: Vec<f32> = (0..30).map(|i| (i as f32) * 0.25 - 1.5).collect();
        let x3 = Tensor::from_vec(x3_vals.clone(), (10, 1, 3), &device)?;
        let y3_nb = lin_no_bias.forward(&x3)?;
        let y3_b = lin_bias.forward(&x3)?;
        assert_eq!(y3_nb.dims(), &[10, 1, 4]);
        assert_eq!(y3_b.dims(), &[10, 1, 4]);

        let ref_2d = Tensor::from_vec(x3_vals, (10, 3), &device)?.matmul(&w.t()?)?;
        let ref_nb = ref_2d
            .reshape((10, 1, 4))?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let ref_b = ref_2d
            .broadcast_add(&b)?
            .reshape((10, 1, 4))?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(y3_nb.flatten_all()?.to_vec1::<f32>()?, ref_nb);
        assert_eq!(y3_b.flatten_all()?.to_vec1::<f32>()?, ref_b);

        // Non-contiguous 3D input (transposed [1, 10, 3] -> [10, 1, 3])
        let x3_nc = x3.reshape((1, 10, 3))?.transpose(0, 1)?;
        assert_eq!(
            lin_bias.forward(&x3_nc)?.flatten_all()?.to_vec1::<f32>()?,
            ref_b
        );

        // 4D [2, 5, 2, 3]
        let x4_vals: Vec<f32> = (0..60).map(|i| (i as f32) * 0.1 - 2.0).collect();
        let x4 = Tensor::from_vec(x4_vals.clone(), (2, 5, 2, 3), &device)?;
        let y4 = lin_bias.forward(&x4)?;
        assert_eq!(y4.dims(), &[2, 5, 2, 4]);
        let ref_4 = Tensor::from_vec(x4_vals, (20, 3), &device)?
            .matmul(&w.t()?)?
            .broadcast_add(&b)?
            .reshape((2, 5, 2, 4))?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(y4.flatten_all()?.to_vec1::<f32>()?, ref_4);
        Ok(())
    }

    fn reference_gather_forward(w: &Tensor, a: &Tensor, indices: &Tensor) -> Result<Tensor> {
        let (_e, out_features, in_features) = w.dims3()?;
        match a.dims() {
            &[b, s, 1, 1, h] => {
                let (_ib, _is, k) = indices.dims3()?;
                let flat_ids = indices.reshape((b * s * k,))?;
                let sel_w = w.index_select(&flat_ids, 0)?;
                let a_exp = a
                    .reshape((b * s, 1, h))?
                    .broadcast_as((b * s, k, h))?
                    .reshape((b * s * k, 1, h))?;
                a_exp
                    .matmul(&sel_w.transpose(1, 2)?)?
                    .squeeze(1)?
                    .reshape((b, s, k, out_features))
            }
            &[n, 1, h] => {
                let (_in, k) = indices.dims2()?;
                let flat_ids = indices.reshape((n * k,))?;
                let sel_w = w.index_select(&flat_ids, 0)?;
                let a_exp = a
                    .broadcast_as((n, k, h))?
                    .reshape((n * k, 1, h))?;
                a_exp
                    .matmul(&sel_w.transpose(1, 2)?)?
                    .squeeze(1)?
                    .reshape((n, k, out_features))
            }
            &[n, k, _h] => {
                let flat_ids = indices.reshape((n * k,))?;
                let sel_w = w.index_select(&flat_ids, 0)?;
                let a_flat = a.reshape((n * k, 1, in_features))?;
                a_flat
                    .matmul(&sel_w.transpose(1, 2)?)?
                    .squeeze(1)?
                    .reshape((n, k, out_features))
            }
            other => hanzo_ml::bail!("unexpected shape {other:?}"),
        }
    }

    #[test]
    fn grouped_gather_forward_matches_reference_all_shapes_and_tiling() -> Result<()> {
        let dev = Device::Cpu;
        let (e, out_f, in_f) = (6usize, 5usize, 4usize);
        let w_vals: Vec<f32> = (0..(e * out_f * in_f))
            .map(|i| ((i as f32) * 0.13 - 3.5).sin() * 0.5)
            .collect();
        let w = Tensor::from_vec(w_vals, (e, out_f, in_f), &dev)?;
        let layer = UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(w.clone(), None)))?;

        // 3D shared-input [11, 1, 4], k=3 with sparse & repeated expert hits
        let (n, k) = (11usize, 3usize);
        let a_vals: Vec<f32> = (0..(n * in_f))
            .map(|i| ((i as f32) * 0.27 - 1.1).cos())
            .collect();
        let idx_vals: Vec<u32> = (0..(n * k)).map(|i| ((i * 5 + 1) % e) as u32).collect();
        let a3_shared = Tensor::from_vec(a_vals.clone(), (n, 1, in_f), &dev)?;
        let idx2 = Tensor::from_vec(idx_vals.clone(), (n, k), &dev)?;

        // Force multi-tile execution (tile_tokens = 2) and compare against exact reference
        let a_2d = a3_shared.reshape((n, in_f))?;
        let tiled = grouped_moe_linear_tiled(&a_2d, &w, &idx2, 1, k * out_f * 2)?
            .reshape((n, k, out_f))?;
        let ref_3_shared = reference_gather_forward(&w, &a3_shared, &idx2)?;
        let diff_shared = (&tiled - &ref_3_shared)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff_shared < 1e-5, "tiled shared-input parity diff={diff_shared}");

        // 3D per-route [11, 3, 4]
        let a_route_vals: Vec<f32> = (0..(n * k * in_f))
            .map(|i| ((i as f32) * 0.19 + 0.4).sin())
            .collect();
        let a3_route = Tensor::from_vec(a_route_vals, (n, k, in_f), &dev)?;
        let tiled_route =
            grouped_moe_linear_tiled(&a3_route.reshape((n * k, in_f))?, &w, &idx2, k, k * out_f * 3)?
                .reshape((n, k, out_f))?;
        let ref_3_route = reference_gather_forward(&w, &a3_route, &idx2)?;
        let diff_route = (&tiled_route - &ref_3_route)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff_route < 1e-5, "tiled per-route parity diff={diff_route}");

        // 5D Metal layout [2, 4, 1, 1, 4], k=3
        let (b, s) = (2usize, 4usize);
        let a5 = Tensor::from_vec(a_vals[..(b * s * in_f)].to_vec(), (b, s, 1, 1, in_f), &dev)?;
        let idx3 = Tensor::from_vec(idx_vals[..(b * s * k)].to_vec(), (b, s, k), &dev)?;
        let got5 = layer.gather_forward(&a5, &idx3)?;
        let ref5 = reference_gather_forward(&w, &a5, &idx3)?;
        let diff5 = (&got5 - &ref5)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff5 < 1e-5, "5D gather parity diff={diff5}");

        // BF16 parity on 3D shared-input path
        let w_bf16 = w.to_dtype(DType::BF16)?;
        let a_bf16 = a3_shared.to_dtype(DType::BF16)?;
        let got_bf16 = grouped_moe_linear_tiled(
            &a_bf16.reshape((n, in_f))?,
            &w_bf16,
            &idx2,
            1,
            k * out_f * 2,
        )?
        .reshape((n, k, out_f))?
        .to_dtype(DType::F32)?;
        let ref_bf16 = reference_gather_forward(&w_bf16, &a_bf16, &idx2)?.to_dtype(DType::F32)?;
        let diff_bf16 = (&got_bf16 - &ref_bf16)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff_bf16 < 1e-3, "BF16 grouped gather parity diff={diff_bf16}");
        Ok(())
    }

    #[test]
    fn grouped_gather_preserves_exact_autograd_gradients_for_input_and_weight() -> Result<()> {
        let dev = Device::Cpu;
        let (e, out_f, in_f, n, k) = (5usize, 4usize, 3usize, 7usize, 2usize);
        let w_vals: Vec<f32> = (0..(e * out_f * in_f))
            .map(|i| ((i as f32) * 0.17 - 1.2).sin() * 0.4)
            .collect();
        let a_vals: Vec<f32> = (0..(n * in_f))
            .map(|i| ((i as f32) * 0.31 + 0.2).cos())
            .collect();
        let idx_vals: Vec<u32> = (0..(n * k)).map(|i| ((i * 3 + 1) % e) as u32).collect();
        let grad_w_vals: Vec<f32> = (0..(n * k * out_f))
            .map(|i| ((i as f32) * 0.23 - 0.5).sin())
            .collect();

        let idx = Tensor::from_vec(idx_vals, (n, k), &dev)?;
        let upstream = Tensor::from_vec(grad_w_vals, (n, k, out_f), &dev)?;

        // Autograd through grouped_moe_linear_tiled (via UnquantLinear::gather_forward_raw)
        let w_var = hanzo_ml::Var::from_vec(w_vals.clone(), (e, out_f, in_f), &dev)?;
        let a_var = hanzo_ml::Var::from_vec(a_vals.clone(), (n, 1, in_f), &dev)?;
        let layer = UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(
            w_var.as_tensor().clone(),
            None,
        )))?;
        let y_got = layer.gather_forward(a_var.as_tensor(), &idx)?;
        let loss_got = (&y_got * &upstream)?.sum_all()?;
        let grads_got = loss_got.backward()?;
        let da_got = grads_got
            .get(a_var.as_tensor())
            .expect("missing dL/da from grouped gather")
            .clone();
        let dw_got = grads_got
            .get(w_var.as_tensor())
            .expect("missing dL/dw from grouped gather")
            .clone();

        // Reference autograd through naive index_select
        let w_ref = hanzo_ml::Var::from_vec(w_vals, (e, out_f, in_f), &dev)?;
        let a_ref = hanzo_ml::Var::from_vec(a_vals, (n, 1, in_f), &dev)?;
        let y_ref = reference_gather_forward(w_ref.as_tensor(), a_ref.as_tensor(), &idx)?;
        let loss_ref = (&y_ref * &upstream)?.sum_all()?;
        let grads_ref = loss_ref.backward()?;
        let da_ref = grads_ref.get(a_ref.as_tensor()).expect("ref dL/da").clone();
        let dw_ref = grads_ref.get(w_ref.as_tensor()).expect("ref dL/dw").clone();

        let da_diff = (&da_got - &da_ref)?.abs()?.max_all()?.to_scalar::<f32>()?;
        let dw_diff = (&dw_got - &dw_ref)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(da_diff < 1e-5, "dL/da mismatch: {da_diff}");
        assert!(dw_diff < 1e-5, "dL/dw mismatch: {dw_diff}");
        Ok(())
    }

    #[test]
    fn grouped_gather_bounds_zen7_scale_below_cuda_i32_limit() {
        // Exact failing Zen 7 v3h stage2 dimensions: seq_len=788 (and max cached seq_len=1145),
        // k=8, out_features=512, in_features=2048.
        let cuda_i32_max: usize = i32::MAX as usize;
        for seq_len in [788usize, 1145usize, 4096usize] {
            let (k, out_f, in_f) = (8usize, 512usize, 2048usize);
            let old_gather_elems = seq_len * k * out_f * in_f;
            assert!(old_gather_elems > cuda_i32_max);

            let elems_per_token = k * in_f.max(out_f);
            let tile_tokens = (GROUPED_MOE_MAX_TILE_ELEMS / elems_per_token).max(1);
            let peak_tile_tokens = seq_len.min(tile_tokens);
            let peak_act_elems = peak_tile_tokens * k * in_f.max(out_f);
            let single_expert_w_elems = out_f * in_f;
            assert!(peak_act_elems <= GROUPED_MOE_MAX_TILE_ELEMS);
            assert!(peak_act_elems < cuda_i32_max / 16);
            assert!(single_expert_w_elems < cuda_i32_max / 1024);
        }
    }
}
