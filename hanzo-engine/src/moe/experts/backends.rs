use hanzo_ml::{DType, Device, Result, Tensor, D};
use hanzo_nn::Linear;
use hanzo_quant::{
    apply_immediate_isq, should_apply_immediate_isq, DummyLayer, DummyLayerInfo, FusedExperts,
    PackedExperts, QuantMethod, QuantMethodConfig, QuantizedConfig, ShardedVarBuilder,
    UnquantLinear,
};
use std::sync::Arc;

#[cfg(any(feature = "cuda", feature = "metal", feature = "rocm"))]
use crate::layers::Activation;

use super::checkpoint::ExpertCheckpoint;
use super::config::{ExpertProj, MoEExpertsConfig};
#[cfg(feature = "cuda")]
use super::forward::MoECudaFastPath;
use super::forward::{MoEForward, MoEForwardConfig};

/// Canonical stacked expert weights, ENK [E, N, K] = [E, out, in]. The raw backends (Fused,
/// Cutile) hold exactly this; nothing else stores a layout.
pub(super) struct StackedExpertWeights {
    pub(super) gate_up: Tensor,
    pub(super) down: Tensor,
    /// Intermediate size (after sharding) = gate_up.dim(1) / 2.
    pub(super) w_size_n: usize,
}

pub(super) struct FusedExpertsWeights {
    pub(super) w: StackedExpertWeights,
}

#[cfg(feature = "cutile")]
pub(super) struct CutileExpertsWeights {
    pub(super) w: StackedExpertWeights,
}

/// Gather-based experts (Metal / ISQ / pre-quantized).
pub(super) struct FastExpertsWeights {
    pub(super) fused_gate_proj: Arc<dyn QuantMethod>,
    pub(super) fused_up_proj: Arc<dyn QuantMethod>,
    pub(super) fused_down_proj: Arc<dyn QuantMethod>,
    /// Sharded across ranks (partial sums needing an all-reduce) vs replicated.
    pub(super) sharded: bool,
}

/// Loop-based experts (quantized fallback).
pub(super) struct SlowExpertsWeights {
    pub(super) experts: PackedExperts,
}

impl StackedExpertWeights {
    pub(super) fn from_checkpoint(ckpt: &ExpertCheckpoint) -> Result<StackedExpertWeights> {
        let (gate_up, down) = ckpt.stacked_enk()?;
        let w_size_n = gate_up.dim(1)? / 2;
        Ok(StackedExpertWeights {
            gate_up,
            down,
            w_size_n,
        })
    }
}

#[cfg(feature = "cutile")]
impl CutileExpertsWeights {
    pub(super) fn from_checkpoint(ckpt: &ExpertCheckpoint) -> Result<CutileExpertsWeights> {
        let w = StackedExpertWeights::from_checkpoint(ckpt)?;
        hanzo_quant::cutile::register_moe_shape(
            w.gate_up.clone(),
            w.down.clone(),
            ckpt.cfg.num_experts,
            ckpt.cfg.num_experts_per_tok,
        );
        Ok(CutileExpertsWeights { w })
    }
}

/// Whether the checkpoint actually ships pre-quantized expert tensors. FP8 configs sometimes ship
/// unquantized expert weights; the scale tensors are the tell.
pub(super) fn experts_are_prequantized(
    config: &Option<QuantizedConfig>,
    experts_vb: &ShardedVarBuilder,
) -> bool {
    match config {
        None => false,
        Some(QuantizedConfig::Fp8 { .. }) => {
            experts_vb.contains_tensor("gate_up_proj.weight_scale_inv")
                || experts_vb
                    .pp("0")
                    .contains_tensor("gate_proj.weight_scale_inv")
        }
        Some(QuantizedConfig::Afq { .. } | QuantizedConfig::MXFP4 {}) => true,
        Some(_) => false,
    }
}

impl FastExpertsWeights {
    /// Load unquantized (or UQFF-placeholder) expert weights sequentially per projection
    /// (`gate`, `up`, `down`), applying immediate ISQ to each projection before reading the next
    /// to reduce peak RAM/VRAM during MoE checkpoint loading.
    pub(super) fn load_unquantized(
        cfg: &MoEExpertsConfig,
        experts_vb: ShardedVarBuilder,
        comm: &Arc<hanzo_quant::Comm>,
    ) -> Result<FastExpertsWeights> {
        let combined = experts_vb.contains_tensor("gate_up_proj");
        let per_expert = !combined && experts_vb.pp("0").contains_tensor("gate_proj.weight");

        // UQFF loading: experts have no real tensors yet, create dummy layers that will be
        // replaced during deserialization.
        if !combined && !per_expert {
            let expert0_vb = experts_vb.pp("0");
            let is_uqff_dummy =
                hanzo_quant::safetensors::is_uqff_dummy_tensor(&experts_vb, "gate_up_proj")
                    || hanzo_quant::safetensors::is_uqff_dummy_tensor(
                        &experts_vb,
                        "gate_up_proj.weight",
                    )
                    || hanzo_quant::safetensors::is_uqff_dummy_tensor(
                        &expert0_vb,
                        "gate_proj.weight",
                    );
            if !is_uqff_dummy {
                hanzo_ml::bail!(
                    "Missing required expert weights at prefix `{}`: expected `gate_up_proj` or `0.gate_proj.weight`. Dummy layers are only allowed for tensors intentionally omitted while loading UQFF artifacts.",
                    experts_vb.prefix()
                );
            }
            let dummy = |context: &str| -> Result<Arc<dyn QuantMethod>> {
                Ok(Arc::new(DummyLayer::placeholder(DummyLayerInfo {
                    context: context.to_string(),
                    prefix: expert0_vb.prefix(),
                    missing_tensors: vec!["gate_proj.weight".to_string()],
                })))
            };
            return Ok(FastExpertsWeights {
                fused_gate_proj: dummy("fused_experts_gate_proj")?,
                fused_up_proj: dummy("fused_experts_up_proj")?,
                fused_down_proj: dummy("fused_experts_down_proj")?,
                sharded: false,
            });
        }

        // ISQ predicates match source names, so the predicate VBs follow the on-disk layout.
        let (vb_gate, vb_up, vb_down) = if combined {
            let gate_up = experts_vb.pp("gate_up_proj");
            (gate_up.clone(), gate_up, experts_vb.pp("down_proj"))
        } else {
            let expert0 = experts_vb.pp("0");
            (
                expert0.pp("gate_proj"),
                expert0.pp("up_proj"),
                expert0.pp("down_proj"),
            )
        };

        // When immediate ISQ is active, read directly on CPU to avoid creating large GPU buffers
        // that will be immediately copied back to CPU for quantization (critical on unified
        // memory systems like Metal).
        let isq = should_apply_immediate_isq(&vb_gate)
            || should_apply_immediate_isq(&vb_up)
            || should_apply_immediate_isq(&vb_down);
        let read_vb = if isq && !experts_vb.device().is_cpu() {
            experts_vb.clone().set_device(Device::Cpu)
        } else {
            experts_vb.clone()
        };

        let wrap = |w: Tensor| -> Result<Arc<dyn QuantMethod>> {
            Ok(Arc::new(UnquantLinear::new(
                QuantMethodConfig::Unquantized(Linear::new(w, None)),
            )?))
        };
        let checkpoint = ExpertCheckpoint::new(cfg, read_vb, comm);
        let load = |proj: ExpertProj, vb: ShardedVarBuilder| -> Result<Arc<dyn QuantMethod>> {
            let mut w = checkpoint.stacked_proj(proj)?;
            if !should_apply_immediate_isq(&vb) && !w.device().same_device(vb.device()) {
                w = w.to_device(vb.device())?;
            }
            apply_immediate_isq(wrap(w)?, vb)
        };

        // Load and ISQ each projection sequentially so only one unquantized projection tensor is
        // materialized in memory at a time.
        let fused_gate_proj = load(ExpertProj::Gate, vb_gate)?;
        let fused_up_proj = load(ExpertProj::Up, vb_up)?;
        let fused_down_proj = load(ExpertProj::Down, vb_down)?;

        Ok(FastExpertsWeights {
            fused_gate_proj,
            fused_up_proj,
            fused_down_proj,
            sharded: comm.world_size() > 1,
        })
    }
}

impl FastExpertsWeights {
    /// Standard tree (`experts.*`). `FusedExperts::new` auto-detects per-expert vs combined and
    /// handles pre-quantized weights.
    pub(super) fn load_fused(
        cfg: &MoEExpertsConfig,
        vb: ShardedVarBuilder,
        quantization_config: &Option<QuantizedConfig>,
    ) -> Result<FastExpertsWeights> {
        let FusedExperts {
            fused_gate_proj,
            fused_up_proj,
            fused_down_proj,
        } = FusedExperts::new(
            cfg.hidden_size,
            cfg.moe_intermediate_size,
            cfg.num_experts,
            quantization_config,
            vb,
        )?;
        Ok(FastExpertsWeights {
            fused_gate_proj,
            fused_up_proj,
            fused_down_proj,
            sharded: false,
        })
    }
}

impl FastExpertsWeights {
    pub(super) fn forward_impl(
        &self,
        forward: &MoEForward,
        config: MoEForwardConfig,
    ) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if let Some(result) = self.forward_cuda(forward, config)? {
            return Ok(result);
        }

        #[cfg(feature = "metal")]
        if let Some(result) = self.forward_metal(forward, config)? {
            return Ok(result);
        }

        #[cfg(feature = "rocm")]
        if let Some(result) = self.forward_rocm(forward, config)? {
            return Ok(result);
        }

        self.forward_gather(forward, config)
    }

    /// Native Apple Metal fused indexed sparse MoE fast path (both MLX affine Q4_G64 and dense
    /// F32/F16/BF16). Returns `Ok(Some)` when handled natively or `Ok(None)` to fall back to
    /// `forward_gather`.
    #[cfg(feature = "metal")]
    pub(super) fn forward_metal(
        &self,
        forward: &MoEForward,
        config: MoEForwardConfig,
    ) -> Result<Option<Tensor>> {
        use crate::metal::moe::{
            metal_indexed_moe_available, MetalIndexedMoeConfig, MetalIndexedMoeDispatch,
        };

        if !forward.xs.device().is_metal() || !metal_indexed_moe_available() {
            return Ok(None);
        }
        if !matches!(config.act, Activation::Silu | Activation::Swish) {
            return Ok(None);
        }

        if let (Some(gate_afq), Some(up_afq), Some(down_afq)) = (
            self.fused_gate_proj.afq_inner(),
            self.fused_up_proj.afq_inner(),
            self.fused_down_proj.afq_inner(),
        ) {
            if gate_afq.w_q.rank() == 3 {
                let inter_dim = gate_afq.w_q.dim(1)?;
                let moe_cfg = MetalIndexedMoeConfig::new(
                    config.num_experts,
                    config.num_experts_per_tok,
                    forward.shape.hidden_dim,
                    inter_dim,
                )
                .with_swiglu_limit(config.swiglu_limit);
                if let Ok(dispatch) = MetalIndexedMoeDispatch::new(moe_cfg) {
                    if let Some(out) = dispatch.try_forward_q4_group64(
                        forward.xs_flat,
                        &gate_afq,
                        &up_afq,
                        &down_afq,
                        forward.topk_ids,
                        forward.topk_weights,
                    )? {
                        return if out.dtype() == forward.original_dtype {
                            Ok(Some(out))
                        } else {
                            Ok(Some(out.to_dtype(forward.original_dtype)?))
                        };
                    }
                }
            }
        }

        if let (Some((gate_w, None)), Some((up_w, None)), Some((down_w, None))) = (
            self.fused_gate_proj.unquant_weight_bias(),
            self.fused_up_proj.unquant_weight_bias(),
            self.fused_down_proj.unquant_weight_bias(),
        ) {
            if gate_w.rank() == 3 {
                let inter_dim = gate_w.dim(1)?;
                let moe_cfg = MetalIndexedMoeConfig::new(
                    config.num_experts,
                    config.num_experts_per_tok,
                    forward.shape.hidden_dim,
                    inter_dim,
                )
                .with_swiglu_limit(config.swiglu_limit);
                if let Ok(dispatch) = MetalIndexedMoeDispatch::new(moe_cfg) {
                    if let Some(out) = dispatch.try_forward_unquantized(
                        forward.xs_flat,
                        &gate_w,
                        &up_w,
                        &down_w,
                        forward.topk_ids,
                        forward.topk_weights,
                    )? {
                        return if out.dtype() == forward.original_dtype {
                            Ok(Some(out))
                        } else {
                            Ok(Some(out.to_dtype(forward.original_dtype)?))
                        };
                    }
                }
            }
        }

        Ok(None)
    }

    /// Native AMD ROCm fused indexed sparse MoE fast path (both MLX affine Q4_G64 and dense
    /// F32/F16/BF16, wavefront-32 on RDNA3/3.5 `gfx1151` and wavefront-64 on CDNA). Returns
    /// `Ok(Some)` when handled natively or `Ok(None)` to fall back to `forward_gather`.
    #[cfg(feature = "rocm")]
    pub(super) fn forward_rocm(
        &self,
        forward: &MoEForward,
        config: MoEForwardConfig,
    ) -> Result<Option<Tensor>> {
        use crate::rocm::device_info::rocm_device_info;
        use crate::rocm::moe::{
            rocm_indexed_moe_available, RocmIndexedMoeConfig, RocmIndexedMoeDispatch,
            ROCM_INDEXED_MOE_WAVEFRONT_RDNA,
        };

        if !forward.xs.device().is_rocm() || !rocm_indexed_moe_available() {
            return Ok(None);
        }
        if !matches!(config.act, Activation::Silu | Activation::Swish) {
            return Ok(None);
        }

        let wavefront_size = rocm_device_info(forward.xs.device())
            .map(|info| info.wavefront_size as usize)
            .unwrap_or(ROCM_INDEXED_MOE_WAVEFRONT_RDNA);

        if let (Some(gate_afq), Some(up_afq), Some(down_afq)) = (
            self.fused_gate_proj.afq_inner(),
            self.fused_up_proj.afq_inner(),
            self.fused_down_proj.afq_inner(),
        ) {
            if gate_afq.w_q.rank() == 3 {
                let inter_dim = gate_afq.w_q.dim(1)?;
                let moe_cfg = RocmIndexedMoeConfig::new(
                    config.num_experts,
                    config.num_experts_per_tok,
                    forward.shape.hidden_dim,
                    inter_dim,
                )
                .with_swiglu_limit(config.swiglu_limit)
                .with_wavefront_size(wavefront_size);
                if let Ok(dispatch) = RocmIndexedMoeDispatch::new(moe_cfg) {
                    if let Some(out) = dispatch.try_forward_q4_group64(
                        forward.xs_flat,
                        &gate_afq,
                        &up_afq,
                        &down_afq,
                        forward.topk_ids,
                        forward.topk_weights,
                    )? {
                        return if out.dtype() == forward.original_dtype {
                            Ok(Some(out))
                        } else {
                            Ok(Some(out.to_dtype(forward.original_dtype)?))
                        };
                    }
                }
            }
        }

        if let (Some((gate_w, None)), Some((up_w, None)), Some((down_w, None))) = (
            self.fused_gate_proj.unquant_weight_bias(),
            self.fused_up_proj.unquant_weight_bias(),
            self.fused_down_proj.unquant_weight_bias(),
        ) {
            if gate_w.rank() == 3 {
                let inter_dim = gate_w.dim(1)?;
                let moe_cfg = RocmIndexedMoeConfig::new(
                    config.num_experts,
                    config.num_experts_per_tok,
                    forward.shape.hidden_dim,
                    inter_dim,
                )
                .with_swiglu_limit(config.swiglu_limit)
                .with_wavefront_size(wavefront_size);
                if let Ok(dispatch) = RocmIndexedMoeDispatch::new(moe_cfg) {
                    if let Some(out) = dispatch.try_forward_unquantized(
                        forward.xs_flat,
                        &gate_w,
                        &up_w,
                        &down_w,
                        forward.topk_ids,
                        forward.topk_weights,
                    )? {
                        return if out.dtype() == forward.original_dtype {
                            Ok(Some(out))
                        } else {
                            Ok(Some(out.to_dtype(forward.original_dtype)?))
                        };
                    }
                }
            }
        }

        Ok(None)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn select_cuda_fast_path(forward: &MoEForward) -> Option<MoECudaFastPath> {
        if !forward.xs.device().is_cuda() {
            return None;
        }

        if forward.shape.phase.is_prefill() {
            (forward.shape.num_tokens >= crate::moe::grouped::resolve_moe_stacked_threshold())
                .then_some(MoECudaFastPath::GroupedPrefill)
        } else {
            Some(MoECudaFastPath::Decode)
        }
    }

    #[cfg(feature = "cuda")]
    pub(super) fn forward_cuda(
        &self,
        forward: &MoEForward,
        config: MoEForwardConfig,
    ) -> Result<Option<Tensor>> {
        match Self::select_cuda_fast_path(forward) {
            Some(MoECudaFastPath::Decode) => self
                .forward_decode(forward, config)
                .map_err(|err| err.context("moe experts fast decode")),
            Some(MoECudaFastPath::GroupedPrefill) => self
                .forward_grouped(forward, config)
                .map_err(|err| err.context("moe experts fast grouped")),
            None => Ok(None),
        }
    }

    pub(super) fn forward_gather(
        &self,
        forward: &MoEForward,
        config: MoEForwardConfig,
    ) -> Result<Tensor> {
        let ys = if !forward.xs.device().is_metal() {
            let xs =
                forward
                    .xs_flat
                    .reshape((forward.shape.num_tokens, 1, forward.shape.hidden_dim))?;
            let gate = self.fused_gate_proj.gather_forward(&xs, forward.topk_ids)?;
            let up = self.fused_up_proj.gather_forward(&xs, forward.topk_ids)?;
            let (gate, up) = crate::ops::swiglu_clamp(&gate, &up, config.swiglu_limit)?;
            self.fused_down_proj
                .gather_forward(&(up * gate.apply(&config.act)?)?, forward.topk_ids)?
        } else {
            let xs = forward.xs.reshape((
                forward.shape.batch_size,
                forward.shape.seq_len,
                1,
                1,
                forward.shape.hidden_dim,
            ))?;
            let indices = forward.topk_ids.reshape((
                forward.shape.batch_size,
                forward.shape.seq_len,
                config.num_experts_per_tok,
            ))?;
            let gate = self.fused_gate_proj.gather_forward(&xs, &indices)?;
            let up = self.fused_up_proj.gather_forward(&xs, &indices)?;
            let (gate, up) = crate::ops::swiglu_clamp(&gate, &up, config.swiglu_limit)?;
            let xs = self
                .fused_down_proj
                .gather_forward(&(up * gate.apply(&config.act)?)?, &indices)?;
            xs.squeeze(D::Minus2)?.reshape((
                forward.shape.num_tokens,
                config.num_experts_per_tok,
                forward.shape.hidden_dim,
            ))?
        };

        ys.to_dtype(DType::F32)?
            .broadcast_mul(&forward.topk_weights.unsqueeze(D::Minus1)?)?
            .sum(D::Minus2)?
            .to_dtype(forward.original_dtype)
    }

    /// Fused MoE decode path for CUDA. Returns Ok(Some) on success, Ok(None) to fall back.
    #[cfg(feature = "cuda")]
    pub(super) fn forward_decode(
        &self,
        forward: &MoEForward,
        config: MoEForwardConfig,
    ) -> Result<Option<Tensor>> {
        use hanzo_ml::cuda::cudarc::driver::DevicePtr;

        // The fused decode kernel applies the activation in-kernel and can't clamp gate/up; defer to
        // the split gather path when a SwiGLU limit is set.
        if config.swiglu_limit.is_some() {
            return Ok(None);
        }

        let dev = forward.xs_flat.device().as_cuda_device()?;

        // Get QTensors - bail to fallback if not quantized
        let gate_qt = match self.fused_gate_proj.get_qtensor() {
            Some(qt) => qt,
            None => return Ok(None),
        };
        let up_qt = match self.fused_up_proj.get_qtensor() {
            Some(qt) => qt,
            None => return Ok(None),
        };
        let down_qt = match self.fused_down_proj.get_qtensor() {
            Some(qt) => qt,
            None => return Ok(None),
        };

        // Get topk_ids as contiguous u32 CudaSlice
        let topk_ids_flat = forward.topk_ids.flatten_all()?.contiguous()?;
        let (ti_storage, ti_layout) = topk_ids_flat.storage_and_layout();
        let ti_cuda = match &*ti_storage {
            hanzo_ml::Storage::Cuda(c) => c,
            _ => return Ok(None),
        };
        let ti_u32_slice = ti_cuda.as_cuda_slice::<u32>()?;
        assert!(ti_layout.start_offset() == 0, "expected contiguous tensor");

        // Get topk_weights as contiguous f32 CudaSlice
        let tw_f32 = forward
            .topk_weights
            .flatten_all()?
            .to_dtype(DType::F32)?
            .contiguous()?;
        let (tw_storage, tw_layout) = tw_f32.storage_and_layout();
        let tw_cuda = match &*tw_storage {
            hanzo_ml::Storage::Cuda(c) => c,
            _ => return Ok(None),
        };
        let tw_slice = tw_cuda.as_cuda_slice::<f32>()?;
        let tw_ptr = tw_slice
            .slice(tw_layout.start_offset()..)
            .device_ptr(tw_slice.stream())
            .0 as *const f32;

        // Map activation to CUDA kernel act_type
        let act_type = match config.act {
            Activation::GeluPytorchTanh => hanzo_quant::ACT_GELU_PYTORCH_TANH,
            Activation::Silu | Activation::Swish => hanzo_quant::ACT_SILU,
            _ => return Ok(None), // Fall back for unsupported activations
        };

        // SAFETY: tw_ptr is a valid device pointer obtained from the topk_weights tensor above.
        let result = unsafe {
            hanzo_quant::indexed_moe_fused_decode(
                gate_qt,
                up_qt,
                down_qt,
                forward.xs_flat,
                ti_u32_slice,
                tw_ptr,
                forward.shape.num_tokens,
                config.num_experts_per_tok,
                act_type,
                dev,
            )?
        };

        Ok(Some(result.to_dtype(forward.original_dtype)?))
    }

    /// Grouped MoE forward for CUDA prefill. Returns Ok(Some) on success, Ok(None) to fall back.
    #[cfg(feature = "cuda")]
    pub(super) fn forward_grouped(
        &self,
        forward: &MoEForward,
        config: MoEForwardConfig,
    ) -> Result<Option<Tensor>> {
        // The grouped GLU kernel applies the activation in-kernel and can't clamp gate/up; defer to
        // the split gather path when a SwiGLU limit is set.
        if config.swiglu_limit.is_some() {
            return Ok(None);
        }

        let topk = config.num_experts_per_tok;
        let num_experts = config.num_experts;
        let total_assignments = forward.shape.num_tokens * topk;

        let dev = forward.xs_flat.device().as_cuda_device()?;

        // Get topk_ids as contiguous u32 CudaSlice
        let topk_ids_flat = forward.topk_ids.flatten_all()?.contiguous()?;
        let (ti_storage, ti_layout) = topk_ids_flat.storage_and_layout();
        let ti_cuda = match &*ti_storage {
            hanzo_ml::Storage::Cuda(c) => c,
            _ => return Ok(None),
        };
        let ti_u32_slice = ti_cuda.as_cuda_slice::<u32>()?;
        assert!(ti_layout.start_offset() == 0, "expected contiguous tensor");

        // Build dispatch tables on GPU (no CPU-GPU sync)
        // moe_dispatch_build takes u32 and casts to i32 internally for the CUDA kernel
        let (expert_bounds, sorted_token_ids, sorted_source_ids) = hanzo_quant::moe_dispatch_build(
            ti_u32_slice,
            total_assignments,
            num_experts,
            topk,
            dev,
        )?;

        // Use the pre-quantized Q8_0 grouped kernel path
        let gate_qt = match self.fused_gate_proj.get_qtensor() {
            Some(qt) => qt,
            None => return Ok(None),
        };
        let up_qt = match self.fused_up_proj.get_qtensor() {
            Some(qt) => qt,
            None => return Ok(None),
        };
        let down_qt = match self.fused_down_proj.get_qtensor() {
            Some(qt) => qt,
            None => return Ok(None),
        };

        let use_mmq_gate_up =
            gate_qt.dtype() == up_qt.dtype() && hanzo_quant::supports_mmq(gate_qt.dtype());

        let (gate, up, down_input_dim1) = if use_mmq_gate_up {
            let (gate, up) = hanzo_quant::grouped_moe_mmq_pair(
                gate_qt,
                up_qt,
                forward.xs_flat,
                &sorted_source_ids,
                &sorted_token_ids,
                &expert_bounds,
                total_assignments,
                topk,
                num_experts,
                dev,
            )?;
            (gate, up, 2)
        } else {
            // Quantize input to Q8_1 ONCE, shared between gate and up.
            // quantize_input_q8_1 accepts BF16/F16/F32 directly (no conversion needed).
            let (input_q8, k, k_padded) = hanzo_quant::quantize_input_q8_1(forward.xs_flat, dev)?;

            // Gate projection using pre-quantized input
            let gate = hanzo_quant::grouped_moe_gemm_prequantized(
                gate_qt,
                &input_q8,
                k,
                k_padded,
                &expert_bounds,
                &sorted_token_ids,
                None,
                total_assignments,
                topk,
                num_experts,
                1,
                dev,
            )?;

            // Up projection reusing same pre-quantized input
            let up = hanzo_quant::grouped_moe_gemm_prequantized(
                up_qt,
                &input_q8,
                k,
                k_padded,
                &expert_bounds,
                &sorted_token_ids,
                None,
                total_assignments,
                topk,
                num_experts,
                1,
                dev,
            )?;

            drop(input_q8);
            (gate, up, 0)
        };

        // Get topk_weights pointer
        use hanzo_ml::cuda::cudarc::driver::DevicePtr;
        let tw_f32 = forward
            .topk_weights
            .flatten_all()?
            .to_dtype(DType::F32)?
            .contiguous()?;
        let (tw_storage, tw_layout) = tw_f32.storage_and_layout();
        let tw_cuda = match &*tw_storage {
            hanzo_ml::Storage::Cuda(c) => c,
            _ => return Ok(None),
        };
        let tw_slice = tw_cuda.as_cuda_slice::<f32>()?;
        let tw_ptr = tw_slice
            .slice(tw_layout.start_offset()..)
            .device_ptr(tw_slice.stream())
            .0 as *const f32;

        let glu_activation = match config.act {
            Activation::Silu | Activation::Swish => Some(hanzo_quant::GluActivationType::Silu),
            Activation::NewGelu | Activation::GeluPytorchTanh => {
                Some(hanzo_quant::GluActivationType::Gelu)
            }
            Activation::Gelu => Some(hanzo_quant::GluActivationType::GeluErf),
            Activation::Relu => Some(hanzo_quant::GluActivationType::Relu),
            _ => None,
        };

        let down = if let (true, Some(glu_activation)) =
            (hanzo_quant::supports_mmq(down_qt.dtype()), glu_activation)
        {
            let down_assignments = hanzo_quant::grouped_moe_mmq_from_glu_pair(
                down_qt,
                &gate,
                &up,
                &sorted_token_ids,
                &sorted_token_ids,
                &expert_bounds,
                total_assignments,
                forward.shape.num_tokens,
                num_experts,
                glu_activation as i32,
                dev,
            )?;
            if forward.original_dtype == DType::BF16 {
                unsafe {
                    hanzo_quant::moe_weighted_reduce_flat_bf16(
                        &down_assignments,
                        tw_ptr,
                        forward.shape.num_tokens,
                        topk,
                        dev,
                    )?
                }
            } else {
                unsafe {
                    hanzo_quant::moe_weighted_reduce_flat(
                        &down_assignments,
                        tw_ptr,
                        forward.shape.num_tokens,
                        topk,
                        dev,
                    )?
                }
            }
        } else {
            // Apply activation
            let activated = crate::ops::mul_and_act(&gate, &up, config.act)?;

            // Quantize down projection input
            let (down_input_q8, down_k, down_k_padded) =
                hanzo_quant::quantize_input_q8_1(&activated, dev)?;

            // Down projection with topk_weights + atomicAdd
            hanzo_quant::grouped_moe_gemm_prequantized(
                down_qt,
                &down_input_q8,
                down_k,
                down_k_padded,
                &expert_bounds,
                &sorted_token_ids,
                Some((tw_ptr, 0)),
                total_assignments,
                topk,
                num_experts,
                down_input_dim1,
                dev,
            )?
        };

        if down.dtype() == forward.original_dtype {
            Ok(Some(down))
        } else {
            Ok(Some(down.to_dtype(forward.original_dtype)?))
        }
    }
}

#[cfg(test)]
#[path = "backends_tests.rs"]
mod tests;
