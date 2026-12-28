//! Dense MLP and Sparse MoE blocks for Qwen3.5 MoE / Zen 7 vision-language checkpoints.
//!
//! Wires Blackwell SM12x fused kernels (`zen6_nvfp4_fused`: `RMSNorm (+ residual) -> NVFP4`,
//! shared `gate`/`up` NVFP4 quantization, and fused `SwiGLU -> NVFP4 -> down_proj`) alongside
//! zero-host-sync routed expert paths across NVFP4 (`Nvfp4FusedExperts` / stacked `NVFP4Layer`),
//! MLX AFQ (`switch_mlp` + `MetalIndexedMoeDispatch`), and standard `MoEExperts`.

use std::sync::Arc;

use hanzo_ml::{DType, Device, Module, Result, Tensor, D};
use hanzo_nn::Linear;
use hanzo_quant::{
    ColumnParallelLayer, QuantMethod, QuantizedConfig, RowParallelLayer, ShardedVarBuilder,
};

use super::config::TextConfig;
use crate::{
    device_map::DeviceMapper,
    layers::{self, Activation},
    models::zen6_nvfp4_fused::{
        try_fused_rms_norm_pair_with_norm_and_policy, try_fused_rms_norm_pair_with_policy,
        try_fused_swiglu_nvfp4_down_with_policy, try_shared_nvfp4_pair_with_policy, NormSpec,
    },
    moe::{MoEExperts, MoEExpertsConfig},
    utils::unvarbuilder::UnVarBuilder,
};

// ====================== Dense / Shared Expert MLP ======================

#[derive(Clone)]
pub(super) struct Mlp {
    pub(super) gate_proj: Arc<dyn QuantMethod>,
    pub(super) up_proj: Arc<dyn QuantMethod>,
    pub(super) down_proj: Arc<dyn QuantMethod>,
    pub(super) act_fn: Activation,
}

impl Mlp {
    pub(super) fn new(
        vb: ShardedVarBuilder,
        hidden_size: usize,
        intermediate_size: usize,
        quant_config: &Option<QuantizedConfig>,
        act_fn: Activation,
        comm: &Arc<hanzo_quant::Comm>,
    ) -> Result<Self> {
        let gate_proj = ColumnParallelLayer::new(
            hidden_size,
            intermediate_size,
            quant_config,
            false,
            comm,
            vb.pp("gate_proj"),
        )?;
        let up_proj = ColumnParallelLayer::new(
            hidden_size,
            intermediate_size,
            quant_config,
            false,
            comm,
            vb.pp("up_proj"),
        )?;
        let down_proj = RowParallelLayer::new(
            intermediate_size,
            hidden_size,
            quant_config,
            false,
            comm,
            vb.pp("down_proj"),
        )?;
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
            act_fn,
        })
    }

    #[cfg(test)]
    pub(super) fn from_parts(
        gate_proj: Arc<dyn QuantMethod>,
        up_proj: Arc<dyn QuantMethod>,
        down_proj: Arc<dyn QuantMethod>,
        act_fn: Activation,
    ) -> Self {
        Self {
            gate_proj,
            up_proj,
            down_proj,
            act_fn,
        }
    }

    pub(super) fn finish_down_with_policy(
        &self,
        gate: Tensor,
        up: Tensor,
        require_native: bool,
    ) -> Result<Tensor> {
        if matches!(self.act_fn, Activation::Silu) {
            if let Some(out) = try_fused_swiglu_nvfp4_down_with_policy(
                &gate,
                &up,
                &*self.down_proj,
                require_native,
            )? {
                return Ok(out);
            }
        }
        let activated = crate::ops::mul_and_act(&gate, &up, self.act_fn)?;
        self.down_proj.forward(&activated)
    }

    pub(super) fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.forward_with_policy(xs, true)
    }

    pub(super) fn forward_with_policy(&self, xs: &Tensor, require_native: bool) -> Result<Tensor> {
        let (gate, up) = if let Some(gu) =
            try_shared_nvfp4_pair_with_policy(xs, &*self.gate_proj, &*self.up_proj, require_native)?
        {
            gu
        } else {
            (self.gate_proj.forward(xs)?, self.up_proj.forward(xs)?)
        };
        self.finish_down_with_policy(gate, up, require_native)
    }

    pub(super) fn forward_with_fused_norm(
        &self,
        x: &Tensor,
        residual: &Tensor,
        norm: NormSpec<'_>,
    ) -> Result<Option<(Tensor, Tensor)>> {
        self.forward_with_fused_norm_with_policy(x, residual, norm, true)
    }

    pub(super) fn forward_with_fused_norm_with_policy(
        &self,
        x: &Tensor,
        residual: &Tensor,
        norm: NormSpec<'_>,
        require_native: bool,
    ) -> Result<Option<(Tensor, Tensor)>> {
        let Some((Some(x_mid), gate, up)) = try_fused_rms_norm_pair_with_policy(
            x,
            Some(residual),
            norm,
            &*self.gate_proj,
            &*self.up_proj,
            require_native,
        )?
        else {
            return Ok(None);
        };
        let ffn_out = self.finish_down_with_policy(gate, up, require_native)?;
        Ok(Some((x_mid, ffn_out)))
    }

    pub(super) fn get_isq_layers(&mut self) -> Vec<&mut Arc<dyn QuantMethod>> {
        vec![&mut self.gate_proj, &mut self.up_proj, &mut self.down_proj]
    }
}

// ====================== Zero-Sync Routed Experts ======================

pub(super) enum RoutedExperts {
    /// Blackwell SM12x fused NVFP4 MoE kernel (zero host syncs, fuses shared addend).
    Nvfp4Fused(Arc<hanzo_quant::Nvfp4FusedExperts>),
    /// 3-bank stacked NVFP4 experts (`NVFP4Layer::experts_shared`): shares one NVFP4 activation
    /// quantization across `gate`/`up` and combines with `try_moe_weighted_combine` (zero syncs).
    Nvfp4Stacked {
        gate: Arc<dyn QuantMethod>,
        up: Arc<dyn QuantMethod>,
        down: Arc<dyn QuantMethod>,
        act: Activation,
    },
    /// MLX `switch_mlp.{gate_proj,up_proj,down_proj}` 3-bank stacked AFQ experts: runs
    /// `MetalIndexedMoeDispatch::try_forward_q4_group64` on Metal or zero-sync `gather_forward`.
    AfqSwitch {
        gate: Arc<dyn QuantMethod>,
        up: Arc<dyn QuantMethod>,
        down: Arc<dyn QuantMethod>,
        #[cfg_attr(not(feature = "metal"), allow(dead_code))]
        num_experts: usize,
        #[cfg_attr(not(feature = "metal"), allow(dead_code))]
        num_experts_per_tok: usize,
        act: Activation,
    },
    /// Standard `MoEExperts` (zero-sync Metal `MetalIndexedMoeDispatch`, CUDA `FusedExpertsWeights`
    /// / `indexed_moe_fused_decode`, ROCm `RocmIndexedMoeDispatch`).
    Standard(MoEExperts),
}

impl RoutedExperts {
    fn load(
        cfg: &TextConfig,
        vb: ShardedVarBuilder,
        layer_device: Device,
        comm: &Arc<hanzo_quant::Comm>,
        loading_isq: bool,
    ) -> Result<Self> {
        let experts_vb = vb.pp("experts").set_device(layer_device.clone());
        let dtype = experts_vb.dtype();

        if comm.world_size() == 1
            && experts_vb
                .pp(0)
                .pp("gate_proj")
                .contains_tensor("weight_scale")
        {
            if !hanzo_quant::projection::training() {
                if let Some((fused, _)) = hanzo_quant::Nvfp4FusedExperts::try_load_shared(
                    &experts_vb,
                    cfg.num_experts,
                    cfg.hidden_size,
                    cfg.moe_intermediate_size,
                    dtype,
                )? {
                    return Ok(Self::Nvfp4Fused(fused));
                }
            }
            let (gate, _) = hanzo_quant::NVFP4Layer::experts_shared(
                experts_vb.clone(),
                "gate_proj",
                &["up_proj"],
                cfg.num_experts,
                cfg.moe_intermediate_size,
                cfg.hidden_size,
                dtype,
            )?;
            let (up, _) = hanzo_quant::NVFP4Layer::experts_shared(
                experts_vb.clone(),
                "up_proj",
                &["gate_proj"],
                cfg.num_experts,
                cfg.moe_intermediate_size,
                cfg.hidden_size,
                dtype,
            )?;
            let (down, _) = hanzo_quant::NVFP4Layer::experts_shared(
                experts_vb,
                "down_proj",
                &[],
                cfg.num_experts,
                cfg.hidden_size,
                cfg.moe_intermediate_size,
                dtype,
            )?;
            return Ok(Self::Nvfp4Stacked {
                gate,
                up,
                down,
                act: cfg.hidden_act,
            });
        }

        if comm.world_size() == 1 {
            if let Some(q) = cfg
                .quantization_config
                .as_ref()
                .filter(|q| matches!(q, QuantizedConfig::Afq { .. }))
                .filter(|_| vb.pp("switch_mlp.gate_proj").contains_tensor("scales"))
            {
                let sw_vb = vb.pp("switch_mlp").set_device(layer_device);
                let gate = hanzo_quant::AfqLayer::afq_packed_linear_b(
                    cfg.num_experts,
                    cfg.hidden_size,
                    cfg.moe_intermediate_size,
                    q,
                    false,
                    sw_vb.pp("gate_proj"),
                )?;
                let up = hanzo_quant::AfqLayer::afq_packed_linear_b(
                    cfg.num_experts,
                    cfg.hidden_size,
                    cfg.moe_intermediate_size,
                    q,
                    false,
                    sw_vb.pp("up_proj"),
                )?;
                let down = hanzo_quant::AfqLayer::afq_packed_linear_b(
                    cfg.num_experts,
                    cfg.moe_intermediate_size,
                    cfg.hidden_size,
                    q,
                    false,
                    sw_vb.pp("down_proj"),
                )?;
                return Ok(Self::AfqSwitch {
                    gate,
                    up,
                    down,
                    num_experts: cfg.num_experts,
                    num_experts_per_tok: cfg.num_experts_per_tok,
                    act: cfg.hidden_act,
                });
            }
        }

        let moe_cfg = MoEExpertsConfig {
            num_experts: cfg.num_experts,
            num_experts_per_tok: cfg.num_experts_per_tok,
            hidden_size: cfg.hidden_size,
            moe_intermediate_size: cfg.moe_intermediate_size,
        };
        let experts = MoEExperts::new(
            &moe_cfg,
            vb,
            layer_device,
            comm,
            loading_isq,
            &cfg.quantization_config,
            cfg.hidden_act,
        )?;
        Ok(Self::Standard(experts))
    }

    fn combine_weighted(
        routed: &Tensor,
        weights: &Tensor,
        shared_2d: Option<&Tensor>,
        out_dtype: DType,
    ) -> Result<Tensor> {
        let shared_matched = match shared_2d {
            Some(sh) if sh.dtype() == routed.dtype() => Some(sh.clone()),
            Some(sh) => Some(sh.to_dtype(routed.dtype())?),
            None => None,
        };
        let tracks_grad = routed.track_op()
            || weights.track_op()
            || shared_matched.as_ref().is_some_and(Tensor::track_op);
        if !tracks_grad {
            if let Some(combined) =
                hanzo_ml::zen6::try_moe_weighted_combine(routed, weights, shared_matched.as_ref())?
            {
                return if combined.dtype() == out_dtype {
                    Ok(combined)
                } else {
                    combined.to_dtype(out_dtype)
                };
            }
        }
        let mut combined = routed
            .to_dtype(DType::F32)?
            .broadcast_mul(&weights.to_dtype(DType::F32)?.unsqueeze(D::Minus1)?)?
            .sum(D::Minus2)?;
        if let Some(sh) = shared_2d {
            combined = (combined + sh.to_dtype(DType::F32)?)?;
        }
        combined.to_dtype(out_dtype)
    }

    /// Forward through routed experts, optionally fusing `+ shared` into the combine kernel.
    /// Returns `[b_size, seq_len, hidden_dim]` (with `shared` already added when `shared` is `Some`).
    fn forward_with_shared(
        &self,
        xs: &Tensor,
        xs_flat: &Tensor,
        topk_weights: Tensor,
        topk_ids: &Tensor,
        shared: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b_size, seq_len, hidden_dim) = xs.dims3()?;
        let num_tokens = b_size * seq_len;
        let out_dtype = xs.dtype();
        let shared_flat = match shared {
            Some(sh) => Some(sh.reshape((num_tokens, hidden_dim))?),
            None => None,
        };

        match self {
            Self::Nvfp4Fused(fused) => {
                let out = fused.forward(xs_flat, topk_ids, &topk_weights, shared_flat.as_ref())?;
                let out = if out.dtype() == out_dtype {
                    out
                } else {
                    out.to_dtype(out_dtype)?
                };
                out.reshape((b_size, seq_len, hidden_dim))
            }
            Self::Nvfp4Stacked {
                gate,
                up,
                down,
                act,
            } => {
                let ids = if topk_ids.dtype() == DType::U32 {
                    topk_ids.clone()
                } else {
                    topk_ids.to_dtype(DType::U32)?
                };
                let xs_e = xs_flat.reshape((num_tokens, 1, hidden_dim))?;
                let (g, u) = if let (Some(g_nv), Some(u_nv)) = (gate.as_nvfp4(), up.as_nvfp4()) {
                    let shared_gs = (!xs_e.track_op())
                        .then(|| {
                            let gs_g = g_nv.stacked_activation_gs()?;
                            let gs_u = u_nv.stacked_activation_gs()?;
                            (gs_g.to_bits() == gs_u.to_bits()).then_some(gs_g)
                        })
                        .flatten();
                    if let Some(gs) = shared_gs {
                        let (codes, scales) = hanzo_quant::quantize::nvfp4(xs_flat, gs)?;
                        (
                            g_nv.gather_forward_prequantized(
                                &codes, &scales, &ids, false, out_dtype,
                            )?,
                            u_nv.gather_forward_prequantized(
                                &codes, &scales, &ids, false, out_dtype,
                            )?,
                        )
                    } else {
                        (
                            gate.gather_forward(&xs_e, &ids)?,
                            up.gather_forward(&xs_e, &ids)?,
                        )
                    }
                } else {
                    (
                        gate.gather_forward(&xs_e, &ids)?,
                        up.gather_forward(&xs_e, &ids)?,
                    )
                };
                let act_out = crate::ops::mul_and_act(&g, &u, *act)?;
                let routed = down.gather_forward(&act_out, &ids)?;
                let combined = Self::combine_weighted(
                    &routed,
                    &topk_weights,
                    shared_flat.as_ref(),
                    out_dtype,
                )?;
                combined.reshape((b_size, seq_len, hidden_dim))
            }
            Self::AfqSwitch {
                gate,
                up,
                down,
                num_experts,
                num_experts_per_tok,
                act,
            } => {
                let ids = if topk_ids.dtype() == DType::U32 {
                    topk_ids.clone()
                } else {
                    topk_ids.to_dtype(DType::U32)?
                };
                #[cfg(feature = "metal")]
                if xs.device().is_metal() && matches!(act, Activation::Silu | Activation::Swish) {
                    use crate::metal::moe::{
                        metal_indexed_moe_available, MetalIndexedMoeConfig, MetalIndexedMoeDispatch,
                    };
                    if metal_indexed_moe_available() {
                        if let (Some(gi), Some(ui), Some(di)) =
                            (gate.afq_inner(), up.afq_inner(), down.afq_inner())
                        {
                            if gi.w_q.rank() == 3 {
                                let moe_cfg = MetalIndexedMoeConfig::new(
                                    *num_experts,
                                    *num_experts_per_tok,
                                    hidden_dim,
                                    gi.w_q.dim(1)?,
                                );
                                if let Ok(dispatch) = MetalIndexedMoeDispatch::new(moe_cfg) {
                                    if let Some(out) = dispatch.try_forward_q4_group64(
                                        xs_flat,
                                        &gi,
                                        &ui,
                                        &di,
                                        &ids,
                                        &topk_weights,
                                    )? {
                                        let out = if out.dtype() == out_dtype {
                                            out
                                        } else {
                                            out.to_dtype(out_dtype)?
                                        };
                                        let out = out.reshape((b_size, seq_len, hidden_dim))?;
                                        return match shared {
                                            Some(sh) => out + sh,
                                            None => Ok(out),
                                        };
                                    }
                                }
                            }
                        }
                    }
                }
                let xs_in = xs_flat.reshape((num_tokens, 1, 1, hidden_dim))?;
                let g = gate.gather_forward(&xs_in, &ids)?;
                let u = up.gather_forward(&xs_in, &ids)?;
                let act_out = crate::ops::mul_and_act(&g, &u, *act)?;
                let routed = down.gather_forward(&act_out, &ids)?.squeeze(D::Minus2)?;
                let combined = Self::combine_weighted(
                    &routed,
                    &topk_weights,
                    shared_flat.as_ref(),
                    out_dtype,
                )?;
                combined.reshape((b_size, seq_len, hidden_dim))
            }
            Self::Standard(experts) => {
                let y = experts.forward(xs, topk_weights, topk_ids)?;
                let y = if y.dims() == [b_size, seq_len, hidden_dim] {
                    y
                } else {
                    y.reshape((b_size, seq_len, hidden_dim))?
                };
                match shared {
                    Some(sh) => y + sh,
                    None => Ok(y),
                }
            }
        }
    }

    fn get_isq_layers(&mut self) -> Vec<&mut Arc<dyn QuantMethod>> {
        match self {
            Self::Nvfp4Fused(_) => vec![],
            Self::Nvfp4Stacked { gate, up, down, .. } | Self::AfqSwitch { gate, up, down, .. } => {
                vec![gate, up, down]
            }
            Self::Standard(experts) => experts.get_isq_layers(),
        }
    }
}

// ====================== Sparse MoE Block ======================

pub(super) struct SparseMoeBlock {
    pub(super) gate: Linear,
    experts: RoutedExperts,
    shared_expert: Mlp,
    pub(super) shared_expert_gate: Linear,
    num_experts_per_tok: usize,
    norm_topk_prob: bool,
}

impl SparseMoeBlock {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        cfg: &TextConfig,
        vb: ShardedVarBuilder,
        mapper: &dyn DeviceMapper,
        layer_idx: usize,
        loading_isq: bool,
        comm: &Arc<hanzo_quant::Comm>,
        real_device: Device,
    ) -> Result<Self> {
        let layer_device = mapper
            .device_for(layer_idx, false)
            .cloned()
            .unwrap_or(real_device);
        Self::load_parts(cfg, vb, layer_device, loading_isq, comm)
    }

    /// Load from a varbuilder already placed on its device (shared by main layers and MTP).
    pub(super) fn load_parts(
        cfg: &TextConfig,
        vb: ShardedVarBuilder,
        layer_device: Device,
        loading_isq: bool,
        comm: &Arc<hanzo_quant::Comm>,
    ) -> Result<Self> {
        let gate = layers::linear_no_bias(
            cfg.hidden_size,
            cfg.num_experts,
            vb.pp("gate").set_device(layer_device.clone()),
        )?;

        let experts =
            RoutedExperts::load(cfg, vb.clone(), layer_device.clone(), comm, loading_isq)?;

        let shared_expert = Mlp::new(
            vb.pp("shared_expert"),
            cfg.hidden_size,
            cfg.shared_expert_intermediate_size,
            &cfg.quantization_config,
            cfg.hidden_act,
            comm,
        )?;

        let mut seg_w = vb
            .pp("shared_expert_gate")
            .get((1, cfg.hidden_size), "weight")?;
        if loading_isq {
            seg_w = seg_w.to_device(&layer_device)?;
        }
        let shared_expert_gate = Linear::new(seg_w, None);

        Ok(Self {
            gate,
            experts,
            shared_expert,
            shared_expert_gate,
            num_experts_per_tok: cfg.num_experts_per_tok,
            norm_topk_prob: cfg.norm_topk_prob,
        })
    }

    #[cfg(test)]
    pub(super) fn from_test_parts(
        gate: Linear,
        experts: RoutedExperts,
        shared_expert: Mlp,
        shared_expert_gate: Linear,
        num_experts_per_tok: usize,
        norm_topk_prob: bool,
    ) -> Self {
        Self {
            gate,
            experts,
            shared_expert,
            shared_expert_gate,
            num_experts_per_tok,
            norm_topk_prob,
        }
    }

    fn route_and_combine(
        &self,
        xs: &Tensor,
        xs_flat: &Tensor,
        shared_raw: Tensor,
    ) -> Result<Tensor> {
        let (b_size, seq_len, _hidden_dim) = xs.dims3()?;
        let router_logits = self.gate.forward(xs_flat)?;
        let topk = crate::ops::moe_router_topk(
            &router_logits,
            crate::ops::MoeRouterTopKConfig {
                top_k: self.num_experts_per_tok,
                score_function: crate::ops::MoeRouterScoreFunction::Softmax,
                selected_weight: crate::ops::MoeRouterSelectedWeight::Score,
                renormalize: self.norm_topk_prob,
                norm_min: 0.0,
                output_scale: 1.0,
                logit_clip: None,
            },
            None,
            None,
        )?;

        let shared_gate = hanzo_nn::ops::sigmoid(&self.shared_expert_gate.forward(xs_flat)?)?
            .reshape((b_size, seq_len, 1))?;
        let shared_out = shared_raw.broadcast_mul(&shared_gate)?;

        self.experts
            .forward_with_shared(xs, xs_flat, topk.values, &topk.indices, Some(&shared_out))
    }

    pub(super) fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.forward_with_policy(xs, true)
    }

    pub(super) fn forward_with_policy(&self, xs: &Tensor, require_native: bool) -> Result<Tensor> {
        let (_b_size, _seq_len, hidden_dim) = xs.dims3()?;
        let xs_flat = xs.reshape(((), hidden_dim))?;
        let shared_raw = self.shared_expert.forward_with_policy(xs, require_native)?;
        self.route_and_combine(xs, &xs_flat, shared_raw)
    }

    /// Fused `post_attention_layernorm (+ residual) -> (normed, NVFP4) -> shared_expert (gate, up)`
    /// + `try_fused_swiglu_nvfp4_down` + router/routed experts on Blackwell SM12x.
    pub(super) fn forward_with_fused_norm(
        &self,
        attn_out: &Tensor,
        residual: &Tensor,
        norm: NormSpec<'_>,
    ) -> Result<Option<(Tensor, Tensor)>> {
        self.forward_with_fused_norm_with_policy(attn_out, residual, norm, true)
    }

    pub(super) fn forward_with_fused_norm_with_policy(
        &self,
        attn_out: &Tensor,
        residual: &Tensor,
        norm: NormSpec<'_>,
        require_native: bool,
    ) -> Result<Option<(Tensor, Tensor)>> {
        let Some((Some(x_mid), normed, shared_gate, shared_up)) =
            try_fused_rms_norm_pair_with_norm_and_policy(
                attn_out,
                Some(residual),
                norm,
                &*self.shared_expert.gate_proj,
                &*self.shared_expert.up_proj,
                require_native,
            )?
        else {
            return Ok(None);
        };
        let (_b_size, _seq_len, hidden_dim) = normed.dims3()?;
        let normed_flat = normed.reshape(((), hidden_dim))?;
        let shared_raw =
            self.shared_expert
                .finish_down_with_policy(shared_gate, shared_up, require_native)?;
        let ffn_out = self.route_and_combine(&normed, &normed_flat, shared_raw)?;
        Ok(Some((x_mid, ffn_out)))
    }

    pub(super) fn get_isq_layers(&mut self) -> Vec<&mut Arc<dyn QuantMethod>> {
        let mut layers = self.experts.get_isq_layers();
        layers.extend(self.shared_expert.get_isq_layers());
        layers
    }

    pub(super) fn add_residual_tensors(&self, uvb_mlp: &UnVarBuilder) {
        uvb_mlp
            .pp("gate")
            .add_tensor("weight", self.gate.weight().clone());
        uvb_mlp
            .pp("shared_expert_gate")
            .add_tensor("weight", self.shared_expert_gate.weight().clone());
    }
}

// ====================== Unified MoE or Dense MLP ======================

pub(super) enum MoeOrMlp {
    Moe(SparseMoeBlock),
    Mlp(Mlp),
}

impl MoeOrMlp {
    pub(super) fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Moe(moe) => moe.forward(xs),
            Self::Mlp(mlp) => mlp.forward(xs),
        }
    }

    pub(super) fn forward_with_fused_norm(
        &self,
        attn_out: &Tensor,
        residual: &Tensor,
        norm: NormSpec<'_>,
    ) -> Result<Option<(Tensor, Tensor)>> {
        match self {
            Self::Moe(moe) => moe.forward_with_fused_norm(attn_out, residual, norm),
            Self::Mlp(mlp) => mlp.forward_with_fused_norm(attn_out, residual, norm),
        }
    }

    pub(super) fn get_isq_layers(&mut self) -> Vec<&mut Arc<dyn QuantMethod>> {
        match self {
            Self::Moe(moe) => moe.get_isq_layers(),
            Self::Mlp(mlp) => mlp.get_isq_layers(),
        }
    }

    pub(super) fn add_residual_tensors(&self, uvb_mlp: &UnVarBuilder) {
        if let Self::Moe(moe) = self {
            moe.add_residual_tensors(uvb_mlp);
        }
    }
}
