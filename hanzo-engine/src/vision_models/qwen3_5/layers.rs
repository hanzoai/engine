//! Attention, dense MLP, and hybrid decoder layers for Qwen3.5 / Zen 6 vision-language models.

use std::sync::Arc;

use hanzo_ml::{Module, Result, Tensor, D};
use hanzo_quant::{
    ColumnParallelLayer, QuantMethod, QuantizedConfig, RowParallelLayer, ShardedVarBuilder,
};

use super::config::TextConfig;
use crate::{
    attention::{AttentionMask, SdpaParams},
    device_map::DeviceMapper,
    layers::{GemmaRmsNorm, Qwen3VLRotaryEmbedding, Sdpa},
    models::gdn::{GatedDeltaNet, GdnConfig, GdnLayerCache},
    paged_attention::PagedAttention,
    pipeline::{
        text_models_inputs_processor::{FlashParams, PagedAttentionInputMetadata},
        KvCache,
    },
};

impl GdnConfig for TextConfig {
    fn hidden_size(&self) -> usize {
        self.hidden_size
    }
    fn rms_norm_eps(&self) -> f64 {
        self.rms_norm_eps
    }
    fn linear_conv_kernel_dim(&self) -> usize {
        self.linear_conv_kernel_dim
    }
    fn linear_key_head_dim(&self) -> usize {
        self.linear_key_head_dim
    }
    fn linear_value_head_dim(&self) -> usize {
        self.linear_value_head_dim
    }
    fn linear_num_key_heads(&self) -> usize {
        self.linear_num_key_heads
    }
    fn linear_num_value_heads(&self) -> usize {
        self.linear_num_value_heads
    }
    fn quantization_config(&self) -> &Option<QuantizedConfig> {
        &self.quantization_config
    }
}

// ====================== Full Attention layer with MRoPE ======================

#[allow(dead_code)]
pub(super) struct FullAttention {
    pub(super) q_proj: Arc<dyn QuantMethod>,
    pub(super) k_proj: Arc<dyn QuantMethod>,
    pub(super) v_proj: Arc<dyn QuantMethod>,
    pub(super) o_proj: Arc<dyn QuantMethod>,
    pub(super) q_norm: GemmaRmsNorm,
    pub(super) k_norm: GemmaRmsNorm,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    pub(super) rotary_emb: Arc<Qwen3VLRotaryEmbedding>,
    paged_attn: Option<PagedAttention>,
    sdpa_params: SdpaParams,
}

impl FullAttention {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load(
        vb: ShardedVarBuilder,
        cfg: &TextConfig,
        mapper: &dyn DeviceMapper,
        layer_idx: usize,
        loading_isq: bool,
        rotary_emb: Arc<Qwen3VLRotaryEmbedding>,
        paged_attn: Option<PagedAttention>,
        comm: &Arc<hanzo_quant::Comm>,
        add_unit_offset: bool,
    ) -> Result<Self> {
        Self::load_parts(
            mapper.set_device(layer_idx, vb.clone(), loading_isq),
            mapper.set_device(layer_idx, vb, false),
            cfg,
            rotary_emb,
            paged_attn,
            comm,
            add_unit_offset,
        )
    }

    /// Load from varbuilders already placed on their device: `vb_quant` carries the projections
    /// (quantized under ISQ), `vb_plain` the norms.
    pub(super) fn load_parts(
        vb_quant: ShardedVarBuilder,
        vb_plain: ShardedVarBuilder,
        cfg: &TextConfig,
        rotary_emb: Arc<Qwen3VLRotaryEmbedding>,
        paged_attn: Option<PagedAttention>,
        comm: &Arc<hanzo_quant::Comm>,
        add_unit_offset: bool,
    ) -> Result<Self> {
        let vb_sa = vb_quant.pp("self_attn");
        let num_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.num_key_value_heads;
        let head_dim = cfg.head_dim;

        // q_proj outputs num_heads * head_dim * 2 (doubled for gate)
        let q_proj = ColumnParallelLayer::new(
            cfg.hidden_size,
            num_heads * head_dim * 2,
            &cfg.quantization_config,
            false,
            comm,
            vb_sa.pp("q_proj"),
        )?;
        let kv_shard = hanzo_quant::compute_kv_shard(num_kv_heads, head_dim, comm)?;
        let k_proj = ColumnParallelLayer::new_with_shard(
            cfg.hidden_size,
            num_kv_heads * head_dim,
            &cfg.quantization_config,
            false,
            comm,
            kv_shard,
            vb_sa.pp("k_proj"),
        )?;
        let v_proj = ColumnParallelLayer::new_with_shard(
            cfg.hidden_size,
            num_kv_heads * head_dim,
            &cfg.quantization_config,
            false,
            comm,
            kv_shard,
            vb_sa.pp("v_proj"),
        )?;
        let o_proj = RowParallelLayer::new(
            num_heads * head_dim,
            cfg.hidden_size,
            &cfg.quantization_config,
            false,
            comm,
            vb_sa.pp("o_proj"),
        )?;

        let vb_sa_norms = vb_plain.pp("self_attn");
        let q_norm = GemmaRmsNorm::new_with_offset(
            head_dim,
            cfg.rms_norm_eps,
            add_unit_offset,
            vb_sa_norms.pp("q_norm"),
        )?;
        let k_norm = GemmaRmsNorm::new_with_offset(
            head_dim,
            cfg.rms_norm_eps,
            add_unit_offset,
            vb_sa_norms.pp("k_norm"),
        )?;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            num_heads: num_heads / comm.world_size(),
            num_kv_heads: (num_kv_heads / comm.world_size()).max(1),
            head_dim,
            rotary_emb,
            paged_attn,
            sdpa_params: SdpaParams {
                n_kv_groups: hanzo_quant::compute_n_kv_groups(num_kv_heads, num_heads, comm)?,
                softcap: None,
                softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                sliding_window: None,
                sinks: None,
            },
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x: &Tensor,
        attention_mask: &AttentionMask,
        cos_sin: &(Tensor, Tensor),
        kv_cache: &mut KvCache,
        metadata: Option<((Tensor, Tensor), &PagedAttentionInputMetadata)>,
        flash_params: &FlashParams,
    ) -> Result<Tensor> {
        let (b_sz, seq_len, _) = x.dims3()?;
        let (q_gate, k, v) =
            crate::ops::qkv_projections(x, &*self.q_proj, &*self.k_proj, &*self.v_proj)?;
        self.forward_from_qkv(
            q_gate,
            k,
            v,
            b_sz,
            seq_len,
            attention_mask,
            cos_sin,
            kv_cache,
            metadata,
            flash_params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_fused_norm(
        &self,
        x: &Tensor,
        norm: crate::models::zen6_nvfp4_fused::NormSpec<'_>,
        attention_mask: &AttentionMask,
        cos_sin: &(Tensor, Tensor),
        kv_cache: &mut KvCache,
        metadata: Option<((Tensor, Tensor), &PagedAttentionInputMetadata)>,
        flash_params: &FlashParams,
    ) -> Result<Option<Tensor>> {
        let (b_sz, seq_len, _) = x.dims3()?;
        let Some((q_gate, k, v)) = crate::models::zen6_nvfp4_fused::try_fused_rms_norm_qkv(
            x,
            norm,
            &*self.q_proj,
            &*self.k_proj,
            &*self.v_proj,
        )?
        else {
            return Ok(None);
        };
        self.forward_from_qkv(
            q_gate,
            k,
            v,
            b_sz,
            seq_len,
            attention_mask,
            cos_sin,
            kv_cache,
            metadata,
            flash_params,
        )
        .map(Some)
    }

    /// One pass over a whole sequence with no cache and no mask: every position reads every
    /// other. `[batch, seq, hidden]` in and out.
    pub(super) fn attend(&self, x: &Tensor, cos_sin: &(Tensor, Tensor)) -> Result<Tensor> {
        let (b_sz, seq_len, _) = x.dims3()?;
        let (q_gate, k, v) =
            crate::ops::qkv_projections(x, &*self.q_proj, &*self.k_proj, &*self.v_proj)?;
        let q_gate = q_gate.reshape((b_sz, seq_len, self.num_heads, self.head_dim * 2))?;
        let gate = q_gate
            .narrow(D::Minus1, self.head_dim, self.head_dim)?
            .reshape((b_sz, seq_len, self.num_heads * self.head_dim))?;
        let q = q_gate
            .narrow(D::Minus1, 0, self.head_dim)?
            .transpose(1, 2)?;
        let shape = (b_sz, seq_len, self.num_kv_heads, self.head_dim);
        let k = k.reshape(shape)?.transpose(1, 2)?;
        let v = v.reshape(shape)?.transpose(1, 2)?;
        let (q, k) = self.rotary_emb.forward_qk_norm(
            cos_sin,
            &q,
            &k,
            self.q_norm.weight(),
            self.k_norm.weight(),
            self.q_norm.eps(),
            self.k_norm.eps(),
        )?;
        let y = Sdpa
            .run_attention(
                &q,
                &k,
                &v,
                &AttentionMask::None,
                Some(&FlashParams::empty(false)),
                &self.sdpa_params,
            )?
            .transpose(1, 2)?
            .reshape((b_sz, seq_len, ()))?;
        self.o_proj
            .forward(&crate::models::zen_dsl::mul_sigmoid(&y, &gate)?)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_from_qkv(
        &self,
        q_gate: Tensor,
        k: Tensor,
        v: Tensor,
        b_sz: usize,
        seq_len: usize,
        attention_mask: &AttentionMask,
        cos_sin: &(Tensor, Tensor),
        kv_cache: &mut KvCache,
        metadata: Option<((Tensor, Tensor), &PagedAttentionInputMetadata)>,
        flash_params: &FlashParams,
    ) -> Result<Tensor> {
        let q_gate = q_gate.reshape((b_sz, seq_len, self.num_heads, self.head_dim * 2))?;
        let q = q_gate.narrow(D::Minus1, 0, self.head_dim)?;
        let gate = q_gate.narrow(D::Minus1, self.head_dim, self.head_dim)?;
        let gate = gate.reshape((b_sz, seq_len, self.num_heads * self.head_dim))?;

        let (mut q, mut k, v) = if seq_len != 1 {
            let q = q.transpose(1, 2)?;
            let k = k
                .reshape((b_sz, seq_len, self.num_kv_heads, self.head_dim))?
                .transpose(1, 2)?;
            let v = v
                .reshape((b_sz, seq_len, self.num_kv_heads, self.head_dim))?
                .transpose(1, 2)?;
            (q, k, v)
        } else {
            let q = q.reshape((b_sz, self.num_heads, seq_len, self.head_dim))?;
            let k = k.reshape((b_sz, self.num_kv_heads, seq_len, self.head_dim))?;
            let v = v.reshape((b_sz, self.num_kv_heads, seq_len, self.head_dim))?;
            (q, k, v)
        };

        (q, k) = self.rotary_emb.forward_qk_norm(
            cos_sin,
            &q,
            &k,
            self.q_norm.weight(),
            self.k_norm.weight(),
            self.q_norm.eps(),
            self.k_norm.eps(),
        )?;

        let mut y = match &self.paged_attn {
            Some(paged_attn) => match metadata {
                Some(((key_cache, value_cache), input_metadata)) => paged_attn.forward(
                    &q,
                    &k,
                    &v,
                    attention_mask,
                    Some(key_cache),
                    Some(value_cache),
                    input_metadata,
                    &self.sdpa_params,
                    Some(flash_params),
                )?,
                None => {
                    let input_metadata = PagedAttentionInputMetadata::dummy(q.device())?;
                    assert!(!matches!(attention_mask, AttentionMask::None));
                    paged_attn.forward(
                        &q,
                        &k,
                        &v,
                        attention_mask,
                        None,
                        None,
                        &input_metadata,
                        &self.sdpa_params,
                        Some(flash_params),
                    )?
                }
            },
            None => {
                let (cache_k, cache_v) = kv_cache.append(&k, &v)?;
                Sdpa.run_attention(
                    &q,
                    &cache_k,
                    &cache_v,
                    attention_mask,
                    Some(flash_params),
                    &self.sdpa_params,
                )?
            }
        };

        y = if !matches!(attention_mask, AttentionMask::None) {
            y.transpose(1, 2)?.reshape((b_sz, seq_len, ()))?
        } else {
            y.reshape((b_sz, seq_len, ()))?
        };

        y = crate::models::zen_dsl::mul_sigmoid(&y, &gate)?;
        self.o_proj.forward(&y)
    }
}

// ====================== Dense MLP ======================

#[derive(Clone)]
pub(super) struct Mlp {
    gate_proj: Arc<dyn QuantMethod>,
    up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
    act_fn: crate::layers::Activation,
}

impl Mlp {
    pub(super) fn new(
        vb: ShardedVarBuilder,
        hidden_size: usize,
        intermediate_size: usize,
        quant_config: &Option<hanzo_quant::QuantizedConfig>,
        act_fn: crate::layers::Activation,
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

    fn finish_down(&self, gate: Tensor, up: Tensor) -> Result<Tensor> {
        if matches!(self.act_fn, crate::layers::Activation::Silu) {
            if let Some(out) = crate::models::zen6_nvfp4_fused::try_fused_swiglu_nvfp4_down(
                &gate,
                &up,
                &*self.down_proj,
            )? {
                return Ok(out);
            }
        }
        let activated = crate::ops::mul_and_act(&gate, &up, self.act_fn)?;
        self.down_proj.forward(&activated)
    }

    pub(super) fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (gate, up) = if let Some(gu) = crate::models::zen6_nvfp4_fused::try_shared_nvfp4_pair(
            xs,
            &*self.gate_proj,
            &*self.up_proj,
        )? {
            gu
        } else {
            (self.gate_proj.forward(xs)?, self.up_proj.forward(xs)?)
        };
        self.finish_down(gate, up)
    }

    fn forward_with_fused_norm(
        &self,
        x: &Tensor,
        residual: &Tensor,
        norm: crate::models::zen6_nvfp4_fused::NormSpec<'_>,
    ) -> Result<Option<(Tensor, Tensor)>> {
        let Some((Some(x_mid), gate, up)) =
            crate::models::zen6_nvfp4_fused::try_fused_rms_norm_pair(
                x,
                Some(residual),
                norm,
                &*self.gate_proj,
                &*self.up_proj,
            )?
        else {
            return Ok(None);
        };
        let ffn_out = self.finish_down(gate, up)?;
        Ok(Some((x_mid, ffn_out)))
    }

    pub(super) fn get_isq_layers(&mut self) -> Vec<&mut Arc<dyn QuantMethod>> {
        vec![&mut self.gate_proj, &mut self.up_proj, &mut self.down_proj]
    }
}

// ====================== Decoder Layer ======================

pub(super) enum LayerImpl {
    FullAttention(FullAttention),
    LinearAttention(GatedDeltaNet),
}

pub(super) struct DecoderLayer {
    pub(super) layer_impl: LayerImpl,
    pub(super) input_layernorm: GemmaRmsNorm,
    pub(super) post_attention_layernorm: GemmaRmsNorm,
    pub(super) mlp: Mlp,
}

impl DecoderLayer {
    /// One full-attention block off varbuilders already placed on their device: the geometry the
    /// main stack's attention layers use, with no device mapping of its own.
    pub(super) fn load_full_attention(
        vb_quant: ShardedVarBuilder,
        vb_plain: ShardedVarBuilder,
        cfg: &TextConfig,
        rotary_emb: Arc<Qwen3VLRotaryEmbedding>,
        paged_attn: Option<PagedAttention>,
        comm: &Arc<hanzo_quant::Comm>,
        add_unit_offset: bool,
    ) -> Result<Self> {
        Ok(Self {
            layer_impl: LayerImpl::FullAttention(FullAttention::load_parts(
                vb_quant.clone(),
                vb_plain.clone(),
                cfg,
                rotary_emb,
                paged_attn,
                comm,
                add_unit_offset,
            )?),
            input_layernorm: GemmaRmsNorm::new_with_offset(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                add_unit_offset,
                vb_plain.pp("input_layernorm"),
            )?,
            post_attention_layernorm: GemmaRmsNorm::new_with_offset(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                add_unit_offset,
                vb_plain.pp("post_attention_layernorm"),
            )?,
            mlp: Mlp::new(
                vb_quant.pp("mlp"),
                cfg.hidden_size,
                cfg.intermediate_size,
                &cfg.quantization_config,
                cfg.hidden_act,
                comm,
            )?,
        })
    }

    /// The rotary embedding of a full-attention block; `None` for a linear-attention one.
    pub(super) fn rotary_emb(&self) -> Option<&Arc<Qwen3VLRotaryEmbedding>> {
        match &self.layer_impl {
            LayerImpl::FullAttention(attn) => Some(&attn.rotary_emb),
            LayerImpl::LinearAttention(_) => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_attention(
        &self,
        x: &Tensor,
        attention_mask: &AttentionMask,
        cos_sin: &(Tensor, Tensor),
        kv_cache: &mut KvCache,
        metadata: Option<((Tensor, Tensor), &PagedAttentionInputMetadata)>,
        flash_params: &FlashParams,
    ) -> Result<Tensor> {
        let attn = match &self.layer_impl {
            LayerImpl::FullAttention(attn) => attn,
            _ => hanzo_ml::bail!("Expected full attention layer"),
        };
        let residual = x;
        let attn_out = if let Some(out) = attn.forward_with_fused_norm(
            x,
            crate::models::zen6_nvfp4_fused::NormSpec::from_gemma(&self.input_layernorm),
            attention_mask,
            cos_sin,
            kv_cache,
            metadata.as_ref().map(|(kv, meta)| (kv.clone(), *meta)),
            flash_params,
        )? {
            out
        } else {
            let x = self.input_layernorm.forward(x)?;
            attn.forward(
                &x,
                attention_mask,
                cos_sin,
                kv_cache,
                metadata,
                flash_params,
            )?
        };
        if let Some((x_mid, ffn_out)) = self.mlp.forward_with_fused_norm(
            &attn_out,
            residual,
            crate::models::zen6_nvfp4_fused::NormSpec::from_gemma(&self.post_attention_layernorm),
        )? {
            return ffn_out + x_mid;
        }
        let x = (attn_out + residual)?;
        let residual = &x;
        let normed = self.post_attention_layernorm.forward(&x)?;
        let ffn_out = self.mlp.forward(&normed)?;
        ffn_out + residual
    }

    pub(super) fn forward_linear(&self, x: &Tensor, cache: &mut GdnLayerCache) -> Result<Tensor> {
        let gdn = match &self.layer_impl {
            LayerImpl::LinearAttention(gdn) => gdn,
            _ => hanzo_ml::bail!("Expected linear attention layer"),
        };
        let residual = x;
        let gdn_out = if let Some(out) = gdn.forward_with_fused_norm_and_zen8_hook(
            x,
            crate::models::zen6_nvfp4_fused::NormSpec::from_gemma(&self.input_layernorm),
            cache,
            None,
        )? {
            out
        } else {
            let x = self.input_layernorm.forward(x)?;
            gdn.forward(&x, cache)?
        };
        if let Some((x_mid, ffn_out)) = self.mlp.forward_with_fused_norm(
            &gdn_out,
            residual,
            crate::models::zen6_nvfp4_fused::NormSpec::from_gemma(&self.post_attention_layernorm),
        )? {
            return ffn_out + x_mid;
        }
        let x = (gdn_out + residual)?;
        let residual = &x;
        let normed = self.post_attention_layernorm.forward(&x)?;
        let ffn_out = self.mlp.forward(&normed)?;
        ffn_out + residual
    }
}
