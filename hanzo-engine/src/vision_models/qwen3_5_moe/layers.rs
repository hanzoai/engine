//! Attention and hybrid decoder layers for Qwen3.5 MoE / Zen 7 vision-language models.

use std::sync::Arc;

use hanzo_ml::{Device, Module, Result, Tensor, D};
use hanzo_quant::{
    ColumnParallelLayer, QuantMethod, QuantizedConfig, RowParallelLayer, ShardedVarBuilder,
};

use super::{
    config::TextConfig,
    moe::{Mlp, MoeOrMlp, SparseMoeBlock},
};
use crate::{
    attention::{AttentionMask, SdpaParams},
    device_map::DeviceMapper,
    layers::{GemmaRmsNorm, Qwen3VLRotaryEmbedding, Sdpa},
    models::{
        gdn::{GatedDeltaNet, GdnConfig, GdnLayerCache},
        zen6_nvfp4_fused::{try_fused_rms_norm_qkv_with_policy, NormSpec},
    },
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

    /// Load from varbuilders already placed on their device: `vb_quant` carries projections,
    /// `vb_plain` carries the norms.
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

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_test_parts(
        q_proj: Arc<dyn QuantMethod>,
        k_proj: Arc<dyn QuantMethod>,
        v_proj: Arc<dyn QuantMethod>,
        o_proj: Arc<dyn QuantMethod>,
        q_norm: GemmaRmsNorm,
        k_norm: GemmaRmsNorm,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rotary_emb: Arc<Qwen3VLRotaryEmbedding>,
    ) -> Self {
        Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            num_heads,
            num_kv_heads,
            head_dim,
            rotary_emb,
            paged_attn: None,
            sdpa_params: SdpaParams {
                n_kv_groups: num_heads / num_kv_heads,
                softcap: None,
                softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                sliding_window: None,
                sinks: None,
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward(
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
    pub(super) fn forward_with_fused_norm(
        &self,
        x: &Tensor,
        norm: NormSpec<'_>,
        attention_mask: &AttentionMask,
        cos_sin: &(Tensor, Tensor),
        kv_cache: &mut KvCache,
        metadata: Option<((Tensor, Tensor), &PagedAttentionInputMetadata)>,
        flash_params: &FlashParams,
    ) -> Result<Option<Tensor>> {
        self.forward_with_fused_norm_with_policy(
            x,
            norm,
            attention_mask,
            cos_sin,
            kv_cache,
            metadata,
            flash_params,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_with_fused_norm_with_policy(
        &self,
        x: &Tensor,
        norm: NormSpec<'_>,
        attention_mask: &AttentionMask,
        cos_sin: &(Tensor, Tensor),
        kv_cache: &mut KvCache,
        metadata: Option<((Tensor, Tensor), &PagedAttentionInputMetadata)>,
        flash_params: &FlashParams,
        require_native: bool,
    ) -> Result<Option<Tensor>> {
        let (b_sz, seq_len, _) = x.dims3()?;
        let Some((q_gate, k, v)) = try_fused_rms_norm_qkv_with_policy(
            x,
            norm,
            &*self.q_proj,
            &*self.k_proj,
            &*self.v_proj,
            require_native,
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

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_from_qkv(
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

// ====================== Decoder Layer ======================

pub(super) enum LayerImpl {
    FullAttention(FullAttention),
    LinearAttention(GatedDeltaNet),
}

pub(super) struct DecoderLayer {
    pub(super) layer_impl: LayerImpl,
    pub(super) input_layernorm: GemmaRmsNorm,
    pub(super) post_attention_layernorm: GemmaRmsNorm,
    pub(super) mlp: MoeOrMlp,
}

impl DecoderLayer {
    /// One full-attention block off varbuilders already placed on their device (used by MTP).
    /// Supports both MoE (`mlp.gate.weight` present) and dense MLP (`mlp.gate_proj.*`) layers.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_full_attention(
        vb_quant: ShardedVarBuilder,
        vb_plain: ShardedVarBuilder,
        cfg: &TextConfig,
        device: &Device,
        rotary_emb: Arc<Qwen3VLRotaryEmbedding>,
        paged_attn: Option<PagedAttention>,
        comm: &Arc<hanzo_quant::Comm>,
        add_unit_offset: bool,
    ) -> Result<Self> {
        let vb_mlp = vb_quant.pp("mlp");
        let is_moe = vb_mlp.pp("gate").contains_tensor("weight");
        let mlp = if is_moe {
            MoeOrMlp::Moe(SparseMoeBlock::load_parts(
                cfg,
                vb_mlp,
                device.clone(),
                false,
                comm,
            )?)
        } else {
            let inter = cfg
                .intermediate_size
                .unwrap_or(cfg.shared_expert_intermediate_size);
            MoeOrMlp::Mlp(Mlp::new(
                vb_mlp,
                cfg.hidden_size,
                inter,
                &cfg.quantization_config,
                cfg.hidden_act,
                comm,
            )?)
        };
        Ok(Self {
            layer_impl: LayerImpl::FullAttention(FullAttention::load_parts(
                vb_quant,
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
            mlp,
        })
    }

    pub(super) fn rotary_emb(&self) -> Option<&Arc<Qwen3VLRotaryEmbedding>> {
        match &self.layer_impl {
            LayerImpl::FullAttention(attn) => Some(&attn.rotary_emb),
            LayerImpl::LinearAttention(_) => None,
        }
    }

    fn finish_mlp(&self, sub_out: &Tensor, residual: &Tensor) -> Result<Tensor> {
        if let Some((x_mid, ffn_out)) = self.mlp.forward_with_fused_norm(
            sub_out,
            residual,
            NormSpec::from_gemma(&self.post_attention_layernorm),
        )? {
            return ffn_out + x_mid;
        }
        let x = (sub_out + residual)?;
        let normed = self.post_attention_layernorm.forward(&x)?;
        let ffn_out = self.mlp.forward(&normed)?;
        ffn_out + x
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
            NormSpec::from_gemma(&self.input_layernorm),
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
        self.finish_mlp(&attn_out, residual)
    }

    pub(super) fn forward_linear(&self, x: &Tensor, cache: &mut GdnLayerCache) -> Result<Tensor> {
        let gdn = match &self.layer_impl {
            LayerImpl::LinearAttention(gdn) => gdn,
            _ => hanzo_ml::bail!("Expected linear attention layer"),
        };
        let residual = x;
        let gdn_out = if let Some(out) = gdn.forward_with_fused_norm_and_zen8_hook(
            x,
            NormSpec::from_gemma(&self.input_layernorm),
            cache,
            None,
        )? {
            out
        } else {
            let x = self.input_layernorm.forward(x)?;
            gdn.forward(&x, cache)?
        };
        self.finish_mlp(&gdn_out, residual)
    }
}
