//! Embeddings, attention, SwiGLU MLP and the post-norm encoder stack.

use hanzo_ml::{DType, Device, Module, Result, Tensor, D};
use hanzo_nn::{Embedding, LayerNorm, LayerNormConfig, Linear};
use std::sync::Arc;

use super::{
    config::NomicBertConfig,
    rotary::{apply_rope, rope_caches},
};
use crate::{
    device_map::{DeviceMappedMask, DeviceMapper},
    layers::{embedding, layer_norm, linear_b, RotaryEmbedding},
};
use hanzo_quant::ShardedVarBuilder;

/// No absolute position embeddings; RoPE in attention supplies position.
pub(super) struct NomicBertEmbeddings {
    word_embeddings: Embedding,
    token_type_embeddings: Embedding,
    emb_ln: LayerNorm,
}

impl NomicBertEmbeddings {
    pub(super) fn new(cfg: &NomicBertConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let word_embeddings = embedding(
            cfg.vocab_size,
            cfg.n_embd,
            vb.pp("embeddings").pp("word_embeddings"),
            &None,
        )?;
        let token_type_embeddings = embedding(
            cfg.type_vocab_size,
            cfg.n_embd,
            vb.pp("embeddings").pp("token_type_embeddings"),
            &None,
        )?;
        let ln_config = LayerNormConfig {
            eps: cfg.layer_norm_epsilon,
            ..Default::default()
        };
        let emb_ln = layer_norm(cfg.n_embd, ln_config, vb.pp("emb_ln"))?;

        Ok(Self {
            word_embeddings,
            token_type_embeddings,
            emb_ln,
        })
    }

    pub(super) fn forward(
        &self,
        input_ids: &Tensor,
        token_type_ids: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (batch_size, seq_len) = input_ids.dims2()?;
        let device = input_ids.device();

        let word_embeds = self.word_embeddings.forward(input_ids)?;

        // Token type embeddings (default to zeros if not provided).
        let token_type_embeds = match token_type_ids {
            Some(tids) => self.token_type_embeddings.forward(tids)?,
            None => {
                let zeros = Tensor::zeros((batch_size, seq_len), DType::U32, device)?;
                self.token_type_embeddings.forward(&zeros)?
            }
        };

        let embeddings = (word_embeds + token_type_embeds)?;
        self.emb_ln.forward(&embeddings)
    }
}

/// Fused `Wqkv`, RoPE on query and key, unchunked attention.
pub(super) struct NomicBertSelfAttention {
    wqkv: Linear,
    out_proj: Linear,
    rotary_emb: Arc<RotaryEmbedding>,
    num_heads: usize,
    head_dim: usize,
    /// NeoX (rotate-half) layout unless the config asks for interleaved pairs.
    is_neox: bool,
}

impl NomicBertSelfAttention {
    pub(super) fn new(
        cfg: &NomicBertConfig,
        rotary_emb: Arc<RotaryEmbedding>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let head_dim = cfg.head_dim();
        let all_head_size = cfg.n_head * head_dim;

        // `Wqkv` packs [query, key, value]; both projections follow `qkv_proj_bias`.
        let wqkv = linear_b(
            cfg.n_embd,
            3 * all_head_size,
            cfg.qkv_proj_bias,
            vb.pp("Wqkv"),
        )?;
        let out_proj = linear_b(
            all_head_size,
            cfg.n_embd,
            cfg.qkv_proj_bias,
            vb.pp("out_proj"),
        )?;

        Ok(Self {
            wqkv,
            out_proj,
            rotary_emb,
            num_heads: cfg.n_head,
            head_dim,
            is_neox: !cfg.rotary_emb_interleaved,
        })
    }

    fn transpose_for_scores(&self, x: &Tensor) -> Result<Tensor> {
        let (batch_size, seq_len, _) = x.dims3()?;
        x.reshape((batch_size, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)
    }

    pub(super) fn forward(
        &self,
        hidden_states: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (batch_size, seq_len, _) = hidden_states.dims3()?;

        let qkv = self.wqkv.forward(hidden_states)?;
        let qkv = qkv.chunk(3, 2)?;
        let query = self.transpose_for_scores(&qkv[0])?.contiguous()?;
        let key = self.transpose_for_scores(&qkv[1])?.contiguous()?;
        let value = self.transpose_for_scores(&qkv[2])?.contiguous()?;

        let (query, key) = apply_rope(&self.rotary_emb, &query, &key, self.is_neox)?;

        // Scaled dot-product attention (bidirectional).
        let key_t = key.transpose(2, 3)?.contiguous()?;
        let attention_scores = query.matmul(&key_t)?;
        let scale = (self.head_dim as f64).sqrt();
        let attention_scores = (attention_scores / scale)?;

        // Reassigned, not shadowed, so the unmasked scores are freed before softmax.
        let mut attention_scores = attention_scores;
        if let Some(mask) = attention_mask {
            attention_scores = attention_scores.broadcast_add(mask)?;
        }

        let attention_probs = hanzo_nn::ops::softmax(&attention_scores, D::Minus1)?;
        let context = attention_probs.matmul(&value)?;
        let context = context.transpose(1, 2)?;
        let context = context.reshape((batch_size, seq_len, self.num_heads * self.head_dim))?;

        self.out_proj.forward(&context)
    }
}

/// `fc2(fc11(x) * silu(fc12(x)))`: `fc12` is the gate.
pub(super) struct NomicBertMlp {
    fc11: Linear,
    fc12: Linear,
    fc2: Linear,
}

impl NomicBertMlp {
    pub(super) fn new(cfg: &NomicBertConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let fc11 = linear_b(cfg.n_embd, cfg.n_inner, cfg.mlp_fc1_bias, vb.pp("fc11"))?;
        let fc12 = linear_b(cfg.n_embd, cfg.n_inner, cfg.mlp_fc1_bias, vb.pp("fc12"))?;
        let fc2 = linear_b(cfg.n_inner, cfg.n_embd, cfg.mlp_fc2_bias, vb.pp("fc2"))?;
        Ok(Self { fc11, fc12, fc2 })
    }

    pub(super) fn forward(&self, hidden_states: &Tensor) -> Result<Tensor> {
        let up = self.fc11.forward(hidden_states)?;
        let gate = self.fc12.forward(hidden_states)?.silu()?;
        let hidden_states = up.mul(&gate)?;
        self.fc2.forward(&hidden_states)
    }
}

/// Post-norm block (`prenorm = false`).
pub(super) struct NomicBertLayer {
    attn: NomicBertSelfAttention,
    mlp: NomicBertMlp,
    norm1: LayerNorm,
    norm2: LayerNorm,
}

impl NomicBertLayer {
    pub(super) fn new(
        cfg: &NomicBertConfig,
        rotary_emb: Arc<RotaryEmbedding>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let attn = NomicBertSelfAttention::new(cfg, rotary_emb, vb.pp("attn"))?;
        let mlp = NomicBertMlp::new(cfg, vb.pp("mlp"))?;
        let ln_config = LayerNormConfig {
            eps: cfg.layer_norm_epsilon,
            ..Default::default()
        };
        let norm1 = layer_norm(cfg.n_embd, ln_config, vb.pp("norm1"))?;
        let norm2 = layer_norm(cfg.n_embd, ln_config, vb.pp("norm2"))?;
        Ok(Self {
            attn,
            mlp,
            norm1,
            norm2,
        })
    }

    pub(super) fn forward(
        &self,
        hidden_states: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let attn_output = self.attn.forward(hidden_states, attention_mask)?;
        let hidden_states = self.norm1.forward(&(attn_output + hidden_states)?)?;
        let mlp_output = self.mlp.forward(&hidden_states)?;
        self.norm2.forward(&(mlp_output + hidden_states)?)
    }
}

/// Nomic-BERT encoder (stack of post-norm transformer layers).
pub(super) struct NomicBertEncoder {
    layers: Vec<NomicBertLayer>,
}

impl NomicBertEncoder {
    pub(super) fn new(
        cfg: &NomicBertConfig,
        vb: ShardedVarBuilder,
        mapper: &dyn DeviceMapper,
        real_device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let ropes = rope_caches(cfg, mapper, real_device, dtype)?;

        let vb_l = vb.pp("layers");
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for layer_idx in 0..cfg.n_layer {
            let device = mapper.device_for(layer_idx, false).unwrap_or(real_device);
            let rotary_emb = ropes
                .get(&device.location())
                .expect("No RoPE for device location!")
                .clone();
            layers.push(NomicBertLayer::new(
                cfg,
                rotary_emb,
                mapper.set_device(layer_idx, vb_l.pp(layer_idx), false),
            )?);
        }
        Ok(Self { layers })
    }

    pub(super) fn forward(
        &self,
        hidden_states: &Tensor,
        attention_mask: &DeviceMappedMask,
        mapper: &dyn DeviceMapper,
    ) -> Result<Tensor> {
        let mut hidden_states = hidden_states.clone();
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // Layers may be split across devices.
            hidden_states = mapper.map(hidden_states, layer_idx)?;
            let mask = attention_mask.get(hidden_states.device());
            hidden_states = layer.forward(&hidden_states, mask.as_option_tensor())?;
        }
        Ok(hidden_states)
    }
}
