//! Loader for `NomicBertModel` checkpoints.

use std::fmt::Debug;

use anyhow::Result;
use hanzo_ml::DType;
use hanzo_quant::ShardedVarBuilder;
use regex::Regex;

use super::{AutoDeviceMapParams, DeviceMappedModelLoader, EmbeddingModel, EmbeddingModelLoader};
use crate::{
    embedding_models::nomic_bert::{NomicBertConfig, NomicBertEmbeddingModel},
    matformer::MatformerSliceConfig,
    paged_attention::{AttentionImplementation, ModelConfigLike, ModelConfigMetadata},
    pipeline::{isq::IsqModelLoader, NormalLoadingMetadata},
};

macro_rules! bias_if {
    ($cond:expr, $size:expr) => {
        if $cond {
            $size
        } else {
            0
        }
    };
}

/// [`EmbeddingModelLoader`] for `NomicBertModel` checkpoints.
pub struct NomicBertLoader;

impl EmbeddingModelLoader for NomicBertLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn EmbeddingModel + Send + Sync>> {
        let cfg: NomicBertConfig = serde_json::from_str(config)?;

        Ok(Box::new(NomicBertEmbeddingModel::new(
            &cfg,
            vb,
            self.is_gptx(config)?,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }
    fn is_gptx(&self, _: &str) -> Result<bool> {
        Ok(false)
    }
    fn has_causal_attention(&self, _: &str) -> Result<bool> {
        Ok(false)
    }
    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        let cfg: NomicBertConfig = serde_json::from_str(config)?;
        Ok(Box::new(cfg))
    }
}

impl IsqModelLoader for NomicBertLoader {
    // The Nomic-BERT encoder uses plain (unquantized) linears, so there is nothing to ISQ.
    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        Ok(Vec::new())
    }
    fn immediate_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        Ok(Vec::new())
    }
}

impl DeviceMappedModelLoader for NomicBertLoader {
    fn mapped_max_act_size_elems(
        &self,
        config: &str,
        params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        let AutoDeviceMapParams::Text {
            max_seq_len,
            max_batch_size,
        } = params
        else {
            anyhow::bail!("Expected text AutoDeviceMapParams for this model!")
        };

        let cfg: NomicBertConfig = serde_json::from_str(config)?;

        // Nomic-BERT attention is not chunked, so budget the whole score matrix.
        Ok(max_batch_size * cfg.n_head * max_seq_len.pow(2))
    }

    fn non_mapped_max_act_size_elems(
        &self,
        _config: &str,
        _params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        Ok(0)
    }

    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        _weight_pack_factor: usize,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg: NomicBertConfig = serde_json::from_str(config)?;

        let elems = {
            // No ISQ weights, so the pack factor must not shrink these estimates.
            let word = cfg.n_embd * cfg.vocab_size;
            let token_type = cfg.n_embd * cfg.type_vocab_size;
            // Embedding LayerNorm `emb_ln` (weight + bias). No absolute position embeddings.
            let norm = 2 * cfg.n_embd;
            word + token_type + norm
        };
        Ok(elems * dtype.size_in_bytes())
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        _weight_pack_factor: usize,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        let cfg: NomicBertConfig = serde_json::from_str(config)?;

        let h = cfg.n_embd;
        let i = cfg.n_inner;
        let per_layer_elems = {
            // Unquantized linears; `Wqkv` and `out_proj` biases share `qkv_proj_bias`.
            let wqkv = h * (3 * h) + bias_if!(cfg.qkv_proj_bias, 3 * h);
            let out_proj = h * h + bias_if!(cfg.qkv_proj_bias, h);
            // SwiGLU: fc11 (up) and fc12 (gate) share the fc1 bias flag; fc2 the fc2 flag.
            let fc11 = h * i + bias_if!(cfg.mlp_fc1_bias, i);
            let fc12 = h * i + bias_if!(cfg.mlp_fc1_bias, i);
            let fc2 = i * h + bias_if!(cfg.mlp_fc2_bias, h);
            // Post-attention LayerNorm + post-FFN LayerNorm (weight + bias each).
            let norms = 2 * (2 * h);
            wqkv + out_proj + fc11 + fc12 + fc2 + norms
        };
        Ok(vec![per_layer_elems * dtype.size_in_bytes(); cfg.n_layer])
    }

    fn num_layers(&self, config: &str) -> Result<usize> {
        let cfg: NomicBertConfig = serde_json::from_str(config)?;
        Ok(cfg.n_layer)
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg: NomicBertConfig = serde_json::from_str(config)?;

        if cfg.n_head == 0 || cfg.n_embd == 0 || !cfg.n_embd.is_multiple_of(cfg.n_head) {
            anyhow::bail!("n_embd must be nonzero and divisible by a nonzero n_head");
        }
        let head_dim = cfg.n_embd / cfg.n_head;
        let cfg = ModelConfigMetadata {
            max_seq_len: cfg.n_positions,
            num_layers: cfg.n_layer,
            hidden_size: cfg.n_embd,
            num_kv_heads: cfg.n_head,
            num_attn_heads: cfg.n_head,
            sliding_window: None,
            k_head_dim: head_dim,
            v_head_dim: head_dim,
            kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
        };

        Ok(Box::new(cfg))
    }
}
