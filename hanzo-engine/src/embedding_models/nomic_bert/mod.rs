//! Nomic-BERT encoder per nomic-ai/nomic-bert-2048; callers add the search_query/search_document prefixes.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

mod config;
mod layers;
mod rotary;
#[cfg(test)]
mod tests;

pub use config::NomicBertConfig;

use hanzo_ml::{DType, Device, Result, Tensor};
use std::sync::Arc;

use self::layers::{NomicBertEmbeddings, NomicBertEncoder};
use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::AttentionMask,
    device_map::{DeviceMappedMask, DeviceMapper},
    paged_attention::AttentionImplementation,
    pipeline::{
        text_models_inputs_processor::FlashParams, EmbeddingModel, IsqModel, NormalLoadingMetadata,
    },
};
use hanzo_quant::{QuantMethod, ShardedVarBuilder};

// Finite so BF16 attention scores do not turn into NaN.
const MASKED_SCORE: f32 = -10000.0;

/// Main Nomic-BERT model for embeddings.
pub struct NomicBertEmbeddingModel {
    embeddings: NomicBertEmbeddings,
    encoder: NomicBertEncoder,
    device: Device,
    cfg: NomicBertConfig,
    mapper: Box<dyn DeviceMapper + Send + Sync>,
}

impl NomicBertEmbeddingModel {
    pub fn new(
        cfg: &NomicBertConfig,
        vb: ShardedVarBuilder,
        _is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        if !matches!(attention_mechanism, AttentionImplementation::Eager) {
            hanzo_ml::bail!("Nomic-BERT embedding model only supports Eager attention");
        }
        if cfg.prenorm {
            hanzo_ml::bail!(
                "Nomic-BERT embedding model only supports post-norm blocks (prenorm = false)"
            );
        }
        if cfg.activation_function != "swiglu" {
            hanzo_ml::bail!(
                "Nomic-BERT embedding model only supports the `swiglu` activation, got `{}`",
                cfg.activation_function
            );
        }
        if cfg.n_head == 0 || cfg.n_embd == 0 || !cfg.n_embd.is_multiple_of(cfg.n_head) {
            hanzo_ml::bail!("n_embd must be nonzero and divisible by a nonzero n_head");
        }
        let rotary_dim = cfg.rotary_dim();
        if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) || rotary_dim > cfg.head_dim() {
            hanzo_ml::bail!(
                "rotary_emb_fraction must yield an even rotary dim within the head dim, got {rotary_dim}"
            );
        }

        let mapper = normal_loading_metadata.mapper;
        let dtype = vb.dtype();

        let embeddings = NomicBertEmbeddings::new(cfg, mapper.set_nm_device(vb.clone(), false))?;
        let encoder = NomicBertEncoder::new(
            cfg,
            vb.pp("encoder"),
            &*mapper,
            &normal_loading_metadata.real_device,
            dtype,
        )?;

        Ok(Self {
            embeddings,
            encoder,
            device: normal_loading_metadata.real_device,
            cfg: cfg.clone(),
            mapper,
        })
    }

    /// Additive padding mask, as in the BERT encoder.
    fn make_attention_mask(&self, input_ids: &Tensor) -> Result<Option<Tensor>> {
        let (batch_size, seq_len) = input_ids.dims2()?;

        let attention_mask = if let Some(pad_id) = self.cfg.pad_token_id {
            // 1 for real tokens, 0 for padding.
            let mask = input_ids.ne(pad_id as u32)?;
            mask.to_dtype(DType::F32)?
        } else {
            Tensor::ones((batch_size, seq_len), DType::F32, input_ids.device())?
        };

        // Expand to [batch_size, 1, 1, seq_len] for broadcasting.
        let extended_mask = attention_mask.unsqueeze(1)?.unsqueeze(2)?;

        let ones = Tensor::ones_like(&extended_mask)?;
        let inverted = ones.sub(&extended_mask)?;
        let mask_value = Tensor::new(MASKED_SCORE, input_ids.device())?;
        let extended_mask = inverted.broadcast_mul(&mask_value)?;

        Ok(Some(extended_mask))
    }
}

impl EmbeddingModel for NomicBertEmbeddingModel {
    fn forward(&self, input_ids: &Tensor, _flash_params: &FlashParams) -> Result<Tensor> {
        let hidden_states = self.embeddings.forward(input_ids, None)?;

        let attention_mask = self.make_attention_mask(input_ids)?;
        let attention_mask = match attention_mask {
            Some(mask) => AttentionMask::Custom(mask.to_dtype(hidden_states.dtype())?),
            None => AttentionMask::None,
        };
        // One mask copy per layer device.
        let attention_mask = DeviceMappedMask::new(attention_mask, &*self.mapper)?;

        // Full token states (pooling is in the pipeline), returned on `device()`.
        self.encoder
            .forward(&hidden_states, &attention_mask, &*self.mapper)?
            .to_device(&self.device)
    }

    fn device(&self) -> &Device {
        &self.device
    }
}

impl IsqModel for NomicBertEmbeddingModel {
    fn get_layers(
        &mut self,
    ) -> (
        Vec<(&mut Arc<dyn QuantMethod>, Option<usize>)>,
        &dyn DeviceMapper,
    ) {
        // Nomic-BERT uses plain (unquantized) linears in this implementation.
        (Vec::new(), &*self.mapper)
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn imatrix_names(&self) -> Result<Vec<Option<String>>> {
        Ok(Vec::new())
    }
}

impl AnyMoeBaseModelMixin for NomicBertEmbeddingModel {}
