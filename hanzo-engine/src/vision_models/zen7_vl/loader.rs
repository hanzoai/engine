//! [`MultimodalModelLoader`] implementation for Zen 7 multimodal checkpoints (`Zen7VLLoader`).
//!
//! Reuses [`Zen6Loader::sizes`] for the hybrid GDN + QSA + MoE + PLE text backbone sizing and
//! adds the `qwen4_moe_vision` ViT tower sizing when `vision_config` is present.

use std::fmt::Debug;
use std::sync::Arc;

use anyhow::Result;
use hanzo_ml::DType;
use hanzo_quant::ShardedVarBuilder;
use regex::Regex;

use crate::attention::ATTENTION_CHUNK_SIZE;
use crate::matformer::MatformerSliceConfig;
use crate::paged_attention::{
    AttentionImplementation, KvLayers, ModelConfigLike, ModelConfigMetadata,
};
use crate::pipeline::{
    AutoDeviceMapParams, DeviceMappedModelLoader, IsqModelLoader, Modalities, MultimodalModel,
    MultimodalModelLoader, MultimodalPromptPrefixer, NonMappedSubModel, NormalLoadingMetadata,
    Processor, SupportedModality, Zen6Loader,
};
use crate::vision_models::preprocessor_config::PreProcessorConfig;
use crate::vision_models::processor_config::ProcessorConfig;

use super::{Zen7VLConfig, Zen7VLModel, Zen7VLProcessor};

/// [`MultimodalModelLoader`] for Zen 7 (35B-A3B hybrid GDN + QSA + MoE + PLE + `qwen4_moe_vision`).
pub struct Zen7VLLoader;

pub struct Zen7VLPrefixer;

impl MultimodalPromptPrefixer for Zen7VLPrefixer {
    // No-op: with MessagesAction::Keep, the Zen 7 chat template renders
    // `<|vision_start|><|image_pad|><|vision_end|>` and
    // `<|vision_start|><|video_pad|><|vision_end|>` directly.
}

impl Zen7VLLoader {
    fn parse_cfg(config: &str) -> Result<Zen7VLConfig> {
        Ok(serde_json::from_str(config)?)
    }
}

impl MultimodalModelLoader for Zen7VLLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        let cfg = Self::parse_cfg(config)?;
        Ok(Box::new(Zen7VLModel::new(
            &cfg,
            vb,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn is_gptx(&self, _config: &str) -> bool {
        true
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(Self::parse_cfg(config)?))
    }

    fn get_processor(
        &self,
        _model_config: &str,
        _processor_config: Option<ProcessorConfig>,
        _preprocessor_config: PreProcessorConfig,
        max_edge: Option<u32>,
    ) -> Arc<dyn Processor + Send + Sync> {
        Arc::new(Zen7VLProcessor::new(max_edge))
    }

    fn supports_paged_attention(&self, _config: &str) -> bool {
        true
    }

    fn supports_prefix_cacher(&self, _config: &str) -> bool {
        true
    }

    fn prefixer(&self, _config: &str) -> Arc<dyn MultimodalPromptPrefixer> {
        Arc::new(Zen7VLPrefixer)
    }

    fn modalities(&self, config: &str) -> Result<Modalities> {
        let cfg = Self::parse_cfg(config)?;
        let input = if cfg.has_vision() {
            vec![SupportedModality::Text, SupportedModality::Vision]
        } else {
            vec![SupportedModality::Text]
        };
        Ok(Modalities {
            input,
            output: vec![SupportedModality::Text],
        })
    }
}

impl IsqModelLoader for Zen7VLLoader {
    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        Ok(Vec::new())
    }

    fn immediate_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        Ok(Vec::new())
    }
}

impl DeviceMappedModelLoader for Zen7VLLoader {
    fn mapped_max_act_size_elems(
        &self,
        config: &str,
        params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        let cfg = Self::parse_cfg(config)?;
        let t = &cfg.text_config;
        let (max_seq_len, max_batch_size, img_tokens) = match params {
            AutoDeviceMapParams::Multimodal {
                max_seq_len,
                max_batch_size,
                max_image_shape,
                max_num_images,
            } => {
                let img = cfg.vision_config.as_ref().map_or(0, |vc| {
                    let gh = (max_image_shape.0 / vc.patch_size) / vc.spatial_merge_size;
                    let gw = (max_image_shape.1 / vc.patch_size) / vc.spatial_merge_size;
                    gh * gw * max_num_images
                });
                (*max_seq_len, *max_batch_size, img)
            }
            AutoDeviceMapParams::Text {
                max_seq_len,
                max_batch_size,
            } => (*max_seq_len, *max_batch_size, 0),
        };
        let tokens = (max_seq_len + img_tokens).min(ATTENTION_CHUNK_SIZE) * max_batch_size;
        let streams = t.hc_count * t.hidden_size;
        let moe = t.num_experts_per_tok * 2 * t.moe_intermediate_size;
        Ok(tokens * (streams + moe))
    }

    fn non_mapped_max_act_size_elems(
        &self,
        config: &str,
        params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        let cfg = Self::parse_cfg(config)?;
        let Some(ref vc) = cfg.vision_config else {
            return Ok(0);
        };
        let AutoDeviceMapParams::Multimodal {
            max_batch_size,
            max_image_shape,
            max_num_images,
            ..
        } = params
        else {
            return Ok(0);
        };
        let gh = max_image_shape.0 / vc.patch_size;
        let gw = max_image_shape.1 / vc.patch_size;
        let img_seq_len = gh * gw;
        Ok((max_batch_size * max_num_images) * vc.num_heads * img_seq_len * img_seq_len)
    }

    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        _weight_pack_factor: usize,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let (_, text_rest) = Zen6Loader::sizes(config)?;
        let cfg = Self::parse_cfg(config)?;
        let vision_bytes = if cfg.has_vision() {
            cfg.vision_config
                .as_ref()
                .map_or(0, |vc| vc.total_weight_elems() * dtype.size_in_bytes())
        } else {
            0
        };
        Ok(text_rest + vision_bytes)
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        _dtype: DType,
        _weight_pack_factor: usize,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        Ok(Zen6Loader::sizes(config)?.0)
    }

    fn num_layers(&self, config: &str) -> Result<usize> {
        Ok(Self::parse_cfg(config)?.text_config.num_hidden_layers)
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg = Self::parse_cfg(config)?;
        let t = &cfg.text_config;
        let attention_layers: Vec<usize> = (0..t.num_hidden_layers)
            .filter(|&i| t.attention(i))
            .collect();
        let meta = ModelConfigMetadata {
            max_seq_len: t.yarn()?.map_or(t.max_position_embeddings, |y| y.context()),
            num_layers: t.num_hidden_layers,
            hidden_size: t.hidden_size,
            num_kv_heads: t.num_key_value_heads,
            num_attn_heads: t.num_attention_heads,
            sliding_window: None,
            k_head_dim: t.head_dim,
            v_head_dim: t.head_dim,
            kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
        };
        let kv = KvLayers::new(meta, attention_layers);
        if let Some(plan) = t.shared_global_kv_plan(cfg.text_config.shared_global_kv)? {
            Ok(Box::new(kv.with_shared_global_donor(
                plan.donor_layer(),
                plan.share_qsa_index(),
            )))
        } else {
            Ok(Box::new(kv))
        }
    }

    fn non_mapped_sub_models(&self) -> Option<Vec<NonMappedSubModel>> {
        Some(vec![NonMappedSubModel::Vision])
    }
}
