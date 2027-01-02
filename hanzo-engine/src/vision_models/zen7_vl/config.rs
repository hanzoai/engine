//! Configuration for the Zen 7 native multimodal vision tower (`qwen4_moe_vision`).
//!
//! Deserializes `vision_config` and multimodal token IDs from Zen 7 `config.json` snapshots
//! byte-for-byte while staying backward-compatible with text-only checkpoints where
//! `vision_config` is absent or `null`, or `language_model_only` is `true`.

use hanzo_ml::Result;
use hanzo_quant::QuantizedConfig;
use serde::{Deserialize, Serialize};

use crate::layers::Activation;
use crate::serde_default_fn;

serde_default_fn!(
    Activation,
    default_vision_hidden_act,
    Activation::GeluPytorchTanh
);
serde_default_fn!(usize, default_in_channels, 3);
serde_default_fn!(usize, default_depth, 27);
serde_default_fn!(usize, default_hidden_size, 1152);
serde_default_fn!(usize, default_out_hidden_size, 2048);
serde_default_fn!(usize, default_intermediate_size, 4304);
serde_default_fn!(usize, default_num_heads, 16);
serde_default_fn!(usize, default_patch_size, 16);
serde_default_fn!(usize, default_spatial_merge_size, 2);
serde_default_fn!(usize, default_temporal_patch_size, 2);
serde_default_fn!(usize, default_num_position_embeddings, 2304);
serde_default_fn!(f64, default_initializer_range, 0.02);
serde_default_fn!(u32, default_vision_start_token_id, 248_053);
serde_default_fn!(u32, default_vision_end_token_id, 248_054);
serde_default_fn!(u32, default_image_token_id, 248_056);
serde_default_fn!(u32, default_video_token_id, 248_057);

/// Exact `vision_config` block for Zen 7 (`qwen4_moe_vision`: 27-layer ViT `1152 -> 2048`,
/// `patch_size=16`, `spatial_merge_size=2`, `temporal_patch_size=2`, `num_position_embeddings=2304`).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Zen7VisionConfig {
    #[serde(default)]
    pub model_type: Option<String>,
    #[serde(default = "default_depth")]
    pub depth: usize,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_out_hidden_size")]
    pub out_hidden_size: usize,
    #[serde(default = "default_vision_hidden_act")]
    pub hidden_act: Activation,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_num_heads")]
    pub num_heads: usize,
    #[serde(default = "default_in_channels", alias = "in_chans")]
    pub in_channels: usize,
    #[serde(default = "default_initializer_range")]
    pub initializer_range: f64,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_spatial_merge_size")]
    pub spatial_merge_size: usize,
    #[serde(default = "default_temporal_patch_size")]
    pub temporal_patch_size: usize,
    #[serde(default = "default_num_position_embeddings")]
    pub num_position_embeddings: usize,
    #[serde(default)]
    pub deepstack_visual_indexes: Vec<usize>,
}

impl Zen7VisionConfig {
    /// Expected HF `model.visual.*` tensor names for this vision configuration.
    ///
    /// For the canonical Zen 7 27-layer ViT (`deepstack_visual_indexes = []`), this yields
    /// exactly `333` tensors (`27 * 12` block tensors + `6` merger tensors + `2` patch_embed
    /// tensors + `1` pos_embed weight).
    #[cfg(test)]
    pub fn expected_visual_tensor_names(&self) -> Vec<String> {
        let mut names = Vec::with_capacity(
            self.depth * 12 + 9 + self.deepstack_visual_indexes.len() * 6,
        );
        names.push("model.visual.patch_embed.proj.weight".to_string());
        names.push("model.visual.patch_embed.proj.bias".to_string());
        names.push("model.visual.pos_embed.weight".to_string());
        for i in 0..self.depth {
            for suffix in [
                "attn.proj.bias",
                "attn.proj.weight",
                "attn.qkv.bias",
                "attn.qkv.weight",
                "mlp.linear_fc1.bias",
                "mlp.linear_fc1.weight",
                "mlp.linear_fc2.bias",
                "mlp.linear_fc2.weight",
                "norm1.bias",
                "norm1.weight",
                "norm2.bias",
                "norm2.weight",
            ] {
                names.push(format!("model.visual.blocks.{i}.{suffix}"));
            }
        }
        for suffix in [
            "linear_fc1.bias",
            "linear_fc1.weight",
            "linear_fc2.bias",
            "linear_fc2.weight",
            "norm.bias",
            "norm.weight",
        ] {
            names.push(format!("model.visual.merger.{suffix}"));
        }
        for i in 0..self.deepstack_visual_indexes.len() {
            for suffix in [
                "linear_fc1.bias",
                "linear_fc1.weight",
                "linear_fc2.bias",
                "linear_fc2.weight",
                "norm.bias",
                "norm.weight",
            ] {
                names.push(format!("model.visual.deepstack_merger_list.{i}.{suffix}"));
            }
        }
        names.sort();
        names
    }

    /// Estimate parameter count of the vision tower (used by `DeviceMappedModelLoader`).
    pub fn total_weight_elems(&self) -> usize {
        let merged = self.hidden_size * self.spatial_merge_size.pow(2);
        let patch_embed = self.in_channels
            * self.hidden_size
            * self.temporal_patch_size
            * self.patch_size
            * self.patch_size
            + self.hidden_size;
        let pos_embed = self.num_position_embeddings * self.hidden_size;
        let block = {
            let norms = 4 * self.hidden_size;
            let qkv = self.hidden_size * self.hidden_size * 3 + self.hidden_size * 3;
            let proj = self.hidden_size * self.hidden_size + self.hidden_size;
            let fc1 = self.hidden_size * self.intermediate_size + self.intermediate_size;
            let fc2 = self.hidden_size * self.intermediate_size + self.hidden_size;
            norms + qkv + proj + fc1 + fc2
        };
        let merger = {
            let norm = 2 * self.hidden_size;
            let fc1 = merged * merged + merged;
            let fc2 = merged * self.out_hidden_size + self.out_hidden_size;
            norm + fc1 + fc2
        };
        let ds_merger = {
            let norm = 2 * merged;
            let fc1 = merged * merged + merged;
            let fc2 = merged * self.out_hidden_size + self.out_hidden_size;
            norm + fc1 + fc2
        };
        patch_embed
            + pos_embed
            + block * self.depth
            + merger
            + ds_merger * self.deepstack_visual_indexes.len()
    }
}

/// Top-level Zen 7 multimodal `config.json` combining the Zen 7 MoE text backbone with an
/// optional native `qwen4_moe_vision` vision tower.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub(crate) struct Zen7VLConfig {
    pub(crate) text_config: crate::models::zen6::TextConfig,
    #[serde(default)]
    pub(crate) vision_config: Option<Zen7VisionConfig>,
    #[serde(default)]
    pub(crate) language_model_only: Option<bool>,
    #[serde(default)]
    pub(crate) architectures: Vec<String>,
    #[serde(default)]
    pub(crate) model_type: Option<String>,
    #[serde(default = "default_vision_start_token_id")]
    pub(crate) vision_start_token_id: u32,
    #[serde(default = "default_vision_end_token_id")]
    pub(crate) vision_end_token_id: u32,
    #[serde(default = "default_image_token_id")]
    pub(crate) image_token_id: u32,
    #[serde(default = "default_video_token_id")]
    pub(crate) video_token_id: u32,
    #[serde(default)]
    pub(crate) tie_word_embeddings: bool,
    #[serde(default)]
    pub(crate) quantization_config: Option<serde_json::Value>,
    #[serde(default)]
    pub(crate) quantization: Option<serde_json::Value>,
    #[serde(default)]
    pub(crate) zen7_loop: Option<crate::models::zen7_loop::LoopConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) zen8_growth: Option<crate::models::growth_sidecar::Zen8GrowthConfig>,
}

impl Zen7VLConfig {
    /// Returns `true` when the checkpoint declares a live vision tower (`vision_config` is
    /// present and `language_model_only` is not explicitly `true`).
    pub(crate) fn has_vision(&self) -> bool {
        self.vision_config.is_some() && !self.language_model_only.unwrap_or(false)
    }

    /// Extract the text backbone configuration accepted by [`crate::models::quantized_zen6::ModelWeights`].
    pub(crate) fn to_text_model_config(&self) -> crate::models::zen6::Config {
        crate::models::zen6::Config {
            text_config: self.text_config.clone(),
            architectures: self.architectures.clone(),
            quantization_config: self.quantization_config.clone(),
            quantization: self.quantization.clone(),
            zen7_loop: self.zen7_loop.clone(),
            zen8_growth: self.zen8_growth.clone(),
            shared_global_kv: self.text_config.shared_global_kv,
        }
    }

    /// Parse the checkpoint's optional quantization config (ModelOpt / MLX AFQ).
    pub(crate) fn quant(&self) -> Result<Option<QuantizedConfig>> {
        self.quantization_config
            .as_ref()
            .or(self.quantization.as_ref())
            .cloned()
            .map(serde_json::from_value)
            .transpose()
            .map_err(|e| hanzo_ml::Error::Msg(format!("zen7_vl quantization_config: {e}")))
    }
}
