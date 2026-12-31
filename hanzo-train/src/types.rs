//! Tinker-shaped value types for the training API.
//!
//! These mirror the four Tinker primitives' data contracts:
//! `Datum`, `LoraConfig`, `AdamParams`, `SamplingParams`. They are plain values
//! (no engine coupling) so the pure batching / masking / shape logic is testable
//! in isolation.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::qat::QatConfig;

/// A tokenized model input. Mirrors Tinker's `ModelInput` (the token half of a `Datum`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
pub struct ModelInput {
    pub tokens: Vec<u32>,
}

impl ModelInput {
    pub fn from_ints(tokens: impl Into<Vec<u32>>) -> Self {
        Self {
            tokens: tokens.into(),
        }
    }

    pub fn to_ints(&self) -> &[u32] {
        &self.tokens
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn append_int(&mut self, token: u32) {
        self.tokens.push(token);
    }
}

/// Ground-truth UI action target for verifiable GUI grounding / GRPO-RLVR training.
/// Coordinates follow the normalized `[0, 1000]` screen space used across Qwen-VL / Zen VLM UI datasets.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
pub struct UiActionTarget {
    /// Expected action verb: `"click"`, `"drag"`, `"type"`, or `"scroll"`.
    pub action: String,
    /// Target bounding box `[x1, y1, x2, y2]` in normalized `0..1000` coordinates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bbox: Option<[f32; 4]>,
    /// Optional drag destination bounding box `[x1, y1, x2, y2]` in normalized `0..1000` coordinates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_bbox: Option<[f32; 4]>,
    /// Optional expected text payload (for `"type"` actions or scroll direction).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_text: Option<String>,
}

/// One supervised training example. Mirrors Tinker's `Datum` with the two loss
/// inputs it needs for supervised fine-tuning folded in:
/// - `target_tokens[i]` is the next-token label for position `i`
/// - `weights[i]` is the loss mask (0.0 = ignore, e.g. prompt; 1.0 = train, e.g. completion)
///
/// Optionally carries multimodal vision/video patch grids (`[T, H, W]`), pre-encoded visual
/// embeddings path, and verifiable GUI action ground truth (`ui_target`), all `#[serde(default)]`
/// for full backwards compatibility with text-only serialized `Datum` JSON.
///
/// Invariant: `model_input.len() == target_tokens.len() == weights.len()`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
pub struct Datum {
    pub model_input: ModelInput,
    pub target_tokens: Vec<u32>,
    pub weights: Vec<f32>,
    /// Optional `[T, H, W]` patch grids for `<|image_pad|>` spans.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub image_grids: Vec<[usize; 3]>,
    /// Optional `[T, H, W]` patch grids for multi-frame `<|video_pad|>` spans.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub video_grids: Vec<[usize; 3]>,
    /// Optional path to pre-encoded visual features (`.safetensors` BF16/F32 tensor).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "utoipa", schema(value_type = Option<String>))]
    pub visual_embeds_path: Option<PathBuf>,
    /// Optional verifiable UI grounding target for GRPO-RLVR training.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ui_target: Option<UiActionTarget>,
}

impl Datum {
    /// Construct a text-only supervised training example.
    pub fn new(model_input: ModelInput, target_tokens: Vec<u32>, weights: Vec<f32>) -> Self {
        Self {
            model_input,
            target_tokens,
            weights,
            ..Self::default()
        }
    }

    /// True if this example carries any image/video grids or external visual embeddings.
    pub fn has_vision(&self) -> bool {
        !self.image_grids.is_empty()
            || !self.video_grids.is_empty()
            || self.visual_embeds_path.is_some()
    }

    /// Validate the length invariant; returns the shared sequence length.
    pub fn validate(&self) -> Result<usize, DatumError> {
        let n = self.model_input.len();
        if self.target_tokens.len() != n || self.weights.len() != n {
            return Err(DatumError::LengthMismatch {
                input: n,
                targets: self.target_tokens.len(),
                weights: self.weights.len(),
            });
        }
        Ok(n)
    }

    /// Sum of the loss mask — the number of supervised positions in this datum.
    pub fn trained_tokens(&self) -> f32 {
        self.weights.iter().sum()
    }
}

#[derive(Debug, thiserror::Error)]
pub enum DatumError {
    #[error("datum length mismatch: input={input}, targets={targets}, weights={weights}")]
    LengthMismatch {
        input: usize,
        targets: usize,
        weights: usize,
    },
}

/// LoRA adapter configuration. Field semantics and shapes match the engine's
/// inference-side `hanzo_quant::lora::LoraConfig` so a saved adapter round-trips
/// back into the engine for sampling.
///
/// Deserializes with per-field defaults (rank 16, alpha 32, the seven
/// llama-family projections), so `{}` is a valid config on the wire.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(default)]
pub struct LoraConfig {
    /// Low-rank dimension `r`.
    pub rank: usize,
    /// LoRA scaling numerator `alpha`; effective scale is `alpha / rank`.
    pub alpha: f64,
    /// Projection module leaf names to adapt, e.g. `q_proj`, `gate_proj`.
    pub target_modules: Vec<String>,
    /// Optional STE quantization-aware training + Frobenius PGD trust-region settings.
    #[serde(default)]
    pub qat: QatConfig,
    /// Optional first decoder layer index to adapt (`0..min_layer` stay frozen and detached
    /// during forward/backward to cut activation VRAM & step time on large 27B–35B models).
    #[serde(default)]
    pub min_layer: Option<usize>,
}

impl LoraConfig {
    /// The seven attention + MLP projections adapted by default (Llama / Qwen2 family).
    pub fn default_target_modules() -> Vec<String> {
        [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect()
    }

    /// Effective LoRA scale applied to the `B·A` delta.
    pub fn scale(&self) -> f64 {
        if self.rank > 0 {
            self.alpha / self.rank as f64
        } else {
            1.0
        }
    }

    pub fn adapts(&self, leaf: &str) -> bool {
        self.target_modules.iter().any(|m| m == leaf)
    }

    pub fn adapts_layer(&self, layer_idx: usize, leaf: &str) -> bool {
        self.min_layer.is_none_or(|m| layer_idx >= m) && self.adapts(leaf)
    }
}

impl Default for LoraConfig {
    fn default() -> Self {
        Self {
            rank: 16,
            alpha: 32.0,
            target_modules: Self::default_target_modules(),
            qat: QatConfig::default(),
            min_layer: None,
        }
    }
}

/// On-disk PEFT adapter config (`adapter_config.json`). Written on save so the
/// engine's loader (`serde_json::from_str::<hanzo_quant::lora::LoraConfig>`) accepts it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PeftAdapterConfig {
    pub peft_type: String,
    pub task_type: String,
    pub r: usize,
    pub lora_alpha: f64,
    pub target_modules: Vec<String>,
    pub bias: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_base_sha256: Option<String>,
}

impl PeftAdapterConfig {
    pub fn with_parent_base(c: &LoraConfig, parent_base_sha256: Option<String>) -> Self {
        Self {
            parent_base_sha256,
            ..Self::from(c)
        }
    }
}

impl From<&LoraConfig> for PeftAdapterConfig {
    fn from(c: &LoraConfig) -> Self {
        Self {
            peft_type: "LORA".to_string(),
            task_type: "CAUSAL_LM".to_string(),
            r: c.rank,
            lora_alpha: c.alpha,
            target_modules: c.target_modules.clone(),
            bias: "none".to_string(),
            parent_base_sha256: None,
        }
    }
}

/// AdamW hyperparameters for `optim_step`. Mirrors Tinker's `AdamParams`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(default)]
pub struct AdamParams {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
}

impl AdamParams {
    pub fn new(lr: f64) -> Self {
        Self {
            lr,
            ..Self::default()
        }
    }

    pub fn to_hanzo(self) -> hanzo_nn::ParamsAdamW {
        hanzo_nn::ParamsAdamW {
            lr: self.lr,
            beta1: self.beta1,
            beta2: self.beta2,
            eps: self.eps,
            weight_decay: self.weight_decay,
        }
    }
}

impl Default for AdamParams {
    fn default() -> Self {
        // LLM fine-tuning defaults: beta2=0.95, no weight decay on LoRA params.
        Self {
            lr: 1e-4,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.0,
        }
    }
}

/// Sampling controls for `sample`. Mirrors Tinker's `SamplingParams`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(default)]
pub struct SamplingParams {
    pub max_tokens: usize,
    pub temperature: f64,
    pub top_k: i64,
    pub top_p: f64,
    pub seed: u64,
    /// Token ids that stop generation (in addition to the model EOS).
    pub stop_tokens: Vec<u32>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_tokens: 64,
            temperature: 1.0,
            top_k: -1,
            top_p: 1.0,
            seed: 0,
            stop_tokens: Vec::new(),
        }
    }
}

/// Result of a `forward_backward` call. Mirrors Tinker's `{loss, metrics}` output.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
pub struct ForwardBackwardOutput {
    /// Mean next-token cross-entropy over supervised positions in the batch.
    pub loss: f32,
    /// Number of supervised (mask=1) positions the loss averaged over.
    pub num_tokens: usize,
    pub metrics: BTreeMap<String, f32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn datum_deserializes_legacy_text_json_and_roundtrips_multimodal_ui_fields() {
        let legacy = r#"{"model_input":{"tokens":[1,2,3]},"target_tokens":[2,3,4],"weights":[0.0,1.0,1.0]}"#;
        let parsed: Datum = serde_json::from_str(legacy).unwrap();
        assert!(!parsed.has_vision());
        assert!(parsed.ui_target.is_none());
        assert_eq!(parsed.validate().unwrap(), 3);

        let mm = Datum {
            model_input: ModelInput::from_ints(vec![1, 248_056, 248_056, 5]),
            target_tokens: vec![248_056, 248_056, 5, 2],
            weights: vec![0.0, 0.0, 0.0, 1.0],
            image_grids: vec![[1, 2, 4]],
            video_grids: vec![],
            visual_embeds_path: Some(PathBuf::from("/tmp/frame0.safetensors")),
            ui_target: Some(UiActionTarget {
                action: "click".into(),
                bbox: Some([120.0, 240.0, 320.0, 310.0]),
                end_bbox: None,
                expected_text: None,
            }),
        };
        let encoded = serde_json::to_string(&mm).unwrap();
        let decoded: Datum = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, mm);
        assert!(decoded.has_vision());
    }
}
