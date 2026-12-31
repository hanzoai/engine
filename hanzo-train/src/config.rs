//! Hugging Face `config.json` parsing for the Llama / Qwen2 / Qwen3 / Qwen3.5 / Qwen4-MoE
//! decoder and multimodal VLM families.
//! Automatically unwraps multimodal `text_config` wrappers (e.g. `Qwen3_5ForConditionalGeneration`,
//! `Qwen4MoeForConditionalGeneration`) while preserving `vision_config`, `mrope_section`, and
//! visual placeholder token IDs.

use serde::{Deserialize, Serialize};

/// Default Qwen3.5 / Zen 6 / Zen 7 `<|image_pad|>` token id.
pub const DEFAULT_IMAGE_TOKEN_ID: u32 = 248_056;
/// Default Qwen3.5 / Zen 6 / Zen 7 `<|video_pad|>` token id.
pub const DEFAULT_VIDEO_TOKEN_ID: u32 = 248_057;
/// Default Qwen3.5 / Zen 6 / Zen 7 `<|vision_start|>` token id.
pub const DEFAULT_VISION_START_TOKEN_ID: u32 = 248_053;
/// Default Qwen3.5 / Zen 6 / Zen 7 `<|vision_end|>` token id.
pub const DEFAULT_VISION_END_TOKEN_ID: u32 = 248_054;

fn default_rope_theta() -> f64 {
    10000.0
}
fn default_rms_eps() -> f64 {
    1e-6
}
fn default_max_pos() -> usize {
    4096
}
fn default_vision_depth() -> usize {
    27
}
fn default_vision_hidden_size() -> usize {
    1152
}
fn default_patch_size() -> usize {
    16
}
fn default_spatial_merge_size() -> usize {
    2
}
fn default_temporal_patch_size() -> usize {
    2
}
fn default_image_token_id() -> u32 {
    DEFAULT_IMAGE_TOKEN_ID
}
fn default_video_token_id() -> u32 {
    DEFAULT_VIDEO_TOKEN_ID
}
fn default_vision_start_token_id() -> u32 {
    DEFAULT_VISION_START_TOKEN_ID
}
fn default_vision_end_token_id() -> u32 {
    DEFAULT_VISION_END_TOKEN_ID
}

/// Vision tower + 3D M-RoPE training configuration preserved from multimodal `config.json`
/// (`Qwen3.5-VL` / Zen 6 Nano `0.8B/2B/4B/9B` and `Qwen4-MoE-VL` / Zen 7).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionTrainConfig {
    #[serde(default = "default_vision_depth")]
    pub depth: usize,
    #[serde(default = "default_vision_hidden_size")]
    pub hidden_size: usize,
    #[serde(default)]
    pub out_hidden_size: usize,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_spatial_merge_size")]
    pub spatial_merge_size: usize,
    #[serde(default = "default_temporal_patch_size")]
    pub temporal_patch_size: usize,
    /// Interleaved 3D M-RoPE frequency allocation `[T, H, W]` (e.g. `[11, 11, 10]`).
    #[serde(default)]
    pub mrope_section: Vec<usize>,
    #[serde(default = "default_image_token_id")]
    pub image_token_id: u32,
    #[serde(default = "default_video_token_id")]
    pub video_token_id: u32,
    #[serde(default = "default_vision_start_token_id")]
    pub vision_start_token_id: u32,
    #[serde(default = "default_vision_end_token_id")]
    pub vision_end_token_id: u32,
}

impl Default for VisionTrainConfig {
    fn default() -> Self {
        Self {
            depth: default_vision_depth(),
            hidden_size: default_vision_hidden_size(),
            out_hidden_size: 0,
            patch_size: default_patch_size(),
            spatial_merge_size: default_spatial_merge_size(),
            temporal_patch_size: default_temporal_patch_size(),
            mrope_section: vec![11, 11, 10],
            image_token_id: default_image_token_id(),
            video_token_id: default_video_token_id(),
            vision_start_token_id: default_vision_start_token_id(),
            vision_end_token_id: default_vision_end_token_id(),
        }
    }
}

impl VisionTrainConfig {
    /// Number of raw ViT patches merged into a single visual token (`spatial_merge_size^2`).
    pub fn spatial_merge_unit(&self) -> usize {
        self.spatial_merge_size.max(1).pow(2)
    }

    /// Input dimension to the visual patch merger (`hidden_size * spatial_merge_size^2`).
    pub fn merged_hidden_size(&self) -> usize {
        self.hidden_size * self.spatial_merge_unit()
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct RopeParameters {
    #[serde(default)]
    pub rope_theta: Option<f64>,
    #[serde(default)]
    pub partial_rotary_factor: Option<f64>,
    #[serde(default)]
    pub mrope_section: Option<Vec<usize>>,
    #[serde(default)]
    pub mrope_interleaved: Option<bool>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct ModelConfig {
    #[serde(default)]
    pub model_type: Option<String>,
    pub vocab_size: usize,
    pub hidden_size: usize,
    #[serde(default)]
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    /// Absent => same as `num_attention_heads` (no GQA).
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    /// Absent => `hidden_size / num_attention_heads`.
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    // ---- Qwen3.5 hybrid GDN + gated full-attention fields ----
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default)]
    pub full_attention_interval: Option<usize>,
    #[serde(default)]
    pub attn_output_gate: bool,
    #[serde(default)]
    pub partial_rotary_factor: Option<f64>,
    #[serde(default)]
    pub rope_parameters: Option<RopeParameters>,
    #[serde(default)]
    pub rope_scaling: Option<RopeParameters>,
    #[serde(default)]
    pub linear_conv_kernel_dim: Option<usize>,
    #[serde(default)]
    pub linear_key_head_dim: Option<usize>,
    #[serde(default)]
    pub linear_num_key_heads: Option<usize>,
    #[serde(default)]
    pub linear_num_value_heads: Option<usize>,
    #[serde(default)]
    pub linear_value_head_dim: Option<usize>,
    // ---- Qwen3.5 / Qwen4 MoE (Zen 5 / Zen 6 / Zen 7 35B-A3B) fields ----
    #[serde(default)]
    pub num_experts: Option<usize>,
    #[serde(default)]
    pub num_experts_per_tok: Option<usize>,
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    #[serde(default)]
    pub shared_expert_intermediate_size: Option<usize>,
    #[serde(default)]
    pub norm_topk_prob: Option<bool>,
    // ---- Multimodal VLM vision tower & 3D M-RoPE metadata ----
    #[serde(default)]
    pub vision_config: Option<VisionTrainConfig>,
}

fn json_u32(root: &serde_json::Value, key: &str) -> Option<u32> {
    root.get(key)
        .and_then(|v| v.as_u64())
        .and_then(|x| u32::try_from(x).ok())
}

impl ModelConfig {
    /// Parse a Hugging Face `config.json`, transparently unwrapping `text_config`
    /// when present (e.g. `Qwen3_5ForConditionalGeneration`, `Qwen4MoeForConditionalGeneration`)
    /// while preserving `vision_config`, `mrope_section`, and visual token IDs.
    pub fn from_json_str(json: &str) -> anyhow::Result<Self> {
        let root: serde_json::Value = serde_json::from_str(json)?;
        let mut cfg: Self = if let Some(text) = root.get("text_config") {
            let mut c: Self = serde_json::from_value(text.clone())?;
            if c.model_type.is_none() {
                c.model_type = root
                    .get("model_type")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string());
            }
            if let Some(tied) = root.get("tie_word_embeddings").and_then(|v| v.as_bool()) {
                c.tie_word_embeddings = tied;
            }
            c
        } else {
            serde_json::from_value(root.clone())?
        };

        if let Some(vval) = root.get("vision_config").filter(|v| !v.is_null()) {
            let mut vcfg: VisionTrainConfig = serde_json::from_value(vval.clone())?;
            if vcfg.out_hidden_size == 0 {
                vcfg.out_hidden_size = cfg.hidden_size;
            }
            if let Some(id) = json_u32(&root, "image_token_id") {
                vcfg.image_token_id = id;
            }
            if let Some(id) = json_u32(&root, "video_token_id") {
                vcfg.video_token_id = id;
            }
            if let Some(id) = json_u32(&root, "vision_start_token_id") {
                vcfg.vision_start_token_id = id;
            }
            if let Some(id) = json_u32(&root, "vision_end_token_id") {
                vcfg.vision_end_token_id = id;
            }
            if vcfg.mrope_section.is_empty() {
                if let Some(sec) = cfg.effective_mrope_section() {
                    vcfg.mrope_section = sec.to_vec();
                }
            }
            cfg.vision_config = Some(vcfg);
        }

        Ok(cfg)
    }

    pub fn is_qwen3_5(&self) -> bool {
        matches!(
            self.model_type.as_deref(),
            Some("qwen3_5" | "qwen3_5_text" | "qwen35" | "qwen3_5_moe" | "qwen3_5_moe_text")
        ) || !self.layer_types.is_empty()
    }

    pub fn is_qwen4_moe(&self) -> bool {
        matches!(
            self.model_type.as_deref(),
            Some("qwen4_moe" | "qwen4_moe_text")
        )
    }

    pub fn is_multimodal(&self) -> bool {
        self.vision_config.is_some()
    }

    pub fn effective_mrope_section(&self) -> Option<&[usize]> {
        self.rope_parameters
            .as_ref()
            .and_then(|p| p.mrope_section.as_deref())
            .filter(|s| !s.is_empty())
            .or_else(|| {
                self.rope_scaling
                    .as_ref()
                    .and_then(|p| p.mrope_section.as_deref())
                    .filter(|s| !s.is_empty())
            })
            .or_else(|| {
                self.vision_config
                    .as_ref()
                    .map(|v| v.mrope_section.as_slice())
                    .filter(|s| !s.is_empty())
            })
    }

    pub fn is_moe(&self) -> bool {
        self.num_experts.unwrap_or(0) > 0
    }

    pub fn effective_shared_expert_intermediate_size(&self) -> usize {
        self.shared_expert_intermediate_size
            .or(self.moe_intermediate_size)
            .unwrap_or(self.intermediate_size)
    }

    pub fn num_kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn num_kv_groups(&self) -> usize {
        self.num_attention_heads / self.num_kv_heads()
    }

    pub fn effective_rope_theta(&self) -> f64 {
        self.rope_parameters
            .as_ref()
            .and_then(|p| p.rope_theta)
            .or_else(|| self.rope_scaling.as_ref().and_then(|p| p.rope_theta))
            .unwrap_or(self.rope_theta)
    }

    pub fn effective_partial_rotary_factor(&self) -> f64 {
        self.rope_parameters
            .as_ref()
            .and_then(|p| p.partial_rotary_factor)
            .or_else(|| {
                self.rope_scaling
                    .as_ref()
                    .and_then(|p| p.partial_rotary_factor)
            })
            .or(self.partial_rotary_factor)
            .unwrap_or(1.0)
    }

    pub fn rotary_dim(&self) -> usize {
        let hd = self.head_dim();
        let f = self.effective_partial_rotary_factor();
        if (f - 1.0).abs() < 1e-6 {
            hd
        } else {
            let d = ((hd as f64) * f).round() as usize;
            (d / 2) * 2
        }
    }

    /// True if layer `idx` is a `linear_attention` (GDN) layer.
    pub fn is_linear_attention_layer(&self, idx: usize) -> bool {
        if let Some(lt) = self.layer_types.get(idx) {
            return lt == "linear_attention";
        }
        if let Some(interval) = self.full_attention_interval {
            if interval > 0 {
                return !(idx + 1).is_multiple_of(interval);
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_smollm2_style_config_with_gqa_defaults() {
        // SmolLM2-135M shape, kv heads present, tied embeddings, no explicit head_dim.
        let json = r#"{
            "vocab_size": 49152,
            "hidden_size": 576,
            "intermediate_size": 1536,
            "num_hidden_layers": 30,
            "num_attention_heads": 9,
            "num_key_value_heads": 3,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "tie_word_embeddings": true
        }"#;
        let cfg = ModelConfig::from_json_str(json).unwrap();
        assert_eq!(cfg.head_dim(), 64);
        assert_eq!(cfg.num_kv_heads(), 3);
        assert_eq!(cfg.num_kv_groups(), 3);
        assert!(cfg.tie_word_embeddings);
        assert!(!cfg.is_qwen3_5());
        assert!(!cfg.is_multimodal());
    }

    #[test]
    fn kv_heads_default_to_attention_heads() {
        let json = r#"{
            "vocab_size": 100,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 8
        }"#;
        let cfg = ModelConfig::from_json_str(json).unwrap();
        assert_eq!(cfg.num_kv_heads(), 8);
        assert_eq!(cfg.num_kv_groups(), 1);
        assert_eq!(cfg.head_dim(), 8);
        assert_eq!(cfg.effective_rope_theta(), 10000.0);
    }

    #[test]
    fn unwraps_qwen3_5_multimodal_text_config() {
        let json = r#"{
            "model_type": "qwen3_5",
            "tie_word_embeddings": true,
            "text_config": {
                "model_type": "qwen3_5_text",
                "vocab_size": 248320,
                "hidden_size": 1024,
                "intermediate_size": 3584,
                "num_hidden_layers": 4,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "attn_output_gate": true,
                "full_attention_interval": 4,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 128,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 16,
                "linear_value_head_dim": 128,
                "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25}
            }
        }"#;
        let cfg = ModelConfig::from_json_str(json).unwrap();
        assert!(cfg.is_qwen3_5());
        assert_eq!(cfg.rotary_dim(), 64);
        assert_eq!(cfg.effective_rope_theta(), 10_000_000.0);
        assert!(cfg.is_linear_attention_layer(0));
        assert!(cfg.is_linear_attention_layer(2));
        assert!(!cfg.is_linear_attention_layer(3));
        assert!(cfg.attn_output_gate);
        assert!(!cfg.is_moe());
    }

    #[test]
    fn unwraps_qwen3_5_moe_multimodal_text_config() {
        let json = r#"{
            "model_type": "qwen3_5_moe",
            "text_config": {
                "model_type": "qwen3_5_moe_text",
                "vocab_size": 248320,
                "hidden_size": 2048,
                "num_hidden_layers": 4,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "attn_output_gate": true,
                "full_attention_interval": 4,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 128,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_value_head_dim": 128,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25}
            }
        }"#;
        let cfg = ModelConfig::from_json_str(json).unwrap();
        assert!(cfg.is_qwen3_5());
        assert!(cfg.is_moe());
        assert_eq!(cfg.num_experts, Some(256));
        assert_eq!(cfg.num_experts_per_tok, Some(8));
        assert_eq!(cfg.moe_intermediate_size, Some(512));
        assert_eq!(cfg.effective_shared_expert_intermediate_size(), 512);
    }

    #[test]
    fn preserves_vision_config_for_zen6_nano_and_zen7_qwen4_moe() {
        // Real Zen 6 Nano (`zen6-nano-mlx/config.json`, Qwen3.5-VL 0.8B/2B/4B/9B schema).
        let zen6_nano_json = r#"{
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "tie_word_embeddings": true,
            "image_token_id": 248056,
            "video_token_id": 248057,
            "vision_start_token_id": 248053,
            "vision_end_token_id": 248054,
            "text_config": {
                "model_type": "qwen3_5_text",
                "vocab_size": 248320,
                "hidden_size": 2560,
                "intermediate_size": 9216,
                "num_hidden_layers": 32,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "attn_output_gate": true,
                "full_attention_interval": 4,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 128,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_value_head_dim": 128,
                "max_position_embeddings": 262144,
                "rope_parameters": {
                    "rope_theta": 10000000.0,
                    "partial_rotary_factor": 0.25,
                    "mrope_section": [11, 11, 10],
                    "mrope_interleaved": true
                }
            },
            "vision_config": {
                "depth": 24,
                "hidden_size": 1024,
                "out_hidden_size": 2560,
                "intermediate_size": 4096,
                "num_heads": 16,
                "in_channels": 3,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2
            }
        }"#;
        let z6 = ModelConfig::from_json_str(zen6_nano_json).unwrap();
        assert!(z6.is_qwen3_5());
        assert!(z6.is_multimodal());
        assert_eq!(z6.rotary_dim(), 64);
        assert_eq!(z6.effective_mrope_section(), Some(&[11, 11, 10][..]));
        let v6 = z6.vision_config.as_ref().expect("zen6 vision_config preserved");
        assert_eq!(v6.depth, 24);
        assert_eq!(v6.hidden_size, 1024);
        assert_eq!(v6.out_hidden_size, 2560);
        assert_eq!(v6.patch_size, 16);
        assert_eq!(v6.spatial_merge_size, 2);
        assert_eq!(v6.temporal_patch_size, 2);
        assert_eq!(v6.merged_hidden_size(), 4096);
        assert_eq!(v6.mrope_section, vec![11, 11, 10]);
        assert_eq!(v6.image_token_id, 248_056);
        assert_eq!(v6.video_token_id, 248_057);
        assert_eq!(v6.vision_start_token_id, 248_053);
        assert_eq!(v6.vision_end_token_id, 248_054);

        // Real Zen 7 (`zen7-35b-a3b-v2g-hardortho-a085-bf16-clean/config.json`, Qwen4-MoE-VL schema).
        let zen7_json = r#"{
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "quantization_config": null,
            "tie_word_embeddings": false,
            "image_token_id": 248056,
            "video_token_id": 248057,
            "vision_start_token_id": 248053,
            "vision_end_token_id": 248054,
            "text_config": {
                "model_type": "qwen4_moe_text",
                "vocab_size": 248320,
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "max_position_embeddings": 262144,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "norm_topk_prob": true,
                "rope_parameters": {
                    "rope_theta": 10000000.0,
                    "partial_rotary_factor": 0.25,
                    "mrope_section": [11, 11, 10],
                    "mrope_interleaved": true
                }
            },
            "vision_config": {
                "depth": 27,
                "hidden_size": 1152,
                "out_hidden_size": 2048,
                "intermediate_size": 4304,
                "num_heads": 16,
                "in_channels": 3,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2
            }
        }"#;
        let z7 = ModelConfig::from_json_str(zen7_json).unwrap();
        assert!(z7.is_qwen4_moe());
        assert!(z7.is_moe());
        assert!(z7.is_multimodal());
        assert_eq!(z7.num_experts, Some(256));
        assert_eq!(z7.num_experts_per_tok, Some(8));
        assert_eq!(z7.rotary_dim(), 64);
        assert_eq!(z7.effective_mrope_section(), Some(&[11, 11, 10][..]));
        let v7 = z7.vision_config.as_ref().expect("zen7 vision_config preserved");
        assert_eq!(v7.depth, 27);
        assert_eq!(v7.hidden_size, 1152);
        assert_eq!(v7.out_hidden_size, 2048);
        assert_eq!(v7.patch_size, 16);
        assert_eq!(v7.spatial_merge_size, 2);
        assert_eq!(v7.temporal_patch_size, 2);
        assert_eq!(v7.merged_hidden_size(), 4608);
        assert_eq!(v7.mrope_section, vec![11, 11, 10]);
        assert_eq!(v7.image_token_id, 248_056);
        assert_eq!(v7.video_token_id, 248_057);

        // Opportunistically validate on-disk real configs if mounted on this host.
        for path in [
            "/data/models/zen7-35b-a3b-v2g-hardortho-a085-bf16-clean/config.json",
            "/data/models/zen6-nano-mlx/config.json",
        ] {
            if let Ok(raw) = std::fs::read_to_string(path) {
                let parsed = ModelConfig::from_json_str(&raw)
                    .unwrap_or_else(|e| panic!("failed to parse on-disk {path}: {e}"));
                assert!(parsed.vocab_size > 0 && parsed.hidden_size > 0);
            }
        }
    }
}
