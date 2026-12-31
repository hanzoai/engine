//! Hugging Face `config.json` parsing for the Llama / Qwen2 / Qwen3 / Qwen3.5 decoder families.
//! Automatically unwraps multimodal `text_config` wrappers (e.g. `Qwen3_5ForConditionalGeneration`).

use serde::Deserialize;

fn default_rope_theta() -> f64 {
    10000.0
}
fn default_rms_eps() -> f64 {
    1e-6
}
fn default_max_pos() -> usize {
    4096
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct RopeParameters {
    #[serde(default)]
    pub rope_theta: Option<f64>,
    #[serde(default)]
    pub partial_rotary_factor: Option<f64>,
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
    pub linear_conv_kernel_dim: Option<usize>,
    #[serde(default)]
    pub linear_key_head_dim: Option<usize>,
    #[serde(default)]
    pub linear_num_key_heads: Option<usize>,
    #[serde(default)]
    pub linear_num_value_heads: Option<usize>,
    #[serde(default)]
    pub linear_value_head_dim: Option<usize>,
    // ---- Qwen3.5 MoE (Qwen3.6-35B-A3B / Zen 5 35B-A3B) fields ----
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
}

impl ModelConfig {
    /// Parse a Hugging Face `config.json`, transparently unwrapping `text_config`
    /// when present (e.g. `Qwen3_5ForConditionalGeneration`).
    pub fn from_json_str(json: &str) -> anyhow::Result<Self> {
        let root: serde_json::Value = serde_json::from_str(json)?;
        if let Some(text) = root.get("text_config") {
            let mut cfg: Self = serde_json::from_value(text.clone())?;
            if cfg.model_type.is_none() {
                cfg.model_type = root
                    .get("model_type")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string());
            }
            if let Some(tied) = root.get("tie_word_embeddings").and_then(|v| v.as_bool()) {
                cfg.tie_word_embeddings = tied;
            }
            Ok(cfg)
        } else {
            Ok(serde_json::from_value(root)?)
        }
    }

    pub fn is_qwen3_5(&self) -> bool {
        matches!(
            self.model_type.as_deref(),
            Some("qwen3_5" | "qwen3_5_text" | "qwen35" | "qwen3_5_moe" | "qwen3_5_moe_text")
        ) || !self.layer_types.is_empty()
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
            .unwrap_or(self.rope_theta)
    }

    pub fn effective_partial_rotary_factor(&self) -> f64 {
        self.rope_parameters
            .as_ref()
            .and_then(|p| p.partial_rotary_factor)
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
}
