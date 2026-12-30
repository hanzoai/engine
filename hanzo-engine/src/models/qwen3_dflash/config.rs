use hanzo_ml::quantized::gguf_file;
use hanzo_ml::Result;
use serde::Deserialize;

use super::gguf::{
    gguf_meta_bool_array_opt, gguf_meta_f64_opt, gguf_meta_string, gguf_meta_string_opt,
    gguf_meta_usize, gguf_meta_usize_array, gguf_meta_usize_opt,
};
use crate::layers::Yarn;

#[derive(Debug, Clone, Deserialize)]
pub struct RopeParameters {
    pub rope_theta: f64,
    #[serde(default)]
    pub rope_type: Option<String>,
    #[serde(default)]
    pub factor: Option<f64>,
    #[serde(default)]
    pub original_max_position_embeddings: Option<usize>,
    #[serde(default)]
    pub beta_fast: Option<f64>,
    #[serde(default)]
    pub beta_slow: Option<f64>,
}

/// The `dflash_config` block of the checkpoint `config.json` — everything that is
/// DFlash's own, as opposed to the Qwen3 decoder shape it inherits from the target.
#[derive(Debug, Clone, Deserialize)]
pub struct DFlashParameters {
    pub block_size: usize,
    pub conv_group_size: usize,
    pub conv_kernel_size: usize,
    pub mask_token_id: u32,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub target_layer_ids: Vec<i64>,
}

/// Draft config, parsed from the DFlash 2 checkpoint `config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct DFlash2Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    pub max_position_embeddings: usize,
    pub rope_parameters: RopeParameters,
    pub dflash_config: DFlashParameters,
    /// Window width, in positions. Inert unless `use_sliding_window` is set —
    /// `Qwen3Config` zeroes it otherwise, and the draft reads the same rule.
    #[serde(default)]
    pub sliding_window: Option<usize>,
    #[serde(default)]
    pub use_sliding_window: bool,
    /// Per-layer attention kind; only `sliding_attention` layers take the window.
    /// Absent ⇒ every layer is full attention.
    #[serde(default)]
    pub layer_types: Vec<String>,
}

impl DFlash2Config {
    pub fn from_json_file<P: AsRef<std::path::Path>>(path: P) -> Result<Self> {
        let s = hanzo_quant::pinned::read_to_string(path.as_ref())
            .map_err(|e| hanzo_ml::Error::msg(e.to_string()))?;
        serde_json::from_str(&s).map_err(|e| hanzo_ml::Error::msg(e.to_string()))
    }

    /// Parse DFlash 2 configuration from a GGUF file's metadata and tensor headers.
    ///
    /// Note that DFlash GGUFs store `dflash.target_layers` as 1-based layer indices
    /// (e.g. `[6, 20, 34, 48, 62]` for 27B, `[2, 6, ...]` for 4B/9B), whereas
    /// HuggingFace `config.json` and [`HiddenPrefixCapture`] use 0-based indices;
    /// this converts them to 0-based on load.
    pub fn from_gguf_content(content: &gguf_file::Content) -> Result<Self> {
        let arch = gguf_meta_string(content, "general.architecture")?;
        if arch != "dflash" {
            hanzo_ml::bail!("expected GGUF general.architecture = \"dflash\", got \"{arch}\"");
        }

        let selector_rank = gguf_meta_usize(content, "dflash.selector_rank")?;
        let pred_info = content
            .tensor_infos
            .get("selector_predecessor.weight")
            .ok_or_else(|| {
                hanzo_ml::Error::msg("GGUF missing tensor `selector_predecessor.weight`")
            })?;
        let pred_dims = pred_info.shape.dims();
        if pred_dims.len() != 2 {
            hanzo_ml::bail!(
                "GGUF `selector_predecessor.weight` expected 2D shape, got {:?}",
                pred_dims
            );
        }
        let vocab_size = if pred_dims[1] == selector_rank {
            pred_dims[0]
        } else if pred_dims[0] == selector_rank {
            pred_dims[1]
        } else {
            hanzo_ml::bail!(
                "GGUF `selector_predecessor.weight` shape {:?} incompatible with selector_rank {selector_rank}",
                pred_dims
            );
        };

        let target_layers_1based = gguf_meta_usize_array(content, "dflash.target_layers")?;
        let mut target_layer_ids = Vec::with_capacity(target_layers_1based.len());
        for raw in target_layers_1based {
            if raw == 0 {
                hanzo_ml::bail!(
                    "GGUF `dflash.target_layers` contains 0; expected 1-based layer IDs"
                );
            }
            target_layer_ids.push((raw - 1) as i64);
        }

        let mask_token_id = gguf_meta_usize_opt(content, "dflash.mask_token_id")?
            .or(gguf_meta_usize_opt(
                content,
                "tokenizer.ggml.mask_token_id",
            )?)
            .ok_or_else(|| {
                hanzo_ml::Error::msg(
                    "GGUF missing `dflash.mask_token_id` and `tokenizer.ggml.mask_token_id`",
                )
            })? as u32;

        let sliding_window = gguf_meta_usize_opt(content, "dflash.attention.sliding_window")?;
        let pattern = gguf_meta_bool_array_opt(content, "dflash.attention.sliding_window_pattern")?;
        let num_hidden_layers = gguf_meta_usize(content, "dflash.block_count")?;
        let (use_sliding_window, layer_types) = if let Some(pat) = pattern {
            let any_sliding = pat.iter().any(|&b| b) && sliding_window.is_some();
            let types = pat
                .into_iter()
                .map(|is_sliding| {
                    if is_sliding {
                        "sliding_attention".to_string()
                    } else {
                        "full_attention".to_string()
                    }
                })
                .collect();
            (any_sliding, types)
        } else if sliding_window.is_some() {
            (
                true,
                vec!["sliding_attention".to_string(); num_hidden_layers],
            )
        } else {
            (false, Vec::new())
        };

        let rope_type = gguf_meta_string_opt(content, "dflash.rope.scaling.type")?;
        let factor = gguf_meta_f64_opt(content, "dflash.rope.scaling.factor")?;
        let original_max_position_embeddings =
            gguf_meta_usize_opt(content, "dflash.rope.scaling.original_context_length")?;
        let beta_fast = gguf_meta_f64_opt(content, "dflash.rope.scaling.beta_fast")?;
        let beta_slow = gguf_meta_f64_opt(content, "dflash.rope.scaling.beta_slow")?;

        Ok(Self {
            vocab_size,
            hidden_size: gguf_meta_usize(content, "dflash.embedding_length")?,
            intermediate_size: gguf_meta_usize(content, "dflash.feed_forward_length")?,
            num_hidden_layers,
            num_attention_heads: gguf_meta_usize(content, "dflash.attention.head_count")?,
            num_key_value_heads: gguf_meta_usize(content, "dflash.attention.head_count_kv")?,
            head_dim: gguf_meta_usize(content, "dflash.attention.key_length")?,
            rms_norm_eps: gguf_meta_f64_opt(content, "dflash.attention.layer_norm_rms_epsilon")?
                .unwrap_or(1e-6),
            max_position_embeddings: gguf_meta_usize(content, "dflash.context_length")?,
            rope_parameters: RopeParameters {
                rope_theta: gguf_meta_f64_opt(content, "dflash.rope.freq_base")?.unwrap_or(1e7),
                rope_type,
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
            },
            dflash_config: DFlashParameters {
                block_size: gguf_meta_usize(content, "dflash.block_size")?,
                conv_group_size: gguf_meta_usize(content, "dflash.conv_group_size")?,
                conv_kernel_size: gguf_meta_usize(content, "dflash.conv_kernel_size")?,
                mask_token_id,
                selector_rank,
                selector_top_k: gguf_meta_usize(content, "dflash.selector_top_k")?,
                target_layer_ids,
            },
            sliding_window,
            use_sliding_window,
            layer_types,
        })
    }

    pub fn rope_theta(&self) -> f64 {
        self.rope_parameters.rope_theta
    }

    pub fn yarn(&self) -> Result<Option<Yarn>> {
        if self.rope_parameters.rope_type.as_deref() != Some("yarn") {
            return Ok(None);
        }
        let factor = self.rope_parameters.factor.unwrap_or(1.0);
        if factor <= 1.0 {
            return Ok(None);
        }
        let original = self
            .rope_parameters
            .original_max_position_embeddings
            .unwrap_or(self.max_position_embeddings);
        Ok(Some(Yarn {
            factor,
            length: original.max(1),
            beta_fast: self.rope_parameters.beta_fast.unwrap_or(32.0),
            beta_slow: self.rope_parameters.beta_slow.unwrap_or(1.0),
        }))
    }

    /// Number of fused target-layer hidden states (== `fc` input factor).
    pub fn num_fused_layers(&self) -> usize {
        self.dflash_config.target_layer_ids.len()
    }

    /// Slots in one draft block, anchor included.
    pub fn block_size(&self) -> usize {
        self.dflash_config.block_size
    }

    /// Tokens one block actually proposes. Slot 0 holds the last confirmed token —
    /// the selector's starting predecessor — so the draft predicts the other slots.
    pub fn draft_len(&self) -> usize {
        self.dflash_config.block_size.saturating_sub(1)
    }

    /// Window for one layer, or `None` for full attention.
    pub fn layer_window(&self, layer: usize) -> Option<usize> {
        let window = if self.use_sliding_window {
            self.sliding_window
        } else {
            None
        };
        match self.layer_types.get(layer) {
            Some(kind) if kind == "sliding_attention" => window,
            _ => None,
        }
    }
}
