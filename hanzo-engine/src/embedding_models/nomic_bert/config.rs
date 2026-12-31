//! Checkpoint configuration.

use serde::{Deserialize, Serialize};

use crate::serde_default_fn;

// Defaults match nomic-ai/nomic-embed-text-v1.5 (config.json).
serde_default_fn!(usize, vocab_size_default, 30528);
serde_default_fn!(usize, n_embd_default, 768);
serde_default_fn!(usize, n_layer_default, 12);
serde_default_fn!(usize, n_head_default, 12);
serde_default_fn!(usize, n_inner_default, 3072);
serde_default_fn!(usize, n_positions_default, 8192);
serde_default_fn!(usize, type_vocab_size_default, 2);
serde_default_fn!(f64, layer_norm_epsilon_default, 1e-12);
serde_default_fn!(f64, rotary_emb_fraction_default, 1.0);
serde_default_fn!(f64, rotary_emb_base_default, 1000.0);

fn default_activation_function() -> String {
    "swiglu".to_string()
}

/// The `nomic_bert` field names are authoritative over the BERT-style duplicates (e.g. `n_positions`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NomicBertConfig {
    #[serde(default = "vocab_size_default")]
    pub vocab_size: usize,
    #[serde(default = "n_embd_default")]
    pub n_embd: usize,
    #[serde(default = "n_layer_default")]
    pub n_layer: usize,
    #[serde(default = "n_head_default")]
    pub n_head: usize,
    #[serde(default = "n_inner_default")]
    pub n_inner: usize,
    #[serde(default = "n_positions_default")]
    pub n_positions: usize,
    #[serde(default = "type_vocab_size_default")]
    pub type_vocab_size: usize,
    #[serde(default = "layer_norm_epsilon_default")]
    pub layer_norm_epsilon: f64,
    #[serde(default = "rotary_emb_fraction_default")]
    pub rotary_emb_fraction: f64,
    #[serde(default = "rotary_emb_base_default")]
    pub rotary_emb_base: f64,
    #[serde(default)]
    pub rotary_emb_interleaved: bool,
    #[serde(default = "default_activation_function")]
    pub activation_function: String,
    #[serde(default)]
    pub qkv_proj_bias: bool,
    #[serde(default)]
    pub mlp_fc1_bias: bool,
    #[serde(default)]
    pub mlp_fc2_bias: bool,
    #[serde(default)]
    pub prenorm: bool,
    /// Pad token ID for masking.
    pub pad_token_id: Option<usize>,
}

impl NomicBertConfig {
    pub(super) fn head_dim(&self) -> usize {
        self.n_embd / self.n_head
    }

    /// Number of head dimensions rotated by RoPE (`rotary_emb_fraction` of the head dim).
    pub(super) fn rotary_dim(&self) -> usize {
        (self.head_dim() as f64 * self.rotary_emb_fraction) as usize
    }
}
