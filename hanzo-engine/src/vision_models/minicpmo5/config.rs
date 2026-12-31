#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! Configuration structs for `openbmb/MiniCPM-o-5_5` (Apache-2.0, 1.0 s TDM full-duplex omni).
//!
//! Field names and defaults match `openbmb/MiniCPM-o-5_5/config.json` byte-for-byte:
//! - Qwen3.5-MoE text backbone (`40L` 3:1 `linear_attention` GDN + `full_attention`, `256` experts,
//!   `8` active per token, `hidden_size = 2048`, `head_dim = 256`, `vocab_size = 248168`).
//! - Whisper-medium audio encoder (`24L`, `d_model = 1024`, `80` mel bins, `audio_pool_step = 5`).
//! - Llama-style streaming TTS decoder (`20L`, `hidden_size = 768`, `num_audio_tokens = 6562`).
//! - `duplex_slot_protocol = true` with `audio_chunk_length = 1.0` s TDM unit slots.

use hanzo_quant::QuantizedConfig;
use serde::{Deserialize, Serialize};

use crate::layers::Activation;
use crate::serde_default_fn;
use crate::vision_models::qwen3_5_moe::config::{
    LayerType, RopeParameters as Qwen3_5RopeParameters, TextConfig as Qwen3_5TextConfig,
};

serde_default_fn!(bool, default_true, true);
serde_default_fn!(bool, default_false, false);
serde_default_fn!(usize, default_audio_pool_step, 5);
serde_default_fn!(f64, default_audio_chunk_length, 1.0);
serde_default_fn!(f64, default_rms_eps_1e6, 1e-6);
serde_default_fn!(f64, default_rms_eps_1e5, 1e-5);
serde_default_fn!(f64, default_rope_theta_1e7, 10_000_000.0);
serde_default_fn!(f64, default_rope_theta_1e4, 10_000.0);
serde_default_fn!(f64, default_partial_rotary_factor, 0.25);
serde_default_fn!(usize, default_linear_conv_kernel, 4);
serde_default_fn!(usize, default_max_source_positions, 1500);
serde_default_fn!(usize, default_mel_bins_80, 80);
serde_default_fn!(usize, default_audio_sample_rate, 16_000);
serde_default_fn!(usize, default_tts_chunk_min, 3);
serde_default_fn!(usize, default_tts_chunk_max, 7);
serde_default_fn!(usize, default_tts_audio_chunk_size, 50);
serde_default_fn!(usize, default_s3_stream_chunk_size, 25);
serde_default_fn!(usize, default_s3_stream_n_timesteps, 10);
serde_default_fn!(usize, default_s3_stream_prelook_size, 3);
serde_default_fn!(usize, default_num_vq, 1);

fn default_silu() -> Activation {
    Activation::Silu
}

fn default_gelu() -> Activation {
    Activation::Gelu
}

fn default_model_type() -> String {
    "minicpmo".to_string()
}

fn default_text_model_type() -> String {
    "qwen3_5_moe_text".to_string()
}

fn default_listen_speak_type() -> String {
    "asr".to_string()
}

fn default_mamba_ssm_dtype() -> String {
    "float32".to_string()
}

fn default_rope_type() -> String {
    "default".to_string()
}

fn default_tts_backbone() -> String {
    "llama".to_string()
}

fn default_tts_condition() -> String {
    "tokens_and_hidden_merge".to_string()
}

fn default_tts_projector() -> String {
    "mlp".to_string()
}

fn default_norm_type() -> String {
    "l2_norm".to_string()
}

fn default_audio_tokenizer_type() -> String {
    "s3tokenizer_step_audio".to_string()
}

/// Nested `rope_parameters` block from `MiniCPM-o-5_5/config.json`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MiniCpmRopeParameters {
    #[serde(default = "default_true")]
    pub mrope_interleaved: bool,
    #[serde(default)]
    pub mrope_section: Vec<usize>,
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f64,
    #[serde(default = "default_rope_theta_1e7")]
    pub rope_theta: f64,
    #[serde(default = "default_rope_type")]
    pub rope_type: String,
}

impl Default for MiniCpmRopeParameters {
    fn default() -> Self {
        Self {
            mrope_interleaved: true,
            mrope_section: vec![11, 11, 10],
            partial_rotary_factor: 0.25,
            rope_theta: 10_000_000.0,
            rope_type: "default".to_string(),
        }
    }
}

/// Vision slicing configuration (`slice_config`).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MiniCpmSliceConfig {
    #[serde(default)]
    pub model_type: String,
    pub patch_size: usize,
    pub max_slice_nums: usize,
    pub scale_resolution: usize,
}

/// MiniCPM-V 4.7 / 5.5 vision tower configuration (`vision_config`).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MiniCpmVisionConfig {
    #[serde(default)]
    pub attention_dropout: f64,
    #[serde(default = "default_gelu")]
    pub hidden_act: Activation,
    pub hidden_size: usize,
    pub image_size: usize,
    #[serde(default)]
    pub insert_layer_id: usize,
    pub intermediate_size: usize,
    #[serde(default = "default_rms_eps_1e6")]
    pub layer_norm_eps: f64,
    #[serde(default)]
    pub model_type: String,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_channels: usize,
    pub num_hidden_layers: usize,
    pub patch_size: usize,
    #[serde(default)]
    pub window_kernel_size: Vec<usize>,
}

/// Whisper-medium Audio Processing Module (`audio_config`): `24L`, `d_model = 1024`, `80` mel bins.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MiniCpmAudioConfig {
    #[serde(default)]
    pub _name_or_path: Option<String>,
    #[serde(default)]
    pub activation_dropout: f64,
    #[serde(default = "default_gelu")]
    pub activation_function: Activation,
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default)]
    pub attention_dropout: f64,
    pub d_model: usize,
    #[serde(default)]
    pub dropout: f64,
    pub encoder_attention_heads: usize,
    pub encoder_ffn_dim: usize,
    #[serde(default)]
    pub encoder_layerdrop: f64,
    pub encoder_layers: usize,
    #[serde(default)]
    pub init_std: f64,
    #[serde(default = "default_false")]
    pub is_encoder_decoder: bool,
    #[serde(default = "default_max_source_positions")]
    pub max_source_positions: usize,
    #[serde(default)]
    pub model_type: String,
    #[serde(default)]
    pub num_hidden_layers: usize,
    #[serde(default = "default_mel_bins_80")]
    pub num_mel_bins: usize,
    #[serde(default)]
    pub pad_token_id: u32,
    #[serde(default = "default_false")]
    pub scale_embedding: bool,
    #[serde(default = "default_true")]
    pub use_cache: bool,
    #[serde(default)]
    pub vocab_size: usize,
}

impl MiniCpmAudioConfig {
    pub fn head_dim(&self) -> usize {
        self.d_model / self.encoder_attention_heads.max(1)
    }

    pub fn num_layers(&self) -> usize {
        if self.encoder_layers > 0 {
            self.encoder_layers
        } else {
            self.num_hidden_layers
        }
    }
}

/// Llama-style streaming TTS decoder (`tts_config`): `20L`, `hidden_size = 768`, `num_audio_tokens = 6562`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MiniCpmTtsConfig {
    #[serde(default)]
    pub model_type: String,
    #[serde(default)]
    pub attention_type: String,
    #[serde(default)]
    pub attn_implementation: String,
    #[serde(default = "default_tts_backbone")]
    pub backbone_model: String,
    #[serde(default = "default_tts_condition")]
    pub condition_type: String,
    #[serde(default = "default_true")]
    pub use_llm_tokens: bool,
    #[serde(default = "default_silu")]
    pub hidden_act: Activation,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    pub num_key_value_heads: usize,
    pub max_position_embeddings: usize,
    pub llm_dim: usize,
    pub llm_hidden_size: usize,
    #[serde(default)]
    pub llm_dim_model_base: usize,
    #[serde(default = "default_false")]
    pub llm_down_scale: bool,
    pub llm_intermediate_size: usize,
    pub num_audio_tokens: usize,
    pub num_text_tokens: usize,
    #[serde(default)]
    pub num_mel_bins: usize,
    #[serde(default = "default_num_vq")]
    pub num_vq: usize,
    #[serde(default = "default_tts_projector")]
    pub projector_type: String,
    #[serde(default = "default_true")]
    pub normalize_projected_hidden: bool,
    #[serde(default = "default_norm_type")]
    pub normalize_projected_hidden_type: String,
    #[serde(default = "default_true")]
    pub normalize_projected_hidden_spk: bool,
    #[serde(default)]
    pub num_spk_embs: usize,
    #[serde(default = "default_true")]
    pub disable_spk_emb: bool,
    #[serde(default = "default_false")]
    pub use_llm_hidden_state: bool,
    #[serde(default = "default_true")]
    pub use_text: bool,
    #[serde(default = "default_false")]
    pub interleaved: bool,
    #[serde(default)]
    pub recomputed_chunks: usize,
    #[serde(default)]
    pub window_size: usize,
    pub audio_bos_token_id: u32,
    pub text_eos_token_id: u32,
    #[serde(default = "default_audio_tokenizer_type")]
    pub audio_tokenizer_type: String,
    #[serde(default = "default_audio_sample_rate")]
    pub audio_tokenizer_sample_rate: usize,
    #[serde(default = "default_false")]
    pub streaming: bool,
    #[serde(default = "default_tts_chunk_min")]
    pub streaming_text_chunk_min: usize,
    #[serde(default = "default_tts_chunk_max")]
    pub streaming_text_chunk_max: usize,
    #[serde(default)]
    pub streaming_text_reserved_len: usize,
    #[serde(default = "default_tts_audio_chunk_size")]
    pub streaming_audio_chunk_size: usize,
    #[serde(default = "default_s3_stream_chunk_size")]
    pub s3_stream_chunk_size: usize,
    #[serde(default = "default_false")]
    pub s3_stream_generate: bool,
    #[serde(default = "default_s3_stream_n_timesteps")]
    pub s3_stream_n_timesteps: usize,
    #[serde(default = "default_s3_stream_prelook_size")]
    pub s3_stream_prelook_size: usize,
    #[serde(default = "default_rms_eps_1e5")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta_1e4")]
    pub rope_theta: f64,
}

impl MiniCpmTtsConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads.max(1)
    }

    /// Reserved terminal audio token id (`num_audio_tokens - 1`, i.e. `6561` for `6562` tokens).
    pub fn audio_eos_token_id(&self) -> u32 {
        self.num_audio_tokens.saturating_sub(1) as u32
    }
}

/// Time-Division Multiplexing (TDM) 1.0 s full-duplex unit slot protocol derived from [`MiniCpmO5Config`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DuplexSlotProtocol {
    pub enabled: bool,
    pub unit_duration_secs: f64,
    pub input_sample_rate_hz: u32,
    pub output_sample_rate_hz: u32,
    pub samples_per_unit: usize,
    pub mel_bins: usize,
    pub mel_frames_per_unit: usize,
    pub audio_pool_step: usize,
    pub pooled_tokens_per_unit: usize,
    pub listen_speak_type: String,
    pub listen_token_id: u32,
    pub speak_token_id: u32,
    pub text_eos_token_id: u32,
    pub audio_eos_token_id: u32,
    pub streaming_text_chunk_min: usize,
    pub streaming_text_chunk_max: usize,
    pub streaming_audio_chunk_size: usize,
    pub s3_stream_chunk_size: usize,
    pub s3_stream_prelook_size: usize,
}

impl DuplexSlotProtocol {
    /// Output PCM16 sample count for a single 1.0 s TDM unit at `output_sample_rate_hz`.
    pub fn output_samples_per_unit(&self) -> usize {
        (self.unit_duration_secs * self.output_sample_rate_hz as f64).round() as usize
    }
}

/// Top-level `openbmb/MiniCPM-o-5_5` configuration (`config.json`).
#[derive(Debug, Clone, Deserialize)]
pub struct MiniCpmO5Config {
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default = "default_model_type")]
    pub model_type: String,
    #[serde(default = "default_text_model_type")]
    pub text_model_type: String,
    #[serde(default)]
    pub mrope_mode: Option<String>,
    #[serde(default)]
    pub version: Option<String>,
    #[serde(default)]
    pub dtype: Option<String>,
    #[serde(default)]
    pub torch_dtype: Option<String>,
    #[serde(default)]
    pub transformers_version: Option<String>,

    // ── Qwen3.5-MoE text backbone (40L, 256 experts, vocab 248168) ─────────────────────────
    #[serde(default = "default_false")]
    pub attention_bias: bool,
    #[serde(default)]
    pub attention_dropout: f64,
    #[serde(default = "default_true")]
    pub attn_output_gate: bool,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub head_dim: usize,
    #[serde(default = "default_silu")]
    pub hidden_act: Activation,
    pub hidden_size: usize,
    #[serde(default)]
    pub initializer_range: f64,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    #[serde(default = "default_false")]
    pub output_router_logits: bool,
    #[serde(default)]
    pub router_aux_loss_coef: f64,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default = "default_linear_conv_kernel")]
    pub linear_conv_kernel_dim: usize,
    pub linear_key_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_value_head_dim: usize,
    #[serde(default = "default_mamba_ssm_dtype")]
    pub mamba_ssm_dtype: String,
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub mlp_only_layers: Vec<usize>,
    #[serde(default)]
    pub mtp_num_hidden_layers: usize,
    #[serde(default = "default_false")]
    pub mtp_use_dedicated_embeddings: bool,
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f64,
    #[serde(default = "default_rms_eps_1e6")]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub rope_parameters: MiniCpmRopeParameters,
    #[serde(default = "default_false")]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_true")]
    pub use_cache: bool,
    pub vocab_size: usize,
    #[serde(default, alias = "quantization")]
    pub quantization_config: Option<QuantizedConfig>,

    // ── Vision & slicing metadata ──────────────────────────────────────────────────────────
    #[serde(default)]
    pub query_num: usize,
    #[serde(default)]
    pub image_size: usize,
    #[serde(default = "default_false")]
    pub drop_vision_last_layer: bool,
    #[serde(default = "default_true")]
    pub batch_vision_input: bool,
    #[serde(default = "default_true")]
    pub use_image_id: bool,
    #[serde(default)]
    pub vision_batch_size: usize,
    #[serde(default)]
    pub insert_layer_id: usize,
    #[serde(default)]
    pub downsample_mode: String,
    #[serde(default = "default_true")]
    pub slice_mode: bool,
    #[serde(default)]
    pub slice_config: Option<MiniCpmSliceConfig>,
    #[serde(default)]
    pub vision_config: Option<MiniCpmVisionConfig>,

    // ── Omni audio / TTS / TDM duplex flags ────────────────────────────────────────────────
    #[serde(default = "default_true")]
    pub init_vision: bool,
    #[serde(default = "default_true")]
    pub init_audio: bool,
    #[serde(default = "default_true")]
    pub init_tts: bool,
    #[serde(default = "default_audio_pool_step")]
    pub audio_pool_step: usize,
    #[serde(default = "default_audio_chunk_length")]
    pub audio_chunk_length: f64,
    #[serde(default = "default_true")]
    pub stream_input: bool,
    #[serde(default = "default_listen_speak_type")]
    pub listen_speak_type: String,
    pub audio_config: MiniCpmAudioConfig,
    pub tts_config: MiniCpmTtsConfig,
    #[serde(default = "default_true")]
    pub duplex_slot_protocol: bool,
}

impl MiniCpmO5Config {
    /// Resolve per-layer attention type reusing [`crate::vision_models::qwen3_5_moe::config::LayerType`].
    pub fn resolved_layer_types(&self) -> Vec<LayerType> {
        if self.layer_types.len() == self.num_hidden_layers {
            self.layer_types
                .iter()
                .map(|s| match s.as_str() {
                    "full_attention" => LayerType::FullAttention,
                    _ => LayerType::LinearAttention,
                })
                .collect()
        } else {
            (0..self.num_hidden_layers)
                .map(|i| {
                    if (i + 1) % 4 == 0 {
                        LayerType::FullAttention
                    } else {
                        LayerType::LinearAttention
                    }
                })
                .collect()
        }
    }

    /// Infer the 3:1 `full_attention_interval` for [`Qwen3_5TextConfig`] from `layer_types`.
    pub fn full_attention_interval(&self) -> usize {
        self.resolved_layer_types()
            .iter()
            .position(|lt| *lt == LayerType::FullAttention)
            .map_or(4, |idx| idx + 1)
    }

    /// Bridge directly onto the engine's canonical `qwen3_5_moe::config::TextConfig`.
    pub fn to_qwen3_5_moe_text_config(&self) -> Qwen3_5TextConfig {
        Qwen3_5TextConfig {
            head_dim: self.head_dim,
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_key_value_heads,
            hidden_act: self.hidden_act,
            max_position_embeddings: self.max_position_embeddings,
            rms_norm_eps: self.rms_norm_eps,
            rope_parameters: Qwen3_5RopeParameters {
                rope_theta: self.rope_parameters.rope_theta,
                mrope_section: self.rope_parameters.mrope_section.clone(),
                partial_rotary_factor: self.rope_parameters.partial_rotary_factor,
            },
            moe_intermediate_size: self.moe_intermediate_size,
            shared_expert_intermediate_size: self.shared_expert_intermediate_size,
            num_experts: self.num_experts,
            num_experts_per_tok: self.num_experts_per_tok,
            norm_topk_prob: true,
            full_attention_interval: self.full_attention_interval(),
            linear_conv_kernel_dim: self.linear_conv_kernel_dim,
            linear_key_head_dim: self.linear_key_head_dim,
            linear_value_head_dim: self.linear_value_head_dim,
            linear_num_key_heads: self.linear_num_key_heads,
            linear_num_value_heads: self.linear_num_value_heads,
            intermediate_size: Some(self.intermediate_size),
            mlp_only_layers: self.mlp_only_layers.clone(),
            mtp_num_hidden_layers: self.mtp_num_hidden_layers,
            mtp_use_dedicated_embeddings: self.mtp_use_dedicated_embeddings,
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            modules: Vec::new(),
        }
    }

    /// Derive the 1.0 s TDM [`DuplexSlotProtocol`] parameters from this checkpoint config.
    pub fn duplex_protocol(&self) -> DuplexSlotProtocol {
        let input_sr = self.tts_config.audio_tokenizer_sample_rate.max(16_000) as u32;
        let samples_per_unit = (self.audio_chunk_length * input_sr as f64).round() as usize;
        // Whisper hop_length = 160 -> 100 mel frames per 1.0 s unit; conv2 stride=2 -> 50 frames.
        let mel_frames_per_unit = samples_per_unit / 160;
        let post_conv2_frames = mel_frames_per_unit.div_ceil(2);
        let pool = self.audio_pool_step.max(1);
        let pooled_tokens_per_unit = post_conv2_frames.div_ceil(pool);

        DuplexSlotProtocol {
            enabled: self.duplex_slot_protocol,
            unit_duration_secs: self.audio_chunk_length,
            input_sample_rate_hz: input_sr,
            output_sample_rate_hz: 24_000,
            samples_per_unit,
            mel_bins: self.audio_config.num_mel_bins,
            mel_frames_per_unit,
            audio_pool_step: pool,
            pooled_tokens_per_unit,
            listen_speak_type: self.listen_speak_type.clone(),
            listen_token_id: self.pad_token_id,
            speak_token_id: self.tts_config.audio_bos_token_id,
            text_eos_token_id: self.tts_config.text_eos_token_id,
            audio_eos_token_id: self.tts_config.audio_eos_token_id(),
            streaming_text_chunk_min: self.tts_config.streaming_text_chunk_min.max(1),
            streaming_text_chunk_max: self.tts_config.streaming_text_chunk_max.max(1),
            streaming_audio_chunk_size: self.tts_config.streaming_audio_chunk_size.max(1),
            s3_stream_chunk_size: self.tts_config.s3_stream_chunk_size.max(1),
            s3_stream_prelook_size: self.tts_config.s3_stream_prelook_size,
        }
    }
}
