//! Serde configuration structs for `inclusionAI/LLaDA3.0-Live` (Apache-2.0).
//!
//! Matches the three canonical Hugging Face JSON files byte-for-byte:
//! - Root manifest: `config.json` -> [`Llada3LiveManifestConfig`]
//! - Thinker: `thinker/config.json` -> [`Llada3LiveThinkerRootConfig`]
//! - Talker: `talker/config.json` -> [`Llada3LiveTalkerConfig`]

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::speech_models::{
    qwen3_asr::AudioEncoderConfig as Qwen3AsrAudioEncoderConfig,
    qwen3_tts::{CodePredictorConfig, CodecConfig, CodecDecoderConfig, TalkerConfig},
};

fn default_true() -> bool {
    true
}
fn default_thinker_path() -> String {
    "thinker/".to_string()
}
fn default_talker_path() -> String {
    "talker/".to_string()
}
fn default_chunk_ms() -> u32 {
    400
}
fn default_max_text_tokens() -> usize {
    5
}
fn default_left_context_chunks() -> usize {
    8
}
fn default_prepared_vocab() -> usize {
    157_248
}
fn default_sampling_rate() -> u32 {
    16_000
}
fn default_feature_size() -> usize {
    128
}
fn default_hop_length() -> usize {
    160
}
fn default_n_fft() -> usize {
    400
}
fn default_chunk_length() -> usize {
    30
}
fn default_n_samples() -> usize {
    480_000
}
fn default_nb_max_frames() -> usize {
    3000
}
fn default_padding_side() -> String {
    "right".to_string()
}
fn default_feature_extractor_type() -> String {
    "WhisperFeatureExtractor".to_string()
}
fn default_rms_eps() -> f64 {
    1e-6
}
fn default_rope_theta() -> f64 {
    6_000_000.0
}
fn default_talker_rope_theta() -> f64 {
    1_000_000.0
}
fn default_layer_group_size() -> usize {
    4
}
fn default_short_conv_kernel() -> usize {
    4
}
fn default_kda_lower_bound() -> f64 {
    -5.0
}
fn default_routed_scaling() -> f64 {
    2.5
}
fn default_head_dim() -> usize {
    128
}
fn default_n_window() -> usize {
    50
}
fn default_n_window_infer() -> usize {
    800
}
fn default_downsample_hidden() -> usize {
    480
}
fn default_adapter_layers() -> usize {
    2
}
fn default_gelu() -> String {
    "gelu".to_string()
}
fn default_silu() -> String {
    "silu".to_string()
}
fn default_sigmoid() -> String {
    "sigmoid".to_string()
}
fn default_fp32() -> String {
    "fp32".to_string()
}
fn default_noaux_tc() -> String {
    "noaux_tc".to_string()
}
fn default_head_wise() -> String {
    "head_wise".to_string()
}
fn default_sample_rate_24k() -> usize {
    24_000
}
fn default_samples_per_frame() -> usize {
    1920
}
fn default_frame_rate() -> f64 {
    12.5
}
fn default_feedback_codebooks() -> usize {
    16
}
fn default_max_past() -> usize {
    8192
}
fn default_speaker_name() -> String {
    "llada_female".to_string()
}
fn default_temperature() -> f64 {
    0.7
}
fn default_top_k() -> usize {
    30
}
fn default_top_p() -> f64 {
    0.9
}
fn default_repetition_penalty() -> f64 {
    1.05
}
fn default_seed() -> u64 {
    43
}

/// Subdirectory paths declared in the top-level `inclusionAI/LLaDA3.0-Live` `config.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Llada3ComponentPaths {
    #[serde(default = "default_thinker_path")]
    pub thinker: String,
    #[serde(default = "default_talker_path")]
    pub talker: String,
    #[serde(default)]
    pub router: Option<String>,
}

/// Top-level manifest `config.json` for `inclusionAI/LLaDA3.0-Live`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Llada3LiveManifestConfig {
    pub model_name: String,
    #[serde(default)]
    pub description: Option<String>,
    pub component_paths: Llada3ComponentPaths,
}

/// Special TDM full-duplex control token IDs emitted by the Thinker at every 400 ms slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Llada3DuplexControlIds {
    pub silence: u32,
    pub response: u32,
    pub backchannel: u32,
    pub listen: u32,
    pub turn_eos: u32,
    pub im_end: u32,
}

impl Default for Llada3DuplexControlIds {
    fn default() -> Self {
        Self {
            silence: 157_201,
            response: 157_202,
            backchannel: 157_203,
            listen: 157_204,
            turn_eos: 157_205,
            im_end: 157_198,
        }
    }
}

/// Time-Division Multiplexed (TDM) duplex protocol settings (`400 ms` slots, max `5` text tokens).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Llada3DuplexProtocol {
    pub format: String,
    pub ids: Llada3DuplexControlIds,
    #[serde(default = "default_chunk_ms")]
    pub chunk_ms: u32,
    #[serde(default = "default_max_text_tokens")]
    pub max_text_tokens: usize,
    #[serde(default = "default_true")]
    pub explicit_text_token_ids: bool,
    #[serde(default = "default_prepared_vocab")]
    pub prepared_model_vocab_rows: usize,
}

/// Whisper-compatible log-mel feature extractor config for the Thinker audio encoder.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Llada3FeatureExtractorConfig {
    #[serde(default = "default_chunk_length")]
    pub chunk_length: usize,
    #[serde(default)]
    pub dither: f64,
    #[serde(default = "default_feature_extractor_type")]
    pub feature_extractor_type: String,
    #[serde(default = "default_feature_size")]
    pub feature_size: usize,
    #[serde(default = "default_hop_length")]
    pub hop_length: usize,
    #[serde(default = "default_n_fft")]
    pub n_fft: usize,
    #[serde(default = "default_n_samples")]
    pub n_samples: usize,
    #[serde(default = "default_nb_max_frames")]
    pub nb_max_frames: usize,
    #[serde(default = "default_padding_side")]
    pub padding_side: String,
    #[serde(default)]
    pub padding_value: f64,
    #[serde(default)]
    pub processor_class: Option<String>,
    #[serde(default = "default_true")]
    pub return_attention_mask: bool,
    #[serde(default = "default_sampling_rate")]
    pub sampling_rate: u32,
}

impl Default for Llada3FeatureExtractorConfig {
    fn default() -> Self {
        Self {
            chunk_length: default_chunk_length(),
            dither: 0.0,
            feature_extractor_type: default_feature_extractor_type(),
            feature_size: default_feature_size(),
            hop_length: default_hop_length(),
            n_fft: default_n_fft(),
            n_samples: default_n_samples(),
            nb_max_frames: default_nb_max_frames(),
            padding_side: default_padding_side(),
            padding_value: 0.0,
            processor_class: Some("LLaDA3LiveProcessor".to_string()),
            return_attention_mask: true,
            sampling_rate: default_sampling_rate(),
        }
    }
}

/// Duplex streaming parameters nested under `duplex` in `thinker/config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Llada3DuplexConfig {
    pub protocol: Llada3DuplexProtocol,
    #[serde(default)]
    pub feature_extractor: Llada3FeatureExtractorConfig,
    #[serde(default)]
    pub system_prompt: String,
    #[serde(default = "default_left_context_chunks")]
    pub audio_left_context_chunks: usize,
    #[serde(default)]
    pub additional_system_prompts: BTreeMap<String, String>,
}

impl Llada3DuplexConfig {
    /// PCM sample count for one TDM audio chunk (`400 ms @ 16 kHz = 6400` samples).
    pub fn chunk_samples(&self) -> usize {
        (self.feature_extractor.sampling_rate as usize * self.protocol.chunk_ms as usize) / 1000
    }
}

/// Self-speculative block-diffusion metadata inside `text_config.self_spec_config`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Llada3SelfSpecConfig {
    pub algorithm: String,
    pub block_size: usize,
    pub block_origin: String,
    #[serde(default)]
    pub full_width_blocks: bool,
    pub valid_vocab_size: usize,
    #[serde(default)]
    pub bidirectional_preview: bool,
    #[serde(default)]
    pub source_checkpoint_format: usize,
    #[serde(default)]
    pub format_version: usize,
}

/// Optional RoPE parameter block inside `text_config.rope_parameters`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Llada3RopeParameters {
    pub rope_type: String,
    pub rope_theta: f64,
    #[serde(default)]
    pub partial_rotary_factor: Option<f64>,
}

/// BailingMoE3 hybrid text backbone (`3:1` KDA gated linear attention + MLA compressed KV
/// + Top-8/128 routed MoE + 1 shared expert).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Llada3BailingMoe3Config {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    pub intermediate_size: usize,
    #[serde(default)]
    pub q_lora_rank: Option<usize>,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub qk_head_dim: usize,
    pub v_head_dim: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_layer_group_size")]
    pub layer_group_size: usize,
    #[serde(default = "default_short_conv_kernel")]
    pub short_conv_kernel_size: usize,
    #[serde(default = "default_kda_lower_bound")]
    pub kda_lower_bound: f64,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    pub moe_intermediate_size: usize,
    pub moe_shared_expert_intermediate_size: usize,
    #[serde(default = "default_left_context_chunks")]
    pub n_group: usize,
    #[serde(default = "default_layer_group_size")]
    pub topk_group: usize,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    #[serde(default = "default_routed_scaling")]
    pub routed_scaling_factor: f64,
    pub vocab_size: usize,
    #[serde(default)]
    pub mask_token_id: u32,
    pub num_key_value_heads: usize,
    #[serde(default)]
    pub use_bias: bool,
    #[serde(default = "default_true")]
    pub use_qk_norm: bool,
    #[serde(default = "default_true")]
    pub use_cache: bool,
    #[serde(default = "default_true")]
    pub moe_router_enable_expert_bias: bool,
    #[serde(default = "default_sigmoid")]
    pub scoring_func: String,
    #[serde(default = "default_fp32")]
    pub router_dtype: String,
    #[serde(default)]
    pub scale_router_input: bool,
    #[serde(default = "default_noaux_tc")]
    pub topk_method: String,
    #[serde(default)]
    pub use_mla_nope: bool,
    #[serde(default)]
    pub partial_rotary_factor: f64,
    #[serde(default)]
    pub rotary_dim: usize,
    #[serde(default = "default_true")]
    pub linear_silu: bool,
    #[serde(default)]
    pub group_norm_size: usize,
    #[serde(default)]
    pub num_kv_heads_for_linear_attn: usize,
    #[serde(default)]
    pub attention_dropout: f64,
    #[serde(default)]
    pub initializer_range: f64,
    #[serde(default = "default_true")]
    pub rope_interleave: bool,
    #[serde(default = "default_true")]
    pub no_kda_lora: bool,
    #[serde(default = "default_true")]
    pub kda_safe_gate: bool,
    #[serde(default = "default_head_wise")]
    pub gated_attention_proj_granularity_type: String,
    #[serde(default = "default_silu")]
    pub hidden_act: String,
    #[serde(default)]
    pub num_shared_experts: usize,
    #[serde(default = "default_sigmoid")]
    pub score_function: String,
    #[serde(default)]
    pub num_nextn_predict_layers: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub use_qkv_bias: bool,
    #[serde(default)]
    pub bos_token_id: u32,
    #[serde(default)]
    pub eos_token_id: u32,
    #[serde(default)]
    pub pad_token_id: u32,
    #[serde(default)]
    pub model_type: String,
    #[serde(default)]
    pub self_spec_config: Option<Llada3SelfSpecConfig>,
    #[serde(default)]
    pub rope_parameters: Option<Llada3RopeParameters>,
}

impl Llada3BailingMoe3Config {
    /// Returns `true` when `layer_idx` uses compressed-KV MLA full attention (`1` in every
    /// `layer_group_size` layers), and `false` when it uses recurrent KDA gated linear attention.
    pub fn is_mla_layer(&self, layer_idx: usize) -> bool {
        if self.layer_group_size == 0 {
            return true;
        }
        (layer_idx + 1).is_multiple_of(self.layer_group_size)
    }

    /// Returns `true` when `layer_idx` uses sparse MoE + shared expert (vs dense SwiGLU).
    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        self.num_experts > 0 && layer_idx >= self.first_k_dense_replace
    }
}

/// 32-layer Conv2d-stem + Transformer audio encoder configuration (`thinker_config.audio_config`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Llada3AudioConfig {
    pub d_model: usize,
    pub num_mel_bins: usize,
    pub encoder_layers: usize,
    pub encoder_attention_heads: usize,
    pub encoder_ffn_dim: usize,
    #[serde(default = "default_downsample_hidden")]
    pub downsample_hidden_size: usize,
    #[serde(default = "default_n_window")]
    pub n_window: usize,
    #[serde(default = "default_n_window_infer")]
    pub n_window_infer: usize,
    #[serde(default)]
    pub max_position_embeddings: usize,
    #[serde(default = "default_gelu")]
    pub activation_function: String,
    #[serde(default = "default_adapter_layers")]
    pub adapter_num_layers: usize,
    pub adapter_hidden_dim: usize,
    pub adapter_output_dim: usize,
    #[serde(default = "default_gelu")]
    pub adapter_activation: String,
    #[serde(default)]
    pub adapter_include_origin_projector: bool,
    #[serde(default)]
    pub scale_embedding: bool,
    #[serde(default)]
    pub model_type: String,
}

impl Llada3AudioConfig {
    /// Convert to [`Qwen3AsrAudioEncoderConfig`] to directly reuse the AuT Conv2d+Transformer
    /// encoder stack in `qwen3_asr`.
    pub fn to_qwen3_asr_audio_config(
        &self,
        fe: &Llada3FeatureExtractorConfig,
    ) -> Qwen3AsrAudioEncoderConfig {
        Qwen3AsrAudioEncoderConfig {
            d_model: self.d_model,
            num_layers: self.encoder_layers,
            num_heads: self.encoder_attention_heads,
            ffn_dim: self.encoder_ffn_dim,
            n_mels: self.num_mel_bins,
            conv_channels: self.downsample_hidden_size,
            output_dim: self.adapter_output_dim,
            sampling_rate: fe.sampling_rate as usize,
            hop_length: fe.hop_length,
            window_size: fe.n_fft,
            n_window: self.n_window,
            n_window_infer: self.n_window_infer,
        }
    }
}

/// Nested `thinker_config` block inside `thinker/config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Llada3ThinkerConfig {
    #[serde(default)]
    pub model_type: String,
    pub text_config: Llada3BailingMoe3Config,
    pub audio_config: Llada3AudioConfig,
    #[serde(default)]
    pub bos_token_id: u32,
    #[serde(default)]
    pub eos_token_id: u32,
    #[serde(default)]
    pub pad_token_id: u32,
    #[serde(default)]
    pub audio_token_id: u32,
    #[serde(default)]
    pub vocab_size: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub dtype: Option<String>,
}

/// Full `thinker/config.json` root struct (`model_type = "llada3_live"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Llada3LiveThinkerRootConfig {
    pub model_type: String,
    #[serde(default)]
    pub transformers_version: Option<String>,
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default)]
    pub auto_map: BTreeMap<String, String>,
    #[serde(default)]
    pub conversation_format: Option<String>,
    pub duplex: Llada3DuplexConfig,
    pub thinker_config: Llada3ThinkerConfig,
    #[serde(default)]
    pub bos_token_id: u32,
    #[serde(default)]
    pub eos_token_id: u32,
    #[serde(default)]
    pub pad_token_id: u32,
    #[serde(default)]
    pub audio_token_id: u32,
    #[serde(default)]
    pub vocab_size: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub dtype: Option<String>,
}

/// MTP sub-talker config (`talker/config.json` -> `mtp_config`) predicting residual codebooks `1..16`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Llada3MtpConfig {
    #[serde(default = "default_true")]
    pub attention_gate: bool,
    pub backbone_dim: usize,
    pub dim: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    pub intermediate_size: usize,
    #[serde(default = "default_rms_eps")]
    pub norm_eps: f64,
    pub num_codebooks: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    #[serde(default = "default_true")]
    pub residual_stream: bool,
    #[serde(default = "default_talker_rope_theta")]
    pub rope_theta: f64,
    pub shared_layers: usize,
    pub vocab_size: usize,
}

impl Llada3MtpConfig {
    pub fn to_code_predictor_config(&self) -> CodePredictorConfig {
        CodePredictorConfig {
            hidden_size: self.dim,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.shared_layers,
            num_attention_heads: self.num_heads,
            num_key_value_heads: self.num_kv_heads,
            num_code_groups: self.num_codebooks,
            vocab_size: self.vocab_size,
            head_dim: self.head_dim,
            rope_theta: self.rope_theta,
            rms_norm_eps: self.norm_eps,
            max_position_embeddings: 8192,
        }
    }
}

/// Speaker entry in `talker/config.json` -> `speakers`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Llada3SpeakerEntry {
    #[serde(default)]
    pub dialect: bool,
    pub id: u32,
}

/// Talker transformer backbone config (`talker/config.json` -> `talker_config`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Llada3TalkerBackboneConfig {
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub attention_dropout: f64,
    pub codec_bos_id: u32,
    pub codec_eos_token_id: u32,
    #[serde(default)]
    pub codec_language_id: BTreeMap<String, u32>,
    #[serde(default)]
    pub codec_nothink_id: u32,
    pub codec_pad_id: u32,
    #[serde(default)]
    pub codec_seg_eos_id: u32,
    #[serde(default)]
    pub codec_think_bos_id: u32,
    #[serde(default)]
    pub codec_think_eos_id: u32,
    #[serde(default)]
    pub codec_think_id: u32,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_silu")]
    pub hidden_act: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    #[serde(default)]
    pub max_position_embeddings: usize,
    pub num_attention_heads: usize,
    pub num_code_groups: usize,
    pub num_hidden_layers: usize,
    pub num_key_value_heads: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_talker_rope_theta")]
    pub rope_theta: f64,
    pub text_hidden_size: usize,
    pub text_vocab_size: usize,
    pub vocab_size: usize,
}

/// Full `talker/config.json` root struct (`model_type = "llada3_live_talker"`), combining
/// the 28-layer Qwen3-style Talker, 4-layer MTP residual predictor, and 8-layer 16-RVQ `Code2Wav`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Llada3LiveTalkerConfig {
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default)]
    pub auto_map: BTreeMap<String, String>,
    pub decoder_config: CodecDecoderConfig,
    #[serde(default = "default_true")]
    pub default_advance_on_chunk_limit: bool,
    #[serde(default)]
    pub default_anchor_frames: usize,
    #[serde(default = "default_true")]
    pub default_carry_trailing_space: bool,
    #[serde(default = "default_true")]
    pub default_do_reindex: bool,
    #[serde(default)]
    pub default_keep_recent_frames: usize,
    #[serde(default)]
    pub default_mtp_keep_recent_frames: usize,
    #[serde(default)]
    pub default_mtp_top_k: usize,
    #[serde(default)]
    pub default_pad_after: usize,
    #[serde(default = "default_repetition_penalty")]
    pub default_repetition_penalty: f64,
    #[serde(default = "default_seed")]
    pub default_seed: u64,
    #[serde(default)]
    pub default_silence_early_stop_frames: usize,
    #[serde(default)]
    pub default_silence_rms_threshold: f64,
    #[serde(default)]
    pub default_sliding_seen: usize,
    #[serde(default = "default_speaker_name")]
    pub default_speaker: String,
    #[serde(default = "default_temperature")]
    pub default_temperature: f64,
    #[serde(default = "default_top_k")]
    pub default_top_k: usize,
    #[serde(default = "default_top_p")]
    pub default_top_p: f64,
    #[serde(default)]
    pub dtype: Option<String>,
    #[serde(default = "default_feedback_codebooks")]
    pub feedback_codebooks: usize,
    #[serde(default = "default_frame_rate")]
    pub frame_rate: f64,
    #[serde(default)]
    pub im_end_token_id: u32,
    #[serde(default)]
    pub im_start_token_id: u32,
    #[serde(default = "default_max_past")]
    pub max_past: usize,
    pub model_type: String,
    pub mtp_config: Llada3MtpConfig,
    #[serde(default = "default_sample_rate_24k")]
    pub sample_rate: usize,
    #[serde(default = "default_samples_per_frame")]
    pub samples_per_frame: usize,
    #[serde(default)]
    pub seg_text_eos_token_id: u32,
    #[serde(default)]
    pub speakers: BTreeMap<String, Llada3SpeakerEntry>,
    pub talker_config: Llada3TalkerBackboneConfig,
    #[serde(default)]
    pub transformers_version: Option<String>,
    pub tts_bos_token_id: u32,
    pub tts_eos_token_id: u32,
    pub tts_pad_token_id: u32,
}

impl Llada3LiveTalkerConfig {
    /// Adapt `talker_config` + `mtp_config` + `speakers` to `qwen3_tts::TalkerConfig` so we
    /// directly reuse [`crate::speech_models::qwen3_tts::Talker`].
    pub fn to_qwen3_talker_config(&self) -> TalkerConfig {
        let tc = &self.talker_config;
        let spk_id = self
            .speakers
            .iter()
            .map(|(k, v)| (k.clone(), v.id))
            .collect();
        TalkerConfig {
            hidden_size: tc.hidden_size,
            intermediate_size: tc.intermediate_size,
            num_hidden_layers: tc.num_hidden_layers,
            num_attention_heads: tc.num_attention_heads,
            num_key_value_heads: tc.num_key_value_heads,
            num_code_groups: tc.num_code_groups,
            vocab_size: tc.vocab_size,
            text_vocab_size: tc.text_vocab_size,
            text_hidden_size: tc.text_hidden_size,
            head_dim: tc.head_dim,
            rope_theta: tc.rope_theta,
            rms_norm_eps: tc.rms_norm_eps,
            max_position_embeddings: tc.max_position_embeddings,
            position_id_per_seconds: self.frame_rate.round() as usize,
            rope_scaling: None,
            code_predictor_config: self.mtp_config.to_code_predictor_config(),
            codec_bos_id: tc.codec_bos_id,
            codec_eos_token_id: tc.codec_eos_token_id,
            codec_pad_id: tc.codec_pad_id,
            codec_think_id: tc.codec_think_id,
            codec_nothink_id: tc.codec_nothink_id,
            codec_think_bos_id: tc.codec_think_bos_id,
            codec_think_eos_id: tc.codec_think_eos_id,
            spk_id,
            spk_is_dialect: BTreeMap::new(),
            codec_language_id: tc.codec_language_id.clone(),
        }
    }

    /// Adapt `decoder_config` to `qwen3_tts::CodecConfig` so we directly reuse
    /// [`crate::speech_models::qwen3_tts::CodecDecoder`] and `ChunkedCodecStreamer`.
    pub fn to_codec_config(&self) -> CodecConfig {
        let upsample: usize = self.decoder_config.upsample_rates.iter().product::<usize>()
            * self
                .decoder_config
                .upsampling_ratios
                .iter()
                .product::<usize>();
        CodecConfig {
            model_type: "llada3_live_code2wav".to_string(),
            input_sample_rate: self.sample_rate,
            output_sample_rate: self.sample_rate,
            decode_upsample_rate: upsample.max(1),
            encode_downsample_rate: upsample.max(1),
            encoder_valid_num_quantizers: self.decoder_config.num_quantizers,
            decoder_config: self.decoder_config.clone(),
        }
    }

    /// Resolve a speaker name (or default speaker) to its codec token ID.
    pub fn resolve_speaker_id(&self, speaker: Option<&str>) -> Option<u32> {
        let name = speaker
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(self.default_speaker.as_str());
        self.speakers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.id)
            .or_else(|| self.speakers.get("default").map(|v| v.id))
            .or_else(|| self.speakers.values().next().map(|v| v.id))
    }
}
