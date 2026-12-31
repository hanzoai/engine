#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! Streaming full-duplex session hook for [`super::Qwen3OmniModel`].
//!
//! Wraps the existing `Qwen3-Omni` `AudioTower` + `Thinker` + `Talker` + `CodePredictor` +
//! `Code2Wav` stack into a stateful, chunked full-duplex session with:
//! - Streaming 16 kHz mono PCM input buffering (`push_pcm_f32` / `push_pcm_i16`),
//! - Incremental chunk execution (`step_audio_chunk`) through Whisper log-mel -> `AudioTower` ->
//!   `Thinker` -> `Talker` + `CodePredictor` -> `Code2Wav` (24 kHz PCM16),
//! - Fixed-frame outbound PCM16 framing (`pop_pcm_frame`) for low-latency realtime playback,
//! - Instant barge-in cancellation (`barge_in()` + optional energy-triggered auto barge-in) and
//!   full session `reset()`.

use std::collections::VecDeque;
use std::sync::Arc;

use hanzo_ml::{DType, IndexOp, Result, Tensor};

use crate::speech_models::utils::{log_mel_tensor, Sample};

use super::modality::ModalityInput;
use super::{
    argmax_u32, causal_mask, omni_audio_feat_len, speaker_id, Qwen3OmniModel, ASSISTANT_TOKEN_ID,
    DEFAULT_SPEAKER,
};

pub const QWEN3_OMNI_INPUT_SAMPLE_RATE_HZ: u32 = 16_000;
pub const QWEN3_OMNI_OUTPUT_SAMPLE_RATE_HZ: u32 = 24_000;
const WHISPER_N_FFT: usize = 400;
const WHISPER_HOP_LENGTH: usize = 160;
const NEWLINE_TOKEN_ID: u32 = 198;

/// Runtime configuration for [`Qwen3OmniDuplexSession`].
#[derive(Debug, Clone)]
pub struct Qwen3OmniDuplexConfig {
    pub input_sample_rate_hz: u32,
    pub output_sample_rate_hz: u32,
    pub chunk_duration_ms: usize,
    pub speaker: String,
    pub max_text_tokens_per_chunk: usize,
    pub max_codec_frames_per_chunk: usize,
    pub auto_barge_in: bool,
    pub barge_in_rms_threshold: f32,
}

impl Default for Qwen3OmniDuplexConfig {
    fn default() -> Self {
        Self {
            input_sample_rate_hz: QWEN3_OMNI_INPUT_SAMPLE_RATE_HZ,
            output_sample_rate_hz: QWEN3_OMNI_OUTPUT_SAMPLE_RATE_HZ,
            chunk_duration_ms: 1000,
            speaker: DEFAULT_SPEAKER.to_string(),
            max_text_tokens_per_chunk: 8,
            max_codec_frames_per_chunk: 16,
            auto_barge_in: true,
            barge_in_rms_threshold: 0.05,
        }
    }
}

impl Qwen3OmniDuplexConfig {
    pub fn samples_per_chunk(&self) -> usize {
        ((self.input_sample_rate_hz as usize) * self.chunk_duration_ms.max(20)) / 1000
    }
}

/// Duplex turn state for [`Qwen3OmniDuplexSession`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen3OmniDuplexState {
    Listening,
    Speaking,
}

/// Output produced by [`Qwen3OmniDuplexSession::step_audio_chunk`].
#[derive(Debug, Clone)]
pub struct Qwen3OmniDuplexChunkOutput {
    pub chunk_index: usize,
    pub barge_in_triggered: bool,
    pub audio_feature_tokens: usize,
    pub text_token_ids: Vec<u32>,
    pub codec_frames: usize,
    pub pcm_24k_i16: Vec<i16>,
    pub state: Qwen3OmniDuplexState,
}

/// Streaming full-duplex session wrapping an existing [`Qwen3OmniModel`].
pub struct Qwen3OmniDuplexSession {
    model: Arc<Qwen3OmniModel>,
    cfg: Qwen3OmniDuplexConfig,
    speaker_id: u32,
    samples_per_chunk: usize,
    input_pcm_buf: Vec<f32>,
    pending_pcm_i16: VecDeque<i16>,
    history_ids: Vec<u32>,
    state: Qwen3OmniDuplexState,
    chunk_index: usize,
    barge_in_count: usize,
    cancelled: bool,
}

impl Qwen3OmniDuplexSession {
    pub fn new(model: Arc<Qwen3OmniModel>, cfg: Qwen3OmniDuplexConfig) -> Result<Self> {
        let sid = speaker_id(&cfg.speaker).ok_or_else(|| {
            hanzo_ml::Error::Msg(format!(
                "Qwen3OmniDuplexSession: unknown speaker {:?}",
                cfg.speaker
            ))
        })?;
        let samples_per_chunk = cfg.samples_per_chunk().max(WHISPER_N_FFT);
        Ok(Self {
            model,
            cfg,
            speaker_id: sid,
            samples_per_chunk,
            input_pcm_buf: Vec::with_capacity(samples_per_chunk * 2),
            pending_pcm_i16: VecDeque::new(),
            history_ids: Vec::new(),
            state: Qwen3OmniDuplexState::Listening,
            chunk_index: 0,
            barge_in_count: 0,
            cancelled: false,
        })
    }

    pub fn config(&self) -> &Qwen3OmniDuplexConfig {
        &self.cfg
    }

    pub fn state(&self) -> Qwen3OmniDuplexState {
        self.state
    }

    pub fn samples_per_chunk(&self) -> usize {
        self.samples_per_chunk
    }

    pub fn buffered_input_samples(&self) -> usize {
        self.input_pcm_buf.len()
    }

    pub fn pending_pcm_samples(&self) -> usize {
        self.pending_pcm_i16.len()
    }

    pub fn chunk_index(&self) -> usize {
        self.chunk_index
    }

    pub fn barge_in_count(&self) -> usize {
        self.barge_in_count
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled
    }

    /// Instant barge-in cancellation: aborts active speech synthesis, discards buffered outbound
    /// 24 kHz PCM frames, and transitions immediately to [`Qwen3OmniDuplexState::Listening`].
    pub fn barge_in(&mut self) {
        self.cancelled = true;
        self.pending_pcm_i16.clear();
        self.state = Qwen3OmniDuplexState::Listening;
        self.barge_in_count += 1;
    }

    /// Full session reset: clears input/output PCM buffers, conversation history, Thinker KV cache,
    /// and counters.
    pub fn reset(&mut self) {
        self.input_pcm_buf.clear();
        self.pending_pcm_i16.clear();
        self.history_ids.clear();
        self.state = Qwen3OmniDuplexState::Listening;
        self.chunk_index = 0;
        self.barge_in_count = 0;
        self.cancelled = false;
        let mut cache = self.model.cache.normal();
        for layer_cache in cache.0.iter_mut() {
            layer_cache.reset();
        }
    }

    /// Pop up to `frame_samples` signed 16-bit 24 kHz PCM samples from the outbound streaming queue.
    pub fn pop_pcm_frame(&mut self, frame_samples: usize) -> Vec<i16> {
        let take = frame_samples.min(self.pending_pcm_i16.len());
        let out: Vec<i16> = self.pending_pcm_i16.drain(..take).collect();
        if self.pending_pcm_i16.is_empty() && self.state == Qwen3OmniDuplexState::Speaking {
            self.state = Qwen3OmniDuplexState::Listening;
        }
        out
    }

    /// Push arbitrary streaming `f32` 16 kHz mono samples; invokes [`Self::step_audio_chunk`] once
    /// each complete `samples_per_chunk` window accumulates.
    pub fn push_pcm_f32(&mut self, samples_16k: &[f32]) -> Result<Vec<Qwen3OmniDuplexChunkOutput>> {
        self.input_pcm_buf.extend_from_slice(samples_16k);
        let mut outputs = Vec::new();
        while self.input_pcm_buf.len() >= self.samples_per_chunk {
            let chunk: Vec<f32> = self.input_pcm_buf.drain(..self.samples_per_chunk).collect();
            outputs.push(self.step_audio_chunk(&chunk)?);
        }
        Ok(outputs)
    }

    /// Push arbitrary streaming signed 16-bit 16 kHz mono PCM samples.
    pub fn push_pcm_i16(&mut self, pcm_16k: &[i16]) -> Result<Vec<Qwen3OmniDuplexChunkOutput>> {
        let f32_samples: Vec<f32> = pcm_16k.iter().map(|&s| s as f32 / 32768.0).collect();
        self.push_pcm_f32(&f32_samples)
    }

    /// Run one full streaming duplex chunk step through `AudioTower` -> `Thinker` -> `Talker` +
    /// `CodePredictor` -> `Code2Wav` (24 kHz PCM16).
    pub fn step_audio_chunk(&mut self, chunk_16k: &[f32]) -> Result<Qwen3OmniDuplexChunkOutput> {
        let mut barge_in_triggered = false;
        let active_speech =
            self.state == Qwen3OmniDuplexState::Speaking || !self.pending_pcm_i16.is_empty();
        if self.cfg.auto_barge_in
            && active_speech
            && rms_energy(chunk_16k) >= self.cfg.barge_in_rms_threshold
        {
            self.barge_in();
            let idx = self.chunk_index;
            self.chunk_index += 1;
            return Ok(Qwen3OmniDuplexChunkOutput {
                chunk_index: idx,
                barge_in_triggered: true,
                audio_feature_tokens: 0,
                text_token_ids: Vec::new(),
                codec_frames: 0,
                pcm_24k_i16: Vec::new(),
                state: self.state,
            });
        }

        // Clear any prior cancellation latch once a fresh listening turn begins.
        self.cancelled = false;

        let device = self.model.device().clone();
        let dtype = self.model.dtype;
        let tc = &self.model.cfg.thinker_config;
        let n_mels = tc.audio_config.num_mel_bins;

        // 1. 16 kHz PCM -> Whisper log-mel [1, n_mels, T_mel].
        let mel = log_mel_tensor(
            chunk_16k,
            WHISPER_N_FFT,
            WHISPER_HOP_LENGTH,
            n_mels,
            self.cfg.input_sample_rate_hz,
            &device,
        )?
        .unsqueeze(0)?
        .to_dtype(dtype)?;
        let mel_frames = mel.dim(2)?;
        let audio_feature_tokens = omni_audio_feat_len(mel_frames).max(1);

        // 2. Assemble chatml prompt with `<audio_token * audio_feature_tokens>` + assistant header.
        let nl = NEWLINE_TOKEN_ID % (tc.text_config.vocab_size as u32);
        let mut seq_ids = Vec::with_capacity(audio_feature_tokens + 12);
        seq_ids.push(self.model.cfg.im_start_token_id);
        seq_ids.push(self.model.cfg.user_token_id);
        seq_ids.push(nl);
        seq_ids.push(tc.audio_start_token_id);
        seq_ids.extend(std::iter::repeat_n(tc.audio_token_id, audio_feature_tokens));
        seq_ids.push(tc.audio_end_token_id);
        seq_ids.push(self.model.cfg.im_end_token_id);
        seq_ids.push(self.model.cfg.im_start_token_id);
        seq_ids.push(ASSISTANT_TOKEN_ID);
        seq_ids.push(nl);

        // 3. Understand + Think: fuse AudioTower embeddings into Thinker and decode text tokens.
        let prefill_ids = Tensor::from_vec(seq_ids.clone(), (1, seq_ids.len()), &device)?;
        let prefill_mask = causal_mask(seq_ids.len(), dtype, &device)?;
        let (mut logits, mut hs) = self.model.forward(
            &prefill_ids,
            &[(tc.audio_token_id, ModalityInput::Audio(mel.clone()))],
            &[0],
            Some(&prefill_mask),
        )?;

        // Ensure at least 2 generated tokens when uncanceled so `build_talker_prefill` has >= 4
        // assistant positions (`im_start`, `assistant`, `nl`, `tok0`, ...).
        let max_text = self.cfg.max_text_tokens_per_chunk.max(2);
        let mut text_token_ids = Vec::with_capacity(max_text);
        let mut last_thinker_embed = hs[0].clone();
        let accept_layer = self
            .model
            .cfg
            .talker_config
            .accept_hidden_layer
            .min(hs.len().saturating_sub(1));
        let mut last_thinker_hidden = hs[accept_layer].clone();

        for step in 0..max_text {
            if self.cancelled {
                barge_in_triggered = true;
                break;
            }
            let cur_len = logits.dim(1)?;
            let last_logits = logits
                .i((0, cur_len - 1, ..))?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()?;
            let next_tok = argmax_u32(&last_logits);
            text_token_ids.push(next_tok);
            seq_ids.push(next_tok);
            if next_tok == self.model.cfg.im_end_token_id && step >= 1 {
                break;
            }
            if step + 1 < max_text {
                let ids_t = Tensor::from_vec(seq_ids.clone(), (1, seq_ids.len()), &device)?;
                let mask = causal_mask(seq_ids.len(), dtype, &device)?;
                let (l, h) = self.model.forward(
                    &ids_t,
                    &[(tc.audio_token_id, ModalityInput::Audio(mel.clone()))],
                    &[0],
                    Some(&mask),
                )?;
                last_thinker_embed = h[0].clone();
                last_thinker_hidden = h[accept_layer].clone();
                logits = l;
                hs = h;
            }
        }
        let _ = hs;

        // 4. Speak: Talker + CodePredictor -> Code2Wav 24 kHz PCM16 (unless cancelled).
        let (codec_frames, pcm_24k_i16) =
            if !self.cancelled && self.model.cfg.enable_audio_output && self.cfg.max_codec_frames_per_chunk > 0
            {
                let codes = self.model.generate_codes(
                    &last_thinker_hidden,
                    &last_thinker_embed,
                    &seq_ids,
                    self.speaker_id,
                    self.cfg.max_codec_frames_per_chunk,
                )?;
                let n_frames = codes.dim(2)?;
                if n_frames > 0 && !self.cancelled {
                    let wav = self.model.code2wav.decode(&codes)?;
                    let f32_wav = wav.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
                    let pcm: Vec<i16> = f32_wav.iter().map(Sample::to_i16).collect();
                    self.pending_pcm_i16.extend(pcm.iter().copied());
                    self.state = Qwen3OmniDuplexState::Speaking;
                    (n_frames, pcm)
                } else {
                    self.state = Qwen3OmniDuplexState::Listening;
                    (0, Vec::new())
                }
            } else {
                self.state = Qwen3OmniDuplexState::Listening;
                (0, Vec::new())
            };

        self.history_ids.extend_from_slice(&seq_ids);
        let idx = self.chunk_index;
        self.chunk_index += 1;

        Ok(Qwen3OmniDuplexChunkOutput {
            chunk_index: idx,
            barge_in_triggered,
            audio_feature_tokens,
            text_token_ids,
            codec_frames,
            pcm_24k_i16,
            state: self.state,
        })
    }
}

fn rms_energy(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    use hanzo_ml::{DType, Device, Result, Shape, Tensor};
    use hanzo_nn::var_builder::SimpleBackend;
    use hanzo_nn::{Init, VarMap};
    use hanzo_quant::{Comm, Id, ShardedSafeTensors, ShardedVarBuilder};

    use super::*;
    use crate::layers::Activation;
    use crate::paged_attention::AttentionImplementation;
    use crate::vision_models::qwen3_omni::config::{
        Code2WavConfig, CodePredictorConfig, OmniAudioConfig, OmniTextConfig, Qwen3OmniConfig,
        RopeScaling, TalkerConfig, TalkerTextConfig, ThinkerConfig, VisionConfig,
    };

    struct SyntheticOmniBackend {
        varmap: VarMap,
        overrides: Mutex<HashMap<String, Tensor>>,
    }

    impl SyntheticOmniBackend {
        fn new(overrides: HashMap<String, Tensor>) -> Self {
            Self {
                varmap: VarMap::new(),
                overrides: Mutex::new(overrides),
            }
        }
    }

    impl SimpleBackend for SyntheticOmniBackend {
        fn get(
            &self,
            s: Shape,
            name: &str,
            _h: Init,
            dtype: DType,
            dev: &Device,
        ) -> Result<Tensor> {
            if let Some(t) = self.overrides.lock().unwrap().get(name) {
                return t.to_dtype(dtype)?.to_device(dev);
            }
            let count = s.elem_count();
            let mut seed: u64 = 0x811c_9dc5;
            for b in name.bytes() {
                seed ^= b as u64;
                seed = seed.wrapping_mul(0x0100_0193);
            }
            let is_norm = name.ends_with("norm.weight")
                || name.ends_with("ln_q.weight")
                || name.ends_with("ln_post.weight");
            let is_bias = name.ends_with(".bias");
            let is_scale = name.ends_with(".scale") || name.ends_with(".gamma");
            let vals: Vec<f32> = if is_norm || is_scale {
                vec![1.0f32; count]
            } else if is_bias || name.ends_with(".alpha") || name.ends_with(".beta") {
                vec![0.0f32; count]
            } else {
                (0..count)
                    .map(|_| {
                        seed = seed
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1_442_695_040_888_963_407);
                        (((seed >> 40) as f32) / 16_777_216.0 - 0.5) * 0.05
                    })
                    .collect()
            };
            let t = Tensor::from_vec(vals, s.clone(), dev)?.to_dtype(dtype)?;
            let _ = self.varmap.get(s, name, Init::Const(0.0), dtype, dev);
            Ok(t)
        }

        fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> Result<Tensor> {
            if let Some(t) = self.overrides.lock().unwrap().get(name) {
                return t.to_dtype(dtype)?.to_device(dev);
            }
            self.varmap.get_unchecked(name, dtype, dev)
        }

        fn contains_tensor(&self, _name: &str) -> bool {
            true
        }
    }

    fn tiny_qwen3_omni_config() -> Qwen3OmniConfig {
        let thinker_vocab = (ASSISTANT_TOKEN_ID as usize) + 32;
        let talker_vocab = 2320usize; // > speaker_id("aiden")=2303 and > 1024 suppress range
        Qwen3OmniConfig {
            thinker_config: ThinkerConfig {
                text_config: OmniTextConfig {
                    vocab_size: thinker_vocab,
                    hidden_size: 16,
                    intermediate_size: 32,
                    num_hidden_layers: 2,
                    num_attention_heads: 2,
                    num_key_value_heads: 1,
                    head_dim: 8,
                    hidden_act: Activation::Silu,
                    max_position_embeddings: 256,
                    rms_norm_eps: 1e-6,
                    rope_theta: 10_000.0,
                    moe_intermediate_size: 16,
                    shared_expert_intermediate_size: 0,
                    num_experts: 2,
                    num_experts_per_tok: 1,
                    norm_topk_prob: true,
                    mlp_only_layers: vec![],
                    decoder_sparse_step: 1,
                    use_qk_norm: true,
                    tie_word_embeddings: false,
                    rope_scaling: Some(RopeScaling {
                        mrope_section: vec![2, 1, 1],
                        interleaved: true,
                        kind: None,
                    }),
                    quantization_config: None,
                },
                vision_config: VisionConfig {
                    depth: 1,
                    hidden_size: 16,
                    out_hidden_size: 16,
                    hidden_act: Activation::GeluPytorchTanh,
                    intermediate_size: 32,
                    num_heads: 2,
                    in_chans: 3,
                    patch_size: 4,
                    spatial_merge_size: 2,
                    temporal_patch_size: 2,
                    num_position_embeddings: 16,
                    deepstack_visual_indexes: vec![],
                },
                audio_config: OmniAudioConfig {
                    d_model: 16,
                    encoder_layers: 1,
                    encoder_attention_heads: 2,
                    encoder_ffn_dim: 32,
                    num_mel_bins: 32,
                    output_dim: 16,
                    max_source_positions: 256,
                    n_window: 50,
                    n_window_infer: 800,
                    conv_chunksize: 500,
                    downsample_hidden_size: 4,
                    activation_function: Activation::Gelu,
                    scale_embedding: false,
                },
                image_token_id: 20,
                video_token_id: 21,
                audio_token_id: 22,
                audio_start_token_id: 23,
                audio_end_token_id: 24,
                vision_start_token_id: 25,
                vision_end_token_id: 26,
                user_token_id: 12,
                position_id_per_seconds: 13,
                seconds_per_chunk: 2,
            },
            talker_config: TalkerConfig {
                text_config: TalkerTextConfig {
                    vocab_size: talker_vocab,
                    hidden_size: 16,
                    intermediate_size: 32,
                    num_hidden_layers: 1,
                    num_attention_heads: 2,
                    num_key_value_heads: 1,
                    head_dim: 8,
                    hidden_act: Activation::Silu,
                    max_position_embeddings: 256,
                    rms_norm_eps: 1e-6,
                    rope_theta: 10_000.0,
                    moe_intermediate_size: 16,
                    shared_expert_intermediate_size: 16,
                    num_experts: 2,
                    num_experts_per_tok: 1,
                    norm_topk_prob: true,
                    mlp_only_layers: vec![],
                    decoder_sparse_step: 1,
                    rope_scaling: None,
                },
                code_predictor_config: CodePredictorConfig {
                    hidden_size: 16,
                    intermediate_size: 32,
                    num_hidden_layers: 1,
                    num_attention_heads: 2,
                    num_key_value_heads: 1,
                    head_dim: 8,
                    num_code_groups: 4,
                    vocab_size: 32,
                    rms_norm_eps: 1e-6,
                    rope_theta: 10_000.0,
                    max_position_embeddings: 64,
                },
                num_code_groups: 4,
                thinker_hidden_size: 16,
                accept_hidden_layer: 1,
                codec_bos_id: 2310,
                codec_eos_token_id: 2319,
                codec_pad_id: 2311,
                codec_nothink_id: 2312,
                codec_think_bos_id: 2313,
                codec_think_eos_id: 2314,
                position_id_per_seconds: 13,
            },
            code2wav_config: Code2WavConfig {
                hidden_size: 16,
                intermediate_size: 32,
                num_hidden_layers: 1,
                num_attention_heads: 2,
                num_key_value_heads: 1,
                codebook_size: 1300,
                codebook_dim: 16,
                decoder_dim: 16,
                num_quantizers: 4,
                num_semantic_quantizers: 1,
                semantic_codebook_size: 1300,
                vector_quantization_hidden_dimension: 16,
                upsample_rates: vec![2, 2],
                upsampling_ratios: vec![2],
                layer_scale_initial_scale: 0.01,
                sliding_window: Some(16),
                rms_norm_eps: 1e-5,
                rope_theta: 10_000.0,
                max_position_embeddings: 256,
                hidden_act: Activation::Gelu,
            },
            enable_audio_output: true,
            im_start_token_id: 10,
            im_end_token_id: 11,
            system_token_id: 13,
            user_token_id: 12,
            tts_bos_token_id: 14,
            tts_eos_token_id: 15,
            tts_pad_token_id: 16,
            quantization_config: None,
        }
    }

    fn build_synthetic_omni_model() -> Arc<Qwen3OmniModel> {
        let cfg = tiny_qwen3_omni_config();
        let mut overrides = HashMap::new();
        // Positive codec & text-projection bias keeps talker hidden strictly positive after RmsNorm,
        // so steering `codec_head` toward code 5 and away from EOS (2319) is deterministic.
        overrides.insert(
            "talker.model.codec_embedding.weight".to_string(),
            Tensor::ones(
                (cfg.talker_config.text_config.vocab_size, 16),
                DType::F32,
                &Device::Cpu,
            )
            .unwrap(),
        );
        overrides.insert(
            "talker.text_projection.linear_fc2.bias".to_string(),
            Tensor::ones(16, DType::F32, &Device::Cpu).unwrap(),
        );
        let mut codec_w = vec![0.0f32; cfg.talker_config.text_config.vocab_size * 16];
        for c in 0..16 {
            codec_w[5 * 16 + c] = 5.0;
            codec_w[(cfg.talker_config.codec_eos_token_id as usize) * 16 + c] = -5.0;
        }
        overrides.insert(
            "talker.codec_head.weight".to_string(),
            Tensor::from_vec(
                codec_w,
                (cfg.talker_config.text_config.vocab_size, 16),
                &Device::Cpu,
            )
            .unwrap(),
        );
        let backend = SyntheticOmniBackend::new(overrides);
        let vb: ShardedVarBuilder =
            ShardedSafeTensors::wrap(Box::new(backend), DType::F32, Device::Cpu);
        let comm = Arc::new(Comm::from_device(Id::new(), &Device::Cpu, 0, 1).unwrap());
        Arc::new(
            Qwen3OmniModel::new(&cfg, vb, &Device::Cpu, &comm, AttentionImplementation::Eager)
                .unwrap(),
        )
    }

    fn sine_16k(freq_hz: f32, samples: usize, amp: f32) -> Vec<f32> {
        (0..samples)
            .map(|i| {
                let t = i as f32 / QWEN3_OMNI_INPUT_SAMPLE_RATE_HZ as f32;
                (2.0 * std::f32::consts::PI * freq_hz * t).sin() * amp
            })
            .collect()
    }

    #[test]
    fn qwen3_omni_duplex_buffering_streaming_pcm_and_barge_in() {
        let model = build_synthetic_omni_model();
        let dcfg = Qwen3OmniDuplexConfig {
            chunk_duration_ms: 250, // 4,000 samples @ 16 kHz -> 25 mel frames -> 4 audio tokens
            max_text_tokens_per_chunk: 2,
            max_codec_frames_per_chunk: 3,
            auto_barge_in: true,
            barge_in_rms_threshold: 0.05,
            ..Default::default()
        };
        let mut session = Qwen3OmniDuplexSession::new(model, dcfg).unwrap();
        assert_eq!(session.samples_per_chunk(), 4_000);
        assert_eq!(session.state(), Qwen3OmniDuplexState::Listening);

        // 1. Chunk buffering across partial pushes.
        let speech = sine_16k(440.0, 4_000, 0.25);
        assert!(session.push_pcm_f32(&speech[..1_500]).unwrap().is_empty());
        assert_eq!(session.buffered_input_samples(), 1_500);
        let outs = session.push_pcm_f32(&speech[1_500..]).unwrap();
        assert_eq!(outs.len(), 1);
        assert_eq!(session.buffered_input_samples(), 0);

        // 2. AudioTower -> Thinker -> Talker -> Code2Wav produced 24 kHz PCM16 frames.
        let out = &outs[0];
        assert_eq!(out.chunk_index, 0);
        assert!(!out.barge_in_triggered);
        assert!(out.audio_feature_tokens >= 1);
        assert_eq!(out.text_token_ids.len(), 2);
        assert_eq!(out.codec_frames, 3);
        // CausalTransConv1d trims `kernel - stride` from both ends on each decoder block:
        // upsample([2]) -> 3*2 = 6; block0(rate=2) -> (6-1)*2 = 10; block1(rate=2) -> (10-1)*2 = 18.
        assert_eq!(out.pcm_24k_i16.len(), 18);
        assert_eq!(session.state(), Qwen3OmniDuplexState::Speaking);
        assert_eq!(session.pending_pcm_samples(), out.pcm_24k_i16.len());

        // 3. Streaming PCM framing via `pop_pcm_frame`.
        let frame1 = session.pop_pcm_frame(10);
        assert_eq!(frame1.len(), 10);
        assert_eq!(session.pending_pcm_samples(), out.pcm_24k_i16.len() - 10);

        // 4. Auto barge-in on loud interrupting audio clears pending outbound PCM immediately.
        let loud_interrupt = sine_16k(880.0, 4_000, 0.5);
        let barge_out = session.step_audio_chunk(&loud_interrupt).unwrap();
        assert!(barge_out.barge_in_triggered);
        assert!(barge_out.pcm_24k_i16.is_empty());
        assert_eq!(session.pending_pcm_samples(), 0);
        assert_eq!(session.state(), Qwen3OmniDuplexState::Listening);
        assert_eq!(session.barge_in_count(), 1);

        // 5. Explicit barge-in + full session reset.
        session.barge_in();
        assert_eq!(session.barge_in_count(), 2);
        assert!(session.is_cancelled());

        session.reset();
        assert_eq!(session.chunk_index(), 0);
        assert_eq!(session.barge_in_count(), 0);
        assert!(!session.is_cancelled());
        assert_eq!(session.buffered_input_samples(), 0);
        assert_eq!(session.pending_pcm_samples(), 0);
        assert_eq!(session.state(), Qwen3OmniDuplexState::Listening);
    }
}
