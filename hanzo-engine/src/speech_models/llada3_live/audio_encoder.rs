//! Streaming 400 ms mel-spectrogram frontend and `Llada3AudioEncoder`.
//!
//! Directly reuses [`Qwen3AsrAudioEncoder`] (3-layer stride-2 Conv2d 8x stem +
//! bidirectional Transformer + 2-layer GELU adapter into Thinker `hidden_size`)
//! and `speech_models::utils::{log_mel_tensor, resample}`, adding the 8-chunk
//! sliding left-context ring buffer required by LLaDA3.0-Live's 400 ms TDM duplex loop.

use std::collections::VecDeque;
use std::sync::Arc;

use hanzo_ml::{Device, Result, Tensor};
use hanzo_quant::{QuantMethod, ShardedVarBuilder};

use crate::speech_models::{
    qwen3_asr::{AudioEncoderConfig as Qwen3AsrAudioEncoderConfig, Qwen3AsrAudioEncoder},
    utils,
};

use super::config::{Llada3AudioConfig, Llada3DuplexConfig, Llada3FeatureExtractorConfig};

/// Sliding left-context ring buffer for incremental 400 ms audio encoding.
///
/// Retains up to `audio_left_context_chunks` (`8`) prior mel chunks alongside the
/// newly arriving 400 ms chunk so the Conv2d+Transformer encoder sees up to 3.6 s
/// of acoustic context while emitting only the newly arrived chunk's embeddings.
#[derive(Debug, Clone)]
pub struct Llada3AudioStreamState {
    left_context_chunks: usize,
    /// Ring buffer of mel tensors, each of shape `[1, num_mel_bins, T_chunk]`.
    mel_chunks: VecDeque<Tensor>,
    total_chunks_seen: usize,
}

impl Llada3AudioStreamState {
    pub fn new(left_context_chunks: usize) -> Self {
        Self {
            left_context_chunks,
            mel_chunks: VecDeque::with_capacity(left_context_chunks + 1),
            total_chunks_seen: 0,
        }
    }

    pub fn cached_chunks(&self) -> usize {
        self.mel_chunks.len()
    }

    pub fn total_chunks_seen(&self) -> usize {
        self.total_chunks_seen
    }

    pub fn reset(&mut self) {
        self.mel_chunks.clear();
        self.total_chunks_seen = 0;
    }

    fn push_and_build_window(&mut self, cur_mel: Tensor) -> Result<Tensor> {
        let max_window = self.left_context_chunks + 1;
        while self.mel_chunks.len() >= max_window {
            self.mel_chunks.pop_front();
        }
        self.mel_chunks.push_back(cur_mel);
        self.total_chunks_seen += 1;

        if self.mel_chunks.len() == 1 {
            return Ok(self.mel_chunks[0].clone());
        }
        let slices: Vec<&Tensor> = self.mel_chunks.iter().collect();
        Tensor::cat(&slices, 2)
    }
}

/// Streaming LLaDA3.0-Live audio encoder (`32L`, `d_model=1280`, `20` heads, `128`-mel,
/// `downsample_hidden_size=480`, 2-layer adapter projecting to Thinker `hidden_size=1536`).
pub struct Llada3AudioEncoder {
    encoder: Qwen3AsrAudioEncoder,
    fe: Llada3FeatureExtractorConfig,
    chunk_samples: usize,
    left_context_chunks: usize,
    output_dim: usize,
    device: Device,
}

impl Llada3AudioEncoder {
    pub fn new(
        audio_cfg: &Llada3AudioConfig,
        duplex_cfg: &Llada3DuplexConfig,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let fe = duplex_cfg.feature_extractor.clone();
        let qwen_cfg = audio_cfg.to_qwen3_asr_audio_config(&fe);
        let device = vb.device().clone();
        let encoder = Qwen3AsrAudioEncoder::new(&qwen_cfg, vb)?;
        Ok(Self {
            encoder,
            chunk_samples: duplex_cfg.chunk_samples().max(fe.n_fft),
            left_context_chunks: duplex_cfg.audio_left_context_chunks,
            output_dim: audio_cfg.adapter_output_dim,
            fe,
            device,
        })
    }

    pub fn new_stream_state(&self) -> Llada3AudioStreamState {
        Llada3AudioStreamState::new(self.left_context_chunks)
    }

    pub fn sample_rate(&self) -> u32 {
        self.fe.sampling_rate
    }

    pub fn chunk_samples(&self) -> usize {
        self.chunk_samples
    }

    pub fn output_dim(&self) -> usize {
        self.output_dim
    }

    /// Extract a Whisper-compatible log-mel tensor `[1, num_mel_bins, T]` from mono PCM.
    /// Automatically resamples if `sample_rate_hz != self.fe.sampling_rate` and right-pads
    /// very short buffers so a single 400 ms slot always produces valid mel frames.
    pub fn pcm_to_log_mel(&self, pcm: &[f32], sample_rate_hz: u32) -> Result<Tensor> {
        let mut samples = if sample_rate_hz != self.fe.sampling_rate && !pcm.is_empty() {
            utils::resample(pcm, sample_rate_hz, self.fe.sampling_rate)?
        } else {
            pcm.to_vec()
        };
        let min_len = self.fe.n_fft.max(self.fe.hop_length * 2);
        if samples.len() < min_len {
            samples.resize(min_len, 0.0);
        }
        utils::log_mel_tensor(
            &samples,
            self.fe.n_fft,
            self.fe.hop_length,
            self.fe.feature_size,
            self.fe.sampling_rate,
            &self.device,
        )?
        .unsqueeze(0)
    }

    /// Encode a precomputed log-mel tensor `[1, num_mel_bins, T]` -> `[1, T', output_dim]`.
    pub fn encode_mel(&self, mel: &Tensor) -> Result<Tensor> {
        self.encoder.forward(mel)
    }

    /// Encode one streaming 400 ms PCM chunk using up to `audio_left_context_chunks` (`8`)
    /// cached left-context mel chunks, returning ONLY the embeddings corresponding to the
    /// newly arrived chunk `[1, T_new, output_dim]` (for a 400 ms 16 kHz chunk: `T_new = 5`).
    pub fn encode_streaming_chunk(
        &self,
        pcm: &[f32],
        sample_rate_hz: u32,
        state: &mut Llada3AudioStreamState,
    ) -> Result<Tensor> {
        let cur_mel = self.pcm_to_log_mel(pcm, sample_rate_hz)?;
        let cur_mel_frames = cur_mel.dim(2)?;
        let expected_new_tokens = Qwen3AsrAudioEncoderConfig::conv_time_len(cur_mel_frames).max(1);

        let window_mel = state.push_and_build_window(cur_mel)?;
        let encoded_window = self.encoder.forward(&window_mel)?;
        let total_tokens = encoded_window.dim(1)?;
        let take = expected_new_tokens.min(total_tokens);
        encoded_window
            .narrow(1, total_tokens - take, take)?
            .contiguous()
    }

    pub fn isq_layers(&mut self) -> Vec<&mut Arc<dyn QuantMethod>> {
        self.encoder.isq_layers()
    }
}
