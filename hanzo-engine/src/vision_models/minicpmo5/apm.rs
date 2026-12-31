#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! Audio Processing Module (APM) for `openbmb/MiniCPM-o-5_5`:
//! - Pure-Rust 80-bin Whisper log-mel spectrogram (`n_fft = 400`, `hop = 160`, `16 kHz`).
//! - 1.0 s (`16,000`-sample) streaming [`AudioUnitChunker`].
//! - [`MiniCpmWhisperEncoder`]: `Conv1d(80 -> d_model, s=1)` + `Conv1d(d_model -> d_model, s=2)`
//!   + learned positional embeddings + `24L` pre-norm Whisper encoder blocks + final `LayerNorm`
//!   + temporal average pooling (`audio_pool_step = 5`).
//! - [`AudioProjector`]: 2-layer GELU MLP projecting `d_model` (`1024`) -> Qwen3.5-MoE `hidden_size` (`2048`).

use hanzo_ml::{DType, Device, Module, Result, Tensor};
use hanzo_nn::{Conv1d, Conv1dConfig, Embedding, LayerNorm, Linear};
use hanzo_quant::ShardedVarBuilder;

use crate::attention::{AttentionMask, Sdpa, SdpaParams};
use crate::layers::{conv1d, embedding, layer_norm, linear, linear_b, Activation};
use crate::speech_models::utils::log_mel_tensor;

use super::config::MiniCpmAudioConfig;

pub const WHISPER_SAMPLE_RATE_HZ: u32 = 16_000;
pub const WHISPER_N_FFT: usize = 400;
pub const WHISPER_HOP_LENGTH: usize = 160;
const WHISPER_LN_EPS: f64 = 1e-5;

/// Convert signed 16-bit PCM samples to normalized `[-1.0, 1.0]` `f32`.
pub fn pcm16_to_f32(pcm: &[i16]) -> Vec<f32> {
    pcm.iter().map(|&s| s as f32 / 32768.0).collect()
}

/// Pure-Rust 80-bin Whisper log-mel spectrogram (`[1, num_mel_bins, T]`).
///
/// Uses the crate's centered Hann STFT + Slaney mel filterbank + dynamic-range clamp
/// (`max - 8`, mapped to `(x + 4) / 4`), identical to `WhisperFeatureExtractor`.
/// For a 1.0 s (`16,000` samples @ 16 kHz) unit this yields `[1, 80, 100]`.
pub fn whisper_log_mel(
    pcm_16k: &[f32],
    num_mel_bins: usize,
    sample_rate_hz: u32,
    device: &Device,
) -> Result<Tensor> {
    log_mel_tensor(
        pcm_16k,
        WHISPER_N_FFT,
        WHISPER_HOP_LENGTH,
        num_mel_bins,
        sample_rate_hz,
        device,
    )?
    .unsqueeze(0)
}

/// Streaming ring/chunk accumulator that slices arbitrary 16 kHz audio feeds into exact TDM units
/// (default `1.0 s = 16,000` samples per unit).
#[derive(Debug, Clone)]
pub struct AudioUnitChunker {
    unit_samples: usize,
    buffer: Vec<f32>,
}

impl AudioUnitChunker {
    pub fn new(unit_samples: usize) -> Self {
        Self {
            unit_samples: unit_samples.max(1),
            buffer: Vec::with_capacity(unit_samples.max(1) * 2),
        }
    }

    pub fn for_duration(duration_secs: f64, sample_rate_hz: u32) -> Self {
        let samples = (duration_secs * sample_rate_hz as f64).round().max(1.0) as usize;
        Self::new(samples)
    }

    pub fn unit_samples(&self) -> usize {
        self.unit_samples
    }

    pub fn buffered_samples(&self) -> usize {
        self.buffer.len()
    }

    /// Push `f32` mono 16 kHz samples and return all newly completed `unit_samples` slices.
    pub fn push_f32(&mut self, samples: &[f32]) -> Vec<Vec<f32>> {
        self.buffer.extend_from_slice(samples);
        let mut units = Vec::new();
        while self.buffer.len() >= self.unit_samples {
            let unit: Vec<f32> = self.buffer.drain(..self.unit_samples).collect();
            units.push(unit);
        }
        units
    }

    /// Push signed 16-bit PCM mono 16 kHz samples and return all newly completed units.
    pub fn push_pcm16(&mut self, pcm: &[i16]) -> Vec<Vec<f32>> {
        let f32_samples = pcm16_to_f32(pcm);
        self.push_f32(&f32_samples)
    }

    /// Flush any remaining partial samples as a right-zero-padded final unit.
    pub fn flush_padded(&mut self) -> Option<Vec<f32>> {
        if self.buffer.is_empty() {
            return None;
        }
        let mut unit = std::mem::take(&mut self.buffer);
        unit.resize(self.unit_samples, 0.0);
        Some(unit)
    }

    pub fn reset(&mut self) {
        self.buffer.clear();
    }
}

struct WhisperAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    num_heads: usize,
    head_dim: usize,
    sdpa_params: SdpaParams,
}

impl WhisperAttention {
    fn new(cfg: &MiniCpmAudioConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let d = cfg.d_model;
        let head_dim = cfg.head_dim();
        let q_proj = linear(d, d, vb.pp("q_proj"))?;
        // Standard HF Whisper omits `k_proj.bias`; probe so both biased and bias-free checkpoints load.
        let k_has_bias = vb.pp("k_proj").contains_tensor("bias");
        let k_proj = linear_b(d, d, k_has_bias, vb.pp("k_proj"))?;
        let v_proj = linear(d, d, vb.pp("v_proj"))?;
        let out_proj = linear(d, d, vb.pp("out_proj"))?;
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            out_proj,
            num_heads: cfg.encoder_attention_heads,
            head_dim,
            sdpa_params: SdpaParams {
                n_kv_groups: 1,
                softcap: None,
                softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                sliding_window: None,
                sinks: None,
            },
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, t, _) = xs.dims3()?;
        let q = self
            .q_proj
            .forward(xs)?
            .reshape((b, t, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_proj
            .forward(xs)?
            .reshape((b, t, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(xs)?
            .reshape((b, t, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let attn = Sdpa.run_attention(&q, &k, &v, &AttentionMask::None, None, &self.sdpa_params)?;
        let attn = attn.transpose(1, 2)?.reshape((b, t, ()))?;
        self.out_proj.forward(&attn)
    }
}

struct WhisperEncoderLayer {
    self_attn: WhisperAttention,
    self_attn_layer_norm: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    final_layer_norm: LayerNorm,
    act: Activation,
}

impl WhisperEncoderLayer {
    fn new(cfg: &MiniCpmAudioConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let d = cfg.d_model;
        let self_attn = WhisperAttention::new(cfg, vb.pp("self_attn"))?;
        let self_attn_layer_norm =
            layer_norm(d, WHISPER_LN_EPS, vb.pp("self_attn_layer_norm"))?;
        let fc1 = linear(d, cfg.encoder_ffn_dim, vb.pp("fc1"))?;
        let fc2 = linear(cfg.encoder_ffn_dim, d, vb.pp("fc2"))?;
        let final_layer_norm = layer_norm(d, WHISPER_LN_EPS, vb.pp("final_layer_norm"))?;
        Ok(Self {
            self_attn,
            self_attn_layer_norm,
            fc1,
            fc2,
            final_layer_norm,
            act: cfg.activation_function,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let residual = xs;
        let h = self.self_attn_layer_norm.forward(xs)?;
        let h = self.self_attn.forward(&h)?;
        let xs = (residual + h)?;
        let residual = &xs;
        let h = self.final_layer_norm.forward(&xs)?;
        let h = self.fc1.forward(&h)?.apply(&self.act)?;
        let h = self.fc2.forward(&h)?;
        residual + h
    }
}

/// `MiniCPMWhisperEncoder`: `Conv1d x2` stem (2x stride) + positional embeddings +
/// `encoder_layers` (`24L`) Whisper transformer blocks + `layer_norm` + temporal average pooling
/// (`audio_pool_step = 5`).
pub struct MiniCpmWhisperEncoder {
    conv1: Conv1d,
    conv2: Conv1d,
    embed_positions: Embedding,
    layers: Vec<WhisperEncoderLayer>,
    layer_norm: LayerNorm,
    audio_pool_step: usize,
    max_source_positions: usize,
    dtype: DType,
}

impl MiniCpmWhisperEncoder {
    pub fn new(
        cfg: &MiniCpmAudioConfig,
        audio_pool_step: usize,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let dtype = vb.dtype();
        let conv1 = conv1d(
            cfg.num_mel_bins,
            cfg.d_model,
            3,
            Conv1dConfig {
                padding: 1,
                stride: 1,
                ..Default::default()
            },
            vb.pp("conv1"),
        )?;
        let conv2 = conv1d(
            cfg.d_model,
            cfg.d_model,
            3,
            Conv1dConfig {
                padding: 1,
                stride: 2,
                ..Default::default()
            },
            vb.pp("conv2"),
        )?;
        let embed_positions = embedding(
            cfg.max_source_positions,
            cfg.d_model,
            vb.pp("embed_positions"),
            &None,
        )?;
        let vb_layers = vb.pp("layers");
        let n_layers = cfg.num_layers();
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            layers.push(WhisperEncoderLayer::new(cfg, vb_layers.pp(i))?);
        }
        let layer_norm = layer_norm(cfg.d_model, WHISPER_LN_EPS, vb.pp("layer_norm"))?;

        Ok(Self {
            conv1,
            conv2,
            embed_positions,
            layers,
            layer_norm,
            audio_pool_step: audio_pool_step.max(1),
            max_source_positions: cfg.max_source_positions,
            dtype,
        })
    }

    pub fn audio_pool_step(&self) -> usize {
        self.audio_pool_step
    }

    /// Forward `[B, num_mel_bins, T_mel]` -> `[B, T_pooled, d_model]`.
    ///
    /// For a 1.0 s unit (`T_mel = 100`), `conv2` (stride 2) yields `50` frames, and
    /// `audio_pool_step = 5` average-pools them into `10` audio tokens.
    pub fn forward(&self, mel: &Tensor) -> Result<Tensor> {
        let mel = mel.to_dtype(self.dtype)?;
        let xs = self.conv1.forward(&mel)?.gelu()?;
        let xs = self.conv2.forward(&xs)?.gelu()?;
        // [B, d_model, T_conv] -> [B, T_conv, d_model]
        let mut xs = xs.transpose(1, 2)?.contiguous()?;
        let (b, t_conv, d_model) = xs.dims3()?;
        if t_conv > self.max_source_positions {
            hanzo_ml::bail!(
                "MiniCpmWhisperEncoder sequence length {t_conv} exceeds max_source_positions {}",
                self.max_source_positions
            );
        }
        let pos_ids = Tensor::arange(0u32, t_conv as u32, xs.device())?;
        let pos = self.embed_positions.forward(&pos_ids)?.unsqueeze(0)?;
        xs = xs.broadcast_add(&pos)?;

        for layer in &self.layers {
            xs = layer.forward(&xs)?;
        }
        xs = self.layer_norm.forward(&xs)?;

        // Temporal average pooling by `audio_pool_step` (default 5).
        let step = self.audio_pool_step;
        if step <= 1 {
            return Ok(xs);
        }
        let rem = t_conv % step;
        let padded = if rem != 0 {
            xs.pad_with_zeros(1, 0, step - rem)?
        } else {
            xs
        };
        let n_pooled = padded.dim(1)? / step;
        // Reshape [B, n_pooled, step, d_model] -> mean over dim 2 -> [B, n_pooled, d_model].
        padded
            .reshape((b, n_pooled, step, d_model))?
            .mean(2)?
            .contiguous()
    }
}

/// 2-layer GELU MLP projecting Whisper `d_model` (`1024`) -> Qwen3.5-MoE `hidden_size` (`2048`).
pub struct AudioProjector {
    linear1: Linear,
    linear2: Linear,
}

impl AudioProjector {
    pub fn new(in_dim: usize, out_dim: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let linear1 = linear(in_dim, out_dim, vb.pp("linear1"))?;
        let linear2 = linear(out_dim, out_dim, vb.pp("linear2"))?;
        Ok(Self { linear1, linear2 })
    }

    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let h = self.linear1.forward(xs)?.gelu()?;
        self.linear2.forward(&h)
    }
}

/// End-to-end streaming audio frontend: 1.0 s chunking -> 80-bin Whisper log-mel ->
/// `MiniCpmWhisperEncoder` (with `audio_pool_step = 5`) -> `AudioProjector` into LLM hidden space.
pub struct MiniCpmAudioFrontend {
    chunker: AudioUnitChunker,
    encoder: MiniCpmWhisperEncoder,
    projector: AudioProjector,
    sample_rate_hz: u32,
    num_mel_bins: usize,
    device: Device,
}

impl MiniCpmAudioFrontend {
    pub fn new(
        audio_cfg: &MiniCpmAudioConfig,
        audio_pool_step: usize,
        audio_chunk_length: f64,
        llm_hidden_size: usize,
        vb_apm: ShardedVarBuilder,
        vb_proj: ShardedVarBuilder,
        device: Device,
    ) -> Result<Self> {
        let encoder = MiniCpmWhisperEncoder::new(audio_cfg, audio_pool_step, vb_apm)?;
        let projector = AudioProjector::new(audio_cfg.d_model, llm_hidden_size, vb_proj)?;
        let chunker = AudioUnitChunker::for_duration(audio_chunk_length, WHISPER_SAMPLE_RATE_HZ);
        Ok(Self {
            chunker,
            encoder,
            projector,
            sample_rate_hz: WHISPER_SAMPLE_RATE_HZ,
            num_mel_bins: audio_cfg.num_mel_bins,
            device,
        })
    }

    pub fn chunker(&self) -> &AudioUnitChunker {
        &self.chunker
    }

    pub fn chunker_mut(&mut self) -> &mut AudioUnitChunker {
        &mut self.chunker
    }

    /// Encode a precomputed log-mel tensor `[B, num_mel_bins, T_mel]` -> `[B, T_pooled, llm_hidden]`.
    pub fn encode_mel(&self, mel: &Tensor) -> Result<Tensor> {
        let pooled = self.encoder.forward(mel)?;
        self.projector.forward(&pooled)
    }

    /// Encode a single 16 kHz mono audio unit (`f32`) -> `[1, T_pooled, llm_hidden]`.
    pub fn encode_pcm_unit(&self, pcm_16k: &[f32]) -> Result<Tensor> {
        let mel = whisper_log_mel(pcm_16k, self.num_mel_bins, self.sample_rate_hz, &self.device)?;
        self.encode_mel(&mel)
    }

    /// Stream arbitrary `f32` 16 kHz audio; encodes every completed 1.0 s unit.
    pub fn push_pcm_f32(&mut self, samples: &[f32]) -> Result<Vec<Tensor>> {
        let units = self.chunker.push_f32(samples);
        units.iter().map(|u| self.encode_pcm_unit(u)).collect()
    }

    /// Stream arbitrary `i16` 16 kHz PCM; encodes every completed 1.0 s unit.
    pub fn push_pcm_i16(&mut self, pcm: &[i16]) -> Result<Vec<Tensor>> {
        let units = self.chunker.push_pcm16(pcm);
        units.iter().map(|u| self.encode_pcm_unit(u)).collect()
    }

    /// Flush any buffered tail samples (right-zero-padded to a full unit) and encode.
    pub fn flush(&mut self) -> Result<Option<Tensor>> {
        match self.chunker.flush_padded() {
            Some(unit) => Ok(Some(self.encode_pcm_unit(&unit)?)),
            None => Ok(None),
        }
    }

    pub fn reset(&mut self) {
        self.chunker.reset();
    }
}
