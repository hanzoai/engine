#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! Pure-Rust ECAPA-TDNN speaker encoder + 24 kHz Slaney log-mel frontend matching
//! `Qwen3TTSSpeakerEncoder` (`Qwen/Qwen3-TTS-12Hz-0.6B-Base` / `1.7B-Base`).

use std::time::Instant;

use base64::{engine::general_purpose, Engine as _};
use hanzo_audio::AudioInput;
use hanzo_ml::{DType, Device, Result, Tensor};
use hanzo_nn::{Conv1d, Conv1dConfig, Module};
use hanzo_quant::ShardedVarBuilder;
use rustfft::{num_complex::Complex32, FftPlanner};

use crate::speech_models::utils::{mel_filterbank, resample};

use super::config::SpeakerEncoderConfig;

const SPK_N_FFT: usize = 1024;
const SPK_HOP_SIZE: usize = 256;
const SPK_WIN_SIZE: usize = 1024;
const SPK_MEL_CLIP: f32 = 1e-5;
const SPK_STFT_EPS: f32 = 1e-9;
const ASP_EPS: f32 = 1e-12;

fn reflect_index(mut idx: isize, len: usize) -> u32 {
    if len <= 1 {
        return 0;
    }
    let period = (len - 1) as isize;
    while idx < 0 || idx > period {
        if idx < 0 {
            idx = -idx;
        }
        if idx > period {
            idx = 2 * period - idx;
        }
    }
    idx as u32
}

fn reflect_pad_1d(xs: &Tensor, pad_left: usize, pad_right: usize) -> Result<Tensor> {
    if pad_left == 0 && pad_right == 0 {
        return Ok(xs.clone());
    }
    let len = xs.dim(2)?;
    if len == 0 {
        hanzo_ml::bail!("reflect_pad_1d received empty time dimension");
    }
    let total = pad_left + len + pad_right;
    let mut indices = Vec::with_capacity(total);
    for i in 0..total {
        let pos = i as isize - pad_left as isize;
        indices.push(reflect_index(pos, len));
    }
    let idx = Tensor::from_vec(indices, total, xs.device())?;
    xs.index_select(&idx, 2)
}

/// 1D convolution with PyTorch `padding="same", padding_mode="reflect"` semantics,
/// executed in F32 for numerical parity across CPU and Metal.
struct ReflectConv1d {
    conv: Conv1d,
    pad_left: usize,
    pad_right: usize,
}

impl ReflectConv1d {
    fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        dilation: usize,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let weight = vb
            .get((out_channels, in_channels, kernel_size), "weight")?
            .to_dtype(DType::F32)?;
        let bias = vb.get(out_channels, "bias")?.to_dtype(DType::F32)?;
        let cfg = Conv1dConfig {
            padding: 0,
            stride: 1,
            dilation,
            groups: 1,
            cudnn_fwd_algo: None,
        };
        let pad_total = dilation * (kernel_size.saturating_sub(1));
        let pad_left = pad_total / 2;
        let pad_right = pad_total - pad_left;
        Ok(Self {
            conv: Conv1d::new(weight, Some(bias), cfg),
            pad_left,
            pad_right,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let padded = reflect_pad_1d(xs, self.pad_left, self.pad_right)?;
        self.conv.forward(&padded)
    }
}

struct TimeDelayNetBlock {
    conv: ReflectConv1d,
}

impl TimeDelayNetBlock {
    fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        dilation: usize,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        Ok(Self {
            conv: ReflectConv1d::new(
                in_channels,
                out_channels,
                kernel_size,
                dilation,
                vb.pp("conv"),
            )?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.conv.forward(xs)?.relu()
    }
}

struct Res2NetBlock {
    blocks: Vec<TimeDelayNetBlock>,
    scale: usize,
}

impl Res2NetBlock {
    fn new(
        in_channels: usize,
        out_channels: usize,
        scale: usize,
        kernel_size: usize,
        dilation: usize,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        if scale < 2 || !in_channels.is_multiple_of(scale) || !out_channels.is_multiple_of(scale) {
            hanzo_ml::bail!(
                "invalid Res2Net dimensions: in={in_channels}, out={out_channels}, scale={scale}"
            );
        }
        let in_ch = in_channels / scale;
        let hidden_ch = out_channels / scale;
        let mut blocks = Vec::with_capacity(scale - 1);
        let bvb = vb.pp("blocks");
        for i in 0..(scale - 1) {
            blocks.push(TimeDelayNetBlock::new(
                in_ch,
                hidden_ch,
                kernel_size,
                dilation,
                bvb.pp(i),
            )?);
        }
        Ok(Self { blocks, scale })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let channels = xs.dim(1)?;
        let chunk_ch = channels / self.scale;
        let mut outputs: Vec<Tensor> = Vec::with_capacity(self.scale);
        for i in 0..self.scale {
            let part = xs.narrow(1, i * chunk_ch, chunk_ch)?.contiguous()?;
            let out = if i == 0 {
                part
            } else if i == 1 {
                self.blocks[0].forward(&part)?
            } else {
                let prev = outputs.last().expect("previous Res2Net branch exists");
                self.blocks[i - 1].forward(&(part + prev)?)?
            };
            outputs.push(out);
        }
        let refs: Vec<&Tensor> = outputs.iter().collect();
        Tensor::cat(&refs, 1)
    }
}

struct SqueezeExcitationBlock {
    conv1: ReflectConv1d,
    conv2: ReflectConv1d,
}

impl SqueezeExcitationBlock {
    fn new(
        in_channels: usize,
        se_channels: usize,
        out_channels: usize,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let conv1 = ReflectConv1d::new(in_channels, se_channels, 1, 1, vb.pp("conv1"))?;
        let conv2 = ReflectConv1d::new(se_channels, out_channels, 1, 1, vb.pp("conv2"))?;
        Ok(Self { conv1, conv2 })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let mean = xs.mean_keepdim(2)?;
        let h = self.conv1.forward(&mean)?.relu()?;
        let gate = hanzo_nn::ops::sigmoid(&self.conv2.forward(&h)?)?;
        xs.broadcast_mul(&gate)
    }
}

struct SqueezeExcitationRes2NetBlock {
    tdnn1: TimeDelayNetBlock,
    res2net_block: Res2NetBlock,
    tdnn2: TimeDelayNetBlock,
    se_block: SqueezeExcitationBlock,
}

impl SqueezeExcitationRes2NetBlock {
    fn new(
        in_channels: usize,
        out_channels: usize,
        res2net_scale: usize,
        se_channels: usize,
        kernel_size: usize,
        dilation: usize,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let tdnn1 = TimeDelayNetBlock::new(in_channels, out_channels, 1, 1, vb.pp("tdnn1"))?;
        let res2net_block = Res2NetBlock::new(
            out_channels,
            out_channels,
            res2net_scale,
            kernel_size,
            dilation,
            vb.pp("res2net_block"),
        )?;
        let tdnn2 = TimeDelayNetBlock::new(out_channels, out_channels, 1, 1, vb.pp("tdnn2"))?;
        let se_block =
            SqueezeExcitationBlock::new(out_channels, se_channels, out_channels, vb.pp("se_block"))?;
        Ok(Self {
            tdnn1,
            res2net_block,
            tdnn2,
            se_block,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let h = self.tdnn1.forward(xs)?;
        let h = self.res2net_block.forward(&h)?;
        let h = self.tdnn2.forward(&h)?;
        let h = self.se_block.forward(&h)?;
        h + xs
    }
}

struct AttentiveStatisticsPooling {
    tdnn: TimeDelayNetBlock,
    conv: ReflectConv1d,
}

impl AttentiveStatisticsPooling {
    fn new(channels: usize, attention_channels: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let tdnn = TimeDelayNetBlock::new(channels * 3, attention_channels, 1, 1, vb.pp("tdnn"))?;
        let conv = ReflectConv1d::new(attention_channels, channels, 1, 1, vb.pp("conv"))?;
        Ok(Self { tdnn, conv })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, c, t) = xs.dims3()?;
        let mean = xs.mean_keepdim(2)?;
        let std = xs
            .broadcast_sub(&mean)?
            .sqr()?
            .mean_keepdim(2)?
            .clamp(ASP_EPS, f32::MAX)?
            .sqrt()?;
        let mean_exp = mean.broadcast_as((b, c, t))?.contiguous()?;
        let std_exp = std.broadcast_as((b, c, t))?.contiguous()?;
        let ctx = Tensor::cat(&[xs, &mean_exp, &std_exp], 1)?;

        let attn = self.conv.forward(&self.tdnn.forward(&ctx)?.tanh()?)?;
        let attn = hanzo_nn::ops::softmax(&attn, 2)?;

        let w_mean = (xs * &attn)?.sum_keepdim(2)?;
        let w_std = (xs.broadcast_sub(&w_mean)?.sqr()? * &attn)?
            .sum_keepdim(2)?
            .clamp(ASP_EPS, f32::MAX)?
            .sqrt()?;
        Tensor::cat(&[&w_mean, &w_std], 1)
    }
}

/// Pure-Rust ECAPA-TDNN speaker encoder matching `Qwen3TTSSpeakerEncoder`.
pub struct SpeakerEncoder {
    init_tdnn: TimeDelayNetBlock,
    se_blocks: Vec<SqueezeExcitationRes2NetBlock>,
    mfa: TimeDelayNetBlock,
    asp: AttentiveStatisticsPooling,
    fc: ReflectConv1d,
    cfg: SpeakerEncoderConfig,
    device: Device,
}

impl SpeakerEncoder {
    pub fn new(cfg: &SpeakerEncoderConfig, vb: ShardedVarBuilder) -> Result<Self> {
        if cfg.enc_channels.len() < 2
            || cfg.enc_channels.len() != cfg.enc_kernel_sizes.len()
            || cfg.enc_channels.len() != cfg.enc_dilations.len()
        {
            hanzo_ml::bail!(
                "invalid SpeakerEncoderConfig: enc_channels, enc_kernel_sizes, enc_dilations must match and have len >= 2"
            );
        }
        let bvb = vb.pp("blocks");
        let init_tdnn = TimeDelayNetBlock::new(
            cfg.mel_dim,
            cfg.enc_channels[0],
            cfg.enc_kernel_sizes[0],
            cfg.enc_dilations[0],
            bvb.pp(0),
        )?;

        let num_se = cfg.enc_channels.len() - 2;
        let mut se_blocks = Vec::with_capacity(num_se);
        for i in 1..(cfg.enc_channels.len() - 1) {
            se_blocks.push(SqueezeExcitationRes2NetBlock::new(
                cfg.enc_channels[i - 1],
                cfg.enc_channels[i],
                cfg.enc_res2net_scale,
                cfg.enc_se_channels,
                cfg.enc_kernel_sizes[i],
                cfg.enc_dilations[i],
                bvb.pp(i),
            )?);
        }

        let last_ch = *cfg.enc_channels.last().expect("checked len >= 2");
        let last_k = *cfg.enc_kernel_sizes.last().expect("checked len >= 2");
        let last_d = *cfg.enc_dilations.last().expect("checked len >= 2");
        let mfa = TimeDelayNetBlock::new(last_ch, last_ch, last_k, last_d, vb.pp("mfa"))?;
        let asp = AttentiveStatisticsPooling::new(last_ch, cfg.enc_attention_channels, vb.pp("asp"))?;
        let fc = ReflectConv1d::new(last_ch * 2, cfg.enc_dim, 1, 1, vb.pp("fc"))?;

        Ok(Self {
            init_tdnn,
            se_blocks,
            mfa,
            asp,
            fc,
            cfg: cfg.clone(),
            device: vb.device().clone(),
        })
    }

    pub fn enc_dim(&self) -> usize {
        self.cfg.enc_dim
    }

    pub fn sample_rate(&self) -> usize {
        self.cfg.sample_rate
    }

    /// Forward pass from mel spectrogram `(B, T, mel_dim)` -> speaker embedding `(B, enc_dim)`.
    pub fn forward(&self, mels: &Tensor) -> Result<Tensor> {
        let mut h = mels.to_dtype(DType::F32)?.transpose(1, 2)?.contiguous()?;
        h = self.init_tdnn.forward(&h)?;
        let mut se_outs = Vec::with_capacity(self.se_blocks.len());
        for block in &self.se_blocks {
            h = block.forward(&h)?;
            se_outs.push(h.clone());
        }
        let refs: Vec<&Tensor> = se_outs.iter().collect();
        let agg = Tensor::cat(&refs, 1)?;
        let mfa = self.mfa.forward(&agg)?;
        let pooled = self.asp.forward(&mfa)?;
        self.fc.forward(&pooled)?.squeeze(2)
    }

    /// Extract a `(1, enc_dim)` F32 speaker embedding from mono PCM samples at `sample_rate`.
    pub fn extract_from_pcm(&self, mono_samples: &[f32], sample_rate: u32) -> Result<Tensor> {
        let target_sr = self.cfg.sample_rate as u32;
        let samples = if sample_rate != target_sr {
            resample(mono_samples, sample_rate, target_sr)?
        } else {
            mono_samples.to_vec()
        };
        let mels = speaker_mel_spectrogram(&samples, target_sr, self.cfg.mel_dim, &self.device)?;
        self.forward(&mels)
    }

    /// Decode base64-encoded WAV/audio bytes (optionally prefixed with `data:audio/...;base64,`)
    /// and compute the `(1, enc_dim)` F32 speaker embedding.
    pub fn extract_from_base64_audio(&self, reference_audio: &str) -> Result<Tensor> {
        let t0 = Instant::now();
        let audio = decode_base64_audio(reference_audio)?;
        let mono = audio.to_mono();
        let emb = self.extract_from_pcm(&mono, audio.sample_rate)?;
        tracing::info!(
            sample_rate = audio.sample_rate,
            channels = audio.channels,
            samples = mono.len(),
            enc_dim = self.cfg.enc_dim,
            encode_ms = format!("{:.2}", t0.elapsed().as_secs_f64() * 1000.0),
            "Qwen3-TTS speaker_encoder extracted reference voice embedding"
        );
        Ok(emb)
    }
}

/// Decode base64-encoded audio bytes (raw base64 or `data:<mime>;base64,<payload>`) into [`AudioInput`].
pub fn decode_base64_audio(reference_audio: &str) -> Result<AudioInput> {
    let trimmed = reference_audio.trim();
    if trimmed.is_empty() {
        hanzo_ml::bail!("reference_audio is empty");
    }
    let payload = if let Some(rest) = trimmed.strip_prefix("data:") {
        rest.split_once(',')
            .map(|(_, data)| data)
            .ok_or_else(|| hanzo_ml::Error::msg("invalid data URL in reference_audio"))?
    } else {
        trimmed
    };
    let compact: String = payload.chars().filter(|c| !c.is_whitespace()).collect();
    let bytes = general_purpose::STANDARD
        .decode(&compact)
        .or_else(|_| general_purpose::STANDARD_NO_PAD.decode(&compact))
        .map_err(|e| hanzo_ml::Error::msg(format!("invalid base64 in reference_audio: {e}")))?;
    AudioInput::from_bytes(&bytes)
        .map_err(|e| hanzo_ml::Error::msg(format!("failed to decode reference_audio: {e}")))
}

/// 24 kHz Slaney log-mel spectrogram matching Qwen3-TTS `mel_spectrogram`:
/// reflect-pad `(n_fft - hop_size) / 2 = 384`, periodic Hann window (`1024`),
/// magnitude `sqrt(re^2 + im^2 + 1e-9)`, Slaney mel filterbank (`128` bins, `0..sr/2`),
/// natural log `ln(max(x, 1e-5))`. Returns `(1, T, n_mels)` F32 tensor on `device`.
pub fn speaker_mel_spectrogram(
    samples: &[f32],
    sample_rate: u32,
    n_mels: usize,
    device: &Device,
) -> Result<Tensor> {
    if samples.is_empty() {
        hanzo_ml::bail!("reference audio is empty");
    }
    let pad = (SPK_N_FFT - SPK_HOP_SIZE) / 2;
    let padded_len = pad + samples.len() + pad;
    if padded_len < SPK_N_FFT {
        hanzo_ml::bail!("reference audio too short ({} samples) for 1024-pt STFT", samples.len());
    }
    let mut padded = Vec::with_capacity(padded_len);
    for i in 0..padded_len {
        let pos = i as isize - pad as isize;
        padded.push(samples[reflect_index(pos, samples.len()) as usize]);
    }

    let num_frames = (padded_len - SPK_N_FFT) / SPK_HOP_SIZE + 1;
    let n_freqs = SPK_N_FFT / 2 + 1;
    let window: Vec<f32> = (0..SPK_WIN_SIZE)
        .map(|n| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * n as f32 / SPK_WIN_SIZE as f32).cos()))
        .collect();
    let filters = mel_filterbank(n_mels, n_freqs, sample_rate);

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(SPK_N_FFT);

    let mut data = vec![0f32; num_frames * n_mels];
    let mut buf = vec![Complex32::new(0.0, 0.0); SPK_N_FFT];
    let mut mag = vec![0f32; n_freqs];

    for fi in 0..num_frames {
        let start = fi * SPK_HOP_SIZE;
        for (dst, (&s, &w)) in buf
            .iter_mut()
            .zip(padded[start..start + SPK_N_FFT].iter().zip(&window))
        {
            *dst = Complex32::new(s * w, 0.0);
        }
        fft.process(&mut buf);
        for (m, c) in mag.iter_mut().zip(&buf[..n_freqs]) {
            *m = (c.norm_sqr() + SPK_STFT_EPS).sqrt();
        }
        let row = &mut data[fi * n_mels..(fi + 1) * n_mels];
        for (mi, filt) in filters.iter().enumerate() {
            let mut sum = 0f32;
            for (&m, &w) in mag.iter().zip(filt) {
                sum += m * w;
            }
            row[mi] = sum.max(SPK_MEL_CLIP).ln();
        }
    }

    Tensor::from_vec(data, (1, num_frames, n_mels), device)
}
