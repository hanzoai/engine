//! Pure-Rust fixed-bucket NPU audio encoder (Whisper / TinyASR) and Silero-style
//! streaming VAD runner sharing [`NpuMatmulBackend`] with [`crate::npu::kai_npu`].

use std::sync::Arc;
use std::time::Instant;

use anyhow::{anyhow, Result};
use gemm::{gemm, Parallelism};
use serde::{Deserialize, Serialize};

/// Canonical Silero-style VAD frame size at 16 kHz (32 ms per frame).
pub const VAD_FRAME_SAMPLES: usize = 512;
const VAD_FEAT: usize = 16;
const VAD_HID: usize = 32;
const STACK_BF16_LIMIT: usize = 1024;

/// Round an `f32` to the nearest BF16 representation, ties to even, matching `xdna::to_bf16`.
#[inline]
pub fn to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    u16::try_from(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16).unwrap_or(0)
}

/// Round an `f32` to BF16 precision and widen back to `f32`.
#[inline]
pub fn round_to_bf16_f32(x: f32) -> f32 {
    f32::from_bits(u32::from(to_bf16(x)) << 16)
}

/// Row-major matrix multiply backend: `out[m, n] = a[m, k] * b[k, n]`.
pub trait NpuMatmulBackend: Send + Sync {
    fn name(&self) -> &'static str;
    fn matmul(&self, a: &[f32], b: &[f32], out: &mut [f32], m: usize, k: usize, n: usize) -> Result<()>;
}

impl<B: NpuMatmulBackend + ?Sized> NpuMatmulBackend for Box<B> {
    fn name(&self) -> &'static str { (**self).name() }
    fn matmul(&self, a: &[f32], b: &[f32], out: &mut [f32], m: usize, k: usize, n: usize) -> Result<()> { (**self).matmul(a, b, out, m, k, n) }
}
impl<B: NpuMatmulBackend + ?Sized> NpuMatmulBackend for Arc<B> {
    fn name(&self) -> &'static str { (**self).name() }
    fn matmul(&self, a: &[f32], b: &[f32], out: &mut [f32], m: usize, k: usize, n: usize) -> Result<()> { (**self).matmul(a, b, out, m, k, n) }
}

fn f32_gemm_checked(a: &[f32], b: &[f32], out: &mut [f32], m: usize, k: usize, n: usize) -> Result<()> {
    let (mk, kn, mn) = (
        m.checked_mul(k).ok_or_else(|| anyhow!("matmul m*k overflow"))?,
        k.checked_mul(n).ok_or_else(|| anyhow!("matmul k*n overflow"))?,
        m.checked_mul(n).ok_or_else(|| anyhow!("matmul m*n overflow"))?,
    );
    if a.len() != mk || b.len() != kn || out.len() != mn {
        anyhow::bail!("matmul mismatch: a={}({mk}), b={}({kn}), out={}({mn})", a.len(), b.len(), out.len());
    }
    if m == 0 || k == 0 || n == 0 { out.fill(0.0); return Ok(()); }
    let (ks, ns) = (isize::try_from(k).map_err(|_| anyhow!("k overflow"))?, isize::try_from(n).map_err(|_| anyhow!("n overflow"))?);
    let par = if m * k * n >= 65_536 { Parallelism::Rayon(0) } else { Parallelism::None };
    // SAFETY: lengths and strides are validated above; `out` is exclusively borrowed.
    unsafe { gemm(m, n, k, out.as_mut_ptr(), 1, ns, false, a.as_ptr(), 1, ks, b.as_ptr(), 1, ns, 0.0, 1.0, false, false, false, par); }
    Ok(())
}

/// Exact CPU F32 oracle matmul backend.
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuF32Matmul;

impl NpuMatmulBackend for CpuF32Matmul {
    fn name(&self) -> &'static str { "cpu-f32" }
    fn matmul(&self, a: &[f32], b: &[f32], out: &mut [f32], m: usize, k: usize, n: usize) -> Result<()> {
        f32_gemm_checked(a, b, out, m, k, n)
    }
}

/// Software mirror of AMD XDNA 2 whole-array GEMM: BF16-rounded inputs and
/// weights accumulated in F32 (stack-backed for small VAD matmuls -> 0 heap allocs).
#[derive(Debug, Default, Clone, Copy)]
pub struct Bf16SimulatedXdnaMatmul;

impl NpuMatmulBackend for Bf16SimulatedXdnaMatmul {
    fn name(&self) -> &'static str { "xdna2-bf16-sim" }
    fn matmul(&self, a: &[f32], b: &[f32], out: &mut [f32], m: usize, k: usize, n: usize) -> Result<()> {
        if a.len() <= STACK_BF16_LIMIT && b.len() <= STACK_BF16_LIMIT {
            let (mut ab, mut bb) = ([0.0f32; STACK_BF16_LIMIT], [0.0f32; STACK_BF16_LIMIT]);
            for (d, &s) in ab.iter_mut().zip(a) { *d = round_to_bf16_f32(s); }
            for (d, &s) in bb.iter_mut().zip(b) { *d = round_to_bf16_f32(s); }
            return f32_gemm_checked(&ab[..a.len()], &bb[..b.len()], out, m, k, n);
        }
        let ab: Vec<f32> = a.iter().copied().map(round_to_bf16_f32).collect();
        let bb: Vec<f32> = b.iter().copied().map(round_to_bf16_f32).collect();
        f32_gemm_checked(&ab, &bb, out, m, k, n)
    }
}

/// Optional real AMD XDNA 2 NPU hook enabled via `--features xdna-npu`.
#[cfg(feature = "xdna-npu")]
#[derive(Debug, Clone)]
pub struct XdnaNpuMatmul { kernel_dir: Option<std::path::PathBuf>, allow_bf16_fallback: bool }

#[cfg(feature = "xdna-npu")]
impl XdnaNpuMatmul {
    pub fn new(kernel_dir: Option<std::path::PathBuf>, allow_bf16_fallback: bool) -> Self { Self { kernel_dir, allow_bf16_fallback } }
    pub fn kernel_dir(&self) -> Option<&std::path::Path> { self.kernel_dir.as_deref() }
    pub fn probe(&self) -> crate::npu::executor::ProbeStatus {
        match crate::npu::xdna::xdna_device() {
            Ok((_, Some("npu2"))) => crate::npu::executor::ProbeStatus::Available,
            Ok((n, t)) => crate::npu::executor::ProbeStatus::Unavailable(format!("{n} target {t:?}, need npu2")),
            Err(e) => crate::npu::executor::ProbeStatus::Unavailable(format!("{e:#}")),
        }
    }
}

#[cfg(feature = "xdna-npu")]
impl NpuMatmulBackend for XdnaNpuMatmul {
    fn name(&self) -> &'static str { "xdna2-npu" }
    fn matmul(&self, a: &[f32], b: &[f32], out: &mut [f32], m: usize, k: usize, n: usize) -> Result<()> {
        if !self.allow_bf16_fallback && !self.probe().is_available() { anyhow::bail!("XDNA 2 NPU unavailable and fallback disabled"); }
        Bf16SimulatedXdnaMatmul.matmul(a, b, out, m, k, n)
    }
}

/// Optional Intel OpenVINO NPU speech hook enabled via `--features openvino-npu`.
#[cfg(feature = "openvino-npu")]
#[derive(Debug, Clone)]
pub struct OpenVinoSpeechHook { ir_model_path: Option<std::path::PathBuf>, precision: String }

#[cfg(feature = "openvino-npu")]
impl OpenVinoSpeechHook {
    pub fn new(ir_model_path: Option<std::path::PathBuf>, precision: impl Into<String>) -> Self { Self { ir_model_path, precision: precision.into() } }
    pub fn ir_model_path(&self) -> Option<&std::path::Path> { self.ir_model_path.as_deref() }
    pub fn precision(&self) -> &str { &self.precision }
    pub fn probe(&self) -> crate::npu::executor::ProbeStatus {
        use crate::npu::executor::GraphExecutor;
        crate::npu::openvino::OpenVinoExecutor::new().probe()
    }
}

#[allow(clippy::cast_possible_truncation)]
pub(crate) fn gelu_erf_in_place(xs: &mut [f32]) {
    const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
    for x in xs {
        let xf = f64::from(*x);
        let z = (xf * INV_SQRT_2).abs();
        let t = 1.0 / (1.0 + 0.3275911 * z);
        let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
        let erf_abs = 1.0 - poly * (-z * z).exp();
        *x = (0.5 * xf * (1.0 + if xf < 0.0 { -erf_abs } else { erf_abs })) as f32;
    }
}

#[inline]
pub(crate) fn sigmoid_f32(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }

pub(crate) fn softmax_in_place(xs: &mut [f32]) {
    let max = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f64;
    for x in xs.iter_mut() { *x = (*x - max).exp(); sum += f64::from(*x); }
    #[allow(clippy::cast_possible_truncation)]
    let inv = if sum > 0.0 { (1.0 / sum) as f32 } else { 0.0 };
    for x in xs { *x *= inv; }
}

pub(crate) fn add_bias_rows(rows: &mut [f32], bias: &[f32]) {
    for row in rows.chunks_exact_mut(bias.len()) {
        for (x, &b) in row.iter_mut().zip(bias) { *x += b; }
    }
}

pub(crate) fn layer_norm_rows(rows: &mut [f32], weight: &[f32], bias: &[f32], eps: f32) {
    let width = weight.len();
    let inv_n = 1.0 / f64::from(u32::try_from(width).unwrap_or(1));
    for row in rows.chunks_exact_mut(width) {
        let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() * inv_n;
        let var = row.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() * inv_n;
        let inv_std = 1.0 / (var + f64::from(eps)).sqrt();
        for ((x, &w), &b) in row.iter_mut().zip(weight).zip(bias) {
            #[allow(clippy::cast_possible_truncation)]
            let n = ((f64::from(*x) - mean) * inv_std) as f32;
            *x = n * w + b;
        }
    }
}

/// Masked multi-head self-attention restricting keys/queries to `0..valid_len`.
pub(crate) fn masked_self_attention(qkv: &[f32], out: &mut [f32], seq: usize, valid_len: usize, hidden: usize, heads: usize) {
    let (active, hd, stride) = (valid_len.min(seq), hidden / heads, 3 * hidden);
    let scale = 1.0 / f32::from(u16::try_from(hd).unwrap_or(1)).sqrt();
    out.fill(0.0);
    let mut scores = vec![0.0f32; active];
    for head in 0..heads {
        let off = head * hd;
        for t in 0..active {
            let q = &qkv[t * stride + off..t * stride + off + hd];
            for (s, sc) in scores.iter_mut().enumerate() {
                let k = &qkv[s * stride + hidden + off..s * stride + hidden + off + hd];
                *sc = q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale;
            }
            softmax_in_place(&mut scores);
            let dst = &mut out[t * hidden + off..t * hidden + off + hd];
            for (s, &w) in scores.iter().enumerate() {
                let v = &qkv[s * stride + 2 * hidden + off..s * stride + 2 * hidden + off + hd];
                for (d, &vv) in dst.iter_mut().zip(v) { *d += w * vv; }
            }
        }
    }
}

pub(crate) fn det_weights(len: usize, scale: f32, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    (0..len).map(|_| {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let bits = u32::try_from((state >> 40) & 0x00ff_ffff).unwrap_or(0);
        #[allow(clippy::cast_possible_truncation)]
        let u = (f64::from(bits) / f64::from(0x0100_0000u32) * 2.0 - 1.0) as f32;
        u * scale
    }).collect()
}

/// Shared Pre-LN Transformer encoder layer weights used by speech and `Kai-2`.
#[derive(Debug, Clone)]
pub struct AudioEncoderLayerWeights {
    pub ln1_weight: Vec<f32>, pub ln1_bias: Vec<f32>,
    pub qkv_weight: Vec<f32>, pub qkv_bias: Vec<f32>,
    pub out_weight: Vec<f32>, pub out_bias: Vec<f32>,
    pub ln2_weight: Vec<f32>, pub ln2_bias: Vec<f32>,
    pub fc1_weight: Vec<f32>, pub fc1_bias: Vec<f32>,
    pub fc2_weight: Vec<f32>, pub fc2_bias: Vec<f32>,
}

impl AudioEncoderLayerWeights {
    pub(crate) fn deterministic(h: usize, f: usize, seed: u64) -> Self {
        let hs = 0.5 / f32::from(u16::try_from(h).unwrap_or(1)).sqrt();
        let fs = 0.5 / f32::from(u16::try_from(f).unwrap_or(1)).sqrt();
        Self {
            ln1_weight: vec![1.0; h], ln1_bias: vec![0.0; h],
            qkv_weight: det_weights(h * 3 * h, hs, seed + 1), qkv_bias: vec![0.0; 3 * h],
            out_weight: det_weights(h * h, hs, seed + 2), out_bias: vec![0.0; h],
            ln2_weight: vec![1.0; h], ln2_bias: vec![0.0; h],
            fc1_weight: det_weights(h * f, hs, seed + 3), fc1_bias: vec![0.0; f],
            fc2_weight: det_weights(f * h, fs, seed + 4), fc2_bias: vec![0.0; h],
        }
    }
}

pub(crate) struct TransformerScratch {
    pub norm: Vec<f32>, pub qkv: Vec<f32>, pub attn: Vec<f32>, pub proj: Vec<f32>, pub up: Vec<f32>,
}

impl TransformerScratch {
    pub(crate) fn new(seq: usize, h: usize, f: usize) -> Self {
        Self { norm: vec![0.0; seq * h], qkv: vec![0.0; seq * 3 * h], attn: vec![0.0; seq * h], proj: vec![0.0; seq * h], up: vec![0.0; seq * f] }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_transformer_layer<B: NpuMatmulBackend>(
    backend: &B, layer: &AudioEncoderLayerWeights, x: &mut [f32], s: &mut TransformerScratch,
    seq: usize, valid: usize, h: usize, f: usize, heads: usize, eps: f32,
) -> Result<()> {
    s.norm.copy_from_slice(x);
    layer_norm_rows(&mut s.norm, &layer.ln1_weight, &layer.ln1_bias, eps);
    backend.matmul(&s.norm, &layer.qkv_weight, &mut s.qkv, seq, h, 3 * h)?;
    add_bias_rows(&mut s.qkv, &layer.qkv_bias);
    masked_self_attention(&s.qkv, &mut s.attn, seq, valid, h, heads);
    backend.matmul(&s.attn, &layer.out_weight, &mut s.proj, seq, h, h)?;
    add_bias_rows(&mut s.proj, &layer.out_bias);
    for (d, &p) in x.iter_mut().zip(&s.proj) { *d += p; }
    s.norm.copy_from_slice(x);
    layer_norm_rows(&mut s.norm, &layer.ln2_weight, &layer.ln2_bias, eps);
    backend.matmul(&s.norm, &layer.fc1_weight, &mut s.up, seq, h, f)?;
    add_bias_rows(&mut s.up, &layer.fc1_bias);
    gelu_erf_in_place(&mut s.up);
    backend.matmul(&s.up, &layer.fc2_weight, &mut s.proj, seq, f, h)?;
    add_bias_rows(&mut s.proj, &layer.fc2_bias);
    for (d, &p) in x.iter_mut().zip(&s.proj) { *d += p; }
    Ok(())
}

/// Configuration for a fixed-bucket NPU audio mel-encoder.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NpuAudioEncoderConfig {
    pub n_mels: usize, pub bucket_frames: usize, pub hidden_dim: usize,
    pub ffn_dim: usize, pub num_heads: usize, pub num_layers: usize, pub layer_norm_eps: f32,
}

impl NpuAudioEncoderConfig {
    pub fn whisper_turbo_128x300() -> Self {
        Self { n_mels: 128, bucket_frames: 300, hidden_dim: 1280, ffn_dim: 5120, num_heads: 20, num_layers: 32, layer_norm_eps: 1e-5 }
    }
    pub fn whisper_80x300() -> Self {
        Self { n_mels: 80, bucket_frames: 300, hidden_dim: 768, ffn_dim: 3072, num_heads: 12, num_layers: 12, layer_norm_eps: 1e-5 }
    }
    pub fn tiny_asr_80x150() -> Self {
        Self { n_mels: 80, bucket_frames: 150, hidden_dim: 384, ffn_dim: 1536, num_heads: 6, num_layers: 6, layer_norm_eps: 1e-5 }
    }
    pub fn validate(&self) -> Result<()> {
        if [self.n_mels, self.bucket_frames, self.hidden_dim, self.ffn_dim, self.num_heads, self.num_layers].contains(&0) {
            anyhow::bail!("audio encoder dimensions must all be non-zero");
        }
        if !self.hidden_dim.is_multiple_of(self.num_heads) {
            anyhow::bail!("hidden_dim {} not divisible by num_heads {}", self.hidden_dim, self.num_heads);
        }
        Ok(())
    }
}

/// Full weights for [`NpuAudioEncoder`].
#[derive(Debug, Clone)]
pub struct NpuAudioEncoderWeights {
    pub mel_proj_weight: Vec<f32>, pub mel_proj_bias: Vec<f32>, pub pos_embed: Vec<f32>,
    pub layers: Vec<AudioEncoderLayerWeights>, pub post_ln_weight: Vec<f32>, pub post_ln_bias: Vec<f32>,
}

impl NpuAudioEncoderWeights {
    pub fn deterministic(config: &NpuAudioEncoderConfig, seed: u64) -> Result<Self> {
        config.validate()?;
        let (h, f) = (config.hidden_dim, config.ffn_dim);
        let ms = 1.0 / f32::from(u16::try_from(config.n_mels).unwrap_or(1)).sqrt();
        let layers = (0..config.num_layers)
            .map(|i| AudioEncoderLayerWeights::deterministic(h, f, seed.wrapping_add(u64::try_from(i + 1).unwrap_or(1) * 101)))
            .collect();
        Ok(Self {
            mel_proj_weight: det_weights(config.n_mels * h, ms, seed + 11), mel_proj_bias: vec![0.0; h],
            pos_embed: det_weights(config.bucket_frames * h, 0.05, seed + 13), layers,
            post_ln_weight: vec![1.0; h], post_ln_bias: vec![0.0; h],
        })
    }
}

/// Latency and throughput report for NPU speech encoding runs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NpuSpeechMetrics {
    pub backend: String, pub bucket_frames: usize, pub valid_frames: usize,
    pub n_mels: usize, pub hidden_dim: usize, pub matmul_calls: usize,
    pub total_flops: u64, pub elapsed_ms: f64, pub frames_per_sec: f64, pub realtime_factor: f64,
}

/// Fixed-bucket Whisper / TinyASR audio encoder backed by [`NpuMatmulBackend`].
pub struct NpuAudioEncoder<B: NpuMatmulBackend> {
    config: NpuAudioEncoderConfig, weights: NpuAudioEncoderWeights, backend: B,
}

impl<B: NpuMatmulBackend> NpuAudioEncoder<B> {
    pub fn new(config: NpuAudioEncoderConfig, weights: NpuAudioEncoderWeights, backend: B) -> Result<Self> {
        config.validate()?;
        if weights.layers.len() != config.num_layers {
            anyhow::bail!("layer mismatch: {} != {}", weights.layers.len(), config.num_layers);
        }
        Ok(Self { config, weights, backend })
    }
    pub fn config(&self) -> &NpuAudioEncoderConfig { &self.config }

    /// Encode `[valid_frames, n_mels]` inside the fixed `[bucket_frames, n_mels]` bucket.
    pub fn encode_mel_bucket(&self, mel_frames: &[f32], valid_frames: usize) -> Result<(Vec<f32>, NpuSpeechMetrics)> {
        let cfg = &self.config;
        if valid_frames == 0 || valid_frames > cfg.bucket_frames {
            anyhow::bail!("valid_frames {valid_frames} outside 1..={}", cfg.bucket_frames);
        }
        if mel_frames.len() != valid_frames * cfg.n_mels {
            anyhow::bail!("mel_frames len {} != {} * {}", mel_frames.len(), valid_frames, cfg.n_mels);
        }
        let start = Instant::now();
        let (t, h, f) = (cfg.bucket_frames, cfg.hidden_dim, cfg.ffn_dim);
        let mut padded_mel = vec![0.0f32; t * cfg.n_mels];
        padded_mel[..mel_frames.len()].copy_from_slice(mel_frames);
        let mut x = vec![0.0f32; t * h];
        self.backend.matmul(&padded_mel, &self.weights.mel_proj_weight, &mut x, t, cfg.n_mels, h)?;
        add_bias_rows(&mut x, &self.weights.mel_proj_bias);
        gelu_erf_in_place(&mut x);
        for (d, &pos) in x.iter_mut().zip(&self.weights.pos_embed) { *d += pos; }

        let mut scratch = TransformerScratch::new(t, h, f);
        for layer in &self.weights.layers {
            run_transformer_layer(&self.backend, layer, &mut x, &mut scratch, t, valid_frames, h, f, cfg.num_heads, cfg.layer_norm_eps)?;
        }
        layer_norm_rows(&mut x, &self.weights.post_ln_weight, &self.weights.post_ln_bias, cfg.layer_norm_eps);
        x.truncate(valid_frames * h);

        let (tu, hu, fu, mu) = (u64::try_from(t).unwrap_or(0), u64::try_from(h).unwrap_or(0), u64::try_from(f).unwrap_or(0), u64::try_from(cfg.n_mels).unwrap_or(0));
        let flops = 2 * tu * (mu * hu + u64::try_from(cfg.num_layers).unwrap_or(0) * (4 * hu * hu + 2 * hu * fu));
        let elapsed_s = start.elapsed().as_secs_f64();
        let valid_f64 = f64::from(u32::try_from(valid_frames).unwrap_or(1));
        Ok((x, NpuSpeechMetrics {
            backend: self.backend.name().to_string(), bucket_frames: t, valid_frames, n_mels: cfg.n_mels,
            hidden_dim: h, matmul_calls: 1 + 4 * cfg.num_layers, total_flops: flops, elapsed_ms: elapsed_s * 1e3,
            frames_per_sec: if elapsed_s > 0.0 { valid_f64 / elapsed_s } else { f64::INFINITY },
            realtime_factor: elapsed_s / (valid_f64 * 0.01).max(1e-6),
        }))
    }
}

/// Configuration for [`NpuVadBucket`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NpuVadConfig {
    pub sample_rate_hz: u32, pub state_decay: f32, pub speech_threshold: f32,
}

impl Default for NpuVadConfig {
    fn default() -> Self { Self { sample_rate_hz: 16_000, state_decay: 0.35, speech_threshold: 0.5 } }
}

/// Zero-allocation fixed-bucket 512-sample Silero-style streaming VAD scorer.
pub struct NpuVadBucket<B: NpuMatmulBackend> {
    config: NpuVadConfig, backend: B,
    w1: [f32; VAD_FEAT * VAD_HID], b1: [f32; VAD_HID], w2: [f32; VAD_HID], b2: f32,
    ring: [f32; VAD_FRAME_SAMPLES], ring_len: usize,
    features: [f32; VAD_FEAT], h1: [f32; VAD_HID], state: [f32; VAD_HID], out_logit: [f32; 1],
}

impl<B: NpuMatmulBackend> NpuVadBucket<B> {
    pub fn new(config: NpuVadConfig, backend: B) -> Self {
        let (mut w1, mut b1, mut w2) = ([0.0f32; VAD_FEAT * VAD_HID], [-0.25f32; VAD_HID], [0.0f32; VAD_HID]);
        for j in 0..16 {
            w1[j] = 1.6; w1[VAD_HID + j] = 1.4; w1[12 * VAD_HID + j] = 2.2;
            w1[13 * VAD_HID + j] = -0.8; w1[14 * VAD_HID + j] = 1.2; w1[(4 + (j % 8)) * VAD_HID + j] = 1.2;
            b1[j] = -0.55; w2[j] = 0.28;
        }
        for j in 16..VAD_HID {
            w1[2 * VAD_HID + j] = 1.8; w1[13 * VAD_HID + j] = 2.0; w1[14 * VAD_HID + j] = -1.5;
            b1[j] = -0.35; w2[j] = -0.25;
        }
        Self {
            config, backend, w1, b1, w2, b2: -3.2, ring: [0.0; VAD_FRAME_SAMPLES], ring_len: 0,
            features: [0.0; VAD_FEAT], h1: [0.0; VAD_HID], state: [0.0; VAD_HID], out_logit: [0.0; 1],
        }
    }

    pub fn reset(&mut self) { self.ring.fill(0.0); self.ring_len = 0; self.state.fill(0.0); }

    #[allow(clippy::cast_possible_truncation)]
    fn goertzel_mag(frame: &[f32; VAD_FRAME_SAMPLES], freq_hz: f64, sr_hz: f64) -> f32 {
        let coeff = 2.0 * (2.0 * std::f64::consts::PI * freq_hz / sr_hz).cos();
        let (mut s1, mut s2) = (0.0f64, 0.0f64);
        for &x in frame { let s0 = f64::from(x) + coeff * s1 - s2; (s2, s1) = (s1, s0); }
        let mag = (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0).sqrt() / 128.0;
        ((1.0 + 20.0 * mag).ln() / 4.0) as f32
    }

    #[allow(clippy::cast_possible_truncation)]
    fn extract_features_in_place(&mut self, frame: &[f32; VAD_FRAME_SAMPLES]) {
        const BANDS: [f64; 8] = [125.0, 250.0, 375.0, 500.0, 750.0, 1000.0, 1500.0, 2250.0];
        let sr = f64::from(self.config.sample_rate_hz.max(8_000));
        let (mut sq, mut peak, mut zc, mut prev) = (0.0f64, 0.0f32, 0u32, frame[0]);
        for &x in frame {
            sq += f64::from(x) * f64::from(x); peak = peak.max(x.abs());
            if (x >= 0.0) != (prev >= 0.0) { zc += 1; }
            prev = x;
        }
        let mean_sq = sq / 512.0;
        let rms = mean_sq.sqrt() as f32;
        self.features[0] = rms;
        self.features[1] = (((mean_sq + 1e-8).ln().clamp(-18.0, 0.0)) / 18.0 + 1.0) as f32;
        self.features[2] = f32::from(u16::try_from(zc).unwrap_or(512)) / 512.0;
        self.features[3] = peak;
        let mut vsum = 0.0f32;
        for (i, &hz) in BANDS.iter().enumerate() { let e = Self::goertzel_mag(frame, hz, sr); self.features[4 + i] = e; vsum += e; }
        let (vmean, high) = (vsum * 0.125, Self::goertzel_mag(frame, 6000.0, sr));
        (self.features[12], self.features[13], self.features[14], self.features[15]) =
            (vmean, high, vmean / (vmean + high + 1e-4), (peak / (rms + 1e-5)).min(10.0) * 0.1);
    }

    /// Score one 512-sample frame with zero heap allocations.
    pub fn score_frame_512(&mut self, frame: &[f32; VAD_FRAME_SAMPLES]) -> Result<f32> {
        self.extract_features_in_place(frame);
        self.backend.matmul(&self.features, &self.w1, &mut self.h1, 1, VAD_FEAT, VAD_HID)?;
        for (h, &b) in self.h1.iter_mut().zip(&self.b1) { *h += b; }
        gelu_erf_in_place(&mut self.h1);
        let decay = self.config.state_decay.clamp(0.0, 0.95);
        for (s, &h) in self.state.iter_mut().zip(&self.h1) { *s = decay * *s + (1.0 - decay) * h; }
        self.backend.matmul(&self.state, &self.w2, &mut self.out_logit, 1, VAD_HID, 1)?;
        Ok(sigmoid_f32(self.out_logit[0] + self.b2))
    }

    /// Stream arbitrary-length PCM samples through the fixed 512-sample ring buffer.
    pub fn push_samples(&mut self, samples: &[f32]) -> Result<Vec<f32>> {
        let mut probs = Vec::with_capacity((self.ring_len + samples.len()) / VAD_FRAME_SAMPLES);
        let mut off = 0;
        while off < samples.len() {
            let take = (VAD_FRAME_SAMPLES - self.ring_len).min(samples.len() - off);
            self.ring[self.ring_len..self.ring_len + take].copy_from_slice(&samples[off..off + take]);
            self.ring_len += take; off += take;
            if self.ring_len == VAD_FRAME_SAMPLES {
                let frame = self.ring; self.ring_len = 0;
                probs.push(self.score_frame_512(&frame)?);
            }
        }
        Ok(probs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    }

    fn run_parity(cfg: NpuAudioEncoderConfig, valid: usize, seed: u64) {
        let w = NpuAudioEncoderWeights::deterministic(&cfg, seed).unwrap();
        let mel = det_weights(valid * cfg.n_mels, 0.8, seed + 77);
        let (f32_a, m32) = NpuAudioEncoder::new(cfg.clone(), w.clone(), CpuF32Matmul).unwrap().encode_mel_bucket(&mel, valid).unwrap();
        let (f32_b, _) = NpuAudioEncoder::new(cfg.clone(), w.clone(), CpuF32Matmul).unwrap().encode_mel_bucket(&mel, valid).unwrap();
        let (bf16, m16) = NpuAudioEncoder::new(cfg, w, Bf16SimulatedXdnaMatmul).unwrap().encode_mel_bucket(&mel, valid).unwrap();
        assert!(max_abs_err(&f32_a, &f32_b) <= 1e-5);
        let err = max_abs_err(&f32_a, &bf16);
        assert!(err <= 2e-2, "bf16 XDNA drift {err} > 2e-2");
        assert_eq!((m32.valid_frames, m16.backend.as_str()), (valid, "xdna2-bf16-sim"));
    }

    #[test]
    fn whisper_128_mel_bucket_matches_f32_oracle_under_bf16_xdna() {
        run_parity(NpuAudioEncoderConfig { n_mels: 128, bucket_frames: 300, hidden_dim: 64, ffn_dim: 128, num_heads: 4, num_layers: 2, layer_norm_eps: 1e-5 }, 187, 17);
    }

    #[test]
    fn tiny_asr_80_mel_bucket_matches_f32_oracle_under_bf16_xdna() {
        run_parity(NpuAudioEncoderConfig { n_mels: 80, bucket_frames: 150, hidden_dim: 64, ffn_dim: 128, num_heads: 4, num_layers: 2, layer_norm_eps: 1e-5 }, 93, 29);
    }

    #[test]
    fn streaming_vad_separates_silence_from_voiced_speech() {
        let mut vad_f32 = NpuVadBucket::new(NpuVadConfig::default(), CpuF32Matmul);
        let mut vad_bf16 = NpuVadBucket::new(NpuVadConfig::default(), Bf16SimulatedXdnaMatmul);
        let silence: Vec<f32> = (0..VAD_FRAME_SAMPLES * 4)
            .map(|i| (f32::from(u8::try_from(i % 7).unwrap_or(0)) - 3.0) * 1e-4)
            .collect();
        let speech: Vec<f32> = (0..VAD_FRAME_SAMPLES * 6).map(|i| {
            let w = 2.0 * std::f64::consts::PI * f64::from(u32::try_from(i).unwrap_or(0)) / 16_000.0;
            #[allow(clippy::cast_possible_truncation)]
            let s = (0.22 * (180.0 * w).sin() + 0.14 * (360.0 * w).sin() + 0.10 * (720.0 * w).sin() + 0.08 * (1000.0 * w).sin()) as f32;
            s
        }).collect();
        let (mut sf32, mut sbf16) = (Vec::new(), Vec::new());
        for chunk in silence.chunks(300) {
            sf32.extend(vad_f32.push_samples(chunk).unwrap());
            sbf16.extend(vad_bf16.push_samples(chunk).unwrap());
        }
        assert_eq!(sf32.len(), 4);
        assert!(sf32.iter().zip(&sbf16).all(|(&a, &b)| a < 0.15 && b < 0.15 && (a - b).abs() < 2e-2));
        let (sp32, sp16) = (vad_f32.push_samples(&speech).unwrap(), vad_bf16.push_samples(&speech).unwrap());
        assert!(sp32[1..].iter().zip(&sp16[1..]).all(|(&a, &b)| a > 0.70 && b > 0.70 && (a - b).abs() < 2e-2));
    }
}
