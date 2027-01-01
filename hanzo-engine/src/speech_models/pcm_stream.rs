//! Zero-WAV Streaming PCM Chunk-0 Audio Framer (`stream_pcm = true` fast path).
//!
//! Paired with Desktop `speech_warmup.rs`:
//! - Emits raw signed 16-bit little-endian PCM (`audio/pcm;format=s16le`) with zero WAV header wait.
//! - Flushes `chunk_0` immediately at `<= 4,096 B` (`~85.3 ms` @ 24 kHz or `~42.7 ms` @ 48 kHz LuxTTS).
//! - Emits steady chunks at `8,192 B` with a $C^1$ peak-safe soft-clip limiter (`tanh` knee at `0.98`),
//!   continuous-phase streaming sample-rate conversion, and exact TTFA telemetry.

use std::time::Instant;

use serde::{Deserialize, Serialize};

pub const PCM16_BYTES_PER_SAMPLE: usize = 2;
pub const DEFAULT_FIRST_CHUNK_BYTES: usize = 4_096;
pub const DEFAULT_STEADY_CHUNK_BYTES: usize = 8_192;
pub const DEFAULT_SOFT_CLIP_KNEE: f32 = 0.98;

pub const HEADER_PCM_SAMPLE_RATE: &str = "x-hanzo-pcm-sample-rate";
pub const HEADER_PCM_CHANNELS: &str = "x-hanzo-pcm-channels";
pub const HEADER_PCM_FIRST_CHUNK_BYTES: &str = "x-hanzo-pcm-first-chunk-bytes";
pub const HEADER_PCM_FIRST_CHUNK_MS: &str = "x-hanzo-pcm-first-chunk-ms";
pub const HEADER_PCM_TOTAL_FRAMES: &str = "x-hanzo-pcm-total-frames";

#[inline] #[allow(clippy::cast_possible_truncation)] fn f32_to_i16(v: f32) -> i16 { v as i16 }
#[inline] #[allow(clippy::cast_possible_truncation)] fn f64_to_f32(v: f64) -> f32 { v as f32 }
#[inline] #[allow(clippy::cast_possible_truncation)] fn f64_to_usize(v: f64) -> usize { v as usize }
#[inline] #[allow(clippy::cast_precision_loss)] fn u64_to_f64(v: u64) -> f64 { v as f64 }
#[inline] #[allow(clippy::cast_precision_loss)] fn usize_to_f64(v: usize) -> f64 { v as f64 }

/// $C^1$-smooth peak-safe soft-clip limiter: unity for `|x| <= knee`, `tanh` roll-off above.
#[inline]
pub fn soft_clip_sample(x: f32, knee: f32) -> f32 {
    if !x.is_finite() { return 0.0; }
    let k = knee.clamp(0.01, 1.0);
    let ax = x.abs();
    if ax <= k || k >= 1.0 { return x.clamp(-1.0, 1.0); }
    let headroom = 1.0 - k;
    x.signum() * (k + headroom * ((ax - k) / headroom).tanh()).min(1.0)
}

/// Convert one normalized `f32` sample to signed `i16` PCM with soft-clip limiting.
#[inline]
pub fn f32_to_pcm16_sample(x: f32, knee: f32) -> (i16, bool) {
    let engaged = x.is_finite() && knee < 1.0 && x.abs() > knee;
    let y = soft_clip_sample(x, knee);
    let q = if y >= 0.0 {
        f32_to_i16((y * 32767.0).round().clamp(0.0, 32767.0))
    } else {
        f32_to_i16((y * 32768.0).round().clamp(-32768.0, 0.0))
    };
    (q, engaged)
}

/// Convert signed `i16` PCM to normalized `[-1.0, 1.0]` `f32` (exact inverse of [`f32_to_pcm16_sample`]).
#[inline]
pub fn pcm16_sample_to_f32(s: i16) -> f32 {
    if s >= 0 { f32::from(s) / 32767.0 } else { f32::from(s) / 32768.0 }
}

pub fn encode_pcm16_le_soft_clipped(samples: &[f32], knee: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * PCM16_BYTES_PER_SAMPLE);
    for &s in samples { out.extend_from_slice(&f32_to_pcm16_sample(s, knee).0.to_le_bytes()); }
    out
}

pub fn decode_pcm16_le(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(PCM16_BYTES_PER_SAMPLE).map(|c| pcm16_sample_to_f32(i16::from_le_bytes([c[0], c[1]]))).collect()
}

/// Configuration for [`PcmStreamFramer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PcmStreamConfig {
    pub input_sample_rate: u32,
    pub output_sample_rate: u32,
    pub channels: u16,
    pub first_chunk_max_bytes: usize,
    pub steady_chunk_bytes: usize,
    pub soft_clip_knee: f32,
    pub stream_pcm: bool,
}

impl Default for PcmStreamConfig {
    fn default() -> Self { Self::pcm24k() }
}

impl PcmStreamConfig {
    pub fn pcm24k() -> Self {
        Self {
            input_sample_rate: 24_000, output_sample_rate: 24_000, channels: 1,
            first_chunk_max_bytes: DEFAULT_FIRST_CHUNK_BYTES, steady_chunk_bytes: DEFAULT_STEADY_CHUNK_BYTES,
            soft_clip_knee: DEFAULT_SOFT_CLIP_KNEE, stream_pcm: true,
        }
    }
    pub fn lux_tts_48k() -> Self { Self { input_sample_rate: 48_000, output_sample_rate: 48_000, ..Self::pcm24k() } }
    pub fn with_output_sample_rate(mut self, rate: u32) -> Self { self.output_sample_rate = rate.max(1); self }
    pub fn with_channels(mut self, channels: u16) -> Self { self.channels = channels.max(1); self }
    pub fn with_soft_clip_knee(mut self, knee: f32) -> Self { self.soft_clip_knee = knee.clamp(0.01, 1.0); self }
    pub fn frame_bytes(&self) -> usize { usize::from(self.channels.max(1)) * PCM16_BYTES_PER_SAMPLE }
    fn align_bytes(&self, raw: usize) -> usize { let fb = self.frame_bytes(); (raw / fb).max(1) * fb }
    pub fn content_type(&self) -> String {
        format!("audio/pcm;format=s16le;rate={};channels={}", self.output_sample_rate.max(1), self.channels.max(1))
    }
}

/// One framed zero-WAV PCM16 payload emitted by [`PcmStreamFramer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcmChunk {
    pub seq: u64,
    pub bytes: Vec<u8>,
    pub frames: usize,
    pub sample_rate: u32,
    pub channels: u16,
    pub is_first: bool,
    pub is_final: bool,
}

/// Exact TTFA & streaming PCM telemetry for response headers and diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PcmStreamTelemetry {
    pub sample_rate: u32,
    pub channels: u16,
    pub chunks_emitted: u64,
    pub first_chunk_bytes: usize,
    pub first_chunk_ms: f64,
    pub total_bytes: u64,
    pub total_frames: u64,
    pub total_duration_ms: f64,
    pub soft_clipped_samples: u64,
    pub peak_input: f32,
}

impl PcmStreamTelemetry {
    pub fn to_http_headers(&self) -> Vec<(&'static str, String)> {
        vec![
            (HEADER_PCM_SAMPLE_RATE, self.sample_rate.to_string()),
            (HEADER_PCM_CHANNELS, self.channels.to_string()),
            (HEADER_PCM_FIRST_CHUNK_BYTES, self.first_chunk_bytes.to_string()),
            (HEADER_PCM_FIRST_CHUNK_MS, format!("{:.3}", self.first_chunk_ms)),
            (HEADER_PCM_TOTAL_FRAMES, self.total_frames.to_string()),
        ]
    }
}

/// Stateful zero-WAV streaming PCM16 chunk-0 audio framer.
pub struct PcmStreamFramer {
    config: PcmStreamConfig,
    started_at: Instant,
    pending: Vec<u8>,
    prev_src_frame: Option<Vec<f32>>,
    src_phase: f64,
    chunks_emitted: u64,
    first_chunk_bytes: usize,
    first_chunk_ms: Option<f64>,
    total_bytes: u64,
    total_frames: u64,
    soft_clipped_samples: u64,
    peak_input: f32,
}

impl PcmStreamFramer {
    pub fn new(config: PcmStreamConfig) -> Self { Self::new_at(config, Instant::now()) }
    pub fn new_at(mut config: PcmStreamConfig, started_at: Instant) -> Self {
        config.input_sample_rate = config.input_sample_rate.max(1);
        config.output_sample_rate = config.output_sample_rate.max(1);
        config.channels = config.channels.max(1);
        config.first_chunk_max_bytes = config.align_bytes(config.first_chunk_max_bytes.min(DEFAULT_FIRST_CHUNK_BYTES));
        config.steady_chunk_bytes = config.align_bytes(config.steady_chunk_bytes);
        config.soft_clip_knee = config.soft_clip_knee.clamp(0.01, 1.0);
        let cap = config.steady_chunk_bytes * 2;
        Self {
            config, started_at, pending: Vec::with_capacity(cap), prev_src_frame: None, src_phase: 0.0,
            chunks_emitted: 0, first_chunk_bytes: 0, first_chunk_ms: None, total_bytes: 0,
            total_frames: 0, soft_clipped_samples: 0, peak_input: 0.0,
        }
    }
    pub fn config(&self) -> &PcmStreamConfig { &self.config }

    fn encode_into_pending(&mut self, samples: &[f32]) {
        self.pending.reserve(samples.len() * PCM16_BYTES_PER_SAMPLE);
        for &s in samples {
            if s.is_finite() { self.peak_input = self.peak_input.max(s.abs()); }
            let (q, engaged) = f32_to_pcm16_sample(s, self.config.soft_clip_knee);
            if engaged { self.soft_clipped_samples += 1; }
            self.pending.extend_from_slice(&q.to_le_bytes());
        }
    }

    fn push_resampled(&mut self, samples: &[f32]) {
        let ch = usize::from(self.config.channels);
        let in_frames = samples.len() / ch;
        if in_frames == 0 { return; }
        if self.config.input_sample_rate == self.config.output_sample_rate {
            self.encode_into_pending(&samples[..in_frames * ch]);
            return;
        }
        let step = f64::from(self.config.input_sample_rate) / f64::from(self.config.output_sample_rate);
        let max_phase = usize_to_f64(in_frames - 1) + 1e-12;
        let mut out = Vec::with_capacity(f64_to_usize((usize_to_f64(in_frames) / step).ceil().max(1.0)) * ch);
        while self.src_phase <= max_phase {
            if self.src_phase < 0.0 {
                if let Some(ref prev) = self.prev_src_frame {
                    let frac = f64_to_f32((self.src_phase + 1.0).clamp(0.0, 1.0));
                    for c in 0..ch { out.push(prev[c] * (1.0 - frac) + samples[c] * frac); }
                }
            } else {
                let idx = f64_to_usize(self.src_phase.floor()).min(in_frames - 1);
                let next = (idx + 1).min(in_frames - 1);
                let frac = f64_to_f32((self.src_phase - usize_to_f64(idx)).clamp(0.0, 1.0));
                for c in 0..ch { out.push(samples[idx * ch + c] * (1.0 - frac) + samples[next * ch + c] * frac); }
            }
            self.src_phase += step;
        }
        self.prev_src_frame = Some(samples[(in_frames - 1) * ch..in_frames * ch].to_vec());
        self.src_phase -= usize_to_f64(in_frames);
        self.encode_into_pending(&out);
    }

    fn emit_chunk(&mut self, n_bytes: usize, is_final: bool, now: Instant) -> PcmChunk {
        let fb = self.config.frame_bytes();
        let bytes: Vec<u8> = self.pending.drain(..(n_bytes / fb) * fb).collect();
        let frames = bytes.len() / fb;
        let (seq, is_first) = (self.chunks_emitted, self.chunks_emitted == 0);
        if is_first {
            self.first_chunk_bytes = bytes.len();
            self.first_chunk_ms = Some(now.saturating_duration_since(self.started_at).as_secs_f64() * 1000.0);
        }
        self.chunks_emitted += 1;
        self.total_bytes += u64::try_from(bytes.len()).unwrap_or(0);
        self.total_frames += u64::try_from(frames).unwrap_or(0);
        PcmChunk { seq, bytes, frames, sample_rate: self.config.output_sample_rate, channels: self.config.channels, is_first, is_final }
    }

    pub fn push_f32(&mut self, samples: &[f32]) -> Vec<PcmChunk> { self.push_f32_at(samples, Instant::now()) }
    pub fn push_f32_at(&mut self, samples: &[f32], now: Instant) -> Vec<PcmChunk> {
        self.push_resampled(samples);
        let (mut out, fb) = (Vec::new(), self.config.frame_bytes());
        if self.chunks_emitted == 0 && self.pending.len() >= fb {
            let take = self.pending.len().min(self.config.first_chunk_max_bytes);
            out.push(self.emit_chunk(take, false, now));
        }
        while self.chunks_emitted > 0 && self.pending.len() >= self.config.steady_chunk_bytes {
            out.push(self.emit_chunk(self.config.steady_chunk_bytes, false, now));
        }
        out
    }
    pub fn finish(&mut self) -> Option<PcmChunk> { self.finish_at(Instant::now()) }
    pub fn finish_at(&mut self, now: Instant) -> Option<PcmChunk> {
        if self.config.input_sample_rate != self.config.output_sample_rate {
            let step = f64::from(self.config.input_sample_rate) / f64::from(self.config.output_sample_rate);
            if let Some(last) = self.prev_src_frame.take() {
                let mut tail = Vec::new();
                while self.src_phase < 0.0 { tail.extend_from_slice(&last); self.src_phase += step; }
                if !tail.is_empty() { self.encode_into_pending(&tail); }
            }
        }
        let n = self.pending.len();
        if n < self.config.frame_bytes() { self.pending.clear(); return None; }
        Some(self.emit_chunk(n, true, now))
    }

    pub fn telemetry(&self) -> PcmStreamTelemetry {
        PcmStreamTelemetry {
            sample_rate: self.config.output_sample_rate, channels: self.config.channels,
            chunks_emitted: self.chunks_emitted, first_chunk_bytes: self.first_chunk_bytes,
            first_chunk_ms: self.first_chunk_ms.unwrap_or(0.0), total_bytes: self.total_bytes,
            total_frames: self.total_frames,
            total_duration_ms: u64_to_f64(self.total_frames) * 1000.0 / f64::from(self.config.output_sample_rate),
            soft_clipped_samples: self.soft_clipped_samples, peak_input: self.peak_input,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn deterministic_bit_exact_pcm16_round_trip_and_soft_clip_knee() {
        for s in -32_111i16..=32_111i16 {
            let (rt, engaged) = f32_to_pcm16_sample(pcm16_sample_to_f32(s), DEFAULT_SOFT_CLIP_KNEE);
            assert!(!engaged && rt == s, "PCM16 drift at i16={s}: rt={rt}");
        }
        for s in i16::MIN..=i16::MAX {
            assert_eq!(f32_to_pcm16_sample(pcm16_sample_to_f32(s), 1.0).0, s);
        }
        let (q_hot, eng_hot) = f32_to_pcm16_sample(2.5, DEFAULT_SOFT_CLIP_KNEE);
        let (q_neg, eng_neg) = f32_to_pcm16_sample(-4.0, DEFAULT_SOFT_CLIP_KNEE);
        let mid = soft_clip_sample(0.99, DEFAULT_SOFT_CLIP_KNEE);
        assert!(eng_hot && eng_neg && q_hot > 32_112 && q_neg < -32_112);
        assert!(mid > 0.98 && mid < 0.99 && soft_clip_sample(2.5, DEFAULT_SOFT_CLIP_KNEE) <= 1.0);
        assert_eq!(soft_clip_sample(f32::NAN, DEFAULT_SOFT_CLIP_KNEE), 0.0);
        assert!((soft_clip_sample(0.98, 0.98) - 0.98).abs() < 1e-6);
        let raw: Vec<u8> = [-12345i16, -1, 0, 1, 12345, 30000].iter().flat_map(|s| s.to_le_bytes()).collect();
        assert_eq!(encode_pcm16_le_soft_clipped(&decode_pcm16_le(&raw), DEFAULT_SOFT_CLIP_KNEE), raw);
    }

    #[test]
    fn chunk0_zero_wav_burst_latency_and_src() {
        let t0 = Instant::now();
        let mut framer = PcmStreamFramer::new_at(PcmStreamConfig::lux_tts_48k(), t0);
        assert_eq!(framer.config().content_type(), "audio/pcm;format=s16le;rate=48000;channels=1");
        let c0 = framer.push_f32_at(&vec![0.25f32; 1_024], t0 + Duration::from_micros(6_500));
        assert_eq!(c0.len(), 1);
        assert!(c0[0].is_first && !c0[0].is_final && c0[0].bytes.len() == 2_048 && c0[0].bytes.len() <= 4_096);
        assert_ne!(&c0[0].bytes[..4], b"RIFF");
        let c1 = framer.push_f32_at(&vec![0.5f32; 10_000], t0 + Duration::from_millis(20));
        assert_eq!(c1.len(), 2);
        assert!(c1.iter().all(|c| !c.is_first && c.bytes.len() == DEFAULT_STEADY_CHUNK_BYTES));
        let tail = framer.finish_at(t0 + Duration::from_millis(25)).unwrap();
        assert!(tail.is_final && tail.bytes.len() == 3_616);
        let tel = framer.telemetry();
        assert_eq!((tel.first_chunk_bytes, tel.total_frames, tel.chunks_emitted), (2_048, 11_024, 4));
        assert!((tel.first_chunk_ms - 6.5).abs() < 1e-6 && tel.to_http_headers().len() == 5);

        let mut up = PcmStreamFramer::new(PcmStreamConfig::pcm24k().with_output_sample_rate(48_000));
        let mut up_frames: usize = (0..4).flat_map(|_| up.push_f32(&vec![0.25f32; 1_200])).map(|c| c.frames).sum();
        if let Some(c) = up.finish() { up_frames += c.frames; }
        assert!(up_frames.abs_diff(9_600) <= 2, "got {up_frames} upsampled frames");
    }

    #[test]
    fn thousand_chunk_throughput_benchmark() {
        let mut framer = PcmStreamFramer::new(PcmStreamConfig::pcm24k());
        let block: Vec<f32> = (0..4_096).map(|i| f64_to_f32((usize_to_f64(i) * 0.03).sin()) * 0.85).collect();
        let wall = Instant::now();
        let mut emitted: usize = (0..1_000).map(|_| framer.push_f32(&block).len()).sum();
        if framer.finish().is_some() { emitted += 1; }
        let elapsed_ms = wall.elapsed().as_secs_f64() * 1000.0;
        let tel = framer.telemetry();
        assert!(emitted >= 1_000 && tel.first_chunk_bytes == DEFAULT_FIRST_CHUNK_BYTES && tel.total_frames == 4_096_000);
        println!(
            "[pcm_stream::bench] chunks={emitted} first_chunk_bytes={} first_chunk_ms={:.3} total_frames={} wall_ms={elapsed_ms:.2} realtime_x={:.1}x",
            tel.first_chunk_bytes, tel.first_chunk_ms, tel.total_frames, tel.total_duration_ms / elapsed_ms.max(1e-6)
        );
    }
}
