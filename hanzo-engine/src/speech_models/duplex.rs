//! Native full-duplex real-time voice protocol abstractions and cascaded implementation.
//!
//! Defines [`DuplexConfig`], [`DuplexAction`], and the [`FullDuplexSession`] trait so both
//! cascaded pipelines ([`CascadedDuplexSession`] over ASR + LLM + streaming TTS) and native
//! full-duplex speech models (`Llada3Live`, `MiniCpmO5`, `Qwen3Omni`) share one uniform
//! low-latency interface.

use std::collections::VecDeque;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};

pub use super::duplex_bridge::{
    resolve_cascaded_models, stream_chat_reply, synthesize_speech_stream, transcribe_pcm,
    CascadedModels,
};
use super::duplex_bridge::run_cascaded_turn_blocking;
use crate::Hanzo;

/// Default microphone input sample rate (Hz) expected by [`FullDuplexSession::push_audio_16k`].
pub const DEFAULT_SAMPLE_RATE_IN: u32 = 16_000;
/// Default assistant output sample rate (Hz) emitted by [`DuplexAction::Speak`].
pub const DEFAULT_SAMPLE_RATE_OUT: u32 = 24_000;
/// Default chunk duration in milliseconds.
pub const DEFAULT_CHUNK_MS: u32 = 400;
/// Default RMS energy threshold for speech onset detection.
pub const DEFAULT_VAD_ENERGY_THRESHOLD: f32 = 0.015;
/// Default trailing silence duration (ms) before automatically committing a user turn.
pub const DEFAULT_SILENCE_END_MS: u32 = 600;
/// Pre-roll buffer duration (ms) retained ahead of speech onset so initial consonants are kept.
pub const DEFAULT_PRE_ROLL_MS: u32 = 160;
/// Upper bound on buffered audio per single user turn (seconds) to keep memory bounded.
pub const MAX_TURN_AUDIO_SECS: usize = 30;

fn default_sample_rate_in() -> u32 {
    DEFAULT_SAMPLE_RATE_IN
}
fn default_sample_rate_out() -> u32 {
    DEFAULT_SAMPLE_RATE_OUT
}
fn default_chunk_ms() -> u32 {
    DEFAULT_CHUNK_MS
}
fn default_vad_energy_threshold() -> f32 {
    DEFAULT_VAD_ENERGY_THRESHOLD
}
fn default_silence_end_ms() -> u32 {
    DEFAULT_SILENCE_END_MS
}
fn default_barge_in_enabled() -> bool {
    true
}
fn default_duplex_model() -> String {
    "default".to_string()
}

/// Configuration for a full-duplex real-time voice session.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DuplexConfig {
    #[serde(default = "default_sample_rate_in")]
    pub sample_rate_in: u32,
    #[serde(default = "default_sample_rate_out")]
    pub sample_rate_out: u32,
    #[serde(default = "default_chunk_ms")]
    pub chunk_ms: u32,
    #[serde(default = "default_vad_energy_threshold")]
    pub vad_energy_threshold: f32,
    #[serde(default = "default_silence_end_ms")]
    pub silence_end_ms: u32,
    #[serde(default = "default_barge_in_enabled")]
    pub barge_in_enabled: bool,
    #[serde(default)]
    pub voice: Option<String>,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default = "default_duplex_model")]
    pub model: String,
}

impl Default for DuplexConfig {
    fn default() -> Self {
        Self {
            sample_rate_in: DEFAULT_SAMPLE_RATE_IN,
            sample_rate_out: DEFAULT_SAMPLE_RATE_OUT,
            chunk_ms: DEFAULT_CHUNK_MS,
            vad_energy_threshold: DEFAULT_VAD_ENERGY_THRESHOLD,
            silence_end_ms: DEFAULT_SILENCE_END_MS,
            barge_in_enabled: true,
            voice: None,
            instructions: None,
            model: default_duplex_model(),
        }
    }
}

impl DuplexConfig {
    /// Number of mono input samples corresponding to `chunk_ms`.
    pub fn chunk_samples_in(&self) -> usize {
        ((u64::from(self.sample_rate_in) * u64::from(self.chunk_ms)) / 1000).max(1) as usize
    }

    /// Number of mono output samples corresponding to `chunk_ms`.
    pub fn chunk_samples_out(&self) -> usize {
        ((u64::from(self.sample_rate_out) * u64::from(self.chunk_ms)) / 1000).max(1) as usize
    }

    /// Number of mono 16kHz samples of consecutive silence required to end a user turn.
    pub fn silence_end_samples(&self) -> usize {
        ((u64::from(DEFAULT_SAMPLE_RATE_IN) * u64::from(self.silence_end_ms)) / 1000).max(1)
            as usize
    }

    /// Analysis frame length (20ms at 16kHz = 320 samples) used by the energy VAD.
    pub fn vad_frame_samples(&self) -> usize {
        (DEFAULT_SAMPLE_RATE_IN as usize / 50).max(1)
    }

    /// Pre-roll ring buffer capacity in 16kHz samples.
    pub fn pre_roll_samples(&self) -> usize {
        ((u64::from(DEFAULT_SAMPLE_RATE_IN) * u64::from(DEFAULT_PRE_ROLL_MS)) / 1000).max(1) as usize
    }
}

/// Actions emitted by a [`FullDuplexSession`] in response to incoming audio or turn events.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum DuplexAction {
    /// Channel is idle; neither user nor assistant is speaking.
    Silence,
    /// Session is actively listening to user speech without emitting an assistant response yet.
    Listen,
    /// Short conversational backchannel (e.g. `"mm-hmm"`, `"got it"`).
    Backchannel(String),
    /// Incremental assistant speech output (text delta and/or 24kHz mono PCM audio).
    Speak {
        text_delta: String,
        pcm24k: Vec<f32>,
    },
    /// Incremental or final user speech transcription.
    TranscriptDelta { text: String, is_final: bool },
    /// VAD detected the start of user speech.
    SpeechStarted,
    /// VAD detected the end of user speech.
    SpeechStopped,
    /// Model requested tool execution or external query delegation.
    Delegation { tool_or_query: String },
    /// Current turn or cancelled assistant response completed.
    TurnEnd,
}

/// Uniform interface for full-duplex speech-to-speech sessions.
///
/// Implemented by [`CascadedDuplexSession`] (works with any loaded [`Hanzo`] engine) and
/// designed for native duplex models such as `Llada3Live`, `MiniCpmO5`, and `Qwen3Omni`.
pub trait FullDuplexSession: Send {
    fn config(&self) -> &DuplexConfig;
    fn update_config(&mut self, cfg: DuplexConfig);
    fn push_audio_16k(&mut self, pcm16k: &[f32]) -> Result<Vec<DuplexAction>>;
    fn commit_turn(&mut self) -> Result<Vec<DuplexAction>>;
    fn cancel_response(&mut self) -> Vec<DuplexAction>;
    fn reset(&mut self);
}

/// Factory hook for registering native [`FullDuplexSession`] implementations
/// (e.g. `Llada3Live`, `MiniCpmO5`, `Qwen3Omni`) with the realtime server.
pub type DuplexSessionFactory =
    Arc<dyn Fn(DuplexConfig) -> Box<dyn FullDuplexSession> + Send + Sync>;

/// Identify whether a model ID matches a known native full-duplex architecture family.
pub fn detect_native_duplex_family(model_id: &str) -> Option<&'static str> {
    let lower = model_id.to_ascii_lowercase();
    if lower.contains("llada3-live")
        || lower.contains("llada3_live")
        || lower.contains("llada-3-live")
    {
        return Some("llada3_live");
    }
    if lower.contains("minicpm-o")
        || lower.contains("minicpm_o")
        || lower.contains("minicpmo5")
        || lower.contains("minicpm-o5")
    {
        return Some("minicpm_o5");
    }
    if lower.contains("qwen3-omni")
        || lower.contains("qwen3_omni")
        || lower.contains("zen-omni")
        || lower.contains("zen_omni")
    {
        return Some("qwen3_omni");
    }
    None
}

/// Convert signed 16-bit little-endian PCM bytes into normalized `[-1.0, 1.0]` `f32` samples.
///
/// Any trailing odd byte is ignored rather than panicking.
pub fn pcm16_le_to_f32(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for chunk in bytes.chunks_exact(2) {
        let sample = i16::from_le_bytes([chunk[0], chunk[1]]);
        out.push(f32::from(sample) / 32768.0);
    }
    out
}

/// Convert normalized `[-1.0, 1.0]` `f32` samples into signed 16-bit little-endian PCM bytes.
#[allow(clippy::cast_possible_truncation)]
pub fn f32_to_pcm16_le(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &sample in samples {
        let clamped = sample.clamp(-1.0, 1.0);
        let scaled = (clamped * 32767.0).round() as i16;
        out.extend_from_slice(&scaled.to_le_bytes());
    }
    out
}

/// Compute root-mean-square (RMS) energy of a PCM frame.
#[allow(clippy::cast_precision_loss)]
pub fn rms_energy(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}

/// Fast zero-latency linear resampler suitable for small real-time PCM frames.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
pub fn resample_linear(samples: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if samples.is_empty() || from_rate == 0 || to_rate == 0 {
        return Vec::new();
    }
    if from_rate == to_rate {
        return samples.to_vec();
    }
    let ratio = f64::from(to_rate) / f64::from(from_rate);
    let out_len = ((samples.len() as f64) * ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    let last_idx = samples.len() - 1;
    for i in 0..out_len {
        let src_pos = (i as f64) / ratio;
        let idx = (src_pos.floor() as usize).min(last_idx);
        let next = (idx + 1).min(last_idx);
        let frac = (src_pos - idx as f64).clamp(0.0, 1.0) as f32;
        out.push(samples[idx] * (1.0 - frac) + samples[next] * frac);
    }
    out
}

/// Resample mono PCM using Blackman-Harris sinc interpolation for longer buffers (`>= 256`
/// samples) and zero-latency linear interpolation for short real-time frames.
pub fn resample_audio(samples: &[f32], from_rate: u32, to_rate: u32) -> Result<Vec<f32>> {
    if samples.is_empty() || from_rate == 0 || to_rate == 0 {
        return Ok(Vec::new());
    }
    if from_rate == to_rate {
        return Ok(samples.to_vec());
    }
    if samples.len() >= 256 {
        super::utils::resample(samples, from_rate, to_rate).map_err(|e| anyhow!("{e}"))
    } else {
        Ok(resample_linear(samples, from_rate, to_rate))
    }
}

/// Resample mono 24kHz PCM down to 16kHz.
pub fn resample_24k_to_16k(samples: &[f32]) -> Result<Vec<f32>> {
    resample_audio(samples, DEFAULT_SAMPLE_RATE_OUT, DEFAULT_SAMPLE_RATE_IN)
}

/// Resample mono 16kHz PCM up to 24kHz.
pub fn resample_16k_to_24k(samples: &[f32]) -> Result<Vec<f32>> {
    resample_audio(samples, DEFAULT_SAMPLE_RATE_IN, DEFAULT_SAMPLE_RATE_OUT)
}

/// Fixed-capacity ring buffer for incremental PCM frame retention (pre-roll).
#[derive(Clone, Debug)]
pub struct PcmRingBuffer {
    buf: VecDeque<f32>,
    capacity: usize,
}

impl PcmRingBuffer {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            buf: VecDeque::with_capacity(cap),
            capacity: cap,
        }
    }

    pub fn push_slice(&mut self, samples: &[f32]) {
        if samples.len() >= self.capacity {
            self.buf.clear();
            let start = samples.len() - self.capacity;
            self.buf.extend(samples[start..].iter().copied());
            return;
        }
        let overflow = (self.buf.len() + samples.len()).saturating_sub(self.capacity);
        for _ in 0..overflow {
            self.buf.pop_front();
        }
        self.buf.extend(samples.iter().copied());
    }

    pub fn drain_all(&mut self) -> Vec<f32> {
        self.buf.drain(..).collect()
    }

    pub fn resize_capacity(&mut self, new_capacity: usize) {
        let cap = new_capacity.max(1);
        self.capacity = cap;
        while self.buf.len() > cap {
            self.buf.pop_front();
        }
    }

    pub fn len(&self) -> usize {
        self.buf.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn clear(&mut self) {
        self.buf.clear();
    }
}

/// Energy-VAD + instant barge-in + ring-buffer cascaded implementation of [`FullDuplexSession`].
///
/// Works standalone (pure VAD / turn-taking / barge-in state machine) or attached to any loaded
/// [`Hanzo`] engine for full ASR -> LLM -> streaming TTS (or text-only fallback).
pub struct CascadedDuplexSession {
    config: DuplexConfig,
    engine: Option<Arc<Hanzo>>,
    pre_roll: PcmRingBuffer,
    turn_audio: Vec<f32>,
    last_committed_audio: Vec<f32>,
    pending_text: Option<String>,
    history: Vec<(String, String)>,
    vad_active: bool,
    assistant_speaking: bool,
    barge_in_count: u64,
    silence_samples: usize,
    speech_samples: usize,
    total_audio_samples: u64,
    cancel_flag: Arc<AtomicBool>,
}

impl CascadedDuplexSession {
    /// Create a standalone cascaded duplex session (no attached engine).
    pub fn new(config: DuplexConfig) -> Self {
        let pre_roll = PcmRingBuffer::new(config.pre_roll_samples());
        Self {
            config,
            engine: None,
            pre_roll,
            turn_audio: Vec::new(),
            last_committed_audio: Vec::new(),
            pending_text: None,
            history: Vec::new(),
            vad_active: false,
            assistant_speaking: false,
            barge_in_count: 0,
            silence_samples: 0,
            speech_samples: 0,
            total_audio_samples: 0,
            cancel_flag: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Create a cascaded duplex session backed by a live [`Hanzo`] engine.
    pub fn with_engine(config: DuplexConfig, engine: Arc<Hanzo>) -> Self {
        let mut session = Self::new(config);
        session.engine = Some(engine);
        session
    }

    pub fn is_user_speaking(&self) -> bool {
        self.vad_active
    }

    pub fn is_assistant_speaking(&self) -> bool {
        self.assistant_speaking
    }

    /// Mark whether the assistant is actively streaming a response.
    /// Entering the speaking state clears any prior cancellation flag.
    pub fn set_assistant_speaking(&mut self, speaking: bool) {
        self.assistant_speaking = speaking;
        if speaking {
            self.cancel_flag.store(false, Ordering::SeqCst);
        }
    }

    pub fn cancel_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel_flag)
    }

    pub fn barge_in_count(&self) -> u64 {
        self.barge_in_count
    }

    /// Total elapsed input audio timeline in milliseconds (at 16kHz).
    pub fn audio_position_ms(&self) -> u64 {
        (self.total_audio_samples * 1000) / u64::from(DEFAULT_SAMPLE_RATE_IN)
    }

    pub fn buffered_turn_samples(&self) -> usize {
        self.turn_audio.len()
    }

    /// Clear buffered input audio without resetting conversation history.
    pub fn clear_input_buffer(&mut self) {
        self.pre_roll.clear();
        self.turn_audio.clear();
        self.vad_active = false;
        self.silence_samples = 0;
        self.speech_samples = 0;
    }

    /// Take the 16kHz PCM audio captured by the most recent committed turn.
    pub fn take_committed_audio(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.last_committed_audio)
    }

    /// Queue a text message for hybrid text+voice turns.
    pub fn push_user_text(&mut self, text: impl Into<String>) {
        self.pending_text = Some(text.into());
    }

    /// Append an assistant response to conversation history.
    pub fn record_assistant_text(&mut self, text: impl Into<String>) {
        let text = text.into();
        if !text.trim().is_empty() {
            self.history.push(("assistant".to_string(), text));
        }
    }

    /// Append a user turn to conversation history.
    pub fn record_user_text(&mut self, text: impl Into<String>) {
        let text = text.into();
        if !text.trim().is_empty() {
            self.history.push(("user".to_string(), text));
        }
    }

    pub fn conversation_history(&self) -> &[(String, String)] {
        &self.history
    }

    pub fn has_engine(&self) -> bool {
        self.engine.is_some()
    }

    pub fn engine(&self) -> Option<Arc<Hanzo>> {
        self.engine.clone()
    }

    fn push_turn_samples(&mut self, frame: &[f32]) {
        let max_samples = MAX_TURN_AUDIO_SECS * (DEFAULT_SAMPLE_RATE_IN as usize);
        if self.turn_audio.len() >= max_samples {
            return;
        }
        let take = frame.len().min(max_samples - self.turn_audio.len());
        self.turn_audio.extend_from_slice(&frame[..take]);
    }
}

impl FullDuplexSession for CascadedDuplexSession {
    fn config(&self) -> &DuplexConfig {
        &self.config
    }

    fn update_config(&mut self, cfg: DuplexConfig) {
        self.pre_roll.resize_capacity(cfg.pre_roll_samples());
        self.config = cfg;
    }

    fn push_audio_16k(&mut self, pcm16k: &[f32]) -> Result<Vec<DuplexAction>> {
        if pcm16k.is_empty() {
            return Ok(vec![if self.vad_active {
                DuplexAction::Listen
            } else {
                DuplexAction::Silence
            }]);
        }

        let frame_size = self.config.vad_frame_samples();
        let silence_limit = self.config.silence_end_samples();
        let mut actions = Vec::new();

        for frame in pcm16k.chunks(frame_size) {
            self.total_audio_samples += frame.len() as u64;
            let is_speech = rms_energy(frame) >= self.config.vad_energy_threshold;

            if is_speech {
                self.silence_samples = 0;
                if !self.vad_active {
                    self.vad_active = true;
                    if self.turn_audio.is_empty() {
                        let pre = self.pre_roll.drain_all();
                        self.push_turn_samples(&pre);
                    }
                    actions.push(DuplexAction::SpeechStarted);

                    if self.assistant_speaking && self.config.barge_in_enabled {
                        self.barge_in_count += 1;
                        let cancel_actions = self.cancel_response();
                        actions.extend(cancel_actions);
                    }
                }
                self.push_turn_samples(frame);
                self.speech_samples += frame.len();
            } else if self.vad_active {
                self.push_turn_samples(frame);
                self.silence_samples += frame.len();
                if self.silence_samples >= silence_limit {
                    self.vad_active = false;
                    self.silence_samples = 0;
                    actions.push(DuplexAction::SpeechStopped);
                    actions.extend(self.commit_turn()?);
                }
            } else {
                self.pre_roll.push_slice(frame);
            }
        }

        if actions.is_empty() {
            actions.push(if self.vad_active {
                DuplexAction::Listen
            } else {
                DuplexAction::Silence
            });
        }
        Ok(actions)
    }

    fn commit_turn(&mut self) -> Result<Vec<DuplexAction>> {
        self.vad_active = false;
        self.silence_samples = 0;
        self.speech_samples = 0;

        let audio = std::mem::take(&mut self.turn_audio);
        let text_override = self.pending_text.take();
        if audio.is_empty() && text_override.is_none() {
            return Ok(Vec::new());
        }
        self.last_committed_audio = audio.clone();

        if let Some(engine) = self.engine.clone() {
            self.cancel_flag.store(false, Ordering::SeqCst);
            self.assistant_speaking = true;
            let res = run_cascaded_turn_blocking(
                engine,
                self.config.clone(),
                self.history.clone(),
                audio,
                text_override,
                Arc::clone(&self.cancel_flag),
            );
            self.assistant_speaking = false;
            let (user_text, assistant_text, actions) = res?;
            self.record_user_text(user_text);
            self.record_assistant_text(assistant_text);
            return Ok(actions);
        }

        let mut actions = Vec::new();
        if let Some(text) = text_override {
            self.record_user_text(&text);
            actions.push(DuplexAction::TranscriptDelta {
                text,
                is_final: true,
            });
        }
        actions.push(DuplexAction::TurnEnd);
        Ok(actions)
    }

    fn cancel_response(&mut self) -> Vec<DuplexAction> {
        self.cancel_flag.store(true, Ordering::SeqCst);
        if self.assistant_speaking {
            self.assistant_speaking = false;
            vec![DuplexAction::TurnEnd]
        } else {
            Vec::new()
        }
    }

    fn reset(&mut self) {
        self.pre_roll.clear();
        self.turn_audio.clear();
        self.last_committed_audio.clear();
        self.pending_text = None;
        self.history.clear();
        self.vad_active = false;
        self.assistant_speaking = false;
        self.barge_in_count = 0;
        self.silence_samples = 0;
        self.speech_samples = 0;
        self.total_audio_samples = 0;
        self.cancel_flag.store(false, Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_wave(freq_hz: f32, amp: f32, sample_rate: u32, duration_ms: u32) -> Vec<f32> {
        let n = ((u64::from(sample_rate) * u64::from(duration_ms)) / 1000) as usize;
        let sr = sample_rate as f32;
        (0..n)
            .map(|i| (2.0 * std::f32::consts::PI * freq_hz * (i as f32) / sr).sin() * amp)
            .collect()
    }

    fn silence(sample_rate: u32, duration_ms: u32) -> Vec<f32> {
        let n = ((u64::from(sample_rate) * u64::from(duration_ms)) / 1000) as usize;
        vec![0.0; n]
    }

    #[test]
    fn duplex_config_defaults_and_geometry() {
        let cfg = DuplexConfig::default();
        assert_eq!(cfg.sample_rate_in, 16_000);
        assert_eq!(cfg.sample_rate_out, 24_000);
        assert_eq!(cfg.chunk_ms, 400);
        assert!(cfg.barge_in_enabled);
        assert_eq!(cfg.chunk_samples_in(), 6_400);
        assert_eq!(cfg.chunk_samples_out(), 9_600);
        assert_eq!(cfg.silence_end_samples(), 9_600);

        let json = serde_json::to_string(&cfg).unwrap();
        let back: DuplexConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back, cfg);
    }

    #[test]
    fn pcm16_and_resampling_helpers_round_trip() {
        let orig = vec![-1.0f32, -0.5, 0.0, 0.25, 0.5, 0.99];
        let bytes = f32_to_pcm16_le(&orig);
        assert_eq!(bytes.len(), orig.len() * 2);
        let decoded = pcm16_le_to_f32(&bytes);
        assert_eq!(decoded.len(), orig.len());
        for (a, b) in orig.iter().zip(decoded.iter()) {
            assert!((a - b).abs() < 1e-3, "mismatch: {a} vs {b}");
        }

        // Trailing odd byte is ignored safely.
        let mut odd = bytes.clone();
        odd.push(0xAA);
        assert_eq!(pcm16_le_to_f32(&odd).len(), orig.len());

        // 24kHz -> 16kHz -> 24kHz length ratios match expected 2/3 and 3/2 (with rubato sinc slack).
        let wave24 = sine_wave(440.0, 0.4, 24_000, 200);
        let down16 = resample_24k_to_16k(&wave24).unwrap();
        let expected_16 = (wave24.len() * 2) / 3;
        assert!((down16.len() as i64 - expected_16 as i64).abs() < 512);

        let up24 = resample_16k_to_24k(&down16).unwrap();
        let expected_24 = (down16.len() * 3) / 2;
        assert!((up24.len() as i64 - expected_24 as i64).abs() < 512);

        // Short real-time frame uses linear fallback with exact length ratios.
        let short24 = sine_wave(440.0, 0.5, 24_000, 5);
        assert_eq!(short24.len(), 120);
        let short16 = resample_24k_to_16k(&short24).unwrap();
        assert_eq!(short16.len(), 80);
        let short24_back = resample_16k_to_24k(&short16).unwrap();
        assert_eq!(short24_back.len(), 120);
    }

    #[test]
    fn vad_speech_start_silence_commit_and_reset() {
        let cfg = DuplexConfig {
            vad_energy_threshold: 0.02,
            silence_end_ms: 200,
            ..DuplexConfig::default()
        };
        let mut session = CascadedDuplexSession::new(cfg);

        let actions = session.push_audio_16k(&silence(16_000, 100)).unwrap();
        assert_eq!(actions, vec![DuplexAction::Silence]);
        assert!(!session.is_user_speaking());

        let speech = sine_wave(300.0, 0.25, 16_000, 120);
        let actions = session.push_audio_16k(&speech).unwrap();
        assert_eq!(actions, vec![DuplexAction::SpeechStarted]);
        assert!(session.is_user_speaking());
        assert!(session.buffered_turn_samples() > speech.len());

        let actions = session.push_audio_16k(&speech).unwrap();
        assert_eq!(actions, vec![DuplexAction::Listen]);

        let actions = session.push_audio_16k(&silence(16_000, 240)).unwrap();
        assert_eq!(
            actions,
            vec![DuplexAction::SpeechStopped, DuplexAction::TurnEnd]
        );
        assert!(!session.is_user_speaking());
        assert!(!session.take_committed_audio().is_empty());

        session.push_user_text("hello");
        session.set_assistant_speaking(true);
        session.reset();
        assert!(!session.is_user_speaking());
        assert!(!session.is_assistant_speaking());
        assert_eq!(session.buffered_turn_samples(), 0);
        assert_eq!(session.audio_position_ms(), 0);
        assert!(session.conversation_history().is_empty());
    }

    #[test]
    fn barge_in_cancels_active_assistant_response_immediately() {
        let cfg = DuplexConfig {
            vad_energy_threshold: 0.02,
            barge_in_enabled: true,
            ..DuplexConfig::default()
        };
        let mut session = CascadedDuplexSession::new(cfg);
        let cancel_flag = session.cancel_flag();

        session.set_assistant_speaking(true);
        assert!(session.is_assistant_speaking());
        assert!(!cancel_flag.load(Ordering::SeqCst));

        let speech = sine_wave(400.0, 0.3, 16_000, 60);
        let actions = session.push_audio_16k(&speech).unwrap();
        assert_eq!(
            actions,
            vec![DuplexAction::SpeechStarted, DuplexAction::TurnEnd]
        );
        assert!(session.is_user_speaking());
        assert!(!session.is_assistant_speaking());
        assert!(cancel_flag.load(Ordering::SeqCst));
        assert_eq!(session.barge_in_count(), 1);

        session.reset();
        let mut no_barge = session.config().clone();
        no_barge.barge_in_enabled = false;
        session.update_config(no_barge);
        session.set_assistant_speaking(true);
        let actions = session.push_audio_16k(&speech).unwrap();
        assert_eq!(actions, vec![DuplexAction::SpeechStarted]);
        assert!(session.is_assistant_speaking());
        assert_eq!(session.barge_in_count(), 0);

        assert_eq!(session.cancel_response(), vec![DuplexAction::TurnEnd]);
        assert!(!session.is_assistant_speaking());
        assert!(session.cancel_response().is_empty());
    }

    #[test]
    fn native_duplex_family_detection() {
        assert_eq!(
            detect_native_duplex_family("zenlm/llada3-live-8b"),
            Some("llada3_live")
        );
        assert_eq!(
            detect_native_duplex_family("openbmb/MiniCPM-o-5"),
            Some("minicpm_o5")
        );
        assert_eq!(
            detect_native_duplex_family("Qwen/Qwen3-Omni-7B"),
            Some("qwen3_omni")
        );
        assert_eq!(detect_native_duplex_family("zenlm/zen7-35b-a3b"), None);
    }
}
