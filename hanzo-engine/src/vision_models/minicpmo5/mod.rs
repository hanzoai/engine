#![allow(dead_code)]

//! Native `openbmb/MiniCPM-o-5_5` (Apache-2.0, 1.0 s TDM full-duplex omni) implementation.
//!
//! Architecture:
//! - [`config`]: Exact serde config structs for `openbmb/MiniCPM-o-5_5/config.json` (Qwen3.5-MoE
//!   40L 3:1 hybrid text backbone, 24L Whisper-medium APM, 20L Llama streaming TTS, and 1.0 s TDM
//!   `DuplexSlotProtocol`).
//! - [`apm`]: Pure-Rust 80-bin Whisper log-mel spectrogram, 1.0 s (`16,000`-sample @ 16 kHz)
//!   streaming unit chunker, `MiniCpmWhisperEncoder` with `audio_pool_step = 5` pooling, and
//!   `AudioProjector`.
//! - [`tts`]: Incremental KV-cached `MiniCpmTts` Llama audio-token decoder and streaming 24 kHz
//!   PCM16 `Token2Wav` synthesizer.
//! - [`duplex`]: `MiniCpmO5DuplexSession` implementing the 1.0 s TDM `[audio_unit] -> [optional
//!   vision_unit] -> [listen | speak(text + tts)]` loop with instant barge-in cancellation and
//!   session reset.

pub mod apm;
pub mod config;
pub mod duplex;
pub mod tts;

#[cfg(test)]
mod tests;

#[allow(unused_imports)]
pub use apm::{
    pcm16_to_f32, whisper_log_mel, AudioProjector, AudioUnitChunker, MiniCpmAudioFrontend,
    MiniCpmWhisperEncoder, WHISPER_HOP_LENGTH, WHISPER_N_FFT, WHISPER_SAMPLE_RATE_HZ,
};
#[allow(unused_imports)]
pub use config::{
    DuplexSlotProtocol, MiniCpmAudioConfig, MiniCpmO5Config, MiniCpmRopeParameters,
    MiniCpmSliceConfig, MiniCpmTtsConfig, MiniCpmVisionConfig,
};
#[allow(unused_imports)]
pub use duplex::{
    DuplexSessionState, DuplexSlotDecision, DuplexSlotInput, DuplexSlotOutput,
    MiniCpmO5DuplexSession,
};
#[allow(unused_imports)]
pub use tts::{
    MiniCpmTts, Token2Wav, Token2WavConfig, Token2WavStreamState, TOKEN2WAV_SAMPLE_RATE_HZ,
};
