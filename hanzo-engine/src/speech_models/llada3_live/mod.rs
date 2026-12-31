//! Native `inclusionAI/LLaDA3.0-Live` (Apache-2.0) 400 ms TDM full-duplex speech-to-speech model.
//!
//! Architecture overview:
//! - [`audio_encoder::Llada3AudioEncoder`]: Streaming 400 ms Whisper-mel + 32L AuT Conv2d/Transformer
//!   encoder with 8-chunk sliding left-context ring buffer (reusing `qwen3_asr::Qwen3AsrAudioEncoder`).
//! - [`thinker::Llada3BailingMoe3Thinker`]: 24L BailingMoE3 hybrid backbone (`layer_group_size = 4`:
//!   3 KDA gated linear-attention recurrent layers + 1 MLA compressed-KV full-attention layer)
//!   with Top-8/128 `noaux_tc` routed MoE + 1 shared expert and constant-memory KDA + compressed MLA caches.
//! - [`duplex::Llada3LiveModel`] & [`duplex::Llada3DuplexSession`]: Reuses `qwen3_tts::{Talker,
//!   CodePredictor, CodecDecoder, ChunkedCodecStreamer}` with the 400 ms TDM duplex state machine
//!   (`Silence`, `Response`, `Backchannel`, `Listen`, `TurnEos`, `ImEnd`, `<delegation>` parsing,
//!   instant barge-in, and full `reset()`).

pub mod audio_encoder;
pub mod config;
pub mod duplex;
pub mod thinker;

#[cfg(test)]
mod tests;

pub use audio_encoder::{Llada3AudioEncoder, Llada3AudioStreamState};
pub use config::{
    Llada3AudioConfig, Llada3BailingMoe3Config, Llada3ComponentPaths, Llada3DuplexConfig,
    Llada3DuplexControlIds, Llada3DuplexProtocol, Llada3FeatureExtractorConfig,
    Llada3LiveManifestConfig, Llada3LiveTalkerConfig, Llada3LiveThinkerRootConfig,
    Llada3MtpConfig, Llada3RopeParameters, Llada3SelfSpecConfig, Llada3SpeakerEntry,
    Llada3TalkerBackboneConfig, Llada3ThinkerConfig,
};
pub use duplex::{
    DelegationParser, DuplexControlToken, DuplexPhase, Llada3DuplexSession, Llada3LiveModel,
    Llada3StepInput, Llada3StepOutput,
};
pub use thinker::{
    KdaLayerState, Llada3BailingMoe3Thinker, MlaLayerCache, ThinkerLayerCache, ThinkerStreamCache,
};

/// Resolved subdirectory file layout for a local or HF-cached `inclusionAI/LLaDA3.0-Live` repo.
#[derive(Clone, Debug)]
pub struct Llada3LivePaths {
    pub thinker_config: std::path::PathBuf,
    pub thinker_weights: Vec<std::path::PathBuf>,
    pub talker_config: std::path::PathBuf,
    pub talker_weights: Vec<std::path::PathBuf>,
    pub codec_weights: Vec<std::path::PathBuf>,
}

/// Parse the top-level manifest `config.json` (if present) and return `(thinker_subdir, talker_subdir)`.
pub fn resolve_component_subdirs(manifest_json: &str) -> (String, String) {
    if let Ok(manifest) = serde_json::from_str::<Llada3LiveManifestConfig>(manifest_json) {
        let thinker = manifest
            .component_paths
            .thinker
            .trim_matches('/')
            .to_string();
        let talker = manifest
            .component_paths
            .talker
            .trim_matches('/')
            .to_string();
        return (
            if thinker.is_empty() {
                "thinker".to_string()
            } else {
                thinker
            },
            if talker.is_empty() {
                "talker".to_string()
            } else {
                talker
            },
        );
    }
    ("thinker".to_string(), "talker".to_string())
}
