pub mod backend;
mod bs1770;
pub mod catalog;
mod dia;
pub mod duplex;
pub mod duplex_bridge;
pub mod llada3_live;
pub mod pcm_stream;
pub mod qwen3_asr;
pub mod qwen3_tts;
pub mod utils;
pub mod whisper;

use std::{str::FromStr, sync::Arc};

pub use backend::{
    resolve_speech_dispatch, CatalogSpeechAdapter, ChatterboxOnnxConfig, CohereTranscribeConfig,
    KokoroConfig, LuxTtsConfig, ParakeetTdtConfig, SpeechBackend, SpeechDispatchRoute,
    StreamingPcmChunker, TinyAsrStreamConfig, TinyAsrTzfHeader, VocosConfig,
};
pub use catalog::{
    lookup_speech_catalog, recommend_speech_stack, speech_catalog_for_task,
    speech_catalog_for_task_strict, strict_permissive_speech_catalog, HardwareProfile,
    SpeechBackendKind, SpeechCapabilities, SpeechCatalogEntry, SpeechLicense, SpeechQuantProfile,
    SpeechStackRecommendation, SpeechTask, SOTA_SPEECH_CATALOG,
};
pub use dia::{DiaConfig, DiaPipeline};
pub use duplex_bridge::{
    plan_duplex_route, route_pcm16_frame_into_session, DuplexRouteMode, DuplexRoutePlan,
};
pub use duplex::{
    detect_native_duplex_family, f32_to_pcm16_le, pcm16_le_to_f32, resample_16k_to_24k,
    resample_24k_to_16k, resample_audio, resample_linear, resolve_cascaded_models, rms_energy,
    stream_chat_reply, synthesize_speech_stream, transcribe_pcm, CascadedDuplexSession,
    CascadedModels, DuplexAction, DuplexConfig, DuplexSessionFactory, FullDuplexSession,
    PcmRingBuffer, DEFAULT_CHUNK_MS, DEFAULT_SAMPLE_RATE_IN, DEFAULT_SAMPLE_RATE_OUT,
    DEFAULT_SILENCE_END_MS, DEFAULT_VAD_ENERGY_THRESHOLD,
};
pub use llada3_live::{
    DuplexControlToken, DuplexPhase, Llada3DuplexSession, Llada3LiveManifestConfig,
    Llada3LiveModel, Llada3LiveTalkerConfig, Llada3LiveThinkerRootConfig, Llada3StepInput,
    Llada3StepOutput,
};
pub use pcm_stream::{
    decode_pcm16_le, encode_pcm16_le_soft_clipped, f32_to_pcm16_sample, pcm16_sample_to_f32,
    soft_clip_sample, PcmChunk, PcmStreamConfig, PcmStreamFramer, PcmStreamTelemetry,
    DEFAULT_FIRST_CHUNK_BYTES, DEFAULT_SOFT_CLIP_KNEE, DEFAULT_STEADY_CHUNK_BYTES,
    HEADER_PCM_CHANNELS, HEADER_PCM_FIRST_CHUNK_BYTES, HEADER_PCM_FIRST_CHUNK_MS,
    HEADER_PCM_SAMPLE_RATE, HEADER_PCM_TOTAL_FRAMES, PCM16_BYTES_PER_SAMPLE,
};
pub use qwen3_asr::{Qwen3AsrConfig, Qwen3AsrModel, Qwen3AsrPipeline};
pub use qwen3_tts::{CodecConfig as Qwen3TtsCodecConfig, Qwen3TtsConfig, Qwen3TtsPipeline};
use serde::{Deserialize, Serialize};

/// Audio-understanding (speech -> text) model families. Distinct from
/// [`SpeechLoaderType`], which covers speech *generation* (text -> PCM): ASR
/// emits token logits through the LM, not a waveform.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
pub enum AsrLoaderType {
    #[serde(rename = "qwen3_asr")]
    Qwen3Asr,
}

impl std::fmt::Display for AsrLoaderType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Qwen3Asr => f.write_str("qwen3_asr"),
        }
    }
}

impl FromStr for AsrLoaderType {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "qwen3_asr" | "qwen3-asr" | "zen3_asr" | "zen3-asr" => Ok(Self::Qwen3Asr),
            a => Err(format!(
                "Unknown ASR architecture `{a}`. Possible architectures: `qwen3_asr`."
            )),
        }
    }
}

impl AsrLoaderType {
    /// Auto-detect an ASR loader type from a config.json string. Gated on the
    /// `model_type`/`architectures` name so a Qwen3-Omni/VL config (which also
    /// nests an audio+text config) is never mis-routed here; the shape must also
    /// parse as a `Qwen3AsrConfig`. Extend this when adding new ASR pipelines.
    pub fn auto_detect_from_config(config: &str) -> Option<Self> {
        let v: serde_json::Value = serde_json::from_str(config).ok()?;
        let mt = v.get("model_type").and_then(|m| m.as_str());
        let name_signal = matches!(
            mt,
            Some("qwen3_asr" | "qwen3-asr" | "zen3_asr" | "zen3-asr")
        ) || v
            .get("architectures")
            .and_then(|a| a.as_array())
            .is_some_and(|arr| {
                arr.iter().filter_map(|x| x.as_str()).any(|n| {
                    n.contains("Qwen3ASR")
                        || n.contains("Qwen3Asr")
                        || n.contains("Zen3ASR")
                        || n.contains("Zen3Asr")
                })
            });
        if name_signal && serde_json::from_str::<Qwen3AsrConfig>(config).is_ok() {
            return Some(Self::Qwen3Asr);
        }
        None
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
pub enum SpeechLoaderType {
    #[serde(rename = "dia")]
    Dia,
    #[serde(rename = "qwen3_tts")]
    Qwen3Tts,
    /// ACE-Step: text/tag prompt -> song (UMT5 encoder + DiT flow-match + DCAE + vocoder).
    #[serde(rename = "ace_step")]
    AceStep,
    /// `inclusionAI/LLaDA3.0-Live`: 400 ms TDM full-duplex speech-to-speech (Thinker + Talker + Code2Wav).
    #[serde(rename = "llada3_live")]
    Llada3Live,
}

impl std::fmt::Display for SpeechLoaderType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Dia => f.write_str("dia"),
            Self::Qwen3Tts => f.write_str("qwen3_tts"),
            Self::AceStep => f.write_str("ace_step"),
            Self::Llada3Live => f.write_str("llada3_live"),
        }
    }
}

impl FromStr for SpeechLoaderType {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "dia" => Ok(Self::Dia),
            "qwen3_tts" | "qwen3-tts" | "zen3_tts" | "zen3-tts" => Ok(Self::Qwen3Tts),
            "ace_step" | "ace-step" | "acestep" | "zen-musician" | "zen_musician"
            | "zen3-musician" => Ok(Self::AceStep),
            "llada3_live" | "llada3-live" | "llada3.0-live" | "llada-live" => {
                Ok(Self::Llada3Live)
            }
            a => Err(format!(
                "Unknown architecture `{a}`. Possible architectures: `dia`, `qwen3_tts`, `ace_step`, `llada3_live`."
            )),
        }
    }
}

impl SpeechLoaderType {
    /// Auto-detect speech loader type from a config.json string.
    /// Extend this when adding new speech pipelines.
    pub fn auto_detect_from_config(config: &str) -> Option<Self> {
        // ace_step is checked first: the DiT config names itself `ACEStepTransformer2DModel`.
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(config) {
            if v.get("_class_name").and_then(|m| m.as_str()) == Some("ACEStepTransformer2DModel") {
                return Some(Self::AceStep);
            }
            let mt = v.get("model_type").and_then(|m| m.as_str());
            let llada3_live_signal = v
                .get("model_name")
                .and_then(|m| m.as_str())
                .is_some_and(|n| n.eq_ignore_ascii_case("LLaDA3.0-Live"))
                || matches!(
                    mt,
                    Some("llada3_live" | "llada3_live_thinker" | "llada3_live_talker")
                )
                || v.get("architectures")
                    .and_then(|a| a.as_array())
                    .is_some_and(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_str())
                            .any(|n| n.contains("LLaDA3Live"))
                    });
            if llada3_live_signal {
                return Some(Self::Llada3Live);
            }
            let qwen3_tts_signal = matches!(
                mt,
                Some("qwen3_tts" | "qwen3-tts" | "zen3_tts" | "zen3-tts")
            ) || v
                .get("architectures")
                .and_then(|a| a.as_array())
                .is_some_and(|arr| {
                    arr.iter().filter_map(|x| x.as_str()).any(|n| {
                        n.contains("Qwen3TTS")
                            || n.contains("Qwen3Tts")
                            || n.contains("Zen3TTS")
                            || n.contains("Zen3Tts")
                    })
                });
            if qwen3_tts_signal {
                return Some(Self::Qwen3Tts);
            }
        }
        if serde_json::from_str::<Qwen3TtsConfig>(config).is_ok() {
            return Some(Self::Qwen3Tts);
        }
        if serde_json::from_str::<DiaConfig>(config).is_ok() {
            return Some(Self::Dia);
        }
        None
    }
}

/// Infer a [`SpeechLoaderType`] from a repository ID or local directory name when `--arch`
/// was omitted and `config.json` has not yet been downloaded.
pub fn infer_speech_loader_from_model_id(model_id: &str) -> Option<SpeechLoaderType> {
    let lower = model_id.to_ascii_lowercase();
    if lower.contains("llada3.0-live")
        || lower.contains("llada3-live")
        || lower.contains("llada3_live")
        || lower.contains("llada-live")
    {
        return Some(SpeechLoaderType::Llada3Live);
    }
    if lower.contains("qwen3-tts")
        || lower.contains("qwen3_tts")
        || lower.contains("zen3-tts")
        || lower.contains("zen3_tts")
    {
        return Some(SpeechLoaderType::Qwen3Tts);
    }
    if lower.contains("ace-step")
        || lower.contains("ace_step")
        || lower.contains("acestep")
        || lower.contains("zen-musician")
        || lower.contains("zen_musician")
        || lower.contains("zen3-musician")
    {
        return Some(SpeechLoaderType::AceStep);
    }
    if lower.ends_with("/dia")
        || lower.contains("dia-1.")
        || lower.contains("dia_1.")
        || lower.contains("/dia-")
    {
        return Some(SpeechLoaderType::Dia);
    }
    None
}

/// Infer an [`AsrLoaderType`] from a repository ID or local directory name.
pub fn infer_asr_loader_from_model_id(model_id: &str) -> Option<AsrLoaderType> {
    let lower = model_id.to_ascii_lowercase();
    if lower.contains("qwen3-asr")
        || lower.contains("qwen3_asr")
        || lower.contains("zen3-asr")
        || lower.contains("zen3_asr")
    {
        return Some(AsrLoaderType::Qwen3Asr);
    }
    None
}

#[derive(Clone, Copy, Debug)]
pub enum SpeechGenerationConfig {
    Dia {
        max_tokens: Option<usize>,
        cfg_scale: f32,
        temperature: f32,
        top_p: f32,
        top_k: Option<usize>,
    },
    Qwen3Tts {
        max_tokens: Option<usize>,
        temperature: f32,
        top_p: f32,
        top_k: Option<usize>,
    },
    /// ACE-Step music: `frames` is the DiT latent time dimension (44100/4096 ~= 10.77
    /// latent frames per second of stereo audio); `steps` is the flow-match sampler
    /// count; `guidance_scale` is APG classifier-free guidance.
    AceStep {
        frames: usize,
        steps: usize,
        guidance_scale: f64,
    },
    /// `inclusionAI/LLaDA3.0-Live` 400 ms TDM full-duplex speech-to-speech parameters.
    Llada3Live {
        max_tokens: Option<usize>,
        temperature: f32,
        top_p: f32,
        top_k: Option<usize>,
        chunk_ms: u32,
    },
}

/// Samples of stereo audio produced by one ACE-Step latent frame (DCAE f8 over a
/// mel with hop 512 at 44.1 kHz). `frames = round(seconds * 44100 / 4096)`.
pub const ACE_STEP_SAMPLES_PER_FRAME: usize = 4096;
/// ACE-Step output sample rate (Hz).
pub const ACE_STEP_SAMPLE_RATE: usize = 44100;

impl SpeechGenerationConfig {
    pub fn default(ty: SpeechLoaderType) -> Self {
        match ty {
            SpeechLoaderType::Dia => Self::Dia {
                max_tokens: None,
                cfg_scale: 3.,
                temperature: 1.3,
                top_p: 0.95,
                top_k: Some(35),
            },
            SpeechLoaderType::Qwen3Tts => Self::Qwen3Tts {
                max_tokens: Some(2048),
                temperature: 0.9,
                top_p: 1.0,
                top_k: Some(50),
            },
            // ~10 s clip, ACE-Step's recommended 27 sampler steps, APG guidance 15.
            SpeechLoaderType::AceStep => Self::AceStep {
                frames: 10 * ACE_STEP_SAMPLE_RATE / ACE_STEP_SAMPLES_PER_FRAME,
                steps: 27,
                guidance_scale: 15.0,
            },
            SpeechLoaderType::Llada3Live => Self::Llada3Live {
                max_tokens: Some(2048),
                temperature: 0.7,
                top_p: 0.9,
                top_k: Some(30),
                chunk_ms: 400,
            },
        }
    }
}

#[derive(Clone, Debug)]
pub struct SpeechGenerationOutput {
    pub pcm: Arc<Vec<f32>>,
    pub rate: usize,
    pub channels: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ace_step_arch_registration() {
        for s in ["ace_step", "ace-step", "acestep"] {
            assert_eq!(
                s.parse::<SpeechLoaderType>().unwrap(),
                SpeechLoaderType::AceStep
            );
        }
        // The ACE-Step DiT/top-level config names itself; auto-detect must route to AceStep.
        let cfg = r#"{"_class_name":"ACEStepTransformer2DModel","in_channels":8}"#;
        assert_eq!(
            SpeechLoaderType::auto_detect_from_config(cfg),
            Some(SpeechLoaderType::AceStep)
        );
        let SpeechGenerationConfig::AceStep { frames, steps, .. } =
            SpeechGenerationConfig::default(SpeechLoaderType::AceStep)
        else {
            panic!("default config for AceStep must be the AceStep variant");
        };
        assert!(steps > 0);
        // ~10 s at 44100/4096 latent fps.
        assert_eq!(
            frames,
            10 * ACE_STEP_SAMPLE_RATE / ACE_STEP_SAMPLES_PER_FRAME
        );
    }

    #[test]
    fn auto_detect_qwen3_tts_custom_voice_and_asr() {
        let custom_voice = r#"{
            "model_type": "qwen3_tts",
            "tts_model_type": "custom_voice",
            "talker_config": {
                "hidden_size": 1024, "intermediate_size": 3072,
                "num_hidden_layers": 28, "num_attention_heads": 16, "num_key_value_heads": 8,
                "num_code_groups": 16, "vocab_size": 3072, "text_vocab_size": 151936, "text_hidden_size": 2048,
                "rope_scaling": null,
                "code_predictor_config": {
                    "hidden_size": 1024, "intermediate_size": 3072,
                    "num_hidden_layers": 5, "num_attention_heads": 16, "num_key_value_heads": 8,
                    "num_code_groups": 16, "vocab_size": 2048
                },
                "codec_bos_id": 2149, "codec_eos_token_id": 2150, "codec_pad_id": 2148
            },
            "tts_bos_token_id": 151672,
            "tts_eos_token_id": 151673,
            "tts_pad_token_id": 151671
        }"#;
        assert_eq!(
            SpeechLoaderType::auto_detect_from_config(custom_voice),
            Some(SpeechLoaderType::Qwen3Tts)
        );
        let asr_cfg = r#"{
            "model_type": "qwen3_asr",
            "architectures": ["Qwen3ASRForConditionalGeneration"],
            "thinker_config": {
                "audio_start_token_id": 151669,
                "audio_end_token_id": 151670,
                "audio_token_id": 151676,
                "audio_config": {
                    "num_mel_bins": 128, "d_model": 896, "encoder_layers": 18,
                    "encoder_attention_heads": 14, "encoder_ffn_dim": 3584,
                    "downsample_hidden_size": 480, "output_dim": 1024
                },
                "text_config": {
                    "vocab_size": 151936, "hidden_size": 1024, "intermediate_size": 3072,
                    "num_hidden_layers": 28, "num_attention_heads": 16, "num_key_value_heads": 8
                }
            }
        }"#;
        assert_eq!(
            AsrLoaderType::auto_detect_from_config(asr_cfg),
            Some(AsrLoaderType::Qwen3Asr)
        );
        assert_eq!(
            infer_speech_loader_from_model_id("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"),
            Some(SpeechLoaderType::Qwen3Tts)
        );
        assert_eq!(
            infer_asr_loader_from_model_id("Qwen/Qwen3-ASR-0.6B"),
            Some(AsrLoaderType::Qwen3Asr)
        );
        assert_eq!("qwen3_tts".parse::<SpeechLoaderType>().unwrap().to_string(), "qwen3_tts");
    }
}
