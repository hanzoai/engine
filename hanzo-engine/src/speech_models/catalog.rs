use hanzo_quant::IsqType;
use serde::{Deserialize, Serialize};

/// Speech model inference task.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpeechTask {
    Asr,
    Tts,
    Music,
    FullDuplex,
}

/// Permissive SPDX open-source / open-weights license identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpeechLicense {
    Apache2,
    Mit,
    CcBy4,
}

impl SpeechLicense {
    pub const fn as_spdx(self) -> &'static str {
        match self {
            Self::Apache2 => "Apache-2.0",
            Self::Mit => "MIT",
            Self::CcBy4 => "CC-BY-4.0",
        }
    }

    pub const fn is_permissive(self) -> bool {
        matches!(self, Self::Apache2 | Self::Mit | Self::CcBy4)
    }
}

/// Execution backend kind for a catalogued speech model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpeechBackendKind {
    /// Natively implemented in `hanzo-engine` over Candle / `ShardedVarBuilder`.
    NativeCandleSafetensors,
    /// Telegram `.tzf` streaming conformer container / backend adapter.
    AdapterTzfConformer,
    /// Backend-agnostic ONNX Runtime / `hanzo-onnx` execution adapter.
    AdapterOnnxRuntime,
    /// Flow-matching / ZipVoice + Vocos neural vocoder adapter.
    AdapterFlowVocos,
    /// Conformer / AED / Transducer streaming ASR adapter.
    AdapterConformerTransducer,
}

/// Quantization and memory footprint profile for a speech model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechQuantProfile {
    pub preferred_dtype: &'static str,
    pub recommended_isq: Option<IsqType>,
    pub supported_isq: &'static [IsqType],
    pub approx_footprint_mb: u32,
}

/// Canonical open SOTA speech model catalog entry.
#[derive(Clone, Copy, Debug)]
pub struct SpeechCatalogEntry {
    pub id: &'static str,
    pub aliases: &'static [&'static str],
    pub hf_repo: &'static str,
    pub task: SpeechTask,
    pub arch: &'static str,
    pub backend: SpeechBackendKind,
    pub license: SpeechLicense,
    pub sample_rate_hz: u32,
    pub streaming_capable: bool,
    pub quant_profile: SpeechQuantProfile,
}

impl SpeechCatalogEntry {
    /// True when this model supports native bidirectional full-duplex audio I/O.
    pub const fn is_full_duplex(&self) -> bool {
        matches!(self.task, SpeechTask::FullDuplex)
    }
}

const QWEN3_ISQ_SUPPORTED: &[IsqType] = &[IsqType::Q8_0, IsqType::Q6K, IsqType::Q4K];
const OMNI_DUPLEX_ISQ_SUPPORTED: &[IsqType] = &[IsqType::Q8_0, IsqType::Q6K, IsqType::Q4K];
const TINY_INT8_PROFILE: &[IsqType] = &[IsqType::Q8_0];
const CHATTERBOX_ISQ_SUPPORTED: &[IsqType] = &[IsqType::Q8_0, IsqType::Q4K];

/// Canonical registry of supported and adapter-ready SOTA open speech models.
pub const SOTA_SPEECH_CATALOG: &[SpeechCatalogEntry] = &[
    SpeechCatalogEntry {
        id: "qwen3-asr-0.6b",
        aliases: &["qwen3_asr", "zen3-asr-0.6b"],
        hf_repo: "Qwen/Qwen3-ASR-0.6B",
        task: SpeechTask::Asr,
        arch: "qwen3_asr",
        backend: SpeechBackendKind::NativeCandleSafetensors,
        license: SpeechLicense::Apache2,
        sample_rate_hz: 16_000,
        streaming_capable: true,
        quant_profile: SpeechQuantProfile {
            preferred_dtype: "bf16",
            recommended_isq: Some(IsqType::Q8_0),
            supported_isq: QWEN3_ISQ_SUPPORTED,
            approx_footprint_mb: 720,
        },
    },
    SpeechCatalogEntry {
        id: "qwen3-tts-12hz-0.6b-base",
        aliases: &["qwen3_tts_base", "zen3-tts-0.6b"],
        hf_repo: "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        task: SpeechTask::Tts,
        arch: "qwen3_tts",
        backend: SpeechBackendKind::NativeCandleSafetensors,
        license: SpeechLicense::Apache2,
        sample_rate_hz: 24_000,
        streaming_capable: true,
        quant_profile: SpeechQuantProfile {
            preferred_dtype: "bf16",
            recommended_isq: Some(IsqType::Q4K),
            supported_isq: QWEN3_ISQ_SUPPORTED,
            approx_footprint_mb: 680,
        },
    },
    SpeechCatalogEntry {
        id: "qwen3-tts-12hz-0.6b-custom-voice",
        aliases: &[
            "qwen3-tts-custom-voice",
            "qwen3_tts_custom_voice",
            "zen3-tts-custom-voice",
        ],
        hf_repo: "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        task: SpeechTask::Tts,
        arch: "qwen3_tts",
        backend: SpeechBackendKind::NativeCandleSafetensors,
        license: SpeechLicense::Apache2,
        sample_rate_hz: 24_000,
        streaming_capable: true,
        quant_profile: SpeechQuantProfile {
            preferred_dtype: "bf16",
            recommended_isq: Some(IsqType::Q4K),
            supported_isq: QWEN3_ISQ_SUPPORTED,
            approx_footprint_mb: 660,
        },
    },
    SpeechCatalogEntry {
        id: "tinyasr",
        aliases: &["tiny-asr", "telegram-tinyasr"],
        hf_repo: "TelegramMessenger/TinyASR",
        task: SpeechTask::Asr,
        arch: "tinyasr",
        backend: SpeechBackendKind::AdapterTzfConformer,
        license: SpeechLicense::Apache2,
        sample_rate_hz: 16_000,
        streaming_capable: true,
        quant_profile: SpeechQuantProfile {
            preferred_dtype: "tzf-fp16",
            recommended_isq: Some(IsqType::Q8_0),
            supported_isq: TINY_INT8_PROFILE,
            approx_footprint_mb: 85,
        },
    },
    SpeechCatalogEntry {
        id: "cohere-transcribe-2.0-nano",
        aliases: &["cohere-transcribe", "cohere_transcribe"],
        hf_repo: "CohereLabs/cohere-transcribe-2.0-nano",
        task: SpeechTask::Asr,
        arch: "cohere_transcribe",
        backend: SpeechBackendKind::AdapterConformerTransducer,
        license: SpeechLicense::Apache2,
        sample_rate_hz: 16_000,
        streaming_capable: true,
        quant_profile: SpeechQuantProfile {
            preferred_dtype: "bf16",
            recommended_isq: Some(IsqType::Q8_0),
            supported_isq: TINY_INT8_PROFILE,
            approx_footprint_mb: 340,
        },
    },
    SpeechCatalogEntry {
        id: "kokoro-82m",
        aliases: &["kokoro", "kokoro_82m"],
        hf_repo: "hexgrad/Kokoro-82M",
        task: SpeechTask::Tts,
        arch: "kokoro",
        backend: SpeechBackendKind::AdapterOnnxRuntime,
        license: SpeechLicense::Apache2,
        sample_rate_hz: 24_000,
        streaming_capable: true,
        quant_profile: SpeechQuantProfile {
            preferred_dtype: "fp32",
            recommended_isq: Some(IsqType::Q8_0),
            supported_isq: TINY_INT8_PROFILE,
            approx_footprint_mb: 165,
        },
    },
    SpeechCatalogEntry {
        id: "chatterbox-turbo-onnx",
        aliases: &["chatterbox-turbo", "chatterbox_turbo"],
        hf_repo: "ResembleAI/chatterbox-turbo-ONNX",
        task: SpeechTask::Tts,
        arch: "chatterbox_turbo",
        backend: SpeechBackendKind::AdapterOnnxRuntime,
        license: SpeechLicense::Mit,
        sample_rate_hz: 24_000,
        streaming_capable: true,
        quant_profile: SpeechQuantProfile {
            preferred_dtype: "int8",
            recommended_isq: Some(IsqType::Q4K),
            supported_isq: CHATTERBOX_ISQ_SUPPORTED,
            approx_footprint_mb: 420,
        },
    },
    SpeechCatalogEntry {
        id: "luxtts",
        aliases: &["lux-tts", "lux_tts"],
        hf_repo: "YatharthS/LuxTTS",
        task: SpeechTask::Tts,
        arch: "lux_tts",
        backend: SpeechBackendKind::AdapterFlowVocos,
        license: SpeechLicense::Apache2,
        sample_rate_hz: 48_000,
        streaming_capable: true,
        quant_profile: SpeechQuantProfile {
            preferred_dtype: "bf16",
            recommended_isq: Some(IsqType::Q8_0),
            supported_isq: TINY_INT8_PROFILE,
            approx_footprint_mb: 190,
        },
    },
    SpeechCatalogEntry {
        id: "parakeet-tdt-0.6b-v3",
        aliases: &["parakeet-tdt", "parakeet_tdt"],
        hf_repo: "nvidia/parakeet-tdt-0.6b-v3",
        task: SpeechTask::Asr,
        arch: "parakeet_tdt",
        backend: SpeechBackendKind::AdapterOnnxRuntime,
        license: SpeechLicense::CcBy4,
        sample_rate_hz: 16_000,
        streaming_capable: true,
        quant_profile: SpeechQuantProfile {
            preferred_dtype: "bf16",
            recommended_isq: Some(IsqType::Q8_0),
            supported_isq: TINY_INT8_PROFILE,
            approx_footprint_mb: 640,
        },
    },
    SpeechCatalogEntry {
        id: "llada3.0-live",
        aliases: &["llada3_live", "llada3-live", "llada-live"],
        hf_repo: "inclusionAI/LLaDA3.0-Live",
        task: SpeechTask::FullDuplex,
        arch: "llada3_live",
        backend: SpeechBackendKind::NativeCandleSafetensors,
        license: SpeechLicense::Apache2,
        sample_rate_hz: 24_000,
        streaming_capable: true,
        quant_profile: SpeechQuantProfile {
            preferred_dtype: "bf16",
            recommended_isq: Some(IsqType::Q4K),
            supported_isq: QWEN3_ISQ_SUPPORTED,
            approx_footprint_mb: 9_600,
        },
    },
    SpeechCatalogEntry {
        id: "minicpm-o-5.5",
        aliases: &["minicpmo5", "minicpm-o-5_5", "openbmb/minicpm-o-5_5"],
        hf_repo: "openbmb/MiniCPM-o-5_5",
        task: SpeechTask::FullDuplex,
        arch: "minicpmo5",
        backend: SpeechBackendKind::NativeCandleSafetensors,
        license: SpeechLicense::Apache2,
        sample_rate_hz: 24_000,
        streaming_capable: true,
        quant_profile: SpeechQuantProfile {
            preferred_dtype: "bf16",
            recommended_isq: Some(IsqType::Q4K),
            supported_isq: OMNI_DUPLEX_ISQ_SUPPORTED,
            approx_footprint_mb: 18_500,
        },
    },
    SpeechCatalogEntry {
        id: "qwen3-omni-30b-a3b-instruct",
        aliases: &[
            "qwen3-omni",
            "qwen3_omni",
            "qwen3_omni_moe",
            "zen-omni-30b-instruct",
        ],
        hf_repo: "Qwen/Qwen3-Omni-30B-A3B-Instruct",
        task: SpeechTask::FullDuplex,
        arch: "qwen3_omni_moe",
        backend: SpeechBackendKind::NativeCandleSafetensors,
        license: SpeechLicense::Apache2,
        sample_rate_hz: 24_000,
        streaming_capable: true,
        quant_profile: SpeechQuantProfile {
            preferred_dtype: "bf16",
            recommended_isq: Some(IsqType::Q4K),
            supported_isq: OMNI_DUPLEX_ISQ_SUPPORTED,
            approx_footprint_mb: 19_200,
        },
    },
];

/// Look up a speech model catalog entry by short id, alias, or Hugging Face repo id.
pub fn lookup_speech_catalog(query: &str) -> Option<&'static SpeechCatalogEntry> {
    let q = query.trim();
    if q.is_empty() {
        return None;
    }
    SOTA_SPEECH_CATALOG.iter().find(|entry| {
        entry.id.eq_ignore_ascii_case(q)
            || entry.hf_repo.eq_ignore_ascii_case(q)
            || entry.aliases.iter().any(|a| a.eq_ignore_ascii_case(q))
    })
}

/// Filter the speech catalog to entries matching a given task.
pub fn speech_catalog_for_task(task: SpeechTask) -> Vec<&'static SpeechCatalogEntry> {
    SOTA_SPEECH_CATALOG
        .iter()
        .filter(|entry| entry.task == task)
        .collect()
}
