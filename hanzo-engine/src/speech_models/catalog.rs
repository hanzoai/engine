//! Open SOTA speech model registry, strict Apache-2.0 / MIT licensing metadata, and
//! hardware-aware ASR + TTS + Full-Duplex stack selection.

use hanzo_quant::IsqType;
use serde::{Deserialize, Serialize};

use crate::npu::accelerator_profile::{
    plan_host_placement, probe_host_topology, AcceleratorDevice, HostAcceleratorTopology,
    HostHardwareCaps, WorkloadKind,
};

/// Speech model inference task.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpeechTask {
    Asr,
    Tts,
    Music,
    FullDuplex,
}

/// Open-source / open-weights SPDX license identifier.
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

    /// True for broadly permissive open licenses including attribution-based `CC-BY-4.0`.
    pub const fn is_permissive(self) -> bool {
        matches!(self, Self::Apache2 | Self::Mit | Self::CcBy4)
    }

    /// True strictly for commercial-clean code & weights licenses (`Apache-2.0` or `MIT`).
    pub const fn is_strict_permissive(self) -> bool {
        matches!(self, Self::Apache2 | Self::Mit)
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

/// Capability, memory budget, and streaming latency metadata for a catalogued speech model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeechCapabilities {
    pub params_m: f32,
    pub languages: u16,
    pub ram_budget_mb: u32,
    pub vram_budget_mb: u32,
    pub streaming_latency_ms: u32,
    pub voice_cloning: bool,
    pub clone_reference_secs: Option<u8>,
    pub style_prompting: bool,
    pub paralinguistic_cues: bool,
    pub word_timestamps: bool,
    pub two_pass_streaming: bool,
    pub benchmark_wer_pct: Option<f32>,
    pub summary: &'static str,
}

#[allow(clippy::too_many_arguments)]
const fn asr_caps(
    params_m: f32,
    languages: u16,
    ram_budget_mb: u32,
    vram_budget_mb: u32,
    streaming_latency_ms: u32,
    word_timestamps: bool,
    two_pass_streaming: bool,
    benchmark_wer_pct: Option<f32>,
    summary: &'static str,
) -> SpeechCapabilities {
    SpeechCapabilities {
        params_m,
        languages,
        ram_budget_mb,
        vram_budget_mb,
        streaming_latency_ms,
        voice_cloning: false,
        clone_reference_secs: None,
        style_prompting: false,
        paralinguistic_cues: false,
        word_timestamps,
        two_pass_streaming,
        benchmark_wer_pct,
        summary,
    }
}

#[allow(clippy::too_many_arguments)]
const fn tts_caps(
    params_m: f32,
    languages: u16,
    ram_budget_mb: u32,
    vram_budget_mb: u32,
    streaming_latency_ms: u32,
    clone_reference_secs: Option<u8>,
    style_prompting: bool,
    paralinguistic_cues: bool,
    summary: &'static str,
) -> SpeechCapabilities {
    SpeechCapabilities {
        params_m,
        languages,
        ram_budget_mb,
        vram_budget_mb,
        streaming_latency_ms,
        voice_cloning: clone_reference_secs.is_some(),
        clone_reference_secs,
        style_prompting,
        paralinguistic_cues,
        word_timestamps: false,
        two_pass_streaming: false,
        benchmark_wer_pct: None,
        summary,
    }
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
    pub capabilities: SpeechCapabilities,
}

impl SpeechCatalogEntry {
    pub const fn is_full_duplex(&self) -> bool {
        matches!(self.task, SpeechTask::FullDuplex)
    }

    pub const fn is_strict_permissive(&self) -> bool {
        self.license.is_strict_permissive()
    }

    pub const fn supports_voice_cloning(&self) -> bool {
        self.capabilities.voice_cloning
    }
}

const QWEN3_ISQ_SUPPORTED: &[IsqType] = &[IsqType::Q8_0, IsqType::Q6K, IsqType::Q4K];
const OMNI_DUPLEX_ISQ_SUPPORTED: &[IsqType] = &[IsqType::Q8_0, IsqType::Q6K, IsqType::Q4K];
const TINY_INT8_PROFILE: &[IsqType] = &[IsqType::Q8_0];
const CHATTERBOX_ISQ_SUPPORTED: &[IsqType] = &[IsqType::Q8_0, IsqType::Q4K];

/// Canonical registry of supported and adapter-ready SOTA open speech models.
pub const SOTA_SPEECH_CATALOG: &[SpeechCatalogEntry] = &[
    // --- ASR ---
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
        capabilities: asr_caps(
            600.0, 52, 1_280, 960, 140, true, false, None,
            "Native Candle Qwen3-ASR 0.6B; 52 languages/dialects, streaming",
        ),
    },
    SpeechCatalogEntry {
        id: "telegram-tinyasr-int4",
        aliases: &["tinyasr", "tiny-asr", "telegram-tinyasr"],
        hf_repo: "TelegramMessenger/TinyASR",
        task: SpeechTask::Asr,
        arch: "tinyasr",
        backend: SpeechBackendKind::AdapterTzfConformer,
        license: SpeechLicense::Apache2,
        sample_rate_hz: 16_000,
        streaming_capable: true,
        quant_profile: SpeechQuantProfile {
            preferred_dtype: "tzf-int4",
            recommended_isq: Some(IsqType::Q8_0),
            supported_isq: TINY_INT8_PROFILE,
            approx_footprint_mb: 34,
        },
        capabilities: asr_caps(
            60.0, 75, 96, 0, 40, true, true, None,
            "Telegram TinyASR INT4 (.tzf); 60M / ~34 MiB, 75 langs, streaming+2nd pass",
        ),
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
        capabilities: asr_caps(
            450.0, 14, 768, 512, 110, true, false, Some(5.77),
            "Cohere Transcribe 2.0 Nano; 450M, 5.77% WER, 14 langs, word timestamps",
        ),
    },
    SpeechCatalogEntry {
        id: "whisper-large-v3-turbo",
        aliases: &["whisper-turbo", "whisper_large_v3_turbo", "whisper"],
        hf_repo: "openai/whisper-large-v3-turbo",
        task: SpeechTask::Asr,
        arch: "whisper",
        backend: SpeechBackendKind::NativeCandleSafetensors,
        license: SpeechLicense::Mit,
        sample_rate_hz: 16_000,
        streaming_capable: true,
        quant_profile: SpeechQuantProfile {
            preferred_dtype: "bf16",
            recommended_isq: Some(IsqType::Q8_0),
            supported_isq: QWEN3_ISQ_SUPPORTED,
            approx_footprint_mb: 880,
        },
        capabilities: asr_caps(
            809.0, 99, 1_600, 1_200, 180, true, false, Some(7.75),
            "OpenAI Whisper Large v3 Turbo (MIT); 809M, 99 languages, word timestamps",
        ),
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
        capabilities: asr_caps(
            600.0, 25, 1_280, 960, 90, true, false, Some(6.05),
            "NVIDIA Parakeet TDT 0.6B v3 (CC-BY-4.0 opt-in only); 25 langs",
        ),
    },
    // --- TTS ---
    SpeechCatalogEntry {
        id: "qwen3-tts-12hz-0.6b-base",
        aliases: &["qwen3-tts-0.6b", "qwen3_tts_0.6b", "qwen3_tts_base", "zen3-tts-0.6b"],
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
        capabilities: tts_caps(
            600.0, 10, 1_280, 1_024, 97, Some(3), true, false,
            "Native Candle Qwen3-TTS 0.6B; 10 langs, 3s zero-shot clone + style prompt",
        ),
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
        capabilities: tts_caps(
            600.0, 10, 1_280, 1_024, 97, Some(3), true, false,
            "Native Candle Qwen3-TTS CustomVoice 0.6B; 10 langs, style + preset voices",
        ),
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
        capabilities: tts_caps(
            148.0, 1, 960, 512, 65, Some(3), false, false,
            "LuxTTS (ZipVoice 4-step distilled + 48 kHz Vocos); <1 GB RAM, 3s clone",
        ),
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
        capabilities: tts_caps(
            82.0, 8, 320, 0, 35, None, false, false,
            "Kokoro-82M (Apache-2.0); 24 kHz, ultra-fast CPU & ONNX streaming TTS",
        ),
    },
    SpeechCatalogEntry {
        id: "chatterbox-turbo-onnx",
        aliases: &[
            "chatterbox-turbo",
            "chatterbox_turbo",
            "ResembleAI/chatterbox-turbo",
        ],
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
        capabilities: tts_caps(
            350.0, 1, 900, 768, 90, Some(5), false, true,
            "Chatterbox Turbo (MIT); 350M, paralinguistic cues ([laugh]/[sigh]), 24 kHz",
        ),
    },
    SpeechCatalogEntry {
        id: "tiny-voca",
        aliases: &["tinyvoca", "tiny_voca"],
        hf_repo: "n4ze3m/tiny-voca",
        task: SpeechTask::Tts,
        arch: "tiny_voca",
        backend: SpeechBackendKind::AdapterOnnxRuntime,
        license: SpeechLicense::Apache2,
        sample_rate_hz: 24_000,
        streaming_capable: true,
        quant_profile: SpeechQuantProfile {
            preferred_dtype: "fp32",
            recommended_isq: Some(IsqType::Q8_0),
            supported_isq: TINY_INT8_PROFILE,
            approx_footprint_mb: 21,
        },
        capabilities: tts_caps(
            4.5, 1, 64, 0, 15, None, false, false,
            "TinyVoca (Apache-2.0); 4.5M ultra-tiny CPU TTS (~70x RT, 21 MiB ONNX)",
        ),
    },
    // --- Full-Duplex Omni ---
    SpeechCatalogEntry {
        id: "llada3.0-live",
        aliases: &["llada3-live", "llada3_live", "llada-live"],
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
        capabilities: tts_caps(
            8_000.0, 2, 12_288, 10_240, 400, Some(3), true, true,
            "LLaDA3.0-Live (Apache-2.0); 400 ms TDM native full-duplex Thinker+Talker",
        ),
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
        capabilities: tts_caps(
            9_000.0, 10, 20_480, 19_456, 200, Some(3), true, true,
            "MiniCPM-o 5.5 (Apache-2.0); native 24 kHz full-duplex omni A/V duplex",
        ),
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
        capabilities: tts_caps(
            30_000.0, 19, 24_576, 20_480, 234, Some(3), true, true,
            "Qwen3-Omni 30B-A3B MoE (Apache-2.0); flagship 234 ms full-duplex omni",
        ),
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

/// Return ONLY strictly permissive (`Apache-2.0` / `MIT`) entries in the speech catalog.
pub fn strict_permissive_speech_catalog() -> Vec<&'static SpeechCatalogEntry> {
    SOTA_SPEECH_CATALOG
        .iter()
        .filter(|entry| entry.is_strict_permissive())
        .collect()
}

/// Filter the speech catalog by task, optionally enforcing strict `Apache-2.0` / `MIT` licensing.
pub fn speech_catalog_for_task_strict(
    task: SpeechTask,
    require_strict_permissive: bool,
) -> Vec<&'static SpeechCatalogEntry> {
    SOTA_SPEECH_CATALOG
        .iter()
        .filter(|entry| {
            entry.task == task && (!require_strict_permissive || entry.is_strict_permissive())
        })
        .collect()
}

/// Hardware capability profile passed to [`recommend_speech_stack`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub name: String,
    pub primary_device: AcceleratorDevice,
    pub npu_device: Option<AcceleratorDevice>,
    pub ram_mb: u32,
    pub vram_mb: u32,
    pub unified_memory: bool,
    pub prefer_voice_cloning: bool,
}

impl HardwareProfile {
    /// Build a [`HardwareProfile`] from a probed or synthetic [`HostAcceleratorTopology`].
    pub fn from_topology(topo: &HostAcceleratorTopology, ram_mb: u32, vram_mb: u32) -> Self {
        let unified_memory = matches!(
            topo.primary_device,
            AcceleratorDevice::AppleMetalAne
                | AcceleratorDevice::NvidiaBlackwellGb10
                | AcceleratorDevice::AmdRocmGfx1151
        );
        let eff_vram = if unified_memory {
            vram_mb.max(topo.caps.unified_memory_gib.unwrap_or(0) * 1024)
        } else {
            vram_mb
        };
        Self {
            name: topo.profile_name.clone(),
            primary_device: topo.primary_device,
            npu_device: topo.npu_device,
            ram_mb: ram_mb.max(eff_vram),
            vram_mb: eff_vram,
            unified_memory,
            prefer_voice_cloning: true,
        }
    }

    /// Plan placement from raw [`HostHardwareCaps`] and construct a [`HardwareProfile`].
    pub fn from_host_caps(
        name: impl Into<String>,
        caps: &HostHardwareCaps,
        ram_mb: u32,
        vram_mb: u32,
    ) -> Self {
        let topo = plan_host_placement(caps);
        let mut p = Self::from_topology(&topo, ram_mb, vram_mb);
        p.name = name.into();
        p
    }

    /// Probe the current host via [`probe_host_topology`].
    pub fn probe() -> Self {
        let topo = probe_host_topology();
        let mem = topo.caps.unified_memory_gib.unwrap_or(16) * 1024;
        let vram = if topo.primary_device == AcceleratorDevice::CpuSimd {
            0
        } else {
            mem
        };
        Self::from_topology(&topo, mem, vram)
    }

    /// Canonical `isi` lab host: Apple Silicon M4 Max (128 GiB unified Metal/ANE).
    pub fn apple_silicon_m4_max() -> Self {
        Self::from_host_caps(
            "isi",
            &HostHardwareCaps {
                os: "macos".into(),
                arch: "aarch64".into(),
                has_apple_silicon: true,
                unified_memory_gib: Some(128),
                ..Default::default()
            },
            128 * 1024,
            128 * 1024,
        )
    }

    /// Canonical `spark` lab host: NVIDIA DGX Spark GB10 `sm_121` (128 GiB unified LPDDR5X).
    pub fn nvidia_dgx_spark_gb10() -> Self {
        Self::from_host_caps(
            "spark",
            &HostHardwareCaps {
                os: "linux".into(),
                arch: "aarch64".into(),
                has_nvidia_gb10_sm121: true,
                has_nvidia_cuda: true,
                nvidia_gpu_arch: Some("sm_121".into()),
                unified_memory_gib: Some(128),
                ..Default::default()
            },
            128 * 1024,
            128 * 1024,
        )
    }

    /// Canonical `evo` lab host: AMD Strix Halo (`gfx1151` 40-CU iGPU + `XDNA 2` 50 TOPS NPU).
    pub fn amd_strix_halo() -> Self {
        Self::from_host_caps(
            "evo",
            &HostHardwareCaps {
                os: "linux".into(),
                arch: "x86_64".into(),
                has_amd_xdna2_npu: true,
                xdna_device_name: Some("RyzenAI-npu5".into()),
                has_amd_gfx1151_igpu: true,
                has_vulkan_gpu: true,
                unified_memory_gib: Some(128),
                ..Default::default()
            },
            128 * 1024,
            128 * 1024,
        )
    }

    /// Canonical `ra` lab host: Intel Core Ultra OpenVINO NPU + iGPU (32 GiB RAM / 8 GiB iGPU).
    pub fn intel_npu() -> Self {
        Self::from_host_caps(
            "ra",
            &HostHardwareCaps {
                os: "linux".into(),
                arch: "x86_64".into(),
                has_intel_openvino_npu: true,
                has_vulkan_gpu: true,
                ..Default::default()
            },
            32 * 1024,
            8 * 1024,
        )
    }

    /// Canonical `van` lab host: CPU-only SIMD host (16 GiB RAM, 0 VRAM).
    pub fn cpu_only() -> Self {
        Self::from_host_caps(
            "van",
            &HostHardwareCaps {
                os: "linux".into(),
                arch: "x86_64".into(),
                ..Default::default()
            },
            16 * 1024,
            0,
        )
    }

    fn effective_accel_mem_mb(&self) -> u32 {
        if self.unified_memory {
            self.ram_mb.max(self.vram_mb)
        } else {
            self.vram_mb
        }
    }
}

/// Hardware-matched local ASR + TTS + Full-Duplex speech stack recommendation.
#[derive(Clone, Debug)]
pub struct SpeechStackRecommendation {
    pub profile_name: String,
    pub strict_permissive: bool,
    pub asr: &'static SpeechCatalogEntry,
    pub asr_fallback: &'static SpeechCatalogEntry,
    pub tts: &'static SpeechCatalogEntry,
    pub tts_fallback: &'static SpeechCatalogEntry,
    pub full_duplex: Option<&'static SpeechCatalogEntry>,
    pub asr_device: AcceleratorDevice,
    pub tts_device: AcceleratorDevice,
    pub full_duplex_device: Option<AcceleratorDevice>,
    pub cascaded_footprint_mb: u32,
    pub rationale: String,
}

fn pick_eligible(
    candidates: &[&str],
    require_strict_permissive: bool,
) -> Option<&'static SpeechCatalogEntry> {
    candidates.iter().find_map(|id| {
        lookup_speech_catalog(id)
            .filter(|e| !require_strict_permissive || e.is_strict_permissive())
    })
}

fn fits_full_duplex(entry: &SpeechCatalogEntry, profile: &HardwareProfile) -> bool {
    profile.primary_device != AcceleratorDevice::CpuSimd
        && profile.effective_accel_mem_mb() >= entry.capabilities.vram_budget_mb
        && profile.ram_mb >= entry.capabilities.ram_budget_mb
}

/// Select the optimal local ASR + TTS + Full-Duplex speech pairing for `profile`.
///
/// When `require_strict_permissive == true`, EVERY selected entry (`asr`, `asr_fallback`,
/// `tts`, `tts_fallback`, `full_duplex`) is guaranteed to carry a strict commercial-clean
/// `Apache-2.0` or `MIT` license (excluding `CC-BY-4.0` entries such as Parakeet TDT).
pub fn recommend_speech_stack(
    profile: &HardwareProfile,
    require_strict_permissive: bool,
) -> SpeechStackRecommendation {
    let asr_device = profile.npu_device.unwrap_or(profile.primary_device);
    let tts_device = profile.primary_device;

    let (asr_ids, asr_fb_ids): (&[&str], &[&str]) =
        match (profile.primary_device, profile.npu_device) {
            (
                _,
                Some(
                    AcceleratorDevice::AmdXdna2Npu
                    | AcceleratorDevice::IntelOpenVinoNpu
                    | AcceleratorDevice::CixZhouyiNpu,
                ),
            ) => (
                &["telegram-tinyasr-int4", "cohere-transcribe-2.0-nano"],
                &["cohere-transcribe-2.0-nano", "qwen3-asr-0.6b"],
            ),
            (AcceleratorDevice::NvidiaBlackwellGb10 | AcceleratorDevice::NvidiaCuda, _) => {
                if !require_strict_permissive && profile.effective_accel_mem_mb() >= 1_024 {
                    (
                        &["parakeet-tdt-0.6b-v3", "cohere-transcribe-2.0-nano"],
                        &["cohere-transcribe-2.0-nano", "whisper-large-v3-turbo"],
                    )
                } else {
                    (
                        &["cohere-transcribe-2.0-nano", "qwen3-asr-0.6b"],
                        &["whisper-large-v3-turbo", "qwen3-asr-0.6b"],
                    )
                }
            }
            (AcceleratorDevice::AppleMetalAne, _) => (
                &["qwen3-asr-0.6b", "cohere-transcribe-2.0-nano"],
                &["cohere-transcribe-2.0-nano", "whisper-large-v3-turbo"],
            ),
            (AcceleratorDevice::AmdRocmGfx1151 | AcceleratorDevice::VulkanGpu, _) => (
                &["cohere-transcribe-2.0-nano", "qwen3-asr-0.6b"],
                &["telegram-tinyasr-int4", "qwen3-asr-0.6b"],
            ),
            _ => (
                &["telegram-tinyasr-int4", "cohere-transcribe-2.0-nano"],
                &["cohere-transcribe-2.0-nano", "whisper-large-v3-turbo"],
            ),
        };

    let (tts_ids, tts_fb_ids): (&[&str], &[&str]) =
        match (profile.primary_device, profile.npu_device) {
            (AcceleratorDevice::AppleMetalAne, _) => {
                if profile.prefer_voice_cloning {
                    (&["luxtts", "qwen3-tts-0.6b"], &["qwen3-tts-0.6b", "kokoro-82m"])
                } else {
                    (&["kokoro-82m", "luxtts"], &["luxtts", "qwen3-tts-0.6b"])
                }
            }
            (
                AcceleratorDevice::NvidiaBlackwellGb10
                | AcceleratorDevice::NvidiaCuda
                | AcceleratorDevice::AmdRocmGfx1151,
                _,
            ) => {
                if profile.effective_accel_mem_mb() >= 1_024 {
                    (&["qwen3-tts-0.6b", "luxtts"], &["luxtts", "chatterbox-turbo"])
                } else {
                    (&["kokoro-82m", "tiny-voca"], &["tiny-voca", "luxtts"])
                }
            }
            (
                _,
                Some(AcceleratorDevice::IntelOpenVinoNpu | AcceleratorDevice::CixZhouyiNpu),
            ) => {
                if profile.prefer_voice_cloning && profile.ram_mb >= 2_048 {
                    (&["luxtts", "kokoro-82m"], &["kokoro-82m", "tiny-voca"])
                } else {
                    (&["kokoro-82m", "tiny-voca"], &["tiny-voca", "luxtts"])
                }
            }
            (AcceleratorDevice::VulkanGpu, _) => {
                (&["luxtts", "kokoro-82m"], &["kokoro-82m", "tiny-voca"])
            }
            (AcceleratorDevice::CpuSimd, _) if profile.ram_mb < 2_048 => {
                (&["tiny-voca", "kokoro-82m"], &["kokoro-82m", "tiny-voca"])
            }
            _ => (&["kokoro-82m", "tiny-voca"], &["tiny-voca", "luxtts"]),
        };

    let duplex_order: &[&str] = match profile.primary_device {
        AcceleratorDevice::NvidiaBlackwellGb10 | AcceleratorDevice::NvidiaCuda => {
            &["qwen3-omni", "minicpm-o-5.5", "llada3-live"]
        }
        AcceleratorDevice::AmdRocmGfx1151 => &["minicpm-o-5.5", "llada3-live", "qwen3-omni"],
        AcceleratorDevice::AppleMetalAne => &["llada3-live", "minicpm-o-5.5", "qwen3-omni"],
        AcceleratorDevice::VulkanGpu => &["llada3-live"],
        _ => &[],
    };

    let asr = pick_eligible(asr_ids, require_strict_permissive)
        .expect("strict Apache-2.0 ASR entry must exist in SOTA_SPEECH_CATALOG");
    let asr_fallback = pick_eligible(asr_fb_ids, require_strict_permissive)
        .expect("strict Apache-2.0 ASR fallback must exist in SOTA_SPEECH_CATALOG");
    let tts = pick_eligible(tts_ids, require_strict_permissive)
        .expect("strict Apache-2.0 TTS entry must exist in SOTA_SPEECH_CATALOG");
    let tts_fallback = pick_eligible(tts_fb_ids, require_strict_permissive)
        .expect("strict Apache-2.0 TTS fallback must exist in SOTA_SPEECH_CATALOG");
    let full_duplex = duplex_order.iter().find_map(|id| {
        lookup_speech_catalog(id).filter(|e| {
            (!require_strict_permissive || e.is_strict_permissive()) && fits_full_duplex(e, profile)
        })
    });
    let full_duplex_device = full_duplex.map(|_| profile.primary_device);

    if require_strict_permissive {
        debug_assert!(asr.is_strict_permissive() && asr_fallback.is_strict_permissive());
        debug_assert!(tts.is_strict_permissive() && tts_fallback.is_strict_permissive());
        debug_assert!(full_duplex.is_none_or(SpeechCatalogEntry::is_strict_permissive));
    }

    let cascaded_footprint_mb =
        asr.quant_profile.approx_footprint_mb + tts.quant_profile.approx_footprint_mb;
    let mode_note = if let Some(omni) = full_duplex {
        format!(
            "native duplex {} on {}",
            omni.id,
            profile.primary_device.display_name()
        )
    } else {
        format!(
            "cascaded {} ({}) -> {} ({})",
            asr.id,
            asr_device.display_name(),
            tts.id,
            tts_device.display_name()
        )
    };
    let npu_note = profile
        .npu_device
        .map(|d| format!("; NPU offloads {:?} -> {}", WorkloadKind::AsrEncoder, d.display_name()))
        .unwrap_or_default();

    SpeechStackRecommendation {
        profile_name: profile.name.clone(),
        strict_permissive: require_strict_permissive,
        asr,
        asr_fallback,
        tts,
        tts_fallback,
        full_duplex,
        asr_device,
        tts_device,
        full_duplex_device,
        cascaded_footprint_mb,
        rationale: format!("{mode_note}{npu_note}"),
    }
}

#[cfg(test)]
#[path = "catalog_tests.rs"]
mod tests;
