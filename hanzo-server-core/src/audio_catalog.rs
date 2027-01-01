//! Strict Apache-2.0 / MIT Speech Catalog + Host Hardware / AMD XDNA 2 Auto-Selector
//! (`GET /v1/audio/catalog`).
//!
//! Defaults to `permissive_only=true` (strictly commercial-clean `Apache-2.0` / `MIT`, with ZERO
//! `CC-BY-4.0` or non-permissive leaks). Passing `?permissive_only=false` exposes opt-in models
//! with explicit license metadata (`opt_in_required: true`).

use axum::{extract::Query, routing::get, Json, Router};
use hanzo_engine::{
    npu::{
        accelerator_profile::{
            plan_host_placement, probe_host_topology, AcceleratorDevice, HostAcceleratorTopology,
            HostHardwareCaps,
        },
        xdna::{
            probe_xdna_direct, XdnaDirectDeviceInfo, DEFAULT_XDNA_DEV_PATH,
            DRM_IOCTL_AMDXDNA_GET_INFO,
        },
    },
    speech_models::catalog::{
        lookup_speech_catalog, recommend_speech_stack, HardwareProfile, SpeechBackendKind,
        SpeechCatalogEntry, SpeechStackRecommendation, SpeechTask, SOTA_SPEECH_CATALOG,
    },
};
use serde::{Deserialize, Serialize};

use crate::route_registry::AUDIO_CATALOG_ROUTE;

fn default_permissive_only() -> bool {
    true
}

/// Query parameters for `GET /v1/audio/catalog`.
#[derive(Clone, Debug, Deserialize)]
pub struct AudioCatalogQuery {
    /// Strict commercial-clean `Apache-2.0` / `MIT` filter (defaults to `true`).
    #[serde(default = "default_permissive_only")]
    pub permissive_only: bool,
    /// Optional task filter (`asr`, `tts`, `music`, `full_duplex`).
    #[serde(default)]
    pub task: Option<String>,
    /// Optional hardware profile override (`apple`, `dgx-spark`, `strix-halo`, `intel-npu`, `cpu`).
    #[serde(default)]
    pub profile: Option<String>,
}

/// JSON-serializable catalog entry for an open SOTA speech model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioCatalogEntryDto {
    pub id: String,
    pub aliases: Vec<String>,
    pub hf_repo: String,
    pub task: SpeechTask,
    pub arch: String,
    pub backend: SpeechBackendKind,
    pub license: String,
    pub strict_permissive: bool,
    pub opt_in_required: bool,
    pub sample_rate_hz: u32,
    pub streaming_capable: bool,
    pub preferred_dtype: String,
    pub recommended_isq: Option<String>,
    pub approx_footprint_mb: u32,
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
    pub summary: String,
}

impl From<&SpeechCatalogEntry> for AudioCatalogEntryDto {
    fn from(e: &SpeechCatalogEntry) -> Self {
        let strict = e.is_strict_permissive();
        Self {
            id: e.id.to_string(),
            aliases: e.aliases.iter().map(|a| (*a).to_string()).collect(),
            hf_repo: e.hf_repo.to_string(),
            task: e.task,
            arch: e.arch.to_string(),
            backend: e.backend,
            license: e.license.as_spdx().to_string(),
            strict_permissive: strict,
            opt_in_required: !strict,
            sample_rate_hz: e.sample_rate_hz,
            streaming_capable: e.streaming_capable,
            preferred_dtype: e.quant_profile.preferred_dtype.to_string(),
            recommended_isq: e.quant_profile.recommended_isq.map(|q| format!("{q:?}")),
            approx_footprint_mb: e.quant_profile.approx_footprint_mb,
            params_m: e.capabilities.params_m,
            languages: e.capabilities.languages,
            ram_budget_mb: e.capabilities.ram_budget_mb,
            vram_budget_mb: e.capabilities.vram_budget_mb,
            streaming_latency_ms: e.capabilities.streaming_latency_ms,
            voice_cloning: e.capabilities.voice_cloning,
            clone_reference_secs: e.capabilities.clone_reference_secs,
            style_prompting: e.capabilities.style_prompting,
            paralinguistic_cues: e.capabilities.paralinguistic_cues,
            word_timestamps: e.capabilities.word_timestamps,
            two_pass_streaming: e.capabilities.two_pass_streaming,
            benchmark_wer_pct: e.capabilities.benchmark_wer_pct,
            summary: e.capabilities.summary.to_string(),
        }
    }
}

/// Direct Linux `/dev/accel/accel0` AMD XDNA 2 NPU UAPI detection status.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct XdnaUapiStatusDto {
    pub detected: bool,
    pub default_dev_path: String,
    pub ioctl_get_info_code: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device: Option<XdnaDirectDeviceInfo>,
}

/// Detected host accelerator profile and concurrent placement plan.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DetectedHardwareDto {
    pub profile_name: String,
    pub primary_device: AcceleratorDevice,
    pub primary_device_name: String,
    pub npu_device: Option<AcceleratorDevice>,
    pub npu_device_name: Option<String>,
    pub ram_mb: u32,
    pub vram_mb: u32,
    pub unified_memory: bool,
    pub topology: HostAcceleratorTopology,
    pub xdna: XdnaUapiStatusDto,
}

/// Hardware-matched ASR + TTS + Voice-Clone (+ optional Full-Duplex) recommendation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RecommendedStackDto {
    pub profile_name: String,
    pub strict_permissive: bool,
    pub asr: AudioCatalogEntryDto,
    pub asr_fallback: AudioCatalogEntryDto,
    pub tts: AudioCatalogEntryDto,
    pub tts_fallback: AudioCatalogEntryDto,
    pub voice_clone: AudioCatalogEntryDto,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub full_duplex: Option<AudioCatalogEntryDto>,
    pub asr_device: AcceleratorDevice,
    pub tts_device: AcceleratorDevice,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub full_duplex_device: Option<AcceleratorDevice>,
    pub cascaded_footprint_mb: u32,
    pub rationale: String,
}

/// JSON response payload for `GET /v1/audio/catalog`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioCatalogResponse {
    pub permissive_only: bool,
    pub total_models: usize,
    pub strict_permissive_count: usize,
    pub non_permissive_excluded: usize,
    pub hardware: DetectedHardwareDto,
    pub recommended_stack: RecommendedStackDto,
    pub models: Vec<AudioCatalogEntryDto>,
}

fn parse_task_filter(raw: Option<&str>) -> Option<SpeechTask> {
    let s = raw?.trim().to_ascii_lowercase();
    match s.as_str() {
        "asr" | "stt" | "transcribe" => Some(SpeechTask::Asr),
        "tts" | "speech" => Some(SpeechTask::Tts),
        "music" => Some(SpeechTask::Music),
        "full_duplex" | "full-duplex" | "duplex" | "omni" => Some(SpeechTask::FullDuplex),
        _ => None,
    }
}

fn resolve_hardware_and_topology(
    profile_override: Option<&str>,
) -> (HardwareProfile, HostAcceleratorTopology, Option<XdnaDirectDeviceInfo>) {
    let xdna_live = probe_xdna_direct().ok();
    if let Some(name) = profile_override.map(str::trim).filter(|s| !s.is_empty()) {
        let lower = name.to_ascii_lowercase();
        let (hw, caps) = match lower.as_str() {
            "apple" | "apple-silicon" | "metal" | "isi" => (
                HardwareProfile::apple_silicon_m4_max(),
                HostHardwareCaps {
                    os: "macos".into(),
                    arch: "aarch64".into(),
                    has_apple_silicon: true,
                    unified_memory_gib: Some(128),
                    ..Default::default()
                },
            ),
            "dgx-spark" | "dgx_spark" | "gb10" | "spark" | "cuda" => (
                HardwareProfile::nvidia_dgx_spark_gb10(),
                HostHardwareCaps {
                    os: "linux".into(),
                    arch: "aarch64".into(),
                    has_nvidia_gb10_sm121: true,
                    has_nvidia_cuda: true,
                    nvidia_gpu_arch: Some("sm_121".into()),
                    unified_memory_gib: Some(128),
                    ..Default::default()
                },
            ),
            "strix-halo" | "strix_halo" | "xdna2" | "rocm" | "evo" => (
                HardwareProfile::amd_strix_halo(),
                HostHardwareCaps {
                    os: "linux".into(),
                    arch: "x86_64".into(),
                    has_amd_xdna2_npu: true,
                    xdna_device_name: Some("RyzenAI-npu5".into()),
                    has_amd_gfx1151_igpu: true,
                    has_vulkan_gpu: true,
                    unified_memory_gib: Some(128),
                    ..Default::default()
                },
            ),
            "intel-npu" | "intel_npu" | "openvino" | "ra" => (
                HardwareProfile::intel_npu(),
                HostHardwareCaps {
                    os: "linux".into(),
                    arch: "x86_64".into(),
                    has_intel_openvino_npu: true,
                    has_vulkan_gpu: true,
                    ..Default::default()
                },
            ),
            "cpu" | "cpu-simd" | "van" => (
                HardwareProfile::cpu_only(),
                HostHardwareCaps {
                    os: "linux".into(),
                    arch: "x86_64".into(),
                    ..Default::default()
                },
            ),
            _ => {
                let topo = probe_host_topology();
                let mem = topo.caps.unified_memory_gib.unwrap_or(16) * 1024;
                let vram = if topo.primary_device == AcceleratorDevice::CpuSimd {
                    0
                } else {
                    mem
                };
                let hw = HardwareProfile::from_topology(&topo, mem, vram);
                return (hw, topo, xdna_live);
            }
        };
        return (hw, plan_host_placement(&caps), xdna_live);
    }

    let topo = probe_host_topology();
    let mem = topo.caps.unified_memory_gib.unwrap_or(16) * 1024;
    let vram = if topo.primary_device == AcceleratorDevice::CpuSimd {
        0
    } else {
        mem
    };
    let hw = HardwareProfile::from_topology(&topo, mem, vram);
    (hw, topo, xdna_live)
}

fn pick_voice_clone_entry(
    rec: &SpeechStackRecommendation,
    permissive_only: bool,
) -> &'static SpeechCatalogEntry {
    if rec.tts.supports_voice_cloning() {
        return rec.tts;
    }
    if rec.tts_fallback.supports_voice_cloning() {
        return rec.tts_fallback;
    }
    ["luxtts", "qwen3-tts-12hz-0.6b-base", "chatterbox-turbo-onnx"]
        .into_iter()
        .find_map(|id| {
            lookup_speech_catalog(id).filter(|e| {
                e.supports_voice_cloning() && (!permissive_only || e.is_strict_permissive())
            })
        })
        .expect("strict Apache-2.0 voice-clone TTS entry must exist in SOTA_SPEECH_CATALOG")
}

/// Build the complete [`AudioCatalogResponse`] for a query.
pub fn build_audio_catalog_response(query: &AudioCatalogQuery) -> AudioCatalogResponse {
    let task_filter = parse_task_filter(query.task.as_deref());
    let (hw, topo, xdna_live) = resolve_hardware_and_topology(query.profile.as_deref());
    let rec = recommend_speech_stack(&hw, query.permissive_only);
    let voice_clone = pick_voice_clone_entry(&rec, query.permissive_only);

    let mut non_permissive_excluded = 0usize;
    let mut models = Vec::new();
    for entry in SOTA_SPEECH_CATALOG {
        if let Some(t) = task_filter {
            if entry.task != t {
                continue;
            }
        }
        if query.permissive_only && !entry.is_strict_permissive() {
            non_permissive_excluded += 1;
            continue;
        }
        models.push(AudioCatalogEntryDto::from(entry));
    }

    let strict_permissive_count = models.iter().filter(|m| m.strict_permissive).count();
    let xdna_detected = xdna_live.is_some() || topo.npu_device == Some(AcceleratorDevice::AmdXdna2Npu);

    AudioCatalogResponse {
        permissive_only: query.permissive_only,
        total_models: models.len(),
        strict_permissive_count,
        non_permissive_excluded,
        hardware: DetectedHardwareDto {
            profile_name: hw.name.clone(),
            primary_device: hw.primary_device,
            primary_device_name: hw.primary_device.display_name().to_string(),
            npu_device: hw.npu_device,
            npu_device_name: hw.npu_device.map(|d| d.display_name().to_string()),
            ram_mb: hw.ram_mb,
            vram_mb: hw.vram_mb,
            unified_memory: hw.unified_memory,
            topology: topo,
            xdna: XdnaUapiStatusDto {
                detected: xdna_detected,
                default_dev_path: DEFAULT_XDNA_DEV_PATH.to_string(),
                ioctl_get_info_code: format!("0x{DRM_IOCTL_AMDXDNA_GET_INFO:08X}"),
                device: xdna_live,
            },
        },
        recommended_stack: RecommendedStackDto {
            profile_name: rec.profile_name,
            strict_permissive: rec.strict_permissive,
            asr: AudioCatalogEntryDto::from(rec.asr),
            asr_fallback: AudioCatalogEntryDto::from(rec.asr_fallback),
            tts: AudioCatalogEntryDto::from(rec.tts),
            tts_fallback: AudioCatalogEntryDto::from(rec.tts_fallback),
            voice_clone: AudioCatalogEntryDto::from(voice_clone),
            full_duplex: rec.full_duplex.map(AudioCatalogEntryDto::from),
            asr_device: rec.asr_device,
            tts_device: rec.tts_device,
            full_duplex_device: rec.full_duplex_device,
            cascaded_footprint_mb: rec.cascaded_footprint_mb,
            rationale: rec.rationale,
        },
        models,
    }
}

/// `GET /v1/audio/catalog` — strict Apache-2.0/MIT speech model catalog + host hardware selector.
pub async fn get_audio_catalog(
    Query(query): Query<AudioCatalogQuery>,
) -> Json<AudioCatalogResponse> {
    Json(build_audio_catalog_response(&query))
}

/// Standalone testable Axum router exposing `GET /v1/audio/catalog`.
pub fn audio_catalog_router() -> Router {
    Router::new().route(AUDIO_CATALOG_ROUTE.path, get(get_audio_catalog))
}

#[cfg(test)]
mod tests {
    use axum::{
        body::Body,
        http::{Request as HttpRequest, StatusCode},
    };
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    use super::*;

    async fn fetch_catalog(uri: &str) -> AudioCatalogResponse {
        let resp = audio_catalog_router()
            .oneshot(
                HttpRequest::builder()
                    .method("GET")
                    .uri(uri)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[tokio::test]
    async fn audio_catalog_default_is_strict_apache2_mit_with_zero_leaks() {
        let default_resp = fetch_catalog("/v1/audio/catalog").await;
        let explicit_resp = fetch_catalog("/v1/audio/catalog?permissive_only=true").await;
        assert_eq!(default_resp.models, explicit_resp.models);
        assert!(default_resp.permissive_only);
        assert!(default_resp.total_models >= 10);
        assert_eq!(default_resp.total_models, default_resp.strict_permissive_count);
        assert!(
            default_resp.non_permissive_excluded >= 1,
            "CC-BY-4.0 opt-in models must be excluded by default"
        );

        for m in &default_resp.models {
            assert!(
                matches!(m.license.as_str(), "Apache-2.0" | "MIT"),
                "non-permissive license leaked into default catalog: {} ({})",
                m.id,
                m.license
            );
            assert!(m.strict_permissive && !m.opt_in_required);
        }
        assert!(default_resp
            .models
            .iter()
            .all(|m| m.id != "parakeet-tdt-0.6b-v3"));

        let rec = &default_resp.recommended_stack;
        assert!(rec.strict_permissive);
        assert!(rec.asr.strict_permissive && rec.asr_fallback.strict_permissive);
        assert!(rec.tts.strict_permissive && rec.tts_fallback.strict_permissive);
        assert!(rec.voice_clone.strict_permissive && rec.voice_clone.voice_cloning);
        assert!(rec.full_duplex.as_ref().is_none_or(|d| d.strict_permissive));

        assert_eq!(default_resp.hardware.xdna.default_dev_path, "/dev/accel/accel0");
        assert_eq!(default_resp.hardware.xdna.ioctl_get_info_code, "0xC0106447");
    }

    #[tokio::test]
    async fn audio_catalog_opt_in_and_hardware_auto_selection_matrix() {
        let opt_in = fetch_catalog("/v1/audio/catalog?permissive_only=false").await;
        assert!(!opt_in.permissive_only);
        assert_eq!(opt_in.non_permissive_excluded, 0);
        let parakeet = opt_in
            .models
            .iter()
            .find(|m| m.id == "parakeet-tdt-0.6b-v3")
            .expect("parakeet-tdt-0.6b-v3 must appear when permissive_only=false");
        assert_eq!(parakeet.license, "CC-BY-4.0");
        assert!(!parakeet.strict_permissive && parakeet.opt_in_required);

        for (profile, expect_asr, expect_tts, expect_xdna) in [
            ("apple", "qwen3-asr-0.6b", "luxtts", false),
            ("dgx-spark", "cohere-transcribe-2.0-nano", "qwen3-tts-12hz-0.6b-base", false),
            ("strix-halo", "telegram-tinyasr-int4", "qwen3-tts-12hz-0.6b-base", true),
            ("cpu", "telegram-tinyasr-int4", "kokoro-82m", false),
        ] {
            let res = fetch_catalog(&format!("/v1/audio/catalog?profile={profile}")).await;
            assert!(res.permissive_only);
            assert_eq!(res.recommended_stack.asr.id, expect_asr);
            assert_eq!(res.recommended_stack.tts.id, expect_tts);
            assert!(res.recommended_stack.voice_clone.voice_cloning);
            assert!(res.recommended_stack.voice_clone.strict_permissive);
            assert_eq!(res.hardware.xdna.detected, expect_xdna);
            println!(
                "[audio_catalog::matrix] profile={profile} primary={:?} npu={:?} asr={} ({}) tts={} ({}) voice_clone={} ({}) footprint_mb={}",
                res.hardware.primary_device,
                res.hardware.npu_device,
                res.recommended_stack.asr.id,
                res.recommended_stack.asr.license,
                res.recommended_stack.tts.id,
                res.recommended_stack.tts.license,
                res.recommended_stack.voice_clone.id,
                res.recommended_stack.voice_clone.license,
                res.recommended_stack.cascaded_footprint_mb,
            );
        }
    }
}
