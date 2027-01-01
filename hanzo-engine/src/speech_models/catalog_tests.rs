//! Deterministic strict Apache-2.0 / MIT speech catalog & hardware auto-selector tests.

use super::*;

#[test]
fn strict_apache2_mit_catalog_entries_and_metadata() {
    let required = [
        ("cohere-transcribe-2.0-nano", "CohereLabs/cohere-transcribe-2.0-nano", SpeechTask::Asr, SpeechLicense::Apache2, 16_000u32),
        ("telegram-tinyasr-int4", "TelegramMessenger/TinyASR", SpeechTask::Asr, SpeechLicense::Apache2, 16_000),
        ("qwen3-asr-0.6b", "Qwen/Qwen3-ASR-0.6B", SpeechTask::Asr, SpeechLicense::Apache2, 16_000),
        ("whisper-large-v3-turbo", "openai/whisper-large-v3-turbo", SpeechTask::Asr, SpeechLicense::Mit, 16_000),
        ("luxtts", "YatharthS/LuxTTS", SpeechTask::Tts, SpeechLicense::Apache2, 48_000),
        ("kokoro-82m", "hexgrad/Kokoro-82M", SpeechTask::Tts, SpeechLicense::Apache2, 24_000),
        ("qwen3-tts-0.6b", "Qwen/Qwen3-TTS-12Hz-0.6B-Base", SpeechTask::Tts, SpeechLicense::Apache2, 24_000),
        ("chatterbox-turbo", "ResembleAI/chatterbox-turbo-ONNX", SpeechTask::Tts, SpeechLicense::Mit, 24_000),
        ("tiny-voca", "n4ze3m/tiny-voca", SpeechTask::Tts, SpeechLicense::Apache2, 24_000),
        ("llada3-live", "inclusionAI/LLaDA3.0-Live", SpeechTask::FullDuplex, SpeechLicense::Apache2, 24_000),
        ("minicpm-o-5.5", "openbmb/MiniCPM-o-5_5", SpeechTask::FullDuplex, SpeechLicense::Apache2, 24_000),
        ("qwen3-omni", "Qwen/Qwen3-Omni-30B-A3B-Instruct", SpeechTask::FullDuplex, SpeechLicense::Apache2, 24_000),
    ];

    for (query, hf_repo, task, lic, sr) in required {
        let e = lookup_speech_catalog(query).unwrap_or_else(|| panic!("missing `{query}`"));
        assert_eq!(e.hf_repo, hf_repo, "hf_repo mismatch for {query}");
        assert_eq!(e.task, task, "task mismatch for {query}");
        assert_eq!(e.license, lic, "license mismatch for {query}");
        assert!(e.is_strict_permissive(), "{query} must be strict Apache-2.0/MIT");
        assert_eq!(e.sample_rate_hz, sr, "sample_rate mismatch for {query}");
        assert!(e.streaming_capable && e.capabilities.streaming_latency_ms > 0);
        assert!(e.capabilities.ram_budget_mb > 0 && e.capabilities.params_m > 0.0);
    }

    let cohere = lookup_speech_catalog("cohere-transcribe-2.0-nano").unwrap();
    assert_eq!((cohere.capabilities.params_m, cohere.capabilities.languages), (450.0, 14));
    assert_eq!(cohere.capabilities.benchmark_wer_pct, Some(5.77));
    assert!(cohere.capabilities.word_timestamps);

    let tiny = lookup_speech_catalog("telegram-tinyasr-int4").unwrap();
    assert_eq!(
        (tiny.capabilities.params_m, tiny.quant_profile.approx_footprint_mb, tiny.capabilities.languages),
        (60.0, 34, 75)
    );
    assert!(tiny.capabilities.two_pass_streaming);

    let qwen_asr = lookup_speech_catalog("qwen3-asr-0.6b").unwrap();
    assert_eq!(qwen_asr.capabilities.languages, 52);

    let lux = lookup_speech_catalog("luxtts").unwrap();
    assert!(lux.supports_voice_cloning() && lux.capabilities.clone_reference_secs == Some(3));
    assert!(lux.capabilities.ram_budget_mb < 1024 && lux.sample_rate_hz == 48_000);

    let qwen_tts = lookup_speech_catalog("qwen3-tts-0.6b").unwrap();
    assert_eq!(
        (qwen_tts.capabilities.languages, qwen_tts.capabilities.clone_reference_secs),
        (10, Some(3))
    );
    assert!(qwen_tts.supports_voice_cloning() && qwen_tts.capabilities.style_prompting);

    let chatter = lookup_speech_catalog("chatterbox-turbo").unwrap();
    assert_eq!(chatter.capabilities.params_m, 350.0);
    assert!(chatter.capabilities.paralinguistic_cues && chatter.supports_voice_cloning());

    let voca = lookup_speech_catalog("tiny-voca").unwrap();
    assert_eq!((voca.capabilities.params_m, voca.capabilities.vram_budget_mb), (4.5, 0));
}

#[test]
fn strict_permissive_mode_proves_zero_non_apache_mit_leaks() {
    let parakeet = lookup_speech_catalog("nvidia/parakeet-tdt-0.6b-v3").unwrap();
    assert_eq!(parakeet.license, SpeechLicense::CcBy4);
    assert!(parakeet.license.is_permissive());
    assert!(!parakeet.is_strict_permissive());

    let strict_all = strict_permissive_speech_catalog();
    assert!(strict_all.iter().all(|e| e.is_strict_permissive()));
    assert!(!strict_all.iter().any(|e| e.id == "parakeet-tdt-0.6b-v3"));
    assert_eq!(strict_all.len(), SOTA_SPEECH_CATALOG.len() - 1);

    for task in [SpeechTask::Asr, SpeechTask::Tts, SpeechTask::FullDuplex] {
        let entries = speech_catalog_for_task_strict(task, true);
        assert!(!entries.is_empty());
        assert!(entries.iter().all(|e| e.is_strict_permissive()));
    }

    let mut profiles = vec![
        HardwareProfile::apple_silicon_m4_max(),
        HardwareProfile::nvidia_dgx_spark_gb10(),
        HardwareProfile::amd_strix_halo(),
        HardwareProfile::intel_npu(),
        HardwareProfile::cpu_only(),
        HardwareProfile {
            name: "edge-1g-cpu".into(),
            primary_device: AcceleratorDevice::CpuSimd,
            npu_device: None,
            ram_mb: 1024,
            vram_mb: 0,
            unified_memory: false,
            prefer_voice_cloning: false,
        },
        HardwareProfile {
            name: "cuda-8g".into(),
            primary_device: AcceleratorDevice::NvidiaCuda,
            npu_device: None,
            ram_mb: 32_768,
            vram_mb: 8_192,
            unified_memory: false,
            prefer_voice_cloning: true,
        },
    ];
    for p in &mut profiles {
        for clone_pref in [true, false] {
            p.prefer_voice_cloning = clone_pref;
            let rec = recommend_speech_stack(p, true);
            assert!(rec.strict_permissive);
            assert!(rec.asr.is_strict_permissive(), "ASR leak on {}", p.name);
            assert!(rec.asr_fallback.is_strict_permissive());
            assert!(rec.tts.is_strict_permissive());
            assert!(rec.tts_fallback.is_strict_permissive());
            if let Some(fd) = rec.full_duplex {
                assert!(fd.is_strict_permissive());
            }
        }
    }

    let edge_rec = recommend_speech_stack(&profiles[5], true);
    assert_eq!(edge_rec.tts.id, "tiny-voca");
    assert!(edge_rec.full_duplex.is_none());

    // Non-strict mode unlocks CC-BY-4.0 Parakeet TDT on DGX Spark, proving the gate is active.
    let spark_relaxed = recommend_speech_stack(&HardwareProfile::nvidia_dgx_spark_gb10(), false);
    assert_eq!(spark_relaxed.asr.id, "parakeet-tdt-0.6b-v3");
    assert_eq!(spark_relaxed.asr.license, SpeechLicense::CcBy4);
}

#[test]
fn recommend_speech_stack_all_five_lab_hosts_and_print_table() {
    let hosts = [
        HardwareProfile::apple_silicon_m4_max(),
        HardwareProfile::nvidia_dgx_spark_gb10(),
        HardwareProfile::amd_strix_halo(),
        HardwareProfile::intel_npu(),
        HardwareProfile::cpu_only(),
    ];

    let recs: Vec<SpeechStackRecommendation> = hosts
        .iter()
        .map(|h| recommend_speech_stack(h, true))
        .collect();

    assert_eq!(recs[0].asr.id, "qwen3-asr-0.6b");
    assert_eq!(recs[0].tts.id, "luxtts");
    assert_eq!(recs[0].full_duplex.unwrap().id, "llada3.0-live");
    assert_eq!(recs[0].asr_device, AcceleratorDevice::AppleMetalAne);

    assert_eq!(recs[1].asr.id, "cohere-transcribe-2.0-nano");
    assert_eq!(recs[1].tts.id, "qwen3-tts-12hz-0.6b-base");
    assert_eq!(recs[1].full_duplex.unwrap().id, "qwen3-omni-30b-a3b-instruct");
    assert_eq!(recs[1].asr_device, AcceleratorDevice::NvidiaBlackwellGb10);

    assert_eq!(recs[2].asr.id, "telegram-tinyasr-int4");
    assert_eq!(recs[2].asr_device, AcceleratorDevice::AmdXdna2Npu);
    assert_eq!(recs[2].tts.id, "qwen3-tts-12hz-0.6b-base");
    assert_eq!(recs[2].tts_device, AcceleratorDevice::AmdRocmGfx1151);
    assert_eq!(recs[2].full_duplex.unwrap().id, "minicpm-o-5.5");

    assert_eq!(recs[3].asr.id, "telegram-tinyasr-int4");
    assert_eq!(recs[3].asr_device, AcceleratorDevice::IntelOpenVinoNpu);
    assert_eq!(recs[3].tts.id, "luxtts");
    assert!(recs[3].full_duplex.is_none());

    assert_eq!(recs[4].asr.id, "telegram-tinyasr-int4");
    assert_eq!(recs[4].asr_device, AcceleratorDevice::CpuSimd);
    assert_eq!(recs[4].tts.id, "kokoro-82m");
    assert_eq!(recs[4].tts_fallback.id, "tiny-voca");
    assert!(recs[4].full_duplex.is_none());

    println!("\n=== Strict Apache-2.0 / MIT Lab Speech Stack Recommendations ===");
    println!(
        "{:<6} | {:<42} | {:<36} | {:<28} | {:<32} | {:>9} | {:>6}",
        "Host", "ASR (Device)", "TTS (SR / Clone)", "Full-Duplex Omni", "Licenses", "Casc. MiB", "Strict"
    );
    println!("{}", "-".repeat(178));
    for r in &recs {
        let omni_str = r.full_duplex.map_or("cascaded-only", |e| e.id);
        let lic_str = match r.full_duplex {
            Some(o) => format!("{}/{}/{}", r.asr.license.as_spdx(), r.tts.license.as_spdx(), o.license.as_spdx()),
            None => format!("{}/{}", r.asr.license.as_spdx(), r.tts.license.as_spdx()),
        };
        let clone_tag = if r.tts.supports_voice_cloning() { "3s-clone" } else { "preset" };
        println!(
            "{:<6} | {:<42} | {:<36} | {:<28} | {:<32} | {:>9} | {:>6}",
            r.profile_name,
            format!("{} ({:?})", r.asr.id, r.asr_device),
            format!("{} ({}k/{})", r.tts.id, r.tts.sample_rate_hz / 1000, clone_tag),
            omni_str,
            lic_str,
            r.cascaded_footprint_mb,
            if r.strict_permissive { "PASS" } else { "RELAX" }
        );
    }
}
