use super::*;

#[test]
fn skus_are_unique() {
    let mut seen = std::collections::HashSet::new();
    for e in all() {
        assert!(seen.insert(e.sku), "duplicate SKU `{}`", e.sku);
    }
}

#[test]
fn locked_zen_1_through_7_and_permanent_specialists_resolve() {
    for sku in [
        "zen1",
        "zen2",
        "zen3",
        "zen4",
        "zen5",
        "zen5-nano-9b",
        "zen6",
        "zen6-nano",
        "zen6-nano-0.8b",
        "zen6-nano-2b",
        "zen6-nano-4b",
        "zen6-nano-9b",
        "zen6-mini-2b",
        "zen6-mini-4b",
        "zen6-mini-9b",
        "zen6-mini-27b",
        "zen7",
        "zen7-35b-a3b",
        "zen7-gguf",
        "zen7-nvfp4",
        "zen7-fp8",
        "zen7-coder",
        "zen7-coder-gguf",
        "zen7-coder-nvfp4",
        "zen7-coder-fp8",
        "zen7-cyber",
        "zen7-cyber-gguf",
        "zen7-cyber-nvfp4",
        "zen7-cyber-fp8",
        "zen7-mini",
        "zen7-mini-35b-a3b",
        "zen7-mini-pq2",
        "zen7-mini-ptq1",
        "zen7-mini-mixed",
        "zen-asr",
        "zen-asr-0.6b",
        "zen-aligner",
        "zen-tts",
        "zen-tts-0.6b",
        "zen-custom-voice",
        "zen-voice-design",
        "zen-musician",
        "zen-translator",
        "zen-embedding-0.6b",
        "zen-embedding-4b",
        "zen-embedding-8b",
        "zen-embedding-2",
        "zen-reranker-0.6b",
        "zen-reranker-4b",
        "zen-reranker-8b",
        "zen-guard-5.8b",
        "zen-guard-gen-4b",
        "zen-guard-gen-8b",
        "zen-guard-stream-0.6b",
        "zen-guard-stream-4b",
        "zen-agent-4b",
        "zen-eco-4b-instruct",
        "zen-router-0.6b",
        "zen-blog-8b",
    ] {
        let entry = lookup(sku).unwrap_or_else(|| panic!("missing SKU `{sku}`"));
        assert!(
            entry.arch.is_supported(),
            "SKU `{sku}` should be natively supported, got {:?}",
            entry.arch
        );
    }
}

#[test]
fn excludes_forbidden_held_and_private_entries() {
    for forbidden in [
        "zen6-flash",
        "zen5-flash",
        "zen5-max",
        "zen5.8",
        "zen6.5",
        "zen4.1",
        "zen4-coder-flash",
        "zen-coder-flash",
        "zen3-scribe",
        "zen-scribe",
        "zen3-omni",
        "zen5-omni",
        "zen3-vl",
        "zen2-vl",
        "zen1-vl",
        "zen-nano",
        "zen8",
    ] {
        assert!(
            lookup(forbidden).is_none(),
            "forbidden/held/private SKU `{forbidden}` must not be registered publicly"
        );
    }
}

#[test]
fn zen7_separates_identity_from_format_and_enforces_activation_gates() {
    for sku in ["zen7", "zen7-35b-a3b", "zen7-gguf"] {
        let entry = lookup(sku).unwrap();
        assert_eq!(entry.canonical_model, "zen7");
        assert!(entry.is_production_routable(), "sku={sku}");
        assert!(!entry.is_restricted(), "sku={sku}");
    }

    for (sku, canonical) in [
        ("zen5", "zen5"),
        ("zen7-nvfp4", "zen7"),
        ("zen7-fp8", "zen7"),
        ("zen7-coder", "zen7-coder"),
        ("zen7-coder-nvfp4", "zen7-coder"),
        ("zen7-mini", "zen7-mini"),
        ("zen7-mini-pq2", "zen7-mini"),
        ("zen7-mini-ptq1", "zen7-mini"),
        ("zen7-mini-mixed", "zen7-mini"),
    ] {
        let entry = lookup(sku).unwrap_or_else(|| panic!("missing `{sku}`"));
        assert_eq!(entry.canonical_model, canonical, "sku={sku}");
        assert_eq!(entry.activation, ActivationStatus::Candidate, "sku={sku}");
        assert!(!entry.is_production_routable(), "sku={sku}");
    }

    let mini = lookup("zen7-mini").unwrap();
    assert_eq!(mini.representations, &["pq2", "ptq1", "mixed-precision"]);

    let cyber_reps = representations_for("zen7-cyber");
    assert!(cyber_reps.len() >= 4);
    for entry in cyber_reps {
        assert_eq!(entry.activation, ActivationStatus::Restricted);
        assert!(entry.is_restricted());
        assert!(!entry.is_production_routable());
    }

    for entry in production_routable() {
        assert_eq!(entry.activation, ActivationStatus::Active);
        assert_ne!(entry.canonical_model, "zen7-cyber");
        assert_ne!(entry.canonical_model, "zen7-mini");
    }
}

#[test]
fn supported_arch_names_match_loaders() {
    for e in all() {
        match &e.arch {
            ArchKind::Supported(name) => assert!(
                matches!(
                    *name,
                    "qwen2"
                        | "qwen3"
                        | "qwen3moe"
                        | "qwen3next"
                        | "deepseekv3"
                        | "deepseekv4"
                        | "glm4moelite"
                        | "glm4moe"
                        | "llama"
                        | "mixtral"
                        | "gpt_oss"
                        | "zen6"
                        | "zen7"
                ),
                "SKU `{}` uses unexpected text arch `{}`",
                e.sku,
                name
            ),
            ArchKind::SupportedVision(name) => assert!(
                matches!(
                    *name,
                    "qwen2vl" | "qwen2_5vl" | "qwen3-vl" | "qwen3-omni" | "qwen3_5" | "qwen3_5moe"
                ),
                "SKU `{}` uses unexpected vision arch `{}`",
                e.sku,
                name
            ),
            ArchKind::SupportedAudio(name) => assert!(
                matches!(*name, "qwen3-asr" | "qwen3-tts" | "ace_step"),
                "SKU `{}` uses unexpected audio arch `{}`",
                e.sku,
                name
            ),
            ArchKind::Unsupported(_) => {}
        }
    }
}

#[test]
fn open_sota_speech_catalog_metadata_and_licenses_are_registered() {
    let entries = [
        ("Qwen/Qwen3-ASR-0.6B", "Apache-2.0", "qwen3_asr"),
        (
            "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
            "Apache-2.0",
            "qwen3_tts",
        ),
        (
            "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
            "Apache-2.0",
            "qwen3_tts",
        ),
        ("TelegramMessenger/TinyASR", "Apache-2.0", "tinyasr"),
        (
            "CohereLabs/cohere-transcribe-2.0-nano",
            "Apache-2.0",
            "cohere_transcribe",
        ),
        ("hexgrad/Kokoro-82M", "Apache-2.0", "kokoro"),
        ("ResembleAI/chatterbox-turbo-ONNX", "MIT", "chatterbox_turbo"),
        ("YatharthS/LuxTTS", "Apache-2.0", "lux_tts"),
        ("nvidia/parakeet-tdt-0.6b-v3", "CC-BY-4.0", "parakeet_tdt"),
    ];
    for (repo, spdx, arch) in entries {
        let entry = speech_catalog::lookup_speech(repo).expect(repo);
        assert_eq!(entry.license.as_spdx(), spdx);
        assert_eq!(entry.arch, arch);
        assert_eq!(speech_catalog::resolve_speech_hf_repo(entry.id), Some(repo));
    }
}
