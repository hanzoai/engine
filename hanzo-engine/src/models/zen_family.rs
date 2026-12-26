//! Canonical Zen LM generational & modality registry (`Zen 1`–`Zen 8` + permanent specialists)
//! inside `hanzo-engine`.
//!
//! Orthogonal 3-axis architecture:
//! 1. **Core Intelligence (`Zen 1`–`Zen 8`)**: generation numbers belong strictly to core models
//!    (no fractional generations, no `Flash` tier, no `125B` community-licensed candidate).
//! 2. **Depth Recurrence (`crate::recurrence`)**: generation-agnostic pass engine (`Unroll`,
//!    `Limits`, `LoopMode`, `LoopedState<M>`) composed orthogonally with generation-scoped mixers:
//!    `Zen6Loop` (single-stream `LowRank`), `Zen7Loop` (locked multi-stream open-channel), and
//!    `Zen8Loop` (evolvable continual multi-stream loop mixer).
//! 3. **Continual Learning & Memory (`crate::zen8`, `crate::memory`)**: Kai-gated `TTT-E2E`,
//!    `DeltaProduct` rank-`k` GDN, and `.plebank` memory compose orthogonally on hybrid backbones.

use crate::gguf::GGUFArchitecture;
use crate::pipeline::NormalLoaderType;
use std::str::FromStr;

/// Orthogonal depth-loop architecture supported by a Zen generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LoopArchitecture {
    /// Standard single-pass forward (no recurrent span mixer).
    None,
    /// Zen 6 single-stream `LowRank` residual mixer (`Zen6Loop`, `zen6_loop.pass_{p}.{a,b,g}`).
    Zen6Loop,
    /// Zen 7 locked multi-stream open-channel mixer + MoE router `pass_bias` (`Zen7Loop`).
    Zen7Loop,
    /// Zen 8 evolvable continual-loop mixer (`Zen8Loop`, versioned schema + TTT coupling).
    Zen8Loop,
}

/// Composable architectural capabilities for a Zen core generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ZenCapabilities {
    pub loop_arch: LoopArchitecture,
    pub continual_learning: bool,
    pub ple_memory: bool,
    pub switchable_thinking: bool,
}

/// Permanent, generation-independent specialist modalities.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ZenModality {
    Image,
    Designer,
    Asr,
    Aligner,
    Tts,
    Audio,
    Video,
    ThreeD,
    World,
    Embedding,
    Reranker,
    Guard,
    Agent,
    Router,
}

/// All eight Zen LM core intelligence generations (`Zen 1` through `Zen 8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ZenGeneration {
    /// Zen 1 — 7B Dense (Language).
    Zen1,
    /// Zen 2 — 7B Dense (Specialization).
    Zen2,
    /// Zen 3 — 8B Dense (Reasoning).
    Zen3,
    /// Zen 4 — 80B-A3B Sparse MoE Instruct (Efficiency).
    Zen4,
    /// Zen 5 — Nano 9B Dense / 35B-A3B Hybrid MoE (Multimodality).
    Zen5,
    /// Zen 6 — 27B Dense, Nano (0.8B–9B), Mini (2B–27B ternary) — 100% Apache 2.0.
    Zen6,
    /// Zen 7 — 35B-A3B Hybrid MoE Flagship, Mini (ternary), Coder, Cyber.
    Zen7,
    /// Zen 8 — Adaptive MoE Continual Learning (private research; Zen 7 backbone + `crate::zen8`).
    Zen8,
}

impl ZenGeneration {
    /// Canonical lowercase generation identifier (`"zen1"` .. `"zen8"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Zen1 => "zen1",
            Self::Zen2 => "zen2",
            Self::Zen3 => "zen3",
            Self::Zen4 => "zen4",
            Self::Zen5 => "zen5",
            Self::Zen6 => "zen6",
            Self::Zen7 => "zen7",
            Self::Zen8 => "zen8",
        }
    }

    /// Composable architectural capabilities for this generation.
    pub const fn capabilities(self) -> ZenCapabilities {
        match self {
            Self::Zen1 | Self::Zen2 => ZenCapabilities {
                loop_arch: LoopArchitecture::None,
                continual_learning: false,
                ple_memory: false,
                switchable_thinking: false,
            },
            Self::Zen3 => ZenCapabilities {
                loop_arch: LoopArchitecture::None,
                continual_learning: false,
                ple_memory: false,
                switchable_thinking: true,
            },
            Self::Zen4 => ZenCapabilities {
                loop_arch: LoopArchitecture::None,
                continual_learning: false,
                ple_memory: false,
                switchable_thinking: false,
            },
            Self::Zen5 => ZenCapabilities {
                loop_arch: LoopArchitecture::None,
                continual_learning: false,
                ple_memory: false,
                switchable_thinking: true,
            },
            Self::Zen6 => ZenCapabilities {
                loop_arch: LoopArchitecture::Zen6Loop,
                continual_learning: false,
                ple_memory: false,
                switchable_thinking: true,
            },
            Self::Zen7 => ZenCapabilities {
                loop_arch: LoopArchitecture::Zen7Loop,
                continual_learning: false,
                ple_memory: true,
                switchable_thinking: true,
            },
            Self::Zen8 => ZenCapabilities {
                loop_arch: LoopArchitecture::Zen8Loop,
                continual_learning: true,
                ple_memory: true,
                switchable_thinking: true,
            },
        }
    }

    /// Default primary text `NormalLoaderType` for this generation.
    pub const fn default_text_loader(self) -> NormalLoaderType {
        match self {
            Self::Zen1 | Self::Zen2 => NormalLoaderType::Qwen2,
            Self::Zen3 | Self::Zen4 => NormalLoaderType::Qwen3,
            Self::Zen5 => NormalLoaderType::Qwen3Moe,
            Self::Zen6 | Self::Zen7 | Self::Zen8 => NormalLoaderType::Zen6,
        }
    }

    /// Default primary `GGUFArchitecture` for this generation.
    pub const fn default_gguf_arch(self) -> GGUFArchitecture {
        match self {
            Self::Zen1 | Self::Zen2 => GGUFArchitecture::Qwen2,
            Self::Zen3 | Self::Zen4 => GGUFArchitecture::Qwen3,
            Self::Zen5 => GGUFArchitecture::Qwen3MoE,
            Self::Zen6 | Self::Zen7 | Self::Zen8 => GGUFArchitecture::Zen6,
        }
    }

    /// Infer the Zen generation from a model/SKU identifier or Hugging Face repo slug.
    pub fn from_model_id(model_id: &str) -> Option<Self> {
        let lower = model_id.trim().to_ascii_lowercase();
        let norm = lower
            .rsplit_once('/')
            .map_or(lower.as_str(), |(_, tail)| tail);
        if norm.starts_with("zen8") || norm.starts_with("zen-8") {
            Some(Self::Zen8)
        } else if norm.starts_with("zen7") || norm.starts_with("zen-7") {
            Some(Self::Zen7)
        } else if norm.starts_with("zen6") || norm.starts_with("zen-6") {
            Some(Self::Zen6)
        } else if norm.starts_with("zen5") || norm.starts_with("zen-5") {
            Some(Self::Zen5)
        } else if norm.starts_with("zen4") || norm.starts_with("zen-4") {
            Some(Self::Zen4)
        } else if norm.starts_with("zen3") || norm.starts_with("zen-3") {
            Some(Self::Zen3)
        } else if norm.starts_with("zen2") || norm.starts_with("zen-2") {
            Some(Self::Zen2)
        } else if norm.starts_with("zen1")
            || norm.starts_with("zen-1")
            || norm.starts_with("zen-")
            || norm == "zen"
        {
            Some(Self::Zen1)
        } else {
            None
        }
    }
}

/// Resolve any Zen1–Zen7 architecture alias string (`zen1`..`zen7`, `zen4moe`, `zen4next`,
/// `zen5pro`, `zen5max`) to its compiled `NormalLoaderType`.
pub fn resolve_zen_text_loader(arch: &str) -> Result<NormalLoaderType, String> {
    NormalLoaderType::from_str(&arch.trim().to_ascii_lowercase())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::speech_models::{AsrLoaderType, SpeechLoaderType};
    use crate::{EmbeddingLoaderType, MultimodalLoaderType};

    #[test]
    fn all_seven_zen_generations_resolve_natively() {
        let cases = [
            (
                "zen1",
                ZenGeneration::Zen1,
                NormalLoaderType::Qwen2,
                "qwen2",
            ),
            (
                "zen2",
                ZenGeneration::Zen2,
                NormalLoaderType::Qwen2,
                "qwen2",
            ),
            (
                "zen3",
                ZenGeneration::Zen3,
                NormalLoaderType::Qwen3,
                "qwen3",
            ),
            (
                "zen4",
                ZenGeneration::Zen4,
                NormalLoaderType::Qwen3,
                "qwen3",
            ),
            (
                "zen4moe",
                ZenGeneration::Zen4,
                NormalLoaderType::Qwen3Moe,
                "qwen3moe",
            ),
            (
                "zen4next",
                ZenGeneration::Zen4,
                NormalLoaderType::Qwen3Next,
                "qwen3next",
            ),
            (
                "zen5",
                ZenGeneration::Zen5,
                NormalLoaderType::Qwen3Moe,
                "qwen3moe",
            ),
            (
                "zen5pro",
                ZenGeneration::Zen5,
                NormalLoaderType::DeepSeekV4,
                "deepseek4",
            ),
            (
                "zen5max",
                ZenGeneration::Zen5,
                NormalLoaderType::DeepSeekV4,
                "deepseek4",
            ),
            ("zen6", ZenGeneration::Zen6, NormalLoaderType::Zen6, "zen6"),
            ("zen7", ZenGeneration::Zen7, NormalLoaderType::Zen6, "zen6"),
        ];
        for (alias, expected_gen, expected_loader, expected_gguf_canonical) in cases {
            assert_eq!(ZenGeneration::from_model_id(alias), Some(expected_gen));
            assert_eq!(resolve_zen_text_loader(alias).unwrap(), expected_loader);
            let gguf = GGUFArchitecture::from_value(alias).unwrap();
            assert_eq!(gguf.to_string(), expected_gguf_canonical);
        }

        // Verify HF class names across Zen1-Zen7
        assert_eq!(
            NormalLoaderType::from_causal_lm_name("Zen1ForCausalLM").unwrap(),
            NormalLoaderType::Qwen2
        );
        assert_eq!(
            NormalLoaderType::from_causal_lm_name("Zen2ForCausalLM").unwrap(),
            NormalLoaderType::Qwen2
        );
        assert_eq!(
            NormalLoaderType::from_causal_lm_name("Zen3ForCausalLM").unwrap(),
            NormalLoaderType::Qwen3
        );
        assert_eq!(
            NormalLoaderType::from_causal_lm_name("Zen4ForCausalLM").unwrap(),
            NormalLoaderType::Qwen3
        );
        assert_eq!(
            NormalLoaderType::from_causal_lm_name("Zen4NextForCausalLM").unwrap(),
            NormalLoaderType::Qwen3Next
        );
        assert_eq!(
            NormalLoaderType::from_causal_lm_name("Zen5ProForCausalLM").unwrap(),
            NormalLoaderType::DeepSeekV4
        );
        assert_eq!(
            NormalLoaderType::from_causal_lm_name("Zen6ForConditionalGeneration").unwrap(),
            NormalLoaderType::Zen6
        );
        assert_eq!(
            NormalLoaderType::from_causal_lm_name("Zen7ForConditionalGeneration").unwrap(),
            NormalLoaderType::Zen6
        );

        // Verify multimodal, audio, and embedding Zen aliases
        assert_eq!(
            MultimodalLoaderType::from_str("zen1-vl").unwrap(),
            MultimodalLoaderType::Qwen2VL
        );
        assert_eq!(
            MultimodalLoaderType::from_str("zen2-vl").unwrap(),
            MultimodalLoaderType::Qwen2_5VL
        );
        assert_eq!(
            MultimodalLoaderType::from_str("zen3-vl").unwrap(),
            MultimodalLoaderType::Qwen3VL
        );
        assert_eq!(
            MultimodalLoaderType::from_str("zen3-omni").unwrap(),
            MultimodalLoaderType::Qwen3Omni
        );
        assert_eq!(
            MultimodalLoaderType::from_str("zen6-nano").unwrap(),
            MultimodalLoaderType::Qwen3_5
        );
        assert_eq!(
            MultimodalLoaderType::from_str("zen6-flash").unwrap(),
            MultimodalLoaderType::Qwen3_5Moe
        );
        assert_eq!(
            AsrLoaderType::from_str("zen3-asr").unwrap(),
            AsrLoaderType::Qwen3Asr
        );
        assert_eq!(
            SpeechLoaderType::from_str("zen3-tts").unwrap(),
            SpeechLoaderType::Qwen3Tts
        );
        assert_eq!(
            SpeechLoaderType::from_str("zen-musician").unwrap(),
            SpeechLoaderType::AceStep
        );
        assert_eq!(
            EmbeddingLoaderType::from_str("zen5-embedding").unwrap(),
            EmbeddingLoaderType::Qwen3Embedding
        );
        assert_eq!(
            EmbeddingLoaderType::from_str("zen-embedding-2").unwrap(),
            EmbeddingLoaderType::EmbeddingGemma2
        );
    }

    #[test]
    fn zen1_through_zen7_published_configs_and_quant_formats_qualify() {
        use crate::models::zen7::{Zen7ActivationPolicy, Zen7ExecutionFormat, Zen7Profile};

        // 1. Hugging Face repo slugs across all 7 generations resolve deterministically.
        for (repo_id, expected_gen) in [
            ("zenlm/zen-nano", ZenGeneration::Zen1),
            ("zenlm/zen1-eco", ZenGeneration::Zen1),
            ("zenlm/zen2-coder", ZenGeneration::Zen2),
            ("zenlm/zen3-vl", ZenGeneration::Zen3),
            ("zenlm/zen4-max", ZenGeneration::Zen4),
            ("zenlm/zen5-pro", ZenGeneration::Zen5),
            ("zenlm/zen6-flash", ZenGeneration::Zen6),
            ("zenlm/zen7-35b-a3b-nvfp4", ZenGeneration::Zen7),
            ("zenlm/zen7-coder-35b-a3b-mlx-4bit", ZenGeneration::Zen7),
            ("zenlm/zen7-cyber-35b-a3b-bf16", ZenGeneration::Zen7),
        ] {
            let gen = ZenGeneration::from_model_id(repo_id).expect(repo_id);
            assert_eq!(gen, expected_gen, "repo_id={repo_id}");
            assert_eq!(
                resolve_zen_text_loader(gen.as_str()).unwrap(),
                gen.default_text_loader()
            );
            assert_eq!(
                GGUFArchitecture::from_value(gen.as_str())
                    .unwrap()
                    .to_string(),
                gen.default_gguf_arch().to_string()
            );
        }

        // 2. Upstream + ZenLM `config.json` architecture class names resolve to native loaders.
        for (arch_class, expected_loader) in [
            ("Qwen2ForCausalLM", NormalLoaderType::Qwen2),
            ("Qwen3ForCausalLM", NormalLoaderType::Qwen3),
            ("Qwen3MoeForCausalLM", NormalLoaderType::Qwen3Moe),
            ("Qwen3NextForCausalLM", NormalLoaderType::Qwen3Next),
            ("Glm4MoeForCausalLM", NormalLoaderType::GLM4Moe),
            ("DeepseekV3ForCausalLM", NormalLoaderType::DeepSeekV3),
            ("DeepseekV4ForCausalLM", NormalLoaderType::DeepSeekV4),
            (
                crate::legacy::spellings::ARCHITECTURES[0],
                NormalLoaderType::Zen6,
            ),
            (
                crate::legacy::spellings::ARCHITECTURES[1],
                NormalLoaderType::Zen6,
            ),
            ("Zen7ForCausalLM", NormalLoaderType::Zen6),
            ("Zen7MoeForConditionalGeneration", NormalLoaderType::Zen6),
        ] {
            assert_eq!(
                NormalLoaderType::from_causal_lm_name(arch_class).unwrap(),
                expected_loader,
                "arch_class={arch_class}"
            );
        }

        // 3. Published Zen 7 execution formats retain canonical profile & Cyber safety gate.
        let nvfp4 = Zen7Profile::resolve_sku("zenlm/zen7-35b-a3b-nvfp4");
        assert_eq!(nvfp4.profile, Zen7Profile::General);
        assert_eq!(nvfp4.format, Zen7ExecutionFormat::Nvfp4);
        assert_eq!(nvfp4.activation, Zen7ActivationPolicy::Candidate);

        let cyber_mlx = Zen7Profile::resolve_sku("zenlm/zen7-cyber-35b-a3b-mlx-4bit");
        assert_eq!(cyber_mlx.profile, Zen7Profile::Cyber);
        assert_eq!(cyber_mlx.format, Zen7ExecutionFormat::Mlx);
        assert!(cyber_mlx.activation.is_restricted());
        assert!(!cyber_mlx.activation.is_production_routable());

        // 4. Orthogonal capability matrix across Zen 1..Zen 8 (Zen 7 locked; Zen 8 evolvable).
        assert_eq!(ZenGeneration::from_model_id("zenlm/zen8"), Some(ZenGeneration::Zen8));
        assert_eq!(resolve_zen_text_loader("zen8").unwrap(), NormalLoaderType::Zen6);
        assert_eq!(
            GGUFArchitecture::from_value("zen8").unwrap().to_string(),
            "zen6"
        );
        assert_eq!(
            NormalLoaderType::from_causal_lm_name("Zen8ForConditionalGeneration").unwrap(),
            NormalLoaderType::Zen6
        );
        assert_eq!(
            AsrLoaderType::from_str("zen-asr").unwrap(),
            AsrLoaderType::Qwen3Asr
        );
        assert_eq!(
            SpeechLoaderType::from_str("zen-tts").unwrap(),
            SpeechLoaderType::Qwen3Tts
        );
        assert_eq!(
            MultimodalLoaderType::from_str("zen-omni").unwrap(),
            MultimodalLoaderType::Qwen3Omni
        );
        assert_eq!(
            MultimodalLoaderType::from_str("zen6-mini").unwrap(),
            MultimodalLoaderType::Qwen3_5
        );
        assert_eq!(ZenGeneration::Zen4.capabilities().switchable_thinking, false);
        assert_eq!(
            ZenGeneration::Zen6.capabilities().loop_arch,
            LoopArchitecture::Zen6Loop
        );
        assert_eq!(
            ZenGeneration::Zen7.capabilities().loop_arch,
            LoopArchitecture::Zen7Loop
        );
        assert!(!ZenGeneration::Zen7.capabilities().continual_learning);
        assert_eq!(
            ZenGeneration::Zen8.capabilities().loop_arch,
            LoopArchitecture::Zen8Loop
        );
        assert!(ZenGeneration::Zen8.capabilities().continual_learning);
        assert!(ZenGeneration::Zen8.capabilities().ple_memory);
    }
}
