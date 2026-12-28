//! Zen 5 model family module.
//!
//! Maps the canonical Zen 5 lineup onto native `hanzo-engine` loaders:
//! - **Zen 5 35B-A3B (`qwen3moe` / `quantized_qwen3_moe`):** Hybrid MoE flagship (weights pending).
//! - **Zen 5 Nano 9B (`qwen3_5`):** Live small dense 9B checkpoint (`zenlm/zen5`).

pub use crate::models::deepseek4::{
    DeepSeekV4 as Zen5FrontierModel, DeepSeekV4Config as Zen5FrontierConfig,
};
pub use crate::models::deepseek4_mtp::MtpHead as Zen5MtpHead;
pub use crate::models::quantized_deepseek4::ModelWeights as Zen5QuantizedFrontierWeights;
pub use crate::models::quantized_qwen3_moe::ModelWeights as Zen5QuantizedMoeWeights;

/// Canonical Zen 5 tiers and their native `hanzo-engine` loader arch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Zen5Tier {
    /// Small dense 9B checkpoint (`zenlm/zen5`).
    Nano,
    /// Hybrid 35B-A3B MoE flagship (`zenlm/zen5-gguf`, weights pending).
    General,
}

impl Zen5Tier {
    /// Resolve any canonical Zen 5 SKU to its native tier.
    pub fn from_sku(sku: &str) -> Option<Self> {
        let lower = sku.trim().to_ascii_lowercase();
        let norm = lower
            .rsplit_once('/')
            .map_or(lower.as_str(), |(_, tail)| tail);
        match norm {
            "zen5-nano" | "zen5-nano-9b" | "zen-5-nano-9b" => Some(Self::Nano),
            "zen5" | "zen-5" | "zen5-35b-a3b" => Some(Self::General),
            _ => None,
        }
    }

    /// Native `hanzo-engine` loader architecture name (`NormalLoaderType` / `MultimodalLoaderType`).
    pub const fn loader_arch(self) -> &'static str {
        match self {
            Self::Nano => "qwen3_5",
            Self::General => "qwen3moe",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zen5_tiers_resolve_to_native_engine_loaders() {
        assert_eq!(Zen5Tier::from_sku("zen5"), Some(Zen5Tier::General));
        assert_eq!(Zen5Tier::General.loader_arch(), "qwen3moe");
        assert_eq!(Zen5Tier::from_sku("zen5-nano-9b"), Some(Zen5Tier::Nano));
        assert_eq!(Zen5Tier::Nano.loader_arch(), "qwen3_5");
        assert_eq!(Zen5Tier::from_sku("zen5-flash"), None);
        assert_eq!(Zen5Tier::from_sku("zen5-max"), None);
    }
}
