//! Zen SKU -> HF repo -> arch registry (locked Zen 1 through Zen 7 canonical taxonomy).
//!
//! When a client sends a canonical Zen SKU (`zen7`, `zen7-coder`, `zen7-mini`,
//! `zen6`, `zen6-nano-9b`, `zen6-mini-27b`, `zen5-nano-9b`, `zen4`, `zen3`,
//! `zen2`, `zen1`, or permanent non-generational specialists) over `/v1/messages`
//! or `/v1/chat/completions`, the engine resolves the Hugging Face repo and native
//! backend arch here.
//!
//! Taxonomy invariants:
//!   - Core intelligence uses integer generations `Zen 1`–`Zen 7` publicly (`Zen 8`
//!     remains private research and is never registered as a public SKU).
//!   - No fractional generations, no `Flash` tier, and no `125B` candidate.
//!   - `Nano` denotes small dense checkpoints (`zen5-nano-9b`, `zen6-nano-0.8b/2b/4b/9b`).
//!   - `Mini` denotes verified true ternary checkpoints (`zen6-mini-2b/4b/9b/27b`,
//!     `zen7-mini-35b-a3b`).
//!   - Unverified and held checkpoints (including `zen-scribe`, `zen-vl-*`, `zen-omni*`,
//!     `zen-foley`, `zen-voyager`, `zen-nano-0.6b`, `zen5-max`) are excluded.

pub mod speech_catalog;
mod table;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::sync::OnceLock;

use table::zen_sku_table;

/// Backend modality. Matches the gateway/pricing modality taxonomy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Modality {
    Text,
    Vision,
    Audio,
    Embedding,
}

/// Which arch loads this SKU, and via which loader family.
///
/// Each `Supported*` carries the loader name string the engine accepts:
/// `Supported` = `NormalLoaderType` (text), `SupportedVision` =
/// `MultimodalLoaderType`, `SupportedAudio` = ASR/TTS/Music speech loader.
/// `Unsupported` carries a placeholder so handlers can produce a 501.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArchKind {
    Supported(&'static str),
    SupportedVision(&'static str),
    SupportedAudio(&'static str),
    Unsupported(&'static str),
}

impl ArchKind {
    pub fn name(&self) -> &'static str {
        match self {
            ArchKind::Supported(n)
            | ArchKind::SupportedVision(n)
            | ArchKind::SupportedAudio(n)
            | ArchKind::Unsupported(n) => n,
        }
    }

    /// True if the engine can load this arch (via any loader family).
    pub fn is_supported(&self) -> bool {
        !matches!(self, ArchKind::Unsupported(_))
    }
}

/// Qualification / production routing gate for a registered Zen SKU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActivationStatus {
    /// Qualified for default production traffic routing.
    Active,
    /// Registered for evaluation, pending weights, or explicit deterministic format selection; not auto-routed.
    Candidate,
    /// Private / safety-restricted pending defensive capability and safety evaluation across every representation.
    Restricted,
}

impl ActivationStatus {
    /// True only when this entry may receive automatic production traffic.
    pub fn is_production_routable(self) -> bool {
        matches!(self, Self::Active)
    }

    /// True when safety gating restricts deployment (e.g. `zen7-cyber` across every representation).
    pub fn is_restricted(self) -> bool {
        matches!(self, Self::Restricted)
    }
}

/// A single Zen SKU entry.
#[derive(Debug, Clone)]
pub struct ZenSku {
    /// User-facing SKU name or explicit format alias (e.g. `zen7`, `zen7-nvfp4`, `zen7-mini-pq2`).
    pub sku: &'static str,
    /// Canonical model identity separated from execution format (e.g. `zen7`, `zen7-coder`, `zen7-mini`).
    pub canonical_model: &'static str,
    /// Available or pinned execution representations (`nvfp4`, `fp8`, `gguf`, `pq2`, `ptq1`, `mixed-precision`).
    pub representations: &'static [&'static str],
    /// Qualification / safety activation gate controlling production routing.
    pub activation: ActivationStatus,
    /// Hugging Face repo id (e.g. `zenlm/zen7-35b-a3b`).
    pub hf_repo: &'static str,
    /// Backend arch.
    pub arch: ArchKind,
    /// Quant variant when applicable (`Q4_K_M`, `PQ2_0`, `PTQ1_0`, `NVFP4`, ...), else `None`.
    pub quant: Option<&'static str>,
    pub modality: Modality,
}

impl ZenSku {
    pub fn is_production_routable(&self) -> bool {
        self.activation.is_production_routable()
    }

    pub fn is_restricted(&self) -> bool {
        self.activation.is_restricted()
    }
}

/// SKU -> entry index. Built on first lookup.
fn index() -> &'static HashMap<&'static str, usize> {
    static IDX: OnceLock<HashMap<&'static str, usize>> = OnceLock::new();
    IDX.get_or_init(|| {
        zen_sku_table()
            .iter()
            .enumerate()
            .map(|(i, e)| (e.sku, i))
            .collect()
    })
}

/// Look up an SKU. Case-sensitive — the canonical case matches `zenCatalog`.
pub fn lookup(sku: &str) -> Option<&'static ZenSku> {
    index().get(sku).map(|&i| &zen_sku_table()[i])
}

/// Iterate every registered SKU.
pub fn all() -> &'static [ZenSku] {
    zen_sku_table()
}

/// Iterate only SKUs cleared for automatic production routing (`ActivationStatus::Active`).
pub fn production_routable() -> impl Iterator<Item = &'static ZenSku> {
    zen_sku_table()
        .iter()
        .filter(|entry| entry.is_production_routable())
}

/// Return all registered SKU entries (canonical and format-suffixed) belonging to `canonical_model`.
pub fn representations_for(canonical_model: &str) -> Vec<&'static ZenSku> {
    zen_sku_table()
        .iter()
        .filter(|entry| entry.canonical_model == canonical_model)
        .collect()
}
