//! Pure-Rust vision-preserving `zen8-nano` seed builder and verifier.
//!
//! Seeds any certified 16-bit BF16 `zen6-nano` backbone (`0.8B`, `2B`, `4B`, `9B`) into an open
//! federated `zen8-nano` round-0 manifest on `zoo.network` while keeping the multimodal vision
//! encoder (`vision_config`, `architectures`, `text_config`, image/video token bindings, and
//! quantization metadata) byte-for-byte intact.
//!
//! # Guarantees
//! - **Vision preservation (fail-closed)**: refuses to strip or mutate `vision_config` and fails
//!   closed whenever `require_vision` is true and `vision_config` is absent, null, or empty.
//! - **Frozen BF16 backbone**: base `architectures`, `vision_config`, `text_config`,
//!   `quantization_config`, and media token IDs are checked post-seed for exact equality.
//! - **Validated loop + slots + plasticity**: every seed validates against [`LoopConfig::check`],
//!   [`SlotConfig::validate_with_max_passes`], and [`Zen8RuntimeConfig::validate`].
//! - **Canonical round-0 digest**: produces a deterministic SHA-256 fingerprint over sorted
//!   canonical JSON so all peers on `zoo.network` agree on the exact round-0 seed identity.

use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

use hanzo_ml::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::models::zen7_loop::{LoopConfig, Shape as LoopShape, MAX_LOOP_PASSES};

use super::{DeltaProductConfig, SlotConfig, SlotMode, TttE2eConfig, Zen8RuntimeConfig};

/// Canonical public federated network name for open `zen8-nano` rounds.
pub const ZOO_OPEN_NETWORK: &str = "zoo.network";

/// Certified source weight dtype for frozen `zen6-nano` backbones.
pub const CERTIFIED_BACKBONE_DTYPE: &str = "bfloat16";

/// Default relative filename for recurrent loop weights beside `config.json`.
pub const DEFAULT_LOOP_WEIGHTS_FILE: &str = "zen7_loop_weights.safetensors";

/// Schema version tag recorded in the injected `"zen8"` block of `config.json`.
pub const ZEN8_NANO_SCHEMA_VERSION: u32 = 1;

/// Vision-capable conditional generation architecture names carried by `zen6-nano`.
pub const VISION_ARCHITECTURES: &[&str] = &[
    "Qwen3_5ForConditionalGeneration",
    "Zen6NanoForConditionalGeneration",
];

/// Supported certified 16-bit BF16 `zen6-nano` parameter scales for `zen8-nano` seeding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NanoScale {
    /// 0.8B compact scale (shared speculative drafter + edge multimodal model).
    #[default]
    #[serde(alias = "0.8b", alias = "0.8B", alias = "zen6-nano-0.8b", alias = "zen8-nano-0.8b")]
    Nano08B,
    /// 2B mobile and laptop scale.
    #[serde(alias = "2b", alias = "2B", alias = "zen6-nano-2b", alias = "zen8-nano-2b")]
    Nano2B,
    /// 4B balanced desktop scale.
    #[serde(alias = "4b", alias = "4B", alias = "zen6-nano-4b", alias = "zen8-nano-4b")]
    Nano4B,
    /// 9B flagship nano scale.
    #[serde(alias = "9b", alias = "9B", alias = "zen6-nano-9b", alias = "zen8-nano-9b")]
    Nano9B,
}

impl NanoScale {
    /// All four certified `zen6-nano` scales in ascending size order.
    pub const fn all() -> [Self; 4] {
        [Self::Nano08B, Self::Nano2B, Self::Nano4B, Self::Nano9B]
    }

    /// Short canonical scale label (`"0.8b"`, `"2b"`, `"4b"`, `"9b"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nano08B => "0.8b",
            Self::Nano2B => "2b",
            Self::Nano4B => "4b",
            Self::Nano9B => "9b",
        }
    }

    /// Canonical frozen `zen6-nano` source model identifier.
    pub const fn base_model_id(self) -> &'static str {
        match self {
            Self::Nano08B => "zen6-nano-0.8b",
            Self::Nano2B => "zen6-nano-2b",
            Self::Nano4B => "zen6-nano-4b",
            Self::Nano9B => "zen6-nano-9b",
        }
    }

    /// Canonical open `zen8-nano` seeded model identifier.
    pub const fn zen8_model_id(self) -> &'static str {
        match self {
            Self::Nano08B => "zen8-nano-0.8b",
            Self::Nano2B => "zen8-nano-2b",
            Self::Nano4B => "zen8-nano-4b",
            Self::Nano9B => "zen8-nano-9b",
        }
    }

    /// Expected decoder layer count of the certified `zen6-nano` backbone.
    pub const fn default_num_layers(self) -> usize {
        match self {
            Self::Nano08B | Self::Nano2B => 24,
            Self::Nano4B | Self::Nano9B => 32,
        }
    }

    /// Expected decoder hidden dimension (`d_model`) of the certified `zen6-nano` backbone.
    pub const fn default_hidden_size(self) -> usize {
        match self {
            Self::Nano08B => 1024,
            Self::Nano2B => 2048,
            Self::Nano4B => 2560,
            Self::Nano9B => 4096,
        }
    }

    /// Expected number of linear recurrent layers (3 of every 4 decoder layers).
    pub const fn default_recurrent_layers(self) -> usize {
        match self {
            Self::Nano08B | Self::Nano2B => 18,
            Self::Nano4B | Self::Nano9B => 24,
        }
    }

    /// Expected linear value head count for recurrent state transitions.
    pub const fn default_linear_value_heads(self) -> usize {
        match self {
            Self::Nano08B | Self::Nano2B => 16,
            Self::Nano4B | Self::Nano9B => 32,
        }
    }

    /// Scale-appropriate recurrent loop pass depth (`2..=MAX_LOOP_PASSES`).
    pub const fn default_loop_passes(self) -> usize {
        match self {
            Self::Nano08B => 2,
            Self::Nano2B | Self::Nano4B => 3,
            Self::Nano9B => 4,
        }
    }

    /// Default middle-core layer span `(core_start, core_end)` for recurrent passes.
    pub const fn default_core_span(self) -> (usize, usize) {
        match self {
            Self::Nano08B | Self::Nano2B => (6, 18),
            Self::Nano4B | Self::Nano9B => (8, 24),
        }
    }

    /// Default full-attention mixer layer indices inside [`Self::default_core_span`].
    pub fn default_mixer_layers(self) -> Vec<usize> {
        match self {
            Self::Nano08B | Self::Nano2B => vec![7, 11, 15],
            Self::Nano4B | Self::Nano9B => vec![11, 15, 19, 23],
        }
    }

    /// Default parameter-free [`SlotConfig`] tuned for this scale (`SlotMode::Suffix` for KV reuse).
    pub fn default_slot_config(self) -> SlotConfig {
        let (num_slots, phase1_passes, phase2_passes, top_k) = match self {
            Self::Nano08B => (4, 1, 1, 64),
            Self::Nano2B => (4, 1, 2, 128),
            Self::Nano4B => (8, 1, 2, 128),
            Self::Nano9B => (8, 2, 2, 128),
        };
        SlotConfig {
            enabled: true,
            mode: SlotMode::Suffix,
            num_slots,
            phase1_passes,
            phase2_passes,
            top_k,
            temperature: 1.0,
            hard_argmax: false,
            rms_eps: 1e-6,
            adaptive_halt_entropy: None,
        }
    }

    /// Default [`NanoLoopSpec`] sized for this scale.
    pub fn default_loop_spec(self) -> NanoLoopSpec {
        let (core_start, core_end) = self.default_core_span();
        NanoLoopSpec {
            weights_file: DEFAULT_LOOP_WEIGHTS_FILE.to_string(),
            num_passes: self.default_loop_passes(),
            core_start,
            core_end,
            mixer_layers: self.default_mixer_layers(),
            s_hat_mode: "rms_match".to_string(),
            delta_rms_match: true,
            index_reuse: false,
        }
    }

    /// Default online plasticity runtime configuration (`TTT-E2E` + rank-2 `DeltaProduct`)
    /// sized to this scale's decoder dimensions.
    pub fn default_plasticity_config(self) -> Zen8RuntimeConfig {
        let (d_hidden, inner_steps) = match self {
            Self::Nano08B => (128, 8),
            Self::Nano2B => (192, 12),
            Self::Nano4B | Self::Nano9B => (256, 16),
        };
        let ttt = TttE2eConfig {
            d_model: self.default_hidden_size(),
            d_hidden,
            inner_steps,
            ..TttE2eConfig::default()
        };
        let mut dp = DeltaProductConfig::rank2(self.default_linear_value_heads(), 128, 128);
        dp.kai_write_skip_threshold = 0.05;
        Zen8RuntimeConfig {
            enabled: true,
            ttt_e2e: Some(ttt),
            deltaproduct: Some(dp),
            num_recurrent_layers: self.default_recurrent_layers(),
        }
    }
}

impl fmt::Display for NanoScale {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for NanoScale {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        let norm = s.trim().to_ascii_lowercase();
        let tail = norm.rsplit_once('/').map_or(norm.as_str(), |(_, t)| t);
        match tail {
            "0.8b" | "nano08b" | "nano_08b" | "zen6-nano-0.8b" | "zen8-nano-0.8b" => {
                Ok(Self::Nano08B)
            }
            "2b" | "nano2b" | "nano_2b" | "zen6-nano-2b" | "zen8-nano-2b" => Ok(Self::Nano2B),
            "4b" | "nano4b" | "nano_4b" | "zen6-nano-4b" | "zen8-nano-4b" => Ok(Self::Nano4B),
            "9b" | "nano9b" | "nano_9b" | "zen6-nano-9b" | "zen8-nano-9b" => Ok(Self::Nano9B),
            other => Err(format!(
                "unknown zen8-nano scale `{other}`; expected one of 0.8b, 2b, 4b, 9b"
            )),
        }
    }
}

/// Recurrent loop specification for a seeded `zen8-nano` checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct NanoLoopSpec {
    /// Relative sidecar weights filename beside `config.json`.
    pub weights_file: String,
    /// Number of recurrent span passes (`2..=MAX_LOOP_PASSES`).
    pub num_passes: usize,
    /// Inclusive start layer of the recurrent core span.
    pub core_start: usize,
    /// Exclusive end layer of the recurrent core span.
    pub core_end: usize,
    /// Strictly increasing full-attention mixer layer indices inside `core_start..core_end`.
    pub mixer_layers: Vec<usize>,
    /// State normalization mode (`"rms_match"` or `"mul_ref_rms"`).
    pub s_hat_mode: String,
    /// Whether entry and mixer deltas match target RMS scale.
    pub delta_rms_match: bool,
    /// Whether passes `p >= 1` reuse pass-0 sparse index selection.
    pub index_reuse: bool,
}

impl Default for NanoLoopSpec {
    fn default() -> Self {
        NanoScale::default().default_loop_spec()
    }
}

impl NanoLoopSpec {
    /// Validate loop bounds, mixer monotonicity, safe relative weights filename, and optional
    /// total backbone layer ceiling.
    pub fn validate(&self, total_layers: Option<usize>) -> Result<()> {
        let trimmed = self.weights_file.trim();
        if trimmed.is_empty()
            || trimmed != self.weights_file
            || trimmed == "."
            || trimmed.contains('/')
            || trimmed.contains('\\')
            || trimmed.contains("..")
            || trimmed.contains(':')
            || self.weights_file.chars().any(char::is_control)
        {
            hanzo_ml::bail!(
                "NanoLoopSpec: weights_file `{}` must be a clean relative filename",
                self.weights_file
            );
        }
        if self.num_passes < 2 || self.num_passes > MAX_LOOP_PASSES {
            hanzo_ml::bail!(
                "NanoLoopSpec: num_passes ({}) must be in 2..={MAX_LOOP_PASSES}",
                self.num_passes
            );
        }
        if self.core_start >= self.core_end {
            hanzo_ml::bail!(
                "NanoLoopSpec: core_start ({}) must be < core_end ({})",
                self.core_start,
                self.core_end
            );
        }
        if let Some(layers) = total_layers {
            if self.core_end > layers {
                hanzo_ml::bail!(
                    "NanoLoopSpec: span {}..{} exceeds backbone layer count ({layers})",
                    self.core_start,
                    self.core_end
                );
            }
        }
        if self.mixer_layers.is_empty() {
            hanzo_ml::bail!("NanoLoopSpec: mixer_layers must be non-empty");
        }
        let mut prev: Option<usize> = None;
        for &layer in &self.mixer_layers {
            if !(self.core_start..self.core_end).contains(&layer) {
                hanzo_ml::bail!(
                    "NanoLoopSpec: mixer layer {layer} is outside core span {}..{}",
                    self.core_start,
                    self.core_end
                );
            }
            if let Some(p) = prev {
                if layer <= p {
                    hanzo_ml::bail!(
                        "NanoLoopSpec: mixer_layers must be strictly increasing ({:?})",
                        self.mixer_layers
                    );
                }
            }
            prev = Some(layer);
        }
        if !matches!(self.s_hat_mode.as_str(), "rms_match" | "mul_ref_rms") {
            hanzo_ml::bail!(
                "NanoLoopSpec: unsupported s_hat_mode `{}` (expected rms_match or mul_ref_rms)",
                self.s_hat_mode
            );
        }
        Ok(())
    }

    /// Materialize and validate a runtime [`LoopConfig`] matching `total_layers`, `hidden`, and
    /// `slots`. Dense `zen6-nano` backbones pass `experts = 1`.
    pub(crate) fn to_loop_config(
        &self,
        total_layers: usize,
        hidden: usize,
        experts: usize,
        slots: Option<SlotConfig>,
    ) -> Result<LoopConfig> {
        self.validate(Some(total_layers))?;
        let experts = experts.max(1);
        let cfg = LoopConfig {
            architecture: None,
            weights_file: self.weights_file.clone(),
            num_passes: self.num_passes,
            core_start: self.core_start,
            core_end: self.core_end,
            mixer_layers: self.mixer_layers.clone(),
            s_hat_mode: self.s_hat_mode.clone(),
            delta_rms_match: self.delta_rms_match,
            pass_bias_shape: vec![self.num_passes - 1, self.core_end - self.core_start, experts],
            sha256: None,
            loop_cd_omega: 0.0,
            token_gate: None,
            kv_share: None,
            index_reuse: self.index_reuse,
            prefix_register: None,
            slots,
        };
        let shape = LoopShape {
            streams: 1,
            hidden: hidden.max(1),
            layers: total_layers,
            experts,
        };
        cfg.check(&shape)?;
        Ok(cfg)
    }
}

/// Open federated seed registration settings for `zoo.network`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FederatedSeedConfig {
    /// Open federated network identifier (`"zoo.network"` by default).
    pub open_network: String,
    /// Federated round index (`0` for the initial certified seed).
    pub round: u64,
    /// Certified backbone weight dtype (`"bfloat16"` by default).
    pub backbone_dtype: String,
    /// Optional explicit SHA-256 digest (64 hex chars) of the frozen certified BF16 backbone.
    /// When omitted, [`seed_nano_config`] derives a deterministic canonical SHA-256 from the base
    /// `config.json`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backbone_sha256: Option<String>,
    /// Enforces that the certified BF16 `zen6-nano` backbone remains frozen (`true` required).
    pub frozen_backbone: bool,
}

impl Default for FederatedSeedConfig {
    fn default() -> Self {
        Self {
            open_network: ZOO_OPEN_NETWORK.to_string(),
            round: 0,
            backbone_dtype: CERTIFIED_BACKBONE_DTYPE.to_string(),
            backbone_sha256: None,
            frozen_backbone: true,
        }
    }
}

impl FederatedSeedConfig {
    /// Validate federated network identity, dtype, frozen-backbone flag, and optional SHA-256 hex.
    pub fn validate(&self) -> Result<()> {
        if self.open_network.trim().is_empty() {
            hanzo_ml::bail!("FederatedSeedConfig: open_network must be non-empty");
        }
        if self.backbone_dtype.trim().is_empty() {
            hanzo_ml::bail!("FederatedSeedConfig: backbone_dtype must be non-empty");
        }
        if !self.frozen_backbone {
            hanzo_ml::bail!(
                "FederatedSeedConfig: frozen_backbone must be true when seeding from certified zen6-nano"
            );
        }
        if let Some(ref digest) = self.backbone_sha256 {
            validate_sha256_hex(digest, "FederatedSeedConfig::backbone_sha256")?;
        }
        Ok(())
    }
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct NanoSeedConfigWire {
    #[serde(default)]
    scale: NanoScale,
    #[serde(default = "default_true")]
    preserve_vision: bool,
    #[serde(default = "default_true")]
    require_vision: bool,
    #[serde(default)]
    loop_spec: Option<NanoLoopSpec>,
    #[serde(default)]
    slots: Option<SlotConfig>,
    #[serde(default)]
    plasticity: Option<Zen8RuntimeConfig>,
    #[serde(default)]
    federated: Option<FederatedSeedConfig>,
}

impl From<NanoSeedConfigWire> for NanoSeedConfig {
    fn from(wire: NanoSeedConfigWire) -> Self {
        let defaults = Self::for_scale(wire.scale);
        Self {
            scale: wire.scale,
            preserve_vision: wire.preserve_vision,
            require_vision: wire.require_vision,
            loop_spec: wire.loop_spec.unwrap_or(defaults.loop_spec),
            slots: wire.slots.unwrap_or(defaults.slots),
            plasticity: wire.plasticity.unwrap_or(defaults.plasticity),
            federated: wire.federated.unwrap_or(defaults.federated),
        }
    }
}

/// Complete configuration for seeding a frozen certified 16-bit BF16 `zen6-nano` checkpoint into
/// a vision-preserving `zen8-nano` round-0 checkpoint on `zoo.network`.
///
/// Deserialization is scale-aware: omitting `loop_spec`, `slots`, or `plasticity` fills those
/// fields from [`NanoSeedConfig::for_scale`] for the declared `scale`, while rejecting unknown
/// fields fail-closed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(from = "NanoSeedConfigWire")]
pub struct NanoSeedConfig {
    /// Certified `zen6-nano` scale (`0.8B`, `2B`, `4B`, `9B`).
    pub scale: NanoScale,
    /// Must remain `true`: prohibits stripping or mutating the multimodal vision encoder.
    pub preserve_vision: bool,
    /// Fail closed in [`seed_nano_config`] if `vision_config` is absent from `base_config_json`.
    pub require_vision: bool,
    /// Recurrent loop configuration sized for `scale`.
    pub loop_spec: NanoLoopSpec,
    /// Parameter-free recurrent slot memory configuration (`SlotMode::Suffix` default).
    pub slots: SlotConfig,
    /// Online plasticity configuration (`TTT-E2E` + rank-`k` `DeltaProduct`).
    pub plasticity: Zen8RuntimeConfig,
    /// Open federated round manifest metadata (`zoo.network`, `round = 0`).
    pub federated: FederatedSeedConfig,
}

impl Default for NanoSeedConfig {
    fn default() -> Self {
        Self::for_scale(NanoScale::default())
    }
}

impl NanoSeedConfig {
    /// Construct a validated vision-preserving seed configuration for `scale`.
    pub fn for_scale(scale: NanoScale) -> Self {
        Self {
            scale,
            preserve_vision: true,
            require_vision: true,
            loop_spec: scale.default_loop_spec(),
            slots: scale.default_slot_config(),
            plasticity: scale.default_plasticity_config(),
            federated: FederatedSeedConfig::default(),
        }
    }

    /// Select slot placement mode (`Suffix`, `Prefix`, or `Fixed`).
    pub fn with_slot_mode(mut self, mode: SlotMode) -> Self {
        self.slots.mode = mode;
        self
    }

    /// Attach a verified 64-hex SHA-256 digest for the frozen certified BF16 backbone weights.
    pub fn with_backbone_sha256(mut self, sha256: impl Into<String>) -> Self {
        self.federated.backbone_sha256 = Some(sha256.into());
        self
    }

    /// Override the federated round index (default `0`).
    pub fn with_round(mut self, round: u64) -> Self {
        self.federated.round = round;
        self
    }

    /// Validate all seed invariants fail-closed.
    pub fn validate(&self) -> Result<()> {
        if !self.preserve_vision {
            hanzo_ml::bail!(
                "NanoSeedConfig: preserve_vision must be true; zen8-nano never strips the vision encoder"
            );
        }
        self.loop_spec.validate(None)?;
        self.slots.validate_with_max_passes(MAX_LOOP_PASSES)?;
        self.plasticity.validate()?;
        self.federated.validate()?;
        Ok(())
    }
}

/// Public round manifest emitted by [`seed_nano_config`] for `zoo.network` registration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FederatedRoundManifest {
    pub schema_version: u32,
    pub open_network: String,
    pub round: u64,
    pub scale: NanoScale,
    pub base_model_id: String,
    pub seeded_model_id: String,
    pub backbone_dtype: String,
    pub frozen_backbone: bool,
    pub backbone_sha256: String,
    pub vision_preserved: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision_config_sha256: Option<String>,
    pub architectures: Vec<String>,
    pub loop_passes: usize,
    pub slot_mode: SlotMode,
    pub num_slots: usize,
    pub seed_sha256: String,
}

/// Output of [`seed_nano_config`]: the vision-preserving seeded `config.json`, round-0 federated
/// manifest, and deterministic canonical SHA-256 fingerprint.
#[derive(Debug, Clone, PartialEq)]
pub struct SeededNanoConfig {
    /// Complete seeded `config.json` with untouched base fields plus validated `"zen8"` block.
    pub config_json: Value,
    /// Open federated round manifest ready for `zoo.network` round-0 registration.
    pub manifest: FederatedRoundManifest,
    /// Deterministic canonical SHA-256 hex digest of `config_json` (matches `manifest.seed_sha256`).
    pub seed_sha256: String,
}

/// Validate a 64-character hexadecimal SHA-256 string (rejecting leading/trailing whitespace).
fn validate_sha256_hex(digest: &str, label: &str) -> Result<String> {
    if digest.trim() != digest
        || digest.len() != 64
        || !digest.bytes().all(|b| b.is_ascii_hexdigit())
    {
        hanzo_ml::bail!("{label}: expected 64 hex characters with no whitespace, got `{digest}`");
    }
    Ok(digest.to_ascii_lowercase())
}

/// Write a `serde_json::Value` in deterministic canonical key-sorted JSON form, normalizing
/// IEEE-754 negative zero (`-0.0`) to `0.0`.
fn write_canonical_json(value: &Value, out: &mut Vec<u8>) -> Result<()> {
    match value {
        Value::Null | Value::Bool(_) | Value::String(_) => {
            serde_json::to_writer(&mut *out, value)
                .map_err(|e| hanzo_ml::Error::Msg(format!("canonical json encode: {e}")))?;
        }
        Value::Number(n) => {
            if let Some(f) = n.as_f64() {
                if f == 0.0 && f.is_sign_negative() {
                    out.extend_from_slice(b"0.0");
                    return Ok(());
                }
            }
            serde_json::to_writer(&mut *out, n)
                .map_err(|e| hanzo_ml::Error::Msg(format!("canonical json encode: {e}")))?;
        }
        Value::Array(items) => {
            out.push(b'[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(b',');
                }
                write_canonical_json(item, out)?;
            }
            out.push(b']');
        }
        Value::Object(map) => {
            let sorted: BTreeMap<&str, &Value> =
                map.iter().map(|(k, v)| (k.as_str(), v)).collect();
            out.push(b'{');
            for (idx, (k, v)) in sorted.into_iter().enumerate() {
                if idx > 0 {
                    out.push(b',');
                }
                serde_json::to_writer(&mut *out, k)
                    .map_err(|e| hanzo_ml::Error::Msg(format!("canonical json key: {e}")))?;
                out.push(b':');
                write_canonical_json(v, out)?;
            }
            out.push(b'}');
        }
    }
    Ok(())
}

/// Compute a deterministic canonical SHA-256 hex digest over any `serde_json::Value`,
/// independent of JSON object key insertion order.
pub fn canonical_json_sha256(value: &Value) -> Result<String> {
    let mut buf = Vec::new();
    write_canonical_json(value, &mut buf)?;
    let digest = Sha256::digest(&buf);
    Ok(hex::encode(digest))
}

fn extract_usize_field(obj: &Map<String, Value>, key: &str) -> Result<Option<usize>> {
    let Some(val) = obj.get(key) else {
        return Ok(None);
    };
    let Some(raw) = val.as_u64() else {
        hanzo_ml::bail!("base_config_json: text_config.{key} must be a non-negative integer");
    };
    let n = usize::try_from(raw)
        .map_err(|_| hanzo_ml::Error::Msg(format!("text_config.{key} ({raw}) overflows usize")))?;
    Ok(Some(n))
}

fn extract_architectures(obj: &Map<String, Value>) -> Result<Vec<String>> {
    let Some(val) = obj.get("architectures") else {
        return Ok(Vec::new());
    };
    let Some(arr) = val.as_array() else {
        hanzo_ml::bail!("base_config_json: architectures must be a JSON array of strings");
    };
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let Some(s) = item.as_str() else {
            hanzo_ml::bail!("base_config_json: architectures[{idx}] must be a string");
        };
        if s.trim().is_empty() {
            hanzo_ml::bail!("base_config_json: architectures[{idx}] must be non-empty");
        }
        out.push(s.to_string());
    }
    Ok(out)
}

/// Seed a frozen certified 16-bit BF16 `zen6-nano` `config.json` into a vision-preserving
/// `zen8-nano` round-0 configuration and `zoo.network` federated manifest.
///
/// # Invariants
/// - Never mutates `architectures`, `vision_config`, `text_config`, `quantization_config`,
///   `quantization`, `modules`, or multimodal media token IDs.
/// - Fails closed when `cfg.require_vision` is true and `vision_config` is absent, null, or empty.
/// - Fails closed when `base_config_json` already contains a `"zen8"` block (prevents silent
///   double-seeding).
/// - Validates the loop span against `text_config.num_hidden_layers` (when present) and runs
///   [`LoopConfig::check`] so seeded configs are always runtime-valid.
pub fn seed_nano_config(
    base_config_json: &Value,
    cfg: &NanoSeedConfig,
) -> Result<SeededNanoConfig> {
    cfg.validate()?;

    let Some(base_obj) = base_config_json.as_object() else {
        hanzo_ml::bail!("seed_nano_config: base_config_json must be a JSON object");
    };
    if base_obj.contains_key("zen8") {
        hanzo_ml::bail!(
            "seed_nano_config: base_config_json already contains a `zen8` block; start from an unmodified certified zen6-nano config"
        );
    }
    if base_obj.get("zen7_loop").is_some_and(|v| !v.is_null()) {
        hanzo_ml::bail!(
            "seed_nano_config: base_config_json already contains a `zen7_loop` block; start from an unmodified certified zen6-nano config"
        );
    }

    // Verify vision_config presence and shape before any mutation.
    let base_vision = match base_obj.get("vision_config") {
        None | Some(Value::Null) => {
            if cfg.require_vision {
                hanzo_ml::bail!(
                    "seed_nano_config: require_vision is true but base_config_json is missing `vision_config`"
                );
            }
            None
        }
        Some(Value::Object(vmap)) => {
            if vmap.is_empty() && cfg.require_vision {
                hanzo_ml::bail!(
                    "seed_nano_config: require_vision is true but `vision_config` is empty"
                );
            }
            Some(base_obj.get("vision_config").expect("present"))
        }
        Some(_) => {
            hanzo_ml::bail!("seed_nano_config: `vision_config` must be a JSON object");
        }
    };
    let vision_preserved = base_vision.is_some();
    let vision_config_sha256 = base_vision.map(canonical_json_sha256).transpose()?;

    let architectures = extract_architectures(base_obj)?;

    // Resolve backbone layer count and hidden size for strict LoopConfig validation.
    let (backbone_layers, backbone_hidden) = match base_obj.get("text_config") {
        Some(Value::Object(tmap)) => {
            let layers = extract_usize_field(tmap, "num_hidden_layers")?
                .unwrap_or_else(|| cfg.scale.default_num_layers());
            let hidden = extract_usize_field(tmap, "hidden_size")?
                .unwrap_or_else(|| cfg.scale.default_hidden_size());
            (layers, hidden)
        }
        Some(_) => {
            hanzo_ml::bail!("seed_nano_config: `text_config` must be a JSON object when present");
        }
        None => (
            cfg.scale.default_num_layers(),
            cfg.scale.default_hidden_size(),
        ),
    };

    // Materialize and check the runtime LoopConfig against the actual backbone shape.
    let _checked_loop = cfg.loop_spec.to_loop_config(
        backbone_layers,
        backbone_hidden,
        1,
        Some(cfg.slots.clone()),
    )?;
    if cfg.plasticity.enabled {
        if let Some(ref ttt) = cfg.plasticity.ttt_e2e {
            if ttt.d_model != backbone_hidden {
                hanzo_ml::bail!(
                    "seed_nano_config: plasticity.ttt_e2e.d_model ({}) != backbone hidden_size ({backbone_hidden})",
                    ttt.d_model
                );
            }
        }
    }

    let backbone_sha256 = match &cfg.federated.backbone_sha256 {
        Some(explicit) => validate_sha256_hex(explicit, "FederatedSeedConfig::backbone_sha256")?,
        None => canonical_json_sha256(base_config_json)?,
    };

    let open_network = cfg.federated.open_network.trim().to_string();
    let backbone_dtype = cfg.federated.backbone_dtype.trim().to_string();

    let zen8_block = serde_json::json!({
        "schema_version": ZEN8_NANO_SCHEMA_VERSION,
        "scale": cfg.scale,
        "base_model_id": cfg.scale.base_model_id(),
        "seeded_model_id": cfg.scale.zen8_model_id(),
        "preserve_vision": true,
        "vision_preserved": vision_preserved,
        "vision_config_sha256": vision_config_sha256,
        "loop": cfg.loop_spec,
        "slots": cfg.slots,
        "plasticity": cfg.plasticity,
        "federated": {
            "open_network": open_network,
            "round": cfg.federated.round,
            "backbone_dtype": backbone_dtype,
            "backbone_sha256": backbone_sha256,
            "frozen_backbone": cfg.federated.frozen_backbone,
            "vision_preserved": vision_preserved,
        }
    });

    let mut seeded_map = base_obj.clone();
    seeded_map.insert("zen8".to_string(), zen8_block);
    let seeded_json = Value::Object(seeded_map);
    let seed_sha256 = canonical_json_sha256(&seeded_json)?;
    let manifest = FederatedRoundManifest {
        schema_version: ZEN8_NANO_SCHEMA_VERSION,
        open_network,
        round: cfg.federated.round,
        scale: cfg.scale,
        base_model_id: cfg.scale.base_model_id().to_string(),
        seeded_model_id: cfg.scale.zen8_model_id().to_string(),
        backbone_dtype,
        frozen_backbone: cfg.federated.frozen_backbone,
        backbone_sha256,
        vision_preserved,
        vision_config_sha256,
        architectures,
        loop_passes: cfg.loop_spec.num_passes,
        slot_mode: cfg.slots.mode,
        num_slots: cfg.slots.num_slots,
        seed_sha256: seed_sha256.clone(),
    };

    let seeded = SeededNanoConfig {
        config_json: seeded_json,
        manifest,
        seed_sha256,
    };

    // Belt-and-suspenders full verification of base immutability, injected block, and manifest.
    verify_seeded_nano_config(base_config_json, &seeded)?;

    Ok(seeded)
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Zen8InjectedFederated {
    open_network: String,
    round: u64,
    backbone_dtype: String,
    backbone_sha256: String,
    frozen_backbone: bool,
    vision_preserved: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Zen8InjectedBlock {
    schema_version: u32,
    scale: NanoScale,
    base_model_id: String,
    seeded_model_id: String,
    preserve_vision: bool,
    vision_preserved: bool,
    #[serde(default)]
    vision_config_sha256: Option<String>,
    #[serde(rename = "loop")]
    loop_spec: NanoLoopSpec,
    slots: SlotConfig,
    plasticity: Zen8RuntimeConfig,
    federated: Zen8InjectedFederated,
}

/// Independently verify that `seeded` is a valid, untampered round seed derived from
/// `base_config_json`:
/// - Every top-level key in `base_config_json` is preserved identically and `"zen8"` is the sole
///   added top-level key.
/// - `vision_config`, `vision_preserved`, and `vision_config_sha256` match `base_config_json`
///   byte-for-byte in both vision-present and vision-absent cases.
/// - `config_json["zen8"]` deserializes cleanly with `deny_unknown_fields` and passes
///   [`LoopConfig::check`], [`SlotConfig::validate_with_max_passes`],
///   [`Zen8RuntimeConfig::validate`], `d_model == hidden_size`, `preserve_vision == true`, and
///   `frozen_backbone == true`.
/// - Every field in `seeded.manifest` agrees with `config_json["zen8"]`, `base_config_json`, and
///   the recomputed canonical SHA-256 `seed_sha256`.
pub fn verify_seeded_nano_config(
    base_config_json: &Value,
    seeded: &SeededNanoConfig,
) -> Result<()> {
    let Some(base_obj) = base_config_json.as_object() else {
        hanzo_ml::bail!("verify_seeded_nano_config: base_config_json must be a JSON object");
    };
    let Some(seeded_obj) = seeded.config_json.as_object() else {
        hanzo_ml::bail!("verify_seeded_nano_config: seeded.config_json must be a JSON object");
    };
    if base_obj.contains_key("zen8") {
        hanzo_ml::bail!(
            "verify_seeded_nano_config: base_config_json already contains a `zen8` block"
        );
    }

    // 1. Every key in base_config_json must be preserved identically and `"zen8"` must be the
    //    sole added top-level key (no mutated non-protected keys or extra injected keys).
    for (key, base_val) in base_obj {
        match seeded_obj.get(key) {
            Some(seeded_val) if seeded_val == base_val => {}
            Some(_) => hanzo_ml::bail!(
                "verify_seeded_nano_config: base field `{key}` was mutated in seeded config"
            ),
            None => hanzo_ml::bail!(
                "verify_seeded_nano_config: base field `{key}` was removed from seeded config"
            ),
        }
    }
    let Some(zen8_val) = seeded_obj.get("zen8") else {
        hanzo_ml::bail!("verify_seeded_nano_config: seeded.config_json is missing `zen8` block");
    };
    for key in seeded_obj.keys() {
        if key != "zen8" && !base_obj.contains_key(key) {
            hanzo_ml::bail!(
                "verify_seeded_nano_config: unexpected extra top-level key `{key}` in seeded config"
            );
        }
    }

    // 2. Canonical SHA-256 over the full seeded config must match both recorded digests.
    let recomputed = canonical_json_sha256(&seeded.config_json)?;
    if recomputed != seeded.seed_sha256 || recomputed != seeded.manifest.seed_sha256 {
        hanzo_ml::bail!(
            "verify_seeded_nano_config: canonical seed_sha256 mismatch (recomputed={recomputed}, recorded={}, manifest={})",
            seeded.seed_sha256,
            seeded.manifest.seed_sha256
        );
    }

    // 3. Independently parse & validate the injected `zen8` block.
    let block: Zen8InjectedBlock = serde_json::from_value(zen8_val.clone()).map_err(|e| {
        hanzo_ml::Error::Msg(format!(
            "verify_seeded_nano_config: malformed `zen8` block: {e}"
        ))
    })?;
    if block.schema_version != ZEN8_NANO_SCHEMA_VERSION {
        hanzo_ml::bail!(
            "verify_seeded_nano_config: unsupported zen8.schema_version ({})",
            block.schema_version
        );
    }
    if !block.preserve_vision {
        hanzo_ml::bail!("verify_seeded_nano_config: zen8.preserve_vision must be true");
    }
    if !block.federated.frozen_backbone {
        hanzo_ml::bail!("verify_seeded_nano_config: zen8.federated.frozen_backbone must be true");
    }
    if block.federated.open_network.trim().is_empty()
        || block.federated.open_network.trim() != block.federated.open_network
    {
        hanzo_ml::bail!("verify_seeded_nano_config: zen8.federated.open_network is invalid");
    }
    if block.federated.backbone_dtype.trim().is_empty()
        || block.federated.backbone_dtype.trim() != block.federated.backbone_dtype
    {
        hanzo_ml::bail!("verify_seeded_nano_config: zen8.federated.backbone_dtype is invalid");
    }
    validate_sha256_hex(
        &block.federated.backbone_sha256,
        "verify_seeded_nano_config(zen8.federated.backbone_sha256)",
    )?;
    if block.base_model_id != block.scale.base_model_id()
        || block.seeded_model_id != block.scale.zen8_model_id()
    {
        hanzo_ml::bail!(
            "verify_seeded_nano_config: model IDs ({}, {}) do not match scale {:?}",
            block.base_model_id,
            block.seeded_model_id,
            block.scale
        );
    }

    // 4. Independently validate vision_config presence & canonical SHA-256 against base_config_json.
    let expected_vision_sha = match base_obj.get("vision_config") {
        None | Some(Value::Null) => None,
        Some(v @ Value::Object(_)) => Some(canonical_json_sha256(v)?),
        Some(_) => {
            hanzo_ml::bail!("verify_seeded_nano_config: base `vision_config` must be a JSON object")
        }
    };
    let expected_vision_preserved = expected_vision_sha.is_some();
    if block.vision_preserved != expected_vision_preserved
        || block.federated.vision_preserved != expected_vision_preserved
        || block.vision_config_sha256 != expected_vision_sha
    {
        hanzo_ml::bail!(
            "verify_seeded_nano_config: zen8 vision metadata disagrees with base vision_config"
        );
    }

    // 5. Independently validate loop, slots, and plasticity invariants against the backbone shape.
    let (backbone_layers, backbone_hidden) = match base_obj.get("text_config") {
        Some(Value::Object(tmap)) => {
            let layers = extract_usize_field(tmap, "num_hidden_layers")?
                .unwrap_or_else(|| block.scale.default_num_layers());
            let hidden = extract_usize_field(tmap, "hidden_size")?
                .unwrap_or_else(|| block.scale.default_hidden_size());
            (layers, hidden)
        }
        Some(_) => {
            hanzo_ml::bail!("verify_seeded_nano_config: base `text_config` must be a JSON object")
        }
        None => (
            block.scale.default_num_layers(),
            block.scale.default_hidden_size(),
        ),
    };
    block.slots.validate_with_max_passes(MAX_LOOP_PASSES)?;
    let _checked_loop = block.loop_spec.to_loop_config(
        backbone_layers,
        backbone_hidden,
        1,
        Some(block.slots.clone()),
    )?;
    block.plasticity.validate()?;
    if block.plasticity.enabled {
        if let Some(ref ttt) = block.plasticity.ttt_e2e {
            if ttt.d_model != backbone_hidden {
                hanzo_ml::bail!(
                    "verify_seeded_nano_config: zen8.plasticity.ttt_e2e.d_model ({}) != backbone hidden_size ({backbone_hidden})",
                    ttt.d_model
                );
            }
        }
    }

    // 6. Cross-check every FederatedRoundManifest field against base_config_json + zen8 block.
    let expected_architectures = extract_architectures(base_obj)?;
    let m = &seeded.manifest;
    if m.schema_version != block.schema_version
        || m.open_network != block.federated.open_network
        || m.round != block.federated.round
        || m.scale != block.scale
        || m.base_model_id != block.base_model_id
        || m.seeded_model_id != block.seeded_model_id
        || m.backbone_dtype != block.federated.backbone_dtype
        || m.frozen_backbone != block.federated.frozen_backbone
        || m.backbone_sha256 != block.federated.backbone_sha256
        || m.vision_preserved != expected_vision_preserved
        || m.vision_config_sha256 != expected_vision_sha
        || m.architectures != expected_architectures
        || m.loop_passes != block.loop_spec.num_passes
        || m.slot_mode != block.slots.mode
        || m.num_slots != block.slots.num_slots
    {
        hanzo_ml::bail!(
            "verify_seeded_nano_config: FederatedRoundManifest fields disagree with seeded config `zen8` block"
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision_models::qwen3_5::Config as Qwen3_5Config;

    fn sample_zen6_nano_config(scale: NanoScale) -> Value {
        serde_json::json!({
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "tie_word_embeddings": true,
            "image_token_id": 248056,
            "video_token_id": 248057,
            "vision_start_token_id": 248053,
            "vision_end_token_id": 248054,
            "vision_config": {
                "depth": 27,
                "hidden_size": 1152,
                "out_hidden_size": scale.default_hidden_size(),
                "hidden_act": "gelu_pytorch_tanh",
                "intermediate_size": 4304,
                "num_heads": 16,
                "in_channels": 3,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                "num_position_embeddings": 2304,
                "deepstack_visual_indexes": [8, 16, 24]
            },
            "text_config": {
                "head_dim": 256,
                "vocab_size": 248320,
                "hidden_size": scale.default_hidden_size(),
                "intermediate_size": scale.default_hidden_size() * 3,
                "num_hidden_layers": scale.default_num_layers(),
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "hidden_act": "silu",
                "max_position_embeddings": 262144,
                "rms_norm_eps": 1e-6,
                "rope_parameters": {
                    "rope_theta": 10000000.0,
                    "mrope_section": [11, 11, 10],
                    "partial_rotary_factor": 0.25
                },
                "full_attention_interval": 4,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": scale.default_linear_value_heads(),
                "tie_word_embeddings": true
            }
        })
    }

    #[test]
    fn all_four_nano_scales_seed_cleanly_preserving_vision_and_qwen35_loader_compat() -> Result<()> {
        for scale in NanoScale::all() {
            let base = sample_zen6_nano_config(scale);
            let cfg = NanoSeedConfig::for_scale(scale);
            let seeded = seed_nano_config(&base, &cfg)?;

            // Independent verification succeeds.
            verify_seeded_nano_config(&base, &seeded)?;

            // Base fields preserved byte-for-byte.
            assert_eq!(seeded.config_json["vision_config"], base["vision_config"]);
            assert_eq!(seeded.config_json["text_config"], base["text_config"]);
            assert_eq!(seeded.config_json["architectures"], base["architectures"]);
            assert_eq!(seeded.config_json["image_token_id"], base["image_token_id"]);
            assert_eq!(seeded.config_json["video_token_id"], base["video_token_id"]);

            // Seeded config.json STILL deserializes cleanly into the native Qwen3_5 multimodal loader!
            let parsed_vlm: Qwen3_5Config = serde_json::from_value(seeded.config_json.clone())
                .map_err(|e| hanzo_ml::Error::Msg(format!("Qwen3_5Config parse failed: {e}")))?;
            assert_eq!(parsed_vlm.vision_config.depth, 27);
            assert_eq!(
                parsed_vlm.vision_config.out_hidden_size,
                scale.default_hidden_size()
            );
            assert_eq!(
                parsed_vlm.text_config.num_hidden_layers,
                scale.default_num_layers()
            );

            // Federated round-0 manifest checks.
            assert_eq!(seeded.manifest.open_network, ZOO_OPEN_NETWORK);
            assert_eq!(seeded.manifest.round, 0);
            assert_eq!(seeded.manifest.scale, scale);
            assert_eq!(seeded.manifest.base_model_id, scale.base_model_id());
            assert_eq!(seeded.manifest.seeded_model_id, scale.zen8_model_id());
            assert_eq!(seeded.manifest.backbone_dtype, CERTIFIED_BACKBONE_DTYPE);
            assert!(seeded.manifest.frozen_backbone);
            assert!(seeded.manifest.vision_preserved);
            assert_eq!(
                seeded.manifest.vision_config_sha256.as_deref(),
                Some(canonical_json_sha256(&base["vision_config"])?.as_str())
            );
            assert_eq!(seeded.manifest.slot_mode, SlotMode::Suffix);
            assert_eq!(seeded.manifest.loop_passes, scale.default_loop_passes());
            assert_eq!(seeded.seed_sha256.len(), 64);
            assert_eq!(seeded.manifest.backbone_sha256.len(), 64);
            assert_eq!(seeded.manifest.seed_sha256, seeded.seed_sha256);

            // Loop config validates cleanly via zen7_loop::LoopConfig::check.
            let loop_cfg = cfg.loop_spec.to_loop_config(
                scale.default_num_layers(),
                scale.default_hidden_size(),
                1,
                Some(cfg.slots.clone()),
            )?;
            assert_eq!(loop_cfg.num_passes, scale.default_loop_passes());
            assert!(loop_cfg.slots.as_ref().is_some_and(|s| s.enabled));
        }
        Ok(())
    }

    #[test]
    fn slot_modes_suffix_prefix_fixed_and_explicit_backbone_sha256_round_trip() -> Result<()> {
        let base = sample_zen6_nano_config(NanoScale::Nano4B);
        let explicit_sha = "A".repeat(64);

        let mut digests = Vec::new();
        for mode in [SlotMode::Suffix, SlotMode::Prefix, SlotMode::Fixed] {
            let cfg = NanoSeedConfig::for_scale(NanoScale::Nano4B)
                .with_slot_mode(mode)
                .with_backbone_sha256(explicit_sha.clone());
            let seeded = seed_nano_config(&base, &cfg)?;
            assert_eq!(seeded.manifest.slot_mode, mode);
            assert_eq!(seeded.manifest.backbone_sha256, "a".repeat(64));
            assert!(seeded.manifest.vision_preserved);
            digests.push(seeded.seed_sha256);
        }
        // Distinct slot modes must yield distinct canonical round-0 fingerprints.
        assert_ne!(digests[0], digests[1]);
        assert_ne!(digests[1], digests[2]);
        assert_ne!(digests[0], digests[2]);
        Ok(())
    }

    #[test]
    fn seed_fingerprint_is_deterministic_across_json_key_orders() -> Result<()> {
        let base_a: Value = serde_json::from_str(
            r#"{
                "architectures": ["Zen6NanoForConditionalGeneration"],
                "vision_config": {"depth": 27, "patch_size": 16, "hidden_size": 1152},
                "text_config": {"num_hidden_layers": 24, "hidden_size": 1024}
            }"#,
        )
        .unwrap();
        let base_b: Value = serde_json::from_str(
            r#"{
                "text_config": {"hidden_size": 1024, "num_hidden_layers": 24},
                "vision_config": {"hidden_size": 1152, "depth": 27, "patch_size": 16},
                "architectures": ["Zen6NanoForConditionalGeneration"]
            }"#,
        )
        .unwrap();

        let cfg = NanoSeedConfig::for_scale(NanoScale::Nano08B);
        let seeded_a = seed_nano_config(&base_a, &cfg)?;
        let seeded_b = seed_nano_config(&base_b, &cfg)?;

        assert_eq!(seeded_a.seed_sha256, seeded_b.seed_sha256);
        assert_eq!(
            seeded_a.manifest.backbone_sha256,
            seeded_b.manifest.backbone_sha256
        );
        assert_eq!(
            seeded_a.manifest.vision_config_sha256,
            seeded_b.manifest.vision_config_sha256
        );
        Ok(())
    }

    #[test]
    fn fail_closed_on_missing_vision_config_and_invalid_seed_invariants() {
        // 1. Missing vision_config rejected when require_vision = true.
        let text_only = serde_json::json!({
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "text_config": {"num_hidden_layers": 24, "hidden_size": 1024}
        });
        let cfg = NanoSeedConfig::for_scale(NanoScale::Nano08B);
        let err = seed_nano_config(&text_only, &cfg)
            .expect_err("missing vision_config must fail closed");
        assert!(err.to_string().contains("vision_config"), "{err}");

        // 2. Empty vision_config rejected when require_vision = true.
        let empty_vision = serde_json::json!({
            "vision_config": {},
            "text_config": {"num_hidden_layers": 24, "hidden_size": 1024}
        });
        assert!(seed_nano_config(&empty_vision, &cfg).is_err());

        // 3. Explicit require_vision = false permits text-only fixture and records vision_preserved = false.
        let mut relaxed = NanoSeedConfig::for_scale(NanoScale::Nano08B);
        relaxed.require_vision = false;
        let seeded_text = seed_nano_config(&text_only, &relaxed)
            .expect("explicitly relaxed require_vision allows text-only fixture");
        assert!(!seeded_text.manifest.vision_preserved);
        assert!(seeded_text.manifest.vision_config_sha256.is_none());

        // 4. preserve_vision = false always fails closed.
        let base = sample_zen6_nano_config(NanoScale::Nano08B);
        let mut no_preserve = NanoSeedConfig::for_scale(NanoScale::Nano08B);
        no_preserve.preserve_vision = false;
        assert!(seed_nano_config(&base, &no_preserve).is_err());

        // 5. frozen_backbone = false always fails closed.
        let mut unfrozen = NanoSeedConfig::for_scale(NanoScale::Nano08B);
        unfrozen.federated.frozen_backbone = false;
        assert!(seed_nano_config(&base, &unfrozen).is_err());

        // 6. Double-seeding an already-seeded config (either `zen8` or non-null `zen7_loop`) fails closed.
        let seeded_once = seed_nano_config(&base, &cfg).unwrap();
        let err = seed_nano_config(&seeded_once.config_json, &cfg)
            .expect_err("double seeding with existing zen8 must fail closed");
        assert!(err.to_string().contains("already contains"), "{err}");

        let mut with_zen7_loop = base.clone();
        with_zen7_loop["zen7_loop"] = serde_json::json!({"weights_file": "zen7_loop_weights.safetensors"});
        let err = seed_nano_config(&with_zen7_loop, &cfg)
            .expect_err("seeding config that already has non-null zen7_loop must fail closed");
        assert!(err.to_string().contains("zen7_loop"), "{err}");

        // 7. Scale/layer mismatch (Nano4B span 8..24 on a 16-layer config) fails closed.
        let shallow = serde_json::json!({
            "vision_config": {"depth": 12},
            "text_config": {"num_hidden_layers": 16, "hidden_size": 2560}
        });
        assert!(seed_nano_config(&shallow, &NanoSeedConfig::for_scale(NanoScale::Nano4B)).is_err());

        // 7b. Plasticity d_model mismatch vs backbone text_config.hidden_size fails closed.
        let mut wrong_d_model = NanoSeedConfig::for_scale(NanoScale::Nano08B);
        wrong_d_model.plasticity.ttt_e2e.as_mut().unwrap().d_model = 2048;
        let err = seed_nano_config(&base, &wrong_d_model)
            .expect_err("mismatched plasticity.ttt_e2e.d_model must fail closed");
        assert!(err.to_string().contains("d_model"), "{err}");

        // 8. Malformed or whitespace-padded backbone_sha256 fails closed.
        let bad_sha = NanoSeedConfig::for_scale(NanoScale::Nano08B)
            .with_backbone_sha256("not-a-valid-sha256");
        assert!(seed_nano_config(&base, &bad_sha).is_err());
        let padded_sha = NanoSeedConfig::for_scale(NanoScale::Nano08B)
            .with_backbone_sha256(format!(" {} ", "a".repeat(64)));
        assert!(seed_nano_config(&base, &padded_sha).is_err());

        // 9. Unsafe weights_file (path traversal, `.`, `:`, control chars) fails closed.
        for bad_name in [
            "../evil.safetensors",
            "sub/file.safetensors",
            ".",
            "C:weights.safetensors",
            "bad\0name.safetensors",
            "bad\nname.safetensors",
        ] {
            let mut bad_file = NanoSeedConfig::for_scale(NanoScale::Nano08B);
            bad_file.loop_spec.weights_file = bad_name.to_string();
            assert!(
                seed_nano_config(&base, &bad_file).is_err(),
                "weights_file `{bad_name:?}` must be rejected"
            );
        }

        // 10. Unknown serde field rejected by deny_unknown_fields.
        let unknown_json = r#"{"scale": "0.8b", "mystery_field": 123}"#;
        assert!(serde_json::from_str::<NanoSeedConfig>(unknown_json).is_err());

        // 11. Tampering with vision_config, non-protected base keys, extra top-level keys,
        //     zen8 block, missing zen8, or manifest fields fails verify_seeded_nano_config
        //     EVEN when seed_sha256 is recomputed.
        let mut tampered_vision = seeded_once.clone();
        tampered_vision.config_json["vision_config"]["depth"] = serde_json::json!(1);
        assert!(verify_seeded_nano_config(&base, &tampered_vision).is_err());

        // Missing vision_config_sha256 when base has vision_config.
        let mut dropped_vis_sha = seeded_once.clone();
        dropped_vis_sha.manifest.vision_config_sha256 = None;
        assert!(verify_seeded_nano_config(&base, &dropped_vis_sha).is_err());

        // Mutated non-protected base key (eos_token_id) even with recomputed sha.
        let mut base_with_eos = base.clone();
        base_with_eos["eos_token_id"] = serde_json::json!(248044);
        let seeded_eos = seed_nano_config(&base_with_eos, &cfg).unwrap();
        let mut mutated_eos = seeded_eos.clone();
        mutated_eos.config_json["eos_token_id"] = serde_json::json!(999);
        let new_sha = canonical_json_sha256(&mutated_eos.config_json).unwrap();
        mutated_eos.seed_sha256 = new_sha.clone();
        mutated_eos.manifest.seed_sha256 = new_sha;
        assert!(verify_seeded_nano_config(&base_with_eos, &mutated_eos).is_err());

        // Extra injected top-level key even with recomputed sha.
        let mut extra_top = seeded_once.clone();
        extra_top.config_json["unexpected_top_key"] = serde_json::json!(true);
        let new_sha = canonical_json_sha256(&extra_top.config_json).unwrap();
        extra_top.seed_sha256 = new_sha.clone();
        extra_top.manifest.seed_sha256 = new_sha;
        assert!(verify_seeded_nano_config(&base, &extra_top).is_err());

        // Missing zen8 block even with recomputed sha.
        let mut missing_zen8 = seeded_once.clone();
        missing_zen8.config_json.as_object_mut().unwrap().remove("zen8");
        let new_sha = canonical_json_sha256(&missing_zen8.config_json).unwrap();
        missing_zen8.seed_sha256 = new_sha.clone();
        missing_zen8.manifest.seed_sha256 = new_sha;
        assert!(verify_seeded_nano_config(&base, &missing_zen8).is_err());

        // Tampered zen8.preserve_vision = false even with recomputed sha.
        let mut tampered_zen8 = seeded_once.clone();
        tampered_zen8.config_json["zen8"]["preserve_vision"] = serde_json::json!(false);
        let new_sha = canonical_json_sha256(&tampered_zen8.config_json).unwrap();
        tampered_zen8.seed_sha256 = new_sha.clone();
        tampered_zen8.manifest.seed_sha256 = new_sha;
        assert!(verify_seeded_nano_config(&base, &tampered_zen8).is_err());

        // Tampered zen8.loop.num_passes = 99 (fails LoopConfig::check) even with recomputed sha.
        let mut bad_loop = seeded_once.clone();
        bad_loop.config_json["zen8"]["loop"]["num_passes"] = serde_json::json!(99);
        bad_loop.manifest.loop_passes = 99;
        let new_sha = canonical_json_sha256(&bad_loop.config_json).unwrap();
        bad_loop.seed_sha256 = new_sha.clone();
        bad_loop.manifest.seed_sha256 = new_sha;
        assert!(verify_seeded_nano_config(&base, &bad_loop).is_err());

        // Manifest disagrees with zen8 block (round mismatch).
        let mut bad_manifest = seeded_once.clone();
        bad_manifest.manifest.round = 42;
        assert!(verify_seeded_nano_config(&base, &bad_manifest).is_err());
    }

    #[test]
    fn canonical_json_sha256_normalizes_negative_zero() -> Result<()> {
        let pos = serde_json::json!({"x": 0.0, "nested": [0.0]});
        let neg = serde_json::json!({"x": -0.0, "nested": [-0.0]});
        assert_eq!(canonical_json_sha256(&pos)?, canonical_json_sha256(&neg)?);
        Ok(())
    }

    #[test]
    fn nano_scale_parse_and_scale_aware_serde_defaults() {
        for (raw, expected) in [
            ("0.8b", NanoScale::Nano08B),
            ("zen6-nano-0.8b", NanoScale::Nano08B),
            ("zen8-nano-0.8b", NanoScale::Nano08B),
            ("zenlm/zen6-nano-2b", NanoScale::Nano2B),
            ("4B", NanoScale::Nano4B),
            ("zen8-nano-9b", NanoScale::Nano9B),
        ] {
            assert_eq!(NanoScale::from_str(raw).unwrap(), expected);
        }
        assert!(NanoScale::from_str("70b").is_err());

        // Scale-aware serde deserialization fills 4B loop/slots/plasticity defaults automatically!
        let cfg: NanoSeedConfig = serde_json::from_str(r#"{"scale": "4b"}"#).unwrap();
        assert_eq!(cfg.scale, NanoScale::Nano4B);
        assert!(cfg.preserve_vision);
        assert!(cfg.require_vision);
        assert_eq!(cfg.loop_spec.core_start, 8);
        assert_eq!(cfg.loop_spec.core_end, 24);
        assert_eq!(cfg.loop_spec.num_passes, 3);
        assert_eq!(cfg.slots.num_slots, 8);
        assert_eq!(cfg.plasticity.ttt_e2e.as_ref().unwrap().d_model, 2560);
        assert_eq!(cfg.plasticity.num_recurrent_layers, 24);

        // And seeding a 4B config directly from that deserialized NanoSeedConfig succeeds cleanly.
        let base_4b = sample_zen6_nano_config(NanoScale::Nano4B);
        let seeded = seed_nano_config(&base_4b, &cfg).expect("scale-aware 4b seed succeeds");
        verify_seeded_nano_config(&base_4b, &seeded).unwrap();
    }
}
