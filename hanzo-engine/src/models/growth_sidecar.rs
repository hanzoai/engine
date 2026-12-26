//! Pure-Rust Zen 8 single-layer `256 -> 264` autonomous expert growth sidecar.
//!
//! 100% byte-for-byte schema compatible with `hanzo-evo grow-experts` (PR #92,
//! `schema: "zen8-growth-v1"`):
//! - `windows.json` (`Observations` -> 3 consecutive `Window`s -> `Layer` `[256][8]` rank histograms)
//! - `pilot.json` (`Pilot` binding `base_sha256`, `observations_sha256`, `Plan`, `children_sha256`)
//! - `children.safetensors` / `trained.safetensors` containing ONLY:
//!   - `children.gate_up_proj`: `[8, 2 * I, H]` `BF16`
//!   - `children.down_proj`: `[8, H, I]` `BF16`
//!
//! Hard invariants:
//! - Base checkpoint shards and `num_experts = 256` are NEVER mutated.
//! - Child rows live strictly in the sidecar and start as bit-exact BF16 copies of their declared
//!   parents (`plan.parents[0..8]`).
//! - Step-0 logit parity (`enabled == true` vs `enabled == false`) MUST be exact (`0.0`).
//! - Disabling the sidecar (`set_enabled(false)`) restores exact base dispatch (`0.0` rollback diff).

#![deny(warnings)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use anyhow::{bail, Context, Result};
use hanzo_ml::{DType, Device, DeviceLocation, Tensor, Var};
use safetensors::tensor::{Dtype as StDtype, TensorView};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const GROWTH_SCHEMA: &str = "zen8-growth-v1";
pub const GROWTH_TELEMETRY_SCHEMA: &str = "zen8-growth-telemetry-v1";
pub const GROWTH_MATERIALIZE_SCHEMA: &str = "zen8-growth-materialized-v1";
pub const GROWTH_DIR_NAME: &str = "growth";
pub const GROWTH_PILOT_FILE: &str = "pilot.json";
pub const GROWTH_CHILDREN_FILE: &str = "children.safetensors";
pub const GROWTH_MANIFEST_FILE: &str = "zen8_growth_manifest.json";
pub const GROWTH_CHILDREN_TENSOR_SUBKEY: &str = "growth_children";
pub const NUM_BASE_EXPERTS: usize = 256;
pub const NUM_GROWTH_CHILDREN: usize = 8;
pub const TOP_K: usize = 8;
pub const GROWTH_LAYER_START: usize = 16;
pub const GROWTH_LAYER_END_EXCLUSIVE: usize = 40;
pub const CHILDREN_GATE_UP_KEY: &str = "children.gate_up_proj";
pub const CHILDREN_DOWN_KEY: &str = "children.down_proj";
/// Bound per-tensor allocation for 8 child rows (Zen 8 uses 32 MiB for gate/up BF16).
pub const MAX_CHILD_BANK_BYTES: usize = 128 * 1024 * 1024;
/// Bound total sidecar file size when reading into memory.
pub const MAX_SIDECAR_FILE_BYTES: usize = 2 * MAX_CHILD_BANK_BYTES + 1024 * 1024;

fn default_growth_schema() -> String {
    GROWTH_SCHEMA.to_string()
}

fn default_enable_growth() -> bool {
    true
}

/// Optional `config.json["zen8_growth"]` (or `text_config["zen8_growth"]`) native self-contained
/// checkpoint metadata enabling zero-sidecar `hanzo-engine serve` / `hanzod` loading.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Zen8GrowthConfig {
    #[serde(default = "default_growth_schema")]
    pub schema: String,
    /// Config-level instant rollback switch (`true` by default; `false` loads base routing bit-exact).
    #[serde(default = "default_enable_growth")]
    pub enable_growth: bool,
    /// Optional canonical base checkpoint SHA-256 recorded during `zen7-qat materialize-growth`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_sha256: Option<String>,
    /// Declared grown MoE layers (`256 -> 264`).
    #[serde(default)]
    pub layers: Vec<Zen8GrowthLayerConfig>,
}

/// Per-layer entry inside `config.json["zen8_growth"]["layers"]`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Zen8GrowthLayerConfig {
    pub layer: usize,
    pub parents: [usize; 8],
    pub child_from_rank: [usize; 8],
    /// Optional checkpoint-relative path to the 8-child BF16 safetensors file
    /// (defaults to `"growth/children.safetensors"` when not embedded in model shards).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub children_file: Option<String>,
    /// Optional checkpoint-relative path to `pilot.json` (e.g. `"growth/pilot.json"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pilot_file: Option<String>,
    /// Optional lowercase hex SHA-256 of the child safetensors file, verified fail-closed on load.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub children_sha256: Option<String>,
    /// Optional PR #92 `candidate_sha256` recorded during materialization.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_sha256: Option<String>,
}

impl Zen8GrowthLayerConfig {
    pub fn plan(&self) -> Plan {
        Plan {
            layer: self.layer,
            parents: self.parents,
            child_from_rank: self.child_from_rank,
        }
    }

    pub fn validate(&self) -> Result<()> {
        self.plan().validate()?;
        if let Some(ref rel) = self.children_file {
            validate_relative_path(rel)?;
        }
        if let Some(ref rel) = self.pilot_file {
            validate_relative_path(rel)?;
        }
        if let Some(ref sha) = self.children_sha256 {
            if !is_valid_sha256_hex(sha) {
                bail!("zen8_growth layer {}: invalid children_sha256", self.layer);
            }
        }
        if let Some(ref sha) = self.candidate_sha256 {
            if !is_valid_sha256_hex(sha) {
                bail!("zen8_growth layer {}: invalid candidate_sha256", self.layer);
            }
        }
        Ok(())
    }
}

impl Zen8GrowthConfig {
    pub fn validate(&self) -> Result<()> {
        if self.schema != GROWTH_SCHEMA {
            bail!(
                "zen8_growth: unexpected schema '{}' (expected '{GROWTH_SCHEMA}')",
                self.schema
            );
        }
        if let Some(ref sha) = self.base_sha256 {
            if !is_valid_sha256_hex(sha) {
                bail!("zen8_growth: invalid base_sha256");
            }
        }
        let mut seen = BTreeSet::new();
        for l in &self.layers {
            l.validate()?;
            if !seen.insert(l.layer) {
                bail!("zen8_growth: duplicate layer entry {}", l.layer);
            }
        }
        Ok(())
    }

    pub fn layer_config(&self, layer: usize) -> Option<&Zen8GrowthLayerConfig> {
        self.layers.iter().find(|l| l.layer == layer)
    }
}

/// Validate that a checkpoint-relative path uses only normal path segments (no `..` or root).
pub fn validate_relative_path(rel: &str) -> Result<PathBuf> {
    if rel.trim().is_empty() {
        bail!("zen8_growth: empty relative path");
    }
    let path = Path::new(rel);
    if path.is_absolute() {
        bail!("zen8_growth: path '{rel}' must be relative to the checkpoint directory");
    }
    let mut clean = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Normal(seg) => clean.push(seg),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                bail!("zen8_growth: disallowed path traversal component in '{rel}'");
            }
        }
    }
    if clean.as_os_str().is_empty() {
        bail!("zen8_growth: empty normalized relative path '{rel}'");
    }
    Ok(clean)
}

fn parse_env_bool(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "no" | "off" => Some(false),
        "1" | "true" | "yes" | "on" => Some(true),
        _ => None,
    }
}

/// Optional runtime env override for instant growth rollback without modifying checkpoint files.
/// Checks `ENGINE_ZEN8_ENABLE_GROWTH`, `HANZO_ZEN8_ENABLE_GROWTH`, and `HANZO_ENABLE_GROWTH`.
pub fn env_enable_growth_override() -> Option<bool> {
    for key in [
        "ENGINE_ZEN8_ENABLE_GROWTH",
        "HANZO_ZEN8_ENABLE_GROWTH",
        "HANZO_ENABLE_GROWTH",
    ] {
        if let Ok(val) = std::env::var(key) {
            if let Some(parsed) = parse_env_bool(&val) {
                return Some(parsed);
            }
        }
    }
    None
}

/// Resolve whether native growth layers should start enabled (`env` overrides `config.json`,
/// defaulting to `true` when auto-discovered from `growth/`).
pub fn resolve_initial_growth_enabled(cfg: Option<&Zen8GrowthConfig>) -> bool {
    env_enable_growth_override().unwrap_or_else(|| cfg.map_or(true, |c| c.enable_growth))
}

/// Resolved per-layer growth metadata discovered from `config.json["zen8_growth"]` and/or
/// `<model_dir>/growth/{pilot.json,children.safetensors}`.
#[derive(Debug, Clone)]
pub struct DiscoveredGrowthLayer {
    pub config: Zen8GrowthLayerConfig,
    pub pilot: Option<Pilot>,
    pub pilot_sha256: Option<String>,
    pub source: &'static str,
}

/// Resolved checkpoint-level Zen 8 growth discovery result (empty -> `None`).
#[derive(Debug, Clone)]
pub struct DiscoveredGrowthSpec {
    pub initial_enabled: bool,
    pub layers: BTreeMap<usize, DiscoveredGrowthLayer>,
}

fn read_validated_pilot_json(path: &Path) -> Result<(Pilot, String)> {
    let raw = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let sha = sha256_bytes(&raw);
    let pilot: Pilot =
        serde_json::from_slice(&raw).with_context(|| format!("parse {}", path.display()))?;
    if pilot.schema != GROWTH_SCHEMA {
        bail!(
            "{}: unexpected schema '{}' (expected '{GROWTH_SCHEMA}')",
            path.display(),
            pilot.schema
        );
    }
    if !is_valid_sha256_hex(&pilot.base_sha256)
        || !is_valid_sha256_hex(&pilot.observations_sha256)
        || !is_valid_sha256_hex(&pilot.children_sha256)
    {
        bail!("{}: invalid SHA-256 digest field in pilot manifest", path.display());
    }
    pilot.plan.validate()?;
    Ok((pilot, sha))
}

/// Discover native Zen 8 growth configuration from `config.json` (`cfg_growth`) and/or an
/// in-checkpoint `<model_dir>/growth/` directory (`pilot.json` + `children.safetensors`).
///
/// Fails closed if:
/// - `cfg_growth` fails schema/plan validation,
/// - `<model_dir>/growth/pilot.json` exists without `<model_dir>/growth/children.safetensors`,
/// - `config.json["zen8_growth"]` and `<model_dir>/growth/pilot.json` disagree on plan or digest.
pub fn discover_checkpoint_growth(
    cfg_growth: Option<&Zen8GrowthConfig>,
    model_dir: Option<&Path>,
) -> Result<Option<DiscoveredGrowthSpec>> {
    if let Some(cfg) = cfg_growth {
        cfg.validate()?;
    }

    let initial_enabled = resolve_initial_growth_enabled(cfg_growth);
    let mut layers: BTreeMap<usize, DiscoveredGrowthLayer> = BTreeMap::new();

    if let Some(cfg) = cfg_growth {
        for lcfg in &cfg.layers {
            let mut pilot_opt = None;
            let mut pilot_sha_opt = None;
            if let (Some(dir), Some(rel)) = (model_dir, lcfg.pilot_file.as_deref()) {
                let p_path = dir.join(validate_relative_path(rel)?);
                if !p_path.is_file() {
                    bail!(
                        "zen8_growth layer {}: declared pilot_file '{}' not found at {}",
                        lcfg.layer,
                        rel,
                        p_path.display()
                    );
                }
                let (pilot, p_sha) = read_validated_pilot_json(&p_path)?;
                if pilot.plan != lcfg.plan() {
                    bail!(
                        "zen8_growth layer {}: config.json plan disagrees with {}",
                        lcfg.layer,
                        p_path.display()
                    );
                }
                if let Some(ref exp_sha) = lcfg.children_sha256 {
                    if &pilot.children_sha256 != exp_sha {
                        bail!(
                            "zen8_growth layer {}: config.json children_sha256 disagrees with {}",
                            lcfg.layer,
                            p_path.display()
                        );
                    }
                }
                pilot_opt = Some(pilot);
                pilot_sha_opt = Some(p_sha);
            }
            layers.insert(
                lcfg.layer,
                DiscoveredGrowthLayer {
                    config: lcfg.clone(),
                    pilot: pilot_opt,
                    pilot_sha256: pilot_sha_opt,
                    source: "config.json",
                },
            );
        }
    }

    if let Some(dir) = model_dir {
        let gdir = dir.join(GROWTH_DIR_NAME);
        let pilot_path = gdir.join(GROWTH_PILOT_FILE);
        let children_path = gdir.join(GROWTH_CHILDREN_FILE);
        let has_pilot = pilot_path.is_file();
        let has_children = children_path.is_file();

        if has_pilot && !has_children {
            bail!(
                "zen8_growth: found {} but missing {}",
                pilot_path.display(),
                children_path.display()
            );
        }

        if has_pilot && has_children {
            let (pilot, pilot_sha) = read_validated_pilot_json(&pilot_path)?;
            let win_path = gdir.join("windows.json");
            if win_path.is_file() {
                let win_bytes = fs::read(&win_path)
                    .with_context(|| format!("read {}", win_path.display()))?;
                if sha256_bytes(&win_bytes) != pilot.observations_sha256 {
                    bail!(
                        "{}: observations_sha256 mismatch against {}",
                        win_path.display(),
                        pilot_path.display()
                    );
                }
                let obs: Observations = serde_json::from_slice(&win_bytes)
                    .with_context(|| format!("parse {}", win_path.display()))?;
                let decided = obs.decide()?;
                if obs.base_sha256 != pilot.base_sha256 || decided.as_ref() != Some(&pilot.plan) {
                    bail!(
                        "{}: windows.json decision or base_sha256 disagrees with {}",
                        win_path.display(),
                        pilot_path.display()
                    );
                }
            }
            let layer_idx = pilot.plan.layer;
            if let Some(existing) = layers.get_mut(&layer_idx) {
                if existing.config.plan() != pilot.plan {
                    bail!(
                        "zen8_growth layer {layer_idx}: config.json plan disagrees with {}",
                        pilot_path.display()
                    );
                }
                if let Some(ref exp_sha) = existing.config.children_sha256 {
                    if exp_sha != &pilot.children_sha256 {
                        bail!(
                            "zen8_growth layer {layer_idx}: config.json children_sha256 disagrees with {}",
                            pilot_path.display()
                        );
                    }
                } else {
                    existing.config.children_sha256 = Some(pilot.children_sha256.clone());
                }
                if existing.config.children_file.is_none() {
                    existing.config.children_file =
                        Some(format!("{GROWTH_DIR_NAME}/{GROWTH_CHILDREN_FILE}"));
                }
                if existing.config.pilot_file.is_none() {
                    existing.config.pilot_file =
                        Some(format!("{GROWTH_DIR_NAME}/{GROWTH_PILOT_FILE}"));
                }
                existing.pilot = Some(pilot);
                existing.pilot_sha256 = Some(pilot_sha);
                existing.source = "config.json+growth_dir";
            } else {
                let lcfg = Zen8GrowthLayerConfig {
                    layer: layer_idx,
                    parents: pilot.plan.parents,
                    child_from_rank: pilot.plan.child_from_rank,
                    children_file: Some(format!("{GROWTH_DIR_NAME}/{GROWTH_CHILDREN_FILE}")),
                    pilot_file: Some(format!("{GROWTH_DIR_NAME}/{GROWTH_PILOT_FILE}")),
                    children_sha256: Some(pilot.children_sha256.clone()),
                    candidate_sha256: None,
                };
                layers.insert(
                    layer_idx,
                    DiscoveredGrowthLayer {
                        config: lcfg,
                        pilot: Some(pilot),
                        pilot_sha256: Some(pilot_sha),
                        source: "growth_dir",
                    },
                );
            }
        }
    }

    if layers.is_empty() {
        Ok(None)
    } else {
        Ok(Some(DiscoveredGrowthSpec {
            initial_enabled,
            layers,
        }))
    }
}

/// Extract optional `zen8_growth` from `dir/config.json` (checking top-level and `text_config`).
pub fn discover_growth_config_in_dir(dir: &Path) -> Result<Option<Zen8GrowthConfig>> {
    let cfg_path = dir.join("config.json");
    if !cfg_path.is_file() {
        return Ok(None);
    }
    let raw = fs::read_to_string(&cfg_path)
        .with_context(|| format!("read {}", cfg_path.display()))?;
    let val: serde_json::Value = serde_json::from_str(&raw)
        .with_context(|| format!("parse {}", cfg_path.display()))?;
    let growth_val = val
        .get("zen8_growth")
        .or_else(|| val.get("text_config").and_then(|tc| tc.get("zen8_growth")));
    let Some(gv) = growth_val.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let parsed: Zen8GrowthConfig = serde_json::from_value(gv.clone())
        .with_context(|| format!("parse zen8_growth in {}", cfg_path.display()))?;
    parsed.validate()?;
    Ok(Some(parsed))
}

/// Return checkpoint-relative sidecar files belonging to Zen 8 growth for measured-load hashing.
pub fn sidecar_files(dir: &Path) -> Vec<PathBuf> {
    let mut set = BTreeSet::new();
    set.insert(dir.join(GROWTH_DIR_NAME).join(GROWTH_PILOT_FILE));
    set.insert(dir.join(GROWTH_DIR_NAME).join(GROWTH_CHILDREN_FILE));
    set.insert(dir.join(GROWTH_DIR_NAME).join("windows.json"));
    set.insert(dir.join(GROWTH_MANIFEST_FILE));
    if let Ok(Some(cfg)) = discover_growth_config_in_dir(dir) {
        for l in &cfg.layers {
            if let Some(ref rel) = l.children_file {
                if let Ok(clean) = validate_relative_path(rel) {
                    set.insert(dir.join(clean));
                }
            }
            if let Some(ref rel) = l.pilot_file {
                if let Ok(clean) = validate_relative_path(rel) {
                    set.insert(dir.join(clean));
                }
            }
        }
    }
    set.into_iter().collect()
}

/// Emit the canonical structured tracing line when a native Zen 8 growth layer is mounted.
pub fn log_growth_mounted(plan: &Plan, enabled: bool, source: &str) {
    tracing::info!(
        layer = plan.layer,
        parents = ?plan.parents,
        child_from_rank = ?plan.child_from_rank,
        children = NUM_GROWTH_CHILDREN,
        enabled,
        source,
        "zen8_growth: mounted layer={} parents={:?} children={}",
        plan.layer,
        plan.parents,
        NUM_GROWTH_CHILDREN,
    );
}

/// Bound pilot manifest (`pilot.json`) matching PR #92's `hanzo-evo grow-experts`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Pilot {
    pub schema: String,
    pub base_sha256: String,
    pub observations_sha256: String,
    pub plan: Plan,
    pub children_sha256: String,
}

/// Three consecutive routing observation windows (`windows.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Observations {
    pub base_sha256: String,
    pub windows: [Window; 3],
}

/// One epoch's routing counts and held-out validation NLL.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Window {
    pub epoch: u64,
    pub validation_nll: f64,
    pub tokens: u64,
    pub layers: Vec<Layer>,
}

/// Per-layer `[256][8]` descending-rank routing histogram (`rank 0` is strongest).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Layer {
    pub layer: usize,
    /// Counts by original expert ID (`0..256`), then descending top-8 rank (`0` is strongest).
    pub rank_counts: Vec<[u64; 8]>,
}

/// Single-layer 8-parent split plan (`256 -> 264`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub layer: usize,
    pub parents: [usize; 8],
    pub child_from_rank: [usize; 8],
}

impl Plan {
    /// Validate single-layer split invariants matching PR #92 (`layer in 16..40`,
    /// 8 distinct parents in `0..256`, `child_from_rank` in `1..8`).
    pub fn validate(&self) -> Result<()> {
        if !(GROWTH_LAYER_START..GROWTH_LAYER_END_EXCLUSIVE).contains(&self.layer) {
            bail!(
                "invalid single-layer split: layer {} outside {}..{}",
                self.layer,
                GROWTH_LAYER_START,
                GROWTH_LAYER_END_EXCLUSIVE
            );
        }
        for (i, &p) in self.parents.iter().enumerate() {
            if p >= NUM_BASE_EXPERTS || self.parents[..i].contains(&p) {
                bail!("invalid single-layer split: expected 8 distinct parents in 0..256");
            }
        }
        for &r in &self.child_from_rank {
            if !(1..TOP_K).contains(&r) {
                bail!("invalid single-layer split: child_from_rank {r} outside 1..8");
            }
        }
        Ok(())
    }

    /// Return the child index `0..8` if `parent_id` is one of the 8 split parents.
    #[inline]
    pub fn child_index_for_parent(&self, parent_id: usize) -> Option<usize> {
        self.parents.iter().position(|&p| p == parent_id)
    }

    /// Exact rank-cutoff substitution for a single `(layer, parent_id, rank)` routing slot.
    ///
    /// When `enabled && layer == self.layer` and `parent_id == self.parents[child_idx]`
    /// with `rank >= self.child_from_rank[child_idx]`, returns `256 + child_idx`;
    /// otherwise returns `parent_id` unchanged.
    #[inline]
    pub fn route_slot(&self, layer: usize, parent_id: usize, rank: usize, enabled: bool) -> usize {
        if enabled && layer == self.layer {
            if let Some(child_idx) = self.child_index_for_parent(parent_id) {
                if rank >= self.child_from_rank[child_idx] {
                    return NUM_BASE_EXPERTS + child_idx;
                }
            }
        }
        parent_id
    }

    /// Apply exact rank-cutoff substitution to a full top-8 routing slot vector, matching
    /// PR #92's `Plan::route`. Never renormalizes weights or adds slots.
    pub fn route(&self, layer: usize, mut ids: [usize; 8], enabled: bool) -> Result<[usize; 8]> {
        self.validate()?;
        for (i, &id) in ids.iter().enumerate() {
            if id >= NUM_BASE_EXPERTS || ids[..i].contains(&id) {
                bail!("need eight distinct original IDs in 0..256");
            }
        }
        if enabled && layer == self.layer {
            for (rank, id) in ids.iter_mut().enumerate() {
                *id = self.route_slot(layer, *id, rank, true);
            }
        }
        Ok(ids)
    }
}

/// Validate a 64-char lowercase non-zero SHA-256 hex digest (exact PR #92 `digest()`).
pub fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64
        && s.as_bytes()
            .iter()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        && s.bytes().any(|b| b != b'0')
}

/// Compute lowercase hex SHA-256 of an in-memory byte slice.
pub fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

/// Compute lowercase hex SHA-256 of a file via streaming reads.
pub fn sha256_file_streaming(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .with_context(|| format!("read {}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

#[derive(Deserialize)]
struct WeightIndex {
    weight_map: BTreeMap<String, String>,
}

fn checkpoint_shards(model_dir: &Path) -> Result<BTreeSet<String>> {
    let index_path = model_dir.join("model.safetensors.index.json");
    let files: BTreeSet<String> = match File::open(&index_path) {
        Ok(file) => {
            let idx: WeightIndex = serde_json::from_reader(file)
                .with_context(|| format!("parse {}", index_path.display()))?;
            idx.weight_map.into_values().collect()
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let single = model_dir.join("model.safetensors");
            if !single.is_file() {
                bail!(
                    "expected model.safetensors.index.json or model.safetensors in {}",
                    model_dir.display()
                );
            }
            BTreeSet::from(["model.safetensors".to_string()])
        }
        Err(e) => {
            return Err(e).with_context(|| format!("open {}", index_path.display()));
        }
    };
    if files.is_empty()
        || files.iter().any(|name| {
            Path::new(name).file_name() != Some(name.as_ref()) || !name.ends_with(".safetensors")
        })
    {
        bail!(
            "invalid checkpoint shard list in {}",
            model_dir.display()
        );
    }
    Ok(files)
}

/// Compute the exact checkpoint identity digest matching `hanzo-evo grow-experts identify MODEL_DIR`.
///
/// Validates `num_experts == 256`, `num_experts_per_tok == 8`, and `num_hidden_layers == 40`,
/// then hashes the sorted `BTreeMap` of `config.json`, all `.safetensors` shards, and optional
/// `model.safetensors.index.json`.
pub fn identify_checkpoint(model_dir: &Path) -> Result<String> {
    let config_path = model_dir.join("config.json");
    let config =
        fs::read(&config_path).with_context(|| format!("read {}", config_path.display()))?;
    let cfg: serde_json::Value = serde_json::from_slice(&config)
        .with_context(|| format!("parse {}", config_path.display()))?;
    let tc = cfg.get("text_config").unwrap_or(&cfg);
    if tc["num_experts"] != NUM_BASE_EXPERTS
        || tc["num_experts_per_tok"] != TOP_K
        || tc["num_hidden_layers"] != GROWTH_LAYER_END_EXCLUSIVE
    {
        bail!("expected a 40-layer checkpoint with 256 experts and top-k=8");
    }
    let mut hashes = BTreeMap::from([("config.json".to_owned(), sha256_bytes(&config))]);
    for name in checkpoint_shards(model_dir)? {
        hashes.insert(name.clone(), sha256_file_streaming(&model_dir.join(&name))?);
    }
    let index = "model.safetensors.index.json";
    if model_dir.join(index).try_exists()? {
        hashes.insert(index.into(), sha256_file_streaming(&model_dir.join(index))?);
    }
    let encoded = serde_json::to_vec(&hashes)?;
    Ok(sha256_bytes(&encoded))
}

impl Window {
    /// Validate a single observation window matching PR #92's `policy::validate`.
    pub fn validate(&self) -> Result<BTreeSet<usize>> {
        if self.tokens == 0
            || self.tokens > 1_000_000_000_000
            || !self.validation_nll.is_finite()
            || self.validation_nll <= 0.0
            || self.layers.is_empty()
        {
            bail!("invalid training window");
        }
        let mut layers = BTreeSet::new();
        for l in &self.layers {
            if !(GROWTH_LAYER_START..GROWTH_LAYER_END_EXCLUSIVE).contains(&l.layer)
                || !layers.insert(l.layer)
                || l.rank_counts.len() != NUM_BASE_EXPERTS
            {
                bail!("expected distinct layers 16..39 of 256 experts");
            }
            if l.rank_counts.iter().any(|row| {
                row.iter().any(|&c| c > self.tokens) || row.iter().sum::<u64>() > self.tokens
            }) || (0..TOP_K)
                .any(|r| l.rank_counts.iter().map(|row| row[r]).sum::<u64>() != self.tokens)
            {
                bail!("inconsistent top-8 counts in layer {}", l.layer);
            }
        }
        Ok(layers)
    }
}

impl Observations {
    /// Validate 3 consecutive observation windows and `base_sha256`, returning the shared layer set.
    pub fn validate(&self) -> Result<BTreeSet<usize>> {
        let ws = &self.windows;
        let layers = ws[0].validate()?;
        if !is_valid_sha256_hex(&self.base_sha256) {
            bail!("invalid base_sha256");
        }
        for pair in ws.windows(2) {
            if pair[0].epoch.checked_add(1) != Some(pair[1].epoch) || pair[1].validate()? != layers
            {
                bail!("need three consecutive observations of the same layers");
            }
        }
        Ok(layers)
    }

    /// Exact port of PR #92's `Observations::decide`: returns `Ok(None)` (`HOLD`) until
    /// validation loss plateaus across 3 consecutive windows (`>= 4096` tokens each) AND the
    /// same 8 experts sustain excess load (`>= 46,875 ppm` = `1.5x` uniform) with a balanced
    /// rank split.
    pub fn decide(&self) -> Result<Option<Plan>> {
        let layers = self.validate()?;
        let ws = &self.windows;
        let nll = ws[0].validation_nll;
        if ws
            .iter()
            .any(|w| w.tokens < 4096 || (w.validation_nll / nll - 1.0).abs() > 0.005)
        {
            return Ok(None);
        }
        let mut best = None;
        let mut best_score = 0u64;
        for layer in layers {
            let counts = ws.each_ref().map(|w| {
                &w.layers
                    .iter()
                    .find(|l| l.layer == layer)
                    .expect("validated layer present")
                    .rank_counts
            });
            let mut eligible = Vec::new();
            for id in 0..NUM_BASE_EXPERTS {
                let mut load = u64::MAX;
                let mut ranks = [0u64; TOP_K];
                for (w, rows) in ws.iter().zip(counts) {
                    let hits = rows[id].iter().sum::<u64>();
                    load = load.min(hits * 1_000_000 / w.tokens);
                    for (dst, n) in ranks.iter_mut().zip(rows[id]) {
                        *dst += n;
                    }
                }
                if load < 46_875 {
                    continue;
                }
                let total = ranks.iter().sum::<u64>();
                let (imbalance, rank) = (1..TOP_K)
                    .map(|r| ((2 * ranks[..r].iter().sum::<u64>()).abs_diff(total), r))
                    .min()
                    .expect("non-empty rank range");
                if 5 * imbalance <= 3 * total {
                    eligible.push((std::cmp::Reverse(load), id, rank));
                }
            }
            if eligible.len() < NUM_GROWTH_CHILDREN {
                continue;
            }
            eligible.sort_unstable();
            let score = eligible[..NUM_GROWTH_CHILDREN]
                .iter()
                .map(|(load, _, _)| load.0)
                .sum::<u64>();
            if score > best_score {
                best = Some(Plan {
                    layer,
                    parents: std::array::from_fn(|i| eligible[i].1),
                    child_from_rank: std::array::from_fn(|i| eligible[i].2),
                });
                best_score = score;
            }
        }
        Ok(best)
    }
}

/// Accumulates `[256][8]` descending-rank routing histograms across `L16..=39` (or a chosen
/// subset of layers in `16..40`) and emits PR #92-compatible `windows.json` (`Observations`).
#[derive(Debug, Clone)]
pub struct RankHistogramCollector {
    layers: Vec<usize>,
    rank_counts: BTreeMap<usize, Vec<[u64; TOP_K]>>,
    layer_tokens: BTreeMap<usize, u64>,
    windows: Vec<Window>,
}

impl RankHistogramCollector {
    /// Construct a collector for an explicit set of distinct layers in `16..40`.
    pub fn new(mut layers: Vec<usize>) -> Result<Self> {
        if layers.is_empty() {
            bail!("RankHistogramCollector requires at least one layer in 16..40");
        }
        layers.sort_unstable();
        layers.dedup();
        for &l in &layers {
            if !(GROWTH_LAYER_START..GROWTH_LAYER_END_EXCLUSIVE).contains(&l) {
                bail!("RankHistogramCollector layer {l} outside 16..40");
            }
        }
        let mut rank_counts = BTreeMap::new();
        let mut layer_tokens = BTreeMap::new();
        for &l in &layers {
            rank_counts.insert(l, vec![[0u64; TOP_K]; NUM_BASE_EXPERTS]);
            layer_tokens.insert(l, 0u64);
        }
        Ok(Self {
            layers,
            rank_counts,
            layer_tokens,
            windows: Vec::new(),
        })
    }

    /// Construct the canonical Zen 8 collector covering all routed MoE layers `L16..=39`.
    pub fn default_zen8() -> Self {
        Self::new((GROWTH_LAYER_START..GROWTH_LAYER_END_EXCLUSIVE).collect())
            .expect("16..40 is valid")
    }

    pub fn layers(&self) -> &[usize] {
        &self.layers
    }

    #[inline]
    pub fn tracks_layer(&self, layer: usize) -> bool {
        self.rank_counts.contains_key(&layer)
    }

    /// Reset live counters for the current epoch without discarding finalized windows.
    pub fn reset_current(&mut self) {
        for rows in self.rank_counts.values_mut() {
            rows.fill([0u64; TOP_K]);
        }
        for tok in self.layer_tokens.values_mut() {
            *tok = 0;
        }
    }

    /// Record a batch of `[num_tokens, top_k]` descending-rank top-8 expert IDs for `layer`.
    /// Silently ignores layers not tracked by this collector.
    pub fn record_route(
        &mut self,
        layer: usize,
        ids_flat: &[u32],
        num_tokens: usize,
        top_k: usize,
    ) -> Result<()> {
        let Some(rows) = self.rank_counts.get_mut(&layer) else {
            return Ok(());
        };
        if top_k != TOP_K {
            bail!(
                "RankHistogramCollector expects top_k={TOP_K}, got {top_k} on layer {layer}"
            );
        }
        if ids_flat.len() != num_tokens * top_k {
            bail!(
                "RankHistogramCollector ids length {} != num_tokens({num_tokens}) * top_k({top_k})",
                ids_flat.len()
            );
        }
        for tok in 0..num_tokens {
            let base = tok * TOP_K;
            let slot_slice = &ids_flat[base..base + TOP_K];
            for r in 0..TOP_K {
                let id = slot_slice[r] as usize;
                if id >= NUM_BASE_EXPERTS {
                    bail!(
                        "RankHistogramCollector saw expert id {id} >= {NUM_BASE_EXPERTS} on layer {layer}"
                    );
                }
                if slot_slice[..r].contains(&slot_slice[r]) {
                    bail!(
                        "RankHistogramCollector saw duplicate expert id {id} in token {tok} on layer {layer}"
                    );
                }
                rows[id][r] = rows[id][r].saturating_add(1);
            }
        }
        if let Some(t) = self.layer_tokens.get_mut(&layer) {
            *t = t.saturating_add(num_tokens as u64);
        }
        Ok(())
    }

    /// Tokens recorded so far in the current window for `layer`.
    pub fn current_tokens(&self, layer: usize) -> u64 {
        self.layer_tokens.get(&layer).copied().unwrap_or(0)
    }

    /// Build a validated `Window` from the currently accumulated live counts without clearing them.
    pub fn snapshot_window(&self, epoch: u64, validation_nll: f64) -> Result<Window> {
        let mut expected_tokens: Option<u64> = None;
        let mut layers_out = Vec::with_capacity(self.layers.len());
        for &l in &self.layers {
            let toks = self.layer_tokens[&l];
            match expected_tokens {
                None => expected_tokens = Some(toks),
                Some(exp) if exp != toks => {
                    bail!(
                        "RankHistogramCollector token mismatch across layers: layer {} has {toks}, expected {exp}",
                        l
                    );
                }
                _ => {}
            }
            layers_out.push(Layer {
                layer: l,
                rank_counts: self.rank_counts[&l].clone(),
            });
        }
        let tokens = expected_tokens.unwrap_or(0);
        let win = Window {
            epoch,
            validation_nll,
            tokens,
            layers: layers_out,
        };
        win.validate()?;
        Ok(win)
    }

    /// Finalize the current window, push it onto the rolling 3-window history, and reset live
    /// counters to zero for the next epoch.
    pub fn finish_window(&mut self, epoch: u64, validation_nll: f64) -> Result<Window> {
        let win = self.snapshot_window(epoch, validation_nll)?;
        if let Some(last) = self.windows.last() {
            if last.epoch.checked_add(1) != Some(epoch) {
                bail!(
                    "RankHistogramCollector expected consecutive epoch {}, got {epoch}",
                    last.epoch + 1
                );
            }
        }
        if self.windows.len() == 3 {
            self.windows.remove(0);
        }
        self.windows.push(win.clone());
        self.reset_current();
        Ok(win)
    }

    pub fn windows(&self) -> &[Window] {
        &self.windows
    }

    /// Construct validated PR #92 `Observations` from the 3 finalized rolling windows.
    pub fn build_observations(&self, base_sha256: String) -> Result<Observations> {
        if self.windows.len() != 3 {
            bail!(
                "RankHistogramCollector needs exactly 3 finalized windows to emit Observations, have {}",
                self.windows.len()
            );
        }
        let obs = Observations {
            base_sha256,
            windows: [
                self.windows[0].clone(),
                self.windows[1].clone(),
                self.windows[2].clone(),
            ],
        };
        obs.validate()?;
        Ok(obs)
    }

    /// Write validated PR #92 `windows.json` atomically to `path`.
    pub fn write_windows_json(&self, path: &Path, base_sha256: String) -> Result<Observations> {
        let obs = self.build_observations(base_sha256)?;
        write_observations_json(path, &obs)?;
        Ok(obs)
    }
}

/// Atomically write validated `Observations` as PR #92-compatible `windows.json`.
pub fn write_observations_json(path: &Path, obs: &Observations) -> Result<()> {
    obs.validate()?;
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let bytes = serde_json::to_vec_pretty(obs)?;
    let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
    fs::write(&tmp, &bytes).with_context(|| format!("write temp {}", tmp.display()))?;
    fs::rename(&tmp, path).with_context(|| format!("rename {} -> {}", tmp.display(), path.display()))?;
    Ok(())
}

#[inline]
fn bf16_bits_is_finite(bits: u16) -> bool {
    (bits & 0x7f80) != 0x7f80
}

fn validate_bf16_bytes_finite(name: &str, bytes: &[u8]) -> Result<()> {
    if !bytes.len().is_multiple_of(2) {
        bail!("{name}: odd BF16 byte length {}", bytes.len());
    }
    for (idx, chunk) in bytes.chunks_exact(2).enumerate() {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        if !bf16_bits_is_finite(bits) {
            bail!("{name}: non-finite BF16 value at element {idx} (0x{bits:04x})");
        }
    }
    Ok(())
}

fn bf16_bytes_to_tensor(bytes: &[u8], shape: &[usize], device: &Device) -> Result<Tensor> {
    let elems: Vec<half::bf16> = bytes
        .chunks_exact(2)
        .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])))
        .collect();
    let t = Tensor::from_vec(elems, shape, &Device::Cpu)?;
    if device.is_cpu() {
        Ok(t)
    } else {
        Ok(t.to_device(device)?)
    }
}

fn tensor_bf16_to_le_bytes(t: &Tensor, name: &str) -> Result<Vec<u8>> {
    if t.dtype() != DType::BF16 {
        bail!("{name}: expected DType::BF16, got {:?}", t.dtype());
    }
    let cpu = t.to_device(&Device::Cpu)?.contiguous()?;
    let vals = cpu.flatten_all()?.to_vec1::<half::bf16>()?;
    let mut out = Vec::with_capacity(vals.len() * 2);
    for (idx, &v) in vals.iter().enumerate() {
        let bits = v.to_bits();
        if !bf16_bits_is_finite(bits) {
            bail!("{name}: non-finite BF16 value at element {idx} (0x{bits:04x})");
        }
        out.extend_from_slice(&bits.to_le_bytes());
    }
    Ok(out)
}

/// Validated 8-child BF16 tensor bank loaded from `children.safetensors` or `trained.safetensors`.
#[derive(Debug, Clone)]
pub struct LoadedChildren {
    /// `[8, 2 * moe_intermediate_size, hidden_size]` in `DType::BF16`.
    pub gate_up_proj: Tensor,
    /// `[8, hidden_size, moe_intermediate_size]` in `DType::BF16`.
    pub down_proj: Tensor,
    pub hidden_size: usize,
    pub moe_intermediate_size: usize,
    pub sha256: String,
}

/// Validated growth pilot bundle (`pilot.json` + `children.safetensors` + optional `windows.json`).
#[derive(Debug, Clone)]
pub struct LoadedGrowthPilot {
    pub pilot: Pilot,
    pub pilot_sha256: String,
    pub children: LoadedChildren,
    pub pilot_dir: PathBuf,
}

/// Read-only validated loader for `children.safetensors` / `trained.safetensors`.
///
/// Enforces PR #92's exact contract:
/// - Optional exact SHA-256 digest match.
/// - Exactly 2 tensors: `children.gate_up_proj` (`[8, 2*I, H]` `BF16`) and `children.down_proj`
///   (`[8, H, I]` `BF16`), with `H > 0, I > 0` and per-tensor size `<= 128 MiB`.
/// - 100% finite BF16 weights.
pub fn load_children_safetensors(
    path: &Path,
    expected_sha256: Option<&str>,
    device: &Device,
) -> Result<LoadedChildren> {
    let meta = fs::metadata(path).with_context(|| format!("stat {}", path.display()))?;
    if meta.len() as usize > MAX_SIDECAR_FILE_BYTES {
        bail!(
            "{}: sidecar exceeds maximum allowed size ({} > {} bytes)",
            path.display(),
            meta.len(),
            MAX_SIDECAR_FILE_BYTES
        );
    }
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let digest = sha256_bytes(&bytes);
    if let Some(exp) = expected_sha256 {
        if digest != exp {
            bail!(
                "{}: children SHA-256 mismatch (got {digest}, expected {exp})",
                path.display()
            );
        }
    }
    let st = SafeTensors::deserialize(&bytes)
        .map_err(|e| anyhow::anyhow!("deserialize {}: {e}", path.display()))?;
    if st.len() != 2 {
        bail!(
            "{}: expected exactly 2 child tensors, found {}",
            path.display(),
            st.len()
        );
    }
    let gu_view = st
        .tensor(CHILDREN_GATE_UP_KEY)
        .map_err(|_| anyhow::anyhow!("{}: missing tensor '{CHILDREN_GATE_UP_KEY}'", path.display()))?;
    let dn_view = st
        .tensor(CHILDREN_DOWN_KEY)
        .map_err(|_| anyhow::anyhow!("{}: missing tensor '{CHILDREN_DOWN_KEY}'", path.display()))?;

    if gu_view.dtype() != StDtype::BF16 || dn_view.dtype() != StDtype::BF16 {
        bail!(
            "{}: expected BF16 child banks, got gate_up={:?}, down={:?}",
            path.display(),
            gu_view.dtype(),
            dn_view.dtype()
        );
    }
    let dn_shape = dn_view.shape();
    let gu_shape = gu_view.shape();
    if dn_shape.len() != 3 || gu_shape.len() != 3 {
        bail!(
            "{}: expected rank-3 child tensors, got gate_up={gu_shape:?}, down={dn_shape:?}",
            path.display()
        );
    }
    let [dn_e, h, i] = [dn_shape[0], dn_shape[1], dn_shape[2]];
    let fused = i
        .checked_mul(2)
        .ok_or_else(|| anyhow::anyhow!("intermediate width overflow"))?;
    if dn_e != NUM_GROWTH_CHILDREN
        || h == 0
        || i == 0
        || gu_shape != [NUM_GROWTH_CHILDREN, fused, h]
    {
        bail!(
            "{}: invalid child bank shapes gate_up={gu_shape:?}, down={dn_shape:?} (expected [8, {}, {}] and [8, {}, {}])",
            path.display(),
            fused,
            h,
            h,
            i
        );
    }
    if gu_view.data().len() > MAX_CHILD_BANK_BYTES || dn_view.data().len() > MAX_CHILD_BANK_BYTES {
        bail!("{}: child tensor exceeds {MAX_CHILD_BANK_BYTES} bytes", path.display());
    }
    validate_bf16_bytes_finite(CHILDREN_GATE_UP_KEY, gu_view.data())?;
    validate_bf16_bytes_finite(CHILDREN_DOWN_KEY, dn_view.data())?;

    let gate_up_proj = bf16_bytes_to_tensor(gu_view.data(), gu_shape, device)?;
    let down_proj = bf16_bytes_to_tensor(dn_view.data(), dn_shape, device)?;

    Ok(LoadedChildren {
        gate_up_proj,
        down_proj,
        hidden_size: h,
        moe_intermediate_size: i,
        sha256: digest,
    })
}

/// Read-only validated loader for a PR #92 growth pilot directory (`pilot.json` +
/// `children.safetensors` + optional `windows.json`).
pub fn load_growth_pilot(
    pilot_dir: &Path,
    expected_base_sha256: Option<&str>,
    device: &Device,
) -> Result<LoadedGrowthPilot> {
    let manifest_path = pilot_dir.join("pilot.json");
    let raw =
        fs::read(&manifest_path).with_context(|| format!("read {}", manifest_path.display()))?;
    let pilot_sha256 = sha256_bytes(&raw);
    let pilot: Pilot = serde_json::from_slice(&raw)
        .with_context(|| format!("parse {}", manifest_path.display()))?;

    if pilot.schema != GROWTH_SCHEMA {
        bail!(
            "{}: unexpected schema '{}' (expected '{GROWTH_SCHEMA}')",
            manifest_path.display(),
            pilot.schema
        );
    }
    if !is_valid_sha256_hex(&pilot.base_sha256)
        || !is_valid_sha256_hex(&pilot.observations_sha256)
        || !is_valid_sha256_hex(&pilot.children_sha256)
    {
        bail!("{}: invalid SHA-256 digest field in pilot manifest", manifest_path.display());
    }
    pilot.plan.validate()?;
    if let Some(exp) = expected_base_sha256 {
        if pilot.base_sha256 != exp {
            bail!(
                "{}: base_sha256 mismatch (pilot={}, checkpoint={exp})",
                manifest_path.display(),
                pilot.base_sha256
            );
        }
    }

    let windows_path = pilot_dir.join("windows.json");
    if windows_path.exists() {
        let win_bytes =
            fs::read(&windows_path).with_context(|| format!("read {}", windows_path.display()))?;
        if sha256_bytes(&win_bytes) != pilot.observations_sha256 {
            bail!(
                "{}: observations_sha256 mismatch against pilot.json",
                windows_path.display()
            );
        }
        let obs: Observations = serde_json::from_slice(&win_bytes)
            .with_context(|| format!("parse {}", windows_path.display()))?;
        let decided = obs.decide()?;
        if obs.base_sha256 != pilot.base_sha256 || decided.as_ref() != Some(&pilot.plan) {
            bail!(
                "{}: windows.json decision or base_sha256 disagrees with pilot.json",
                windows_path.display()
            );
        }
    }

    let children = load_children_safetensors(
        &pilot_dir.join("children.safetensors"),
        Some(&pilot.children_sha256),
        device,
    )?;

    Ok(LoadedGrowthPilot {
        pilot,
        pilot_sha256,
        children,
        pilot_dir: pilot_dir.to_path_buf(),
    })
}

/// Export the 8 trained child BF16 rows (`children.gate_up_proj` `[8, 2*I, H]`,
/// `children.down_proj` `[8, H, I]`) to a new safetensors file without overwriting any existing
/// file. Fails closed on non-finite values, wrong shapes/dtypes, or pre-existing destination.
/// Returns the lowercase hex SHA-256 digest of the written file.
pub fn write_children_safetensors(
    out_path: &Path,
    gate_up_bf16: &Tensor,
    down_bf16: &Tensor,
) -> Result<String> {
    let (gu_e, gu_2i, gu_h) = gate_up_bf16
        .dims3()
        .context("children.gate_up_proj must be rank-3 [8, 2*I, H]")?;
    let (dn_e, dn_h, dn_i) = down_bf16
        .dims3()
        .context("children.down_proj must be rank-3 [8, H, I]")?;
    let fused = dn_i
        .checked_mul(2)
        .ok_or_else(|| anyhow::anyhow!("intermediate width overflow"))?;
    if gu_e != NUM_GROWTH_CHILDREN
        || dn_e != NUM_GROWTH_CHILDREN
        || dn_h == 0
        || dn_i == 0
        || gu_2i != fused
        || gu_h != dn_h
    {
        bail!(
            "incompatible child bank shapes for export: gate_up=[{gu_e}, {gu_2i}, {gu_h}], down=[{dn_e}, {dn_h}, {dn_i}]"
        );
    }

    let gu_bytes = tensor_bf16_to_le_bytes(gate_up_bf16, CHILDREN_GATE_UP_KEY)?;
    let dn_bytes = tensor_bf16_to_le_bytes(down_bf16, CHILDREN_DOWN_KEY)?;
    if gu_bytes.len() > MAX_CHILD_BANK_BYTES || dn_bytes.len() > MAX_CHILD_BANK_BYTES {
        bail!("exported child tensor exceeds {MAX_CHILD_BANK_BYTES} bytes");
    }

    let gu_shape = vec![NUM_GROWTH_CHILDREN, fused, dn_h];
    let dn_shape = vec![NUM_GROWTH_CHILDREN, dn_h, dn_i];
    let mut views: BTreeMap<&str, TensorView<'_>> = BTreeMap::new();
    views.insert(
        CHILDREN_DOWN_KEY,
        TensorView::new(StDtype::BF16, dn_shape, &dn_bytes)
            .map_err(|e| anyhow::anyhow!("build TensorView {CHILDREN_DOWN_KEY}: {e}"))?,
    );
    views.insert(
        CHILDREN_GATE_UP_KEY,
        TensorView::new(StDtype::BF16, gu_shape, &gu_bytes)
            .map_err(|e| anyhow::anyhow!("build TensorView {CHILDREN_GATE_UP_KEY}: {e}"))?,
    );

    let serialized = safetensors::tensor::serialize(&views, None)
        .map_err(|e| anyhow::anyhow!("serialize child safetensors: {e}"))?;
    let digest = sha256_bytes(&serialized);

    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(out_path)
        .with_context(|| {
            format!(
                "create new trained sidecar {} (refusing to overwrite existing file)",
                out_path.display()
            )
        })?;
    file.write_all(&serialized)
        .with_context(|| format!("write {}", out_path.display()))?;
    file.sync_all()
        .with_context(|| format!("sync {}", out_path.display()))?;
    Ok(digest)
}

/// Verification summary matching PR #92's `hanzo-evo grow-experts candidate`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainedChildrenAudit {
    pub pilot_sha256: String,
    pub trained_sha256: String,
    pub candidate_sha256: String,
    pub children_changed: [bool; NUM_GROWTH_CHILDREN],
    pub all_children_changed: bool,
}

/// Verify an exported `trained.safetensors` against `pilot_dir/children.safetensors` using
/// PR #92's exact `candidate()` contract (exact tensor names, BF16 dtype, identical `[8, 2*I, H]`
/// and `[8, H, I]` shapes, 100% finite values, per-child change detection, and deterministic
/// `candidate_sha256 = sha256("zen8-growth-v1:{pilot_sha256}:{trained_sha256}")`).
pub fn verify_trained_children(
    pilot_dir: &Path,
    trained_path: &Path,
    require_all_changed: bool,
) -> Result<TrainedChildrenAudit> {
    let loaded = load_growth_pilot(pilot_dir, None, &Device::Cpu)?;
    let seed_bytes = fs::read(pilot_dir.join("children.safetensors"))?;
    let trained_bytes =
        fs::read(trained_path).with_context(|| format!("read {}", trained_path.display()))?;
    let trained_sha256 = sha256_bytes(&trained_bytes);

    let seed_st = SafeTensors::deserialize(&seed_bytes)
        .map_err(|e| anyhow::anyhow!("deserialize seed children: {e}"))?;
    let trained_st = SafeTensors::deserialize(&trained_bytes)
        .map_err(|e| anyhow::anyhow!("deserialize {}: {e}", trained_path.display()))?;

    if seed_st.len() != 2 || trained_st.len() != 2 {
        bail!("expected exactly two child banks in both seed and trained sidecars");
    }

    let mut changed = [false; NUM_GROWTH_CHILDREN];
    for name in [CHILDREN_GATE_UP_KEY, CHILDREN_DOWN_KEY] {
        let a = seed_st
            .tensor(name)
            .map_err(|_| anyhow::anyhow!("seed missing {name}"))?;
        let b = trained_st
            .tensor(name)
            .map_err(|_| anyhow::anyhow!("trained missing {name}"))?;
        if a.dtype() != StDtype::BF16
            || b.dtype() != StDtype::BF16
            || a.shape() != b.shape()
            || a.shape().len() != 3
            || a.shape()[0] != NUM_GROWTH_CHILDREN
            || a.shape().contains(&0)
            || a.data().len() > MAX_CHILD_BANK_BYTES
            || a.data().len() != b.data().len()
        {
            bail!("trained child bank '{name}' shape or dtype mismatch");
        }
        validate_bf16_bytes_finite(name, b.data())?;
        let stride = a.data().len() / NUM_GROWTH_CHILDREN;
        for (idx, (u, v)) in a
            .data()
            .chunks_exact(stride)
            .zip(b.data().chunks_exact(stride))
            .enumerate()
        {
            changed[idx] |= u != v;
        }
    }

    let all_children_changed = changed.iter().all(|&c| c);
    if require_all_changed && !all_children_changed {
        bail!(
            "each child must have a trained update (changed={changed:?})"
        );
    }

    let candidate_sha256 = sha256_bytes(
        format!("{GROWTH_SCHEMA}:{}:{trained_sha256}", loaded.pilot_sha256).as_bytes(),
    );
    Ok(TrainedChildrenAudit {
        pilot_sha256: loaded.pilot_sha256,
        trained_sha256,
        candidate_sha256,
        children_changed: changed,
        all_children_changed,
    })
}

/// `silu(g) * u` in F32 with one rounding to `dtype`, bit-identical to `FusedMoe`'s `swiglu_rounded`.
fn swiglu_rounded(g: &Tensor, u: &Tensor, dtype: DType) -> hanzo_ml::Result<Tensor> {
    let g = g.to_dtype(DType::F32)?;
    let u = u.to_dtype(DType::F32)?;
    ((g.clone() / (g.neg()?.exp()? + 1.0)?)? * u)?.to_dtype(dtype)
}

/// Live opt-in Zen 8 growth sidecar attached to a single `FusedMoe` block (`plan.layer`).
///
/// Keeps 100% of base checkpoint weights frozen and untouched; only the 16 child `Var`s
/// (`8 * gate_up_proj [2*I, H]` + `8 * down_proj [H, I]`, stored in F32 master precision for
/// AdamW and rounded to BF16/activation dtype in forward) are trainable.
pub struct GrowthSidecarRuntime {
    plan: Plan,
    pilot: Option<Pilot>,
    pilot_sha256: Option<String>,
    hidden_size: usize,
    moe_intermediate_size: usize,
    enabled: AtomicBool,
    child_counts: [AtomicU64; NUM_GROWTH_CHILDREN],
    /// 8 trainable child `gate_up_proj` master parameters, each `[2*I, H]` in `F32`.
    gate_up_vars: Vec<Var>,
    /// 8 trainable child `down_proj` master parameters, each `[H, I]` in `F32`.
    down_vars: Vec<Var>,
}

impl std::fmt::Debug for GrowthSidecarRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GrowthSidecarRuntime")
            .field("layer", &self.plan.layer)
            .field("parents", &self.plan.parents)
            .field("child_from_rank", &self.plan.child_from_rank)
            .field("enabled", &self.is_enabled())
            .field("child_counts", &self.child_counts())
            .finish()
    }
}

impl GrowthSidecarRuntime {
    /// Initialize a bypassed (`enabled = false`) runtime sidecar from a validated pilot bundle.
    pub fn from_loaded_pilot(loaded: &LoadedGrowthPilot, device: &Device) -> Result<Self> {
        Self::from_loaded_children(
            loaded.pilot.plan.clone(),
            Some(loaded.pilot.clone()),
            Some(loaded.pilot_sha256.clone()),
            &loaded.children,
            false,
            device,
        )
    }

    /// Initialize a runtime sidecar from validated [`LoadedChildren`] (used for native
    /// in-checkpoint `growth/children.safetensors` auto-discovery).
    pub fn from_loaded_children(
        plan: Plan,
        pilot: Option<Pilot>,
        pilot_sha256: Option<String>,
        children: &LoadedChildren,
        enabled: bool,
        device: &Device,
    ) -> Result<Self> {
        plan.validate()?;
        let gu_all = children.gate_up_proj.to_device(device)?.to_dtype(DType::F32)?;
        let dn_all = children.down_proj.to_device(device)?.to_dtype(DType::F32)?;
        let mut gate_up_vars = Vec::with_capacity(NUM_GROWTH_CHILDREN);
        let mut down_vars = Vec::with_capacity(NUM_GROWTH_CHILDREN);
        for j in 0..NUM_GROWTH_CHILDREN {
            gate_up_vars.push(Var::from_tensor(&gu_all.get(j)?.contiguous()?)?);
            down_vars.push(Var::from_tensor(&dn_all.get(j)?.contiguous()?)?);
        }
        Ok(Self {
            plan,
            pilot,
            pilot_sha256,
            hidden_size: children.hidden_size,
            moe_intermediate_size: children.moe_intermediate_size,
            enabled: AtomicBool::new(enabled),
            child_counts: std::array::from_fn(|_| AtomicU64::new(0)),
            gate_up_vars,
            down_vars,
        })
    }

    /// Initialize a runtime sidecar directly from in-shard BF16 child tensors (`[8, 2*I, H]`
    /// and `[8, H, I]`), validating plan invariants, shapes, and 100% BF16 finiteness.
    pub fn from_plan_and_tensors(
        plan: Plan,
        gate_up_bf16: &Tensor,
        down_bf16: &Tensor,
        expected_hidden: usize,
        expected_inter: usize,
        enabled: bool,
        device: &Device,
    ) -> Result<Self> {
        plan.validate()?;
        let (gu_e, gu_2i, gu_h) = gate_up_bf16
            .dims3()
            .context("native growth gate_up_proj must be rank-3 [8, 2*I, H]")?;
        let (dn_e, dn_h, dn_i) = down_bf16
            .dims3()
            .context("native growth down_proj must be rank-3 [8, H, I]")?;
        let fused = expected_inter
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("intermediate width overflow"))?;
        if gu_e != NUM_GROWTH_CHILDREN
            || dn_e != NUM_GROWTH_CHILDREN
            || gu_2i != fused
            || gu_h != expected_hidden
            || dn_h != expected_hidden
            || dn_i != expected_inter
        {
            bail!(
                "native growth layer {} tensor shape mismatch: gate_up=[{gu_e}, {gu_2i}, {gu_h}], down=[{dn_e}, {dn_h}, {dn_i}], expected [8, {fused}, {expected_hidden}] & [8, {expected_hidden}, {expected_inter}]",
                plan.layer
            );
        }
        let gu_bf16 = if gate_up_bf16.dtype() == DType::BF16 {
            gate_up_bf16.clone()
        } else {
            gate_up_bf16.to_dtype(DType::BF16)?
        };
        let dn_bf16 = if down_bf16.dtype() == DType::BF16 {
            down_bf16.clone()
        } else {
            down_bf16.to_dtype(DType::BF16)?
        };
        // Validate 100% BF16 finiteness fail-closed before mounting.
        let _ = tensor_bf16_to_le_bytes(&gu_bf16, CHILDREN_GATE_UP_KEY)?;
        let _ = tensor_bf16_to_le_bytes(&dn_bf16, CHILDREN_DOWN_KEY)?;

        let gu_all = gu_bf16.to_device(device)?.to_dtype(DType::F32)?;
        let dn_all = dn_bf16.to_device(device)?.to_dtype(DType::F32)?;
        let mut gate_up_vars = Vec::with_capacity(NUM_GROWTH_CHILDREN);
        let mut down_vars = Vec::with_capacity(NUM_GROWTH_CHILDREN);
        for j in 0..NUM_GROWTH_CHILDREN {
            gate_up_vars.push(Var::from_tensor(&gu_all.get(j)?.contiguous()?)?);
            down_vars.push(Var::from_tensor(&dn_all.get(j)?.contiguous()?)?);
        }
        Ok(Self {
            plan,
            pilot: None,
            pilot_sha256: None,
            hidden_size: expected_hidden,
            moe_intermediate_size: expected_inter,
            enabled: AtomicBool::new(enabled),
            child_counts: std::array::from_fn(|_| AtomicU64::new(0)),
            gate_up_vars,
            down_vars,
        })
    }

    /// Verify that all 8 child rows currently match their declared base parent rows bit-for-bit
    /// in BF16 (matching PR #93's `attach_growth_pilot` precondition).
    pub fn verify_matches_base_parents(
        &self,
        base_gate: &Tensor,
        base_up: &Tensor,
        base_down: &Tensor,
    ) -> Result<()> {
        let (ge, gi, gh) = base_gate.dims3()?;
        let (ue, ui, uh) = base_up.dims3()?;
        let (de, dh, di) = base_down.dims3()?;
        if ge != NUM_BASE_EXPERTS
            || ue != NUM_BASE_EXPERTS
            || de != NUM_BASE_EXPERTS
            || gh != self.hidden_size
            || uh != self.hidden_size
            || dh != self.hidden_size
            || gi != self.moe_intermediate_size
            || ui != self.moe_intermediate_size
            || di != self.moe_intermediate_size
        {
            bail!(
                "base expert bank shape mismatch on layer {}: gate={:?}, up={:?}, down={:?}, expected [256, {}, {}] & [256, {}, {}]",
                self.plan.layer,
                base_gate.dims(),
                base_up.dims(),
                base_down.dims(),
                self.moe_intermediate_size,
                self.hidden_size,
                self.hidden_size,
                self.moe_intermediate_size
            );
        }

        let inter = self.moe_intermediate_size;
        for (j, &parent) in self.plan.parents.iter().enumerate() {
            let child_gu = self.gate_up_vars[j].as_tensor().to_dtype(DType::BF16)?;
            let child_g = tensor_bf16_to_le_bytes(&child_gu.narrow(0, 0, inter)?, "child.gate")?;
            let child_u = tensor_bf16_to_le_bytes(&child_gu.narrow(0, inter, inter)?, "child.up")?;
            let child_d = tensor_bf16_to_le_bytes(
                &self.down_vars[j].as_tensor().to_dtype(DType::BF16)?,
                "child.down",
            )?;

            let parent_g = tensor_bf16_to_le_bytes(
                &base_gate.get(parent)?.to_dtype(DType::BF16)?,
                "parent.gate",
            )?;
            let parent_u = tensor_bf16_to_le_bytes(
                &base_up.get(parent)?.to_dtype(DType::BF16)?,
                "parent.up",
            )?;
            let parent_d = tensor_bf16_to_le_bytes(
                &base_down.get(parent)?.to_dtype(DType::BF16)?,
                "parent.down",
            )?;

            if child_g != parent_g || child_u != parent_u || child_d != parent_d {
                bail!(
                    "FAIL-CLOSED: growth child {j} (parent {parent}) on layer {} does not match base parent BF16 weights bit-for-bit",
                    self.plan.layer
                );
            }
        }
        Ok(())
    }

    #[inline]
    pub fn layer(&self) -> usize {
        self.plan.layer
    }

    #[inline]
    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    #[inline]
    pub fn moe_intermediate_size(&self) -> usize {
        self.moe_intermediate_size
    }

    pub fn pilot(&self) -> Option<&Pilot> {
        self.pilot.as_ref()
    }

    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    pub fn pilot_sha256(&self) -> Option<&str> {
        self.pilot_sha256.as_deref()
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Acquire)
    }

    pub fn set_enabled(&self, enabled: bool) {
        self.enabled.store(enabled, Ordering::Release);
    }

    pub fn child_counts(&self) -> [u64; NUM_GROWTH_CHILDREN] {
        std::array::from_fn(|j| self.child_counts[j].load(Ordering::Relaxed))
    }

    pub fn reset_child_counts(&self) {
        for c in &self.child_counts {
            c.store(0, Ordering::Relaxed);
        }
    }

    /// Return the 16 trainable child `Var`s (`8 * gate_up` + `8 * down`, all F32).
    pub fn trainable_vars(&self) -> Vec<Var> {
        let mut vars = Vec::with_capacity(NUM_GROWTH_CHILDREN * 2);
        vars.extend(self.gate_up_vars.iter().cloned());
        vars.extend(self.down_vars.iter().cloned());
        vars
    }

    /// Stack and export the 8 trained child BF16 rows to a new `trained.safetensors` file.
    pub fn export_trained_children(&self, out_path: &Path) -> Result<String> {
        let gu_slices: Vec<Tensor> = self
            .gate_up_vars
            .iter()
            .map(|v| v.as_tensor().detach().to_dtype(DType::BF16))
            .collect::<hanzo_ml::Result<Vec<_>>>()?;
        let dn_slices: Vec<Tensor> = self
            .down_vars
            .iter()
            .map(|v| v.as_tensor().detach().to_dtype(DType::BF16))
            .collect::<hanzo_ml::Result<Vec<_>>>()?;
        let gu = Tensor::stack(&gu_slices, 0)?.contiguous()?;
        let dn = Tensor::stack(&dn_slices, 0)?.contiguous()?;
        write_children_safetensors(out_path, &gu, &dn)
    }

    /// Reload verified trained BF16 child rows into this runtime sidecar (disables growth and
    /// clears `child_counts` before updating, matching PR #93's `load_growth_children`).
    pub fn load_trained_children(&self, path: &Path, expected_sha256: &str) -> Result<()> {
        let dev = self.gate_up_vars[0].device().clone();
        let loaded = load_children_safetensors(path, Some(expected_sha256), &dev)?;
        if loaded.hidden_size != self.hidden_size
            || loaded.moe_intermediate_size != self.moe_intermediate_size
        {
            bail!(
                "trained sidecar dims ({}, {}) mismatch sidecar ({}, {})",
                loaded.hidden_size,
                loaded.moe_intermediate_size,
                self.hidden_size,
                self.moe_intermediate_size
            );
        }
        self.set_enabled(false);
        let gu_f32 = loaded.gate_up_proj.to_dtype(DType::F32)?;
        let dn_f32 = loaded.down_proj.to_dtype(DType::F32)?;
        for j in 0..NUM_GROWTH_CHILDREN {
            self.gate_up_vars[j].set(&gu_f32.get(j)?.contiguous()?)?;
            self.down_vars[j].set(&dn_f32.get(j)?.contiguous()?)?;
        }
        self.reset_child_counts();
        Ok(())
    }

    /// Replace routed outputs for any `(token, rank)` slots mapped to children `256..264` by
    /// [`Plan::route_slot`].
    ///
    /// - Keeps all non-child slots bit-identical to `base_routed` via `where_cond`.
    /// - Runs each active child `j` with the exact same rounding/activation precision as
    ///   `UnquantLinear::gather_forward_raw` + `swiglu_rounded`, guaranteeing `max_abs_logit_error == 0.0`
    ///   at step 0 when child weights equal their declared parent rows.
    /// - Fully differentiable with respect to `gate_up_vars` and `down_vars` (and `gate_in_2d` /
    ///   `up_in_2d`), while leaving base expert weights 100% frozen.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_child_substitution<F>(
        &self,
        layer_idx: usize,
        gate_in_2d: &Tensor,
        up_in_2d: &Tensor,
        ids: &Tensor,
        base_routed: &Tensor,
        act_dtype: DType,
        record_telemetry: bool,
        down_had: F,
    ) -> hanzo_ml::Result<Tensor>
    where
        F: Fn(Tensor) -> hanzo_ml::Result<Tensor>,
    {
        if !self.is_enabled() || layer_idx != self.plan.layer {
            return Ok(base_routed.clone());
        }

        let (num_tokens, top_k, hidden_dim) = base_routed.dims3()?;
        if top_k != TOP_K || hidden_dim != self.hidden_size {
            hanzo_ml::bail!(
                "GrowthSidecarRuntime shape mismatch on layer {layer_idx}: routed={:?}, expected top_k={TOP_K}, hidden={}",
                base_routed.dims(),
                self.hidden_size
            );
        }
        let total_slots = num_tokens * top_k;
        if total_slots == 0 {
            return Ok(base_routed.clone());
        }

        let ids_host = ids
            .to_device(&Device::Cpu)?
            .to_dtype(DType::U32)?
            .flatten_all()?
            .to_vec1::<u32>()?;
        if ids_host.len() != total_slots {
            hanzo_ml::bail!(
                "GrowthSidecarRuntime ids length {} != total_slots {total_slots}",
                ids_host.len()
            );
        }

        let mut child_slots: [Vec<u32>; NUM_GROWTH_CHILDREN] = Default::default();
        let mut child_toks: [Vec<u32>; NUM_GROWTH_CHILDREN] = Default::default();
        let mut is_child_slot = vec![0u8; total_slots];
        let mut any_child = false;

        for t in 0..num_tokens {
            let row_base = t * top_k;
            for r in 0..top_k {
                let slot = row_base + r;
                let parent_id = ids_host[slot] as usize;
                let routed_id = self.plan.route_slot(layer_idx, parent_id, r, true);
                if routed_id >= NUM_BASE_EXPERTS {
                    let c = routed_id - NUM_BASE_EXPERTS;
                    child_slots[c].push(slot as u32);
                    child_toks[c].push(t as u32);
                    is_child_slot[slot] = 1;
                    any_child = true;
                }
            }
        }

        if record_telemetry {
            for (c, slots) in child_slots.iter().enumerate() {
                if !slots.is_empty() {
                    self.child_counts[c].fetch_add(slots.len() as u64, Ordering::Relaxed);
                }
            }
        }

        if !any_child {
            return Ok(base_routed.clone());
        }

        let dev = base_routed.device();
        let out_dtype = base_routed.dtype();
        // Match UnquantLinear::gather_forward_raw precision on CPU/GPU so step-0 child outputs are
        // bit-identical to base parent outputs (`max_abs_logit_error == 0.0`) AND backward passes
        // work cleanly across CPU (both with and without Accelerate), Metal, and CUDA.
        let use_cpu_f32 = matches!(dev.location(), DeviceLocation::Cpu)
            && out_dtype != DType::F32
            && (cfg!(feature = "accelerate") || base_routed.track_op() || gate_in_2d.track_op());
        let work_dtype = if use_cpu_f32 { DType::F32 } else { out_dtype };
        let inter = self.moe_intermediate_size;

        let mut child_accum = Tensor::zeros((total_slots, hidden_dim), out_dtype, dev)?;

        for c in 0..NUM_GROWTH_CHILDREN {
            if child_slots[c].is_empty() {
                continue;
            }
            let slot_pos = Tensor::new(child_slots[c].as_slice(), dev)?;
            let tok_pos = Tensor::new(child_toks[c].as_slice(), dev)?;

            let x_g = gate_in_2d.index_select(&tok_pos, 0)?.to_dtype(work_dtype)?;
            let x_u = up_in_2d.index_select(&tok_pos, 0)?.to_dtype(work_dtype)?;

            // Round master F32 Var to out_dtype (BF16 on canonical BF16 checkpoints) first so
            // step-0 weights match base BF16 weights bit-for-bit, then compute in work_dtype.
            let w_gu_rounded = self.gate_up_vars[c].as_tensor().to_dtype(out_dtype)?;
            let w_g_t = w_gu_rounded.narrow(0, 0, inter)?.t()?.to_dtype(work_dtype)?;
            let w_u_t = w_gu_rounded
                .narrow(0, inter, inter)?
                .t()?
                .to_dtype(work_dtype)?;
            let w_d_rounded = self.down_vars[c].as_tensor().to_dtype(out_dtype)?;
            let w_d_t = w_d_rounded.t()?.to_dtype(work_dtype)?;

            let g_c = x_g.matmul(&w_g_t)?.to_dtype(out_dtype)?;
            let u_c = x_u.matmul(&w_u_t)?.to_dtype(out_dtype)?;
            let act_c = swiglu_rounded(&g_c, &u_c, act_dtype)?;
            let act_c = down_had(act_c)?;
            let y_c = act_c.to_dtype(work_dtype)?.matmul(&w_d_t)?.to_dtype(out_dtype)?;

            child_accum = child_accum.index_add(&slot_pos, &y_c, 0)?;
        }

        let base_flat = base_routed.contiguous()?.reshape((total_slots, hidden_dim))?;
        let mask_u8 = Tensor::new(is_child_slot.as_slice(), dev)?
            .unsqueeze(1)?
            .broadcast_as((total_slots, hidden_dim))?;
        let merged = mask_u8.where_cond(&child_accum, &base_flat)?;
        merged.reshape((num_tokens, top_k, hidden_dim))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_observations() -> Observations {
        Observations {
            base_sha256: "a".repeat(64),
            windows: std::array::from_fn(|n| Window {
                epoch: n as u64,
                tokens: 4096,
                validation_nll: 1.0,
                layers: [16, 35]
                    .map(|layer| {
                        let mut rows = vec![[16u64; 8]; NUM_BASE_EXPERTS];
                        let extra = if layer == 16 { 8 } else { 12 };
                        for i in 0..8 {
                            rows[i] = [16 + extra; 8];
                            rows[i + 8] = [16 - extra; 8];
                        }
                        Layer {
                            layer,
                            rank_counts: rows,
                        }
                    })
                    .into_iter()
                    .collect(),
            }),
        }
    }

    #[test]
    fn plan_route_slot_and_policy_match_pr92() -> Result<()> {
        let mut obs = sample_observations();
        obs.windows[1].layers.reverse();
        let plan = obs.decide()?.expect("expected PROPOSE plan");
        assert_eq!(plan.layer, 35);
        assert_eq!(plan.child_from_rank, [4; 8]);
        assert_eq!(plan.parents, [0, 1, 2, 3, 4, 5, 6, 7]);

        // Disabled or wrong layer leaves parent ID untouched.
        assert_eq!(plan.route_slot(35, 0, 7, false), 0);
        assert_eq!(plan.route_slot(16, 0, 7, true), 0);
        // Stronger ranks (< child_from_rank) stay on parent; weaker ranks (>= child_from_rank) route to 256+j.
        assert_eq!(plan.route_slot(35, 0, 3, true), 0);
        assert_eq!(plan.route_slot(35, 0, 4, true), 256);
        assert_eq!(plan.route_slot(35, 7, 7, true), 263);
        // Non-parent expert always stays on itself.
        assert_eq!(plan.route_slot(35, 42, 7, true), 42);

        let ids = [7, 6, 5, 4, 3, 2, 1, 0];
        assert_eq!(plan.route(35, ids, false)?, ids);
        assert_eq!(plan.route(16, ids, true)?, ids);
        assert_eq!(plan.route(35, ids, true)?, [7, 6, 5, 4, 259, 258, 257, 256]);
        assert!(plan.route(35, [256; 8], true).is_err());
        Ok(())
    }

    #[test]
    fn rank_histogram_collector_emits_valid_pr92_windows_json() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let out_path = dir.path().join("windows.json");
        let base_sha = "b".repeat(64);
        let mut collector = RankHistogramCollector::default_zen8();
        assert_eq!(collector.layers().len(), 24);
        assert_eq!(collector.layers()[0], 16);
        assert_eq!(*collector.layers().last().unwrap(), 39);

        // Emit 3 consecutive epochs x 4096 tokens across L16..=39 with concentrated pressure on L32.
        for epoch in 0..3u64 {
            for layer in 16..40usize {
                let mut ids_flat = Vec::with_capacity(4096 * TOP_K);
                for tok in 0..4096usize {
                    let group = if layer == 32 && tok % 2 == 0 {
                        0usize
                    } else {
                        (tok % 32) * 8
                    };
                    for r in 0..TOP_K {
                        let e = (group + (tok + r) % 8) % NUM_BASE_EXPERTS;
                        ids_flat.push(e as u32);
                    }
                }
                collector.record_route(layer, &ids_flat, 4096, TOP_K)?;
            }
            let win = collector.finish_window(epoch, 1.25)?;
            assert_eq!(win.tokens, 4096);
            assert_eq!(win.layers.len(), 24);
            for l in &win.layers {
                for r in 0..TOP_K {
                    let col_sum: u64 = l.rank_counts.iter().map(|row| row[r]).sum();
                    assert_eq!(col_sum, 4096, "layer {} rank {r} column sum mismatch", l.layer);
                }
            }
        }

        let obs = collector.write_windows_json(&out_path, base_sha.clone())?;
        let reparsed: Observations = serde_json::from_slice(&fs::read(&out_path)?)?;
        assert_eq!(reparsed.base_sha256, base_sha);
        assert_eq!(reparsed.windows.len(), 3);
        let plan = reparsed.decide()?.expect("expected L32 plan from collected windows");
        assert_eq!(plan.layer, 32);
        assert_eq!(obs.decide()?, Some(plan));
        Ok(())
    }

    #[test]
    fn children_safetensors_roundtrip_and_finiteness_guard() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let out = dir.path().join("children.safetensors");
        let gu = Tensor::randn(0.0f32, 0.2, (8, 8, 8), &Device::Cpu)?.to_dtype(DType::BF16)?;
        let dn = Tensor::randn(0.0f32, 0.2, (8, 8, 4), &Device::Cpu)?.to_dtype(DType::BF16)?;

        let sha = write_children_safetensors(&out, &gu, &dn)?;
        // Never overwrites an existing file.
        assert!(write_children_safetensors(&out, &gu, &dn).is_err());

        let loaded = load_children_safetensors(&out, Some(&sha), &Device::Cpu)?;
        assert_eq!(loaded.hidden_size, 8);
        assert_eq!(loaded.moe_intermediate_size, 4);
        assert_eq!(loaded.sha256, sha);
        assert_eq!(loaded.gate_up_proj.dtype(), DType::BF16);
        assert_eq!(loaded.down_proj.dtype(), DType::BF16);

        // Digest mismatch is rejected.
        assert!(load_children_safetensors(&out, Some(&"c".repeat(64)), &Device::Cpu).is_err());

        // Non-finite BF16 value is rejected on export.
        let mut bad = vec![0.0f32; 8 * 8 * 4];
        bad[3] = f32::NAN;
        let bad_dn = Tensor::from_vec(bad, (8, 8, 4), &Device::Cpu)?.to_dtype(DType::BF16)?;
        let bad_path = dir.path().join("bad.safetensors");
        assert!(write_children_safetensors(&bad_path, &gu, &bad_dn).is_err());
        assert!(!bad_path.exists());
        Ok(())
    }

    #[test]
    fn zen8_growth_config_validation_and_checkpoint_discovery() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let model_dir = tmp.path();
        let plan = Plan {
            layer: 35,
            parents: [0, 1, 2, 3, 4, 5, 6, 7],
            child_from_rank: [4; 8],
        };

        // Empty checkpoint directory -> None.
        assert!(discover_checkpoint_growth(None, Some(model_dir))?.is_none());

        // Path traversal in children_file must fail closed.
        let bad_cfg = Zen8GrowthConfig {
            schema: GROWTH_SCHEMA.to_string(),
            enable_growth: true,
            base_sha256: None,
            layers: vec![Zen8GrowthLayerConfig {
                layer: 35,
                parents: plan.parents,
                child_from_rank: plan.child_from_rank,
                children_file: Some("../escape.safetensors".to_string()),
                pilot_file: None,
                children_sha256: None,
                candidate_sha256: None,
            }],
        };
        assert!(bad_cfg.validate().is_err());

        // Stage growth/pilot.json without children.safetensors -> fail closed!
        let gdir = model_dir.join(GROWTH_DIR_NAME);
        fs::create_dir_all(&gdir)?;
        let gu = Tensor::randn(0.0f32, 0.1, (8, 8, 8), &Device::Cpu)?.to_dtype(DType::BF16)?;
        let dn = Tensor::randn(0.0f32, 0.1, (8, 8, 4), &Device::Cpu)?.to_dtype(DType::BF16)?;
        let pilot_only = Pilot {
            schema: GROWTH_SCHEMA.to_string(),
            base_sha256: "a".repeat(64),
            observations_sha256: "b".repeat(64),
            plan: plan.clone(),
            children_sha256: "c".repeat(64),
        };
        fs::write(
            gdir.join(GROWTH_PILOT_FILE),
            serde_json::to_vec_pretty(&pilot_only)?,
        )?;
        assert!(discover_checkpoint_growth(None, Some(model_dir)).is_err());

        // Add matching children.safetensors -> pure growth/ directory discovery succeeds.
        let c_sha =
            write_children_safetensors(&gdir.join(GROWTH_CHILDREN_FILE), &gu, &dn)?;
        let valid_pilot = Pilot {
            children_sha256: c_sha.clone(),
            ..pilot_only
        };
        fs::write(
            gdir.join(GROWTH_PILOT_FILE),
            serde_json::to_vec_pretty(&valid_pilot)?,
        )?;

        let disc = discover_checkpoint_growth(None, Some(model_dir))?
            .expect("expected growth/ auto-discovery");
        assert!(disc.initial_enabled);
        assert_eq!(disc.layers.len(), 1);
        let l35 = disc.layers.get(&35).expect("layer 35");
        assert_eq!(l35.config.plan(), plan);
        assert_eq!(l35.config.children_sha256.as_deref(), Some(c_sha.as_str()));
        assert_eq!(l35.source, "growth_dir");

        // Matching config.json["zen8_growth"] + growth/ agrees and honors enable_growth = false.
        let matching_cfg = Zen8GrowthConfig {
            schema: GROWTH_SCHEMA.to_string(),
            enable_growth: false,
            base_sha256: Some("a".repeat(64)),
            layers: vec![Zen8GrowthLayerConfig {
                layer: 35,
                parents: plan.parents,
                child_from_rank: plan.child_from_rank,
                children_file: Some("growth/children.safetensors".to_string()),
                pilot_file: Some("growth/pilot.json".to_string()),
                children_sha256: Some(c_sha),
                candidate_sha256: None,
            }],
        };
        let disc_both = discover_checkpoint_growth(Some(&matching_cfg), Some(model_dir))?
            .expect("expected combined discovery");
        assert!(!disc_both.initial_enabled);
        assert_eq!(disc_both.layers[&35].source, "config.json+growth_dir");

        // Disagreeing config.json["zen8_growth"] vs growth/pilot.json fails closed!
        let mut mismatch_cfg = matching_cfg;
        mismatch_cfg.layers[0].child_from_rank = [3; 8];
        assert!(discover_checkpoint_growth(Some(&mismatch_cfg), Some(model_dir)).is_err());
        Ok(())
    }
}
