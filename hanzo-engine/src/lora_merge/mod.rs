//! Pure-Rust streaming HuggingFace PEFT LoRA adapter merger for safetensors checkpoints.
//!
//! Merges a PEFT LoRA adapter (`adapter_config.json` + single or sharded
//! `adapter_model.safetensors`) into a single-file or sharded safetensors base checkpoint
//! one shard at a time:
//!
//! - Exact `f32` accumulation for `W_out = W_base + scale * (alpha_eff / r_eff) * (B @ A)`
//!   (or `alpha_eff / sqrt(r_eff)` when `use_rslora = true`) before rounding back to
//!   `BF16` / `F16` / `F32` (default `preserve` keeps each base tensor's original dtype).
//! - Supports `rank_pattern` / `alpha_pattern` per-module overrides, arbitrary `--scale`
//!   sweeps (including `0.0` bit-identical passthrough), dense 2D and batched 3D MoE expert
//!   projections, `--dry-run`, and `--verify`.
//! - Streams one base shard at a time using memory-mapped I/O (`memmap2`) and zero-copy
//!   `safetensors::tensor::View` passthrough for untouched tensors, and direct file copy
//!   for untouched shards.
//! - Fails closed on unmatched adapter keys (unless `allow_unmatched` is set), missing
//!   `lora_A`/`lora_B` pairs, rank or dimension mismatches, quantized base weights, or
//!   non-finite values.
//! - Copies non-weight metadata/tokenizer files, updates `model.safetensors.index.json`
//!   when sharded, and writes a deterministic `merge_receipt.json`.

mod math;
mod peft;

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{bail, ensure, Context, Result};
use memmap2::Mmap;
use safetensors::tensor::{Dtype as StDtype, View};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tracing::{info, warn};

use math::{
    merge_single_tensor, passthrough_or_cast_tensor, shard_all_floats_match_dtype,
    verify_merged_output,
};
use peft::{
    compute_checkpoint_digest, compute_output_digest, inspect_base_checkpoint, load_peft_adapter,
    match_adapter_keys, resolve_pattern_override, sha256_bytes, sha256_file, usize_to_f64,
    validate_base_and_adapter_shapes, AdapterPair, BaseCheckpoint, LoadedAdapter,
};

pub(crate) const RECEIPT_SCHEMA_VERSION: u32 = 1;
pub(crate) const RECEIPT_FILENAME: &str = "merge_receipt.json";
pub(crate) const MODEL_INDEX_FILENAME: &str = "model.safetensors.index.json";
pub(crate) const SINGLE_MODEL_FILENAME: &str = "model.safetensors";
pub(crate) const ADAPTER_CONFIG_FILENAME: &str = "adapter_config.json";
pub(crate) const ADAPTER_INDEX_FILENAME: &str = "adapter_model.safetensors.index.json";
pub(crate) const SINGLE_ADAPTER_FILENAME: &str = "adapter_model.safetensors";
pub(crate) const IO_BUF_BYTES: usize = 256 * 1024;

/// Output tensor dtype selection for [`merge_lora`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MergeDType {
    /// Keep every base tensor's original dtype (critical for 16-bit BF16-first workflows).
    #[default]
    Preserve,
    Bf16,
    F16,
    F32,
}

impl MergeDType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Preserve => "preserve",
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::F32 => "f32",
        }
    }

    pub(crate) fn resolve(self, base: StDtype) -> StDtype {
        match self {
            Self::Preserve => base,
            Self::Bf16 => StDtype::BF16,
            Self::F16 => StDtype::F16,
            Self::F32 => StDtype::F32,
        }
    }

    fn torch_dtype_str(self) -> Option<&'static str> {
        match self {
            Self::Preserve => None,
            Self::Bf16 => Some("bfloat16"),
            Self::F16 => Some("float16"),
            Self::F32 => Some("float32"),
        }
    }
}

impl fmt::Display for MergeDType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for MergeDType {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "preserve" | "auto" => Ok(Self::Preserve),
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            "f16" | "fp16" | "float16" => Ok(Self::F16),
            "f32" | "fp32" | "float32" => Ok(Self::F32),
            other => Err(format!(
                "invalid --dtype `{other}`: expected one of preserve, bf16, f16, f32"
            )),
        }
    }
}

/// HuggingFace PEFT `target_modules` can be a list of module names or a single string/regex.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum TargetModules {
    List(Vec<String>),
    Pattern(String),
}

/// Parsed HuggingFace PEFT `adapter_config.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PeftAdapterConfig {
    #[serde(default)]
    pub peft_type: Option<String>,
    pub r: usize,
    pub lora_alpha: f64,
    #[serde(default)]
    pub use_rslora: bool,
    #[serde(default)]
    pub use_dora: bool,
    #[serde(default)]
    pub fan_in_fan_out: bool,
    #[serde(default)]
    pub bias: Option<String>,
    #[serde(default)]
    pub rank_pattern: BTreeMap<String, usize>,
    #[serde(default)]
    pub alpha_pattern: BTreeMap<String, f64>,
    #[serde(default)]
    pub target_modules: Option<TargetModules>,
    #[serde(default)]
    pub modules_to_save: Option<Vec<String>>,
}

impl PeftAdapterConfig {
    /// Validate config invariants and reject unsupported PEFT arithmetic modes fail-closed.
    pub fn validate(&self) -> Result<()> {
        if let Some(ref ty) = self.peft_type {
            ensure!(
                ty.eq_ignore_ascii_case("LORA"),
                "unsupported peft_type `{ty}`: only LORA adapters are supported"
            );
        }
        ensure!(self.r > 0, "adapter_config.json: `r` must be > 0");
        ensure!(
            self.lora_alpha.is_finite(),
            "adapter_config.json: `lora_alpha` must be finite, got {}",
            self.lora_alpha
        );
        ensure!(
            !self.use_dora,
            "use_dora=true adapters are not supported (DoRA magnitude vectors require dedicated merge)"
        );
        ensure!(
            !self.fan_in_fan_out,
            "fan_in_fan_out=true adapters are not supported"
        );
        if let Some(ref bias) = self.bias {
            ensure!(
                bias.eq_ignore_ascii_case("none"),
                "bias=`{bias}` adapters are not supported (only bias=\"none\")"
            );
        }
        if let Some(ref mods) = self.modules_to_save {
            ensure!(
                mods.is_empty(),
                "modules_to_save={mods:?} adapters are not supported"
            );
        }
        for (pat, &r) in &self.rank_pattern {
            ensure!(r > 0, "rank_pattern[{pat:?}] must be > 0");
        }
        for (pat, &alpha) in &self.alpha_pattern {
            ensure!(
                alpha.is_finite(),
                "alpha_pattern[{pat:?}] must be finite, got {alpha}"
            );
        }
        Ok(())
    }

    /// Resolve `(rank_eff, alpha_eff, effective_scale)` for `module_name` and user `scale`.
    pub fn resolve_module_scaling(
        &self,
        module_name: &str,
        user_scale: f64,
    ) -> Result<(usize, f64, f64)> {
        let rank_eff = resolve_pattern_override(&self.rank_pattern, module_name)?.unwrap_or(self.r);
        let alpha_eff =
            resolve_pattern_override(&self.alpha_pattern, module_name)?.unwrap_or(self.lora_alpha);
        ensure!(rank_eff > 0, "{module_name}: resolved rank must be > 0");
        let r_f64 = usize_to_f64(rank_eff, "rank")?;
        let denom = if self.use_rslora { r_f64.sqrt() } else { r_f64 };
        let eff_scale = user_scale * (alpha_eff / denom);
        ensure!(
            eff_scale.is_finite(),
            "{module_name}: non-finite effective scale {eff_scale}"
        );
        Ok((rank_eff, alpha_eff, eff_scale))
    }
}

/// Configuration for [`merge_lora`].
#[derive(Clone, Debug)]
pub struct LoraMergeConfig {
    pub base_dir: PathBuf,
    pub adapter_dir: PathBuf,
    pub out_dir: Option<PathBuf>,
    pub scale: f64,
    pub dtype: MergeDType,
    pub allow_unmatched: bool,
    pub dry_run: bool,
    pub verify: bool,
    pub overwrite: bool,
}

impl LoraMergeConfig {
    pub fn new(base_dir: PathBuf, adapter_dir: PathBuf, out_dir: Option<PathBuf>) -> Self {
        Self {
            base_dir,
            adapter_dir,
            out_dir,
            scale: 1.0,
            dtype: MergeDType::Preserve,
            allow_unmatched: false,
            dry_run: false,
            verify: false,
            overwrite: false,
        }
    }
}

/// Per-merged-tensor diagnostic summary recorded in `merge_receipt.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TensorMergeStat {
    pub tensor: String,
    pub adapter_module: String,
    pub shard: String,
    pub shape: Vec<usize>,
    pub base_dtype: String,
    pub output_dtype: String,
    pub rank: usize,
    pub alpha: f64,
    pub effective_scale: f64,
    pub delta_linf: f64,
    pub delta_l2: f64,
}

/// Deterministic provenance & norm receipt written to `<out_dir>/merge_receipt.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LoraMergeReceipt {
    pub schema_version: u32,
    pub tool: String,
    pub base_sha256: String,
    pub adapter_sha256: String,
    pub output_sha256: String,
    pub base_shards_sha256: BTreeMap<String, String>,
    pub output_shards_sha256: BTreeMap<String, String>,
    pub sharded: bool,
    pub scale: f64,
    pub dtype: String,
    pub use_rslora: bool,
    pub default_rank: usize,
    pub default_alpha: f64,
    pub total_tensors: usize,
    pub merged_tensors: usize,
    pub passthrough_tensors: usize,
    pub passthrough_shards: usize,
    pub unmatched_adapter_keys: Vec<String>,
    pub max_delta_linf: f64,
    pub max_delta_l2: f64,
    pub global_delta_l2: f64,
    pub verified: bool,
    pub merged_tensor_stats: Vec<TensorMergeStat>,
}

/// High-level report returned by [`merge_lora`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LoraMergeReport {
    pub dry_run: bool,
    pub out_dir: Option<PathBuf>,
    pub receipt_path: Option<PathBuf>,
    pub copied_files: Vec<String>,
    pub receipt: LoraMergeReceipt,
}

pub(crate) struct ShardTensorView<'a> {
    pub(crate) dtype: StDtype,
    pub(crate) shape: Vec<usize>,
    pub(crate) data: Cow<'a, [u8]>,
}

impl View for ShardTensorView<'_> {
    fn dtype(&self) -> StDtype {
        self.dtype
    }

    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn data(&self) -> Cow<'_, [u8]> {
        match &self.data {
            Cow::Borrowed(s) => Cow::Borrowed(s),
            Cow::Owned(v) => Cow::Borrowed(v.as_slice()),
        }
    }

    fn data_len(&self) -> usize {
        self.data.len()
    }
}

#[derive(Deserialize)]
pub(crate) struct SafetensorsIndex {
    #[serde(default)]
    pub(crate) metadata: serde_json::Map<String, serde_json::Value>,
    pub(crate) weight_map: BTreeMap<String, String>,
}

/// Merge a HuggingFace PEFT LoRA adapter into a safetensors base checkpoint.
pub fn merge_lora(cfg: &LoraMergeConfig) -> Result<LoraMergeReport> {
    ensure!(
        cfg.scale.is_finite(),
        "--scale must be finite, got {}",
        cfg.scale
    );
    ensure!(
        cfg.base_dir.is_dir(),
        "base checkpoint directory does not exist: {}",
        cfg.base_dir.display()
    );
    ensure!(
        cfg.adapter_dir.is_dir(),
        "adapter directory does not exist: {}",
        cfg.adapter_dir.display()
    );

    if !cfg.dry_run {
        let out_dir = cfg
            .out_dir
            .as_ref()
            .context("--out is required unless --dry-run is set")?;
        validate_output_dir(&cfg.base_dir, &cfg.adapter_dir, out_dir, cfg.overwrite)?;
    }

    let base = inspect_base_checkpoint(&cfg.base_dir)?;
    let adapter = load_peft_adapter(&cfg.adapter_dir, cfg.scale)?;

    let (matched_by_base_tensor, unmatched_keys) = match_adapter_keys(&adapter.pairs, &base)?;
    if !unmatched_keys.is_empty() {
        if cfg.allow_unmatched {
            warn!(
                count = unmatched_keys.len(),
                keys = ?unmatched_keys,
                "ignoring unmatched adapter keys because --allow-unmatched was set"
            );
        } else {
            bail!(
                "{} adapter module(s) did not match any base checkpoint tensor: {:?} \
                 (pass --allow-unmatched to ignore)",
                unmatched_keys.len(),
                unmatched_keys
            );
        }
    }

    let mut matched_per_shard: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for base_tensor in matched_by_base_tensor.keys() {
        let shard = &base.weight_map[base_tensor];
        matched_per_shard
            .entry(shard.clone())
            .or_default()
            .push(base_tensor.clone());
    }

    if cfg.dry_run {
        return run_dry_run(
            cfg,
            &base,
            &adapter,
            &matched_by_base_tensor,
            unmatched_keys,
        );
    }

    let out_dir = cfg.out_dir.as_ref().expect("validated above");
    fs::create_dir_all(out_dir)
        .with_context(|| format!("failed to create output directory {}", out_dir.display()))?;

    let mut base_shards_sha256: BTreeMap<String, String> = BTreeMap::new();
    let mut output_shards_sha256: BTreeMap<String, String> = BTreeMap::new();
    let mut out_weight_map: BTreeMap<String, String> = BTreeMap::new();
    let mut merged_stats: Vec<TensorMergeStat> = Vec::new();
    let mut total_tensors = 0usize;
    let mut passthrough_tensors = 0usize;
    let mut passthrough_shards = 0usize;
    let mut total_output_data_bytes = 0u64;
    let mut global_delta_l2_sq = 0.0f64;
    let mut max_delta_linf = 0.0f64;
    let mut max_delta_l2 = 0.0f64;

    for shard_name in &base.shards {
        let src_path = cfg.base_dir.join(shard_name);
        let dst_path = out_dir.join(shard_name);
        let shard_matched = matched_per_shard.get(shard_name);
        let has_matched = shard_matched.is_some_and(|v| !v.is_empty());

        let can_direct_copy = !has_matched
            && (cfg.dtype == MergeDType::Preserve
                || shard_all_floats_match_dtype(&src_path, cfg.dtype)?);

        if can_direct_copy {
            let (base_sha, shard_tensor_names, shard_data_bytes) =
                passthrough_copy_shard(&src_path, &dst_path)?;
            base_shards_sha256.insert(shard_name.clone(), base_sha.clone());
            output_shards_sha256.insert(shard_name.clone(), base_sha);
            total_tensors += shard_tensor_names.len();
            passthrough_tensors += shard_tensor_names.len();
            passthrough_shards += 1;
            total_output_data_bytes += shard_data_bytes;
            for name in shard_tensor_names {
                out_weight_map.insert(name, shard_name.clone());
            }
            info!(shard = %shard_name, "passthrough copied untouched shard");
            continue;
        }

        let shard_file = File::open(&src_path)
            .with_context(|| format!("failed to open base shard {}", src_path.display()))?;
        let mmap = unsafe { Mmap::map(&shard_file) }
            .with_context(|| format!("failed to mmap base shard {}", src_path.display()))?;
        let base_sha = sha256_bytes(&mmap);
        base_shards_sha256.insert(shard_name.clone(), base_sha);

        let (_, meta) = SafeTensors::read_metadata(&mmap)
            .with_context(|| format!("invalid safetensors header in {}", src_path.display()))?;
        let shard_metadata = meta.metadata().clone();
        let st = SafeTensors::deserialize(&mmap)
            .with_context(|| format!("failed to deserialize {}", src_path.display()))?;

        let mut tensor_names: Vec<String> = st.names().into_iter().map(str::to_string).collect();
        tensor_names.sort();

        let mut out_views: BTreeMap<String, ShardTensorView<'_>> = BTreeMap::new();
        for name in &tensor_names {
            let tv = st
                .tensor(name)
                .with_context(|| format!("missing tensor `{name}` in `{shard_name}`"))?;
            total_tensors += 1;
            out_weight_map.insert(name.clone(), shard_name.clone());

            if let Some(pair) = matched_by_base_tensor.get(name) {
                let (view, stat, delta_l2_sq) =
                    merge_single_tensor(name, shard_name, &tv, pair, &adapter, cfg)?;
                total_output_data_bytes += view.data_len() as u64;
                max_delta_linf = max_delta_linf.max(stat.delta_linf);
                max_delta_l2 = max_delta_l2.max(stat.delta_l2);
                global_delta_l2_sq += delta_l2_sq;
                merged_stats.push(stat);
                out_views.insert(name.clone(), view);
            } else {
                let view = passthrough_or_cast_tensor(name, &tv, cfg.dtype)?;
                total_output_data_bytes += view.data_len() as u64;
                passthrough_tensors += 1;
                out_views.insert(name.clone(), view);
            }
        }

        write_shard_atomic(&dst_path, out_views, shard_metadata)?;
        let out_sha = sha256_file(&dst_path)?;
        output_shards_sha256.insert(shard_name.clone(), out_sha);
        info!(
            shard = %shard_name,
            merged = shard_matched.map_or(0, Vec::len),
            total = tensor_names.len(),
            "wrote merged shard"
        );
    }

    if base.sharded {
        write_updated_index(
            out_dir,
            &base.index_metadata,
            &out_weight_map,
            total_output_data_bytes,
        )?;
    }

    let copied_files = copy_non_weight_files(&cfg.base_dir, out_dir, cfg.dtype)?;
    merged_stats.sort_by(|a, b| a.tensor.cmp(&b.tensor));

    let base_sha256 = compute_checkpoint_digest(&cfg.base_dir, &base_shards_sha256, "base")?;
    let output_sha256 = compute_output_digest(out_dir, &output_shards_sha256, base.sharded)?;

    let mut receipt = LoraMergeReceipt {
        schema_version: RECEIPT_SCHEMA_VERSION,
        tool: "hanzo-engine merge-lora".to_string(),
        base_sha256,
        adapter_sha256: adapter.adapter_sha256.clone(),
        output_sha256,
        base_shards_sha256,
        output_shards_sha256,
        sharded: base.sharded,
        scale: cfg.scale,
        dtype: cfg.dtype.as_str().to_string(),
        use_rslora: adapter.config.use_rslora,
        default_rank: adapter.config.r,
        default_alpha: adapter.config.lora_alpha,
        total_tensors,
        merged_tensors: merged_stats.len(),
        passthrough_tensors,
        passthrough_shards,
        unmatched_adapter_keys: unmatched_keys,
        max_delta_linf,
        max_delta_l2,
        global_delta_l2: global_delta_l2_sq.sqrt(),
        verified: false,
        merged_tensor_stats: merged_stats,
    };

    if cfg.verify {
        verify_merged_output(
            cfg,
            out_dir,
            &base,
            &adapter,
            &matched_by_base_tensor,
            &receipt,
        )?;
        receipt.verified = true;
    }

    let receipt_path = out_dir.join(RECEIPT_FILENAME);
    let receipt_bytes = serde_json::to_vec_pretty(&receipt)?;
    fs::write(&receipt_path, receipt_bytes)
        .with_context(|| format!("failed to write {}", receipt_path.display()))?;

    Ok(LoraMergeReport {
        dry_run: false,
        out_dir: Some(out_dir.to_path_buf()),
        receipt_path: Some(receipt_path),
        copied_files,
        receipt,
    })
}

fn run_dry_run(
    cfg: &LoraMergeConfig,
    base: &BaseCheckpoint,
    adapter: &LoadedAdapter,
    matched_by_base_tensor: &BTreeMap<String, AdapterPair>,
    unmatched_keys: Vec<String>,
) -> Result<LoraMergeReport> {
    let mut base_shards_sha256: BTreeMap<String, String> = BTreeMap::new();
    let mut merged_stats: Vec<TensorMergeStat> = Vec::new();
    let mut total_tensors = 0usize;
    let mut passthrough_tensors = 0usize;
    let mut passthrough_shards = 0usize;

    for shard_name in &base.shards {
        let src_path = cfg.base_dir.join(shard_name);
        let file = File::open(&src_path)
            .with_context(|| format!("failed to open base shard {}", src_path.display()))?;
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("failed to mmap base shard {}", src_path.display()))?;
        base_shards_sha256.insert(shard_name.clone(), sha256_bytes(&mmap));

        let (_, meta) = SafeTensors::read_metadata(&mmap)
            .with_context(|| format!("invalid safetensors header in {}", src_path.display()))?;
        let mut shard_has_match = false;
        let mut names: Vec<String> = meta.tensors().keys().cloned().collect();
        names.sort();

        for name in names {
            total_tensors += 1;
            let info = &meta.tensors()[&name];
            if let Some(pair) = matched_by_base_tensor.get(&name) {
                shard_has_match = true;
                validate_base_and_adapter_shapes(&name, info.dtype, &info.shape, pair)?;
                let out_dtype = cfg.dtype.resolve(info.dtype);
                merged_stats.push(TensorMergeStat {
                    tensor: name,
                    adapter_module: pair.module.clone(),
                    shard: shard_name.clone(),
                    shape: info.shape.clone(),
                    base_dtype: format!("{:?}", info.dtype),
                    output_dtype: format!("{out_dtype:?}"),
                    rank: pair.rank,
                    alpha: pair.alpha,
                    effective_scale: pair.effective_scale,
                    delta_linf: 0.0,
                    delta_l2: 0.0,
                });
            } else {
                passthrough_tensors += 1;
            }
        }
        if !shard_has_match && cfg.dtype == MergeDType::Preserve {
            passthrough_shards += 1;
        }
    }

    let base_sha256 = compute_checkpoint_digest(&cfg.base_dir, &base_shards_sha256, "base")?;
    let receipt = LoraMergeReceipt {
        schema_version: RECEIPT_SCHEMA_VERSION,
        tool: "hanzo-engine merge-lora".to_string(),
        base_sha256,
        adapter_sha256: adapter.adapter_sha256.clone(),
        output_sha256: String::new(),
        base_shards_sha256,
        output_shards_sha256: BTreeMap::new(),
        sharded: base.sharded,
        scale: cfg.scale,
        dtype: cfg.dtype.as_str().to_string(),
        use_rslora: adapter.config.use_rslora,
        default_rank: adapter.config.r,
        default_alpha: adapter.config.lora_alpha,
        total_tensors,
        merged_tensors: merged_stats.len(),
        passthrough_tensors,
        passthrough_shards,
        unmatched_adapter_keys: unmatched_keys,
        max_delta_linf: 0.0,
        max_delta_l2: 0.0,
        global_delta_l2: 0.0,
        verified: false,
        merged_tensor_stats: merged_stats,
    };

    Ok(LoraMergeReport {
        dry_run: true,
        out_dir: cfg.out_dir.clone(),
        receipt_path: None,
        copied_files: Vec::new(),
        receipt,
    })
}

fn validate_output_dir(
    base_dir: &Path,
    adapter_dir: &Path,
    out_dir: &Path,
    overwrite: bool,
) -> Result<()> {
    let base_canon = fs::canonicalize(base_dir)?;
    let adapter_canon = fs::canonicalize(adapter_dir)?;
    if out_dir.exists() {
        let out_canon = fs::canonicalize(out_dir)?;
        ensure!(
            out_canon != base_canon,
            "output directory {} must not be the same as --base",
            out_dir.display()
        );
        ensure!(
            out_canon != adapter_canon,
            "output directory {} must not be the same as --adapter",
            out_dir.display()
        );
        if !overwrite {
            let has_entries = fs::read_dir(out_dir)?.next().is_some();
            ensure!(
                !has_entries,
                "output directory {} already exists and is not empty (pass --overwrite to replace)",
                out_dir.display()
            );
        }
    }
    Ok(())
}

struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn persist(mut self, dst: &Path) -> Result<()> {
        fs::rename(&self.path, dst).with_context(|| {
            format!(
                "failed to persist {} -> {}",
                self.path.display(),
                dst.display()
            )
        })?;
        self.armed = false;
        Ok(())
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn temp_sibling_path(dst: &Path) -> PathBuf {
    let parent = dst.parent().unwrap_or_else(|| Path::new("."));
    let file_name = dst
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("shard.safetensors");
    parent.join(format!(
        ".{file_name}.{}.{}.tmp",
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    ))
}

fn passthrough_copy_shard(src: &Path, dst: &Path) -> Result<(String, Vec<String>, u64)> {
    let mut src_file =
        File::open(src).with_context(|| format!("failed to open {}", src.display()))?;
    let tmp_path = temp_sibling_path(dst);
    let guard = TempFileGuard::new(tmp_path.clone());
    let mut tmp = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_path)
        .with_context(|| format!("failed to create temp shard {}", tmp_path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; IO_BUF_BYTES];
    loop {
        let n = src_file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        tmp.write_all(&buf[..n])?;
    }
    tmp.sync_all()?;
    drop(tmp);
    guard.persist(dst)?;
    let sha = hex::encode(hasher.finalize());

    let copied = File::open(dst)?;
    let mmap = unsafe { Mmap::map(&copied) }?;
    let (_, meta) = SafeTensors::read_metadata(&mmap)?;
    let mut names: Vec<String> = meta.tensors().keys().cloned().collect();
    names.sort();
    let total_bytes: u64 = meta
        .tensors()
        .values()
        .map(|info| (info.data_offsets.1 - info.data_offsets.0) as u64)
        .sum();
    Ok((sha, names, total_bytes))
}

fn write_shard_atomic(
    dst: &Path,
    views: BTreeMap<String, ShardTensorView<'_>>,
    metadata: Option<HashMap<String, String>>,
) -> Result<()> {
    let tmp_path = temp_sibling_path(dst);
    let guard = TempFileGuard::new(tmp_path.clone());
    safetensors::serialize_to_file(views, metadata, &tmp_path)
        .with_context(|| format!("failed to write safetensors shard {}", dst.display()))?;
    guard.persist(dst)?;
    Ok(())
}

fn write_updated_index(
    out_dir: &Path,
    base_meta: &serde_json::Map<String, serde_json::Value>,
    weight_map: &BTreeMap<String, String>,
    total_size: u64,
) -> Result<()> {
    let mut meta = base_meta.clone();
    meta.insert(
        "total_size".to_string(),
        serde_json::Value::from(total_size),
    );
    let index = serde_json::json!({
        "metadata": meta,
        "weight_map": weight_map,
    });
    let index_path = out_dir.join(MODEL_INDEX_FILENAME);
    fs::write(&index_path, serde_json::to_vec_pretty(&index)?)
        .with_context(|| format!("failed to write {}", index_path.display()))?;
    Ok(())
}

fn copy_non_weight_files(
    base_dir: &Path,
    out_dir: &Path,
    dtype: MergeDType,
) -> Result<Vec<String>> {
    let mut entries: Vec<PathBuf> = fs::read_dir(base_dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    entries.sort();

    let mut copied = Vec::new();
    for path in entries {
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if name.starts_with('.')
            || name.ends_with(".safetensors")
            || name == MODEL_INDEX_FILENAME
            || name == RECEIPT_FILENAME
        {
            continue;
        }
        let dst = out_dir.join(name);
        if name == "config.json" {
            if let Some(torch_dtype) = dtype.torch_dtype_str() {
                let raw = fs::read(&path)?;
                let mut cfg_val: serde_json::Value = serde_json::from_slice(&raw)
                    .with_context(|| format!("failed to parse {}", path.display()))?;
                if let Some(obj) = cfg_val.as_object_mut() {
                    if obj.contains_key("torch_dtype") {
                        obj.insert(
                            "torch_dtype".to_string(),
                            serde_json::Value::String(torch_dtype.to_string()),
                        );
                    }
                    if let Some(text_cfg) =
                        obj.get_mut("text_config").and_then(|v| v.as_object_mut())
                    {
                        if text_cfg.contains_key("torch_dtype") {
                            text_cfg.insert(
                                "torch_dtype".to_string(),
                                serde_json::Value::String(torch_dtype.to_string()),
                            );
                        }
                    }
                }
                fs::write(&dst, serde_json::to_vec_pretty(&cfg_val)?)?;
            } else {
                fs::copy(&path, &dst)?;
            }
        } else {
            fs::copy(&path, &dst)?;
        }
        copied.push(name.to_string());
    }
    Ok(copied)
}
