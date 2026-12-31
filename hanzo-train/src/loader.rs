//! Resolve a base model (Hugging Face repo id or local directory) into the pieces
//! training needs: config, tokenizer, and frozen weight tensors.
//!
//! This deliberately reuses the same building blocks the engine loader uses under
//! the hood — `hf_hub` for fetching, `tokenizers` for the tokenizer, and
//! `hanzo_ml::safetensors` for weights — rather than reimplementing any of them.

use std::{collections::HashMap, path::PathBuf, time::Instant};

use hanzo_ml::safetensors::{Load, MmapedFile};
use hanzo_ml::{DType, Device, DeviceLocation, Tensor};
use hf_hub::api::sync::ApiBuilder;
use serde::Deserialize;
use tokenizers::Tokenizer;

use crate::config::ModelConfig;
use crate::device::release_device_cache;
use crate::model::Weights;
use crate::provenance::measure_base_files;

/// Everything needed to construct a [`crate::model::LoraModel`] and tokenize data.
pub struct BaseModel {
    pub config: ModelConfig,
    pub tokenizer: Tokenizer,
    pub weights: Weights,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    /// Measured canonical SHA-256 over the actual bytes of loaded weight shards
    /// and canonical metadata (`config.json`, `tokenizer.json`, `tokenizer_config.json`),
    /// matching `hanzo-engine`'s `/v1/learning/identity::base_model_sha256`.
    pub base_model_sha256: String,
}

#[derive(Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

#[derive(Deserialize)]
struct SpecialTokens {
    #[serde(default)]
    bos_token_id: Option<serde_json::Value>,
    #[serde(default)]
    eos_token_id: Option<serde_json::Value>,
}

/// What the tokenizer does with BOS. A config may name a BOS id that no prompt ever carries, and a
/// model trained behind it is served without it.
#[derive(Deserialize)]
struct TokenizerRules {
    add_bos_token: Option<bool>,
    bos_token: Option<serde_json::Value>,
}

impl TokenizerRules {
    fn writes_bos(&self) -> bool {
        self.add_bos_token
            .unwrap_or(self.bos_token.as_ref().is_some_and(|t| !t.is_null()))
    }
}

/// Fetch a file from a local directory or a Hugging Face repo, returning its path.
fn resolve(model: &str, file: &str) -> anyhow::Result<Option<PathBuf>> {
    let local = std::path::Path::new(model);
    if local.is_dir() {
        let p = local.join(file);
        return Ok(p.exists().then_some(p));
    }
    let token = std::env::var("HF_TOKEN").ok();
    let api = ApiBuilder::new().with_token(token).build()?;
    match api.model(model.to_string()).get(file) {
        Ok(p) => Ok(Some(p)),
        // A missing optional file (e.g. the shard index) is not an error.
        Err(_) => Ok(None),
    }
}

fn require(model: &str, file: &str) -> anyhow::Result<PathBuf> {
    resolve(model, file)?.ok_or_else(|| anyhow::anyhow!("`{file}` not found for model `{model}`"))
}

fn first_int(v: &serde_json::Value) -> Option<u32> {
    match v {
        serde_json::Value::Number(n) => n.as_u64().map(|x| x as u32),
        serde_json::Value::Array(a) => a.first().and_then(first_int),
        _ => None,
    }
}

/// Prefixes of non-decoder checkpoint tensors (vision encoders, multimodal projectors, and
/// multi-token prediction heads) that text-only LoRA fine-tuning and distillation never read.
///
/// IMPORTANT — 100% vision capability is preserved:
/// - Checkpoint shards on disk and any saved/fused checkpoints keep their full vision encoder
///   untouched; nothing is stripped, mutated, or corrupted.
/// - Text-only `hanzo-train` runs simply skip faulting these unused tensors onto Metal/GPU memory
///   during LoRA loading, saving ~0.3–1.2 GiB of VRAM/unified memory while leaving multimodal
///   inference and training completely intact.
const UNUSED_NON_TEXT_PREFIXES: &[&str] = &[
    "visual.",
    "model.visual.",
    "vision_tower.",
    "model.vision_tower.",
    "vision_model.",
    "model.vision_model.",
    "multi_modal_projector.",
    "model.multi_modal_projector.",
    "mm_projector.",
    "model.mm_projector.",
    "mtp.",
    "model.mtp.",
];

/// Returns `true` when `name` belongs to a vision tower, multimodal projector, or auxiliary MTP
/// head that text-only training never references (skipped only from GPU upload during text-only
/// loading; never removed from checkpoints on disk).
pub fn is_unused_non_text_tensor(name: &str) -> bool {
    UNUSED_NON_TEXT_PREFIXES
        .iter()
        .any(|prefix| name.starts_with(prefix))
}

/// Load a single safetensors shard via zero-copy `mmap`, skipping unused non-text tensors before
/// they ever touch GPU memory and casting each kept tensor to `dtype` immediately so no duplicate
/// full-model copy exists during model construction.
fn load_shard_filtered(
    path: &std::path::Path,
    dtype: DType,
    device: &Device,
    map: &mut HashMap<String, Tensor>,
) -> anyhow::Result<(usize, usize, u64)> {
    // SAFETY: `MmapedFile` maps an immutable checkpoint shard read-only for the duration of this
    // call; all kept tensors are copied into owned backend buffers before the mapping drops.
    let mmap = unsafe { MmapedFile::new(path)? };
    let st = mmap.deserialize()?;
    let metal = matches!(device.location(), DeviceLocation::Metal { .. });
    let mut loaded = 0usize;
    let mut skipped = 0usize;
    let mut skipped_bytes = 0u64;
    let mut casts_since_sync = 0usize;

    for (name, view) in st.tensors() {
        if is_unused_non_text_tensor(&name) {
            skipped += 1;
            skipped_bytes += view.data().len() as u64;
            continue;
        }
        let raw = view.load(device)?;
        let tensor = if raw.dtype() == dtype {
            raw
        } else {
            let cast = raw.to_dtype(dtype)?;
            drop(raw);
            casts_since_sync += 1;
            if metal && casts_since_sync >= 32 {
                release_device_cache(device)?;
                casts_since_sync = 0;
            }
            cast
        };
        map.insert(name, tensor);
        loaded += 1;
    }
    if metal && casts_since_sync > 0 {
        release_device_cache(device)?;
    }
    Ok((loaded, skipped, skipped_bytes))
}

/// Load and merge the model's safetensors shards into one frozen tensor map (cast to `dtype`),
/// returning both the frozen weights and the exact shard paths that were opened (including any
/// vision-only shards so `base_model_sha256` provenance matches the full checkpoint).
fn load_weights(
    model: &str,
    dtype: DType,
    device: &Device,
) -> anyhow::Result<(Weights, Vec<PathBuf>)> {
    let started = Instant::now();
    let mut map: HashMap<String, Tensor> = HashMap::new();
    let mut shard_paths: Vec<PathBuf> = Vec::new();
    let mut total_loaded = 0usize;
    let mut total_skipped = 0usize;
    let mut total_skipped_bytes = 0u64;

    if let Some(index_path) = resolve(model, "model.safetensors.index.json")? {
        let index: SafetensorsIndex = serde_json::from_str(&std::fs::read_to_string(index_path)?)?;
        let mut shards: Vec<String> = index.weight_map.values().cloned().collect();
        shards.sort();
        shards.dedup();
        // Identify shards that contain at least one text tensor so vision-only shards are still
        // hashed for provenance without ever being mmap-loaded into GPU RAM, while still counting
        // their skipped tensors and byte size in telemetry.
        let mut text_shards: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut shard_tensor_counts: HashMap<String, usize> = HashMap::new();
        for (tensor_name, shard_name) in &index.weight_map {
            *shard_tensor_counts.entry(shard_name.clone()).or_default() += 1;
            if !is_unused_non_text_tensor(tensor_name) {
                text_shards.insert(shard_name.clone());
            }
        }
        for shard in shards {
            let path = require(model, &shard)?;
            if text_shards.contains(&shard) {
                let (loaded, skipped, skipped_bytes) =
                    load_shard_filtered(&path, dtype, device, &mut map)?;
                total_loaded += loaded;
                total_skipped += skipped;
                total_skipped_bytes += skipped_bytes;
            } else {
                total_skipped += shard_tensor_counts.get(&shard).copied().unwrap_or(0);
                total_skipped_bytes += std::fs::metadata(&path)?.len();
            }
            shard_paths.push(path);
        }
    } else {
        let path = require(model, "model.safetensors")?;
        let (loaded, skipped, skipped_bytes) = load_shard_filtered(&path, dtype, device, &mut map)?;
        total_loaded += loaded;
        total_skipped += skipped;
        total_skipped_bytes += skipped_bytes;
        shard_paths.push(path);
    }

    if map.is_empty() {
        anyhow::bail!("no text decoder tensors loaded for model `{model}`");
    }
    tracing::info!(
        shards = shard_paths.len(),
        loaded_tensors = total_loaded,
        skipped_non_text_tensors = total_skipped,
        skipped_mib = format_args!("{:.1}", total_skipped_bytes as f64 / (1024.0 * 1024.0)),
        secs = started.elapsed().as_secs_f64(),
        "loaded text decoder base weights"
    );
    Ok((Weights::new(map, dtype, device.clone()), shard_paths))
}

/// Resolve a base model. `dtype` is the working dtype for training (F32 recommended on CPU).
pub fn load_base_model(model: &str, dtype: DType, device: &Device) -> anyhow::Result<BaseModel> {
    let config_path = require(model, "config.json")?;
    let config_text = std::fs::read_to_string(&config_path)?;
    let config = ModelConfig::from_json_str(&config_text)?;
    let root_val: serde_json::Value = serde_json::from_str(&config_text)?;
    let special_val = root_val.get("text_config").unwrap_or(&root_val);
    let special: SpecialTokens = serde_json::from_value(special_val.clone())?;
    let root_special: SpecialTokens = serde_json::from_value(root_val)?;

    let tokenizer_path = require(model, "tokenizer.json")?;
    let tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(anyhow::Error::msg)?;
    let tokenizer_config_path = resolve(model, "tokenizer_config.json")?;

    let writes_bos = match &tokenizer_config_path {
        Some(path) => {
            let rules: TokenizerRules = serde_json::from_str(&std::fs::read_to_string(path)?)?;
            rules.writes_bos()
        }
        None => true,
    };

    let (weights, mut measured_files) = load_weights(model, dtype, device)?;
    measured_files.push(config_path);
    measured_files.push(tokenizer_path);
    if let Some(tc_path) = tokenizer_config_path {
        measured_files.push(tc_path);
    }
    let base_model_sha256 = measure_base_files(&measured_files)?;

    Ok(BaseModel {
        config,
        tokenizer,
        weights,
        bos_token_id: special
            .bos_token_id
            .as_ref()
            .and_then(first_int)
            .or_else(|| root_special.bos_token_id.as_ref().and_then(first_int))
            .filter(|_| writes_bos),
        eos_token_id: special
            .eos_token_id
            .as_ref()
            .and_then(first_int)
            .or_else(|| root_special.eos_token_id.as_ref().and_then(first_int)),
        base_model_sha256,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use hanzo_ml::{DType, Device, Tensor};

    use super::{is_unused_non_text_tensor, load_weights, TokenizerRules};

    #[test]
    fn bos_is_written_only_when_the_tokenizer_says_so() {
        let writes = |s: &str| {
            serde_json::from_str::<TokenizerRules>(s)
                .unwrap()
                .writes_bos()
        };
        assert!(!writes(r#"{"add_bos_token": false, "bos_token": "<s>"}"#));
        assert!(!writes(r#"{"bos_token": null}"#));
        assert!(!writes("{}"));
        assert!(writes(r#"{"bos_token": "<s>"}"#));
        assert!(writes(r#"{"add_bos_token": true, "bos_token": "<s>"}"#));
    }

    #[test]
    fn loader_skips_vision_and_mtp_tensors_while_retaining_text_decoder_and_provenance() {
        assert!(is_unused_non_text_tensor("visual.blocks.0.attn.qkv.weight"));
        assert!(is_unused_non_text_tensor(
            "model.visual.patch_embed.proj.weight"
        ));
        assert!(is_unused_non_text_tensor(
            "vision_tower.encoder.layers.0.weight"
        ));
        assert!(is_unused_non_text_tensor(
            "model.vision_tower.weight"
        ));
        assert!(is_unused_non_text_tensor(
            "multi_modal_projector.linear_1.weight"
        ));
        assert!(is_unused_non_text_tensor("mtp.layers.0.self_attn.q_proj.weight"));
        assert!(!is_unused_non_text_tensor(
            "model.language_model.embed_tokens.weight"
        ));
        assert!(!is_unused_non_text_tensor(
            "model.layers.0.self_attn.q_proj.weight"
        ));
        assert!(!is_unused_non_text_tensor("lm_head.weight"));

        let dir = tempfile::tempdir().unwrap();
        let shard1 = dir.path().join("model-00001-of-00002.safetensors");
        let shard2 = dir.path().join("model-00002-of-00002.safetensors");

        // Shard 1 mixes text decoder weights and vision/MTP weights.
        let mut s1: HashMap<String, Tensor> = HashMap::new();
        s1.insert(
            "model.language_model.embed_tokens.weight".into(),
            Tensor::ones((4, 8), DType::F32, &Device::Cpu).unwrap(),
        );
        s1.insert(
            "model.visual.blocks.0.mlp.fc1.weight".into(),
            Tensor::ones((16, 16), DType::F32, &Device::Cpu).unwrap(),
        );
        s1.insert(
            "mtp.fc.weight".into(),
            Tensor::ones((8, 8), DType::F32, &Device::Cpu).unwrap(),
        );
        hanzo_ml::safetensors::save(&s1, &shard1).unwrap();

        // Shard 2 holds ONLY vision tower tensors (still kept in shard_paths for provenance!).
        let mut s2: HashMap<String, Tensor> = HashMap::new();
        s2.insert(
            "vision_tower.encoder.weight".into(),
            Tensor::ones((16, 16), DType::F32, &Device::Cpu).unwrap(),
        );
        hanzo_ml::safetensors::save(&s2, &shard2).unwrap();

        let index = serde_json::json!({
            "weight_map": {
                "model.language_model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                "model.visual.blocks.0.mlp.fc1.weight": "model-00001-of-00002.safetensors",
                "mtp.fc.weight": "model-00001-of-00002.safetensors",
                "vision_tower.encoder.weight": "model-00002-of-00002.safetensors"
            }
        });
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            serde_json::to_vec(&index).unwrap(),
        )
        .unwrap();

        let (weights, shard_paths) =
            load_weights(dir.path().to_str().unwrap(), DType::F32, &Device::Cpu).unwrap();
        assert!(weights.contains("model.language_model.embed_tokens.weight"));
        assert!(!weights.contains("model.visual.blocks.0.mlp.fc1.weight"));
        assert!(!weights.contains("mtp.fc.weight"));
        assert!(!weights.contains("vision_tower.encoder.weight"));
        // Both shards are still reported for canonical base_model_sha256 measurement.
        assert_eq!(shard_paths.len(), 2);
    }
}
