//! Vision-preserving quantization policy, multimodal `config.json` preservation, and
//! post-quantization visual tensor integrity verification.
//!
//! Canonical 16-bit BF16 multimodal checkpoints (such as `qwen4_moe_vision` / Zen 7 `35B-A3B`
//! and `qwen3_5` / Zen 6 Nano) store vision tower weights alongside language weights. Every
//! quantization backend (MLX AFQ `2-bit`/`4-bit`/`8-bit`, ModelOpt NVFP4, GGUF) MUST consult
//! [`VisionTensorPolicy`] so vision tensors are never silently skipped or dropped, sensitive
//! vision layers remain in full BF16/F16 precision, `vision_config` is never overwritten with
//! `null`, and post-quantization integrity verification fails loudly if any visual tensor goes
//! missing.

#![deny(warnings)]

use std::collections::BTreeSet;
use std::fs::File;
use std::path::Path;
use std::str::FromStr;

use safetensors::tensor::Dtype;
use serde::{Deserialize, Serialize};

/// Canonical vision tower and multimodal projector tensor name prefixes.
pub const VISION_TENSOR_PREFIXES: &[&str] = &[
    "model.visual.",
    "visual.",
    "model.vision_tower.",
    "vision_tower.",
    "model.vision_model.",
    "vision_model.",
    "model.multi_modal_projector.",
    "multi_modal_projector.",
    "model.mm_projector.",
    "mm_projector.",
];

/// Exact module root names (without trailing `.`) recognized as vision modules.
const VISION_MODULE_ROOTS: &[&str] = &[
    "model.visual",
    "visual",
    "model.vision_tower",
    "vision_tower",
    "model.vision_model",
    "vision_model",
    "model.multi_modal_projector",
    "multi_modal_projector",
    "model.mm_projector",
    "mm_projector",
];

/// Top-level `config.json` keys that MUST be preserved verbatim from the source checkpoint.
pub const PRESERVED_MULTIMODAL_CONFIG_KEYS: &[&str] = &[
    "vision_config",
    "image_token_id",
    "video_token_id",
    "vision_start_token_id",
    "vision_end_token_id",
    "tie_word_embeddings",
];

/// Companion quantization suffixes emitted alongside a quantized `.weight` tensor.
const QUANT_COMPANION_SUFFIXES: &[&str] = &[
    ".scales",
    ".biases",
    ".weight_scale",
    ".weight_scale_2",
    ".input_scale",
    ".signs",
    ".qzeros",
];

/// Policy controlling how vision tower / multimodal projector tensors are handled during
/// quantization. Notice there is intentionally NO `Drop` or `Skip` variant: vision tensors
/// are NEVER silently omitted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum VisionTensorPolicy {
    /// Default (safest): preserve EVERY vision tower and projector tensor verbatim in full
    /// source BF16/F16/F32 precision.
    #[default]
    KeepUnquantized,
    /// Keep all sensitive vision tensors (`patch_embed`, `pos_embed`, `norm`, `merger`/
    /// `projector`, `bias`, embeddings) in full BF16/F16/F32 precision; allow quantizing ONLY
    /// ViT transformer block `attn` / `mlp` linear `.weight` matrices.
    QuantizeVitBlocksOnly,
}

impl VisionTensorPolicy {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::KeepUnquantized => "keep-unquantized",
            Self::QuantizeVitBlocksOnly => "quantize-vit-blocks-only",
        }
    }

    /// Decide how a quantizer MUST handle `tensor_name`.
    pub fn decide(self, tensor_name: &str) -> VisionTensorAction {
        if !is_vision_tensor(tensor_name) {
            return VisionTensorAction::NotVision;
        }
        match self {
            Self::KeepUnquantized => VisionTensorAction::KeepUnquantized,
            Self::QuantizeVitBlocksOnly => {
                if is_vit_block_linear_weight(tensor_name) {
                    VisionTensorAction::QuantizeVitBlockLinear
                } else {
                    VisionTensorAction::KeepUnquantized
                }
            }
        }
    }
}

impl std::fmt::Display for VisionTensorPolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for VisionTensorPolicy {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "keep-unquantized" | "keep_unquantized" | "bf16" | "f16" | "full" => {
                Ok(Self::KeepUnquantized)
            }
            "quantize-vit-blocks-only" | "quantize_vit_blocks_only" | "vit-blocks" => {
                Ok(Self::QuantizeVitBlocksOnly)
            }
            other => Err(format!(
                "unknown vision tensor policy `{other}` (expected `keep-unquantized` or `quantize-vit-blocks-only`)"
            )),
        }
    }
}

/// Per-tensor decision produced by [`VisionTensorPolicy::decide`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionTensorAction {
    /// Not a vision tower / multimodal projector tensor; delegate to the language quantizer.
    NotVision,
    /// Preserve verbatim in full unquantized BF16/F16/F32 precision.
    KeepUnquantized,
    /// Eligible ViT transformer block linear weight (`blocks.*.attn` / `mlp`) when
    /// [`VisionTensorPolicy::QuantizeVitBlocksOnly`] is explicitly selected.
    QuantizeVitBlockLinear,
}

/// Errors raised when multimodal config preservation or post-quantization visual tensor
/// integrity checks fail.
#[derive(Debug, thiserror::Error)]
pub enum VisionIntegrityError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("safetensors: {0}")]
    Safetensors(#[from] safetensors::SafeTensorError),
    #[error("emitted config.json is not a JSON object")]
    ConfigNotObject,
    #[error("vision_config was dropped or overwritten with null in emitted config.json")]
    MissingOrNullVisionConfig,
    #[error("multimodal config key `{key}` was altered or dropped (expected {expected}, got {actual})")]
    ConfigKeyMismatch {
        key: String,
        expected: String,
        actual: String,
    },
    #[error("vision_config is present in config.json but output checkpoint contains 0 visual tensors (blind model rejected)")]
    VisionConfigWithoutVisualTensors,
    #[error(
        "visual tensor integrity failed: expected {expected} visual tensors from source, found {actual} in output (missing: {missing_sample:?})"
    )]
    DroppedVisualTensors {
        expected: usize,
        actual: usize,
        missing_sample: Vec<String>,
    },
    #[error(
        "vision tensor `{tensor}` violated policy `{policy}`: expected unquantized BF16/F16/F32, found `{found}`"
    )]
    UnauthorizedVisionQuantization {
        tensor: String,
        policy: VisionTensorPolicy,
        found: String,
    },
}

/// Summary returned by [`verify_vision_integrity`] and [`verify_checkpoint_vision_integrity`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionIntegrityReport {
    pub input_visual_tensors: usize,
    pub output_visual_tensors: usize,
    pub unquantized_visual_tensors: usize,
    pub quantized_vit_linear_tensors: usize,
    pub has_vision_config: bool,
    pub policy: VisionTensorPolicy,
}

/// Returns `true` if `name` belongs to a vision tower or multimodal projector.
pub fn is_vision_tensor(name: &str) -> bool {
    VISION_TENSOR_PREFIXES.iter().any(|p| name.starts_with(p))
        || VISION_MODULE_ROOTS.contains(&name)
}

/// Returns `true` if `name` is an auxiliary quantization companion tensor (`.scales`, `.biases`,
/// `.weight_scale`, etc.).
pub fn is_quant_companion_tensor(name: &str) -> bool {
    QUANT_COMPANION_SUFFIXES.iter().any(|s| name.ends_with(s))
}

/// Returns `true` if `name` is a sensitive vision tensor that MUST stay in full BF16/F16/F32
/// precision even under [`VisionTensorPolicy::QuantizeVitBlocksOnly`]:
/// `patch_embed`, `pos_embed`, `norm`, `merger`/`projector`, `bias`, and embedding tokens.
pub fn is_sensitive_vision_tensor(name: &str) -> bool {
    if !is_vision_tensor(name) {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".bias") || lower.contains(".bias.") {
        return true;
    }
    // Check dot-delimited segments and well-known sensitive substrings.
    lower.contains("patch_embed")
        || lower.contains("pos_embed")
        || lower.contains("position_embedding")
        || lower.contains("class_embedding")
        || lower.contains("cls_token")
        || lower.contains("merger")
        || lower.contains("projector")
        || lower.contains("deepstack")
        || lower.contains("norm")
        || lower.contains(".embeddings.")
}

/// Returns `true` if `name` is a ViT transformer block attention or MLP linear `.weight` matrix
/// eligible for optional quantization under [`VisionTensorPolicy::QuantizeVitBlocksOnly`].
pub fn is_vit_block_linear_weight(name: &str) -> bool {
    if !is_vision_tensor(name) || is_sensitive_vision_tensor(name) || !name.ends_with(".weight") {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    let in_block = has_indexed_segment(&lower, "blocks")
        || has_indexed_segment(&lower, "layers")
        || has_indexed_segment(&lower, "resblocks");
    if !in_block {
        return false;
    }
    lower.contains(".attn.")
        || lower.contains(".self_attn.")
        || lower.contains(".mlp.")
        || lower.contains(".feed_forward.")
}

/// Returns `true` if `s` contains `.{segment}.{digits}.` (or starts with `{segment}.{digits}.`).
fn has_indexed_segment(s: &str, segment: &str) -> bool {
    let parts: Vec<&str> = s.split('.').collect();
    parts.windows(2).any(|w| {
        w[0] == segment && !w[1].is_empty() && w[1].bytes().all(|b| b.is_ascii_digit())
    })
}

/// Returns `true` if `cfg` has a non-null JSON object under `"vision_config"`.
pub fn config_has_vision(cfg: &serde_json::Value) -> bool {
    cfg.get("vision_config").is_some_and(|v| v.is_object())
}

/// Preserve `vision_config`, `image_token_id`, `video_token_id`, `vision_start_token_id`,
/// `vision_end_token_id`, and `tie_word_embeddings` verbatim from `source` into `emitted`.
///
/// Guarantees that `vision_config` is NEVER silently dropped or overwritten with `null`, and
/// that `language_model_only` is never flipped to `true` when the source has a non-null
/// `vision_config`.
pub fn preserve_multimodal_config(
    source: &serde_json::Value,
    emitted: &mut serde_json::Value,
) -> Result<(), VisionIntegrityError> {
    let Some(out_obj) = emitted.as_object_mut() else {
        return Err(VisionIntegrityError::ConfigNotObject);
    };
    let Some(src_obj) = source.as_object() else {
        return Ok(());
    };

    for &key in PRESERVED_MULTIMODAL_CONFIG_KEYS {
        if let Some(val) = src_obj.get(key) {
            if key == "vision_config" && val.is_null() {
                continue;
            }
            out_obj.insert(key.to_string(), val.clone());
        }
    }

    if config_has_vision(source) {
        if !out_obj
            .get("vision_config")
            .is_some_and(|v| v.is_object())
        {
            return Err(VisionIntegrityError::MissingOrNullVisionConfig);
        }
        if let Some(lmo) = src_obj.get("language_model_only") {
            out_obj.insert("language_model_only".to_string(), lmo.clone());
        } else if out_obj
            .get("language_model_only")
            .and_then(|v| v.as_bool())
            == Some(true)
        {
            out_obj.insert("language_model_only".to_string(), serde_json::Value::Bool(false));
        }
    } else if out_obj.get("vision_config").is_some_and(|v| v.is_null()) {
        out_obj.remove("vision_config");
    }

    Ok(())
}

/// Strip a quantization companion suffix (`.scales`, `.biases`, `.weight_scale`, etc.) to find
/// the logical `.weight` tensor it belongs to.
fn companion_owner_weight(name: &str) -> Option<String> {
    for &suf in QUANT_COMPANION_SUFFIXES {
        if let Some(prefix) = name.strip_suffix(suf) {
            return Some(format!("{prefix}.weight"));
        }
    }
    None
}

/// Verify post-quantization visual tensor and `config.json` integrity against source metadata
/// and tensor lists (usable in-memory by any exporter or unit test).
pub fn verify_vision_integrity(
    source_config: Option<&serde_json::Value>,
    output_config: &serde_json::Value,
    input_tensor_names: Option<&[String]>,
    output_tensor_names: &[String],
    policy: VisionTensorPolicy,
) -> Result<VisionIntegrityReport, VisionIntegrityError> {
    let source_has_vision_cfg = source_config.is_some_and(config_has_vision);
    let output_has_vision_cfg = config_has_vision(output_config);

    // Partition output vision tensors into primary tensors vs quantization companions.
    let mut out_visual_primary: BTreeSet<&str> = BTreeSet::new();
    let mut out_visual_quantized_owners: BTreeSet<String> = BTreeSet::new();
    for name in output_tensor_names {
        if !is_vision_tensor(name) {
            continue;
        }
        if let Some(owner) = companion_owner_weight(name) {
            out_visual_quantized_owners.insert(owner);
        } else {
            out_visual_primary.insert(name.as_str());
        }
    }

    // Check unauthorized quantization via companion tensors.
    for owner in &out_visual_quantized_owners {
        match policy.decide(owner) {
            VisionTensorAction::QuantizeVitBlockLinear => {}
            VisionTensorAction::KeepUnquantized | VisionTensorAction::NotVision => {
                return Err(VisionIntegrityError::UnauthorizedVisionQuantization {
                    tensor: owner.clone(),
                    policy,
                    found: "quantized companion (.scales/.biases/.weight_scale)".to_string(),
                });
            }
        }
    }

    let input_visual_count = if let Some(in_names) = input_tensor_names {
        let in_visual: BTreeSet<&str> = in_names
            .iter()
            .map(String::as_str)
            .filter(|n| is_vision_tensor(n) && !is_quant_companion_tensor(n))
            .collect();

        if !in_visual.is_empty() {
            let missing: Vec<String> = in_visual
                .difference(&out_visual_primary)
                .map(|s| (*s).to_string())
                .collect();
            if !missing.is_empty() || out_visual_primary.len() != in_visual.len() {
                let sample = missing.into_iter().take(8).collect();
                return Err(VisionIntegrityError::DroppedVisualTensors {
                    expected: in_visual.len(),
                    actual: out_visual_primary.len(),
                    missing_sample: sample,
                });
            }
        }
        in_visual.len()
    } else {
        out_visual_primary.len()
    };

    // Config integrity checks.
    if let Some(src_cfg) = source_config {
        if source_has_vision_cfg || input_visual_count > 0 {
            if !output_has_vision_cfg {
                return Err(VisionIntegrityError::MissingOrNullVisionConfig);
            }
            for &key in PRESERVED_MULTIMODAL_CONFIG_KEYS {
                if let Some(expected) = src_cfg.get(key) {
                    if key == "vision_config" && expected.is_null() {
                        continue;
                    }
                    let actual = output_config.get(key);
                    if actual != Some(expected) {
                        return Err(VisionIntegrityError::ConfigKeyMismatch {
                            key: key.to_string(),
                            expected: expected.to_string(),
                            actual: actual
                                .map(ToString::to_string)
                                .unwrap_or_else(|| "<missing>".to_string()),
                        });
                    }
                }
            }
        }
    }

    // Hard fail-closed guard: non-null vision_config with 0 visual tensors is a blind model.
    if output_has_vision_cfg && out_visual_primary.is_empty() {
        return Err(VisionIntegrityError::VisionConfigWithoutVisualTensors);
    }

    let quantized_vit_linear_tensors = out_visual_quantized_owners.len();
    let unquantized_visual_tensors = out_visual_primary
        .len()
        .saturating_sub(quantized_vit_linear_tensors);

    Ok(VisionIntegrityReport {
        input_visual_tensors: input_visual_count,
        output_visual_tensors: out_visual_primary.len(),
        unquantized_visual_tensors,
        quantized_vit_linear_tensors,
        has_vision_config: output_has_vision_cfg,
        policy,
    })
}

/// Returns `true` if a safetensors dtype is full unquantized floating-point (`BF16`, `F16`, `F32`).
pub fn is_unquantized_float_dtype(dtype: Dtype) -> bool {
    matches!(dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32)
}

/// Read `(tensor_name, Dtype)` pairs from every `*.safetensors` shard header in `dir`
/// without reading tensor payload bytes.
pub fn scan_safetensors_dtypes(dir: &Path) -> Result<Vec<(String, Dtype)>, VisionIntegrityError> {
    let mut files: Vec<_> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension().is_some_and(|x| x == "safetensors")
                && p.file_name().and_then(|n| n.to_str()) != Some("zen7_loop_weights.safetensors")
        })
        .collect();
    files.sort();

    let mut out = Vec::new();
    for path in files {
        let file = File::open(&path)?;
        let map = unsafe { memmap2::Mmap::map(&file)? };
        let st = safetensors::SafeTensors::deserialize(&map)?;
        for name in st.names() {
            let t = st.tensor(name)?;
            out.push((name.to_string(), t.dtype()));
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

/// Full on-disk post-quantization verifier for a safetensors checkpoint directory.
///
/// Checks both `config.json` preservation and every `*.safetensors` shard header:
/// - `output_visual_tensors == input_visual_tensors` when `source_dir` is given
/// - non-null `vision_config` implies `> 0` visual tensors (rejects blind checkpoints)
/// - every visual tensor that must stay unquantized under `policy` has dtype `BF16`, `F16`, or `F32`.
pub fn verify_checkpoint_vision_integrity(
    output_dir: &Path,
    source_dir: Option<&Path>,
    policy: VisionTensorPolicy,
) -> Result<VisionIntegrityReport, VisionIntegrityError> {
    let output_cfg: serde_json::Value =
        serde_json::from_slice(&std::fs::read(output_dir.join("config.json"))?)?;
    let source_cfg = match source_dir {
        Some(dir) => Some(serde_json::from_slice::<serde_json::Value>(&std::fs::read(
            dir.join("config.json"),
        )?)?),
        None => None,
    };

    let out_dtypes = scan_safetensors_dtypes(output_dir)?;
    let out_names: Vec<String> = out_dtypes.iter().map(|(n, _)| n.clone()).collect();
    let in_names = match source_dir {
        Some(dir) => Some(
            scan_safetensors_dtypes(dir)?
                .into_iter()
                .map(|(n, _)| n)
                .collect::<Vec<_>>(),
        ),
        None => None,
    };

    // Enforce actual safetensors dtype for every unquantized vision tensor.
    for (name, dtype) in &out_dtypes {
        if !is_vision_tensor(name) || is_quant_companion_tensor(name) {
            continue;
        }
        if matches!(policy.decide(name), VisionTensorAction::KeepUnquantized)
            && !is_unquantized_float_dtype(*dtype)
        {
            return Err(VisionIntegrityError::UnauthorizedVisionQuantization {
                tensor: name.clone(),
                policy,
                found: format!("{dtype:?}"),
            });
        }
    }

    verify_vision_integrity(
        source_cfg.as_ref(),
        &output_cfg,
        in_names.as_deref(),
        &out_names,
        policy,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn detects_all_canonical_vision_prefixes() {
        for name in [
            "model.visual.patch_embed.proj.weight",
            "model.visual.pos_embed.weight",
            "model.visual.blocks.0.attn.qkv.weight",
            "model.visual.merger.linear_fc1.weight",
            "visual.blocks.3.mlp.fc1.weight",
            "model.vision_tower.blocks.10.attn.proj.weight",
            "vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.weight",
            "vision_model.embeddings.patch_embedding.weight",
            "model.vision_model.post_layernorm.weight",
            "multi_modal_projector.linear_1.weight",
            "model.multi_modal_projector.linear_2.bias",
            "mm_projector.0.weight",
            "model.mm_projector.2.weight",
        ] {
            assert!(is_vision_tensor(name), "must detect vision tensor: {name}");
        }
        for lang in [
            "model.language_model.embed_tokens.weight",
            "model.language_model.layers.0.self_attn.q_proj.weight",
            "model.layers.24.mlp.switch_mlp.gate_proj.weight",
            "lm_head.weight",
            "mtp.norm.weight",
        ] {
            assert!(!is_vision_tensor(lang), "must not match language tensor: {lang}");
        }
    }

    #[test]
    fn sensitive_vs_vit_block_linear_classification() {
        let sensitive = [
            "model.visual.patch_embed.proj.weight",
            "model.visual.patch_embed.proj.bias",
            "model.visual.pos_embed.weight",
            "model.visual.merger.norm.weight",
            "model.visual.merger.norm.bias",
            "model.visual.merger.linear_fc1.weight",
            "model.visual.merger.linear_fc2.weight",
            "model.visual.blocks.0.norm1.weight",
            "model.visual.blocks.0.norm2.bias",
            "model.visual.blocks.0.attn.qkv.bias",
            "model.visual.blocks.0.mlp.linear_fc1.bias",
            "multi_modal_projector.linear_1.weight",
            "mm_projector.0.weight",
        ];
        for name in sensitive {
            assert!(is_sensitive_vision_tensor(name), "expected sensitive: {name}");
            assert_eq!(
                VisionTensorPolicy::KeepUnquantized.decide(name),
                VisionTensorAction::KeepUnquantized
            );
            assert_eq!(
                VisionTensorPolicy::QuantizeVitBlocksOnly.decide(name),
                VisionTensorAction::KeepUnquantized,
                "sensitive tensor must stay unquantized even under QuantizeVitBlocksOnly: {name}"
            );
        }

        let vit_linears = [
            "model.visual.blocks.0.attn.qkv.weight",
            "model.visual.blocks.0.attn.proj.weight",
            "model.visual.blocks.26.mlp.linear_fc1.weight",
            "model.visual.blocks.26.mlp.linear_fc2.weight",
            "vision_tower.blocks.1.attn.qkv.weight",
            "vision_model.encoder.layers.4.self_attn.q_proj.weight",
            "vision_model.encoder.layers.4.mlp.fc1.weight",
        ];
        for name in vit_linears {
            assert!(is_vit_block_linear_weight(name), "expected ViT block linear: {name}");
            assert_eq!(
                VisionTensorPolicy::KeepUnquantized.decide(name),
                VisionTensorAction::KeepUnquantized
            );
            assert_eq!(
                VisionTensorPolicy::QuantizeVitBlocksOnly.decide(name),
                VisionTensorAction::QuantizeVitBlockLinear
            );
        }
    }

    #[test]
    fn preserve_multimodal_config_never_overwrites_vision_config_with_null() {
        let src = json!({
            "model_type": "qwen4_moe",
            "language_model_only": false,
            "image_token_id": 248056,
            "video_token_id": 248057,
            "vision_start_token_id": 248053,
            "vision_end_token_id": 248054,
            "tie_word_embeddings": false,
            "vision_config": {
                "model_type": "qwen4_moe_vision",
                "depth": 27,
                "hidden_size": 1152,
                "out_hidden_size": 2048
            }
        });
        let mut emitted = json!({
            "model_type": "qwen4_moe",
            "vision_config": null,
            "language_model_only": true
        });
        preserve_multimodal_config(&src, &mut emitted).unwrap();
        assert_eq!(emitted["vision_config"], src["vision_config"]);
        assert_eq!(emitted["image_token_id"], 248056);
        assert_eq!(emitted["video_token_id"], 248057);
        assert_eq!(emitted["vision_start_token_id"], 248053);
        assert_eq!(emitted["vision_end_token_id"], 248054);
        assert_eq!(emitted["tie_word_embeddings"], false);
        assert_eq!(emitted["language_model_only"], false);
    }

    #[test]
    fn verifier_rejects_blind_model_when_vision_config_present() {
        let cfg = json!({
            "model_type": "qwen4_moe",
            "vision_config": { "model_type": "qwen4_moe_vision", "depth": 2 }
        });
        let lang_only = vec![
            "model.language_model.embed_tokens.weight".to_string(),
            "lm_head.weight".to_string(),
        ];
        let err = verify_vision_integrity(
            None,
            &cfg,
            None,
            &lang_only,
            VisionTensorPolicy::KeepUnquantized,
        )
        .unwrap_err();
        assert!(
            matches!(err, VisionIntegrityError::VisionConfigWithoutVisualTensors),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn verifier_rejects_dropped_visual_tensors_and_null_vision_config() {
        let src_cfg = json!({
            "model_type": "qwen4_moe",
            "vision_config": { "model_type": "qwen4_moe_vision", "depth": 1 }
        });
        let in_tensors = vec![
            "model.language_model.embed_tokens.weight".to_string(),
            "model.visual.patch_embed.proj.weight".to_string(),
            "model.visual.pos_embed.weight".to_string(),
        ];
        // Dropping even one visual tensor must fail loudly.
        let out_missing = vec![
            "model.language_model.embed_tokens.weight".to_string(),
            "model.visual.patch_embed.proj.weight".to_string(),
        ];
        let err = verify_vision_integrity(
            Some(&src_cfg),
            &src_cfg,
            Some(&in_tensors),
            &out_missing,
            VisionTensorPolicy::KeepUnquantized,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            VisionIntegrityError::DroppedVisualTensors {
                expected: 2,
                actual: 1,
                ..
            }
        ));

        // Nulling vision_config must also fail loudly even if tensors were kept.
        let null_cfg = json!({
            "model_type": "qwen4_moe",
            "vision_config": null
        });
        let err2 = verify_vision_integrity(
            Some(&src_cfg),
            &null_cfg,
            Some(&in_tensors),
            &in_tensors,
            VisionTensorPolicy::KeepUnquantized,
        )
        .unwrap_err();
        assert!(matches!(
            err2,
            VisionIntegrityError::MissingOrNullVisionConfig
        ));
    }
}
