//! Pure-Rust BF16 -> MLX AFQ (`2-bit`/`3-bit`/`4-bit`/`6-bit`/`8-bit`) vision-preserving
//! safetensors checkpoint quantizer.
//!
//! Streams one input shard at a time from a canonical 16-bit BF16 master directory, consults
//! [`VisionTensorPolicy`] on every tensor so vision tower weights are NEVER silently skipped
//! or dropped, preserves `vision_config` and multimodal token IDs verbatim in `config.json`,
//! and enforces [`verify_checkpoint_vision_integrity`] before returning.

#![deny(warnings)]

use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use half::{bf16, f16};
use hanzo_ml::{DType, Device, Tensor};
use safetensors::tensor::{Dtype, SafeTensors, TensorView};
use serde_json::{Map, Value};

use super::ops::afq_quantize_op;
use super::{AfqBits, AfqGroupSize};
use crate::modelopt::convert::{write_index, Error as ModelOptError};
use crate::vision_policy::{
    preserve_multimodal_config, verify_checkpoint_vision_integrity, VisionIntegrityError,
    VisionIntegrityReport, VisionTensorAction, VisionTensorPolicy,
};

/// Companion non-weight files copied from the canonical BF16 master if present.
const COMPANION_FILES: &[&str] = &[
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
    "vocab.json",
    "merges.txt",
    "LICENSE",
    "NOTICE",
];

/// Configuration for pure-Rust BF16 -> MLX AFQ safetensors quantization.
#[derive(Clone, Debug)]
pub struct MlxAfqExportConfig {
    pub bits: AfqBits,
    pub group_size: AfqGroupSize,
    pub vision_policy: VisionTensorPolicy,
    pub quantize_embeddings: bool,
    pub quantize_lm_head: bool,
    pub keep_unquantized_patterns: Vec<String>,
}

impl Default for MlxAfqExportConfig {
    fn default() -> Self {
        Self {
            bits: AfqBits::Four,
            group_size: AfqGroupSize::Med,
            vision_policy: VisionTensorPolicy::KeepUnquantized,
            quantize_embeddings: true,
            quantize_lm_head: true,
            keep_unquantized_patterns: Vec::new(),
        }
    }
}

/// Summary returned after a verified vision-preserving MLX AFQ export.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlxAfqExportReport {
    pub shards_written: usize,
    pub total_output_tensors: usize,
    pub quantized_modules: usize,
    pub unquantized_tensors: usize,
    pub vision: VisionIntegrityReport,
}

#[derive(Debug, thiserror::Error)]
pub enum MlxAfqExportError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("safetensors: {0}")]
    Safetensors(#[from] safetensors::SafeTensorError),
    #[error("ml: {0}")]
    Ml(#[from] hanzo_ml::Error),
    #[error("vision integrity: {0}")]
    Vision(#[from] VisionIntegrityError),
    #[error("index: {0}")]
    Index(#[from] ModelOptError),
    #[error("{0}")]
    Recipe(String),
}

enum PlanEntry {
    Copy {
        name: String,
    },
    QuantizeAfq {
        name: String,
        scale_dtype: Dtype,
        q_shape: Vec<usize>,
        scale_shape: Vec<usize>,
    },
}

struct OutHeaderEntry {
    name: String,
    dtype: Dtype,
    shape: Vec<usize>,
}

fn can_afq_quantize(view: &TensorView<'_>, bits: AfqBits, group_size: AfqGroupSize) -> bool {
    if bits == AfqBits::Mxfp4 {
        return false;
    }
    if !matches!(view.dtype(), Dtype::BF16 | Dtype::F16 | Dtype::F32) {
        return false;
    }
    let shape = view.shape();
    if shape.len() < 2 {
        return false;
    }
    let last = *shape.last().unwrap_or(&0);
    let gs = group_size as usize;
    let b = bits as usize;
    last > 0 && last.is_multiple_of(gs) && (last * b).is_multiple_of(32)
}

fn is_excluded_language_weight(name: &str, cfg: &MlxAfqExportConfig) -> bool {
    let lower = name.to_ascii_lowercase();
    if lower.contains("norm")
        || lower.ends_with(".bias")
        || lower.contains("conv1d")
        || lower.ends_with(".a_log")
        || lower.ends_with(".dt_bias")
        || lower.contains("hc_alpha")
        || lower.ends_with(".mlp.gate.weight")
        || lower.ends_with(".mlp.router.weight")
        || lower.ends_with(".shared_expert_gate.weight")
    {
        return true;
    }
    if !cfg.quantize_embeddings && lower.contains("embed_tokens") {
        return true;
    }
    if !cfg.quantize_lm_head
        && (lower == "lm_head.weight" || lower.ends_with(".lm_head.weight"))
    {
        return true;
    }
    cfg.keep_unquantized_patterns
        .iter()
        .any(|p| !p.is_empty() && name.contains(p))
}

fn scale_dtype_for(src: Dtype) -> Dtype {
    match src {
        Dtype::BF16 => Dtype::BF16,
        Dtype::F16 | Dtype::F32 => Dtype::F16,
        other => other,
    }
}

fn view_to_cpu_tensor(view: &TensorView<'_>, target_dtype: Dtype) -> Result<Tensor, MlxAfqExportError> {
    let shape = view.shape().to_vec();
    let bytes = view.data();
    let f32_vals: Vec<f32> = match view.dtype() {
        Dtype::BF16 => bytes
            .chunks_exact(2)
            .map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect(),
        Dtype::F16 => bytes
            .chunks_exact(2)
            .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect(),
        Dtype::F32 => bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        other => {
            return Err(MlxAfqExportError::Recipe(format!(
                "unsupported float dtype {other:?} for AFQ quantization"
            )));
        }
    };
    let t = Tensor::from_vec(f32_vals, shape, &Device::Cpu)?;
    let ml_dtype = match target_dtype {
        Dtype::BF16 => DType::BF16,
        Dtype::F16 => DType::F16,
        _ => DType::F32,
    };
    Ok(t.to_dtype(ml_dtype)?)
}

fn tensor_le_bytes(t: &Tensor, dtype: Dtype) -> Result<Vec<u8>, MlxAfqExportError> {
    let flat = t.flatten_all()?;
    match dtype {
        Dtype::U32 => {
            let v = flat.to_vec1::<u32>()?;
            let mut out = Vec::with_capacity(v.len() * 4);
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
            Ok(out)
        }
        Dtype::BF16 => {
            let v = flat.to_dtype(DType::BF16)?.to_vec1::<bf16>()?;
            let mut out = Vec::with_capacity(v.len() * 2);
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
            Ok(out)
        }
        Dtype::F16 => {
            let v = flat.to_dtype(DType::F16)?.to_vec1::<f16>()?;
            let mut out = Vec::with_capacity(v.len() * 2);
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
            Ok(out)
        }
        Dtype::F32 => {
            let v = flat.to_dtype(DType::F32)?.to_vec1::<f32>()?;
            let mut out = Vec::with_capacity(v.len() * 4);
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
            Ok(out)
        }
        other => Err(MlxAfqExportError::Recipe(format!(
            "unsupported output dtype {other:?}"
        ))),
    }
}

fn build_safetensors_header(outs: &[OutHeaderEntry]) -> Result<Vec<u8>, MlxAfqExportError> {
    let mut h = Map::new();
    h.insert("__metadata__".into(), serde_json::json!({"format": "mlx"}));
    let mut at = 0u64;
    for o in outs {
        let n = (o.shape.iter().product::<usize>() * o.dtype.bitsize() / 8) as u64;
        h.insert(
            o.name.clone(),
            serde_json::json!({
                "dtype": o.dtype,
                "shape": o.shape,
                "data_offsets": [at, at + n],
            }),
        );
        at += n;
    }
    let mut j = serde_json::to_vec(&h)?;
    while j.len() % 8 != 0 {
        j.push(b' ');
    }
    Ok(j)
}

fn safetensor_shards(dir: &Path) -> Result<Vec<PathBuf>, MlxAfqExportError> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension().is_some_and(|x| x == "safetensors")
                && p.file_name().and_then(|n| n.to_str()) != Some("zen7_loop_weights.safetensors")
        })
        .collect();
    paths.sort();
    Ok(paths)
}

/// Quantize a canonical BF16 checkpoint directory at `source_dir` into an MLX AFQ safetensors
/// checkpoint at `output_dir`, strictly preserving all vision tower tensors and `config.json`
/// multimodal fields according to `config.vision_policy`.
pub fn export_mlx_afq(
    source_dir: &Path,
    output_dir: &Path,
    config: &MlxAfqExportConfig,
) -> Result<MlxAfqExportReport, MlxAfqExportError> {
    if config.bits == AfqBits::Mxfp4 {
        return Err(MlxAfqExportError::Recipe(
            "MLX AFQ safetensors export requires affine bits (2, 3, 4, 6, or 8); mxfp4 is not supported"
                .into(),
        ));
    }

    let shards = safetensor_shards(source_dir)?;
    if shards.is_empty() {
        return Err(MlxAfqExportError::Recipe(format!(
            "no `.safetensors` files found in `{}`",
            source_dir.display()
        )));
    }
    let source_cfg: Value =
        serde_json::from_slice(&std::fs::read(source_dir.join("config.json"))?)?;

    std::fs::create_dir_all(output_dir)?;

    let mut quantized_modules: usize = 0;
    let mut unquantized_tensors: usize = 0;
    // Per-module explicit `false` flags in `config.json`'s `quantization` map for unquantized
    // rank>=2 `.weight` modules (including all preserved vision modules).
    let mut unquantized_module_flags: BTreeMap<String, bool> = BTreeMap::new();

    for shard_path in &shards {
        let file_name = shard_path
            .file_name()
            .ok_or_else(|| MlxAfqExportError::Recipe("shard has no file name".into()))?;
        let dst_path = output_dir.join(file_name);

        let file = File::open(shard_path)?;
        let map = unsafe { memmap2::Mmap::map(&file)? };
        let st = SafeTensors::deserialize(&map)?;

        let mut names: Vec<&str> = st.names();
        names.sort_unstable();

        let mut plan: Vec<PlanEntry> = Vec::with_capacity(names.len());
        let mut headers: Vec<OutHeaderEntry> = Vec::with_capacity(names.len() * 2);

        for name in &names {
            let view = st.tensor(name)?;
            let action = config.vision_policy.decide(name);

            let quantize = match action {
                VisionTensorAction::KeepUnquantized => false,
                VisionTensorAction::QuantizeVitBlockLinear => {
                    name.ends_with(".weight")
                        && can_afq_quantize(&view, config.bits, config.group_size)
                }
                VisionTensorAction::NotVision => {
                    name.ends_with(".weight")
                        && !is_excluded_language_weight(name, config)
                        && can_afq_quantize(&view, config.bits, config.group_size)
                }
            };

            if quantize {
                let prefix = name
                    .strip_suffix(".weight")
                    .expect("quantized tensor ends with .weight")
                    .to_string();
                let mut q_shape = view.shape().to_vec();
                let last = *q_shape.last().unwrap();
                *q_shape.last_mut().unwrap() = last * (config.bits as usize) / 32;
                let mut scale_shape = view.shape().to_vec();
                *scale_shape.last_mut().unwrap() = last / (config.group_size as usize);
                let sc_dtype = scale_dtype_for(view.dtype());

                headers.push(OutHeaderEntry {
                    name: (*name).to_string(),
                    dtype: Dtype::U32,
                    shape: q_shape.clone(),
                });
                headers.push(OutHeaderEntry {
                    name: format!("{prefix}.scales"),
                    dtype: sc_dtype,
                    shape: scale_shape.clone(),
                });
                headers.push(OutHeaderEntry {
                    name: format!("{prefix}.biases"),
                    dtype: sc_dtype,
                    shape: scale_shape.clone(),
                });
                plan.push(PlanEntry::QuantizeAfq {
                    name: (*name).to_string(),
                    scale_dtype: sc_dtype,
                    q_shape,
                    scale_shape,
                });
                quantized_modules += 1;
            } else {
                if let Some(prefix) = name.strip_suffix(".weight") {
                    if view.shape().len() >= 2 {
                        unquantized_module_flags.insert(prefix.to_string(), false);
                    }
                }
                headers.push(OutHeaderEntry {
                    name: (*name).to_string(),
                    dtype: view.dtype(),
                    shape: view.shape().to_vec(),
                });
                plan.push(PlanEntry::Copy {
                    name: (*name).to_string(),
                });
                unquantized_tensors += 1;
            }
        }

        // Verify strict uniqueness before writing.
        let mut seen: HashSet<&str> = HashSet::with_capacity(headers.len());
        for h in &headers {
            if !seen.insert(h.name.as_str()) {
                return Err(MlxAfqExportError::Recipe(format!(
                    "duplicate output tensor `{}` in shard `{}`",
                    h.name,
                    dst_path.display()
                )));
            }
        }

        let head = build_safetensors_header(&headers)?;
        let tmp = dst_path.with_extension("partial");
        let mut w = BufWriter::with_capacity(1 << 22, File::create(&tmp)?);
        w.write_all(&(head.len() as u64).to_le_bytes())?;
        w.write_all(&head)?;

        for entry in &plan {
            match entry {
                PlanEntry::Copy { name } => {
                    let view = st.tensor(name)?;
                    w.write_all(view.data())?;
                }
                PlanEntry::QuantizeAfq {
                    name,
                    scale_dtype,
                    q_shape,
                    scale_shape,
                } => {
                    let view = st.tensor(name)?;
                    let t = view_to_cpu_tensor(&view, *scale_dtype)?;
                    let (w_q, scales, biases) =
                        afq_quantize_op(&t, config.group_size, config.bits)?;
                    if w_q.dims() != q_shape.as_slice()
                        || scales.dims() != scale_shape.as_slice()
                        || biases.dims() != scale_shape.as_slice()
                    {
                        return Err(MlxAfqExportError::Recipe(format!(
                            "AFQ shape mismatch for `{name}`: got {:?} / {:?}, planned {:?} / {:?}",
                            w_q.dims(),
                            scales.dims(),
                            q_shape,
                            scale_shape
                        )));
                    }
                    w.write_all(&tensor_le_bytes(&w_q, Dtype::U32)?)?;
                    w.write_all(&tensor_le_bytes(&scales, *scale_dtype)?)?;
                    w.write_all(&tensor_le_bytes(&biases, *scale_dtype)?)?;
                }
            }
        }
        w.flush()?;
        drop(w);
        std::fs::rename(&tmp, &dst_path)?;
    }

    let total_output_tensors = write_index(output_dir)?;

    // Copy companion tokenizer/vision-preprocessor files verbatim when present.
    for &fname in COMPANION_FILES {
        let src_file = source_dir.join(fname);
        if src_file.is_file() {
            std::fs::copy(&src_file, output_dir.join(fname))?;
        }
    }

    // Build emitted config.json starting from the complete source config so no multimodal
    // metadata is ever dropped or overwritten with null.
    let mut out_cfg = source_cfg.clone();
    preserve_multimodal_config(&source_cfg, &mut out_cfg)?;

    let mut quant_block = Map::new();
    quant_block.insert(
        "group_size".into(),
        Value::from(config.group_size as usize),
    );
    quant_block.insert("bits".into(), Value::from(config.bits as usize));
    quant_block.insert("mode".into(), Value::String("affine".into()));
    for (module, flag) in &unquantized_module_flags {
        quant_block.insert(module.clone(), Value::Bool(*flag));
    }
    let quant_val = Value::Object(quant_block);
    if let Some(obj) = out_cfg.as_object_mut() {
        obj.insert("quantization".into(), quant_val.clone());
        obj.insert("quantization_config".into(), quant_val);
    }
    std::fs::write(
        output_dir.join("config.json"),
        serde_json::to_vec_pretty(&out_cfg)?,
    )?;

    // Mandatory post-quantization integrity gate: fails loudly on any missing visual tensor,
    // unauthorized vision quantization, or null/altered vision_config.
    let vision =
        verify_checkpoint_vision_integrity(output_dir, Some(source_dir), config.vision_policy)?;

    Ok(MlxAfqExportReport {
        shards_written: shards.len(),
        total_output_tensors,
        quantized_modules,
        unquantized_tensors,
        vision,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::QuantizedConfig;
    use serde_json::json;
    use std::collections::HashMap;

    fn bf16_bytes(n: usize, seed: f32) -> Vec<u8> {
        (0..n)
            .flat_map(|i| {
                let x = ((i as f32) * 0.371 + seed).sin() * 0.25;
                bf16::from_f32(x).to_le_bytes()
            })
            .collect()
    }

    /// Build a synthetic `qwen4_moe_vision` (`model.visual.*` + `model.language_model.*`) BF16
    /// checkpoint directory matching the Zen 7 35B-A3B layout.
    fn build_synthetic_qwen4_moe_vision(dir: &Path) -> usize {
        let cfg = json!({
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "language_model_only": false,
            "image_token_id": 248056,
            "video_token_id": 248057,
            "vision_start_token_id": 248053,
            "vision_end_token_id": 248054,
            "tie_word_embeddings": false,
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 64,
                "num_hidden_layers": 1,
                "vocab_size": 128,
                "tie_word_embeddings": false
            },
            "vision_config": {
                "model_type": "qwen4_moe_vision",
                "depth": 1,
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_heads": 4,
                "out_hidden_size": 64,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2
            }
        });
        std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();
        std::fs::write(dir.join("preprocessor_config.json"), br#"{"size": 224}"#).unwrap();

        // Storage buffers (owned for the lifetime of TensorView creation).
        let bufs: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
            // Language model tensors
            ("model.language_model.embed_tokens.weight".into(), vec![128, 64], bf16_bytes(128 * 64, 0.1)),
            ("model.language_model.layers.0.self_attn.q_proj.weight".into(), vec![64, 64], bf16_bytes(64 * 64, 0.2)),
            ("model.language_model.layers.0.self_attn.o_proj.weight".into(), vec![64, 64], bf16_bytes(64 * 64, 0.3)),
            ("model.language_model.layers.0.input_layernorm.weight".into(), vec![64], bf16_bytes(64, 0.4)),
            ("model.language_model.norm.weight".into(), vec![64], bf16_bytes(64, 0.5)),
            ("lm_head.weight".into(), vec![128, 64], bf16_bytes(128 * 64, 0.6)),
            // Vision tower tensors (sensitive: patch_embed, pos_embed, norm1/2, merger, biases;
            // ViT block linears: attn.qkv.weight, attn.proj.weight, mlp.linear_fc1.weight, mlp.linear_fc2.weight)
            ("model.visual.patch_embed.proj.weight".into(), vec![64, 3, 2, 16, 16], bf16_bytes(64 * 3 * 2 * 16 * 16, 1.0)),
            ("model.visual.patch_embed.proj.bias".into(), vec![64], bf16_bytes(64, 1.1)),
            ("model.visual.pos_embed.weight".into(), vec![16, 64], bf16_bytes(16 * 64, 1.2)),
            ("model.visual.blocks.0.norm1.weight".into(), vec![64], bf16_bytes(64, 1.3)),
            ("model.visual.blocks.0.norm1.bias".into(), vec![64], bf16_bytes(64, 1.4)),
            ("model.visual.blocks.0.norm2.weight".into(), vec![64], bf16_bytes(64, 1.5)),
            ("model.visual.blocks.0.norm2.bias".into(), vec![64], bf16_bytes(64, 1.6)),
            ("model.visual.blocks.0.attn.qkv.weight".into(), vec![192, 64], bf16_bytes(192 * 64, 1.7)),
            ("model.visual.blocks.0.attn.qkv.bias".into(), vec![192], bf16_bytes(192, 1.8)),
            ("model.visual.blocks.0.attn.proj.weight".into(), vec![64, 64], bf16_bytes(64 * 64, 1.9)),
            ("model.visual.blocks.0.attn.proj.bias".into(), vec![64], bf16_bytes(64, 2.0)),
            ("model.visual.blocks.0.mlp.linear_fc1.weight".into(), vec![128, 64], bf16_bytes(128 * 64, 2.1)),
            ("model.visual.blocks.0.mlp.linear_fc1.bias".into(), vec![128], bf16_bytes(128, 2.2)),
            ("model.visual.blocks.0.mlp.linear_fc2.weight".into(), vec![64, 128], bf16_bytes(64 * 128, 2.3)),
            ("model.visual.blocks.0.mlp.linear_fc2.bias".into(), vec![64], bf16_bytes(64, 2.4)),
            ("model.visual.merger.norm.weight".into(), vec![64], bf16_bytes(64, 2.5)),
            ("model.visual.merger.norm.bias".into(), vec![64], bf16_bytes(64, 2.6)),
            ("model.visual.merger.linear_fc1.weight".into(), vec![128, 64], bf16_bytes(128 * 64, 2.7)),
            ("model.visual.merger.linear_fc1.bias".into(), vec![128], bf16_bytes(128, 2.8)),
            ("model.visual.merger.linear_fc2.weight".into(), vec![64, 128], bf16_bytes(64 * 128, 2.9)),
            ("model.visual.merger.linear_fc2.bias".into(), vec![64], bf16_bytes(64, 3.0)),
        ];
        let visual_count = bufs
            .iter()
            .filter(|(n, _, _)| n.starts_with("model.visual."))
            .count();

        let tensors: HashMap<String, TensorView<'_>> = bufs
            .iter()
            .map(|(n, s, b)| (n.clone(), TensorView::new(Dtype::BF16, s.clone(), b).unwrap()))
            .collect();
        safetensors::serialize_to_file(
            tensors,
            None,
            &dir.join("model-00001-of-00001.safetensors"),
        )
        .unwrap();
        visual_count
    }

    #[test]
    fn qwen4_moe_vision_mlx_afq_preserves_all_visual_tensors_bf16_and_config() {
        let src = tempfile::tempdir().unwrap();
        let dst = tempfile::tempdir().unwrap();
        let expected_visual = build_synthetic_qwen4_moe_vision(src.path());
        assert_eq!(expected_visual, 21);

        for bits in [AfqBits::Four, AfqBits::Two] {
            let out_dir = dst.path().join(format!("mlx-{}bit", bits as usize));
            let report = export_mlx_afq(
                src.path(),
                &out_dir,
                &MlxAfqExportConfig {
                    bits,
                    group_size: AfqGroupSize::Med,
                    vision_policy: VisionTensorPolicy::KeepUnquantized,
                    ..Default::default()
                },
            )
            .unwrap();

            assert_eq!(report.vision.input_visual_tensors, expected_visual);
            assert_eq!(report.vision.output_visual_tensors, expected_visual);
            assert_eq!(report.vision.unquantized_visual_tensors, expected_visual);
            assert_eq!(report.vision.quantized_vit_linear_tensors, 0);
            assert!(report.vision.has_vision_config);
            assert!(out_dir.join("preprocessor_config.json").is_file());

            // Output config.json must preserve vision_config non-null and all multimodal keys.
            let out_cfg: Value =
                serde_json::from_slice(&std::fs::read(out_dir.join("config.json")).unwrap())
                    .unwrap();
            assert_eq!(out_cfg["vision_config"]["model_type"], "qwen4_moe_vision");
            assert_eq!(out_cfg["image_token_id"], 248056);
            assert_eq!(out_cfg["video_token_id"], 248057);
            assert_eq!(out_cfg["vision_start_token_id"], 248053);
            assert_eq!(out_cfg["vision_end_token_id"], 248054);
            assert_eq!(out_cfg["tie_word_embeddings"], false);
            assert_eq!(out_cfg["language_model_only"], false);

            // QuantizedConfig parses cleanly and marks vision modules unquantized while
            // language linears remain AFQ-quantized.
            let qcfg: QuantizedConfig =
                serde_json::from_value(out_cfg["quantization"].clone()).unwrap();
            assert_eq!(
                qcfg.afq_at("model.language_model.layers.0.self_attn.q_proj"),
                Some((bits as usize, 64))
            );
            assert_eq!(qcfg.afq_at("model.visual.patch_embed.proj"), None);
            assert_eq!(qcfg.afq_at("model.visual.merger.linear_fc1"), None);
            assert_eq!(qcfg.afq_at("model.visual.blocks.0.attn.qkv"), None);

            // Inspect emitted safetensors: language linears are U32 + BF16 scales/biases,
            // every visual tensor is verbatim BF16 with zero .scales/.biases.
            let map = unsafe {
                memmap2::Mmap::map(
                    &File::open(out_dir.join("model-00001-of-00001.safetensors")).unwrap(),
                )
                .unwrap()
            };
            let st = SafeTensors::deserialize(&map).unwrap();
            assert_eq!(
                st.tensor("model.language_model.layers.0.self_attn.q_proj.weight")
                    .unwrap()
                    .dtype(),
                Dtype::U32
            );
            assert_eq!(
                st.tensor("model.language_model.layers.0.self_attn.q_proj.scales")
                    .unwrap()
                    .dtype(),
                Dtype::BF16
            );
            for vis in [
                "model.visual.patch_embed.proj.weight",
                "model.visual.pos_embed.weight",
                "model.visual.blocks.0.norm1.weight",
                "model.visual.blocks.0.attn.qkv.weight",
                "model.visual.merger.linear_fc1.weight",
                "model.visual.merger.linear_fc2.weight",
            ] {
                assert_eq!(st.tensor(vis).unwrap().dtype(), Dtype::BF16, "{vis}");
            }
            assert!(st.tensor("model.visual.blocks.0.attn.qkv.scales").is_err());
        }
    }

    #[test]
    fn quantize_vit_blocks_only_keeps_sensitive_bf16_and_quantizes_vit_linears() {
        let src = tempfile::tempdir().unwrap();
        let dst = tempfile::tempdir().unwrap();
        let expected_visual = build_synthetic_qwen4_moe_vision(src.path());

        let report = export_mlx_afq(
            src.path(),
            dst.path(),
            &MlxAfqExportConfig {
                bits: AfqBits::Four,
                group_size: AfqGroupSize::Med,
                vision_policy: VisionTensorPolicy::QuantizeVitBlocksOnly,
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(report.vision.input_visual_tensors, expected_visual);
        assert_eq!(report.vision.output_visual_tensors, expected_visual);
        // 4 ViT block linears (attn.qkv, attn.proj, mlp.linear_fc1, mlp.linear_fc2) quantized;
        // remaining 17 sensitive vision tensors stay BF16.
        assert_eq!(report.vision.quantized_vit_linear_tensors, 4);
        assert_eq!(report.vision.unquantized_visual_tensors, 17);

        let map = unsafe {
            memmap2::Mmap::map(
                &File::open(dst.path().join("model-00001-of-00001.safetensors")).unwrap(),
            )
            .unwrap()
        };
        let st = SafeTensors::deserialize(&map).unwrap();
        for sensitive in [
            "model.visual.patch_embed.proj.weight",
            "model.visual.pos_embed.weight",
            "model.visual.blocks.0.norm1.weight",
            "model.visual.merger.norm.weight",
            "model.visual.merger.linear_fc1.weight",
            "model.visual.merger.linear_fc2.weight",
            "model.visual.blocks.0.attn.qkv.bias",
        ] {
            assert_eq!(st.tensor(sensitive).unwrap().dtype(), Dtype::BF16, "{sensitive}");
        }
        for quantized in [
            "model.visual.blocks.0.attn.qkv.weight",
            "model.visual.blocks.0.attn.proj.weight",
            "model.visual.blocks.0.mlp.linear_fc1.weight",
            "model.visual.blocks.0.mlp.linear_fc2.weight",
        ] {
            assert_eq!(st.tensor(quantized).unwrap().dtype(), Dtype::U32, "{quantized}");
        }
    }

    #[test]
    fn regression_blind_checkpoint_with_vision_config_fails_integrity_loudly() {
        let blind = tempfile::tempdir().unwrap();
        let cfg = json!({
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "vision_config": { "model_type": "qwen4_moe_vision", "depth": 27 }
        });
        std::fs::write(blind.path().join("config.json"), serde_json::to_vec(&cfg).unwrap())
            .unwrap();
        let data = bf16_bytes(64 * 64, 0.5);
        let tensors = HashMap::from([(
            "model.language_model.layers.0.self_attn.q_proj.weight".to_string(),
            TensorView::new(Dtype::BF16, vec![64, 64], &data).unwrap(),
        )]);
        safetensors::serialize_to_file(
            tensors,
            None,
            &blind.path().join("model-00001-of-00001.safetensors"),
        )
        .unwrap();

        let err = verify_checkpoint_vision_integrity(
            blind.path(),
            None,
            VisionTensorPolicy::KeepUnquantized,
        )
        .unwrap_err();
        assert!(
            matches!(err, VisionIntegrityError::VisionConfigWithoutVisualTensors),
            "expected blind model rejection, got: {err:?}"
        );
    }
}
