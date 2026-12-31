//! Quantize command implementation for UQFF generation

use std::collections::{BTreeMap, HashSet};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

use anyhow::Result;
use tracing::{info, warn};

use hanzo_engine::{
    estimate_zen8_budget, expand_isq_value, export_gguf_with_vision_policy, export_mlx_afq,
    initialize_logging, AfqBits, AfqGroupSize, GgufOutputType, IsqType, MlxAfqExportConfig,
    ModelSelected, VisionTensorPolicy, Zen8QuantPreset,
};
use hanzo_server_core::server::{defaults, ServerBuilder};

use crate::args::{default_isq_for_preset, GlobalOptions, OutputFormat, QuantizeModelType};

/// Extract ISQ values from the QuantizeModelType (defaulting from `--preset` when set)
fn get_isq_values(model_type: &QuantizeModelType) -> Vec<String> {
    let quant = match model_type {
        QuantizeModelType::Auto { quantization, .. }
        | QuantizeModelType::Text { quantization, .. }
        | QuantizeModelType::Multimodal { quantization, .. }
        | QuantizeModelType::Embedding { quantization, .. } => quantization,
        QuantizeModelType::Zen8Plan { .. } => return Vec::new(),
    };
    if !quant.in_situ_quant.is_empty() {
        return quant.in_situ_quant.clone();
    }
    if let Some(preset) = quant.preset {
        return vec![default_isq_for_preset(preset).to_string()];
    }
    Vec::new()
}

/// Extract optional Zen 8 preset + expert count from the QuantizeModelType
fn get_zen8_preset(model_type: &QuantizeModelType) -> Option<(Zen8QuantPreset, u64)> {
    match model_type {
        QuantizeModelType::Auto { quantization, .. }
        | QuantizeModelType::Text { quantization, .. }
        | QuantizeModelType::Multimodal { quantization, .. }
        | QuantizeModelType::Embedding { quantization, .. } => {
            quantization.preset.map(|p| (p, quantization.preset_experts))
        }
        QuantizeModelType::Zen8Plan {
            preset, experts, ..
        } => Some((*preset, *experts)),
    }
}

/// Extract the output path from the QuantizeModelType
fn get_output_path(model_type: &QuantizeModelType) -> &PathBuf {
    match model_type {
        QuantizeModelType::Auto { output, .. } => &output.output_path,
        QuantizeModelType::Text { output, .. } => &output.output_path,
        QuantizeModelType::Multimodal { output, .. } => &output.output_path,
        QuantizeModelType::Embedding { output, .. } => &output.output_path,
        QuantizeModelType::Zen8Plan { .. } => unreachable!("Zen8Plan exits before output lookup"),
    }
}

/// Extract the vision tensor quantization policy from the QuantizeModelType.
fn get_vision_policy(model_type: &QuantizeModelType) -> VisionTensorPolicy {
    match model_type {
        QuantizeModelType::Auto { quantization, .. }
        | QuantizeModelType::Text { quantization, .. }
        | QuantizeModelType::Multimodal { quantization, .. }
        | QuantizeModelType::Embedding { quantization, .. } => quantization.vision_policy,
        QuantizeModelType::Zen8Plan { .. } => VisionTensorPolicy::KeepUnquantized,
    }
}

/// Extract the output format from the QuantizeModelType
fn get_format(model_type: &QuantizeModelType) -> OutputFormat {
    match model_type {
        QuantizeModelType::Auto { output, .. }
        | QuantizeModelType::Text { output, .. }
        | QuantizeModelType::Multimodal { output, .. }
        | QuantizeModelType::Embedding { output, .. } => output.format,
        QuantizeModelType::Zen8Plan { .. } => OutputFormat::Uqff,
    }
}

/// Extract the model ID from the QuantizeModelType
fn get_model_id(model_type: &QuantizeModelType) -> &str {
    match model_type {
        QuantizeModelType::Auto { model, .. } => &model.model_id,
        QuantizeModelType::Text { model, .. } => &model.model_id,
        QuantizeModelType::Multimodal { model, .. } => &model.model_id,
        QuantizeModelType::Embedding { model, .. } => &model.model_id,
        QuantizeModelType::Zen8Plan { .. } => "",
    }
}

/// Extract the no_readme flag from the QuantizeModelType
fn get_no_readme(model_type: &QuantizeModelType) -> bool {
    match model_type {
        QuantizeModelType::Auto { output, .. } => output.no_readme,
        QuantizeModelType::Text { output, .. } => output.no_readme,
        QuantizeModelType::Multimodal { output, .. } => output.no_readme,
        QuantizeModelType::Embedding { output, .. } => output.no_readme,
        QuantizeModelType::Zen8Plan { .. } => true,
    }
}

/// Extract the README override flags from the QuantizeModelType
fn get_readme_overrides(model_type: &QuantizeModelType) -> (Option<String>, Option<String>) {
    match model_type {
        QuantizeModelType::Auto { output, .. }
        | QuantizeModelType::Text { output, .. }
        | QuantizeModelType::Multimodal { output, .. }
        | QuantizeModelType::Embedding { output, .. } => {
            (output.uqff_base_model.clone(), output.uqff_repo_id.clone())
        }
        QuantizeModelType::Zen8Plan { .. } => (None, None),
    }
}

/// Fail-closed guard for `--preset zen8-4gb|zen8-8gb` without `--plan-only` / `zen8-plan`.
///
/// Per-tensor `TQ1_58_SUPER` + zero-VRAM `token_embd`/`PLE` export is not yet wired into
/// `ServerBuilder` / `export_gguf`, so live execution with `--preset` must refuse rather than
/// silently emitting uniform `Q4_0`/`Q4_K` weights under a 1.58-bit preset banner.
fn reject_unwired_zen8_preset_execution(model_type: &QuantizeModelType) -> Result<()> {
    if matches!(model_type, QuantizeModelType::Zen8Plan { .. }) {
        return Ok(());
    }
    if let Some((preset, experts)) = get_zen8_preset(model_type) {
        anyhow::bail!(
            "Zen 8 preset `{preset}` ({experts} experts) per-tensor TQ1_58_SUPER / zero-VRAM \
             token_embd+PLE writer is not yet wired into ServerBuilder; refusing to silently emit \
             uniform {} weights. Pass `--plan-only` or run `hanzo quantize zen8-plan --preset {preset} \
             --experts {experts}` to inspect the deterministic disk + VRAM budget plan.",
            default_isq_for_preset(preset)
        );
    }
    Ok(())
}

/// Run UQFF quantization and generation, supporting multiple ISQ types.
pub async fn run_quantize(model_type: QuantizeModelType, global: GlobalOptions) -> Result<()> {
    if let QuantizeModelType::Zen8Plan {
        preset,
        experts,
        json,
    } = model_type
    {
        let est = estimate_zen8_budget(preset, experts);
        if json {
            println!("{}", serde_json::to_string_pretty(&est)?);
        } else {
            println!("{}", est.format_summary());
        }
        return Ok(());
    }

    reject_unwired_zen8_preset_execution(&model_type)?;

    initialize_logging();

    match get_format(&model_type) {
        OutputFormat::Gguf => return run_gguf_export(&model_type).await,
        OutputFormat::Mlx => return run_mlx_export(&model_type).await,
        OutputFormat::Uqff => {}
    }

    let isq_values = get_isq_values(&model_type);
    let base_output = get_output_path(&model_type).clone();
    let file_mode = base_output.extension().is_some_and(|ext| ext == "uqff");
    let model_id = get_model_id(&model_type).to_string();
    let is_multimodal = matches!(&model_type, QuantizeModelType::Multimodal { .. });
    let no_readme = get_no_readme(&model_type);
    let (flag_base_model, flag_repo_id) = get_readme_overrides(&model_type);

    // Expand numeric ISQ shorthands into concrete variants (both Metal and non-Metal),
    // then deduplicate by IsqType.
    let mut seen_strings = HashSet::new();
    let mut seen_types = HashSet::new();
    let mut expanded_isq: Vec<IsqType> = Vec::new();
    for val in &isq_values {
        if !seen_strings.insert(val.to_lowercase()) {
            warn!("Duplicate --isq value '{}'; skipping.", val);
            continue;
        }
        let types = expand_isq_value(val)?;
        for tp in types {
            if seen_types.insert(tp) {
                expanded_isq.push(tp);
            }
        }
    }

    // Multiple expanded ISQ types require directory output mode
    if expanded_isq.len() > 1 && file_mode {
        anyhow::bail!(
            "Cannot use multiple --isq values with a .uqff output path. \
             Use a directory path (e.g., -o output/) to auto-name files per ISQ type."
        );
    }

    let total = expanded_isq.len();

    for (i, isq) in expanded_isq.iter().enumerate() {
        let effective_output = if file_mode {
            base_output.clone()
        } else {
            std::fs::create_dir_all(&base_output)?;
            base_output.join(format!("{isq}.uqff"))
        };

        info!(
            "[{}/{}] Starting UQFF generation for ISQ={} -> `{}`",
            i + 1,
            total,
            isq,
            effective_output.display()
        );

        let (model_selected, cpu, device_layers) =
            convert_to_model_selected(&model_type, effective_output)?;

        // Build the Hanzo instance - this triggers model loading and UQFF generation
        let _hanzo = ServerBuilder::new()
            .with_model(model_selected)
            .converting()
            .with_max_seqs(1)
            .with_no_kv_cache(defaults::NO_KV_CACHE)
            .with_token_source(global.token_source.clone())
            .with_interactive_mode(defaults::INTERACTIVE_MODE)
            .with_prefix_cache_n(0)
            .set_paged_attn(Some(false))
            .with_cpu(cpu)
            .with_num_device_layers_optional(device_layers)
            .with_in_situ_quant(isq.to_string())
            .build()
            .await?;

        info!(
            "[{}/{}] UQFF generation for ISQ={} complete!",
            i + 1,
            total,
            isq
        );
    }

    if total > 1 {
        info!("All {} UQFF quantizations complete!", total);
    }

    // Generate README.md model card and upload hint in directory mode
    if !file_mode {
        let (base_model, repo_id) = if no_readme {
            (model_id.clone(), flag_repo_id)
        } else if flag_base_model.is_some() || flag_repo_id.is_some() {
            // CLI flags provided, skip interactive prompts
            (
                flag_base_model.unwrap_or_else(|| model_id.clone()),
                flag_repo_id,
            )
        } else {
            prompt_readme_details(&model_id)
        };

        if !no_readme {
            if let Err(e) =
                generate_model_card(&base_output, &base_model, repo_id.as_deref(), is_multimodal)
            {
                warn!("Failed to generate README.md: {}", e);
            }
        }

        print_upload_hint(&base_output, repo_id.as_deref(), &model_id);
    }

    Ok(())
}

/// Export a llama-family model to a single standard `.gguf` file.
///
/// The output tensor type comes from a single `--isq` value: `f16` or `q8_0`.
async fn run_gguf_export(model_type: &QuantizeModelType) -> Result<()> {
    let model_id = get_model_id(model_type).to_string();
    let isq = get_isq_values(model_type);
    if isq.len() != 1 {
        anyhow::bail!("GGUF export takes exactly one --isq value (`f16` or `q8_0`), got {isq:?}");
    }
    let ty_str = isq[0].to_lowercase();
    let ty: GgufOutputType = ty_str.parse().map_err(|e| anyhow::anyhow!("{e}"))?;

    // Accept either a `.gguf` file path or a directory (auto-named per type).
    let out = get_output_path(model_type).clone();
    let output = if out.extension().and_then(|e| e.to_str()) == Some("gguf") {
        out
    } else {
        let stem = Path::new(&model_id)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model");
        out.join(format!("{stem}-{ty_str}.gguf"))
    };

    let vision_policy = get_vision_policy(model_type);
    info!(
        "Exporting `{model_id}` to GGUF ({ty_str}, vision_policy={vision_policy}) -> `{}`",
        output.display()
    );
    let src = model_id.clone();
    let dst = output.clone();
    tokio::task::spawn_blocking(move || export_gguf_with_vision_policy(&src, &dst, ty, vision_policy))
        .await
        .map_err(|e| anyhow::anyhow!("GGUF export task failed: {e}"))?
        .map_err(|e| anyhow::anyhow!("GGUF export failed: {e}"))?;
    info!("GGUF export complete: `{}`", output.display());
    Ok(())
}

/// Parse an MLX AFQ `--isq` tag (`afq2`, `afq3`, `afq4`, `afq6`, `afq8`, `2bit`, `4bit`, `8bit`).
fn parse_mlx_afq_bits(raw: &str) -> Result<AfqBits> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "afq2" | "2" | "2bit" | "q2" => Ok(AfqBits::Two),
        "afq3" | "3" | "3bit" | "q3" => Ok(AfqBits::Three),
        "afq4" | "4" | "4bit" | "q4" => Ok(AfqBits::Four),
        "afq6" | "6" | "6bit" | "q6" => Ok(AfqBits::Six),
        "afq8" | "8" | "8bit" | "q8" => Ok(AfqBits::Eight),
        other => anyhow::bail!(
            "unsupported MLX AFQ --isq value `{other}` (expected afq2, afq3, afq4, afq6, or afq8)"
        ),
    }
}

/// Export a canonical BF16 checkpoint directory to a vision-preserving MLX AFQ safetensors
/// checkpoint directory.
async fn run_mlx_export(model_type: &QuantizeModelType) -> Result<()> {
    let model_id = get_model_id(model_type).to_string();
    let isq = get_isq_values(model_type);
    if isq.len() != 1 {
        anyhow::bail!(
            "MLX AFQ export takes exactly one --isq value (`afq2`, `afq4`, `afq8`, etc.), got {isq:?}"
        );
    }
    let bits = parse_mlx_afq_bits(&isq[0])?;
    let vision_policy = get_vision_policy(model_type);
    let src = PathBuf::from(&model_id);
    if !src.is_dir() {
        anyhow::bail!(
            "MLX AFQ export requires a local canonical BF16 checkpoint directory, got `{model_id}`"
        );
    }
    let dst = get_output_path(model_type).clone();
    let cfg = MlxAfqExportConfig {
        bits,
        group_size: AfqGroupSize::Med,
        vision_policy,
        ..Default::default()
    };
    info!(
        "Exporting `{}` to MLX AFQ ({}-bit, group_size=64, vision_policy={vision_policy}) -> `{}`",
        src.display(),
        bits as usize,
        dst.display()
    );
    let report = tokio::task::spawn_blocking(move || export_mlx_afq(&src, &dst, &cfg))
        .await
        .map_err(|e| anyhow::anyhow!("MLX AFQ export task failed: {e}"))?
        .map_err(|e| anyhow::anyhow!("MLX AFQ export failed: {e}"))?;
    info!(
        "MLX AFQ export complete: {} shards, {} tensors ({} quantized modules, {} visual tensors preserved, vision_config={})",
        report.shards_written,
        report.total_output_tensors,
        report.quantized_modules,
        report.vision.output_visual_tensors,
        report.vision.has_vision_config
    );
    Ok(())
}

/// Prompt the user for base model and upload destination to populate the README.
fn prompt_readme_details(default_model_id: &str) -> (String, Option<String>) {
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();

    // Ask for base model
    eprintln!();
    eprint!("Base model for the README (press Enter for '{default_model_id}'): ",);
    io::stderr().flush().ok();
    let base_model = lines
        .next()
        .and_then(|l| l.ok())
        .map(|l| l.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| default_model_id.to_string());

    // Ask for upload destination
    eprint!("HF repo where this will be uploaded (e.g. 'user/model-UQFF', press Enter to skip): ");
    io::stderr().flush().ok();
    let repo_id = lines
        .next()
        .and_then(|l| l.ok())
        .map(|l| l.trim().to_string())
        .filter(|s| !s.is_empty());

    eprintln!();
    (base_model, repo_id)
}

/// Generate a README.md model card in the UQFF output directory.
fn generate_model_card(
    output_dir: &Path,
    base_model: &str,
    repo_id: Option<&str>,
    is_multimodal: bool,
) -> Result<()> {
    // Scan the output directory for .uqff files and group by prefix
    let mut groups: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
    for entry in std::fs::read_dir(output_dir)? {
        let entry = entry?;
        if entry.file_type()?.is_file() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("uqff") {
                let stem = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or_default();
                // Group shards: strip trailing numeric suffix (e.g., "q4k-0" -> "q4k")
                let key = if let Some((pre, suf)) = stem.rsplit_once('-') {
                    if suf.chars().all(|c| c.is_ascii_digit()) {
                        pre.to_string()
                    } else {
                        stem.to_string()
                    }
                } else {
                    stem.to_string()
                };
                groups.entry(key).or_default().push(path);
            }
        }
    }

    if groups.is_empty() {
        warn!("No .uqff files found in output directory, skipping README.md generation");
        return Ok(());
    }

    let repo_display = repo_id.unwrap_or("<REPO_ID>");

    let has_afq = groups.keys().any(|k| k.to_lowercase().starts_with("afq"));
    let afq_note = if has_afq {
        "**Note:** AFQ variants are optimized for Apple Silicon / Metal."
    } else {
        ""
    };

    let mut output = format!(
        r#"---
tags:
  - uqff
  - hanzo
base_model: {base_model}
base_model_relation: quantized
---

# `{base_model}`, UQFF quantization

Run with [hanzo](https://github.com/hanzoai/engine). Documentation: [UQFF docs](https://hanzoai.github.io/engine/guides/perf/use-uqff/).

1) **Flexible** 🌀: Multiple quantization formats in *one* file format with *one* framework to run them all.
2) **Reliable** 🔒: Compatibility ensured with *embedded* and *checked* semantic versioning information from day 1.
3) **Easy** 🤗: Download UQFF models *easily* and *quickly* from Hugging Face, or use a local file.
4) **Customizable** 🛠️: Make and publish your own UQFF files in minutes.

## Install

Install [hanzo](https://github.com/hanzoai/engine) ([full guide](https://hanzoai.github.io/engine/guides/install/)):

**Linux/macOS:**
```
curl --proto '=https' --tlsv1.2 -sSf https://raw.githubusercontent.com/hanzoai/engine/master/install.sh | sh
```

**Windows (PowerShell):**
```
irm https://raw.githubusercontent.com/hanzoai/engine/master/install.ps1 | iex
```

## Examples

{afq_note}

|Quantization|Command|
|--|--|
"#
    );

    let model_type_flag = if is_multimodal {
        " multimodal-plain"
    } else {
        ""
    };

    for (prefix, paths) in &groups {
        // Sort shards by numeric suffix
        let mut paths_sorted = paths.clone();
        paths_sorted.sort_by_key(|p| {
            let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or_default();
            if let Some((_, suf)) = stem.rsplit_once('-') {
                suf.parse::<u64>().unwrap_or(u64::MAX)
            } else {
                u64::MAX
            }
        });

        // Use only the first shard file (auto-discovery handles the rest)
        let first_file = paths_sorted[0]
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default();

        let quant_name = prefix.to_uppercase();
        output += &format!(
            "|{quant_name}|`hanzo run -m {repo_display}{model_type_flag} --from-uqff {first_file}`|\n"
        );
    }

    let readme_path = output_dir.join("README.md");
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&readme_path)?;
    file.write_all(output.as_bytes())?;

    info!("Generated model card at `{}`", readme_path.display());
    Ok(())
}

/// Print the hf cli upload command for the user.
fn print_upload_hint(output_dir: &Path, repo_id: Option<&str>, model_id: &str) {
    let repo = if let Some(id) = repo_id {
        id.to_string()
    } else {
        let model_name = Path::new(model_id)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(model_id);
        format!("<YOUR_USERNAME>/{model_name}-UQFF")
    };

    info!("To upload your UQFF to Hugging Face, run:");
    info!(
        "  hf upload {repo} {} --repo-type model --private",
        output_dir.display()
    );
}

/// Convert QuantizeModelType to ModelSelected with write_uqff set.
/// The `output_path` parameter overrides the output from the struct (to support per-ISQ paths).
fn convert_to_model_selected(
    model_type: &QuantizeModelType,
    output_path: PathBuf,
) -> Result<(ModelSelected, bool, Option<Vec<String>>)> {
    match model_type {
        QuantizeModelType::Auto {
            model,
            quantization,
            device,
            multimodal,
            ..
        } => {
            let model_selected = ModelSelected::Run {
                model_id: model.model_id.clone(),
                tokenizer_json: model
                    .tokenizer
                    .as_ref()
                    .map(|p| p.to_string_lossy().to_string()),
                dtype: model.dtype,
                topology: device
                    .topology
                    .as_ref()
                    .map(|p| p.to_string_lossy().to_string()),
                organization: quantization.isq_organization,
                write_uqff: Some(output_path),
                from_uqff: None,
                imatrix: quantization.imatrix.clone(),
                calibration_file: quantization.calibration_file.clone(),
                max_edge: multimodal.max_edge,
                max_seq_len: device.max_seq_len,
                max_batch_size: device.max_batch_size,
                max_num_images: multimodal.max_num_images,
                max_image_length: multimodal.max_image_length,
                hf_cache_path: device.hf_cache.clone(),
                matformer_config_path: None,
                matformer_slice_name: None,
            };
            Ok((model_selected, device.cpu, device.device_layers.clone()))
        }

        QuantizeModelType::Text {
            model,
            arch,
            quantization,
            device,
            ..
        } => {
            let model_selected = ModelSelected::Plain {
                model_id: model.model_id.clone(),
                tokenizer_json: model
                    .tokenizer
                    .as_ref()
                    .map(|p| p.to_string_lossy().to_string()),
                arch: arch.clone(),
                dtype: model.dtype,
                topology: device
                    .topology
                    .as_ref()
                    .map(|p| p.to_string_lossy().to_string()),
                organization: quantization.isq_organization,
                write_uqff: Some(output_path),
                from_uqff: None,
                imatrix: quantization.imatrix.clone(),
                calibration_file: quantization.calibration_file.clone(),
                max_seq_len: device.max_seq_len,
                max_batch_size: device.max_batch_size,
                hf_cache_path: device.hf_cache.clone(),
                matformer_config_path: None,
                matformer_slice_name: None,
            };
            Ok((model_selected, device.cpu, device.device_layers.clone()))
        }

        QuantizeModelType::Multimodal {
            model,
            quantization,
            device,
            multimodal,
            ..
        } => {
            let model_selected = ModelSelected::MultimodalPlain {
                model_id: model.model_id.clone(),
                tokenizer_json: model
                    .tokenizer
                    .as_ref()
                    .map(|p| p.to_string_lossy().to_string()),
                arch: None,
                dtype: model.dtype,
                topology: device
                    .topology
                    .as_ref()
                    .map(|p| p.to_string_lossy().to_string()),
                write_uqff: Some(output_path),
                from_uqff: None,
                max_edge: multimodal.max_edge,
                calibration_file: quantization.calibration_file.clone(),
                imatrix: quantization.imatrix.clone(),
                max_seq_len: device.max_seq_len,
                max_batch_size: device.max_batch_size,
                max_num_images: multimodal.max_num_images.unwrap_or(1),
                max_image_length: multimodal.max_image_length.unwrap_or(1024),
                hf_cache_path: device.hf_cache.clone(),
                matformer_config_path: None,
                matformer_slice_name: None,
                organization: quantization.isq_organization,
            };
            Ok((model_selected, device.cpu, device.device_layers.clone()))
        }

        QuantizeModelType::Embedding { model, device, .. } => {
            let model_selected = ModelSelected::Embedding {
                model_id: model.model_id.clone(),
                tokenizer_json: model
                    .tokenizer
                    .as_ref()
                    .map(|p| p.to_string_lossy().to_string()),
                arch: None,
                dtype: model.dtype,
                topology: device
                    .topology
                    .as_ref()
                    .map(|p| p.to_string_lossy().to_string()),
                write_uqff: Some(output_path),
                from_uqff: None,
                hf_cache_path: device.hf_cache.clone(),
            };
            Ok((model_selected, device.cpu, device.device_layers.clone()))
        }

        QuantizeModelType::Zen8Plan { .. } => {
            anyhow::bail!("Zen8Plan is a dry-run budget command and does not load a model")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::args::{
        QuantizeDeviceOptions, QuantizeModelSourceOptions, QuantizeMultimodalOptions,
        QuantizeOutputOptions, QuantizeQuantizationOptions,
    };
    use hanzo_engine::{AutoDeviceMapParams, ModelDType};

    fn auto_with_preset(preset: Option<Zen8QuantPreset>) -> QuantizeModelType {
        QuantizeModelType::Auto {
            model: QuantizeModelSourceOptions {
                model_id: "/tmp/zen8-bf16".to_string(),
                tokenizer: None,
                dtype: ModelDType::Auto,
            },
            quantization: QuantizeQuantizationOptions {
                in_situ_quant: vec!["q4_0".to_string()],
                preset,
                preset_experts: 256,
                isq_organization: None,
                imatrix: None,
                calibration_file: None,
                vision_policy: VisionTensorPolicy::KeepUnquantized,
            },
            device: QuantizeDeviceOptions {
                cpu: true,
                device_layers: None,
                topology: None,
                hf_cache: None,
                max_seq_len: AutoDeviceMapParams::DEFAULT_MAX_SEQ_LEN,
                max_batch_size: AutoDeviceMapParams::DEFAULT_MAX_BATCH_SIZE,
            },
            output: QuantizeOutputOptions {
                format: OutputFormat::Uqff,
                output_path: PathBuf::from("/tmp/out"),
                no_readme: true,
                uqff_base_model: None,
                uqff_repo_id: None,
            },
            multimodal: QuantizeMultimodalOptions::default(),
        }
    }

    #[test]
    fn preset_without_plan_only_fails_closed() {
        for preset in [Zen8QuantPreset::Zen8_4Gb, Zen8QuantPreset::Zen8_8Gb] {
            let mt = auto_with_preset(Some(preset));
            let err = reject_unwired_zen8_preset_execution(&mt)
                .expect_err("live --preset without --plan-only must fail closed");
            let msg = err.to_string();
            assert!(
                msg.contains("not yet wired into ServerBuilder")
                    && msg.contains("--plan-only")
                    && msg.contains("zen8-plan"),
                "unexpected fail-closed message: {msg}"
            );
        }

        // Standard non-preset quantization and Zen8Plan remain allowed.
        assert!(reject_unwired_zen8_preset_execution(&auto_with_preset(None)).is_ok());
        assert!(reject_unwired_zen8_preset_execution(&QuantizeModelType::Zen8Plan {
            preset: Zen8QuantPreset::Zen8_4Gb,
            experts: 256,
            json: false,
        })
        .is_ok());
    }
}
