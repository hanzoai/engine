// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Multi-model configuration parsing, validation, topological load ordering, and per-model
//! PagedAttention / shared-drafter routing helpers.

use std::collections::{BinaryHeap, HashMap, HashSet};
use std::cmp::Reverse;
use std::path::Path;

use anyhow::{Context, Result};
use hanzo_engine::{ModelDType, ModelSelected, PagedAttentionConfig};

use crate::ple_adapters::PleBankConfig;
use crate::server::{
    base_model_key, order_models_bases_first, switch_linear_adapter_path, BaseModelKey, ModelConfig,
};

/// Top-level multi-model JSON configuration supporting:
/// - New object schema: `{ "ple_bank": { ... }, "default_model_id": "...", "models": [ ... ] }`
/// - Legacy array schema: `[ { "model_id": "...", "model": { ... } }, ... ]`
/// - Legacy map schema: `{ "model-a": { "Plain": { ... } }, ... }`
#[derive(Clone, Debug, serde::Deserialize)]
pub struct MultiModelConfig {
    /// Optional shared `.plebank` mounted ONCE across all models in the server (`0 B` GPU VRAM).
    #[serde(default)]
    pub ple_bank: Option<PleBankConfig>,
    /// Optional default model ID when requests omit `model`.
    #[serde(default)]
    pub default_model_id: Option<String>,
    /// Models to load in this server process.
    pub models: Vec<ModelConfig>,
}

/// Validate a speculative `draft_gamma` value (`1..=16`).
pub fn validate_draft_gamma(gamma: usize) -> Result<usize> {
    let min = hanzo_engine::speculative::SPECULATIVE_DRAFT_K_MIN;
    let max = hanzo_engine::speculative::SPECULATIVE_DRAFT_K_MAX;
    if !(min..=max).contains(&gamma) {
        anyhow::bail!("draft_gamma ({gamma}) must be within {min}..={max}");
    }
    Ok(gamma)
}

/// Returns `true` when `dir` is a local safetensors checkpoint directory containing
/// `config.json` and at least one `*.safetensors` file (or `model.safetensors.index.json`).
pub fn is_local_safetensors_dir(dir: &Path) -> bool {
    if !dir.is_dir() || !dir.join("config.json").is_file() {
        return false;
    }
    if dir.join("model.safetensors.index.json").is_file() {
        return true;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let p = entry.path();
        p.is_file()
            && p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
    })
}

/// Build a draft [`ModelSelected`] from a draft model ID/path and optional GGUF filename:
/// - If `draft_quantized_file` is `Some` (non-empty) -> [`ModelSelected::GGUF`].
/// - If `draft_model` ends with `.gguf` -> [`ModelSelected::GGUF`] (splitting parent dir + filename).
/// - If `draft_model` is a local safetensors directory (`config.json` + `*.safetensors`) -> [`ModelSelected::Plain`].
/// - Otherwise -> [`ModelSelected::GGUF`] (preserves legacy fallback behavior).
pub fn select_draft_model_from_path(
    draft_model: &str,
    draft_quantized_file: Option<&str>,
    max_seq_len: usize,
    max_batch_size: usize,
) -> ModelSelected {
    let explicit_file = draft_quantized_file
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if let Some(quantized_filename) = explicit_file {
        return ModelSelected::GGUF {
            tok_model_id: None,
            quantized_model_id: draft_model.to_string(),
            quantized_filename: quantized_filename.to_string(),
            dtype: ModelDType::Auto,
            topology: None,
            rope_yarn_factor: None,
            max_seq_len,
            max_batch_size,
        };
    }

    let path = Path::new(draft_model);
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        let dir = path
            .parent()
            .map(|d| {
                if d.as_os_str().is_empty() {
                    ".".to_string()
                } else {
                    d.to_string_lossy().to_string()
                }
            })
            .unwrap_or_else(|| ".".to_string());
        let file = path
            .file_name()
            .map(|f| f.to_string_lossy().to_string())
            .unwrap_or_else(|| draft_model.to_string());
        return ModelSelected::GGUF {
            tok_model_id: None,
            quantized_model_id: dir,
            quantized_filename: file,
            dtype: ModelDType::Auto,
            topology: None,
            rope_yarn_factor: None,
            max_seq_len,
            max_batch_size,
        };
    }

    if is_local_safetensors_dir(path) {
        return ModelSelected::Plain {
            model_id: draft_model.to_string(),
            tokenizer_json: None,
            arch: None,
            dtype: ModelDType::Auto,
            topology: None,
            organization: None,
            write_uqff: None,
            from_uqff: None,
            imatrix: None,
            calibration_file: None,
            max_seq_len,
            max_batch_size,
            hf_cache_path: None,
            matformer_config_path: None,
            matformer_slice_name: None,
        };
    }

    ModelSelected::GGUF {
        tok_model_id: None,
        quantized_model_id: draft_model.to_string(),
        quantized_filename: String::new(),
        dtype: ModelDType::Auto,
        topology: None,
        rope_yarn_factor: None,
        max_seq_len,
        max_batch_size,
    }
}

#[derive(Clone, serde::Deserialize)]
struct LegacyMapModelConfigParsed {
    #[serde(flatten)]
    model: ModelSelected,
    #[serde(default)]
    alias: Option<String>,
    #[serde(default)]
    chat_template: Option<String>,
    #[serde(default)]
    jinja_explicit: Option<String>,
    #[serde(default)]
    num_device_layers: Option<Vec<String>>,
    #[serde(default)]
    in_situ_quant: Option<String>,
    #[serde(default)]
    revision: Option<String>,
    #[serde(default)]
    draft_model_id: Option<String>,
    #[serde(default)]
    draft_model_path: Option<String>,
    #[serde(default)]
    draft_gamma: Option<usize>,
}

/// Parse a multi-model JSON configuration from:
/// 1. Legacy JSON array: `[ { "model_id": ..., "model": ... }, ... ]`
/// 2. New top-level JSON object: `{ "ple_bank": { ... }, "default_model_id": ..., "models": [ ... ] }`
/// 3. Legacy map-keyed JSON object: `{ "model-a": { "Plain": ... }, ... }`
///
/// Always validates `ple_bank`, `default_model_id`, `draft_gamma`, and `draft_model_id` graphs
/// fail-closed before returning.
pub fn parse_multi_model_config_json(raw: &str) -> Result<MultiModelConfig> {
    let value: serde_json::Value =
        serde_json::from_str(raw).context("Failed to parse multi-model JSON config")?;

    let config = match &value {
        serde_json::Value::Array(_) => {
            let models: Vec<ModelConfig> = serde_json::from_value(value)
                .context("Failed to parse multi-model JSON array config")?;
            MultiModelConfig {
                ple_bank: None,
                default_model_id: None,
                models,
            }
        }
        serde_json::Value::Object(map) if map.contains_key("models") => {
            serde_json::from_value::<MultiModelConfig>(value)
                .context("Failed to parse multi-model JSON object config")?
        }
        serde_json::Value::Object(_) => {
            let map_parsed: indexmap::IndexMap<String, LegacyMapModelConfigParsed> =
                serde_json::from_value(value)
                    .context("Failed to parse legacy map-keyed multi-model JSON config")?;
            let models = map_parsed
                .into_iter()
                .map(|(model_id, parsed)| ModelConfig {
                    model_id,
                    alias: parsed.alias,
                    model: parsed.model,
                    chat_template: parsed.chat_template,
                    jinja_explicit: parsed.jinja_explicit,
                    num_device_layers: parsed.num_device_layers,
                    in_situ_quant: parsed.in_situ_quant,
                    revision: parsed.revision,
                    draft_model_id: parsed.draft_model_id,
                    draft_model_path: parsed.draft_model_path,
                    draft_gamma: parsed.draft_gamma,
                })
                .collect();
            MultiModelConfig {
                ple_bank: None,
                default_model_id: None,
                models,
            }
        }
        _ => anyhow::bail!(
            "Multi-model JSON config must be either a JSON array of model entries or an object with \"models\""
        ),
    };

    validate_multi_model_config(&config)?;
    Ok(config)
}

/// Validate a complete [`MultiModelConfig`] (models, `draft_model_id` graph, `draft_gamma`,
/// `default_model_id`, and optional `ple_bank`).
pub fn validate_multi_model_config(config: &MultiModelConfig) -> Result<()> {
    if let Some(ref ple) = config.ple_bank {
        ple.validate()?;
    }
    validate_multi_model_configs(&config.models)?;
    if let Some(ref default_id) = config.default_model_id {
        let found = config.models.iter().any(|m| {
            m.model_id == *default_id || m.alias.as_deref() == Some(default_id.as_str())
        });
        if !found {
            anyhow::bail!(
                "default_model_id '{default_id}' does not match any model_id or alias in models"
            );
        }
    }
    Ok(())
}

/// Validate a slice of [`ModelConfig`]s fail-closed:
/// - Non-empty list.
/// - No duplicate config IDs or aliases.
/// - Every `draft_gamma` is within `1..=16`.
/// - No empty/whitespace `draft_model_path`.
/// - No model specifies both `draft_model_id` and `draft_model_path`.
/// - Dependent SwitchLinear/CompressedDelta adapter entries cannot declare a drafter (they attach
///   onto their base pipeline rather than running an independent pipeline).
/// - Every `draft_model_id` resolves to an existing non-adapter model in the same config.
/// - No self-drafting or cyclic `draft_model_id` chains.
pub fn validate_multi_model_configs(models: &[ModelConfig]) -> Result<()> {
    if models.is_empty() {
        anyhow::bail!("No models configured for multi-model mode");
    }

    let mut id_to_idx: HashMap<&str, usize> = HashMap::new();
    for (idx, m) in models.iter().enumerate() {
        if m.model_id.trim().is_empty() {
            anyhow::bail!("models[{idx}].model_id must be non-empty");
        }
        if let Some(prev) = id_to_idx.insert(m.model_id.as_str(), idx) {
            anyhow::bail!(
                "Duplicate model_id '{}' in multi-model config (indices {prev} and {idx})",
                m.model_id
            );
        }
        if let Some(ref alias) = m.alias {
            if alias != &m.model_id {
                if let Some(prev) = id_to_idx.insert(alias.as_str(), idx) {
                    anyhow::bail!(
                        "Duplicate model alias '{alias}' in multi-model config (indices {prev} and {idx})"
                    );
                }
            }
        }
    }

    let base_keys: HashSet<BaseModelKey> = models
        .iter()
        .filter(|m| switch_linear_adapter_path(&m.model).is_none())
        .filter_map(|m| base_model_key(&m.model))
        .collect();
    let is_dependent_adapter = |m: &ModelConfig| -> bool {
        switch_linear_adapter_path(&m.model).is_some()
            && base_model_key(&m.model).is_some_and(|k| base_keys.contains(&k))
    };

    let mut draft_edges: Vec<Option<usize>> = vec![None; models.len()];
    for (idx, m) in models.iter().enumerate() {
        if let Some(gamma) = m.draft_gamma {
            validate_draft_gamma(gamma)?;
        }
        if let Some(ref path) = m.draft_model_path {
            if path.trim().is_empty() {
                anyhow::bail!("model '{}' has empty draft_model_path", m.model_id);
            }
        }
        if m.draft_model_id.is_some() && m.draft_model_path.is_some() {
            anyhow::bail!(
                "model '{}' cannot specify both draft_model_id and draft_model_path",
                m.model_id
            );
        }
        if is_dependent_adapter(m)
            && (m.draft_model_id.is_some() || m.draft_model_path.is_some())
        {
            anyhow::bail!(
                "adapter-only entry '{}' shares its base pipeline and cannot configure draft_model_id/draft_model_path; configure the drafter on the base model",
                m.model_id
            );
        }
        if let Some(ref draft_id) = m.draft_model_id {
            let trimmed = draft_id.trim();
            if trimmed.is_empty() {
                anyhow::bail!("model '{}' has empty draft_model_id", m.model_id);
            }
            let Some(&target_idx) = id_to_idx.get(trimmed) else {
                anyhow::bail!(
                    "model '{}' references unknown draft_model_id '{}'",
                    m.model_id,
                    draft_id
                );
            };
            if target_idx == idx {
                anyhow::bail!(
                    "model '{}' cannot reference itself as draft_model_id '{}'",
                    m.model_id,
                    draft_id
                );
            }
            if is_dependent_adapter(&models[target_idx]) {
                anyhow::bail!(
                    "model '{}' cannot use adapter-only entry '{}' as draft_model_id; reference a standalone base model",
                    m.model_id,
                    draft_id
                );
            }
            draft_edges[idx] = Some(target_idx);
        }
    }

    // Cycle detection across draft_model_id edges (0 = unvisited, 1 = visiting, 2 = done).
    let mut state = vec![0u8; models.len()];
    for start in 0..models.len() {
        if state[start] != 0 {
            continue;
        }
        let mut cur = start;
        let mut path = Vec::new();
        while state[cur] == 0 {
            state[cur] = 1;
            path.push(cur);
            match draft_edges[cur] {
                Some(next) if state[next] == 1 => {
                    anyhow::bail!(
                        "cyclic draft_model_id dependency detected involving '{}' -> '{}'",
                        models[cur].model_id,
                        models[next].model_id
                    );
                }
                Some(next) if state[next] == 0 => {
                    cur = next;
                }
                _ => break,
            }
        }
        for node in path {
            state[node] = 2;
        }
    }

    Ok(())
}

/// Collect the canonical set of identifiers (`model_id` and `alias`) for every model that is
/// referenced as another model's `draft_model_id`.
pub fn collect_shared_drafter_ids(models: &[ModelConfig]) -> HashSet<String> {
    let referenced: HashSet<&str> = models
        .iter()
        .filter_map(|m| m.draft_model_id.as_deref().map(str::trim))
        .filter(|s| !s.is_empty())
        .collect();
    let mut shared = HashSet::new();
    for m in models {
        let is_referenced = referenced.contains(m.model_id.as_str())
            || m.alias.as_deref().is_some_and(|a| referenced.contains(a));
        if is_referenced {
            shared.insert(m.model_id.clone());
            if let Some(ref alias) = m.alias {
                shared.insert(alias.clone());
            }
        }
    }
    shared
}

/// Resolve the per-model [`PagedAttentionConfig`] in multi-model mode:
/// - Any model acting as a shared speculative drafter (`shared_drafter_ids`) MUST load with
///   `None` (non-PagedAttention eager KV/hybrid cache) so `DraftModelProposer::forward`
///   (`paged_attn_meta: None`) runs safely without a PagedAttention catch-22.
/// - Non-drafter target models keep `base_cache_config` (PagedAttention enabled when configured).
pub fn cache_config_for_model(
    model_config: &ModelConfig,
    shared_drafter_ids: &HashSet<String>,
    base_cache_config: Option<PagedAttentionConfig>,
) -> Option<PagedAttentionConfig> {
    let is_shared_drafter = shared_drafter_ids.contains(&model_config.model_id)
        || model_config
            .alias
            .as_deref()
            .is_some_and(|a| shared_drafter_ids.contains(a));
    if is_shared_drafter {
        None
    } else {
        base_cache_config
    }
}

/// Topologically orders models for loading so that:
/// 1. Every model referenced by another model's `draft_model_id` loads BEFORE its targets.
/// 2. Unadapted base models load BEFORE any SwitchLinear/CompressedDelta adapter sharing the same
///    [`BaseModelKey`].
/// 3. Relative declaration order is preserved whenever there is no dependency edge.
pub(crate) fn order_models_for_load(models: Vec<ModelConfig>) -> Result<Vec<ModelConfig>> {
    validate_multi_model_configs(&models)?;
    let bases_first = order_models_bases_first(models);
    let n = bases_first.len();
    let mut id_to_idx: HashMap<&str, usize> = HashMap::new();
    for (idx, m) in bases_first.iter().enumerate() {
        id_to_idx.insert(m.model_id.as_str(), idx);
        if let Some(ref alias) = m.alias {
            id_to_idx.insert(alias.as_str(), idx);
        }
    }

    let mut indegree = vec![0usize; n];
    let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (idx, m) in bases_first.iter().enumerate() {
        if let Some(ref draft_id) = m.draft_model_id {
            if let Some(&dep_idx) = id_to_idx.get(draft_id.trim()) {
                dependents[dep_idx].push(idx);
                indegree[idx] += 1;
            }
        }
    }

    let mut ready: BinaryHeap<Reverse<usize>> = BinaryHeap::new();
    for (idx, &deg) in indegree.iter().enumerate() {
        if deg == 0 {
            ready.push(Reverse(idx));
        }
    }

    let mut order = Vec::with_capacity(n);
    while let Some(Reverse(idx)) = ready.pop() {
        order.push(idx);
        for &next in &dependents[idx] {
            indegree[next] -= 1;
            if indegree[next] == 0 {
                ready.push(Reverse(next));
            }
        }
    }
    if order.len() != n {
        anyhow::bail!("cyclic draft_model_id dependency prevented topological load ordering");
    }

    let mut slots: Vec<Option<ModelConfig>> = bases_first.into_iter().map(Some).collect();
    let ordered = order
        .into_iter()
        .map(|i| slots[i].take().expect("each model emitted once"))
        .collect();
    Ok(order_models_bases_first(ordered))
}
