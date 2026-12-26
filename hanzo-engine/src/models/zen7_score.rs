//! Teacher-forced score of a Zen 7 checkpoint on the answers of a captured teacher cache.
//!
//! The training log shows the loss of single batches. This reads every row once with fixed
//! weights: cross-entropy, top-1 agreement and the first token the model would not pick itself.
//! A row without a miss is a row greedy decoding repeats word for word.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::Parser;
use hanzo_ml::{DType, Device, Tensor, D};
use serde::{Deserialize, Serialize};

use crate::models::quantized_zen7::ModelWeights;
use crate::models::zen7_config::Config as Zen7Config;
use crate::models::zen7_lora::{Adapter, Training};
use crate::models::zen7_qat::{
    forward_example_logits, load_teacher_cache, load_teacher_cache_for_start_layer,
    load_zen7_model_from_layer, select_device, select_dtype, LoadedTeacherExample,
    TeacherCacheManifest,
};

pub const SCORE_SCHEMA: &str = "zen7-qat-score/v1";

#[derive(Parser, Debug, Clone)]
pub struct ScoreArgs {
    /// Checkpoint to score: a BF16, NVFP4 or MLX directory, or a .gguf file.
    #[arg(long)]
    pub model: PathBuf,
    /// PLE GGUF when --model is a split GGUF checkpoint.
    #[arg(long)]
    pub ple_gguf: Option<PathBuf>,
    /// Teacher cache written by `capture-teacher`.
    #[arg(long)]
    pub teacher_cache: PathBuf,
    /// Adapter directory written by `recover`, applied as it was during training.
    #[arg(long)]
    pub adapter: Option<PathBuf>,
    /// Start at this layer from the cached hidden states. Omit to run the whole model from the
    /// tokens; its hidden states are then compared with the cached ones.
    #[arg(long)]
    pub from_hidden_layer: Option<usize>,
    /// Report file (JSON).
    #[arg(long)]
    pub out: PathBuf,
    /// Compute device (`auto`, `metal`, `cuda`, `cpu`).
    #[arg(long, default_value = "auto")]
    pub device: String,
    /// Compute dtype (`auto`, `bf16`, `f16`, `f32`).
    #[arg(long, default_value = "auto")]
    pub dtype: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RowScore {
    pub id: String,
    pub category: String,
    pub kl_lock: bool,
    pub tokens: usize,
    /// Mean cross-entropy over the learned tokens.
    pub ce: f64,
    /// Learned tokens that are the model's own first choice.
    pub top1: usize,
    /// Index of the first learned token that is not.
    pub first_miss: Option<usize>,
    /// `||h - h_cached|| / ||h_cached||` after the cached layer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hidden_rel: Option<f64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Totals {
    pub rows: usize,
    /// Rows without a miss.
    pub exact_rows: usize,
    pub tokens: usize,
    pub top1_rate: f64,
    pub ce: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hidden_rel: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoreReport {
    pub schema_version: String,
    pub model: String,
    pub adapter: Option<String>,
    pub from_hidden_layer: Option<usize>,
    pub trained: Totals,
    pub kl_locked: Totals,
    pub categories: BTreeMap<String, Totals>,
    pub elapsed_secs: f64,
    pub rows: Vec<RowScore>,
}

/// Sums rows; the rates are per token, `hidden_rel` is per row.
pub fn totals<'a>(rows: impl IntoIterator<Item = &'a RowScore>) -> Totals {
    let mut t = Totals::default();
    let (mut top1, mut ce, mut rel, mut rels) = (0usize, 0.0f64, 0.0f64, 0usize);
    for r in rows {
        t.rows += 1;
        t.exact_rows += usize::from(r.first_miss.is_none());
        t.tokens += r.tokens;
        top1 += r.top1;
        ce += r.ce * r.tokens as f64;
        if let Some(h) = r.hidden_rel {
            rel += h;
            rels += 1;
        }
    }
    if t.tokens > 0 {
        t.top1_rate = top1 as f64 / t.tokens as f64;
        t.ce = ce / t.tokens as f64;
    }
    t.hidden_rel = (rels > 0).then(|| rel / rels as f64);
    t
}

/// `||a - b|| / ||b||` in F32.
fn relative_distance(a: &Tensor, b: &Tensor) -> Result<f64> {
    let b = b.to_device(a.device())?.to_dtype(DType::F32)?;
    let diff = (a.to_dtype(DType::F32)? - &b)?;
    let num = diff.sqr()?.sum_all()?.to_scalar::<f32>()? as f64;
    let den = b.sqr()?.sum_all()?.to_scalar::<f32>()? as f64;
    if !(num.is_finite() && den.is_finite() && den > 0.0) {
        bail!("hidden states are not finite or zero (num={num}, den={den})");
    }
    Ok((num / den).sqrt())
}

/// Scores one row. With `compare_layer` the model runs from the tokens and its hidden state after
/// that layer is compared with the cached one.
pub fn score_example(
    model: &ModelWeights,
    ex: &LoadedTeacherExample,
    dev: &Device,
    compare_layer: Option<usize>,
) -> Result<RowScore> {
    let (logits, hidden_rel) = match compare_layer {
        Some(layer) => {
            let ids = Tensor::new(ex.example.ids.as_slice(), dev)?.unsqueeze(0)?;
            let (logits, h) = model.forward_train_capturing_hidden(&ids, layer)?;
            let rel = relative_distance(&h, &ex.load_hidden_state(dev)?)?;
            (logits, Some(rel))
        }
        None => (forward_example_logits(model, ex, dev)?, None),
    };
    let pos = Tensor::new(ex.target_positions.as_slice(), dev)?;
    let picked = logits
        .squeeze(0)?
        .index_select(&pos, 0)?
        .to_dtype(DType::F32)?;
    let want = Tensor::new(ex.target_ids.as_slice(), dev)?;
    let ce = hanzo_nn::loss::cross_entropy(&picked, &want)?.to_scalar::<f32>()? as f64;
    if !ce.is_finite() {
        bail!("row '{}' has a non-finite cross-entropy", ex.meta.id);
    }
    let best = picked.argmax(D::Minus1)?.to_vec1::<u32>()?;
    let hits: Vec<bool> = best
        .iter()
        .zip(&ex.target_ids)
        .map(|(a, b)| a == b)
        .collect();
    Ok(RowScore {
        id: ex.meta.id.clone(),
        category: ex.meta.category.clone(),
        kl_lock: ex.meta.kl_lock,
        tokens: hits.len(),
        ce,
        top1: hits.iter().filter(|h| **h).count(),
        first_miss: hits.iter().position(|h| !h),
        hidden_rel,
    })
}

/// Loads the checkpoint, with the adapter's factors in the layers that `recover` trained.
fn load(args: &ScoreArgs, dev: &Device, dtype: DType, start: usize) -> Result<ModelWeights> {
    let open =
        || load_zen7_model_from_layer(&args.model, args.ple_gguf.as_deref(), dev, dtype, start);
    let Some(dir) = &args.adapter else {
        return Ok(open()?.0);
    };
    let experts = if args.model.is_dir() {
        let raw = fs::read_to_string(args.model.join("config.json"))?;
        serde_json::from_str::<Zen7Config>(&raw)?.text().num_experts
    } else {
        256
    };
    let saved = Adapter::load(dir, dev).with_context(|| format!("read {}", dir.display()))?;
    let has = |suffix: &str| saved.modules.keys().any(|k| k.ends_with(suffix));
    let train = Training::new(saved.spec.clone(), experts, dev.clone())
        .with_linear_attn_out(has("linear_attn.out_proj"))
        .with_moe_gate(has("mlp.gate"));
    let (model, _, _) = train.load(open)?;
    let live = train.adapter();
    if !live.modules.keys().eq(saved.modules.keys()) {
        bail!(
            "adapter has {} modules, the checkpoint takes {}; the names differ",
            saved.modules.len(),
            live.modules.len()
        );
    }
    for (key, f) in &live.modules {
        f.a.set(saved.modules[key].a.as_tensor())?;
        f.b.set(saved.modules[key].b.as_tensor())?;
    }
    Ok(model)
}

pub fn run_score(args: &ScoreArgs) -> Result<()> {
    let t0 = Instant::now();
    let dev = select_device(&args.device)?;
    let dtype = select_dtype(&args.dtype, &dev)?;
    let raw = fs::read_to_string(args.teacher_cache.join("manifest.json"))
        .with_context(|| format!("read the manifest in {}", args.teacher_cache.display()))?;
    let manifest: TeacherCacheManifest = serde_json::from_str(&raw)?;
    let compare_layer = match args.from_hidden_layer {
        Some(_) => None,
        None => manifest.cached_hidden_layer,
    };
    let examples = match args.from_hidden_layer.or(compare_layer.map(|l| l + 1)) {
        Some(start) => load_teacher_cache_for_start_layer(&args.teacher_cache, Some(start))?,
        None => load_teacher_cache(&args.teacher_cache)?,
    };
    let model = load(args, &dev, dtype, args.from_hidden_layer.unwrap_or(0))?;
    eprintln!(
        "[zen7-qat score] {} rows, model={} adapter={:?} start_layer={} compare_layer={:?}, loaded in {:.1}s",
        examples.len(),
        args.model.display(),
        args.adapter,
        model.start_layer(),
        compare_layer,
        t0.elapsed().as_secs_f64()
    );
    let mut rows = Vec::with_capacity(examples.len());
    for ex in &examples {
        rows.push(score_example(&model, ex, &dev, compare_layer)?);
        dev.synchronize()?;
        if rows.len() % 16 == 0 || rows.len() == examples.len() {
            let t = totals(&rows);
            eprintln!(
                "[zen7-qat score] {}/{} exact={} top1={:.4} ce={:.4} ({:.1}s)",
                rows.len(),
                examples.len(),
                t.exact_rows,
                t.top1_rate,
                t.ce,
                t0.elapsed().as_secs_f64()
            );
        }
    }
    let mut by_cat: BTreeMap<String, Vec<&RowScore>> = BTreeMap::new();
    for r in &rows {
        by_cat.entry(r.category.clone()).or_default().push(r);
    }
    let report = ScoreReport {
        schema_version: SCORE_SCHEMA.to_string(),
        model: args.model.display().to_string(),
        adapter: args.adapter.as_ref().map(|a| a.display().to_string()),
        from_hidden_layer: args.from_hidden_layer,
        trained: totals(rows.iter().filter(|r| !r.kl_lock)),
        kl_locked: totals(rows.iter().filter(|r| r.kl_lock)),
        categories: by_cat.into_iter().map(|(c, r)| (c, totals(r))).collect(),
        elapsed_secs: t0.elapsed().as_secs_f64(),
        rows,
    };
    if let Some(parent) = args.out.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    fs::write(&args.out, serde_json::to_string_pretty(&report)?)?;
    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "out": args.out.display().to_string(),
            "trained": report.trained,
            "kl_locked": report.kl_locked,
            "elapsed_secs": report.elapsed_secs,
        }))?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::quantized_zen7::tests::tiny_model;
    use crate::models::zen7_qat::CachedExampleMeta;
    use crate::models::zen7_train::Example;

    fn example(ids: Vec<u32>, prompt_len: usize, hidden: Option<Tensor>) -> LoadedTeacherExample {
        let learned = ids.len() - prompt_len;
        LoadedTeacherExample {
            meta: CachedExampleMeta {
                index: 0,
                id: "row".into(),
                category: "unit".into(),
                prompt: "p".into(),
                completion: "c".into(),
                ids: ids.clone(),
                prompt_len,
                learned_len: learned,
                top_k: 1,
                topk_ids_key: String::new(),
                topk_log_probs_key: String::new(),
                hidden_key: None,
                use_kl: false,
                kl_lock: false,
            },
            target_positions: (prompt_len..ids.len()).map(|t| (t - 1) as u32).collect(),
            target_ids: ids[prompt_len..].to_vec(),
            example: Example {
                learn: (0..ids.len()).map(|i| i >= prompt_len).collect(),
                ids,
            },
            topk_ids: vec![0; learned],
            topk_log_probs: vec![0.0; learned],
            top_k: 1,
            hidden_state: hidden,
            hidden_mmap: None,
            hidden_key: None,
        }
    }

    /// Extends `ids` by the model's own choices.
    fn greedy(model: &ModelWeights, mut ids: Vec<u32>, n: usize) -> Result<Vec<u32>> {
        for _ in 0..n {
            let t = Tensor::new(ids.as_slice(), &Device::Cpu)?.unsqueeze(0)?;
            let logits = model.forward_train(&t)?.squeeze(0)?;
            let best = logits.argmax(D::Minus1)?.to_vec1::<u32>()?;
            ids.push(best[ids.len() - 1]);
        }
        Ok(ids)
    }

    #[test]
    fn a_greedy_answer_has_no_miss_and_a_changed_token_is_found() -> Result<()> {
        let (model, _, _dir) = tiny_model(&Device::Cpu, DType::F32)?;
        let ids = greedy(&model, vec![1, 5, 9], 4)?;
        let own = score_example(&model, &example(ids.clone(), 3, None), &Device::Cpu, None)?;
        assert_eq!((own.tokens, own.top1, own.first_miss), (4, 4, None));

        let mut wrong = ids;
        wrong[5] = (wrong[5] + 1) % 8;
        let miss = score_example(&model, &example(wrong, 3, None), &Device::Cpu, None)?;
        assert_eq!(miss.first_miss, Some(2));
        assert!(miss.ce > own.ce);
        Ok(())
    }

    #[test]
    fn hidden_distance_is_zero_for_the_same_model_and_measures_a_shift() -> Result<()> {
        let (model, _, _dir) = tiny_model(&Device::Cpu, DType::F32)?;
        let ids = vec![1u32, 5, 9, 3, 7];
        let t = Tensor::new(ids.as_slice(), &Device::Cpu)?.unsqueeze(0)?;
        let layer = model.num_layers() - 2;
        let (_, h) = model.forward_train_capturing_hidden(&t, layer)?;
        let same = example(ids.clone(), 3, Some(h.clone()));
        let row = score_example(&model, &same, &Device::Cpu, Some(layer))?;
        assert_eq!(row.hidden_rel, Some(0.0));

        let half = example(ids, 3, Some((h * 0.5)?));
        let row = score_example(&model, &half, &Device::Cpu, Some(layer))?;
        assert!((row.hidden_rel.unwrap() - 1.0).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn totals_weigh_tokens_not_rows() {
        let row = |tokens, top1, ce, first_miss| RowScore {
            id: String::new(),
            category: String::new(),
            kl_lock: false,
            tokens,
            ce,
            top1,
            first_miss,
            hidden_rel: None,
        };
        let t = totals(&[row(30, 30, 0.0, None), row(10, 0, 4.0, Some(0))]);
        assert_eq!((t.rows, t.exact_rows, t.tokens), (2, 1, 40));
        assert!((t.top1_rate - 0.75).abs() < 1e-12 && (t.ce - 1.0).abs() < 1e-12);
        assert_eq!(t.hidden_rel, None);
    }
}
