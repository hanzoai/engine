//! Sequence-level distillation: a teacher model samples completions for a
//! prompt set, and the student LoRA-fine-tunes on the teacher's outputs.
//!
//! Pure composition of the existing primitives — teacher `sample` →
//! `{prompt, completion}` JSONL artifact (kept for inspection) → [`run_sft`].
//! The teacher loads with no adapters (empty `target_modules`), i.e. exactly
//! the base model.

use std::{
    fs::{self, File},
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
};

use serde::Deserialize;

use crate::client::create_lora_training_client;
use crate::data::Example;
use crate::device::{select_training_device_and_dtype, TrainDType, TrainDevice};
use crate::run::{run_sft, SftConfig, SftReport};
use crate::safeguards::{
    ensure_positive_lr, DistillSummary, TrainingSafeguards, DISTILL_SUMMARY_FILENAME,
};
use crate::types::{LoraConfig, ModelInput, SamplingParams};

/// Configuration for a distillation run.
#[derive(Clone, Debug)]
pub struct DistillConfig {
    /// Teacher model: a Hugging Face repo id or a local directory.
    pub teacher: String,
    /// Student model to fine-tune.
    pub student: String,
    /// Prompt set: JSONL of `{"prompt": ...}`.
    pub prompts: PathBuf,
    /// Teacher generation length per prompt.
    pub max_tokens: usize,
    /// Teacher sampling temperature (0 = greedy).
    pub temperature: f64,
    /// Student LoRA shape.
    pub lora: LoraConfig,
    pub lr: f64,
    pub steps: usize,
    pub batch_size: usize,
    /// Output directory: gets `distill.jsonl` (the teacher dataset),
    /// `adapter/` (the trained student adapter), optional `best_adapter/`, and
    /// `distill_summary.json` (`0644`).
    pub out: PathBuf,
    pub seed: u64,
    /// After training, greedy-sample the student for this prompt (smoke check).
    pub sample_prompt: Option<String>,
    /// Opt-in training safeguards (epoch step planning, cosine LR floor,
    /// held-out early stopping, best-adapter tracking, BOS collapse guard).
    pub safeguards: TrainingSafeguards,
}

/// What a finished distillation produced.
#[derive(Clone, Debug)]
pub struct DistillReport {
    /// The teacher-generated `{prompt, completion}` dataset.
    pub dataset: PathBuf,
    pub examples: usize,
    /// The student fine-tune that ran on it.
    pub sft: SftReport,
    /// Path to `<out>/distill_summary.json` (`0644`).
    pub summary_path: PathBuf,
    /// Compact end-of-run summary (also written to `summary_path`).
    pub summary: DistillSummary,
    /// Winning best-adapter directory (`<out>/best_adapter/`), when `--save-best` produced one.
    pub best_adapter: Option<PathBuf>,
}

#[derive(Deserialize)]
struct PromptLine {
    prompt: String,
}

/// Load a `{"prompt": ...}` JSONL prompt set.
pub fn load_prompts(path: impl AsRef<Path>) -> anyhow::Result<Vec<String>> {
    let reader = BufReader::new(File::open(path.as_ref())?);
    let mut prompts = Vec::new();
    for (lineno, line) in reader.lines().enumerate() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed: PromptLine = serde_json::from_str(trimmed)
            .map_err(|e| anyhow::anyhow!("line {}: {e}", lineno + 1))?;
        prompts.push(parsed.prompt);
    }
    anyhow::ensure!(!prompts.is_empty(), "no prompts parsed from prompt set");
    Ok(prompts)
}

/// Write examples as `{prompt, completion}` JSONL.
pub fn write_examples(path: impl AsRef<Path>, examples: &[Example]) -> anyhow::Result<()> {
    if let Some(parent) = path.as_ref().parent() {
        fs::create_dir_all(parent)?;
    }
    let mut file = File::create(path.as_ref())?;
    for ex in examples {
        serde_json::to_writer(&mut file, ex)?;
        file.write_all(b"\n")?;
    }
    Ok(())
}

/// Validate [`DistillConfig`] fail-closed before loading the teacher model.
pub fn validate_distill_config(cfg: &DistillConfig) -> anyhow::Result<()> {
    ensure_positive_lr(cfg.lr)?;
    anyhow::ensure!(
        cfg.batch_size >= 1,
        "batch_size must be >= 1, got {}",
        cfg.batch_size
    );
    cfg.safeguards.validate()?;
    if let Some(ref held_out) = cfg.safeguards.held_out {
        File::open(held_out).map_err(|e| {
            anyhow::anyhow!(
                "failed to open --held-out dataset `{}`: {e}",
                held_out.display()
            )
        })?;
    }
    Ok(())
}

/// Run distillation to completion. Blocking; call from a thread that may
/// compute for a while.
pub fn run_distill(cfg: &DistillConfig) -> anyhow::Result<DistillReport> {
    // Fail fast on invalid lr, batch_size, safeguard flags, or unreadable
    // --held-out file BEFORE loading the teacher model.
    validate_distill_config(cfg)?;
    let prompts = load_prompts(&cfg.prompts)?;

    let (device, dtype) = select_training_device_and_dtype(TrainDevice::Auto, TrainDType::Auto)?;
    // The teacher is the pure base model: no target modules => no adapters.
    tracing::info!(teacher = %cfg.teacher, "loading teacher");
    let teacher = create_lora_training_client(
        &cfg.teacher,
        LoraConfig {
            rank: 1,
            alpha: 1.0,
            target_modules: Vec::new(),
        },
        device,
        dtype,
    )?;

    let mut examples = Vec::with_capacity(prompts.len());
    for (i, prompt) in prompts.iter().enumerate() {
        let params = SamplingParams {
            max_tokens: cfg.max_tokens,
            temperature: cfg.temperature,
            seed: cfg.seed.wrapping_add(i as u64),
            ..SamplingParams::default()
        };
        let tokens = teacher.sample(
            &ModelInput::from_ints(teacher.encode_prompt(prompt)?),
            &params,
        )?;
        let completion = teacher.decode(&tokens)?;
        if completion.trim().is_empty() {
            tracing::warn!(
                prompt_index = i,
                "teacher produced an empty completion; skipping"
            );
            continue;
        }
        tracing::info!(
            prompt_index = i,
            generated_tokens = tokens.len(),
            "teacher completion"
        );
        examples.push(Example {
            prompt: prompt.clone(),
            completion,
        });
    }
    anyhow::ensure!(
        !examples.is_empty(),
        "teacher produced no non-empty completions"
    );
    drop(teacher); // free the teacher before the student loads

    let dataset = cfg.out.join("distill.jsonl");
    write_examples(&dataset, &examples)?;
    tracing::info!(dataset = %dataset.display(), examples = examples.len(), "teacher dataset written");

    let summary_path = cfg.out.join(DISTILL_SUMMARY_FILENAME);
    let mut safeguards = cfg.safeguards.clone();
    if safeguards.best_adapter_dir.is_none() {
        safeguards.best_adapter_dir = Some(cfg.out.join("best_adapter"));
    }
    if safeguards.summary_path.is_none() {
        safeguards.summary_path = Some(summary_path.clone());
    }

    let sft = run_sft(&SftConfig {
        model: cfg.student.clone(),
        data: dataset.clone(),
        lora: cfg.lora.clone(),
        lr: cfg.lr,
        steps: cfg.steps,
        batch_size: cfg.batch_size,
        out: cfg.out.join("adapter"),
        seed: cfg.seed,
        sample_prompt: cfg.sample_prompt.clone(),
        device: TrainDevice::Auto,
        dtype: TrainDType::Auto,
        safeguards,
    })?;

    let summary = sft.summary.clone().unwrap_or(DistillSummary {
        steps_completed: sft.steps,
        early_stopped: false,
        early_stop_reason: None,
        best_step: None,
        best_held_out_ce: None,
        final_train_ce: sft.loss_history.last().map(|&l| l as f64),
        final_held_out_ce: None,
        bos_top_token_share: None,
        bos_collapse_detected: false,
        eval_history: Vec::new(),
    });
    let best_adapter = sft.best_adapter.clone();

    Ok(DistillReport {
        dataset,
        examples: examples.len(),
        sft,
        summary_path,
        summary,
        best_adapter,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompts_parse_and_reject_empty_sets() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("prompts.jsonl");

        fs::write(&path, "{\"prompt\": \"a\"}\n\n{\"prompt\": \"b\"}\n").unwrap();
        assert_eq!(load_prompts(&path).unwrap(), vec!["a", "b"]);

        fs::write(&path, "\n\n").unwrap();
        assert!(load_prompts(&path).is_err());

        fs::write(&path, "{\"nope\": 1}\n").unwrap();
        let err = load_prompts(&path).unwrap_err().to_string();
        assert!(err.contains("line 1"), "{err}");
    }

    #[test]
    fn examples_round_trip_through_jsonl() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested/distill.jsonl");
        let examples = vec![
            Example {
                prompt: "2+2=".into(),
                completion: "4".into(),
            },
            Example {
                prompt: "with \"quotes\"\nand newline".into(),
                completion: " spaced ".into(),
            },
        ];
        write_examples(&path, &examples).unwrap();

        let reader = BufReader::new(File::open(&path).unwrap());
        let back: Vec<Example> = reader
            .lines()
            .map(|l| serde_json::from_str(&l.unwrap()).unwrap())
            .collect();
        assert_eq!(back.len(), 2);
        assert_eq!(back[0].prompt, "2+2=");
        assert_eq!(back[1].prompt, "with \"quotes\"\nand newline");
        assert_eq!(back[1].completion, " spaced ");
    }

    #[test]
    fn validate_distill_config_fails_fast_before_loading_teacher() {
        let dir = tempfile::tempdir().unwrap();
        let prompts = dir.path().join("prompts.jsonl");
        fs::write(&prompts, "{\"prompt\": \"hi\"}\n").unwrap();
        let held_out = dir.path().join("held_out.jsonl");
        fs::write(&held_out, "{\"prompt\": \"hi\", \"completion\": \"ok\"}\n").unwrap();

        let base_cfg = || DistillConfig {
            teacher: "nonexistent/teacher".into(),
            student: "nonexistent/student".into(),
            prompts: prompts.clone(),
            max_tokens: 16,
            temperature: 0.0,
            lora: LoraConfig::default(),
            lr: 1e-4,
            steps: 10,
            batch_size: 1,
            out: dir.path().join("out"),
            seed: 0,
            sample_prompt: None,
            safeguards: TrainingSafeguards {
                held_out: Some(held_out.clone()),
                ..TrainingSafeguards::default()
            },
        };

        assert!(validate_distill_config(&base_cfg()).is_ok());

        let mut bad_lr = base_cfg();
        bad_lr.lr = 0.0;
        assert!(validate_distill_config(&bad_lr).is_err());

        let mut nan_lr = base_cfg();
        nan_lr.lr = f64::NAN;
        assert!(validate_distill_config(&nan_lr).is_err());

        let mut zero_bs = base_cfg();
        zero_bs.batch_size = 0;
        assert!(validate_distill_config(&zero_bs).is_err());

        let mut missing_held = base_cfg();
        missing_held.safeguards.held_out = Some(dir.path().join("does_not_exist.jsonl"));
        assert!(validate_distill_config(&missing_held).is_err());
    }
}
