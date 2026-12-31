//! Pure-Rust distillation: sequence-level (`teacher sample -> SFT`) and logit-level
//! (`KL(p_teacher || p_student) + optional CE + optional STE QAT + PGD Frobenius trust region`).
//!
//! When `mode == DistillMode::LogitKl` and `teacher == student`, runs in **zero-extra-VRAM
//! self-teacher mode**: the frozen 16-bit BF16 base weights produce exact detached teacher
//! logits via `student.forward_base_logits(...)` while the LoRA + STE QAT forward trains
//! against them (ideal for Zen 6 / Zen 7 `PTQ1_0` / `AFQ2` QAT recovery and KL-anchored
//! alignment).

use std::{
    fmt,
    fs::{self, File},
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    str::FromStr,
    time::Instant,
};

use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::client::{create_lora_training_client, SuffixScore, TrainingClient};
use crate::data::{load_jsonl, Example};
use crate::device::{
    format_device, format_dtype, select_training_device_and_dtype, TrainDType, TrainDevice,
};
use crate::provenance::sha256_file_streaming;
use crate::run::{run_sft, SftConfig, SftReport};
use crate::safeguards::{
    ensure_positive_lr, plan_training_steps, scheduled_lr, swap_dir_atomic, write_json_0644,
    BestAdapterMeta, DistillSummary, EvalDecision, EvalSnapshot, EvalTracker, TrainingSafeguards,
    BEST_ADAPTER_META_FILENAME, DISTILL_SUMMARY_FILENAME,
};
use crate::types::{AdamParams, LoraConfig, ModelInput, SamplingParams};

mod suffix;

/// Distillation algorithm mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DistillMode {
    /// Teacher samples completions -> student LoRA SFT.
    #[default]
    Sequence,
    /// Token-level forward KL(p_teacher || p_student) (+ optional CE, STE QAT, PGD trust region).
    LogitKl,
}

impl DistillMode {
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "sequence" | "seq" | "sft" => Ok(Self::Sequence),
            "logit-kl" | "logit_kl" | "kl" | "qat" => Ok(Self::LogitKl),
            _ => anyhow::bail!("invalid distill mode `{s}` (expected one of: sequence, logit-kl)"),
        }
    }
}

impl FromStr for DistillMode {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl fmt::Display for DistillMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sequence => write!(f, "sequence"),
            Self::LogitKl => write!(f, "logit-kl"),
        }
    }
}

/// Configuration for a distillation run.
#[derive(Clone, Debug)]
pub struct DistillConfig {
    /// Teacher model: a Hugging Face repo id or a local directory.
    pub teacher: String,
    /// Student model to fine-tune. When equal to `teacher` in `LogitKl` mode, runs with
    /// zero extra base-model VRAM using `student.forward_base_logits`.
    pub student: String,
    /// Prompt or `{prompt, completion}` JSONL dataset.
    pub prompts: PathBuf,
    /// Sequence-level vs token-level logit KL distillation.
    pub mode: DistillMode,
    /// Teacher generation length per prompt (used when `prompts` lacks `completion`).
    pub max_tokens: usize,
    /// Teacher sampling temperature (0 = greedy).
    pub temperature: f64,
    /// Weight on forward KL divergence `KL(p_teacher || p_student)` in `LogitKl` mode.
    pub kl_beta: f64,
    /// Weight on ground-truth CE loss in `LogitKl` mode (`0.0` = pure KL QAT recovery).
    pub ce_weight: f64,
    /// Softmax temperature `T` used in `T^2 * KL(p_t(T) || p_s(T))`.
    pub kl_temperature: f64,
    /// Student LoRA + optional STE QAT shape.
    pub lora: LoraConfig,
    pub lr: f64,
    pub steps: usize,
    pub batch_size: usize,
    /// Output directory: gets `distill.jsonl` (if generated), `adapter/`, optional
    /// `best_adapter/`, and `distill_summary.json` (`0644`).
    pub out: PathBuf,
    /// Run half of the steps on states from lower layers rounded to 4 bits in groups of this many
    /// weights (64 for MLX, 32 for GGUF), through upper layers with noise of the size of that
    /// rounding. Needs `lora.min_layer`.
    pub round_group: Option<usize>,
    /// Rows that are scored and never trained.
    pub held: Option<PathBuf>,
    /// Score all rows every so many steps and keep the adapter of that step in
    /// `out/step-N/adapter` (0 = score before and after only).
    pub score_every: usize,
    /// Skip the initial pre-training full-corpus score (default `false` for backward compat).
    pub skip_initial_score: bool,
    /// When `> 0`, deterministically score a stratified subset of this many train rows
    /// (seeded by `seed`, balanced across categories/indices) while still scoring 100% of `held`.
    /// `0` scores every train row (default for backward compat).
    pub score_train_sample: usize,
    /// Number of active tokens projected through `lm_head` + CE/KL loss per micro-chunk
    /// (`0` defaults to [`crate::DEFAULT_HEAD_CHUNK_TOKENS`] = 64).
    pub head_chunk_tokens: usize,
    /// Optional path to also export dense FP32 weight deltas (`scale * B @ A`) for `hanzo-packager fuse-delta`.
    pub export_delta: Option<PathBuf>,
    pub seed: u64,
    /// After training, greedy-sample the student for this prompt (smoke check).
    pub sample_prompt: Option<String>,
    /// Execution device preference (`Auto` -> CUDA -> Metal -> ROCm -> CPU).
    pub device: TrainDevice,
    /// Working dtype preference (`Auto` -> BF16 on GPU, F32 on CPU).
    pub dtype: TrainDType,
    /// Opt-in training safeguards (epoch step planning, cosine LR floor,
    /// held-out early stopping, best-adapter tracking, BOS collapse guard).
    pub safeguards: TrainingSafeguards,
}

/// What a finished distillation produced.
#[derive(Clone, Debug)]
pub struct DistillReport {
    /// The `{prompt, completion}` dataset used for training.
    pub dataset: PathBuf,
    pub examples: usize,
    /// The student fine-tune / KL-QAT summary.
    pub sft: SftReport,
    /// Path to `<out>/distill_summary.json` (`0644`).
    pub summary_path: PathBuf,
    /// Compact end-of-run summary (also written to `summary_path`).
    pub summary: DistillSummary,
    /// Winning best-adapter directory (`<out>/best_adapter/`), when `--save-best` produced one.
    pub best_adapter: Option<PathBuf>,
    /// Scores of the training rows before and after, one per kind of lower layers (exact, rounded).
    /// Empty when the lower layers are trained too.
    pub train_scores: Vec<Vec<SuffixScore>>,
    /// The same for the rows that were never trained.
    pub held_scores: Vec<Vec<SuffixScore>>,
}

#[derive(Deserialize)]
struct PromptLine {
    prompt: String,
    #[serde(default)]
    completion: Option<String>,
}

/// Load a `{"prompt": ...}` JSONL prompt set.
pub fn load_prompts(path: impl AsRef<Path>) -> anyhow::Result<Vec<String>> {
    let reader = BufReader::new(File::open(path.as_ref())?);
    let mut prompts = Vec::new();
    for (idx, line) in reader.lines().enumerate() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed: PromptLine = serde_json::from_str(trimmed)
            .map_err(|e| anyhow::anyhow!("prompts line {}: {e}", idx + 1))?;
        prompts.push(parsed.prompt);
    }
    anyhow::ensure!(
        !prompts.is_empty(),
        "prompt set `{}` is empty",
        path.as_ref().display()
    );
    Ok(prompts)
}

/// Returns `true` if every non-empty line in `path` already carries a non-empty `completion`.
fn has_precomputed_completions(path: impl AsRef<Path>) -> anyhow::Result<bool> {
    let reader = BufReader::new(File::open(path.as_ref())?);
    let mut saw_any = false;
    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        saw_any = true;
        let parsed: PromptLine = serde_json::from_str(trimmed)?;
        match parsed.completion {
            Some(c) if !c.is_empty() => {}
            _ => return Ok(false),
        }
    }
    Ok(saw_any)
}

/// Write examples as `{prompt, completion}` JSONL.
pub fn write_examples(path: impl AsRef<Path>, examples: &[Example]) -> anyhow::Result<()> {
    if let Some(parent) = path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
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
    if let Some(ref held_out) = cfg.safeguards.held_out.as_ref().or(cfg.held.as_ref()) {
        File::open(held_out).map_err(|e| {
            anyhow::anyhow!(
                "failed to open --held-out dataset `{}`: {e}",
                held_out.display()
            )
        })?;
    }
    Ok(())
}

/// Generate `{prompt, completion}` examples using `teacher` for every prompt in `prompts`.
fn sample_teacher_dataset(
    teacher: &TrainingClient,
    prompts: &[String],
    max_tokens: usize,
    temperature: f64,
    seed: u64,
    out_path: &Path,
) -> anyhow::Result<usize> {
    let mut examples = Vec::with_capacity(prompts.len());
    for (i, prompt) in prompts.iter().enumerate() {
        let params = SamplingParams {
            max_tokens,
            temperature,
            seed: seed.wrapping_add(i as u64),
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
            use_kl: false,
            open: false,
            category: None,
        });
    }
    anyhow::ensure!(
        !examples.is_empty(),
        "teacher produced no non-empty completions"
    );
    write_examples(out_path, &examples)?;
    Ok(examples.len())
}

/// Run token-level logit KL distillation (+ optional CE, STE QAT, and PGD trust region)
/// using caller-supplied `student` and optional separate `teacher` (`None` => self-teacher
/// using `student.forward_base_logits` with zero extra base-model VRAM).
pub fn run_logit_kl_with_clients(
    mut student: TrainingClient,
    teacher: Option<&TrainingClient>,
    dataset_path: &Path,
    cfg: &DistillConfig,
) -> anyhow::Result<DistillReport> {
    validate_distill_config(cfg)?;
    let trainable_params = student.num_trainable_params();
    student.set_dataset_sha256(sha256_file_streaming(dataset_path)?);

    let dataset = load_jsonl(
        dataset_path,
        student.tokenizer(),
        student.bos_token_id(),
        student.eos_token_id(),
    )?;
    let num_examples = dataset.len();
    let step_plan = plan_training_steps(
        num_examples,
        cfg.batch_size,
        cfg.steps,
        cfg.safeguards.target_epochs,
    )?;
    let planned_steps = step_plan.steps;

    let held_out_path = cfg
        .safeguards
        .held_out
        .as_deref()
        .or(cfg.held.as_deref());
    let held_dataset = match held_out_path {
        Some(path) => Some(load_jsonl(
            path,
            student.tokenizer(),
            student.bos_token_id(),
            student.eos_token_id(),
        )?),
        None => None,
    };
    let score_every = if held_dataset.is_some() {
        let explicit = cfg.safeguards.score_every.unwrap_or(cfg.score_every);
        if explicit > 0 {
            explicit
        } else {
            planned_steps.max(1)
        }
    } else {
        0
    };

    tracing::info!(
        examples = num_examples,
        planned_steps,
        trainable_params,
        qat = %cfg.lora.qat.mode,
        kl_beta = cfg.kl_beta,
        ce_weight = cfg.ce_weight,
        kl_temperature = cfg.kl_temperature,
        self_teacher = teacher.is_none(),
        "starting pure-Rust logit-KL distillation"
    );

    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let mut order: Vec<usize> = (0..dataset.len()).collect();
    order.shuffle(&mut rng);
    let mut cursor = 0usize;

    const METAL_SYNC_EVERY: usize = 16;
    let mut loss_history = Vec::with_capacity(planned_steps);
    let mut window_ce: Vec<f64> = Vec::new();
    let mut window_loss: Vec<f64> = Vec::new();
    let mut tokens_processed = 0usize;
    let mut skipped_steps = 0usize;
    let mut tracker = EvalTracker::from_safeguards(&cfg.safeguards);
    let best_dir = cfg
        .safeguards
        .best_adapter_dir
        .clone()
        .unwrap_or_else(|| cfg.out.join("best_adapter"));
    let mut saved_best: Option<PathBuf> = None;
    let mut steps_completed = 0usize;

    student.device().synchronize()?;
    let loop_start = Instant::now();
    for step in 1..=planned_steps {
        let mut batch = Vec::with_capacity(cfg.batch_size);
        while batch.len() < cfg.batch_size {
            if cursor >= order.len() {
                order.shuffle(&mut rng);
                cursor = 0;
            }
            batch.push(dataset[order[cursor]].clone());
            cursor += 1;
        }

        let lr = scheduled_lr(
            cfg.lr,
            step,
            planned_steps,
            cfg.safeguards.min_lr_ratio,
            cfg.safeguards.warmup_steps,
        );
        let adam = AdamParams {
            lr,
            ..AdamParams::default()
        };

        let out = student.forward_backward_kl_chunked(
            &batch,
            teacher,
            cfg.ce_weight,
            cfg.kl_beta,
            cfg.kl_temperature,
            cfg.head_chunk_tokens,
        )?;
        if !student.guarded_optim_step(out.loss, adam)? {
            skipped_steps += 1;
            tracing::warn!(
                step,
                loss = out.loss,
                ce = out.metrics.get("ce").copied().unwrap_or(0.0),
                kl = out.metrics.get("kl").copied().unwrap_or(0.0),
                skipped_steps,
                "non-finite loss or gradient; zeroed grads and skipped optimizer step"
            );
            continue;
        }
        steps_completed = step;
        if student.is_metal() && step % METAL_SYNC_EVERY == 0 {
            student.device().synchronize()?;
        }
        loss_history.push(out.loss);
        window_loss.push(f64::from(out.loss));
        if cfg.ce_weight > 0.0 {
            if let Some(&ce) = out.metrics.get("ce") {
                window_ce.push(f64::from(ce));
            }
        }
        tokens_processed += out.num_tokens;
        tracing::info!(
            step,
            lr,
            loss = out.loss,
            ce = out.metrics.get("ce").copied().unwrap_or(0.0),
            kl = out.metrics.get("kl").copied().unwrap_or(0.0),
            tokens = out.num_tokens,
            "logit-kl step"
        );

        if let Some(ref held_data) = held_dataset {
            if score_every > 0 && (step % score_every == 0 || step == planned_steps) {
                let train_ce = if !window_ce.is_empty() {
                    window_ce.iter().sum::<f64>() / window_ce.len() as f64
                } else if !window_loss.is_empty() {
                    window_loss.iter().sum::<f64>() / window_loss.len() as f64
                } else {
                    f64::from(out.loss)
                };
                window_ce.clear();
                window_loss.clear();

                let eval = student.eval_held_out_chunked(held_data, cfg.head_chunk_tokens)?;
                let snap = EvalSnapshot {
                    step,
                    train_ce,
                    held_out_ce: eval.held_out_ce,
                    held_out_top1: eval.held_out_top1,
                    held_out_exact: eval.held_out_exact,
                    bos_top_token_share: eval.bos_report.bos_top_token_share,
                    bos_collapse_detected: eval.bos_report.bos_collapse_detected,
                    bos_top_token: eval.bos_report.top_token_text.clone(),
                };
                let decision = tracker.record(snap);
                if cfg.safeguards.save_best && decision.is_new_best {
                    let staging = best_dir.with_extension("staging");
                    let _ = fs::remove_dir_all(&staging);
                    student.save_weights_with_receipt(&staging, None, None)?;
                    let meta = BestAdapterMeta {
                        step,
                        held_out_ce: eval.held_out_ce,
                        train_ce,
                        held_out_top1: eval.held_out_top1,
                        held_out_exact: eval.held_out_exact,
                    };
                    write_json_0644(staging.join(BEST_ADAPTER_META_FILENAME), &meta)?;
                    swap_dir_atomic(&staging, &best_dir, step)?;
                    saved_best = Some(best_dir.clone());
                }
                if let EvalDecision {
                    stop_reason: Some(reason),
                    ..
                } = decision
                {
                    tracing::warn!(step, reason = %reason, "logit-kl early stopping triggered");
                    break;
                }
            }
        }
    }
    student.device().synchronize()?;
    let elapsed_secs = loop_start.elapsed().as_secs_f64();
    let final_train_ce = if !window_ce.is_empty() {
        Some(window_ce.iter().sum::<f64>() / window_ce.len() as f64)
    } else if !window_loss.is_empty() {
        Some(window_loss.iter().sum::<f64>() / window_loss.len() as f64)
    } else {
        tracker
            .eval_history()
            .last()
            .map(|e| e.train_ce)
            .or_else(|| loss_history.last().map(|&l| f64::from(l)))
    };
    let summary = tracker.into_summary(steps_completed, final_train_ce);
    finish(
        student,
        cfg,
        Trained {
            dataset: dataset_path.to_path_buf(),
            examples: num_examples,
            steps_completed,
            history: loss_history,
            tokens: tokens_processed,
            elapsed_secs,
            summary,
            best_adapter: saved_best,
        },
    )
}

/// What a training loop leaves behind.
pub(super) struct Trained {
    pub dataset: PathBuf,
    pub examples: usize,
    pub steps_completed: usize,
    pub history: Vec<f32>,
    pub tokens: usize,
    pub elapsed_secs: f64,
    pub summary: DistillSummary,
    pub best_adapter: Option<PathBuf>,
}

/// Saves the adapter (with canonical provenance receipt), writes `distill_summary.json` (`0644`),
/// exports optional dense delta, samples once if asked to, and returns [`DistillReport`].
pub(super) fn finish(
    student: TrainingClient,
    cfg: &DistillConfig,
    trained: Trained,
) -> anyhow::Result<DistillReport> {
    let (steps_per_sec, tokens_per_sec) =
        SftReport::throughput(trained.steps_completed, trained.tokens, trained.elapsed_secs);
    let initial_loss = trained.history.first().copied();
    let final_loss = trained.history.last().copied().unwrap_or(0.0);

    let (adapter, receipt) =
        student.save_weights_with_receipt(cfg.out.join("adapter"), None, None)?;
    if let Some(delta_path) = &cfg.export_delta {
        let written = student.save_dense_delta(delta_path)?;
        tracing::info!(delta = %written.display(), "exported dense FP32 delta safetensors");
    }
    let summary_path = cfg
        .safeguards
        .summary_path
        .clone()
        .unwrap_or_else(|| cfg.out.join(DISTILL_SUMMARY_FILENAME));
    write_json_0644(&summary_path, &trained.summary)?;

    let sample = match &cfg.sample_prompt {
        None => None,
        Some(prompt) => {
            let sampled = student.sample(
                &ModelInput::from_ints(student.encode_prompt(prompt)?),
                &SamplingParams {
                    max_tokens: 64,
                    temperature: 0.0,
                    ..SamplingParams::default()
                },
            )?;
            Some(student.decode(&sampled)?)
        }
    };

    Ok(DistillReport {
        dataset: trained.dataset,
        examples: trained.examples,
        sft: SftReport {
            adapter,
            trainable_params: student.num_trainable_params(),
            steps: trained.steps_completed,
            tokens_processed: trained.tokens,
            elapsed_secs: trained.elapsed_secs,
            steps_per_sec,
            tokens_per_sec,
            device: format_device(student.device()),
            dtype: format_dtype(student.dtype()).to_string(),
            initial_loss,
            final_loss,
            loss_history: trained.history,
            receipt,
            sample,
            best_adapter: trained.best_adapter.clone(),
            summary: Some(trained.summary.clone()),
        },
        summary_path,
        summary: trained.summary,
        best_adapter: trained.best_adapter,
        train_scores: Vec::new(),
        held_scores: Vec::new(),
    })
}

/// Distils a model from its own untrained self. With a frozen prefix and no QAT the lower layers
/// run once per example; otherwise every step runs the whole model.
pub fn run_with_client(
    client: TrainingClient,
    dataset: &Path,
    cfg: &DistillConfig,
) -> anyhow::Result<DistillReport> {
    if client.has_frozen_prefix() {
        return suffix::run(client, dataset, cfg);
    }
    no_split(cfg)?;
    run_logit_kl_with_clients(client, None, dataset, cfg)
}

fn no_split(cfg: &DistillConfig) -> anyhow::Result<()> {
    anyhow::ensure!(
        cfg.round_group.is_none(),
        "--round-group needs one model as teacher and student, --min-layer and no QAT"
    );
    Ok(())
}

/// Run distillation to completion. Blocking; call from a thread that may
/// compute for a while.
pub fn run_distill(cfg: &DistillConfig) -> anyhow::Result<DistillReport> {
    // Fail fast on invalid lr, batch_size, safeguard flags, or unreadable
    // --held-out file BEFORE loading the teacher model.
    validate_distill_config(cfg)?;
    let (device, dtype) = select_training_device_and_dtype(cfg.device, cfg.dtype)?;
    let self_teacher = cfg.teacher == cfg.student;

    match cfg.mode {
        DistillMode::Sequence => {
            let prompts = load_prompts(&cfg.prompts)?;
            tracing::info!(teacher = %cfg.teacher, "loading teacher");
            let teacher = create_lora_training_client(
                &cfg.teacher,
                LoraConfig {
                    rank: 1,
                    alpha: 1.0,
                    target_modules: Vec::new(),
                    ..LoraConfig::default()
                },
                device,
                dtype,
            )?;

            let dataset = cfg.out.join("distill.jsonl");
            let count = sample_teacher_dataset(
                &teacher,
                &prompts,
                cfg.max_tokens,
                cfg.temperature,
                cfg.seed,
                &dataset,
            )?;
            drop(teacher); // free the teacher before the student loads
            tracing::info!(dataset = %dataset.display(), examples = count, "teacher dataset written");

            let summary_path = cfg.out.join(DISTILL_SUMMARY_FILENAME);
            let mut safeguards = cfg.safeguards.clone();
            if safeguards.held_out.is_none() {
                safeguards.held_out = cfg.held.clone();
            }
            if safeguards.score_every.is_none() && cfg.score_every > 0 {
                safeguards.score_every = Some(cfg.score_every);
            }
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
                device: cfg.device,
                dtype: cfg.dtype,
                safeguards,
            })?;

            let summary = sft.summary.clone().unwrap_or(DistillSummary {
                steps_completed: sft.steps,
                early_stopped: false,
                early_stop_reason: None,
                best_step: None,
                best_held_out_ce: None,
                final_train_ce: sft.loss_history.last().map(|&l| f64::from(l)),
                final_held_out_ce: None,
                bos_top_token_share: None,
                bos_collapse_detected: false,
                eval_history: Vec::new(),
            });
            let best_adapter = sft.best_adapter.clone();

            Ok(DistillReport {
                dataset,
                examples: count,
                sft,
                summary_path,
                summary,
                best_adapter,
                train_scores: Vec::new(),
                held_scores: Vec::new(),
            })
        }
        DistillMode::LogitKl => {
            let dataset_path = if has_precomputed_completions(&cfg.prompts)? {
                cfg.prompts.clone()
            } else {
                let prompts = load_prompts(&cfg.prompts)?;
                let teacher_gen = create_lora_training_client(
                    &cfg.teacher,
                    LoraConfig {
                        rank: 1,
                        alpha: 1.0,
                        target_modules: Vec::new(),
                        ..LoraConfig::default()
                    },
                    device.clone(),
                    dtype,
                )?;
                let out_ds = cfg.out.join("distill.jsonl");
                let _ = sample_teacher_dataset(
                    &teacher_gen,
                    &prompts,
                    cfg.max_tokens,
                    cfg.temperature,
                    cfg.seed,
                    &out_ds,
                )?;
                drop(teacher_gen);
                out_ds
            };

            let student =
                create_lora_training_client(&cfg.student, cfg.lora.clone(), device.clone(), dtype)?;
            if self_teacher {
                run_with_client(student, &dataset_path, cfg)
            } else {
                no_split(cfg)?;
                let teacher = create_lora_training_client(
                    &cfg.teacher,
                    LoraConfig {
                        rank: 1,
                        alpha: 1.0,
                        target_modules: Vec::new(),
                        ..LoraConfig::default()
                    },
                    device,
                    dtype,
                )?;
                run_logit_kl_with_clients(student, Some(&teacher), &dataset_path, cfg)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::create_lora_training_client_from_engine;
    use crate::config::ModelConfig;
    use crate::loader::BaseModel;
    use crate::model::Weights;
    use crate::qat::{QatConfig, QatMode};
    use hanzo_ml::{DType, Device, Tensor};
    use std::collections::HashMap;

    #[test]
    fn parse_distill_modes() {
        assert_eq!(
            DistillMode::parse("sequence").unwrap(),
            DistillMode::Sequence
        );
        assert_eq!(
            DistillMode::parse("logit-kl").unwrap(),
            DistillMode::LogitKl
        );
        assert_eq!(DistillMode::parse("qat").unwrap(), DistillMode::LogitKl);
        assert!(DistillMode::parse("invalid").is_err());
    }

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
                use_kl: false,
                open: false,
                category: None,
            },
            Example {
                prompt: "with \"quotes\"\nand newline".into(),
                completion: " spaced ".into(),
                use_kl: true,
                open: false,
                category: Some("identity".into()),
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
            mode: DistillMode::Sequence,
            max_tokens: 16,
            temperature: 0.0,
            kl_beta: 1.0,
            ce_weight: 0.0,
            kl_temperature: 1.0,
            lora: LoraConfig::default(),
            lr: 1e-4,
            steps: 10,
            batch_size: 1,
            out: dir.path().join("out"),
            round_group: None,
            held: None,
            score_every: 0,
            skip_initial_score: false,
            score_train_sample: 0,
            head_chunk_tokens: crate::DEFAULT_HEAD_CHUNK_TOKENS,
            export_delta: None,
            seed: 0,
            sample_prompt: None,
            device: TrainDevice::Auto,
            dtype: TrainDType::Auto,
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

    #[test]
    fn self_teacher_ste_ternary_qat_reduces_kl_against_fp32_base() {
        let dev = Device::Cpu;
        let dtype = DType::F32;
        let cfg = ModelConfig {
            vocab_size: 32,
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 1,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: Some(8),
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            max_position_embeddings: 32,
            tie_word_embeddings: true,
            ..ModelConfig::default()
        };
        let mut m: HashMap<String, Tensor> = HashMap::new();
        m.insert(
            "model.embed_tokens.weight".into(),
            Tensor::randn(0f32, 0.5f32, (cfg.vocab_size, cfg.hidden_size), &dev).unwrap(),
        );
        let mut put = |name: &str, out: usize, inp: usize| {
            m.insert(
                name.to_string(),
                Tensor::randn(0f32, 0.15f32, (out, inp), &dev).unwrap(),
            );
        };
        put("model.layers.0.self_attn.q_proj.weight", 32, 32);
        put("model.layers.0.self_attn.k_proj.weight", 16, 32);
        put("model.layers.0.self_attn.v_proj.weight", 16, 32);
        put("model.layers.0.self_attn.o_proj.weight", 32, 32);
        put("model.layers.0.mlp.gate_proj.weight", 64, 32);
        put("model.layers.0.mlp.up_proj.weight", 64, 32);
        put("model.layers.0.mlp.down_proj.weight", 32, 64);
        // Include Qwen3-style q_norm / k_norm to test that path simultaneously.
        m.insert(
            "model.layers.0.self_attn.q_norm.weight".into(),
            Tensor::ones((8,), dtype, &dev).unwrap(),
        );
        m.insert(
            "model.layers.0.self_attn.k_norm.weight".into(),
            Tensor::ones((8,), dtype, &dev).unwrap(),
        );
        m.insert(
            "model.layers.0.input_layernorm.weight".into(),
            Tensor::ones((32,), dtype, &dev).unwrap(),
        );
        m.insert(
            "model.layers.0.post_attention_layernorm.weight".into(),
            Tensor::ones((32,), dtype, &dev).unwrap(),
        );
        m.insert(
            "model.norm.weight".into(),
            Tensor::ones((32,), dtype, &dev).unwrap(),
        );

        let tok_json = r#"{
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
            "decoder": null,
            "model": {"type": "WordLevel", "vocab": {"<unk>":0,"<bos>":1,"<eos>":2,"a":3,"b":4,"c":5,"d":6,"e":7}, "unk_token": "<unk>"}
        }"#;
        let base = BaseModel {
            config: cfg,
            tokenizer: tok_json.parse().unwrap(),
            weights: Weights::new(m, dtype, dev.clone()),
            bos_token_id: Some(1),
            eos_token_id: Some(2),
            base_model_sha256: "a".repeat(64),
        };
        let lora = LoraConfig {
            rank: 8,
            alpha: 16.0,
            target_modules: LoraConfig::default_target_modules(),
            qat: QatConfig {
                mode: QatMode::TernaryPtq1,
                group_size: 32,
                max_rel_frob: Some(0.25),
                adapted_only: false,
            },
            min_layer: None,
        };
        let student =
            create_lora_training_client_from_engine(base, lora.clone(), dev, dtype).unwrap();

        let dir = tempfile::tempdir().unwrap();
        let ds_path = dir.path().join("qat.jsonl");
        fs::write(
            &ds_path,
            "{\"prompt\": \"a b\", \"completion\": \"c d e\"}\n\
             {\"prompt\": \"a c\", \"completion\": \"d e b\"}\n",
        )
        .unwrap();

        let dcfg = DistillConfig {
            teacher: "in-memory".into(),
            student: "in-memory".into(),
            prompts: ds_path.clone(),
            mode: DistillMode::LogitKl,
            max_tokens: 16,
            temperature: 0.0,
            kl_beta: 1.0,
            ce_weight: 0.0,
            kl_temperature: 1.5,
            lora,
            lr: 2e-2,
            steps: 25,
            batch_size: 2,
            out: dir.path().join("out"),
            round_group: None,
            held: None,
            score_every: 0,
            skip_initial_score: false,
            score_train_sample: 0,
            head_chunk_tokens: crate::DEFAULT_HEAD_CHUNK_TOKENS,
            export_delta: Some(dir.path().join("out/delta_f32.safetensors")),
            seed: 7,
            sample_prompt: None,
            device: TrainDevice::Cpu,
            dtype: TrainDType::F32,
            safeguards: TrainingSafeguards::default(),
        };
        let report = run_logit_kl_with_clients(student, None, &ds_path, &dcfg).unwrap();
        let init = report.sft.initial_loss.unwrap();
        assert!(
            init > 1e-4,
            "ternary quantization should induce non-zero initial KL, got {init}"
        );
        assert!(
            report.sft.final_loss < init * 0.5,
            "STE ternary QAT should recover KL divergence vs FP32 teacher: init={init}, final={}",
            report.sft.final_loss
        );
        assert!(dir
            .path()
            .join("out/adapter/adapter_model.safetensors")
            .exists());
        assert!(dir.path().join("out/delta_f32.safetensors").exists());
        assert!(report.summary_path.exists());
    }

    #[test]
    fn logit_kl_and_suffix_wire_safeguards_best_adapter_and_summary() {
        let dev = Device::Cpu;
        let dtype = DType::F32;
        let base = crate::qwen3_5::tests::moe_base();
        let lora = LoraConfig {
            rank: 4,
            alpha: 8.0,
            target_modules: vec![
                "q_proj".into(),
                "o_proj".into(),
                "gate_proj".into(),
                "up_proj".into(),
                "down_proj".into(),
            ],
            qat: QatConfig::default(),
            min_layer: Some(1),
        };
        let student =
            create_lora_training_client_from_engine(base, lora.clone(), dev, dtype).unwrap();

        let dir = tempfile::tempdir().unwrap();
        let train_path = dir.path().join("train.jsonl");
        let held_path = dir.path().join("held.jsonl");
        fs::write(
            &train_path,
            "{\"prompt\": \"a b\", \"completion\": \"c d e\"}\n\
             {\"prompt\": \"a c\", \"completion\": \"d e b\"}\n",
        )
        .unwrap();
        fs::write(
            &held_path,
            "{\"prompt\": \"a b\", \"completion\": \"c d e\"}\n",
        )
        .unwrap();

        let out_dir = dir.path().join("out_suffix_sg");
        let dcfg = DistillConfig {
            teacher: "in-memory".into(),
            student: "in-memory".into(),
            prompts: train_path.clone(),
            mode: DistillMode::LogitKl,
            max_tokens: 16,
            temperature: 0.0,
            kl_beta: 0.5,
            ce_weight: 1.0,
            kl_temperature: 1.0,
            lora,
            lr: 2e-2,
            steps: 99, // overridden by target_epochs = 4.0 on 2 rows / batch 1 => 8 steps
            batch_size: 1,
            out: out_dir.clone(),
            round_group: None,
            held: Some(held_path.clone()),
            score_every: 4,
            skip_initial_score: true,
            score_train_sample: 0,
            head_chunk_tokens: crate::DEFAULT_HEAD_CHUNK_TOKENS,
            export_delta: None,
            seed: 5,
            sample_prompt: None,
            device: TrainDevice::Cpu,
            dtype: TrainDType::F32,
            safeguards: TrainingSafeguards {
                target_epochs: Some(4.0),
                min_lr_ratio: Some(0.1),
                warmup_steps: Some(2),
                held_out: Some(held_path),
                score_every: Some(4),
                save_best: true,
                early_stop_patience: Some(5),
                min_train_ce: None,
                abort_on_bos_collapse: false,
                best_adapter_dir: None,
                summary_path: None,
            },
        };
        let report = run_with_client(student, &train_path, &dcfg).unwrap();
        assert_eq!(report.sft.steps, 8);
        assert!(report.summary_path.exists());
        assert_eq!(
            report.best_adapter.as_deref(),
            Some(out_dir.join("best_adapter").as_path())
        );
        assert!(out_dir
            .join("best_adapter")
            .join(BEST_ADAPTER_META_FILENAME)
            .exists());
        assert!(out_dir
            .join("adapter")
            .join(crate::PROVENANCE_RECEIPT_FILENAME)
            .exists());
        // BLOCKER #2: both intermediate step 4 AND final step 8 are recorded in eval_history,
        // without creating a duplicate step-8/adapter directory.
        assert_eq!(report.summary.eval_history.len(), 2);
        assert_eq!(report.summary.eval_history[0].step, 4);
        assert_eq!(report.summary.eval_history[1].step, 8);
        assert!(out_dir.join("step-4/adapter/adapter_model.safetensors").exists());
        assert!(!out_dir.join("step-8").exists());

        // BLOCKER #3: provenance receipt carries the exact dataset file SHA-256 and full loss_curve.
        let expected_sha = sha256_file_streaming(&train_path).unwrap();
        let receipt =
            crate::TrainingProvenanceReceipt::read_from_dir(out_dir.join("adapter")).unwrap();
        assert_eq!(receipt.dataset_sha256.as_deref(), Some(expected_sha.as_str()));
        assert_ne!(
            receipt.dataset_sha256.as_deref(),
            Some("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
        );
        assert_eq!(receipt.loss_curve.len(), 8);
    }

    #[test]
    fn held_out_with_zero_score_every_still_runs_final_eval_and_saves_best_in_logit_kl_and_suffix()
    {
        let dev = Device::Cpu;
        let dtype = DType::F32;
        let dir = tempfile::tempdir().unwrap();
        let train_path = dir.path().join("train.jsonl");
        let held_path = dir.path().join("held.jsonl");
        fs::write(
            &train_path,
            "{\"prompt\": \"a b\", \"completion\": \"c d e\"}\n\
             {\"prompt\": \"a c\", \"completion\": \"d e b\"}\n",
        )
        .unwrap();
        fs::write(
            &held_path,
            "{\"prompt\": \"a b\", \"completion\": \"c d e\"}\n",
        )
        .unwrap();
        let expected_sha = sha256_file_streaming(&train_path).unwrap();

        // 1. Suffix path with score_every = 0 (unset), --held-out + --save-best.
        let lora_suffix = LoraConfig {
            rank: 4,
            alpha: 8.0,
            target_modules: vec!["q_proj".into(), "o_proj".into(), "gate_proj".into()],
            qat: QatConfig::default(),
            min_layer: Some(1),
        };
        let suffix_client = create_lora_training_client_from_engine(
            crate::qwen3_5::tests::moe_base(),
            lora_suffix.clone(),
            dev.clone(),
            dtype,
        )
        .unwrap();
        let out_suffix = dir.path().join("out_suffix_default_eval");
        let cfg_suffix = DistillConfig {
            teacher: "in-memory".into(),
            student: "in-memory".into(),
            prompts: train_path.clone(),
            mode: DistillMode::LogitKl,
            max_tokens: 16,
            temperature: 0.0,
            kl_beta: 0.5,
            ce_weight: 1.0,
            kl_temperature: 1.0,
            lora: lora_suffix,
            lr: 2e-2,
            steps: 4,
            batch_size: 2,
            out: out_suffix.clone(),
            round_group: None,
            held: Some(held_path.clone()),
            score_every: 0,
            skip_initial_score: true,
            score_train_sample: 0,
            head_chunk_tokens: crate::DEFAULT_HEAD_CHUNK_TOKENS,
            export_delta: None,
            seed: 9,
            sample_prompt: None,
            device: TrainDevice::Cpu,
            dtype: TrainDType::F32,
            safeguards: TrainingSafeguards {
                held_out: Some(held_path.clone()),
                score_every: None,
                save_best: true,
                ..TrainingSafeguards::default()
            },
        };
        let rep_suffix = run_with_client(suffix_client, &train_path, &cfg_suffix).unwrap();
        assert_eq!(rep_suffix.summary.eval_history.len(), 1);
        assert_eq!(rep_suffix.summary.eval_history[0].step, 4);
        assert_eq!(
            rep_suffix.best_adapter.as_deref(),
            Some(out_suffix.join("best_adapter").as_path())
        );
        assert!(out_suffix
            .join("best_adapter")
            .join(BEST_ADAPTER_META_FILENAME)
            .exists());
        let suffix_receipt =
            crate::TrainingProvenanceReceipt::read_from_dir(out_suffix.join("adapter")).unwrap();
        assert_eq!(
            suffix_receipt.dataset_sha256.as_deref(),
            Some(expected_sha.as_str())
        );
        assert_eq!(suffix_receipt.loss_curve.len(), 4);

        // 2. Non-suffix logit-KL path with score_every = 0 (unset), --held-out + --save-best.
        let lora_full = LoraConfig {
            rank: 4,
            alpha: 8.0,
            target_modules: vec!["q_proj".into(), "o_proj".into(), "gate_proj".into()],
            qat: QatConfig::default(),
            min_layer: None,
        };
        let full_client = create_lora_training_client_from_engine(
            crate::qwen3_5::tests::moe_base(),
            lora_full.clone(),
            dev,
            dtype,
        )
        .unwrap();
        let out_full = dir.path().join("out_full_default_eval");
        let cfg_full = DistillConfig {
            lora: lora_full,
            out: out_full.clone(),
            ..cfg_suffix
        };
        let rep_full =
            run_logit_kl_with_clients(full_client, None, &train_path, &cfg_full).unwrap();
        assert_eq!(rep_full.summary.eval_history.len(), 1);
        assert_eq!(rep_full.summary.eval_history[0].step, 4);
        assert_eq!(
            rep_full.best_adapter.as_deref(),
            Some(out_full.join("best_adapter").as_path())
        );
        assert!(out_full
            .join("best_adapter")
            .join(BEST_ADAPTER_META_FILENAME)
            .exists());
        let full_receipt =
            crate::TrainingProvenanceReceipt::read_from_dir(out_full.join("adapter")).unwrap();
        assert_eq!(
            full_receipt.dataset_sha256.as_deref(),
            Some(expected_sha.as_str())
        );
        assert_eq!(full_receipt.loss_curve.len(), 4);
    }

    #[test]
    fn suffix_bos_collapse_aborts_and_preserves_healthy_best_adapter() {
        let dev = Device::Cpu;
        let dtype = DType::F32;

        // Build a 2-layer standard model whose lm_head strongly biases EOS (token id 2) on every
        // hidden state, simulating immediate-EOS BOS collapse on held-out answers whose targets
        // start with non-EOS tokens (3, 4, 5).
        let cfg = ModelConfig {
            vocab_size: 16,
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: Some(2),
            head_dim: Some(8),
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            max_position_embeddings: 32,
            tie_word_embeddings: false,
            ..ModelConfig::default()
        };
        let mut m: HashMap<String, Tensor> = HashMap::new();
        m.insert(
            "model.embed_tokens.weight".into(),
            Tensor::ones((cfg.vocab_size, cfg.hidden_size), dtype, &dev).unwrap(),
        );
        for l in 0..2 {
            let p = format!("model.layers.{l}");
            for (name, out, inp) in [
                ("self_attn.q_proj.weight", 16, 16),
                ("self_attn.k_proj.weight", 16, 16),
                ("self_attn.v_proj.weight", 16, 16),
                ("self_attn.o_proj.weight", 16, 16),
                ("mlp.gate_proj.weight", 32, 16),
                ("mlp.up_proj.weight", 32, 16),
                ("mlp.down_proj.weight", 16, 32),
            ] {
                m.insert(
                    format!("{p}.{name}"),
                    Tensor::zeros((out, inp), dtype, &dev).unwrap(),
                );
            }
            m.insert(
                format!("{p}.input_layernorm.weight"),
                Tensor::ones((16,), dtype, &dev).unwrap(),
            );
            m.insert(
                format!("{p}.post_attention_layernorm.weight"),
                Tensor::ones((16,), dtype, &dev).unwrap(),
            );
        }
        m.insert(
            "model.norm.weight".into(),
            Tensor::ones((16,), dtype, &dev).unwrap(),
        );
        // lm_head row 2 (<eos>) is +10.0 across all dims; all other rows are 0.0.
        // Because all layer projections are 0, residual preserves embed (+1.0), so lm_head
        // guarantees argmax == 2 (<eos>) on every single held-out prompt!
        let mut lm_head = vec![0.0f32; cfg.vocab_size * cfg.hidden_size];
        for j in 0..cfg.hidden_size {
            lm_head[2 * cfg.hidden_size + j] = 10.0;
        }
        m.insert(
            "lm_head.weight".into(),
            Tensor::from_vec(lm_head, (cfg.vocab_size, cfg.hidden_size), &dev).unwrap(),
        );

        let tok_json = r#"{
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
            "decoder": null,
            "model": {"type": "WordLevel", "vocab": {"<unk>":0,"<bos>":1,"<eos>":2,"a":3,"b":4,"c":5,"d":6,"e":7}, "unk_token": "<unk>"}
        }"#;
        let base = BaseModel {
            config: cfg,
            tokenizer: tok_json.parse().unwrap(),
            weights: Weights::new(m, dtype, dev.clone()),
            bos_token_id: Some(1),
            eos_token_id: Some(2),
            base_model_sha256: "c".repeat(64),
        };
        let lora = LoraConfig {
            rank: 2,
            alpha: 4.0,
            target_modules: vec!["q_proj".into(), "o_proj".into()],
            qat: QatConfig::default(),
            min_layer: Some(1),
        };
        let client =
            create_lora_training_client_from_engine(base, lora.clone(), dev, dtype).unwrap();

        let dir = tempfile::tempdir().unwrap();
        let train_path = dir.path().join("train.jsonl");
        let held_path = dir.path().join("held.jsonl");
        fs::write(
            &train_path,
            "{\"prompt\": \"a b\", \"completion\": \"c d\"}\n\
             {\"prompt\": \"b c\", \"completion\": \"d e\"}\n",
        )
        .unwrap();
        fs::write(
            &held_path,
            "{\"prompt\": \"a b\", \"completion\": \"c d\"}\n\
             {\"prompt\": \"b c\", \"completion\": \"d e\"}\n\
             {\"prompt\": \"c d\", \"completion\": \"e a\"}\n",
        )
        .unwrap();

        // Pre-populate a healthy best_adapter/ sentinel to prove collapse never overwrites it.
        let out_dir = dir.path().join("out_collapse");
        let best_dir = out_dir.join("best_adapter");
        fs::create_dir_all(&best_dir).unwrap();
        let sentinel = best_dir.join("healthy_sentinel.txt");
        fs::write(&sentinel, "healthy-checkpoint").unwrap();

        let dcfg = DistillConfig {
            teacher: "in-memory".into(),
            student: "in-memory".into(),
            prompts: train_path.clone(),
            mode: DistillMode::LogitKl,
            max_tokens: 16,
            temperature: 0.0,
            kl_beta: 0.0,
            ce_weight: 1.0,
            kl_temperature: 1.0,
            lora,
            lr: 1e-6, // tiny lr so lm_head EOS bias stays dominant at step 1
            steps: 5,
            batch_size: 1,
            out: out_dir.clone(),
            round_group: None,
            held: Some(held_path.clone()),
            score_every: 1,
            skip_initial_score: true,
            score_train_sample: 0,
            head_chunk_tokens: crate::DEFAULT_HEAD_CHUNK_TOKENS,
            export_delta: None,
            seed: 3,
            sample_prompt: None,
            device: TrainDevice::Cpu,
            dtype: TrainDType::F32,
            safeguards: TrainingSafeguards {
                held_out: Some(held_path),
                score_every: Some(1),
                save_best: true,
                abort_on_bos_collapse: true,
                best_adapter_dir: Some(best_dir.clone()),
                ..TrainingSafeguards::default()
            },
        };
        let report = run_with_client(client, &train_path, &dcfg).unwrap();
        assert!(
            report.summary.early_stopped,
            "BOS/immediate-EOS collapse must trigger early stopping in suffix mode"
        );
        assert!(
            report.summary.bos_collapse_detected,
            "summary must record real bos_collapse_detected=true"
        );
        assert_eq!(report.sft.steps, 1, "must abort at first collapsed eval step");
        assert!(
            report
                .summary
                .early_stop_reason
                .as_deref()
                .unwrap_or("")
                .contains("bos_collapse"),
            "unexpected early_stop_reason: {:?}",
            report.summary.early_stop_reason
        );
        assert!(
            sentinel.exists()
                && fs::read_to_string(&sentinel).unwrap() == "healthy-checkpoint",
            "BOS-collapsed step must NOT overwrite prior healthy best_adapter/"
        );
        assert!(
            report.best_adapter.is_none(),
            "collapsed run must not report a newly saved best_adapter"
        );
    }
}
