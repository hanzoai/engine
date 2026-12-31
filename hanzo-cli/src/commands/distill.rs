//! `hanzo distill` — sequence-level distillation: a teacher samples
//! completions for a prompt set, the student LoRA-fine-tunes on them
//! (`hanzo-train`'s run_distill: generate → distill.jsonl → run_sft).

use std::path::PathBuf;

use anyhow::Result;
use hanzo_train::{run_distill, DistillConfig, LoraConfig, TrainingSafeguards};

/// Arguments for `hanzo distill`, as parsed by the CLI.
pub struct DistillRunConfig {
    pub teacher: String,
    pub student: String,
    pub prompts: PathBuf,
    pub max_tokens: usize,
    pub temperature: f64,
    pub lora_rank: usize,
    pub lora_alpha: Option<f64>,
    pub lr: f64,
    pub steps: usize,
    pub batch_size: usize,
    pub out: PathBuf,
    pub seed: u64,
    pub sample_prompt: Option<String>,
    pub target_epochs: Option<f64>,
    pub min_lr_ratio: Option<f64>,
    pub warmup_steps: Option<usize>,
    pub held_out: Option<PathBuf>,
    pub score_every: Option<usize>,
    pub save_best: bool,
    pub early_stop_patience: Option<usize>,
    pub min_train_ce: Option<f64>,
    pub abort_on_bos_collapse: bool,
}

pub fn run_distill_cmd(cfg: DistillRunConfig) -> Result<()> {
    let lora = LoraConfig {
        rank: cfg.lora_rank,
        alpha: cfg.lora_alpha.unwrap_or(2.0 * cfg.lora_rank as f64),
        target_modules: LoraConfig::default_target_modules(),
    };
    let safeguards = TrainingSafeguards {
        target_epochs: cfg.target_epochs,
        min_lr_ratio: cfg.min_lr_ratio,
        warmup_steps: cfg.warmup_steps,
        held_out: cfg.held_out,
        score_every: cfg.score_every,
        save_best: cfg.save_best,
        early_stop_patience: cfg.early_stop_patience,
        min_train_ce: cfg.min_train_ce,
        abort_on_bos_collapse: cfg.abort_on_bos_collapse,
        ..TrainingSafeguards::default()
    };
    let report = run_distill(&DistillConfig {
        teacher: cfg.teacher,
        student: cfg.student,
        prompts: cfg.prompts,
        max_tokens: cfg.max_tokens,
        temperature: cfg.temperature,
        lora,
        lr: cfg.lr,
        steps: cfg.steps,
        batch_size: cfg.batch_size,
        out: cfg.out,
        seed: cfg.seed,
        sample_prompt: cfg.sample_prompt,
        safeguards,
    })?;

    println!(
        "dataset: {} ({} examples)",
        report.dataset.display(),
        report.examples
    );
    println!("adapter: {}", report.sft.adapter.display());
    if let Some(ref best) = report.best_adapter {
        println!(
            "best_adapter: {} (step={:?}, held_out_ce={:?})",
            best.display(),
            report.summary.best_step,
            report.summary.best_held_out_ce
        );
    }
    println!("summary: {}", report.summary_path.display());
    println!(
        "trainable params: {}  steps: {}  final loss: {:.4}",
        report.sft.trainable_params, report.sft.steps, report.sft.final_loss
    );
    if report.summary.early_stopped {
        println!(
            "early_stopped: true  reason: {}",
            report
                .summary
                .early_stop_reason
                .as_deref()
                .unwrap_or("unknown")
        );
    }
    if let Some(sample) = report.sft.sample {
        println!("sample: {sample}");
    }
    Ok(())
}
