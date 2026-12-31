//! `hanzo distill` — pure-Rust distillation: sequence-level (`sample -> SFT`) or
//! token-level logit KL (`KL(p_teacher || p_student)` + optional STE QAT + PGD trust region),
//! with opt-in training safeguards (epoch planning, cosine LR floor, held-out early stopping,
//! best-adapter tracking, and BOS collapse guard).

use std::path::PathBuf;

use anyhow::Result;
use hanzo_train::{
    run_distill, DistillConfig, DistillMode, LoraConfig, QatConfig, QatMode, TrainDType,
    TrainDevice, TrainingSafeguards,
};

/// Arguments for `hanzo distill`, as parsed by the CLI.
pub struct DistillRunConfig {
    pub teacher: String,
    pub student: String,
    pub prompts: PathBuf,
    pub mode: DistillMode,
    pub qat: QatMode,
    pub qat_group_size: usize,
    pub kl_beta: f64,
    pub ce_weight: f64,
    pub kl_temperature: f64,
    pub max_rel_frob: Option<f64>,
    pub qat_adapted_only: bool,
    pub target_modules: Option<Vec<String>>,
    pub min_layer: Option<usize>,
    pub max_tokens: usize,
    pub temperature: f64,
    pub lora_rank: usize,
    pub lora_alpha: Option<f64>,
    pub lr: f64,
    pub steps: usize,
    pub batch_size: usize,
    pub out: PathBuf,
    pub round_group: Option<usize>,
    pub skip_initial_score: bool,
    pub score_train_sample: usize,
    pub head_chunk_tokens: usize,
    pub export_delta: Option<PathBuf>,
    pub seed: u64,
    pub sample_prompt: Option<String>,
    pub device: TrainDevice,
    pub dtype: TrainDType,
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
        target_modules: cfg
            .target_modules
            .filter(|v| !v.is_empty())
            .unwrap_or_else(LoraConfig::default_target_modules),
        qat: QatConfig {
            mode: cfg.qat,
            group_size: cfg.qat_group_size,
            max_rel_frob: cfg.max_rel_frob,
            adapted_only: cfg.qat_adapted_only,
        },
        min_layer: cfg.min_layer,
    };
    let safeguards = TrainingSafeguards {
        target_epochs: cfg.target_epochs,
        min_lr_ratio: cfg.min_lr_ratio,
        warmup_steps: cfg.warmup_steps,
        held_out: cfg.held_out.clone(),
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
        mode: cfg.mode,
        max_tokens: cfg.max_tokens,
        temperature: cfg.temperature,
        kl_beta: cfg.kl_beta,
        ce_weight: cfg.ce_weight,
        kl_temperature: cfg.kl_temperature,
        lora,
        lr: cfg.lr,
        steps: cfg.steps,
        batch_size: cfg.batch_size,
        out: cfg.out,
        round_group: cfg.round_group,
        held: cfg.held_out,
        score_every: cfg.score_every.unwrap_or(0),
        skip_initial_score: cfg.skip_initial_score,
        score_train_sample: cfg.score_train_sample,
        head_chunk_tokens: cfg.head_chunk_tokens,
        export_delta: cfg.export_delta,
        seed: cfg.seed,
        sample_prompt: cfg.sample_prompt,
        device: cfg.device,
        dtype: cfg.dtype,
        safeguards,
    })?;

    println!(
        "mode: {}  qat: {}  dataset: {} ({} examples)",
        cfg.mode,
        cfg.qat,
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
        "device: {}  dtype: {}  trainable params: {}  steps: {}  loss: {:.4} -> {:.4}",
        report.sft.device,
        report.sft.dtype,
        report.sft.trainable_params,
        report.sft.steps,
        report.sft.initial_loss.unwrap_or(report.sft.final_loss),
        report.sft.final_loss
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
    let sets = [
        ("trained", &report.train_scores),
        ("held out", &report.held_scores),
    ];
    for (set, scores) in sets {
        for (when, kinds) in ["before", "after"].iter().zip(scores) {
            for (layers, s) in ["exact", "rounded"].iter().zip(kinds) {
                println!(
                    "{set} {when}, {layers} lower layers: {}/{} word for word, top-1 {:.4}, CE {:.4}, state shift {:.3}",
                    s.exact_rows, s.rows, s.top1_rate, s.ce, s.state_shift
                );
            }
        }
    }
    if let Some(sample) = report.sft.sample {
        println!("sample: {sample}");
    }
    Ok(())
}
