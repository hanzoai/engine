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

use hanzo_ml::Tensor;
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::client::{create_lora_training_client, TrainingClient};
use crate::data::{load_jsonl, Example};
use crate::device::{
    format_device, format_dtype, select_training_device_and_dtype, TrainDType, TrainDevice,
};
use crate::run::{run_sft, SftConfig, SftReport};
use crate::types::{AdamParams, LoraConfig, ModelInput, SamplingParams};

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
            _ => anyhow::bail!(
                "invalid distill mode `{s}` (expected one of: sequence, logit-kl)"
            ),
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
    /// Output directory: gets `distill.jsonl` (if generated) and `adapter/`.
    pub out: PathBuf,
    /// Optional path to also export dense FP32 weight deltas (`scale * B @ A`) for `hanzo-packager fuse-delta`.
    pub export_delta: Option<PathBuf>,
    pub seed: u64,
    /// After training, greedy-sample the student for this prompt (smoke check).
    pub sample_prompt: Option<String>,
    /// Execution device preference (`Auto` -> CUDA -> Metal -> ROCm -> CPU).
    pub device: TrainDevice,
    /// Working dtype preference (`Auto` -> BF16 on GPU, F32 on CPU).
    pub dtype: TrainDType,
}

/// What a finished distillation produced.
#[derive(Clone, Debug)]
pub struct DistillReport {
    /// The `{prompt, completion}` dataset used for training.
    pub dataset: PathBuf,
    pub examples: usize,
    /// The student fine-tune / KL-QAT summary.
    pub sft: SftReport,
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
        fs::create_dir_all(parent)?;
    }
    let mut file = File::create(path.as_ref())?;
    for ex in examples {
        serde_json::to_writer(&mut file, ex)?;
        file.write_all(b"\n")?;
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
            kl_lock: false,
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
    let trainable_params = student.num_trainable_params();
    let device_str = format_device(student.device());
    let dtype_str = format_dtype(student.dtype()).to_string();

    let dataset = load_jsonl(
        dataset_path,
        student.tokenizer(),
        student.bos_token_id(),
        student.eos_token_id(),
    )?;
    let num_examples = dataset.len();
    tracing::info!(
        examples = num_examples,
        trainable_params,
        qat = %cfg.lora.qat.mode,
        kl_beta = cfg.kl_beta,
        ce_weight = cfg.ce_weight,
        kl_temperature = cfg.kl_temperature,
        self_teacher = teacher.is_none(),
        "starting pure-Rust logit-KL distillation"
    );

    let has_kl_locks = dataset.iter().any(|d| d.kl_lock);
    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let mut ce_indices: Vec<usize> = dataset
        .iter()
        .enumerate()
        .filter(|(_, d)| !d.kl_lock)
        .map(|(i, _)| i)
        .collect();
    let mut kl_indices: Vec<usize> = dataset
        .iter()
        .enumerate()
        .filter(|(_, d)| d.kl_lock)
        .map(|(i, _)| i)
        .collect();
    let mut order: Vec<usize> = (0..dataset.len()).collect();
    order.shuffle(&mut rng);
    ce_indices.shuffle(&mut rng);
    kl_indices.shuffle(&mut rng);
    let mut cursor = 0usize;
    let mut ce_cursor = 0usize;
    let mut kl_cursor = 0usize;

    let adam = AdamParams {
        lr: cfg.lr,
        ..AdamParams::default()
    };

    let mut loss_history = Vec::with_capacity(cfg.steps);
    let mut tokens_processed = 0usize;

    student.device().synchronize()?;
    let loop_start = Instant::now();
    for step in 1..=cfg.steps {
        let mut batch = Vec::with_capacity(cfg.batch_size.max(if has_kl_locks { 2 } else { 1 }));
        if has_kl_locks && !ce_indices.is_empty() && !kl_indices.is_empty() && cfg.batch_size >= 2 {
            // Balanced CE + KL-lock batch so every step updates targets AND preserves base capability.
            let n_ce = cfg.batch_size / 2;
            let n_kl = cfg.batch_size - n_ce;
            for _ in 0..n_ce {
                if ce_cursor >= ce_indices.len() {
                    ce_indices.shuffle(&mut rng);
                    ce_cursor = 0;
                }
                batch.push(dataset[ce_indices[ce_cursor]].clone());
                ce_cursor += 1;
            }
            for _ in 0..n_kl {
                if kl_cursor >= kl_indices.len() {
                    kl_indices.shuffle(&mut rng);
                    kl_cursor = 0;
                }
                batch.push(dataset[kl_indices[kl_cursor]].clone());
                kl_cursor += 1;
            }
        } else {
            while batch.len() < cfg.batch_size {
                if cursor >= order.len() {
                    order.shuffle(&mut rng);
                    cursor = 0;
                }
                batch.push(dataset[order[cursor]].clone());
                cursor += 1;
            }
        }

        let mut t_logits = Vec::with_capacity(batch.len());
        for datum in &batch {
            let n = datum.model_input.len();
            let input = Tensor::from_slice(datum.model_input.to_ints(), (1, n), student.device())?;
            let active_pos: Vec<u32> = datum
                .weights
                .iter()
                .enumerate()
                .filter_map(|(i, &w)| (w > 0.0).then_some(i as u32))
                .collect();
            let logits = if active_pos.is_empty() {
                match teacher {
                    Some(t) => t.forward_logits(&input)?,
                    None => student.forward_base_logits(&input)?,
                }
            } else {
                match teacher {
                    Some(t) => t.forward_logits_at(&input, &active_pos)?,
                    None => student.forward_base_logits_at(&input, &active_pos)?,
                }
            };
            t_logits.push(logits);
        }

        let out = student.forward_backward_kl(
            &batch,
            &t_logits,
            cfg.ce_weight,
            cfg.kl_beta,
            cfg.kl_temperature,
        )?;
        student.optim_step(adam)?;
        loss_history.push(out.loss);
        tokens_processed += out.num_tokens;
        let ce_v = out.metrics.get("ce").copied().unwrap_or(0.0);
        let kl_v = out.metrics.get("kl").copied().unwrap_or(0.0);
        tracing::info!(
            step,
            loss = out.loss,
            ce = ce_v,
            kl = kl_v,
            tokens = out.num_tokens,
            "logit-kl step"
        );
        if step == 1 || step % 10 == 0 || step == cfg.steps {
            let elapsed = loop_start.elapsed().as_secs_f64();
            eprintln!(
                "[hanzo-train logit-kl] step {step}/{} | loss={:.4} ce={:.4} kl={:.4} | tokens={} | {:.1}s ({:.2}s/step)",
                cfg.steps,
                out.loss,
                ce_v,
                kl_v,
                out.num_tokens,
                elapsed,
                elapsed / step as f64
            );
        }
    }
    student.device().synchronize()?;
    let elapsed_secs = loop_start.elapsed().as_secs_f64();
    let (steps_per_sec, tokens_per_sec) =
        SftReport::throughput(cfg.steps, tokens_processed, elapsed_secs);
    let initial_loss = loss_history.first().copied();
    let final_loss = loss_history.last().copied().unwrap_or(0.0);

    let (adapter, receipt) = student.save_weights_with_receipt(cfg.out.join("adapter"), None, None)?;
    if let Some(delta_path) = &cfg.export_delta {
        let written = student.save_dense_delta(delta_path)?;
        tracing::info!(delta = %written.display(), "exported dense FP32 delta safetensors");
    }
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
        dataset: dataset_path.to_path_buf(),
        examples: num_examples,
        sft: SftReport {
            adapter,
            trainable_params,
            steps: cfg.steps,
            tokens_processed,
            elapsed_secs,
            steps_per_sec,
            tokens_per_sec,
            device: device_str,
            dtype: dtype_str,
            initial_loss,
            final_loss,
            loss_history,
            sample,
            receipt,
        },
    })
}

/// Run distillation to completion. Blocking; call from a thread that may
/// compute for a while.
pub fn run_distill(cfg: &DistillConfig) -> anyhow::Result<DistillReport> {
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
            })?;

            Ok(DistillReport {
                dataset,
                examples: count,
                sft,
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

            let student = create_lora_training_client(
                &cfg.student,
                cfg.lora.clone(),
                device.clone(),
                dtype,
            )?;
            if self_teacher {
                run_logit_kl_with_clients(student, None, &dataset_path, cfg)
            } else {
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
    use hanzo_ml::{DType, Device};
    use std::collections::HashMap;

    #[test]
    fn parse_distill_modes() {
        assert_eq!(DistillMode::parse("sequence").unwrap(), DistillMode::Sequence);
        assert_eq!(DistillMode::parse("logit-kl").unwrap(), DistillMode::LogitKl);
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
                kl_lock: false,
            },
            Example {
                prompt: "with \"quotes\"\nand newline".into(),
                completion: " spaced ".into(),
                kl_lock: false,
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
    fn self_teacher_ste_ternary_qat_reduces_kl_against_fp32_base() {
        let dev = Device::Cpu;
        let dtype = DType::F32;
        let cfg = ModelConfig {
            model_type: None,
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
            layer_types: Vec::new(),
            full_attention_interval: None,
            attn_output_gate: false,
            partial_rotary_factor: None,
            rope_parameters: None,
            linear_conv_kernel_dim: None,
            linear_key_head_dim: None,
            linear_num_key_heads: None,
            linear_num_value_heads: None,
            linear_value_head_dim: None,
            num_experts: None,
            num_experts_per_tok: None,
            moe_intermediate_size: None,
            shared_expert_intermediate_size: None,
            norm_topk_prob: None,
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
            base_model_sha256: "0".repeat(64),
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
            export_delta: Some(dir.path().join("out/delta_f32.safetensors")),
            seed: 7,
            sample_prompt: None,
            device: TrainDevice::Cpu,
            dtype: TrainDType::F32,
        };
        let report = run_logit_kl_with_clients(student, None, &ds_path, &dcfg).unwrap();
        let init = report.sft.initial_loss.unwrap();
        assert!(init > 1e-4, "ternary quantization should induce non-zero initial KL, got {init}");
        assert!(
            report.sft.final_loss < init * 0.5,
            "STE ternary QAT should recover KL divergence vs FP32 teacher: init={init}, final={}",
            report.sft.final_loss
        );
        assert!(dir.path().join("out/adapter/adapter_model.safetensors").exists());
        assert!(dir.path().join("out/delta_f32.safetensors").exists());
    }
}
