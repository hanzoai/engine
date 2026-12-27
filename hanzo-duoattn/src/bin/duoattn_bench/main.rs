// Copyright 2026 Hanzo AI Inc.
// SPDX-License-Identifier: Apache-2.0

//! Reproducible HIP-1346 benchmark runner for `hanzoai/engine#52`:
//! Long-context cache selection — retrieval heads vs. streaming heads (DuoAttention, arXiv:2410.10819).
//!
//! Emits machine-readable `results.json` and full research report `README.md` into
//! `docs/research/hip-1346-duoattention/` directly from verified measurements.

#![forbid(unsafe_code)]

mod bench_report;
use bench_report::{render_readme_md, render_results_json};

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use hanzo_duoattn::attention::DualAttentionModel;
use hanzo_duoattn::cache::{DualKvCache, KvDtype};
use hanzo_duoattn::calibrate::{calibrate_model, CalibrationConfig};
use hanzo_duoattn::error::DuoAttnError;
use hanzo_duoattn::model_matrix::{
    evaluate_agent_loop_scorecard, AgentLoopScorecard, HybridModelSpec, MatrixRegime,
    HANZO_LSA_SINK_SIZE, HANZO_LSA_TOP_K, HANZO_LSA_WINDOW_SIZE,
};
use hanzo_duoattn::profile::{escape_json_str, ModelIdentity};
use hanzo_duoattn::workload::{
    build_calibration_dataset, build_five_workloads, evaluate_workload_regime,
    run_cross_model_negative_regime, run_short_context_negative_regime, CorpusEmbedder,
    CrossModelNegativeResult, RepoCorpus, ShortContextNegativeResult, WorkloadRegimeResult,
};

pub(crate) struct CliArgs {
    seed: u64,
    trials: usize,
    repo_root: PathBuf,
    output_dir: PathBuf,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut seed = 1346u64;
    let mut trials = 5usize;
    let mut repo_root = PathBuf::from(".");
    let mut output_dir = PathBuf::from("docs/research/hip-1346-duoattention");

    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--seed" => {
                let v = it.next().ok_or("--seed requires a value")?;
                seed = v
                    .parse()
                    .map_err(|e| format!("invalid --seed '{v}': {e}"))?;
            }
            "--trials" => {
                let v = it.next().ok_or("--trials requires a value")?;
                trials = v
                    .parse()
                    .map_err(|e| format!("invalid --trials '{v}': {e}"))?;
            }
            "--repo-root" => {
                let v = it.next().ok_or("--repo-root requires a value")?;
                repo_root = PathBuf::from(v);
            }
            "--output-dir" => {
                let v = it.next().ok_or("--output-dir requires a value")?;
                output_dir = PathBuf::from(v);
            }
            "--help" | "-h" => {
                println!(
                    "Usage: duoattn-bench [--seed 1346] [--trials 5] [--repo-root .] [--output-dir docs/research/hip-1346-duoattention]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(CliArgs {
        seed,
        trials: trials.max(1),
        repo_root,
        output_dir,
    })
}

struct EnvMetadata {
    cpu_model: String,
    cpu_arch: String,
    os_kernel: String,
    rustc_version: String,
    git_commit: String,
    quantization_format: String,
}

fn collect_env_metadata(repo_root: &Path) -> EnvMetadata {
    let cpu_model = std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("model name"))
                .and_then(|l| l.split(':').nth(1))
                .map(|v| v.trim().to_string())
        })
        .unwrap_or_else(|| "unknown-cpu".to_string());

    let cpu_arch = std::env::consts::ARCH.to_string();
    let os_kernel =
        run_cmd(repo_root, "uname", &["-srm"]).unwrap_or_else(|| std::env::consts::OS.to_string());
    let rustc_version =
        run_cmd(repo_root, "rustc", &["--version"]).unwrap_or_else(|| "unknown".to_string());
    let git_commit = run_cmd(repo_root, "git", &["rev-parse", "--short=12", "HEAD"])
        .unwrap_or_else(|| "unknown".to_string());

    EnvMetadata {
        cpu_model,
        cpu_arch,
        os_kernel,
        rustc_version,
        git_commit,
        quantization_format:
            "FP16 Attention KV + FP32 Recurrent GDN (f32 pure-Rust reference attention kernel)"
                .to_string(),
    }
}

fn run_cmd(cwd: &Path, bin: &str, args: &[&str]) -> Option<String> {
    Command::new(bin)
        .args(args)
        .current_dir(cwd)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
}

struct ParetoPoint {
    retrieval_ratio: f32,
    retrieval_heads: usize,
    total_heads: usize,
    mean_accuracy: f64,
    niah_accuracy: f64,
    code_edit_accuracy: f64,
    mean_cosine_vs_full: f64,
    worst_max_abs_err: f64,
    kv_memory_reduction_x: f64,
}

fn main() {
    if let Err(err) = run_benchmark() {
        eprintln!("duoattn-bench error: {err}");
        std::process::exit(1);
    }
}

fn run_benchmark() -> Result<(), DuoAttnError> {
    let args = parse_args().map_err(DuoAttnError::InvalidConfig)?;
    let env = collect_env_metadata(&args.repo_root);
    let corpus = RepoCorpus::load_from_repo(&args.repo_root)?;

    // Kernel-scale GQA model: 4 attention layers x 8 KV heads (32 total KV heads, 16 Q heads,
    // head_dim=8, d_model=128) with 25% (8/32) true retrieval heads.
    let model_a_id = ModelIdentity::hybrid("hanzo-zen6-model-a@hip1346-cal", 4, 12, 16, 8, 8)?;
    let model_b_id = ModelIdentity::hybrid("hanzo-zen6-model-b@hip1346-cal", 4, 12, 16, 8, 8)?;

    let model_a = DualAttentionModel::from_identity(model_a_id, 0.25)?;
    let model_b = DualAttentionModel::from_identity(model_b_id, 0.25)?;
    let embedder = CorpusEmbedder::new(model_a.d_model(), 16, args.seed);

    // Streaming window parameters for kernel evaluation (seq_len=256, sink=4, window=28 => 32-token streaming budget, 1/8th of L).
    let kernel_seq_len = 256usize;
    let kernel_sink = 4usize;
    let kernel_window = 28usize;
    let target_ratio = 0.25_f32;
    let dtype = KvDtype::F16;

    // 1. Offline Per-Model Calibration on real versioned repo corpus.
    let cal_sequences = build_calibration_dataset(
        &corpus,
        &embedder,
        8,
        kernel_seq_len,
        kernel_sink,
        kernel_window,
        args.seed,
    );
    let cal_cfg = CalibrationConfig {
        sink_tokens: kernel_sink,
        window_tokens: kernel_window,
        retrieval_ratio: target_ratio,
        steps: 240,
        learning_rate: 0.05,
        l1_lambda: 0.035,
        seed: args.seed,
    };

    let cal_report_a = calibrate_model(&model_a, &cal_sequences, &cal_cfg)?;
    let cal_report_b = calibrate_model(&model_b, &cal_sequences, &cal_cfg)?;
    let (cal_precision_a, cal_recall_a) = cal_report_a.diagnostic_precision_recall(&model_a);
    let (cal_precision_b, cal_recall_b) = cal_report_b.diagnostic_precision_recall(&model_b);

    // 2. Build & evaluate all 5 required long-context workloads across the 4 matched regimes.
    let workloads = build_five_workloads(
        &corpus,
        &embedder,
        kernel_seq_len,
        kernel_sink,
        kernel_window,
        args.seed,
    );

    let mut workload_results: Vec<WorkloadRegimeResult> = Vec::new();
    let mut full_refs_by_workload: BTreeMap<String, Vec<Vec<f32>>> = BTreeMap::new();

    // Average timings across `--trials` runs while keeping outputs exact/deterministic.
    // Matched kernel LSA budget: `sink=4, window=28, bucket_size=8, top_k=32` (~14% of middle keys,
    // proportionally matched to `top_k=4096 / 32768 = 12.5%` on 32K GPU context).
    let kernel_lsa_top_k = 32usize;
    for (wl_name, episodes) in &workloads {
        // Regime 1: Full KV baseline.
        let mut full_acc_ms = 0.0_f64;
        let mut full_res_opt = None;
        let mut full_refs = Vec::new();
        for t in 0..args.trials {
            let (res, refs) =
                evaluate_workload_regime(wl_name, &model_a, &embedder, episodes, &[], || {
                    DualKvCache::new_full(model_a.identity(), dtype)
                })?;
            full_acc_ms += res.kernel_wall_ms;
            if t == 0 {
                full_refs = refs;
                full_res_opt = Some(res);
            }
        }
        let mut full_res = full_res_opt.expect("trials >= 1");
        full_res.kernel_wall_ms = full_acc_ms / (args.trials as f64);
        full_refs_by_workload.insert(wl_name.clone(), full_refs.clone());
        workload_results.push(full_res);

        // Regime 2: Existing Hanzo LSA (full resident KV + bucket-centroid top-k sparse attention).
        let mut lsa_acc_ms = 0.0_f64;
        let mut lsa_res_opt = None;
        for t in 0..args.trials {
            let (res, _) = evaluate_workload_regime(
                wl_name,
                &model_a,
                &embedder,
                episodes,
                &full_refs,
                || {
                    DualKvCache::new_lsa_bucket_sparse(
                        model_a.identity(),
                        kernel_sink,
                        kernel_window,
                        hanzo_duoattn::model_matrix::HANZO_LSA_BUCKET_SIZE,
                        kernel_lsa_top_k,
                        dtype,
                    )
                },
            )?;
            lsa_acc_ms += res.kernel_wall_ms;
            if t == 0 {
                lsa_res_opt = Some(res);
            }
        }
        let mut lsa_res = lsa_res_opt.expect("trials >= 1");
        lsa_res.kernel_wall_ms = lsa_acc_ms / (args.trials as f64);
        workload_results.push(lsa_res);

        // Regime 3: Uniform LSA Streaming (100% streaming, sink + window).
        let mut unif_acc_ms = 0.0_f64;
        let mut unif_res_opt = None;
        for t in 0..args.trials {
            let (res, _) = evaluate_workload_regime(
                wl_name,
                &model_a,
                &embedder,
                episodes,
                &full_refs,
                || {
                    DualKvCache::new_uniform_streaming(
                        model_a.identity(),
                        kernel_sink,
                        kernel_window,
                        dtype,
                    )
                },
            )?;
            unif_acc_ms += res.kernel_wall_ms;
            if t == 0 {
                unif_res_opt = Some(res);
            }
        }
        let mut unif_res = unif_res_opt.expect("trials >= 1");
        unif_res.kernel_wall_ms = unif_acc_ms / (args.trials as f64);
        workload_results.push(unif_res);

        // Regime 4: Random Head Selection Control (same 25% budget, no calibration).
        let mut rand_acc_ms = 0.0_f64;
        let mut rand_res_opt = None;
        for t in 0..args.trials {
            let (res, _) = evaluate_workload_regime(
                wl_name,
                &model_a,
                &embedder,
                episodes,
                &full_refs,
                || {
                    DualKvCache::new_random_control(
                        model_a.identity(),
                        kernel_sink,
                        kernel_window,
                        target_ratio,
                        args.seed.wrapping_add(99),
                        dtype,
                    )
                },
            )?;
            rand_acc_ms += res.kernel_wall_ms;
            if t == 0 {
                rand_res_opt = Some(res);
            }
        }
        let mut rand_res = rand_res_opt.expect("trials >= 1");
        rand_res.kernel_wall_ms = rand_acc_ms / (args.trials as f64);
        workload_results.push(rand_res);

        // Regime 5: DuoAttention Calibrated (verified per-model profile).
        let mut duo_acc_ms = 0.0_f64;
        let mut duo_res_opt = None;
        for t in 0..args.trials {
            let (res, _) = evaluate_workload_regime(
                wl_name,
                &model_a,
                &embedder,
                episodes,
                &full_refs,
                || DualKvCache::new_calibrated(model_a.identity(), &cal_report_a.profile, dtype),
            )?;
            duo_acc_ms += res.kernel_wall_ms;
            if t == 0 {
                duo_res_opt = Some(res);
            }
        }
        let mut duo_res = duo_res_opt.expect("trials >= 1");
        duo_res.kernel_wall_ms = duo_acc_ms / (args.trials as f64);
        workload_results.push(duo_res);
    }

    // Aggregate per-regime kernel accuracy, cosine, and max-abs error across the 5 workloads.
    let regime_summary = |slug: &str| -> (f64, f64, f64) {
        let items: Vec<&WorkloadRegimeResult> = workload_results
            .iter()
            .filter(|r| r.regime == slug)
            .collect();
        let n = items.len().max(1) as f64;
        let acc = items.iter().map(|r| r.accuracy).sum::<f64>() / n;
        let cos = items.iter().map(|r| r.cosine_vs_full).sum::<f64>() / n;
        let max_err = items
            .iter()
            .map(|r| r.max_abs_err_vs_full)
            .fold(0.0_f64, f64::max);
        (acc, cos, max_err)
    };
    let (full_acc, full_cos, full_err) = regime_summary("full_kv_baseline");
    let (lsa_acc, lsa_cos, lsa_err) = regime_summary("lsa_existing_hanzo");
    let (unif_acc, unif_cos, unif_err) = regime_summary("uniform_lsa_streaming");
    let (rand_acc, rand_cos, rand_err) = regime_summary("random_head_selection_control");
    let (duo_acc, duo_cos, duo_err) = regime_summary("duoattention_calibrated");

    // 3. Retrieval-ratio Pareto Sweep (includes Negative Regime 2: 5% and 10% over-aggressive pruning!).
    let sweep_ratios = [0.05_f32, 0.10, 0.15, 0.25, 0.35, 0.50, 0.75, 1.00];
    let mut pareto_points = Vec::with_capacity(sweep_ratios.len());
    for &ratio in &sweep_ratios {
        let rethresh = cal_report_a.profile.rethreshold(ratio)?;
        let mut acc_sum = 0.0_f64;
        let mut cos_sum = 0.0_f64;
        let mut worst_err = 0.0_f64;
        let mut red_sum = 0.0_f64;
        let mut niah_acc = 0.0_f64;
        let mut code_acc = 0.0_f64;

        for (wl_name, episodes) in &workloads {
            let refs = &full_refs_by_workload[wl_name];
            let (res, _) =
                evaluate_workload_regime(wl_name, &model_a, &embedder, episodes, refs, || {
                    DualKvCache::new_calibrated(model_a.identity(), &rethresh, dtype)
                })?;
            acc_sum += res.accuracy;
            cos_sum += res.cosine_vs_full;
            if res.max_abs_err_vs_full > worst_err {
                worst_err = res.max_abs_err_vs_full;
            }
            red_sum += res.kv_memory_reduction_x;
            if wl_name == "needle_in_a_haystack" {
                niah_acc = res.accuracy;
            }
            if wl_name == "code_edits_old_context" {
                code_acc = res.accuracy;
            }
        }
        let nw = workloads.len() as f64;
        pareto_points.push(ParetoPoint {
            retrieval_ratio: ratio,
            retrieval_heads: rethresh.retrieval_head_count(),
            total_heads: rethresh.heads.len(),
            mean_accuracy: acc_sum / nw,
            niah_accuracy: niah_acc,
            code_edit_accuracy: code_acc,
            mean_cosine_vs_full: cos_sum / nw,
            worst_max_abs_err: worst_err,
            kv_memory_reduction_x: red_sum / nw,
        });
    }

    // 4. Negative Regime 1: Cross-model profile transfer (Model A profile applied to Model B).
    let neg1_episodes: Vec<_> = workloads
        .iter()
        .filter(|(name, _)| {
            name == "distant_reference_retrieval"
                || name == "needle_in_a_haystack"
                || name == "code_edits_old_context"
        })
        .flat_map(|(_, eps)| eps.iter().cloned())
        .collect();
    let neg1_result = run_cross_model_negative_regime(
        &model_b,
        &cal_report_a.profile,
        &cal_report_b.profile,
        &embedder,
        &neg1_episodes,
        dtype,
    )?;

    // 5. Negative Regime 3: Short-context regime (L = 256 and L = 512 <= sink_tokens + window_tokens = 516).
    // Uses canonical `hanzo-engine` LSA window defaults (`sink = 4, window = 512`).
    let short_profile_a = hanzo_duoattn::profile::HeadCalibrationProfile::from_alphas(
        model_a.identity(),
        HANZO_LSA_SINK_SIZE,
        HANZO_LSA_WINDOW_SIZE,
        target_ratio,
        args.seed,
        cal_cfg.steps,
        cal_cfg.l1_lambda,
        cal_report_a.initial_loss,
        cal_report_a.final_loss,
        &cal_report_a
            .profile
            .heads
            .iter()
            .map(|h| h.alpha)
            .collect::<Vec<_>>(),
    )?;
    let neg3_256 = run_short_context_negative_regime(
        &model_a,
        &short_profile_a,
        &corpus,
        &embedder,
        256,
        3,
        dtype,
        args.seed,
    )?;
    let neg3_512 = run_short_context_negative_regime(
        &model_a,
        &short_profile_a,
        &corpus,
        &embedder,
        512,
        2,
        dtype,
        args.seed + 1,
    )?;

    // 6. Shared 4B / 9B / 27B Hybrid Matrix x 20-Turn Coding-Agent Loop Scorecard.
    // Canonical streaming budget for 32K..128K GPU contexts: sink=128, window=512 (640 tokens;
    // aligns with DuoAttention arXiv:2410.10819 and `LsaConfig::window_size = 512`).
    let gpu_sink = 128usize;
    let gpu_window = HANZO_LSA_WINDOW_SIZE;
    let gpu_ratio = 0.25_f64;

    let mut matrix_scorecards: Vec<AgentLoopScorecard> = Vec::new();
    for spec in HybridModelSpec::shared_matrix() {
        let regimes = [
            (MatrixRegime::FullKvBaseline, full_acc, full_cos, full_err),
            // Measured directly via `DualKvCache::new_lsa_bucket_sparse` across all 5 workloads.
            (MatrixRegime::LsaExistingHanzo, lsa_acc, lsa_cos, lsa_err),
            (
                MatrixRegime::UniformLsaStreaming,
                unif_acc,
                unif_cos,
                unif_err,
            ),
            (
                MatrixRegime::RandomHeadSelection,
                rand_acc,
                rand_cos,
                rand_err,
            ),
            (
                MatrixRegime::DuoAttentionCalibrated,
                duo_acc,
                duo_cos,
                duo_err,
            ),
        ];
        for (regime, acc, cos, err) in regimes {
            matrix_scorecards.push(evaluate_agent_loop_scorecard(
                &spec, regime, gpu_ratio, gpu_sink, gpu_window, acc, full_acc, cos, err,
            ));
        }
    }

    // 7. Write `results.json` and `README.md` into `--output-dir`.
    let out_dir = if args.output_dir.is_absolute() {
        args.output_dir.clone()
    } else {
        args.repo_root.join(&args.output_dir)
    };
    std::fs::create_dir_all(&out_dir)?;

    let json_text = render_results_json(
        &args,
        &env,
        &corpus,
        &cal_report_a,
        cal_precision_a,
        cal_recall_a,
        cal_precision_b,
        cal_recall_b,
        &workload_results,
        &pareto_points,
        &neg1_result,
        &[&neg3_256, &neg3_512],
        &matrix_scorecards,
    );
    let json_path = out_dir.join("results.json");
    std::fs::write(&json_path, &json_text)?;

    let md_text = render_readme_md(
        &args,
        &env,
        &corpus,
        &cal_report_a,
        cal_precision_a,
        cal_recall_a,
        &workload_results,
        &pareto_points,
        &neg1_result,
        &[&neg3_256, &neg3_512],
        &matrix_scorecards,
    );
    let md_path = out_dir.join("README.md");
    std::fs::write(&md_path, &md_text)?;

    println!("=== hanzo-duoattn HIP-1346 Benchmark Complete ===");
    println!(
        "Calibration Model A: loss {:.6} -> {:.6}, precision={:.1}%, recall={:.1}%, wall={:.2}ms",
        cal_report_a.initial_loss,
        cal_report_a.final_loss,
        cal_precision_a * 100.0,
        cal_recall_a * 100.0,
        cal_report_a.calibration_wall_ms
    );
    println!(
        "5-Task Mean Accuracy: full={:.1}% | duoattn_cal={:.1}% (cos={:.6}) | random_ctrl={:.1}% | uniform_stream={:.1}%",
        full_acc * 100.0,
        duo_acc * 100.0,
        duo_cos,
        rand_acc * 100.0,
        unif_acc * 100.0
    );
    println!(
        "Neg1 Cross-Model: fail_closed_rejected={} | own_cal={:.1}% vs wrong_model={:.1}%",
        neg1_result.fail_closed_rejected,
        neg1_result.own_calibrated_accuracy * 100.0,
        neg1_result.wrong_model_profile_accuracy * 100.0
    );
    println!(
        "Neg3 Short-Context: L=256 kv_red={:.2}x speedup={:.2}x | L=512 kv_red={:.2}x speedup={:.2}x",
        neg3_256.kv_memory_reduction_x,
        neg3_256.wall_speedup_x,
        neg3_512.kv_memory_reduction_x,
        neg3_512.wall_speedup_x
    );
    println!("Wrote {} and {}", json_path.display(), md_path.display());

    Ok(())
}
