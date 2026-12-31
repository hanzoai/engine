//! `hanzo-engine autotune` CLI command and `<1 ms` automatic zero-env-var startup profile loader.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Result};
use clap::{Args, ValueEnum};
use hanzo_engine::autotune::profile::autoload_profile_for_current_host_with_model_bytes;
use hanzo_engine::autotune::{
    clear_cached_profile, compute_hw_fingerprint, compute_safe_pa_context_len, default_cache_dir,
    discover_hardware, discover_hardware_identity, load_cached_profile, parse_kv_cache_dtype_env,
    parse_paged_block_size_env, profile_path, unified_memory_safe_pa_context_len,
    AppliedProfileReport, AutotuneCandidate, AutotuneConfig, AutotuneEvalResult, AutotuneEvaluator,
    AutotuneObjective, AutotuneProfile, AutotuneReport, AutotuneSearch, AutotuneSettings,
    CliOverrides, DryRunEvaluator, HwDiscovery,
};
use hanzo_engine::{
    initialize_logging, set_paged_prefill_chunk_size, AutoDeviceMapParams, Constraint, Hanzo,
    ModelDType, ModelSelected, NormalRequest, PagedCacheType, Request, RequestMessage, Response,
    SamplingParams, Usage,
};
use hanzo_server_core::server::ServerBuilder;
use serde::Serialize;
use tokio::runtime::Handle;
use tokio::sync::mpsc::channel;
use tracing::{debug, info};

use crate::args::{GlobalOptions, ModelType};

const PARITY_PROMPT: &str =
    "Summarize the three core invariants of a deterministic GPU inference engine in one paragraph:";
const PARITY_SEED: u64 = 42;

#[derive(Clone, Copy, Debug, Default, ValueEnum, PartialEq, Eq)]
pub enum AutotuneObjectiveArg {
    Decode,
    Prefill,
    #[default]
    Balanced,
}

impl From<AutotuneObjectiveArg> for AutotuneObjective {
    fn from(arg: AutotuneObjectiveArg) -> Self {
        match arg {
            AutotuneObjectiveArg::Decode => Self::Decode,
            AutotuneObjectiveArg::Prefill => Self::Prefill,
            AutotuneObjectiveArg::Balanced => Self::Balanced,
        }
    }
}

#[derive(Args, Clone, Debug)]
pub struct AutotuneCliArgs {
    /// Model path (directory or GGUF) or HuggingFace repo ID to autotune against.
    #[arg(short = 'm', long = "model")]
    pub model: Option<String>,
    /// Quantization format label (bf16, nvfp4, q4_k_m, q8_0, ptq1_0); auto-detected if unset.
    #[arg(long = "format")]
    pub format: Option<String>,
    /// Model architecture label (qwen3_5, llama, ...); auto-detected from config.json if unset.
    #[arg(long = "arch")]
    pub arch: Option<String>,
    /// Optimization objective (`decode`, `prefill`, `balanced`).
    #[arg(long = "objective", value_enum, default_value = "balanced")]
    pub objective: AutotuneObjectiveArg,
    /// Discover live silicon, compute `hw_fp`, run `<250 ms` micro-probe, and exit.
    #[arg(long = "discover-only", default_value_t = false)]
    pub discover_only: bool,
    /// Show the currently cached `AutotuneProfile` for this host's `hw_fp`.
    #[arg(long = "show", default_value_t = false)]
    pub show: bool,
    /// Delete the cached `AutotuneProfile` for this host's `hw_fp`.
    #[arg(long = "clear", default_value_t = false)]
    pub clear: bool,
    /// Emit machine-readable JSON output.
    #[arg(long = "json", default_value_t = false)]
    pub json: bool,
    /// Run analytical search from live micro-probe without loading weights or writing cache.
    #[arg(long = "dry-run", default_value_t = false)]
    pub dry_run: bool,
    /// Force CPU discovery/tuning instead of the primary GPU backend.
    #[arg(long = "cpu", default_value_t = false)]
    pub cpu: bool,
    /// Greedy decode tokens per parity-verified candidate pass.
    #[arg(long = "gen-tokens", default_value_t = 24)]
    pub gen_tokens: usize,
    /// Maximum coarse candidates evaluated in Stage 1.
    #[arg(long = "max-coarse", default_value_t = 6)]
    pub max_coarse: usize,
    /// Maximum fine polish neighbors evaluated in Stage 2.
    #[arg(long = "max-fine", default_value_t = 4)]
    pub max_fine: usize,
}

#[derive(Serialize)]
struct CacheActionOutput {
    hw_fp: String,
    engine_rev: String,
    cache_path: PathBuf,
    #[serde(skip_serializing_if = "Option::is_none")]
    cached: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cleared: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    profile: Option<AutotuneProfile>,
}

pub async fn run_autotune(args: AutotuneCliArgs, global: GlobalOptions) -> Result<()> {
    let cache_dir = default_cache_dir();
    if args.show || args.clear {
        return handle_cache_query(&args, &cache_dir);
    }
    let discovery = discover_hardware(args.cpu);
    if args.discover_only {
        if args.json {
            println!("{}", serde_json::to_string_pretty(&discovery)?);
        } else {
            print_discovery_human(&discovery);
        }
        return Ok(());
    }
    let model_id = match (&args.model, args.dry_run) {
        (Some(m), _) => m.clone(),
        (None, true) => "dry-run-model".into(),
        (None, false) => bail!("--model <PATH_OR_ID> is required unless --discover-only, --show, --clear, or --dry-run is set"),
    };
    let (inf_arch, inf_fmt, est_bytes) = infer_model_metadata(&model_id, args.format.as_deref());
    let mut cfg = AutotuneConfig::new(
        args.arch.clone().unwrap_or(inf_arch),
        args.format.clone().unwrap_or(inf_fmt),
        args.objective.into(),
        cache_dir,
    );
    cfg.persist = !args.dry_run;
    cfg.max_coarse_candidates = args.max_coarse.max(1);
    cfg.max_fine_candidates = args.max_fine;
    cfg.estimated_model_bytes = est_bytes;

    let report = if args.dry_run {
        AutotuneSearch::run(
            &discovery,
            &cfg,
            &mut DryRunEvaluator::from_discovery(&discovery),
        )?
    } else {
        run_live_autotune(&discovery, &cfg, &model_id, &args, global).await?
    };
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print_report_human(&discovery, &report);
    }
    Ok(())
}

fn handle_cache_query(args: &AutotuneCliArgs, cache_dir: &Path) -> Result<()> {
    let id = discover_hardware_identity(args.cpu);
    let hw_fp = compute_hw_fingerprint(&id);
    let path = profile_path(cache_dir, &hw_fp)?;
    let (cached, cleared, profile) = if args.clear {
        (None, Some(clear_cached_profile(cache_dir, &hw_fp)?), None)
    } else {
        let p = load_cached_profile(cache_dir, &hw_fp, &id.engine_rev)?;
        (Some(p.is_some()), None, p)
    };
    if args.json {
        let out = CacheActionOutput {
            hw_fp,
            engine_rev: id.engine_rev,
            cache_path: path,
            cached,
            cleared,
            profile,
        };
        println!("{}", serde_json::to_string_pretty(&out)?);
    } else if let Some(was_cleared) = cleared {
        let msg = if was_cleared {
            "Cleared cached autotune profile"
        } else {
            "No cached autotune profile"
        };
        println!("{msg}: {}", path.display());
    } else if let Some(p) = profile {
        print_profile_human(&p, &path);
    } else {
        println!(
            "No cached autotune profile for hw_fp={hw_fp} (rev={}) at {}",
            id.engine_rev,
            path.display()
        );
    }
    Ok(())
}

async fn run_live_autotune(
    discovery: &HwDiscovery,
    cfg: &AutotuneConfig,
    model_id: &str,
    args: &AutotuneCliArgs,
    global: GlobalOptions,
) -> Result<AutotuneReport> {
    initialize_logging();
    let safe_pa = compute_safe_pa_context_len(
        discovery.identity.unified_memory,
        discovery.identity.vram_bytes,
        discovery.probe.available_ram_bytes,
        cfg.estimated_model_bytes,
        262_144,
    );
    let mut builder = ServerBuilder::new()
        .with_model(build_autotune_model_selected(model_id)?)
        .with_max_seqs(1)
        .with_token_source(global.token_source)
        .with_interactive_mode(false)
        .with_prefix_cache_n(0)
        .with_disable_eos_stop(true)
        .with_cpu(args.cpu)
        .with_seed_optional(Some(global.seed.unwrap_or(PARITY_SEED)));
    if let Some(cap) = safe_pa {
        builder = builder.with_paged_ctxt_len_optional(Some(cap));
    }
    let hanzo = builder.build().await?;
    let handle = Handle::current();
    let gen_tokens = args.gen_tokens.max(8);
    let (disc_c, cfg_c) = (discovery.clone(), cfg.clone());
    tokio::task::spawn_blocking(move || {
        let mut eval = LiveEngineEvaluator {
            hanzo,
            handle,
            gen_tokens,
            warmed: false,
        };
        AutotuneSearch::run(&disc_c, &cfg_c, &mut eval)
    })
    .await?
}

/// Automatic `<1 ms` zero-env-var startup profile loader wired into `serve`, `run`, and `bench`.
///
/// Loads a verified cached [`AutotuneProfile`] when present on disk; otherwise synthesizes and
/// applies `<1 ms` zero-disk physics-first analytical priors. Explicit CLI flags and user env vars
/// always take strict precedence over both cached profiles and cold-start priors.
pub fn autoload_cached_profile_for_startup(
    model_type: &mut ModelType,
    runtime_prefill_chunk_size: &mut Option<usize>,
    no_autotune_cache: bool,
) -> Option<AppliedProfileReport> {
    if no_autotune_cache {
        debug!("[autotune] startup cache autoload disabled via --no-autotune-cache");
        return None;
    }
    let (model_id, force_cpu, explicit_quant) = extract_model_probe_fields(model_type);
    let (model_arch, quant_format, est_bytes) =
        infer_model_metadata(&model_id, explicit_quant.as_deref());
    let cli = build_cli_overrides(model_type, *runtime_prefill_chunk_size);
    let (identity, hw_fp, report) = autoload_profile_for_current_host_with_model_bytes(
        force_cpu,
        &model_arch,
        &quant_format,
        est_bytes,
        &cli,
    );

    if let Some(s) = &report.effective_settings {
        let env_skipped = |field: &str| {
            report
                .skipped_overrides
                .iter()
                .any(|(k, why)| k == field && why == "env")
        };
        if !cli.prefill_chunk_size
            && !env_skipped("prefill_chunk_size")
            && runtime_prefill_chunk_size.is_none()
        {
            *runtime_prefill_chunk_size = Some(s.prefill_chunk_size);
        }
        let blk = if env_skipped("paged_block_size") {
            let raw =
                hanzo_engine::engine_env_var("ENGINE_PAGED_BLOCK_SIZE", "HANZO_PAGED_BLOCK_SIZE")
                    .ok();
            parse_paged_block_size_env(raw.as_deref())
        } else {
            Some(s.paged_block_size)
        };
        let kv = if env_skipped("kv_cache_dtype") {
            let raw =
                hanzo_engine::engine_env_var("ENGINE_KV_CACHE_DTYPE", "HANZO_KV_CACHE_DTYPE").ok();
            parse_kv_cache_dtype_env(raw.as_deref())
        } else {
            Some(s.kv_cache_dtype.to_paged_cache_type())
        };
        let cap = if env_skipped("safe_pa_context_len") {
            None
        } else {
            s.safe_pa_context_len
        };
        apply_paged_attn_defaults(model_type, &cli, blk, kv, cap);
        let source = if report.from_physics_prior {
            "physics-prior"
        } else {
            "cached"
        };
        info!(
            "[autotune] loaded {} ({source}, hw_fp={}, {} us, applied={}, skipped={})",
            report.entry_key.as_deref().unwrap_or("default"),
            &hw_fp[..12.min(hw_fp.len())],
            report.load_elapsed_us,
            report.applied_settings.len(),
            report.skipped_overrides.len(),
        );
        return Some(report);
    }
    if !cli.safe_pa_context_len {
        if let Some(cap) = unified_memory_safe_pa_context_len(&identity, est_bytes) {
            apply_paged_attn_defaults(model_type, &cli, None, None, Some(cap));
            info!("[autotune] UMA OOM guard active: default --pa-context-len={cap}");
        }
    }
    None
}

struct LiveEngineEvaluator {
    hanzo: Arc<Hanzo>,
    handle: Handle,
    gen_tokens: usize,
    warmed: bool,
}

impl AutotuneEvaluator for LiveEngineEvaluator {
    #[allow(clippy::cast_precision_loss)]
    fn evaluate(&mut self, candidate: &AutotuneCandidate) -> Result<AutotuneEvalResult> {
        let s = &candidate.settings;
        let cb = s.graph_max_compute_per_buffer.to_string();
        std::env::set_var("METAL_GRAPH_MAX_COMPUTE_PER_BUFFER", &cb);
        std::env::set_var("ENGINE_GRAPH_MAX_COMPUTE_PER_BUFFER", &cb);
        std::env::set_var(
            "ENGINE_MOE_STACKED_THRESHOLD",
            s.moe_stacked_threshold.to_string(),
        );
        set_paged_prefill_chunk_size(Some(s.prefill_chunk_size));
        let (hanzo, gen_tokens, need_warmup) =
            (Arc::clone(&self.hanzo), self.gen_tokens, !self.warmed);
        self.warmed = true;
        self.handle.block_on(async move {
            if need_warmup {
                let _ = run_greedy_pass(&hanzo, 4).await?;
            }
            let t0 = Instant::now();
            let (text, u) = run_greedy_pass(&hanzo, gen_tokens).await?;
            let wall = t0.elapsed().as_secs_f64().max(1e-6);
            Ok(AutotuneEvalResult {
                tg_tok_s: if u.avg_compl_tok_per_sec > 0.0 {
                    f64::from(u.avg_compl_tok_per_sec)
                } else {
                    u.completion_tokens as f64 / wall
                },
                pp_tok_s: if u.avg_prompt_tok_per_sec > 0.0 {
                    f64::from(u.avg_prompt_tok_per_sec)
                } else {
                    u.prompt_tokens as f64 / wall
                },
                greedy_tokens: Vec::new(),
                greedy_text: Some(text),
                graph_safety_ok: u.completion_tokens > 0,
                graph_safety_note: (u.completion_tokens == 0)
                    .then(|| "zero completion tokens".into()),
            })
        })
    }
}

async fn run_greedy_pass(hanzo: &Hanzo, max_len: usize) -> Result<(String, Usage)> {
    let sender = hanzo.get_sender(None)?;
    let (tx, mut rx) = channel(16);
    let req = Request::Normal(Box::new(NormalRequest {
        id: hanzo.next_request_id(),
        messages: RequestMessage::Completion {
            text: PARITY_PROMPT.into(),
            echo_prompt: false,
            best_of: None,
        },
        sampling_params: SamplingParams {
            max_len: Some(max_len),
            seed: Some(PARITY_SEED),
            ..SamplingParams::deterministic()
        },
        response: tx,
        return_logprobs: false,
        is_streaming: false,
        constraint: Constraint::None,
        suffix: None,
        tools: None,
        tool_choice: None,
        logits_processors: None,
        return_raw_logits: false,
        web_search_options: None,
        enable_code_execution: false,
        code_execution_permission: None,
        code_execution_approval_notifier: None,
        agent_permission: None,
        agent_approval_handler: None,
        agent_approval_notifier: None,
        max_tool_rounds: None,
        tool_dispatch_url: None,
        model_id: None,
        truncate_sequence: false,
        session_id: None,
        files: None,
        cache_salt: None,
        memory_namespaces: None,
        memory_banks: None,
        passes: None,
        session_memory: None,
        latent_edit: None,
        inference_policy: None,
    }));
    sender.send(req).await?;
    while let Some(resp) = rx.recv().await {
        match resp {
            Response::CompletionDone(r) => {
                return Ok((
                    r.choices
                        .first()
                        .map(|c| c.text.clone())
                        .unwrap_or_default(),
                    r.usage,
                ))
            }
            Response::Done(r) => {
                return Ok((
                    r.choices
                        .first()
                        .and_then(|c| c.message.content.clone())
                        .unwrap_or_default(),
                    r.usage,
                ))
            }
            Response::InternalError(e) | Response::ValidationError(e) => bail!("{e}"),
            Response::ModelError(e, _) | Response::CompletionModelError(e, _) => {
                bail!("model error: {e}")
            }
            _ => continue,
        }
    }
    bail!("engine response channel closed before completion")
}

fn build_autotune_model_selected(model_id: &str) -> Result<ModelSelected> {
    let p = Path::new(model_id);
    if p.is_file()
        && p.extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        return Ok(ModelSelected::GGUF {
            tok_model_id: None,
            quantized_model_id: p
                .parent()
                .map_or(".".into(), |d| d.to_string_lossy().into()),
            quantized_filename: p
                .file_name()
                .map_or(model_id.into(), |f| f.to_string_lossy().into()),
            dtype: ModelDType::Auto,
            topology: None,
            rope_yarn_factor: None,
            max_seq_len: AutoDeviceMapParams::DEFAULT_MAX_SEQ_LEN,
            max_batch_size: AutoDeviceMapParams::DEFAULT_MAX_BATCH_SIZE,
        });
    }
    Ok(ModelSelected::Run {
        model_id: model_id.into(),
        tokenizer_json: None,
        dtype: ModelDType::Auto,
        topology: None,
        organization: Default::default(),
        write_uqff: None,
        from_uqff: None,
        imatrix: None,
        calibration_file: None,
        max_edge: None,
        max_seq_len: AutoDeviceMapParams::DEFAULT_MAX_SEQ_LEN,
        max_batch_size: AutoDeviceMapParams::DEFAULT_MAX_BATCH_SIZE,
        max_num_images: None,
        max_image_length: None,
        hf_cache_path: None,
        matformer_config_path: None,
        matformer_slice_name: None,
    })
}

fn infer_model_metadata(model_id: &str, explicit_fmt: Option<&str>) -> (String, String, u64) {
    let path = Path::new(model_id);
    let (mut arch, mut quant, mut bytes) = (None, explicit_fmt.map(str::to_string), 0u64);
    if path.is_dir() {
        if let Some(v) = std::fs::read_to_string(path.join("config.json"))
            .ok()
            .and_then(|r| serde_json::from_str::<serde_json::Value>(&r).ok())
        {
            arch = v
                .get("model_type")
                .and_then(|x| x.as_str())
                .map(str::to_string);
            let cfg_q = v
                .pointer("/quantization_config/quant_method")
                .and_then(|x| x.as_str())
                .map(str::to_string);
            let cfg_dt = v
                .get("torch_dtype")
                .or_else(|| v.get("dtype"))
                .and_then(|x| x.as_str())
                .map(|dt| {
                    match dt {
                        "bfloat16" => "bf16",
                        "float16" => "fp16",
                        o => o,
                    }
                    .to_string()
                });
            quant = quant.or(cfg_q).or(cfg_dt);
        }
        if let Ok(entries) = std::fs::read_dir(path) {
            for e in entries.flatten() {
                let n = e.file_name().to_string_lossy().to_ascii_lowercase();
                if n.ends_with(".safetensors") || n.ends_with(".gguf") {
                    bytes = bytes.saturating_add(e.metadata().map_or(0, |m| m.len()));
                }
            }
        }
    } else if path.is_file() {
        bytes = path.metadata().map_or(0, |m| m.len());
    }
    let l = model_id.to_ascii_lowercase();
    let final_arch = arch.unwrap_or_else(|| {
        [
            ("zen7", "qwen3_5"),
            ("zen6", "qwen3_5"),
            ("qwen3_5", "qwen3_5"),
            ("qwen3", "qwen3"),
            ("llama", "llama"),
            ("deepseek", "deepseek2"),
        ]
        .into_iter()
        .find_map(|(k, v)| l.contains(k).then_some(v))
        .unwrap_or("default")
        .into()
    });
    let final_quant = quant.unwrap_or_else(|| {
        [
            "nvfp4", "ptq1_0", "pq2_0", "q4_k_m", "q4_0", "q8_0", "fp8", "bf16", "fp16", "4bit",
        ]
        .into_iter()
        .find(|t| l.contains(t))
        .unwrap_or("auto")
        .into()
    });
    (final_arch, final_quant, bytes)
}

fn extract_model_probe_fields(mt: &ModelType) -> (String, bool, Option<String>) {
    match mt {
        ModelType::Auto {
            model,
            device,
            quantization,
            ..
        }
        | ModelType::Text {
            model,
            device,
            quantization,
            ..
        }
        | ModelType::Multimodal {
            model,
            device,
            quantization,
            ..
        } => (
            model.model_id.clone(),
            device.cpu,
            quantization
                .in_situ_quant
                .clone()
                .or_else(|| quantization.quant.clone()),
        ),
        ModelType::Speech {
            model,
            device,
            quantization,
        } => (
            model.model_id.clone(),
            device.cpu,
            quantization
                .in_situ_quant
                .clone()
                .or_else(|| quantization.quant.clone()),
        ),
        ModelType::Diffusion { model, device, .. }
        | ModelType::Embedding { model, device, .. } => (model.model_id.clone(), device.cpu, None),
        ModelType::Animation {
            model_id, device, ..
        } => (model_id.clone(), device.cpu, None),
    }
}

fn build_cli_overrides(mt: &ModelType, chunk: Option<usize>) -> CliOverrides {
    let mut ov = CliOverrides {
        prefill_chunk_size: chunk.is_some(),
        ..CliOverrides::default()
    };
    if let ModelType::Auto { cache, .. }
    | ModelType::Text { cache, .. }
    | ModelType::Multimodal { cache, .. } = mt
    {
        let pa = &cache.paged_attn;
        ov.paged_block_size = pa.block_size.is_some();
        ov.kv_cache_dtype = pa.cache_type != PagedCacheType::Auto;
        ov.safe_pa_context_len =
            pa.context_len.is_some() || pa.memory_mb.is_some() || pa.memory_fraction.is_some();
    }
    ov
}

fn apply_paged_attn_defaults(
    mt: &mut ModelType,
    ov: &CliOverrides,
    blk: Option<usize>,
    ct: Option<PagedCacheType>,
    cap: Option<usize>,
) {
    let pa = match mt {
        ModelType::Auto { cache, .. }
        | ModelType::Text { cache, .. }
        | ModelType::Multimodal { cache, .. } => &mut cache.paged_attn,
        _ => return,
    };
    if !ov.paged_block_size && blk.is_some() {
        pa.block_size = blk;
    }
    if !ov.kv_cache_dtype {
        if let Some(c) = ct {
            pa.cache_type = c;
        }
    }
    if !ov.safe_pa_context_len && cap.is_some() {
        pa.context_len = cap;
    }
}

fn fmt_settings(s: &AutotuneSettings) -> String {
    format!(
        "graph={} cb={} kv={} blk={} chunk={} moe={} draft_k={} safe_pa={:?} disagg={:?}",
        s.graph_mode,
        s.graph_max_compute_per_buffer,
        s.kv_cache_dtype,
        s.paged_block_size,
        s.prefill_chunk_size,
        s.moe_stacked_threshold,
        s.speculative_draft_k,
        s.safe_pa_context_len,
        s.disagg_prompt_threshold_tokens
    )
}

fn print_discovery_human(d: &HwDiscovery) {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    println!(
        "Hardware Autodiscovery\nhw_fp:       {}\nbackend:     {} ({}, arch={}, driver={}, rev={})\nmemory:      total={:.1} GiB, avail_ram={:.1} GiB, working_set={:.1} GiB (unified={})\nmicro-probe: mem_bw={:.1} GB/s, cb_submit={:.1} us, nic={:?} Gbps ({:.1} ms)\nbrackets:    cb={:?}, kv={:?}, blk={:?}, chunk={:?}, safe_pa_ctx={:?}, disagg_tok={:?}",
        d.hw_fp, d.identity.backend, d.identity.device_name, d.identity.arch, d.identity.driver,
        d.identity.engine_rev, d.identity.vram_bytes as f64 / GIB,
        d.probe.available_ram_bytes as f64 / GIB, d.probe.available_working_set_bytes as f64 / GIB,
        d.identity.unified_memory, d.probe.mem_bandwidth_gbps, d.probe.cb_submit_overhead_us,
        d.probe.nic_link_gbps, d.probe.probe_elapsed_ms, d.brackets.graph_max_compute_per_buffer,
        d.brackets.kv_cache_dtypes, d.brackets.paged_block_sizes, d.brackets.prefill_chunk_sizes,
        d.brackets.safe_pa_context_len, d.brackets.recommended_disagg_threshold_tokens,
    );
}

fn print_profile_human(p: &AutotuneProfile, path: &Path) {
    println!(
        "Cached AutotuneProfile: {}\nhw_fp={} backend={} device=\"{}\" rev={}",
        path.display(),
        p.hw_fp,
        p.identity.backend,
        p.identity.device_name,
        p.engine_rev
    );
    for (k, e) in &p.entries {
        println!(
            "  [{k}] obj={} {} tg={:.2} pp={:.2} parity={} hash={}",
            e.objective,
            fmt_settings(&e.settings),
            e.measured_tg_tok_s,
            e.measured_pp_tok_s,
            e.parity_verified,
            &e.parity_token_hash[..12.min(e.parity_token_hash.len())],
        );
    }
}

fn print_report_human(d: &HwDiscovery, r: &AutotuneReport) {
    print_discovery_human(d);
    let w = &r.winner;
    println!(
        "\nAutotune ({} / {}, obj={}): eval={} verified={} rejected={} ref_hash={}\nwinner:      {}\nperformance: tg={:.2} tok/s, pp={:.2} tok/s, parity_verified={}",
        r.model_arch, r.quant_format, r.objective, r.total_evaluated, r.verified_count,
        r.rejected_count, &r.ref_token_hash[..16.min(r.ref_token_hash.len())],
        fmt_settings(&w.settings), w.measured_tg_tok_s, w.measured_pp_tok_s, w.parity_verified,
    );
    if let Some(p) = &r.persisted_path {
        println!("cached_at:   {}", p.display());
    }
    for o in r.outcomes.iter().filter(|o| !o.verdict.is_verified()) {
        println!(
            "  rejected #{}: {:?} (cb={})",
            o.candidate.id, o.verdict, o.candidate.settings.graph_max_compute_per_buffer
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::args::{
        AdapterOptions, CacheOptions, DeviceOptions, FormatOptions, ModelSourceOptions,
        QuantizationOptions,
    };
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn sample_text_model(cpu: bool) -> ModelType {
        let mut device = DeviceOptions::default();
        device.cpu = cpu;
        ModelType::Text {
            model: ModelSourceOptions {
                model_id: "qwen3_5-bf16".to_string(),
                tokenizer: None,
                arch: None,
                dtype: ModelDType::Auto,
            },
            format: FormatOptions::default(),
            adapter: AdapterOptions::default(),
            quantization: QuantizationOptions::default(),
            device,
            cache: CacheOptions::default(),
        }
    }

    fn save_and_clear_env(keys: &[&str]) -> Vec<(String, Option<std::ffi::OsString>)> {
        keys.iter()
            .map(|&k| {
                let prev = std::env::var_os(k);
                std::env::remove_var(k);
                (k.to_string(), prev)
            })
            .collect()
    }

    fn restore_env(saved: Vec<(String, Option<std::ffi::OsString>)>) {
        for (k, v) in saved {
            match v {
                Some(val) => std::env::set_var(k, val),
                None => std::env::remove_var(k),
            }
        }
    }

    #[test]
    fn startup_autoload_respects_no_autotune_cache_flag() {
        let mut mt = sample_text_model(true);
        let mut chunk = None;
        let report = autoload_cached_profile_for_startup(&mut mt, &mut chunk, true);
        assert!(report.is_none());
        assert_eq!(chunk, None);
    }

    #[test]
    fn startup_autoload_cold_start_applies_physics_prior_and_respects_cli_and_env() {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let env_keys = [
            "XDG_CACHE_HOME",
            "ENGINE_METAL_GRAPHS",
            "METAL_GRAPH_MAX_COMPUTE_PER_BUFFER",
            "ENGINE_GRAPH_MAX_COMPUTE_PER_BUFFER",
            "ENGINE_KV_CACHE_DTYPE",
            "HANZO_KV_CACHE_DTYPE",
            "ENGINE_PAGED_BLOCK_SIZE",
            "HANZO_PAGED_BLOCK_SIZE",
            "ENGINE_PREFILL_CHUNK_SIZE",
            "HANZO_PREFILL_CHUNK_SIZE",
            "ENGINE_MOE_STACKED_THRESHOLD",
            "HANZO_MOE_STACKED_THRESHOLD",
            "ENGINE_SPECULATIVE_DRAFT_K",
            "HANZO_SPECULATIVE_DRAFT_K",
            "ENGINE_DISAGG_PROMPT_THRESHOLD_TOKENS",
            "HANZO_DISAGG_PROMPT_THRESHOLD_TOKENS",
            "ENGINE_SAFE_PA_CONTEXT_LEN",
            "HANZO_SAFE_PA_CONTEXT_LEN",
        ];
        let saved = save_and_clear_env(&env_keys);
        let empty_cache =
            std::env::temp_dir().join(format!("hanzo_cli_autotune_cold_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&empty_cache);
        std::fs::create_dir_all(&empty_cache).unwrap();
        std::env::set_var("XDG_CACHE_HOME", &empty_cache);

        // 1. Cold start with no CLI/env overrides -> synthesizes & applies `<1 ms` physics prior.
        let mut mt = sample_text_model(false);
        let mut chunk = None;
        let report = autoload_cached_profile_for_startup(&mut mt, &mut chunk, false)
            .expect("cold-start physics prior must apply");
        assert!(report.loaded);
        assert!(report.from_physics_prior);
        // Sample best-of-5 to filter one-time OS preemption / debug page-fault jitter under load.
        let min_us = (0..5)
            .map(|_| {
                let mut mt_lat = sample_text_model(false);
                let mut chunk_lat = None;
                autoload_cached_profile_for_startup(&mut mt_lat, &mut chunk_lat, false)
                    .map_or(u64::MAX, |r| r.load_elapsed_us)
            })
            .min()
            .unwrap_or(report.load_elapsed_us)
            .min(report.load_elapsed_us);
        assert!(
            min_us < 1_000,
            "cold-start prior took {min_us} us (>= 1 ms)"
        );
        assert!(chunk.is_some());
        if let ModelType::Text { cache, .. } = &mt {
            assert!(cache.paged_attn.block_size.is_some());
        }

        // 2. Explicit user env vars win over cold-start prior.
        for k in &env_keys[1..] {
            std::env::remove_var(k);
        }
        std::env::set_var("ENGINE_KV_CACHE_DTYPE", "q8_0");
        std::env::set_var("ENGINE_PAGED_BLOCK_SIZE", "16");
        std::env::set_var("ENGINE_PREFILL_CHUNK_SIZE", "256");
        let mut mt_env = sample_text_model(false);
        let mut chunk_env = None;
        let report_env = autoload_cached_profile_for_startup(&mut mt_env, &mut chunk_env, false)
            .expect("cold-start prior with env overrides");
        assert!(report_env.from_physics_prior);
        assert_eq!(
            chunk_env, None,
            "env prefill_chunk_size must not be clobbered"
        );
        if let ModelType::Text { cache, .. } = &mt_env {
            assert_eq!(cache.paged_attn.block_size, Some(16));
            assert_eq!(cache.paged_attn.cache_type, PagedCacheType::Int8);
        }

        // 3. Explicit CLI flags win over both cold-start prior and env vars.
        let mut mt_cli = sample_text_model(false);
        if let ModelType::Text { cache, .. } = &mut mt_cli {
            cache.paged_attn.block_size = Some(8);
            cache.paged_attn.cache_type = PagedCacheType::F8E4M3;
            cache.paged_attn.context_len = Some(16_384);
        }
        let mut chunk_cli = Some(2048);
        let report_cli = autoload_cached_profile_for_startup(&mut mt_cli, &mut chunk_cli, false)
            .expect("cold-start prior with CLI overrides");
        assert!(report_cli.from_physics_prior);
        assert_eq!(chunk_cli, Some(2048));
        if let ModelType::Text { cache, .. } = &mt_cli {
            assert_eq!(cache.paged_attn.block_size, Some(8));
            assert_eq!(cache.paged_attn.cache_type, PagedCacheType::F8E4M3);
            assert_eq!(cache.paged_attn.context_len, Some(16_384));
        }

        let _ = std::fs::remove_dir_all(&empty_cache);
        restore_env(saved);
    }
}
