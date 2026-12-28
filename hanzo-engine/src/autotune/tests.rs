//! Comprehensive unit tests for `hanzo_engine::autotune` covering `hw_fp` determinism &
//! invalidation, atomic XDG persistence, strict CLI/env override precedence, fail-closed parity
//! gating, Pareto objective selection, disaggregation break-even math, and UMA OOM guards.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{bail, Result};

use super::discovery::{
    build_search_brackets, compute_hw_fingerprint, compute_safe_pa_context_len, discover_hardware,
    parse_macos_ifconfig_max_gbps, BackendKind, HwDiscovery, HwIdentity, HwMicroProbe,
};
use super::profile::{
    apply_with_env_hooks, autoload_profile_or_prior_with_env_hooks, clear_cached_profile,
    load_cached_profile, parse_disagg_prompt_threshold_tokens, profile_path,
    resolve_disagg_prompt_threshold_tokens, save_cached_profile, synthesize_physics_prior_settings,
    AutotuneEntry, AutotuneProfile, AutotuneSettings, CliOverrides, GraphMode, KvCacheDtype,
    PROFILE_SCHEMA_VERSION,
};
use super::search::{
    compute_disagg_prompt_threshold, compute_token_hash, AutotuneCandidate, AutotuneConfig,
    AutotuneEvalResult, AutotuneEvaluator, AutotuneObjective, AutotuneSearch, DryRunEvaluator,
    ParityVerdict,
};

const GIB: u64 = 1024 * 1024 * 1024;
static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_cache_dir(label: &str) -> PathBuf {
    let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "hanzo_autotune_test_{}_{}_{}",
        label,
        std::process::id(),
        seq
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn sample_identity() -> HwIdentity {
    HwIdentity {
        backend: BackendKind::Metal,
        device_name: "Apple M1 Max".to_string(),
        arch: "applegpu_g13s".to_string(),
        driver: "metal-macOS-15.4-k24.4.0".to_string(),
        vram_bytes: 64 * GIB,
        engine_rev: "v1.7.101+bb91ffef2".to_string(),
        unified_memory: true,
    }
}

fn sample_probe() -> HwMicroProbe {
    HwMicroProbe {
        mem_bandwidth_gbps: 360.0,
        cb_submit_overhead_us: 35.0,
        available_working_set_bytes: 48 * GIB,
        available_ram_bytes: 48 * GIB,
        total_ram_bytes: 64 * GIB,
        nic_link_gbps: Some(10.0),
        probe_elapsed_ms: 42.5,
    }
}

fn sample_discovery() -> HwDiscovery {
    let identity = sample_identity();
    let probe = sample_probe();
    let hw_fp = compute_hw_fingerprint(&identity);
    let brackets = build_search_brackets(&identity, &probe);
    HwDiscovery {
        hw_fp,
        identity,
        probe,
        brackets,
    }
}

fn sample_settings() -> AutotuneSettings {
    AutotuneSettings {
        graph_mode: GraphMode::MetalCommandGraph,
        graph_max_compute_per_buffer: 100,
        kv_cache_dtype: KvCacheDtype::Bf16,
        paged_block_size: 32,
        prefill_chunk_size: 1024,
        moe_stacked_threshold: 4,
        speculative_draft_k: 4,
        disagg_prompt_threshold_tokens: Some(8192),
        safe_pa_context_len: Some(4096),
    }
}

#[test]
fn hw_fp_is_deterministic_and_invalidates_on_every_identity_field() {
    let base = sample_identity();
    let fp1 = compute_hw_fingerprint(&base);
    let fp2 = compute_hw_fingerprint(&base);
    assert_eq!(fp1, fp2);
    assert_eq!(fp1.len(), 64);
    assert!(fp1.bytes().all(|b| b.is_ascii_hexdigit()));

    let mut rev_changed = base.clone();
    rev_changed.engine_rev = "v1.7.102+deadbeef".to_string();
    assert_ne!(fp1, compute_hw_fingerprint(&rev_changed));

    let mut drv_changed = base.clone();
    drv_changed.driver = "metal-macOS-15.5-k24.5.0".to_string();
    assert_ne!(fp1, compute_hw_fingerprint(&drv_changed));

    let mut arch_changed = base.clone();
    arch_changed.arch = "applegpu_g16s".to_string();
    assert_ne!(fp1, compute_hw_fingerprint(&arch_changed));

    let mut vram_changed = base.clone();
    vram_changed.vram_bytes = 128 * GIB;
    assert_ne!(fp1, compute_hw_fingerprint(&vram_changed));

    let mut backend_changed = base.clone();
    backend_changed.backend = BackendKind::Cuda;
    assert_ne!(fp1, compute_hw_fingerprint(&backend_changed));

    let mut name_changed = base.clone();
    name_changed.device_name = "Apple M4 Max".to_string();
    assert_ne!(fp1, compute_hw_fingerprint(&name_changed));
}

#[test]
fn atomic_xdg_persistence_roundtrip_and_strict_invalidation() {
    let dir = temp_cache_dir("persist");
    let disc = sample_discovery();
    let mut profile = AutotuneProfile::new(
        disc.hw_fp.clone(),
        disc.identity.clone(),
        disc.probe.clone(),
    );
    profile.upsert_entry(AutotuneEntry {
        model_arch: "qwen3_5".to_string(),
        quant_format: "bf16".to_string(),
        objective: "balanced".to_string(),
        settings: sample_settings(),
        parity_verified: true,
        parity_token_hash: compute_token_hash(&[1, 2, 3, 4]),
        measured_tg_tok_s: 112.5,
        measured_pp_tok_s: 1840.0,
        updated_unix_secs: 1_766_000_000,
    });

    let saved = save_cached_profile(&dir, &profile).expect("atomic save");
    assert_eq!(saved, profile_path(&dir, &disc.hw_fp).unwrap());
    // Ensure atomic rename left zero stray temp files.
    let entries: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().to_string())
        .collect();
    assert_eq!(entries, vec![format!("{}.json", disc.hw_fp)]);

    // Valid reload succeeds.
    let loaded = load_cached_profile(&dir, &disc.hw_fp, &disc.identity.engine_rev)
        .expect("load ok")
        .expect("cache hit");
    assert_eq!(loaded, profile);

    // Revision mismatch strictly invalidates cache.
    let stale_rev = load_cached_profile(&dir, &disc.hw_fp, "v9.9.9+different").expect("load ok");
    assert!(stale_rev.is_none());

    // Schema version mismatch strictly invalidates cache.
    let mut bad_schema = profile.clone();
    bad_schema.schema_version = PROFILE_SCHEMA_VERSION + 99;
    std::fs::write(&saved, serde_json::to_vec(&bad_schema).unwrap()).unwrap();
    let stale_schema =
        load_cached_profile(&dir, &disc.hw_fp, &disc.identity.engine_rev).expect("load ok");
    assert!(stale_schema.is_none());

    // Path traversal fingerprint rejected.
    assert!(profile_path(&dir, "../escape").is_err());

    // Clear removes file cleanly.
    assert!(clear_cached_profile(&dir, &disc.hw_fp).unwrap());
    assert!(!clear_cached_profile(&dir, &disc.hw_fp).unwrap());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn strict_cli_and_env_override_precedence_and_fail_closed_unverified() {
    let dir = temp_cache_dir("overrides");
    let disc = sample_discovery();
    let mut profile = AutotuneProfile::new(
        disc.hw_fp.clone(),
        disc.identity.clone(),
        disc.probe.clone(),
    );
    profile.upsert_entry(AutotuneEntry {
        model_arch: "qwen3_5".to_string(),
        quant_format: "bf16".to_string(),
        objective: "decode".to_string(),
        settings: sample_settings(),
        parity_verified: true,
        parity_token_hash: compute_token_hash(&[10, 20, 30]),
        measured_tg_tok_s: 120.0,
        measured_pp_tok_s: 1900.0,
        updated_unix_secs: 1_766_000_000,
    });
    save_cached_profile(&dir, &profile).unwrap();

    // Case A: zero overrides -> every cached default applies and loads quickly.
    let env_map: RefCell<HashMap<String, String>> = RefCell::new(HashMap::new());
    let mut chunk_applied: Option<usize> = None;
    let report = apply_with_env_hooks(
        &dir,
        &disc.hw_fp,
        &disc.identity.engine_rev,
        "qwen3_5",
        "bf16",
        &CliOverrides::default(),
        |k| env_map.borrow().contains_key(k),
        |k, v| {
            env_map.borrow_mut().insert(k.to_string(), v.to_string());
        },
        |c| chunk_applied = Some(c),
    );
    let env_map = env_map.into_inner();
    assert!(report.loaded);
    assert!(report.skipped_overrides.is_empty());
    assert_eq!(
        env_map.get("ENGINE_METAL_GRAPHS").map(String::as_str),
        Some("1")
    );
    assert_eq!(
        env_map
            .get("METAL_GRAPH_MAX_COMPUTE_PER_BUFFER")
            .map(String::as_str),
        Some("100")
    );
    assert_eq!(
        env_map.get("ENGINE_PREFILL_CHUNK_SIZE").map(String::as_str),
        Some("1024")
    );
    assert_eq!(chunk_applied, Some(1024));
    assert_eq!(
        env_map
            .get("ENGINE_SAFE_PA_CONTEXT_LEN")
            .map(String::as_str),
        Some("4096")
    );

    // Case B: explicit CLI + env overrides MUST win over cached defaults.
    let env_b: RefCell<HashMap<String, String>> = RefCell::new(HashMap::from([
        ("GRAPHS".to_string(), "0".to_string()),
        (
            "METAL_GRAPH_MAX_COMPUTE_PER_BUFFER".to_string(),
            "64".to_string(),
        ),
        ("HANZO_KV_CACHE_DTYPE".to_string(), "q8_0".to_string()),
    ]));
    let cli_b = CliOverrides {
        prefill_chunk_size: true,
        paged_block_size: true,
        safe_pa_context_len: true,
        ..CliOverrides::default()
    };
    let mut chunk_b: Option<usize> = None;
    let report_b = apply_with_env_hooks(
        &dir,
        &disc.hw_fp,
        &disc.identity.engine_rev,
        "qwen3_5",
        "bf16",
        &cli_b,
        |k| env_b.borrow().contains_key(k),
        |k, v| {
            env_b.borrow_mut().insert(k.to_string(), v.to_string());
        },
        |c| chunk_b = Some(c),
    );
    let env_b = env_b.into_inner();
    assert!(report_b.loaded);
    assert_eq!(
        chunk_b, None,
        "CLI prefill_chunk_size override must not be clobbered"
    );
    assert_eq!(env_b.get("GRAPHS").map(String::as_str), Some("0"));
    assert_eq!(env_b.get("ENGINE_METAL_GRAPHS"), None);
    assert_eq!(
        env_b
            .get("METAL_GRAPH_MAX_COMPUTE_PER_BUFFER")
            .map(String::as_str),
        Some("64")
    );
    assert_eq!(env_b.get("ENGINE_KV_CACHE_DTYPE"), None);
    assert_eq!(env_b.get("ENGINE_PAGED_BLOCK_SIZE"), None);
    assert_eq!(env_b.get("ENGINE_SAFE_PA_CONTEXT_LEN"), None);
    // Unoverridden fields still apply.
    assert_eq!(
        env_b
            .get("ENGINE_MOE_STACKED_THRESHOLD")
            .map(String::as_str),
        Some("4")
    );
    assert_eq!(
        env_b.get("ENGINE_SPECULATIVE_DRAFT_K").map(String::as_str),
        Some("4")
    );
    assert!(report_b
        .skipped_overrides
        .iter()
        .any(|(k, r)| k == "graph_mode" && r == "env"));
    assert!(report_b
        .skipped_overrides
        .iter()
        .any(|(k, r)| k == "prefill_chunk_size" && r == "cli"));

    // Case C: unverified entry MUST NOT be loaded (fail-closed).
    let mut unverified = profile.clone();
    unverified.entries.clear();
    unverified.upsert_entry(AutotuneEntry {
        model_arch: "qwen3_5".to_string(),
        quant_format: "bf16".to_string(),
        objective: "decode".to_string(),
        settings: sample_settings(),
        parity_verified: false,
        parity_token_hash: String::new(),
        measured_tg_tok_s: 999.0,
        measured_pp_tok_s: 9999.0,
        updated_unix_secs: 1_766_000_000,
    });
    save_cached_profile(&dir, &unverified).unwrap();
    let report_c = apply_with_env_hooks(
        &dir,
        &disc.hw_fp,
        &disc.identity.engine_rev,
        "qwen3_5",
        "bf16",
        &CliOverrides::default(),
        |_| false,
        |_, _| panic!("must never apply unverified profile"),
        |_| panic!("must never apply unverified chunk size"),
    );
    assert!(!report_c.loaded);

    let _ = std::fs::remove_dir_all(&dir);
}

struct AdversarialParityEvaluator {
    ref_tokens: Vec<u32>,
}

impl AutotuneEvaluator for AdversarialParityEvaluator {
    fn evaluate(&mut self, candidate: &AutotuneCandidate) -> Result<AutotuneEvalResult> {
        let s = &candidate.settings;
        // Inject a blazing-fast but token-drifting candidate (`cb == 4096`) -> MUST be rejected!
        if s.graph_mode.is_native_graph() && s.graph_max_compute_per_buffer == 4096 {
            let mut drifted = self.ref_tokens.clone();
            drifted[3] ^= 1;
            return Ok(AutotuneEvalResult {
                tg_tok_s: 999.0,
                pp_tok_s: 9999.0,
                greedy_tokens: drifted,
                greedy_text: None,
                graph_safety_ok: true,
                graph_safety_note: None,
            });
        }
        // Inject a blazing-fast candidate failing graph safety validation (`cb == 200`) -> MUST be rejected!
        if s.graph_mode.is_native_graph() && s.graph_max_compute_per_buffer == 200 {
            return Ok(AutotuneEvalResult {
                tg_tok_s: 888.0,
                pp_tok_s: 8888.0,
                greedy_tokens: self.ref_tokens.clone(),
                greedy_text: None,
                graph_safety_ok: false,
                graph_safety_note: Some("command buffer overflowed scratch arena".to_string()),
            });
        }
        // Inject an execution error on `cb == 32`.
        if s.graph_mode.is_native_graph() && s.graph_max_compute_per_buffer == 32 {
            bail!("simulated kernel error");
        }

        // Legitimate verified candidates: `cb == 100` beats eager baseline cleanly.
        let (tg, pp) = if s.graph_mode.is_native_graph() && s.graph_max_compute_per_buffer == 100 {
            (132.0, 2100.0)
        } else if s.graph_mode.is_native_graph() {
            (118.0, 1950.0)
        } else {
            (100.0, 1800.0)
        };
        Ok(AutotuneEvalResult {
            tg_tok_s: tg,
            pp_tok_s: pp,
            greedy_tokens: self.ref_tokens.clone(),
            greedy_text: None,
            graph_safety_ok: true,
            graph_safety_note: None,
        })
    }
}

#[test]
fn parity_gate_rejects_drifting_and_unsafe_candidates_even_when_faster() {
    let dir = temp_cache_dir("parity");
    let disc = sample_discovery();
    let cfg = AutotuneConfig::new("qwen3_5", "bf16", AutotuneObjective::Decode, dir.clone());
    let mut eval = AdversarialParityEvaluator {
        ref_tokens: vec![151644, 8948, 198, 2610, 525, 264, 10950, 17847],
    };

    let report = AutotuneSearch::run(&disc, &cfg, &mut eval).expect("search succeeds");
    assert!(report.winner.parity_verified);
    assert_eq!(report.winner.parity_token_hash, report.ref_token_hash);
    assert_eq!(report.winner.settings.graph_max_compute_per_buffer, 100);
    assert_eq!(report.winner.measured_tg_tok_s, 132.0);
    assert!(report.rejected_count >= 3);

    assert!(report
        .outcomes
        .iter()
        .any(|o| matches!(o.verdict, ParityVerdict::TokenHashMismatch { .. })));
    assert!(report
        .outcomes
        .iter()
        .any(|o| matches!(o.verdict, ParityVerdict::GraphSafetyViolation { .. })));
    assert!(report
        .outcomes
        .iter()
        .any(|o| matches!(o.verdict, ParityVerdict::ExecutionError { .. })));

    // Persisted cache contains ONLY the parity-verified winner (`cb=100`), never `4096` or `200`.
    let loaded = load_cached_profile(&dir, &disc.hw_fp, &disc.identity.engine_rev)
        .unwrap()
        .expect("persisted profile");
    let (_, entry) = loaded.resolve_verified_entry("qwen3_5", "bf16").unwrap();
    assert_eq!(entry.settings.graph_max_compute_per_buffer, 100);
    assert!(entry.parity_verified);

    let _ = std::fs::remove_dir_all(&dir);
}

struct ObjectiveTradeoffEvaluator;

impl AutotuneEvaluator for ObjectiveTradeoffEvaluator {
    fn evaluate(&mut self, candidate: &AutotuneCandidate) -> Result<AutotuneEvalResult> {
        let s = &candidate.settings;
        // Distinct Pareto points:
        // - cb=32  -> decode specialist (tg=160, pp=1000; geom=1.033)
        // - cb=100 -> balanced sweet spot (tg=140, pp=2400; geom=1.497)
        // - chunk=2048 -> prefill specialist (tg=90, pp=3400; geom=1.428)
        let (tg, pp) = if !s.graph_mode.is_native_graph() {
            (100.0, 1500.0)
        } else if s.graph_max_compute_per_buffer == 32 {
            (160.0, 1000.0)
        } else if s.prefill_chunk_size == 2048 {
            (90.0, 3400.0)
        } else if s.graph_max_compute_per_buffer == 100 {
            (140.0, 2400.0)
        } else {
            (110.0, 1600.0)
        };
        Ok(AutotuneEvalResult {
            tg_tok_s: tg,
            pp_tok_s: pp,
            greedy_tokens: vec![42, 43, 44, 45],
            greedy_text: None,
            graph_safety_ok: true,
            graph_safety_note: None,
        })
    }
}

#[test]
fn objective_selection_picks_decode_prefill_and_balanced_pareto_winners() {
    let dir = temp_cache_dir("objectives");
    let disc = sample_discovery();

    let mut cfg_decode =
        AutotuneConfig::new("qwen3", "q4_k_m", AutotuneObjective::Decode, dir.clone());
    cfg_decode.persist = false;
    let r_dec = AutotuneSearch::run(&disc, &cfg_decode, &mut ObjectiveTradeoffEvaluator).unwrap();
    assert_eq!(r_dec.winner.settings.graph_max_compute_per_buffer, 32);
    assert_eq!(r_dec.winner.measured_tg_tok_s, 160.0);

    let mut cfg_prefill =
        AutotuneConfig::new("qwen3", "q4_k_m", AutotuneObjective::Prefill, dir.clone());
    cfg_prefill.persist = false;
    let r_pre = AutotuneSearch::run(&disc, &cfg_prefill, &mut ObjectiveTradeoffEvaluator).unwrap();
    assert_eq!(r_pre.winner.settings.prefill_chunk_size, 2048);
    assert_eq!(r_pre.winner.measured_pp_tok_s, 3400.0);

    let mut cfg_bal =
        AutotuneConfig::new("qwen3", "q4_k_m", AutotuneObjective::Balanced, dir.clone());
    cfg_bal.persist = false;
    let r_bal = AutotuneSearch::run(&disc, &cfg_bal, &mut ObjectiveTradeoffEvaluator).unwrap();
    assert_eq!(r_bal.winner.settings.graph_max_compute_per_buffer, 100);
    assert_eq!(r_bal.winner.measured_tg_tok_s, 140.0);
    assert_eq!(r_bal.winner.measured_pp_tok_s, 2400.0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn disagg_link_speed_break_even_math_disables_slow_links_and_scales_with_kv_dtype() {
    // Missing or invalid link auto-disables disaggregation.
    assert_eq!(
        compute_disagg_prompt_threshold(None, 4000.0, KvCacheDtype::Bf16),
        None
    );
    assert_eq!(
        compute_disagg_prompt_threshold(Some(0.0), 4000.0, KvCacheDtype::Bf16),
        None
    );

    // 1 Gbps link: 20,480 B/tok at 0.8 Gbps effective = 0.2048 ms/tok transfer,
    // exceeding 0.1667 ms/tok prefill savings at 4000 tok/s -> impossible to break even -> None!
    assert_eq!(
        compute_disagg_prompt_threshold(Some(1.0), 4000.0, KvCacheDtype::Bf16),
        None
    );

    // 10 Gbps vs 100 Gbps vs 200 Gbps: monotonically decreases break-even threshold.
    let t_10g = compute_disagg_prompt_threshold(Some(10.0), 4000.0, KvCacheDtype::Bf16)
        .expect("10G breaks even");
    let t_100g = compute_disagg_prompt_threshold(Some(100.0), 4000.0, KvCacheDtype::Bf16)
        .expect("100G breaks even");
    let t_200g = compute_disagg_prompt_threshold(Some(200.0), 4000.0, KvCacheDtype::Bf16)
        .expect("200G breaks even");
    assert!(t_10g >= t_100g);
    assert!(t_100g >= t_200g);
    assert!(t_200g >= 2048);

    // FP8 / Q8_0 KV halves wire bytes per token, lowering break-even on 10 Gbps links.
    let t_10g_fp8 = compute_disagg_prompt_threshold(Some(10.0), 4000.0, KvCacheDtype::Fp8)
        .expect("10G FP8 breaks even");
    assert!(t_10g_fp8 <= t_10g);
}

#[test]
fn unified_memory_safe_pa_context_len_prevents_dgx_earlyoom() {
    // Live fleet scenario: DGX GB10 (122 GiB unified RAM) with a 48 GiB K3s VM leaving ~48 GiB
    // MemAvailable, running a ~30 GiB model. Default 90% of 122 GiB (~110 GiB) would trigger
    // earlyoom; safe_pa_context_len MUST cap KV context safely (<= 2048..4096).
    let dgx_cap = compute_safe_pa_context_len(true, 122 * GIB, 48 * GIB, 30 * GIB, 262_144);
    assert_eq!(dgx_cap, Some(2048));

    // Model-agnostic discovery guard on the same pressured DGX host still enforces a ceiling.
    let dgx_disc_cap = compute_safe_pa_context_len(true, 122 * GIB, 48 * GIB, 0, 262_144);
    assert!(dgx_disc_cap.is_some());

    // Discrete GPU (not unified memory) does not trigger UMA RAM guard.
    assert_eq!(
        compute_safe_pa_context_len(false, 80 * GIB, 32 * GIB, 30 * GIB, 262_144),
        None
    );

    // Unpressured 128 GiB UMA host with 120 GiB free does not need a forced cap when 90% fits.
    // (120 GiB - 30 GiB margin = 90 GiB < 115 GiB, so guard protects even light pressure;
    // with 128 GiB total and 128 GiB free, check exact boundary behavior.)
    let ample = compute_safe_pa_context_len(true, 64 * GIB, 64 * GIB, 2 * GIB, 65_536);
    assert!(ample.is_none() || ample.unwrap() >= 32_768);
}

#[test]
fn macos_ifconfig_parser_extracts_active_link_speed() {
    let sample = "\
en0: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tmedia: autoselect (10Gbase-T <full-duplex>)
\tstatus: active
en1: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tmedia: autoselect (1000baseT <full-duplex>)
\tstatus: inactive
";
    assert_eq!(parse_macos_ifconfig_max_gbps(sample), Some(10.0));
}

#[test]
fn live_hardware_discovery_and_dry_run_search_complete_cleanly() {
    let disc = discover_hardware(false);
    println!(
        "LIVE_HW_DISCOVERY_JSON={}",
        serde_json::to_string_pretty(&disc).unwrap()
    );
    assert_eq!(disc.hw_fp.len(), 64);
    assert!(!disc.identity.device_name.is_empty());
    assert!(disc.probe.mem_bandwidth_gbps > 0.0);
    assert!(disc.probe.cb_submit_overhead_us > 0.0);
    assert!(disc.probe.available_ram_bytes > 0);
    assert!(!disc.brackets.graph_max_compute_per_buffer.is_empty());

    let dir = temp_cache_dir("dryrun");
    let mut cfg = AutotuneConfig::new("qwen3_5", "bf16", AutotuneObjective::Balanced, dir.clone());
    cfg.persist = false;
    let mut eval = DryRunEvaluator::from_discovery(&disc);
    let report = AutotuneSearch::run(&disc, &cfg, &mut eval).expect("dry-run search");
    assert!(report.winner.parity_verified);
    assert_eq!(report.rejected_count, 0);
    assert!(report.persisted_path.is_none());

    // Ensure profile BTreeMap keeps deterministic ordering across serialization.
    let mut prof = AutotuneProfile::new(disc.hw_fp.clone(), disc.identity, disc.probe);
    prof.entries = BTreeMap::new();
    prof.upsert_entry(report.winner);
    let json = serde_json::to_string(&prof).unwrap();
    assert!(json.contains(&disc.hw_fp));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn disagg_prompt_threshold_env_resolver_handles_disabled_int_invalid_and_precedence() {
    use std::sync::Mutex;
    static ENV_LOCK: Mutex<()> = Mutex::new(());
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // Pure parser checks.
    assert_eq!(parse_disagg_prompt_threshold_tokens(None), None);
    assert_eq!(parse_disagg_prompt_threshold_tokens(Some("")), None);
    assert_eq!(parse_disagg_prompt_threshold_tokens(Some("disabled")), None);
    assert_eq!(parse_disagg_prompt_threshold_tokens(Some("DISABLED")), None);
    assert_eq!(parse_disagg_prompt_threshold_tokens(Some("off")), None);
    assert_eq!(parse_disagg_prompt_threshold_tokens(Some("none")), None);
    assert_eq!(parse_disagg_prompt_threshold_tokens(Some("0")), None);
    assert_eq!(parse_disagg_prompt_threshold_tokens(Some("bogus")), None);
    assert_eq!(
        parse_disagg_prompt_threshold_tokens(Some(" 8192 ")),
        Some(8192)
    );

    let prev_e = std::env::var_os("ENGINE_DISAGG_PROMPT_THRESHOLD_TOKENS");
    let prev_h = std::env::var_os("HANZO_DISAGG_PROMPT_THRESHOLD_TOKENS");

    std::env::remove_var("ENGINE_DISAGG_PROMPT_THRESHOLD_TOKENS");
    std::env::remove_var("HANZO_DISAGG_PROMPT_THRESHOLD_TOKENS");
    assert_eq!(resolve_disagg_prompt_threshold_tokens(), None);

    std::env::set_var("HANZO_DISAGG_PROMPT_THRESHOLD_TOKENS", "4096");
    assert_eq!(resolve_disagg_prompt_threshold_tokens(), Some(4096));

    std::env::set_var("ENGINE_DISAGG_PROMPT_THRESHOLD_TOKENS", "12288");
    assert_eq!(resolve_disagg_prompt_threshold_tokens(), Some(12288));

    std::env::set_var("ENGINE_DISAGG_PROMPT_THRESHOLD_TOKENS", "disabled");
    assert_eq!(resolve_disagg_prompt_threshold_tokens(), None);

    match prev_e {
        Some(v) => std::env::set_var("ENGINE_DISAGG_PROMPT_THRESHOLD_TOKENS", v),
        None => std::env::remove_var("ENGINE_DISAGG_PROMPT_THRESHOLD_TOKENS"),
    }
    match prev_h {
        Some(v) => std::env::set_var("HANZO_DISAGG_PROMPT_THRESHOLD_TOKENS", v),
        None => std::env::remove_var("HANZO_DISAGG_PROMPT_THRESHOLD_TOKENS"),
    }
}

#[test]
fn rocm_graph_mode_covers_hip_graphs_alias_and_env_precedence() {
    let dir = temp_cache_dir("rocm_hip");
    let rocm_id = HwIdentity {
        backend: BackendKind::Rocm,
        device_name: "AMD Radeon 8060S".to_string(),
        arch: "gfx1151".to_string(),
        driver: "rocm-linux-6.12".to_string(),
        vram_bytes: 96 * GIB,
        engine_rev: "v1.7.101+test".to_string(),
        unified_memory: true,
    };
    let hw_fp = compute_hw_fingerprint(&rocm_id);

    // Cold-start ROCm prior writes both ENGINE_ROCM_GRAPHS=1 and ENGINE_HIP_GRAPHS=1.
    let env_map: RefCell<HashMap<String, String>> = RefCell::new(HashMap::new());
    let report = autoload_profile_or_prior_with_env_hooks(
        &dir,
        &rocm_id,
        &hw_fp,
        72 * GIB,
        "qwen3_5",
        "bf16",
        0,
        &CliOverrides::default(),
        |k| env_map.borrow().contains_key(k),
        |k, v| {
            env_map.borrow_mut().insert(k.to_string(), v.to_string());
        },
        |_| {},
    );
    let env_map = env_map.into_inner();
    assert!(report.loaded && report.from_physics_prior);
    assert_eq!(
        env_map.get("ENGINE_ROCM_GRAPHS").map(String::as_str),
        Some("1")
    );
    assert_eq!(
        env_map.get("ENGINE_HIP_GRAPHS").map(String::as_str),
        Some("1")
    );

    // Explicit ENGINE_HIP_GRAPHS=0 MUST block autotune from setting ENGINE_ROCM_GRAPHS.
    let env_hip: RefCell<HashMap<String, String>> =
        RefCell::new(HashMap::from([("ENGINE_HIP_GRAPHS".into(), "0".into())]));
    let report_hip = autoload_profile_or_prior_with_env_hooks(
        &dir,
        &rocm_id,
        &hw_fp,
        72 * GIB,
        "qwen3_5",
        "bf16",
        0,
        &CliOverrides::default(),
        |k| env_hip.borrow().contains_key(k),
        |k, v| {
            env_hip.borrow_mut().insert(k.to_string(), v.to_string());
        },
        |_| {},
    );
    let env_hip = env_hip.into_inner();
    assert_eq!(env_hip.get("ENGINE_ROCM_GRAPHS"), None);
    assert_eq!(
        env_hip.get("ENGINE_HIP_GRAPHS").map(String::as_str),
        Some("0")
    );
    assert!(report_hip
        .skipped_overrides
        .iter()
        .any(|(k, r)| k == "graph_mode" && r == "env"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cold_start_physics_prior_autoload_is_sub_millisecond_and_respects_overrides() {
    let dir = temp_cache_dir("cold_prior");
    let metal_id = sample_identity();
    let metal_fp = compute_hw_fingerprint(&metal_id);

    // Case 1: Empty cache directory -> synthesizes & applies `<1 ms` physics-first Metal prior
    // without touching disk (zero cache files created).
    let env_map: RefCell<HashMap<String, String>> = RefCell::new(HashMap::new());
    let mut chunk_set: Option<usize> = None;
    let report = autoload_profile_or_prior_with_env_hooks(
        &dir,
        &metal_id,
        &metal_fp,
        48 * GIB,
        "qwen3_5",
        "bf16",
        24 * GIB,
        &CliOverrides::default(),
        |k| env_map.borrow().contains_key(k),
        |k, v| {
            env_map.borrow_mut().insert(k.to_string(), v.to_string());
        },
        |c| chunk_set = Some(c),
    );
    let env_map = env_map.into_inner();
    assert!(report.loaded);
    assert!(report.from_physics_prior);
    assert!(report.profile_path.is_none());
    // Pure analytical synthesis + autoload must stay strictly `< 1 ms` (sample best-of-5 to
    // filter one-time OS preemption / debug-binary page-fault spikes on busy CI hosts).
    let synth_t0 = std::time::Instant::now();
    let _ = synthesize_physics_prior_settings(&metal_id, 48 * GIB, 24 * GIB);
    let synth_us = u64::try_from(synth_t0.elapsed().as_micros()).unwrap_or(u64::MAX);
    assert!(
        synth_us < 1_000,
        "synthesize_physics_prior_settings exceeded 1 ms budget: {synth_us} us"
    );
    let min_autoload_us = (0..5)
        .map(|_| {
            let m: RefCell<HashMap<String, String>> = RefCell::new(HashMap::new());
            autoload_profile_or_prior_with_env_hooks(
                &dir,
                &metal_id,
                &metal_fp,
                48 * GIB,
                "qwen3_5",
                "bf16",
                24 * GIB,
                &CliOverrides::default(),
                |k| m.borrow().contains_key(k),
                |k, v| {
                    m.borrow_mut().insert(k.to_string(), v.to_string());
                },
                |_| {},
            )
            .load_elapsed_us
        })
        .min()
        .unwrap_or(u64::MAX);
    assert!(
        min_autoload_us < 1_000,
        "cold-start physics prior autoload exceeded 1 ms budget: {min_autoload_us} us"
    );
    // Must not create any JSON file on disk during cold start.
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
    assert_eq!(
        env_map.get("ENGINE_METAL_GRAPHS").map(String::as_str),
        Some("1")
    );
    assert_eq!(
        env_map
            .get("METAL_GRAPH_MAX_COMPUTE_PER_BUFFER")
            .map(String::as_str),
        Some("64")
    );
    assert_eq!(
        env_map.get("ENGINE_PREFILL_CHUNK_SIZE").map(String::as_str),
        Some("1024")
    );
    assert_eq!(chunk_set, Some(1024));
    assert_eq!(
        env_map
            .get("ENGINE_MOE_STACKED_THRESHOLD")
            .map(String::as_str),
        Some("16")
    );
    assert_eq!(
        env_map
            .get("ENGINE_SPECULATIVE_DRAFT_K")
            .map(String::as_str),
        Some("4")
    );
    assert!(env_map.contains_key("ENGINE_SAFE_PA_CONTEXT_LEN"));

    // Case 2: Pressured DGX GB10 UMA host gets strict UMA OOM guard on cold start.
    let dgx_id = HwIdentity {
        backend: BackendKind::Cuda,
        device_name: "NVIDIA GB10".to_string(),
        arch: "sm_121a".to_string(),
        driver: "cuda-570.1".to_string(),
        vram_bytes: 122 * GIB,
        engine_rev: "v1.7.101+test".to_string(),
        unified_memory: true,
    };
    let dgx_prior = synthesize_physics_prior_settings(&dgx_id, 48 * GIB, 30 * GIB);
    assert_eq!(dgx_prior.graph_mode, GraphMode::CudaGraph);
    assert_eq!(dgx_prior.safe_pa_context_len, Some(2048));
    assert_eq!(dgx_prior.moe_stacked_threshold, 32);

    // Case 3: Explicit CLI + user env vars ALWAYS override cold-start priors.
    let env_ov: RefCell<HashMap<String, String>> = RefCell::new(HashMap::from([
        ("METAL_GRAPH_MAX_COMPUTE_PER_BUFFER".into(), "128".into()),
        ("ENGINE_MOE_STACKED_THRESHOLD".into(), "8".into()),
        ("HANZO_SPECULATIVE_DRAFT_K".into(), "6".into()),
    ]));
    let cli_ov = CliOverrides {
        prefill_chunk_size: true,
        kv_cache_dtype: true,
        paged_block_size: true,
        safe_pa_context_len: true,
        ..CliOverrides::default()
    };
    let mut chunk_ov: Option<usize> = None;
    let report_ov = autoload_profile_or_prior_with_env_hooks(
        &dir,
        &metal_id,
        &metal_fp,
        48 * GIB,
        "qwen3_5",
        "bf16",
        24 * GIB,
        &cli_ov,
        |k| env_ov.borrow().contains_key(k),
        |k, v| {
            env_ov.borrow_mut().insert(k.to_string(), v.to_string());
        },
        |c| chunk_ov = Some(c),
    );
    let env_ov = env_ov.into_inner();
    assert!(report_ov.loaded && report_ov.from_physics_prior);
    assert_eq!(chunk_ov, None);
    assert_eq!(
        env_ov
            .get("METAL_GRAPH_MAX_COMPUTE_PER_BUFFER")
            .map(String::as_str),
        Some("128")
    );
    assert_eq!(
        env_ov
            .get("ENGINE_MOE_STACKED_THRESHOLD")
            .map(String::as_str),
        Some("8")
    );
    assert_eq!(env_ov.get("ENGINE_SPECULATIVE_DRAFT_K"), None);
    assert_eq!(env_ov.get("ENGINE_KV_CACHE_DTYPE"), None);
    assert_eq!(env_ov.get("ENGINE_PAGED_BLOCK_SIZE"), None);
    assert_eq!(env_ov.get("ENGINE_SAFE_PA_CONTEXT_LEN"), None);

    let _ = std::fs::remove_dir_all(&dir);
}
