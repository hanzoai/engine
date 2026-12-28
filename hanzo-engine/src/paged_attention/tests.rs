use super::*;
use std::sync::Mutex;

static KV_ENV_LOCK: Mutex<()> = Mutex::new(());

/// GB10: MemTotal 127,600,508 KiB. Serving Qwen3.8-Flash-Next at 1,048,576 bf16 tokens with 8
/// sequences: 77,632,650,240 B of weights, 27,456 B of KV per token, and fixed memory of 8 x
/// 2 x 116,379,648 B of recurrent state plus 1 GiB of prefix snapshots and 3.5 GiB runtime.
fn gb10(fraction: f64) -> anyhow::Result<usize> {
    let mem_total = 127_600_508usize * 1024;
    let ceiling = (mem_total as f64 * fraction) as usize;
    let fixed = 8 * 2 * 116_379_648 + (1 << 30) + (7 << 29);
    plan_unified(
        ceiling,
        77_632_650_240,
        fixed,
        KvRequest::Tokens(1_048_576),
        27_456,
    )
    .map(|kv| ceiling - 77_632_650_240 - fixed - kv)
}

#[test]
fn vulkan_budget_auto_selects_int8_kv_out_of_box() {
    assert_eq!(
        resolve_cache_type_for_budget(PagedCacheType::Auto, true, 16.0),
        PagedCacheType::Int8
    );
    assert_eq!(
        resolve_cache_type_for_budget(PagedCacheType::Auto, true, 12.0),
        PagedCacheType::Int8
    );
    assert_eq!(
        resolve_cache_type_for_budget(PagedCacheType::Auto, true, 128.0),
        PagedCacheType::Auto
    );
    assert_eq!(
        resolve_cache_type_for_budget(PagedCacheType::F8E4M3, true, 16.0),
        PagedCacheType::F8E4M3
    );
    assert_eq!(
        resolve_cache_type_for_budget(PagedCacheType::Auto, false, 16.0),
        PagedCacheType::Auto
    );
}

#[test]
fn unified_plan_fits_1m_at_090() {
    let left = gb10(0.90).expect("1M fits at 0.90");
    assert!(
        left >= 4 << 30,
        "only {:.2} GiB of ceiling left",
        left as f64 / (1u64 << 30) as f64
    );
}

/// Only the cache's start has to fit at load: a 1M limit is taken where 1M of KV would not
/// fit, and refused where not even the start does.
#[test]
fn unified_plan_admits_a_limit_by_its_start() {
    let gib = 1usize << 30;
    let plan = |ceiling| plan_unified(ceiling, 20 * gib, 0, KvRequest::Tokens(1_048_576), 20_000);
    assert_eq!(plan(24 * gib).unwrap(), 1_048_576 * 20_000);
    let err = plan(21 * gib)
        .expect_err("the start must not fit")
        .to_string();
    assert!(err.contains("GiB short"), "{err}");
}

#[test]
fn unified_plan_auto_is_demand_capped() {
    // demand below room: the demand; demand above room: the room; floor above room: error
    let r = plan_unified(
        100,
        20,
        10,
        KvRequest::Auto {
            demand: 5,
            floor: 2,
        },
        4,
    )
    .unwrap();
    assert_eq!(r, 20);
    let r = plan_unified(
        100,
        20,
        10,
        KvRequest::Auto {
            demand: 50,
            floor: 2,
        },
        4,
    )
    .unwrap();
    assert_eq!(r, 70);
    assert!(plan_unified(
        100,
        20,
        10,
        KvRequest::Auto {
            demand: 50,
            floor: 20
        },
        4
    )
    .is_err());
    assert!(plan_unified(100, 20, 10, KvRequest::Bytes(71), 4).is_err());
    assert_eq!(
        plan_unified(100, 20, 10, KvRequest::Bytes(70), 4).unwrap(),
        70
    );
}

/// Qwen3.5-27B shape: 64 decoder layers, 4 KV heads of 128, of which 16 are full attention.
fn dense() -> ModelConfigMetadata {
    ModelConfigMetadata {
        max_seq_len: 262144,
        num_layers: 64,
        hidden_size: 4096,
        num_kv_heads: 4,
        num_attn_heads: 32,
        sliding_window: None,
        k_head_dim: 128,
        v_head_dim: 128,
        kv_cache_layout: KvCacheLayout::StandardNoFlashInfer,
    }
}

fn hybrid() -> KvLayers<ModelConfigMetadata> {
    KvLayers::new(dense(), (0..64).filter(|i| (i + 1) % 4 == 0).collect())
}

fn blocks(config: &dyn ModelConfigLike, mem_gpu: MemoryGpuConfig) -> usize {
    let _g = KV_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    calculate_cache_config(
        mem_gpu,
        Some(32),
        DType::BF16,
        PagedCacheType::Auto,
        config,
        &Device::Cpu,
        &[None],
        true,
        None,
        None,
    )
    .unwrap()
    .num_gpu_blocks
}

#[test]
fn hybrid_caches_only_its_attention_layers() {
    assert_eq!(hybrid().kv_layers().len(), 16);
    assert_eq!(
        blocks(&hybrid(), MemoryGpuConfig::MbAmount(8192)),
        4 * blocks(&dense(), MemoryGpuConfig::MbAmount(8192))
    );
}

#[test]
fn hybrid_context_costs_a_quarter_of_the_bytes() {
    let bytes =
        |config: &dyn ModelConfigLike| ctxt_to_blocks!(262144usize, 2usize, 32usize, config);
    // 16 layers x 2 (K,V) x 4 kv heads x 128 head dim x 2 bytes = 32 KB/token.
    assert_eq!(bytes(&hybrid()), 262144 * 32 * 1024);
    assert_eq!(bytes(&dense()), 4 * bytes(&hybrid()));
}

/// zen6 shape: 48 decoder layers with gated attention (2 KV heads of 256) at every
/// fourth, and after them each attention layer's QSA index cache (1 head of 128) at
/// `48 + layer`, read by that layer.
pub(super) struct Indexed;

impl Indexed {
    const DEPTH: usize = 48;

    fn attention() -> impl Iterator<Item = usize> {
        (0..Self::DEPTH).filter(|i| (i + 1) % 4 == 0)
    }
}

impl ModelConfigLike for Indexed {
    fn max_seq_len(&self) -> usize {
        262144
    }
    fn num_layers(&self) -> usize {
        Self::DEPTH
    }
    fn hidden_size(&self) -> usize {
        2560
    }
    fn num_kv_heads(&self) -> usize {
        2
    }
    fn num_attn_heads(&self) -> usize {
        24
    }
    fn k_head_dim(&self) -> usize {
        256
    }
    fn v_head_dim(&self) -> usize {
        256
    }
    fn num_kv_heads_for_layer(&self, layer_idx: usize) -> usize {
        if layer_idx < Self::DEPTH {
            2
        } else {
            1
        }
    }
    fn k_head_dim_for_layer(&self, layer_idx: usize) -> usize {
        if layer_idx < Self::DEPTH {
            256
        } else {
            128
        }
    }
    fn v_head_dim_for_layer(&self, layer_idx: usize) -> usize {
        self.k_head_dim_for_layer(layer_idx)
    }
    fn kv_layers(&self) -> Vec<usize> {
        Self::attention()
            .chain(Self::attention().map(|l| Self::DEPTH + l))
            .collect()
    }
    fn kv_reader(&self, layer_idx: usize) -> Option<usize> {
        Some(layer_idx % Self::DEPTH)
    }
}

/// The budget as it was before entries were sized per layer: every entry charged the model's
/// one `2 * kv_heads * max(k, v)`, or its MLA latent row.
fn uniform(config: &ModelConfigMetadata, mb: usize) -> usize {
    let row = match config.kv_cache_layout {
        KvCacheLayout::Mla {
            kv_lora_rank,
            kpe_head_dim,
        } => kv_lora_rank + kpe_head_dim,
        _ => 2 * config.num_kv_heads * config.k_head_dim.max(config.v_head_dim),
    };
    let entries = config.kv_layers().len();
    mb * SIZE_IN_MB / 2 / 32 / entries / row
}

#[test]
fn uniform_models_keep_their_block_counts() {
    let mla = ModelConfigMetadata {
        num_layers: 61,
        kv_cache_layout: KvCacheLayout::Mla {
            kv_lora_rank: 512,
            kpe_head_dim: 64,
        },
        ..dense()
    };
    // Absorbed-MLA GGUF shape: one head, K wider than V.
    let absorbed = ModelConfigMetadata {
        num_kv_heads: 1,
        k_head_dim: 576,
        v_head_dim: 512,
        ..dense()
    };
    for config in [&dense(), &mla, &absorbed] {
        for mb in [7, 8192, 12345, 65536] {
            assert_eq!(
                blocks(config, MemoryGpuConfig::MbAmount(mb)),
                uniform(config, mb)
            );
        }
    }
    for mb in [7, 8192, 12345] {
        let hybrid = hybrid();
        let entries = hybrid.kv_layers().len();
        assert_eq!(
            blocks(&hybrid, MemoryGpuConfig::MbAmount(mb)),
            mb * SIZE_IN_MB / 2 / 32 / entries / (2 * 4 * 128)
        );
    }
    for toks in [4096, 100_003, 262144] {
        let mb = toks * 2 * 64 * (2 * 4 * 128) / SIZE_IN_MB;
        assert_eq!(
            blocks(&dense(), MemoryGpuConfig::ContextSize(toks)),
            uniform(&dense(), mb)
        );
    }
}

#[test]
fn mixed_cache_charges_each_entry_its_own_size() {
    // 12 x 2 (K,V) x 2 heads x 256 + 12 x 2 x 1 head x 128 elements per token.
    let row = 12 * 1024 + 12 * 256;
    assert_eq!(Indexed.kv_layers().len(), 24);
    assert_eq!(Indexed.kv_cache_elements_per_token(), row);
    for mb in [7, 8192, 12345] {
        let charged = blocks(&Indexed, MemoryGpuConfig::MbAmount(mb));
        assert_eq!(charged, mb * SIZE_IN_MB / 2 / 32 / row);
        // Charging all 24 entries the attention layers' 1024 would have lost 3/8 of them.
        assert!(charged > mb * SIZE_IN_MB / 2 / 32 / 24 / 1024);
    }

    // What the engine allocates for those blocks is exactly what the budget charged.
    let cache = CacheConfig {
        block_size: 32,
        num_gpu_blocks: 3,
        cache_type: PagedCacheType::Auto,
        backing: Default::default(),
    };
    let engine = CacheEngine::new(&Indexed, &cache, DType::BF16, &Device::Cpu, vec![]).unwrap();
    let held: usize = engine
        .get_kv_cache()
        .iter()
        .map(|(k, v)| k.elem_count() + v.elem_count())
        .sum();
    assert_eq!(held, 3 * 32 * row);
}

#[test]
fn the_cache_grows_as_blocks_are_first_needed_and_keeps_what_it_held() {
    // Blocks of 16,384 tokens: the starting size is 4 of the 16 the limit allows.
    let cache = CacheConfig {
        block_size: STARTING_KV_TOKENS / 4,
        num_gpu_blocks: 16,
        cache_type: PagedCacheType::Auto,
        backing: Default::default(),
    };
    let engine = CacheEngine::new(&Indexed, &cache, DType::F32, &Device::Cpu, vec![]).unwrap();
    let held = |engine: &CacheEngine| engine.get_kv_cache()[3].0.dim(0).unwrap();
    assert_eq!((engine.blocks(), held(&engine)), (4, 4));

    let mut pool = block_pool::BlockPool::new(16, true, cache.block_size);
    pool.back_with(engine.clone());
    assert_eq!(pool.num_free_blocks(), 15);
    let first = pool.get_new_blocks(3).unwrap();
    assert!(first.iter().all(|&b| b < 4), "{first:?}");
    assert_eq!(engine.blocks(), 4);

    let mark = engine.get_kv_cache()[3]
        .0
        .narrow(0, 1, 1)
        .unwrap()
        .ones_like()
        .unwrap();
    engine.get_kv_cache()[3].0.slice_set(&mark, 0, 1).unwrap();

    let next = pool.get_new_blocks(2).unwrap();
    assert!(next.iter().all(|&b| (4..8).contains(&b)), "{next:?}");
    assert_eq!((engine.blocks(), held(&engine)), (8, 8));
    assert_eq!(pool.num_free_blocks(), 10);
    let kept = engine.get_kv_cache()[3].0.narrow(0, 1, 1).unwrap();
    let sum: f32 = kept.sum_all().unwrap().to_scalar().unwrap();
    assert_eq!(sum, mark.elem_count() as f32);

    assert!(pool.get_new_blocks(11).is_none());
    assert_eq!(pool.get_new_blocks(10).unwrap().len(), 10);
    assert_eq!((engine.blocks(), pool.num_free_blocks()), (16, 0));
}

#[test]
fn lazy_looped_cache_engine_allocates_pass0_only_until_higher_passes_requested() {
    // Zen7-Coder-35B-A3B shape: 40 base layers (10 full attn at 3,7,...,39), loop span 12..28
    // (width 16, 4 full attn per pass), max_passes = 9 -> 168 cache layers, 42 attn + 42 index.
    let base_layers = 40usize;
    let span_start = 12usize;
    let span_width = 16usize;
    let max_passes = 9usize;
    let cache_layers = base_layers + (max_passes - 1) * span_width;
    let is_attn = |l: usize| (l + 1) % 4 == 0;
    let mut attn_layers: Vec<usize> = (0..base_layers).filter(|&l| is_attn(l)).collect();
    for p in 1..max_passes {
        for off in 0..span_width {
            if is_attn(span_start + off) {
                attn_layers.push(base_layers + (p - 1) * span_width + off);
            }
        }
    }
    assert_eq!(attn_layers.len(), 42);

    let cfg = KvLayers::indexed(
        ModelConfigMetadata {
            max_seq_len: 1_048_576,
            num_layers: cache_layers,
            hidden_size: 2048,
            num_kv_heads: 2,
            num_attn_heads: 16,
            sliding_window: None,
            k_head_dim: 256,
            v_head_dim: 256,
            kv_cache_layout: KvCacheLayout::Standard,
        },
        &attn_layers,
        IndexEntries {
            num_layers: cache_layers,
            width: 128,
        },
    )
    .with_loop_span(base_layers, span_width);

    assert_eq!(cfg.kv_layers().len(), 84);
    // 42 * (2*2*256) + 42 * (2*1*128) = 42 * 1280 = 53,760 elements = 105 KiB/tok in BF16.
    assert_eq!(cfg.kv_cache_elements_per_token() * 2, 105 * 1024);

    let cache = CacheConfig {
        block_size: 32,
        num_gpu_blocks: 4,
        cache_type: PagedCacheType::Auto,
        backing: Default::default(),
    };
    let engine = CacheEngine::new(&cfg, &cache, DType::BF16, &Device::Cpu, vec![]).unwrap();
    let tokens = cache.num_gpu_blocks * cache.block_size;

    // Startup (passes=1): ONLY pass 0 (10 attn + 10 index = 25 KiB/tok) allocated; passes 1..8 = 0 B.
    assert_eq!(engine.allocated_bytes(), tokens * 25 * 1024);
    engine.ensure_passes(1).unwrap();
    assert_eq!(engine.allocated_bytes(), tokens * 25 * 1024);

    // Requesting passes=3 materializes ONLY pass 1 & pass 2 (+20 KiB/tok -> 45 KiB/tok).
    engine.ensure_passes(3).unwrap();
    assert_eq!(engine.allocated_bytes(), tokens * 45 * 1024);

    // Requesting passes=9 materializes all 9 passes (105 KiB/tok).
    engine.ensure_passes(9).unwrap();
    assert_eq!(engine.allocated_bytes(), tokens * 105 * 1024);

    // Unified memory 128 GB (ceiling=120 GiB, weights=20.84 GiB) with max_passes=9 (105 KiB/tok):
    // Explicit 65,536 context fits at 6.72 GiB, and Auto with floor=4096 caps cleanly to room
    // instead of crashing at 105 GiB.
    let ceiling = 120usize << 30;
    let weights = (20.84 * (1u64 << 30) as f64) as usize;
    let per_token = 105 * 1024;
    let kv_64k = plan_unified(ceiling, weights, 0, KvRequest::Tokens(65_536), per_token)
        .expect("64K context must fit on 128 GB unified memory");
    assert_eq!(kv_64k, 65_536 * per_token);
    let kv_auto = plan_unified(
        ceiling,
        weights,
        0,
        KvRequest::Auto {
            demand: 1_048_576,
            floor: 4096,
        },
        per_token,
    )
    .expect("Auto unified plan must fit room instead of OOMing at 105 GiB");
    assert_eq!(kv_auto, ceiling - weights);
}

#[test]
fn zen7_q4_and_q3_cache_engine_allocate_exact_compressed_bytes() {
    // Zen 7 full-attention KV: 10 layers x 2 kv_heads x 256 head_dim.
    let zen7 = KvLayers::new(
        ModelConfigMetadata {
            max_seq_len: 1_048_576,
            num_layers: 40,
            hidden_size: 2048,
            num_kv_heads: 2,
            num_attn_heads: 16,
            sliding_window: None,
            k_head_dim: 256,
            v_head_dim: 256,
            kv_cache_layout: KvCacheLayout::Standard,
        },
        (0..40).filter(|i| (i + 1) % 4 == 0).collect(),
    );
    assert_eq!(zen7.kv_layers().len(), 10);

    let bf16_bpt = PagedCacheType::Auto.bytes_per_token(&zen7, DType::BF16);
    let fp8_bpt = PagedCacheType::F8E4M3.bytes_per_token(&zen7, DType::BF16);
    let q4_bpt = PagedCacheType::Q4.bytes_per_token(&zen7, DType::BF16);
    let q3_bpt = PagedCacheType::Q3.bytes_per_token(&zen7, DType::BF16);

    assert_eq!(bf16_bpt, 20_480); // 20.00 GiB / 1M tokens
    assert_eq!(fp8_bpt, 10_240); // 10.00 GiB / 1M tokens
    assert_eq!(q4_bpt, 5_440); // 5.3125 GiB / 1M tokens
    assert_eq!(q3_bpt, 3_680); // 3.59375 GiB / 1M tokens

    assert!(fp8_bpt as f64 / q4_bpt as f64 >= 1.85);
    assert!(bf16_bpt as f64 / q4_bpt as f64 >= 3.70);
    assert!(fp8_bpt as f64 / q3_bpt as f64 >= 2.70);
    assert!(bf16_bpt as f64 / q3_bpt as f64 >= 5.50);

    // Verify CacheEngine allocates the exact byte counts predicted by bytes_per_token.
    for (cache_type, expected_bpt) in [(PagedCacheType::Q4, q4_bpt), (PagedCacheType::Q3, q3_bpt)] {
        let cfg = CacheConfig {
            block_size: 32,
            num_gpu_blocks: 4,
            cache_type,
            backing: Default::default(),
        };
        let engine = CacheEngine::new(&zen7, &cfg, DType::BF16, &Device::Cpu, vec![]).unwrap();
        assert_eq!(engine.allocated_bytes(), 4 * 32 * expected_bpt);
    }

    // Verify calculate_cache_config yields >= 3.7x (Q4) and >= 5.5x (Q3) more blocks in same VRAM.
    let _g = KV_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let blocks_for = |ct: PagedCacheType| {
        calculate_cache_config(
            MemoryGpuConfig::MbAmount(4096),
            Some(32),
            DType::BF16,
            ct,
            &zen7,
            &Device::Cpu,
            &[None],
            true,
            None,
            None,
        )
        .unwrap()
        .num_gpu_blocks
    };
    let b_bf16 = blocks_for(PagedCacheType::Auto);
    let b_fp8 = blocks_for(PagedCacheType::F8E4M3);
    let b_q4 = blocks_for(PagedCacheType::Q4);
    let b_q3 = blocks_for(PagedCacheType::Q3);
    assert!(b_q4 as f64 / b_fp8 as f64 >= 1.85);
    assert!(b_q4 as f64 / b_bf16 as f64 >= 3.70);
    assert!(b_q3 as f64 / b_fp8 as f64 >= 2.70);
    assert!(b_q3 as f64 / b_bf16 as f64 >= 5.50);
}

#[test]
fn kv_cache_dtype_and_block_size_env_resolution_and_override_precedence() {
    let _g = KV_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // Pure parser checks for KV cache dtype.
    assert_eq!(parse_kv_cache_dtype_env(None), None);
    assert_eq!(parse_kv_cache_dtype_env(Some("")), None);
    assert_eq!(parse_kv_cache_dtype_env(Some("invalid")), None);
    assert_eq!(
        parse_kv_cache_dtype_env(Some("bf16")),
        Some(PagedCacheType::Auto)
    );
    assert_eq!(
        parse_kv_cache_dtype_env(Some("auto")),
        Some(PagedCacheType::Auto)
    );
    assert_eq!(
        parse_kv_cache_dtype_env(Some("fp8")),
        Some(PagedCacheType::F8E4M3)
    );
    assert_eq!(
        parse_kv_cache_dtype_env(Some("q8_0")),
        Some(PagedCacheType::Int8)
    );
    assert_eq!(
        parse_kv_cache_dtype_env(Some("int8")),
        Some(PagedCacheType::Int8)
    );

    // Pure parser checks for block size (8 | 16 | 32 | 64 only).
    assert_eq!(parse_paged_block_size_env(None), None);
    assert_eq!(parse_paged_block_size_env(Some("0")), None);
    assert_eq!(parse_paged_block_size_env(Some("4")), None);
    assert_eq!(parse_paged_block_size_env(Some("12")), None);
    assert_eq!(parse_paged_block_size_env(Some("128")), None);
    assert_eq!(parse_paged_block_size_env(Some("abc")), None);
    for valid in [8usize, 16, 32, 64] {
        assert_eq!(
            parse_paged_block_size_env(Some(&valid.to_string())),
            Some(valid)
        );
    }

    let keys = [
        "ENGINE_KV_CACHE_DTYPE",
        "HANZO_KV_CACHE_DTYPE",
        "ENGINE_PAGED_BLOCK_SIZE",
        "HANZO_PAGED_BLOCK_SIZE",
    ];
    let saved: Vec<_> = keys.iter().map(|k| (*k, std::env::var_os(k))).collect();
    for k in keys {
        std::env::remove_var(k);
    }

    // Defaults when env unset.
    assert_eq!(
        resolve_kv_cache_dtype(PagedCacheType::Auto),
        PagedCacheType::Auto
    );
    assert_eq!(
        resolve_paged_block_size(None),
        DEFAULT_PAGED_ATTENTION_BLOCK_SIZE
    );

    // Legacy HANZO_* honored when ENGINE_* unset.
    std::env::set_var("HANZO_KV_CACHE_DTYPE", "q8_0");
    std::env::set_var("HANZO_PAGED_BLOCK_SIZE", "16");
    assert_eq!(
        resolve_kv_cache_dtype(PagedCacheType::Auto),
        PagedCacheType::Int8
    );
    assert_eq!(resolve_paged_block_size(None), 16);

    // Canonical ENGINE_* overrides HANZO_*.
    std::env::set_var("ENGINE_KV_CACHE_DTYPE", "fp8");
    std::env::set_var("ENGINE_PAGED_BLOCK_SIZE", "64");
    assert_eq!(
        resolve_kv_cache_dtype(PagedCacheType::Auto),
        PagedCacheType::F8E4M3
    );
    assert_eq!(resolve_paged_block_size(None), 64);

    // Explicit CLI/config values ALWAYS win over env.
    assert_eq!(
        resolve_kv_cache_dtype(PagedCacheType::Int8),
        PagedCacheType::Int8
    );
    assert_eq!(resolve_paged_block_size(Some(8)), 8);

    // PagedAttentionConfig::new honors env when unset and preserves explicit overrides.
    std::env::set_var("ENGINE_KV_CACHE_DTYPE", "q8_0");
    std::env::set_var("ENGINE_PAGED_BLOCK_SIZE", "16");
    let pa_default =
        PagedAttentionConfig::new(None, MemoryGpuConfig::MbAmount(512), PagedCacheType::Auto)
            .unwrap();
    assert_eq!(pa_default.block_size, Some(16));
    assert_eq!(pa_default.cache_type, PagedCacheType::Int8);
    let pa_explicit = PagedAttentionConfig::new(
        Some(8),
        MemoryGpuConfig::MbAmount(512),
        PagedCacheType::F8E4M3,
    )
    .unwrap();
    assert_eq!(pa_explicit.block_size, Some(8));
    assert_eq!(pa_explicit.cache_type, PagedCacheType::F8E4M3);

    // Wire check through calculate_cache_config with None / Auto.
    let cfg = calculate_cache_config(
        MemoryGpuConfig::MbAmount(512),
        None,
        DType::BF16,
        PagedCacheType::Auto,
        &dense(),
        &Device::Cpu,
        &[None],
        true,
        None,
        None,
    )
    .unwrap();
    assert_eq!(cfg.block_size, 16);
    assert_eq!(cfg.cache_type, PagedCacheType::Int8);

    // Invalid env values safely fall back to defaults.
    std::env::set_var("ENGINE_KV_CACHE_DTYPE", "bogus");
    std::env::set_var("ENGINE_PAGED_BLOCK_SIZE", "24");
    assert_eq!(
        resolve_kv_cache_dtype(PagedCacheType::Auto),
        PagedCacheType::Auto
    );
    assert_eq!(
        resolve_paged_block_size(None),
        DEFAULT_PAGED_ATTENTION_BLOCK_SIZE
    );

    for (k, v) in saved {
        match v {
            Some(val) => std::env::set_var(k, val),
            None => std::env::remove_var(k),
        }
    }
}
