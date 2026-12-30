use super::*;

#[test]
fn decode_graph_mode_and_step_words_cover_width_and_group_close_boundary() -> Result<()> {
    // Production Zen7 QSA geometry: heads=4, dim=128, ratio=4, top_k=2048 -> blocks=512, width=2051.
    let cfg = Config::new(4, 128, 4, 2048)?;
    assert_eq!(cfg.width(), 2051);
    let block_size = 16usize;
    let table_blocks = 144usize; // 2304 tokens (bucketed multiple of 256)

    for offset in 2044..2060usize {
        let mode = DecodeGraphMode::for_step(cfg, offset, table_blocks, block_size);
        let words = decode_graph_step_words(cfg, offset);
        assert_eq!(words.len(), 6);
        let visible_g = (offset + 1) / 4;
        let tail_start = visible_g * 4;
        let tail_len = (offset + 1) - tail_start;
        assert_eq!(words[0], visible_g as u32);
        assert_eq!(words[1], tail_start as u32);
        assert_eq!(words[2], tail_len as u32);
        assert_eq!(
            &words[3..6],
            &[
                (offset - 3) as u32,
                (offset - 2) as u32,
                (offset - 1) as u32
            ]
        );
        assert_eq!(mode.closes_group(), (offset + 1) % 4 == 0);
        if offset + 1 <= 2051 {
            assert_eq!(
                mode,
                DecodeGraphMode::Dense {
                    closes_group: (offset + 1) % 4 == 0
                }
            );
            assert_eq!(mode.sparse_out_width(cfg), None);
            assert_eq!(mode.cap_groups(), None);
        } else {
            let phase = (offset + 1) % 4;
            assert_eq!(
                mode,
                DecodeGraphMode::Sparse {
                    phase,
                    cap_groups: 576
                }
            );
            assert_eq!(mode.sparse_out_width(cfg), Some(2048 + phase));
            assert_eq!(mode.cap_groups(), Some(576));
        }
    }
    let ends = decode_graph_group_ends(cfg, 576);
    assert_eq!(ends.len(), 576);
    assert_eq!(ends[0], 3);
    assert_eq!(ends[512], 2051);
    assert_eq!(ends[575], 2303);
    Ok(())
}

#[test]
fn scores_prefill_gemm_matches_reference() -> Result<()> {
    // Exercises the prefill GEMM path (`rows > 16 && rows * G >= 65_536`) against the f64
    // reference in both F32 and BF16 across CPU and active GPU backends.
    let rows = 64usize;
    let heads = 4usize;
    let dim = 128usize;
    let groups = 1024usize;
    let mut rng = StdRng::seed_from_u64(0x95a_beef);
    let q_data: Vec<f32> = (0..rows * heads * dim)
        .map(|_| rng.random_range(-0.5f32..0.5f32))
        .collect();
    let kc_data: Vec<f32> = (0..groups * dim)
        .map(|_| rng.random_range(-0.5f32..0.5f32))
        .collect();

    let devices = {
        #[cfg(not(feature = "metal"))]
        let devs = vec![Device::Cpu];
        #[cfg(feature = "metal")]
        let mut devs = vec![Device::Cpu];
        #[cfg(feature = "metal")]
        if let Ok(d) = Device::new_metal(0) {
            devs.push(d);
        }
        #[cfg(feature = "cuda")]
        if let Ok(d) = Device::new_cuda(0) {
            devs.push(d);
        }
        devs
    };

    let inv_sqrt = 1.0f64 / (dim as f64).sqrt();
    for dev in devices {
        for dtype in [DType::F32, DType::BF16] {
            let q = Tensor::from_vec(q_data.clone(), (rows, heads, dim), &dev)?.to_dtype(dtype)?;
            let kc = Tensor::from_vec(kc_data.clone(), (groups, dim), &dev)?.to_dtype(dtype)?;
            let q_exact = q
                .to_dtype(DType::F32)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let kc_exact = kc
                .to_dtype(DType::F32)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            let got = scores(&q, &kc)?.to_device(&Device::Cpu)?.to_vec2::<f32>()?;
            assert_eq!(got.len(), rows);
            assert_eq!(got[0].len(), groups);

            let mut max_diff = 0.0f64;
            for r in [0usize, 1, 31, rows - 1] {
                for g in [0usize, 7, 511, groups - 1] {
                    let mut acc = 0.0f64;
                    for h in 0..heads {
                        let qb = (r * heads + h) * dim;
                        let kb = g * dim;
                        let mut dot = 0.0f64;
                        for d in 0..dim {
                            dot += f64::from(q_exact[qb + d]) * f64::from(kc_exact[kb + d]);
                        }
                        if dot > 0.0 {
                            acc += dot;
                        }
                    }
                    let want = acc * inv_sqrt;
                    max_diff = max_diff.max((f64::from(got[r][g]) - want).abs());
                }
            }
            assert!(
                max_diff < 1e-4,
                "scores prefill GEMM {dtype:?} on {dev:?} max_diff={max_diff:.3e}"
            );
        }
    }
    Ok(())
}

/// Track 2 — QSA boundary coverage (`W = 512 * 4 + 4 - 1 = 2051`) on CUDA:
/// Exercises 512, 2048, 2051, 2052 (first sparse token), 2048@offset=4096 (incremental
/// sparse prefill), 4617, 10537, and 32768, verifying exact dense/sparse token counts,
/// zero GPU->CPU syncs on the fused CUDA path, numerical parity, and elapsed latency.
#[cfg(feature = "cuda")]
#[test]
fn cuda_qsa_boundary_sweep_512_to_32768_zero_sync_and_parity() -> Result<()> {
    let Ok(dev) = Device::new_cuda(0) else {
        eprintln!("skipping cuda_qsa_boundary_sweep: no CUDA device");
        return Ok(());
    };
    // Production Zen 7 QSA geometry: heads=16, kv_heads=2, head_dim=256; indexer heads=4, dim=128, ratio=4, top_k=2048 -> W=2051.
    let cfg = Config::new(4, 128, 4, 2048)?;
    assert_eq!(cfg.width(), 2051);
    let heads = 16usize;
    let kv_heads = 2usize;
    let head_dim = 256usize;
    let max_ctx = 32768usize;
    let max_groups = max_ctx / cfg.ratio;

    // Allocate one shared deterministic BF16 K/V/kc buffer up to 32768 tokens (~192 MiB total).
    let k_all = Tensor::randn(0.0f32, 0.25, (1, kv_heads, max_ctx, head_dim), &dev)?
        .to_dtype(DType::BF16)?;
    let v_all = Tensor::randn(0.0f32, 0.25, (1, kv_heads, max_ctx, head_dim), &dev)?
        .to_dtype(DType::BF16)?;
    let kc_all = Tensor::randn(0.0f32, 0.25, (max_groups, cfg.dim), &dev)?.to_dtype(DType::BF16)?;

    let cases: &[(&str, usize, usize, bool)] = &[
        ("512_short_dense", 0, 512, true),
        ("2048_dense", 0, 2048, true),
        ("2051_exact_boundary", 0, 2051, true),
        ("2052_first_sparse", 0, 2052, true),
        ("2048_at_offset_4096", 4096, 2048, true),
        ("4617_sparse_prefill", 0, 4617, true),
        ("10537_long_parity", 0, 10537, true),
        ("32768_sustained_sparse", 0, 32768, false),
    ];

    for &(label, a, n, check_parity) in cases {
        let total_len = a + n;
        let k_slice = k_all.narrow(2, 0, total_len)?.contiguous()?;
        let v_slice = v_all.narrow(2, 0, total_len)?.contiguous()?;
        let kc = kc_all.narrow(0, 0, total_len / cfg.ratio)?.contiguous()?;
        let q_seq =
            Tensor::randn(0.0f32, 0.25, (heads, n, head_dim), &dev)?.to_dtype(DType::BF16)?;
        let iq =
            Tensor::randn(0.0f32, 0.25, (n, cfg.heads, cfg.dim), &dev)?.to_dtype(DType::BF16)?;
        let main = Pair::Eager(k_slice.clone(), v_slice.clone());

        let dense_expected = if a < cfg.width() {
            (cfg.width() - a).min(n)
        } else {
            0
        };
        let sparse_expected = n - dense_expected;

        let run_fused = || -> Result<Tensor> {
            if dense_expected == n {
                Ok(try_dense_prefix_gpu(
                    &q_seq,
                    &main,
                    a,
                    dense_expected,
                    heads,
                    kv_heads,
                    head_dim,
                )?
                .expect("CUDA dense prefix"))
            } else if dense_expected > 0 {
                let y_dense = try_dense_prefix_gpu(
                    &q_seq,
                    &main,
                    a,
                    dense_expected,
                    heads,
                    kv_heads,
                    head_dim,
                )?
                .expect("CUDA dense prefix");
                let y_sparse = try_sparse_prefill_cuda(
                    &q_seq.narrow(1, dense_expected, sparse_expected)?,
                    &iq.narrow(0, dense_expected, sparse_expected)?,
                    &kc,
                    &main,
                    a + dense_expected,
                    &cfg,
                )?
                .expect("CUDA fused sparse prefill");
                Tensor::cat(&[&y_dense, &y_sparse], 1)
            } else {
                Ok(try_sparse_prefill_cuda(&q_seq, &iq, &kc, &main, a, &cfg)?
                    .expect("CUDA fused sparse prefill"))
            }
        };

        // Warmup once
        let _ = run_fused()?;
        dev.synchronize()?;

        let before = crate::models::zen7_telemetry::snapshot();
        let t0 = std::time::Instant::now();
        let y_fast = run_fused()?;
        dev.synchronize()?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        let diff_c = crate::models::zen7_telemetry::snapshot().delta_since(&before);

        assert_eq!(
            diff_c.qsa_gpu_to_cpu_syncs, 0,
            "{label}: fused CUDA QSA path must have 0 GPU->CPU syncs, got {}",
            diff_c.qsa_gpu_to_cpu_syncs
        );
        assert_eq!(
            diff_c.qsa_dense_prefix_tokens, dense_expected as u64,
            "{label}: dense token mismatch"
        );
        assert_eq!(
            diff_c.qsa_sparse_prefill_tokens, sparse_expected as u64,
            "{label}: sparse token mismatch"
        );
        if sparse_expected > 0 {
            assert_eq!(
                diff_c.qsa_sparse_prefill_cuda_calls, 1,
                "{label}: expected 1 fused CUDA sparse prefill dispatch"
            );
        } else {
            assert_eq!(
                diff_c.qsa_sparse_prefill_cuda_calls, 0,
                "{label}: dense-only geometry should not dispatch sparse kernel"
            );
        }

        let mut max_diff = f32::NAN;
        if check_parity && sparse_expected > 0 {
            // Verify tail slice (up to 64 sparse positions) against reference select()+sparse().
            let sample_n = sparse_expected.min(64);
            let tail_off = n - sample_n;
            let pos: Vec<usize> = (a + tail_off..a + n).collect();
            let sel = select(&iq.narrow(0, tail_off, sample_n)?, &kc, &pos, &cfg)?;
            let y_ref_tail = sparse(&q_seq.narrow(1, tail_off, sample_n)?, &sel, &main, kv_heads)?;
            let y_fast_tail = y_fast.narrow(1, tail_off, sample_n)?;
            max_diff = (&y_ref_tail.to_dtype(DType::F32)? - &y_fast_tail.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(
                max_diff < 2e-2,
                "{label}: CUDA fused QSA sparse parity diff={max_diff}"
            );
        }

        eprintln!(
            "[Track2 QSA CUDA {label}] offset={a} n={n} dense={dense_expected} sparse={sparse_expected} cuda_sparse_calls={} gpu_cpu_syncs={} elapsed_ms={elapsed_ms:.2} (10L={:.1}ms) max_diff={max_diff:.5}",
            diff_c.qsa_sparse_prefill_cuda_calls,
            diff_c.qsa_gpu_to_cpu_syncs,
            elapsed_ms * 10.0,
        );
    }
    Ok(())
}

#[test]
fn qsa_zen7_24k_paged_fp8_and_bf16_prefill_decode_parity() -> Result<()> {
    // Zen 7 exact native QSA geometry at 24K (`kv_len = 24_576`, 6,144 groups, 1,536 blocks)
    // with PagedAttention Standard 5D-K / 4D-V in BOTH BF16 and F8E4M3 (non-unit scales).
    let dev = {
        #[cfg(feature = "metal")]
        {
            Device::new_metal(0).unwrap_or(Device::Cpu)
        }
        #[cfg(not(feature = "metal"))]
        {
            Device::Cpu
        }
    };
    let cfg = Config::new(4, 128, 4, 2048)?;
    let heads = 16usize;
    let kv_heads = 2usize;
    let head_dim = 256usize;
    let block_size = 16usize;
    let total = 24_576usize;
    let n_prefill = 16usize;
    let a_prefill = total - n_prefill;
    let groups = total / cfg.ratio; // 6,144
    let num_blocks = total / block_size; // 1,536

    // Deterministic long-context distribution: 64 leading sink tokens + 3 distant salient
    // clusters (3K, 9K, 15K) + local tail [23552..24576), where the learned QSA indexer keys
    // `kc` assign high scores to sinks, salient clusters, and recent groups.
    let mut rng = StdRng::seed_from_u64(0x7E27_24A7_CAFE);
    let mut k_f32 = vec![0.0f32; kv_heads * total * head_dim];
    let mut v_f32 = vec![0.0f32; kv_heads * total * head_dim];
    let mut q_sig = vec![0.0f32; head_dim];
    for (d, slot) in q_sig.iter_mut().enumerate() {
        *slot = if d % 2 == 0 { 0.85 } else { -0.85 };
    }
    let salient_tok = |t: usize| {
        t < 64
            || (3072..3088).contains(&t)
            || (9216..9232).contains(&t)
            || (15360..15376).contains(&t)
            || t >= total - 512
    };
    for h in 0..kv_heads {
        for t in 0..total {
            let base = (h * total + t) * head_dim;
            let is_salient = salient_tok(t);
            for d in 0..head_dim {
                let noise = rng.random_range(-0.12f32..0.12f32);
                k_f32[base + d] = if is_salient {
                    q_sig[d] * 1.10 + noise * 0.2
                } else {
                    -q_sig[d] * 0.15 + noise
                };
                v_f32[base + d] = if is_salient { 0.75 + noise } else { noise };
            }
        }
    }
    let mut q_f32 = vec![0.0f32; heads * n_prefill * head_dim];
    for h in 0..heads {
        for qi in 0..n_prefill {
            let base = (h * n_prefill + qi) * head_dim;
            for d in 0..head_dim {
                q_f32[base + d] = q_sig[d] * 1.05 + rng.random_range(-0.05f32..0.05f32);
            }
        }
    }
    let mut iq_f32 = vec![0.0f32; n_prefill * cfg.heads * cfg.dim];
    for v in &mut iq_f32 {
        *v = 0.5;
    }
    let mut kc_f32 = vec![0.0f32; groups * cfg.dim];
    for g in 0..groups {
        let t0 = g * cfg.ratio;
        let sal = (0..cfg.ratio).any(|r| salient_tok(t0 + r));
        let val = if sal { 1.0f32 } else { 0.05f32 };
        for d in 0..cfg.dim {
            kc_f32[g * cfg.dim + d] = val + rng.random_range(-0.01f32..0.01f32);
        }
    }

    // Exact full 24K dense causal attention reference (F32) on `q_f32` at positions `a_prefill..total`.
    let dense_ref = {
        let q_t = Tensor::from_vec(q_f32.clone(), (1, heads, n_prefill, head_dim), &dev)?;
        let k_t = Tensor::from_vec(k_f32.clone(), (1, kv_heads, total, head_dim), &dev)?;
        let v_t = Tensor::from_vec(v_f32.clone(), (1, kv_heads, total, head_dim), &dev)?;
        attend(&q_t, &k_t, &v_t)?
            .squeeze(0)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?
    };
    let dense_decode_ref: Vec<f32> = (0..heads)
        .flat_map(|h| {
            let start = (h * n_prefill + (n_prefill - 1)) * head_dim;
            dense_ref[start..start + head_dim].iter().copied()
        })
        .collect();

    // Shuffled physical block table covering all 1,536 blocks.
    let table: Vec<u32> = (0..num_blocks)
        .map(|i| ((i * 13 + 7) % num_blocks) as u32)
        .collect();
    let table_gpu = Tensor::from_slice(&table, table.len(), &dev)?;

    let metrics = |a: &[f32], b: &[f32]| -> (f64, f64, f64) {
        let (mut dot, mut na, mut nb, mut max_d, mut sum_d) = (0.0, 0.0, 0.0, 0.0f64, 0.0);
        for (&x, &y) in a.iter().zip(b.iter()) {
            let (xf, yf) = (f64::from(x), f64::from(y));
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
            let d = (xf - yf).abs();
            max_d = max_d.max(d);
            sum_d += d;
        }
        (
            dot / (na.sqrt() * nb.sqrt()).max(1e-12),
            max_d,
            sum_d / a.len() as f64,
        )
    };

    let q_dt = if dev.is_metal() {
        DType::BF16
    } else {
        DType::F32
    };
    for &(label, kv_dt, k_scale_v, v_scale_v, min_cos) in &[
        ("paged_bf16", q_dt, 1.0f32, 1.0f32, 0.9999f64),
        ("paged_fp8", DType::F8E4M3, 0.75f32, 1.25f32, 0.9995f64),
    ] {
        let x_vec = if kv_dt == DType::F8E4M3 {
            16usize
        } else if kv_dt == DType::F32 {
            4usize
        } else {
            8usize
        };
        let chunks = head_dim / x_vec;
        let mut kb = vec![0.0f32; num_blocks * kv_heads * chunks * block_size * x_vec];
        let mut vb = vec![0.0f32; num_blocks * kv_heads * head_dim * block_size];
        let inv_ks = if kv_dt == DType::F8E4M3 {
            1.0 / k_scale_v
        } else {
            1.0
        };
        let inv_vs = if kv_dt == DType::F8E4M3 {
            1.0 / v_scale_v
        } else {
            1.0
        };
        for h in 0..kv_heads {
            for tok in 0..total {
                let blk = table[tok / block_size] as usize;
                let off = tok % block_size;
                let src = (h * total + tok) * head_dim;
                for d in 0..head_dim {
                    let k_idx = (((blk * kv_heads + h) * chunks + d / x_vec) * block_size + off)
                        * x_vec
                        + (d % x_vec);
                    let v_idx = ((blk * kv_heads + h) * head_dim + d) * block_size + off;
                    kb[k_idx] = k_f32[src + d] * inv_ks;
                    vb[v_idx] = v_f32[src + d] * inv_vs;
                }
            }
        }
        let k_p = Tensor::from_vec(
            kb,
            (num_blocks, kv_heads, chunks, block_size, x_vec),
            &Device::Cpu,
        )?
        .to_dtype(kv_dt)?
        .to_device(&dev)?;
        let v_p = Tensor::from_vec(
            vb,
            (num_blocks, kv_heads, head_dim, block_size),
            &Device::Cpu,
        )?
        .to_dtype(kv_dt)?
        .to_device(&dev)?;
        let k_scale = (kv_dt == DType::F8E4M3)
            .then(|| Tensor::from_vec(vec![k_scale_v], (1,), &dev))
            .transpose()?;
        let v_scale = (kv_dt == DType::F8E4M3)
            .then(|| Tensor::from_vec(vec![v_scale_v], (1,), &dev))
            .transpose()?;

        let kv_pair = (k_p, v_p);
        let main = Pair::paged_with_scales(
            &kv_pair,
            (k_scale.as_ref(), v_scale.as_ref()),
            Some(q_dt),
            &table,
            Some(&table_gpu),
            block_size,
        )?;
        let q_seq =
            Tensor::from_vec(q_f32.clone(), (heads, n_prefill, head_dim), &dev)?.to_dtype(q_dt)?;
        let iq = Tensor::from_vec(iq_f32.clone(), (n_prefill, cfg.heads, cfg.dim), &dev)?
            .to_dtype(q_dt)?;
        let kc = Tensor::from_vec(kc_f32.clone(), (groups, cfg.dim), &dev)?.to_dtype(q_dt)?;

        // 1. 24K QSA sparse prefill (`try_sparse_prefill_gpu` on GPU, `select + sparse` fallback on CPU)
        let y_prefill = match try_sparse_prefill_gpu(&q_seq, &iq, &kc, &main, a_prefill, &cfg)? {
            Some(y) => y,
            None => {
                let pos: Vec<usize> = (a_prefill..total).collect();
                let sel = select(&iq, &kc, &pos, &cfg)?;
                sparse(&q_seq, &sel, &main, kv_heads)?
            }
        }
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;

        // 2. 24K QSA single-token sparse decode at `pos = total - 1 = 24_575`
        let q_dec = q_seq.narrow(1, n_prefill - 1, 1)?;
        let iq_dec = iq.narrow(0, n_prefill - 1, 1)?;
        let pos_dec = total - 1;
        let visible_g = cfg.visible(pos_dec).min(groups);
        assert!(
            visible_g > cfg.blocks,
            "24K decode must enter sparse QSA path"
        );
        let y_decode = if !dev.is_cpu() {
            let tail_start = visible_g * cfg.ratio;
            let tail_len = (pos_dec + 1).saturating_sub(tail_start);
            let out_width = cfg.blocks * cfg.ratio + tail_len;
            let s_gpu = scores(&iq_dec, &kc.narrow(0, 0, visible_g)?)?;
            let meta_t = Tensor::from_vec(
                vec![visible_g as u32, tail_start as u32, tail_len as u32],
                (3,),
                &dev,
            )?;
            let tokens_gpu = hanzo_ml::dflash2_qsa::try_qsa_topk_expand(
                &s_gpu, &meta_t, cfg.blocks, cfg.ratio, out_width,
            )?
            .expect("try_qsa_topk_expand must dispatch on GPU at 24K");
            let tokens_1d = tokens_gpu.squeeze(0)?;
            let k_sel = main
                .try_rows_by_tokens(&tokens_1d, true)?
                .expect("paged K gather must dispatch on GPU at 24K");
            let v_sel = main
                .try_rows_by_tokens(&tokens_1d, false)?
                .expect("paged V gather must dispatch on GPU at 24K");
            attend_single_sparse(&q_dec, &k_sel, &v_sel, heads, kv_heads, head_dim)?
        } else {
            let sel = select(&iq_dec, &kc, &[pos_dec], &cfg)?;
            sparse(&q_dec, &sel, &main, kv_heads)?
        }
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;

        let (p_cos, p_max, p_mean) = metrics(&y_prefill, &dense_ref);
        let (d_cos, d_max, d_mean) = metrics(&y_decode, &dense_decode_ref);
        eprintln!(
            "QSA_24K_PARITY label={label} device={dev:?} kv_len={total} \
             prefill_cos={p_cos:.6} prefill_max_diff={p_max:.6} prefill_mean_diff={p_mean:.6} \
             decode_cos={d_cos:.6} decode_max_diff={d_max:.6} decode_mean_diff={d_mean:.6}"
        );
        assert!(
            p_cos >= min_cos,
            "QSA 24K {label} prefill cosine {p_cos:.6} < {min_cos} (max_diff={p_max:.6})"
        );
        assert!(
            d_cos >= min_cos,
            "QSA 24K {label} decode cosine {d_cos:.6} < {min_cos} (max_diff={d_max:.6})"
        );
    }
    Ok(())
}
