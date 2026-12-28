#[allow(unused_imports)]
use super::*;

/// Zen7 CUDA zero-sync QSA sparse prefill & DFlash 2 verify parity + speed benchmark across:
///   - Eager BF16 & F16 (`seq = 2641, 4096, 10537` + chunked `a=500, n=1800` + verify `S=8, 16`)
///   - Paged Standard BF16 & `F8E4M3` FP8 with non-unit scales (`seq = 2641, 4096, 10537` + verify `S=8, 16`)
///   - Paged FlashInfer HND BF16 (`seq = 2641` + verify `S=8`)
#[cfg(feature = "cuda")]
#[test]
fn qsa_cuda_prefill_and_verify_zen7_parity_and_speed() -> Result<()> {
    use float8::F8E4M3;
    use hanzo_ml::backend::BackendDevice;

    let Some(dev) = crate::models::zen_dsl::test_device::cuda(
        0,
        "qsa_cuda_prefill_and_verify_zen7_parity_and_speed",
    )?
    else {
        return Ok(());
    };
    let cuda_dev = dev.as_cuda_device()?;
    let cfg = Config {
        heads: 4,
        dim: 128,
        ratio: 4,
        blocks: 512,
    };
    let heads = 16usize;
    let kv_heads = 2usize;
    let head_dim = 256usize;
    let block_size = 32usize;

    // Helper to build shuffled paged Standard (BF16/F16 or F8E4M3) and HND caches from dense K/V.
    let build_paged_std = |k_f32: &[f32],
                           v_f32: &[f32],
                           total: usize,
                           dtype: DType,
                           k_scale: f32,
                           v_scale: f32,
                           rng: &mut StdRng|
     -> Result<(Tensor, Tensor, Vec<u32>, Tensor)> {
        let n_blks = total.div_ceil(block_size);
        let mut table: Vec<u32> = (0..n_blks as u32).collect();
        for i in (1..table.len()).rev() {
            let j = rng.random_range(0..=i);
            table.swap(i, j);
        }
        let table_gpu = Tensor::from_slice(&table, table.len(), &dev)?;
        let x_vec = if dtype == DType::F8E4M3 {
            16usize
        } else {
            8usize
        };
        let chunks = head_dim / x_vec;
        let k_elems = n_blks * kv_heads * chunks * block_size * x_vec;
        let v_elems = n_blks * kv_heads * head_dim * block_size;
        match dtype {
            DType::F8E4M3 => {
                let mut kc = vec![F8E4M3::from_f32(0.0); k_elems];
                let mut vc = vec![F8E4M3::from_f32(0.0); v_elems];
                for h in 0..kv_heads {
                    for t in 0..total {
                        let pb = table[t / block_size] as usize;
                        let bo = t % block_size;
                        for d in 0..head_dim {
                            let src = (h * total + t) * head_dim + d;
                            let c = d / x_vec;
                            let r = d % x_vec;
                            kc[(((pb * kv_heads + h) * chunks + c) * block_size + bo) * x_vec
                                + r] = F8E4M3::from_f32(k_f32[src] / k_scale);
                            vc[((pb * kv_heads + h) * head_dim + d) * block_size + bo] =
                                F8E4M3::from_f32(v_f32[src] / v_scale);
                        }
                    }
                }
                let kt = Tensor::from_vec(kc, (n_blks, kv_heads, chunks, block_size, x_vec), &dev)?;
                let vt = Tensor::from_vec(vc, (n_blks, kv_heads, head_dim, block_size), &dev)?;
                Ok((kt, vt, table, table_gpu))
            }
            DType::BF16 => {
                let mut kc = vec![half::bf16::ZERO; k_elems];
                let mut vc = vec![half::bf16::ZERO; v_elems];
                for h in 0..kv_heads {
                    for t in 0..total {
                        let pb = table[t / block_size] as usize;
                        let bo = t % block_size;
                        for d in 0..head_dim {
                            let src = (h * total + t) * head_dim + d;
                            let c = d / x_vec;
                            let r = d % x_vec;
                            kc[(((pb * kv_heads + h) * chunks + c) * block_size + bo) * x_vec
                                + r] = half::bf16::from_f32(k_f32[src]);
                            vc[((pb * kv_heads + h) * head_dim + d) * block_size + bo] =
                                half::bf16::from_f32(v_f32[src]);
                        }
                    }
                }
                let kt = Tensor::from_vec(kc, (n_blks, kv_heads, chunks, block_size, x_vec), &dev)?;
                let vt = Tensor::from_vec(vc, (n_blks, kv_heads, head_dim, block_size), &dev)?;
                Ok((kt, vt, table, table_gpu))
            }
            _ => unreachable!(),
        }
    };

    let build_paged_hnd = |k_f32: &[f32],
                           v_f32: &[f32],
                           total: usize,
                           rng: &mut StdRng|
     -> Result<(Tensor, Tensor, Vec<u32>, Tensor)> {
        let n_blks = total.div_ceil(block_size);
        let mut table: Vec<u32> = (0..n_blks as u32).collect();
        for i in (1..table.len()).rev() {
            let j = rng.random_range(0..=i);
            table.swap(i, j);
        }
        let table_gpu = Tensor::from_slice(&table, table.len(), &dev)?;
        let elems = n_blks * kv_heads * block_size * head_dim;
        let mut kc = vec![half::bf16::ZERO; elems];
        let mut vc = vec![half::bf16::ZERO; elems];
        for h in 0..kv_heads {
            for t in 0..total {
                let pb = table[t / block_size] as usize;
                let bo = t % block_size;
                for d in 0..head_dim {
                    let src = (h * total + t) * head_dim + d;
                    let dst = ((pb * kv_heads + h) * block_size + bo) * head_dim + d;
                    kc[dst] = half::bf16::from_f32(k_f32[src]);
                    vc[dst] = half::bf16::from_f32(v_f32[src]);
                }
            }
        }
        let kt = Tensor::from_vec(kc, (n_blks, kv_heads, block_size, head_dim), &dev)?;
        let vt = Tensor::from_vec(vc, (n_blks, kv_heads, block_size, head_dim), &dev)?;
        Ok((kt, vt, table, table_gpu))
    };

    // 1. Parity across Eager (BF16 & F16), Paged Std (BF16 & F8E4M3), Paged HND (BF16)
    //    covering prefill (`seq = 2641, 4096, 10537`), chunked (`a=500, n=1800`),
    //    and DFlash 2 verify (`a=4096, n=8` and `a=4096, n=16` via Split-KV).
    let cases: &[(&str, usize, usize, bool)] = &[
        ("prefill_2641", 0, 2641, true),
        ("chunked_500_1800", 500, 1800, false),
        ("prefill_4096", 0, 4096, true),
        ("verify_s8_at_4096", 4096, 8, true),
        ("verify_s16_at_4096", 4096, 16, true),
        ("prefill_10537", 0, 10537, true),
    ];

    for &(label, a, n, do_timing) in cases {
        let total = a + n;
        let groups = total / cfg.ratio;
        let mut rng = StdRng::seed_from_u64(0xC0DA_75A0 + total as u64 + n as u64);

        // For prefill starting before width, test the sparse tail `(a + dense_n .. a + n)` directly
        // (dense prefix `0..dense_n` uses FlashAttention). For `a >= cfg.width()` (verify),
        // test all `n` queries directly.
        let dense_n = if a < cfg.width() {
            (cfg.width() - a).min(n)
        } else {
            0
        };
        let sparse_start = a + dense_n;
        let sparse_n = n - dense_n;
        assert!(sparse_n > 0);

        let iq_f32 = grid(&mut rng, sparse_n * cfg.heads * cfg.dim, 8);
        let kc_f32 = grid(&mut rng, groups * cfg.dim, 8);
        let q_f32 = grid(&mut rng, heads * sparse_n * head_dim, 8);
        let k_f32 = grid(&mut rng, kv_heads * total * head_dim, 4);
        let v_f32 = grid(&mut rng, kv_heads * total * head_dim, 4);

        let iq_bf16 = Tensor::from_vec(iq_f32.clone(), (sparse_n, cfg.heads, cfg.dim), &dev)?
            .to_dtype(DType::BF16)?;
        let kc_bf16 =
            Tensor::from_vec(kc_f32.clone(), (groups, cfg.dim), &dev)?.to_dtype(DType::BF16)?;
        let q_bf16 = Tensor::from_vec(q_f32.clone(), (heads, sparse_n, head_dim), &dev)?
            .to_dtype(DType::BF16)?;
        let k_eager_bf16 = Tensor::from_vec(k_f32.clone(), (1, kv_heads, total, head_dim), &dev)?
            .to_dtype(DType::BF16)?;
        let v_eager_bf16 = Tensor::from_vec(v_f32.clone(), (1, kv_heads, total, head_dim), &dev)?
            .to_dtype(DType::BF16)?;
        let eager_pair = Pair::Eager(k_eager_bf16.clone(), v_eager_bf16.clone());

        let pos: Vec<usize> = (sparse_start..sparse_start + sparse_n).collect();

        // Reference: legacy CPU select + sparse on Eager BF16
        let sel_ref = select(&iq_bf16, &kc_bf16, &pos, &cfg)?;
        let y_ref_eager = sparse(&q_bf16, &sel_ref, &eager_pair, kv_heads)?;

        // Fast: fused zero-sync CUDA QSA on Eager BF16
        let y_cuda_eager =
            try_sparse_prefill_cuda(&q_bf16, &iq_bf16, &kc_bf16, &eager_pair, sparse_start, &cfg)?
                .expect("CUDA fused QSA eager BF16 must dispatch");
        let diff_eager_bf16 = (&y_cuda_eager.to_dtype(DType::F32)?
            - &y_ref_eager.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            diff_eager_bf16 < 1e-3,
            "CUDA QSA Eager BF16 ({label}) max_diff={diff_eager_bf16}"
        );

        // Eager F16 parity on 2641 and verify S=8
        if label == "prefill_2641" || label == "verify_s8_at_4096" {
            let q_f16 = q_bf16.to_dtype(DType::F16)?;
            let k_f16 = k_eager_bf16.to_dtype(DType::F16)?;
            let v_f16 = v_eager_bf16.to_dtype(DType::F16)?;
            let eager_f16 = Pair::Eager(k_f16, v_f16);
            let y_ref_f16 = sparse(&q_f16, &sel_ref, &eager_f16, kv_heads)?;
            let y_cuda_f16 = try_sparse_prefill_cuda(
                &q_f16,
                &iq_bf16,
                &kc_bf16,
                &eager_f16,
                sparse_start,
                &cfg,
            )?
            .expect("CUDA fused QSA eager F16 must dispatch");
            let diff_f16 = (&y_cuda_f16.to_dtype(DType::F32)?
                - &y_ref_f16.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(
                diff_f16 < 1e-3,
                "CUDA QSA Eager F16 ({label}) max_diff={diff_f16}"
            );
        }

        // Paged Standard BF16 parity (all cases except 10537 to keep test fast)
        if label != "prefill_10537" {
            let (pk_bf16, pv_bf16, bt_bf16, bt_bf16_gpu) =
                build_paged_std(&k_f32, &v_f32, total, DType::BF16, 1.0, 1.0, &mut rng)?;
            let kv_p = (pk_bf16, pv_bf16);
            let pair_p = Pair::paged_with_scales(
                &kv_p,
                (None, None),
                Some(DType::BF16),
                &bt_bf16,
                Some(&bt_bf16_gpu),
                block_size,
            )?;
            let y_cuda_pbf16 =
                try_sparse_prefill_cuda(&q_bf16, &iq_bf16, &kc_bf16, &pair_p, sparse_start, &cfg)?
                    .expect("CUDA fused QSA paged BF16 must dispatch");
            let diff_pbf16 = (&y_cuda_pbf16.to_dtype(DType::F32)?
                - &y_ref_eager.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(
                diff_pbf16 < 1e-3,
                "CUDA QSA Paged Std BF16 ({label}) max_diff={diff_pbf16}"
            );
        }

        // Paged HND BF16 parity on 2641 and verify S=8
        if label == "prefill_2641" || label == "verify_s8_at_4096" {
            let (hk, hv, bt_h, bt_h_gpu) = build_paged_hnd(&k_f32, &v_f32, total, &mut rng)?;
            let kv_h = (hk, hv);
            let pair_h = Pair::paged_with_scales(
                &kv_h,
                (None, None),
                Some(DType::BF16),
                &bt_h,
                Some(&bt_h_gpu),
                block_size,
            )?;
            let y_cuda_hnd =
                try_sparse_prefill_cuda(&q_bf16, &iq_bf16, &kc_bf16, &pair_h, sparse_start, &cfg)?
                    .expect("CUDA fused QSA paged HND BF16 must dispatch");
            let diff_hnd = (&y_cuda_hnd.to_dtype(DType::F32)?
                - &y_ref_eager.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(
                diff_hnd < 1e-3,
                "CUDA QSA Paged HND BF16 ({label}) max_diff={diff_hnd}"
            );
        }

        // Paged Standard F8E4M3 FP8 with non-unit k_scale & v_scale (PRODUCTION DGX PATH!)
        let k_scale_val = 1.45f32;
        let v_scale_val = 2.15f32;
        let (pk_fp8, pv_fp8, bt_fp8, bt_fp8_gpu) = build_paged_std(
            &k_f32,
            &v_f32,
            total,
            DType::F8E4M3,
            k_scale_val,
            v_scale_val,
            &mut rng,
        )?;
        let ks_t = Tensor::new(k_scale_val, &dev)?;
        let vs_t = Tensor::new(v_scale_val, &dev)?;
        let kv_fp8 = (pk_fp8, pv_fp8);
        // Reference with target_dtype=F32 so reference doesn't inject extra BF16 K/V quantization noise
        let pair_fp8_ref = Pair::paged_with_scales(
            &kv_fp8,
            (Some(&ks_t), Some(&vs_t)),
            Some(DType::F32),
            &bt_fp8,
            Some(&bt_fp8_gpu),
            block_size,
        )?;
        let pair_fp8_bf16 = Pair::paged_with_scales(
            &kv_fp8,
            (Some(&ks_t), Some(&vs_t)),
            Some(DType::BF16),
            &bt_fp8,
            Some(&bt_fp8_gpu),
            block_size,
        )?;
        let y_ref_fp8 = sparse(&q_bf16, &sel_ref, &pair_fp8_ref, kv_heads)?;
        let y_cuda_fp8 = try_sparse_prefill_cuda(
            &q_bf16,
            &iq_bf16,
            &kc_bf16,
            &pair_fp8_bf16,
            sparse_start,
            &cfg,
        )?
        .expect("CUDA fused QSA paged FP8 must dispatch");
        let diff_fp8 = (&y_cuda_fp8.to_dtype(DType::F32)? - &y_ref_fp8.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            diff_fp8 < 1e-3,
            "CUDA QSA Paged Std FP8 ({label}) max_diff={diff_fp8}"
        );

        if do_timing {
            let iters = if sparse_n <= 16 { 20usize } else { 3usize };
            // Warmup both paths
            let _ = sparse(
                &q_bf16,
                &select(&iq_bf16, &kc_bf16, &pos, &cfg)?,
                &pair_fp8_bf16,
                kv_heads,
            )?;
            let _ = try_sparse_prefill_cuda(
                &q_bf16,
                &iq_bf16,
                &kc_bf16,
                &eager_pair,
                sparse_start,
                &cfg,
            )?;
            let _ = try_sparse_prefill_cuda(
                &q_bf16,
                &iq_bf16,
                &kc_bf16,
                &pair_fp8_bf16,
                sparse_start,
                &cfg,
            )?;
            cuda_dev.synchronize()?;

            let t_leg = std::time::Instant::now();
            for _ in 0..iters {
                let s_l = select(&iq_bf16, &kc_bf16, &pos, &cfg)?;
                let _ = sparse(&q_bf16, &s_l, &pair_fp8_bf16, kv_heads)?;
            }
            cuda_dev.synchronize()?;
            let legacy_ms = t_leg.elapsed().as_secs_f64() * 1e3 / iters as f64;

            let t_ea = std::time::Instant::now();
            for _ in 0..iters {
                let _ = try_sparse_prefill_cuda(
                    &q_bf16,
                    &iq_bf16,
                    &kc_bf16,
                    &eager_pair,
                    sparse_start,
                    &cfg,
                )?;
            }
            cuda_dev.synchronize()?;
            let cuda_eager_ms = t_ea.elapsed().as_secs_f64() * 1e3 / iters as f64;

            let t_fp8 = std::time::Instant::now();
            for _ in 0..iters {
                let _ = try_sparse_prefill_cuda(
                    &q_bf16,
                    &iq_bf16,
                    &kc_bf16,
                    &pair_fp8_bf16,
                    sparse_start,
                    &cfg,
                )?;
            }
            cuda_dev.synchronize()?;
            let cuda_fp8_ms = t_fp8.elapsed().as_secs_f64() * 1e3 / iters as f64;

            eprintln!(
                "[QSA Zen7 CUDA {label:18} sparse_n={sparse_n:5}] diff_bf16={diff_eager_bf16:.6} diff_fp8={diff_fp8:.6} | legacy_fp8={legacy_ms:7.2}ms/L ({:6.1}ms/10L) | cuda_eager={cuda_eager_ms:6.2}ms/L ({:.2}x) | cuda_paged_fp8={cuda_fp8_ms:6.2}ms/L ({:5.1}ms/10L, {:.2}x)",
                legacy_ms * 10.0,
                legacy_ms / cuda_eager_ms,
                cuda_fp8_ms * 10.0,
                legacy_ms / cuda_fp8_ms,
            );
        } else {
            eprintln!(
                "[QSA Zen7 CUDA {label:18} sparse_n={sparse_n:5}] diff_bf16={diff_eager_bf16:.6} diff_fp8={diff_fp8:.6} PASS"
            );
        }
    }
    Ok(())
}

/// Live Metal parity + speedup benchmark for `Pair::Paged` QSA sparse prefill (`Layout::Key`/`Value`,
/// `Layout::Hnd`, and `F8E4M3`) across `seq = 2641, 4096, 10537` and `S = 8, 16` DFlash-2 verify
/// at `offset = 4096`.
#[cfg(feature = "metal")]
#[test]
fn metal_paged_qsa_sparse_prefill_parity_and_bench() -> Result<()> {
    let Ok(dev) = Device::new_metal(0) else {
        return Ok(());
    };
    let cfg = Config::new(4, 128, 4, 2048)?;
    let heads = 16usize;
    let kv_heads = 2usize;
    let head_dim = 256usize;
    let block_size = 16usize;

    let pack_paged = |k_src: &[f32],
                      v_src: &[f32],
                      total: usize,
                      dt: DType,
                      hnd: bool|
     -> Result<(Tensor, Tensor, Vec<u32>, Tensor)> {
        let num_blocks = total.div_ceil(block_size);
        let table: Vec<u32> = (0..num_blocks)
            .map(|i| ((i * 7 + 3) % num_blocks) as u32)
            .collect();
        let table_gpu = Tensor::from_slice(&table, table.len(), &dev)?;
        if hnd {
            let mut kb = vec![0.0f32; num_blocks * kv_heads * block_size * head_dim];
            let mut vb = vec![0.0f32; num_blocks * kv_heads * block_size * head_dim];
            for h in 0..kv_heads {
                for tok in 0..total {
                    let blk = table[tok / block_size] as usize;
                    let off = tok % block_size;
                    let dst = ((blk * kv_heads + h) * block_size + off) * head_dim;
                    let src = (h * total + tok) * head_dim;
                    kb[dst..dst + head_dim].copy_from_slice(&k_src[src..src + head_dim]);
                    vb[dst..dst + head_dim].copy_from_slice(&v_src[src..src + head_dim]);
                }
            }
            let k_t = Tensor::from_vec(kb, (num_blocks, kv_heads, block_size, head_dim), &dev)?
                .to_dtype(dt)?;
            let v_t = Tensor::from_vec(vb, (num_blocks, kv_heads, block_size, head_dim), &dev)?
                .to_dtype(dt)?;
            Ok((k_t, v_t, table, table_gpu))
        } else {
            let x_vec = if dt == DType::F8E4M3 { 16usize } else { 8usize };
            let chunks = head_dim / x_vec;
            let mut kb = vec![0.0f32; num_blocks * kv_heads * chunks * block_size * x_vec];
            let mut vb = vec![0.0f32; num_blocks * kv_heads * head_dim * block_size];
            for h in 0..kv_heads {
                for tok in 0..total {
                    let blk = table[tok / block_size] as usize;
                    let off = tok % block_size;
                    let src = (h * total + tok) * head_dim;
                    for d in 0..head_dim {
                        let k_idx = (((blk * kv_heads + h) * chunks + d / x_vec) * block_size
                            + off)
                            * x_vec
                            + (d % x_vec);
                        let v_idx = ((blk * kv_heads + h) * head_dim + d) * block_size + off;
                        kb[k_idx] = k_src[src + d];
                        vb[v_idx] = v_src[src + d];
                    }
                }
            }
            let k_t = Tensor::from_vec(
                kb,
                (num_blocks, kv_heads, chunks, block_size, x_vec),
                &Device::Cpu,
            )?
            .to_dtype(dt)?
            .to_device(&dev)?;
            let v_t = Tensor::from_vec(
                vb,
                (num_blocks, kv_heads, head_dim, block_size),
                &Device::Cpu,
            )?
            .to_dtype(dt)?
            .to_device(&dev)?;
            Ok((k_t, v_t, table, table_gpu))
        }
    };

    for &(a, n) in &[(0usize, 2200usize), (4096usize, 16usize)] {
        let total = a + n;
        let groups = total / cfg.ratio;
        let mut rng = StdRng::seed_from_u64(0x9A6E_0001 + a as u64);
        let iq_f32 = grid(&mut rng, n * cfg.heads * cfg.dim, 8);
        let kc_f32 = grid(&mut rng, groups * cfg.dim, 8);
        let q_f32 = grid(&mut rng, heads * n * head_dim, 8);
        let k_f32 = grid(&mut rng, kv_heads * total * head_dim, 4);
        let v_f32 = grid(&mut rng, kv_heads * total * head_dim, 4);

        for &(label, q_dt, kv_dt, hnd, tol) in &[
            ("std_f16", DType::F16, DType::F16, false, 1e-3f32),
            ("std_bf16", DType::BF16, DType::BF16, false, 1e-2f32),
            ("hnd_bf16", DType::BF16, DType::BF16, true, 1e-2f32),
            ("std_fp8_bf16", DType::BF16, DType::F8E4M3, false, 1e-2f32),
        ] {
            let iq =
                Tensor::from_vec(iq_f32.clone(), (n, cfg.heads, cfg.dim), &dev)?.to_dtype(q_dt)?;
            let kc = Tensor::from_vec(kc_f32.clone(), (groups, cfg.dim), &dev)?.to_dtype(q_dt)?;
            let q_seq =
                Tensor::from_vec(q_f32.clone(), (heads, n, head_dim), &dev)?.to_dtype(q_dt)?;
            let (k_p, v_p, table, table_gpu) = pack_paged(&k_f32, &v_f32, total, kv_dt, hnd)?;
            let k_scale = (kv_dt == DType::F8E4M3)
                .then(|| Tensor::from_vec(vec![0.75f32], (1,), &dev))
                .transpose()?;
            let v_scale = (kv_dt == DType::F8E4M3)
                .then(|| Tensor::from_vec(vec![1.25f32], (1,), &dev))
                .transpose()?;
            let kv_pair = (k_p, v_p);
            let main = if hnd {
                Pair::Paged {
                    k: &kv_pair.0,
                    v: &kv_pair.1,
                    k_scale: k_scale.as_ref(),
                    v_scale: v_scale.as_ref(),
                    target_dtype: Some(q_dt),
                    layout: (Layout::Hnd, Layout::Hnd),
                    table: &table,
                    table_gpu: Some(&table_gpu),
                    size: block_size,
                }
            } else {
                Pair::paged_with_scales(
                    &kv_pair,
                    (k_scale.as_ref(), v_scale.as_ref()),
                    Some(q_dt),
                    &table,
                    Some(&table_gpu),
                    block_size,
                )?
            };

            let pos: Vec<usize> = (a..a + n).collect();
            let sel = select(&iq, &kc, &pos, &cfg)?;
            let y_ref = sparse(&q_seq, &sel, &main, kv_heads)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            let y_fast = if a < cfg.width() {
                let dense_n = (cfg.width() - a).min(n);
                let y_dense =
                    try_dense_prefix_gpu(&q_seq, &main, a, dense_n, heads, kv_heads, head_dim)?
                        .expect("try_dense_prefix_gpu must dispatch on Metal");
                let sparse_n = n - dense_n;
                let y_sparse = try_sparse_prefill_gpu(
                    &q_seq.narrow(1, dense_n, sparse_n)?,
                    &iq.narrow(0, dense_n, sparse_n)?,
                    &kc,
                    &main,
                    a + dense_n,
                    &cfg,
                )?
                .expect("try_sparse_prefill_gpu must dispatch for Pair::Paged");
                Tensor::cat(&[&y_dense, &y_sparse], 1)?
            } else {
                try_sparse_prefill_gpu(&q_seq, &iq, &kc, &main, a, &cfg)?
                    .expect("try_sparse_prefill_gpu must dispatch for Pair::Paged")
            }
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;

            let max_diff = y_ref
                .iter()
                .zip(&y_fast)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            eprintln!("[QSA Paged Parity {label} a={a} n={n}] max_diff={max_diff:.6} (tol={tol})");
            assert!(
                max_diff < tol,
                "Metal paged QSA parity failed ({label} a={a} n={n}): max_diff={max_diff} >= {tol}"
            );
        }
    }

    for &(label, a, n, iters) in &[
        ("prefill_2641", 0usize, 2641usize, 2usize),
        ("prefill_4096", 0usize, 4096usize, 2usize),
        ("prefill_10537", 0usize, 10537usize, 1usize),
        ("dflash2_verify_S8_off4096", 4096usize, 8usize, 10usize),
        ("dflash2_verify_S16_off4096", 4096usize, 16usize, 10usize),
    ] {
        let total = a + n;
        let groups = total / cfg.ratio;
        let mut rng = StdRng::seed_from_u64(0x9A6E_BEEF + (total as u64));
        let iq = {
            let base = Tensor::from_vec(
                grid(&mut rng, n.div_ceil(128) * cfg.heads * cfg.dim, 8),
                (n.div_ceil(128), 1, cfg.heads, cfg.dim),
                &dev,
            )?;
            let rep = base
                .repeat((1, 128, 1, 1))?
                .reshape((n.div_ceil(128) * 128, cfg.heads, cfg.dim))?
                .narrow(0, 0, n)?;
            let noise = (Tensor::from_vec(
                grid(&mut rng, n * cfg.heads * cfg.dim, 8),
                (n, cfg.heads, cfg.dim),
                &dev,
            )? * 0.15)?;
            (rep + noise)?.to_dtype(DType::BF16)?
        };
        let kc = Tensor::from_vec(grid(&mut rng, groups * cfg.dim, 8), (groups, cfg.dim), &dev)?
            .to_dtype(DType::BF16)?;
        let q_seq = Tensor::from_vec(
            grid(&mut rng, heads * n * head_dim, 8),
            (heads, n, head_dim),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let k_f32 = grid(&mut rng, kv_heads * total * head_dim, 4);
        let v_f32 = grid(&mut rng, kv_heads * total * head_dim, 4);
        let (k_p, v_p, table, table_gpu) = pack_paged(&k_f32, &v_f32, total, DType::BF16, false)?;
        let kv_pair = (k_p, v_p);
        let main = Pair::paged_with_scales(
            &kv_pair,
            (None, None),
            Some(DType::BF16),
            &table,
            Some(&table_gpu),
            block_size,
        )?;

        let run_legacy = || -> Result<Tensor> {
            let pos: Vec<usize> = (a..a + n).collect();
            let sel = select(&iq, &kc, &pos, &cfg)?;
            sparse(&q_seq, &sel, &main, kv_heads)
        };
        let run_fast = || -> Result<Tensor> {
            if a < cfg.width() {
                let dense_n = (cfg.width() - a).min(n);
                let y_dense =
                    try_dense_prefix_gpu(&q_seq, &main, a, dense_n, heads, kv_heads, head_dim)?
                        .expect("dense prefix");
                let sparse_n = n - dense_n;
                let y_sparse = try_sparse_prefill_gpu(
                    &q_seq.narrow(1, dense_n, sparse_n)?,
                    &iq.narrow(0, dense_n, sparse_n)?,
                    &kc,
                    &main,
                    a + dense_n,
                    &cfg,
                )?
                .expect("paged metal sparse");
                Tensor::cat(&[&y_dense, &y_sparse], 1)
            } else {
                Ok(try_sparse_prefill_gpu(&q_seq, &iq, &kc, &main, a, &cfg)?
                    .expect("paged metal sparse"))
            }
        };

        let y_ref = run_legacy()?;
        let y_fast = run_fast()?;
        dev.synchronize()?;
        let diff = (&y_ref.to_dtype(DType::F32)? - &y_fast.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(diff < 2e-2, "{label} parity diff={diff}");

        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let _ = run_legacy()?;
        }
        dev.synchronize()?;
        let legacy_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;

        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            let _ = run_fast()?;
        }
        dev.synchronize()?;
        let fast_ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;

        eprintln!(
            "[QSA Paged Bench {label}] max_diff={diff:.5} | BEFORE(legacy)={legacy_ms:.2} ms/L ({:.1} ms/10L) | AFTER(fused_paged)={fast_ms:.2} ms/L ({:.1} ms/10L) | speedup={:.2}x",
            legacy_ms * 10.0,
            fast_ms * 10.0,
            legacy_ms / fast_ms,
        );
    }
    Ok(())
}
