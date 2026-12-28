#[allow(unused_imports)]
use super::*;
#[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
use crate::models::qsa::layout::union;
#[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
use crate::models::qsa::prefill::select_top_groups_gpu;

/// Live GPU Zen7-geometry parity + latency check: compares the zero-sync GPU sparse decode
/// pipeline (`scores -> try_qsa_topk_expand -> try_qsa_gather_paged_kv -> attend_single_sparse`)
/// against the legacy CPU-sync path (`to_vec2 -> top -> At::new -> Layout::rows -> mask ->
/// softmax_pv`) at Zen7 `pp2048` geometry (`ctx=4617, blocks=512, ratio=4, H=16, H_kv=2, D=256`).
#[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
#[test]
fn qsa_gpu_zero_sync_zen7_parity_and_speed() -> Result<()> {
    let dev = {
        #[cfg(feature = "cuda")]
        {
            Device::new_cuda(0)?
        }
        #[cfg(all(not(feature = "cuda"), feature = "rocm"))]
        {
            Device::new_rocm(0)?
        }
        #[cfg(all(not(feature = "cuda"), not(feature = "rocm"), feature = "metal"))]
        {
            Device::new_metal(0)?
        }
    };
    let cfg = Config::new(4, 64, 4, 2048)?;
    let ctx = 4617usize;
    let a = ctx - 1;
    let visible_g = cfg.visible(a);
    let tail_start = visible_g * cfg.ratio;
    let tail_len = (a + 1) - tail_start;
    let out_width = cfg.blocks * cfg.ratio + tail_len;
    let heads = 16usize;
    let kv_heads = 2usize;
    let head_dim = 256usize;
    let block_size = 16usize;
    let x_vec = 8usize;
    let num_blocks = ctx.div_ceil(block_size);
    let table: Vec<u32> = (0..num_blocks as u32).rev().collect();
    let table_gpu = Tensor::from_slice(&table, table.len(), &dev)?;

    let mut rng = StdRng::seed_from_u64(42);
    let iq = Tensor::from_vec(
        grid(&mut rng, cfg.heads * cfg.dim, 8),
        (1, cfg.heads, cfg.dim),
        &dev,
    )?
    .to_dtype(DType::BF16)?;
    let kc = Tensor::from_vec(
        grid(&mut rng, visible_g * cfg.dim, 8),
        (visible_g, cfg.dim),
        &dev,
    )?
    .to_dtype(DType::BF16)?;
    let q_seq = Tensor::from_vec(
        grid(&mut rng, heads * head_dim, 8),
        (heads, 1, head_dim),
        &dev,
    )?
    .to_dtype(DType::BF16)?;
    let k_cache = Tensor::from_vec(
        grid(
            &mut rng,
            num_blocks * kv_heads * (head_dim / x_vec) * block_size * x_vec,
            4,
        ),
        (num_blocks, kv_heads, head_dim / x_vec, block_size, x_vec),
        &dev,
    )?
    .to_dtype(DType::BF16)?;
    let v_cache = Tensor::from_vec(
        grid(&mut rng, num_blocks * kv_heads * head_dim * block_size, 4),
        (num_blocks, kv_heads, head_dim, block_size),
        &dev,
    )?
    .to_dtype(DType::BF16)?;

    let kv_pair = (k_cache, v_cache);
    let main = Pair::paged_with_scales(
        &kv_pair,
        (None, None),
        Some(DType::BF16),
        &table,
        Some(&table_gpu),
        block_size,
    )?;

    // 1. Legacy CPU-sync reference path
    let legacy_step = || -> Result<Tensor> {
        let s_gpu = scores(&iq, &kc)?;
        let s_host = s_gpu.to_vec2::<f32>()?;
        let kept = top(&s_host[0][..visible_g], cfg.blocks);
        let mut toks: Vec<u32> = kept
            .into_iter()
            .flat_map(|g| (g * cfg.ratio..(g + 1) * cfg.ratio).map(|t| t as u32))
            .collect();
        toks.extend((tail_start..=a).map(|t| t as u32));
        let at = At::new(&toks, Some((&table, block_size)), &dev)?;
        let At::Paged { block, offset, .. } = &at else {
            unreachable!()
        };
        let k_sel = Layout::Key.rows(&kv_pair.0, block, offset, None, Some(DType::BF16))?;
        let v_sel = Layout::Value.rows(&kv_pair.1, block, offset, None, Some(DType::BF16))?;
        let fold = heads / kv_heads;
        let mask = Tensor::zeros((fold, toks.len()), DType::F32, &dev)?;
        let qg = q_seq.contiguous()?.reshape((kv_heads, fold, head_dim))?;
        softmax_pv(&qg, &k_sel, &v_sel, &mask)?.reshape((heads, 1, head_dim))
    };

    // 2. New zero-sync GPU path
    let fast_step = || -> Result<Tensor> {
        let s_gpu = scores(&iq, &kc)?;
        let meta_t = Tensor::from_vec(
            vec![visible_g as u32, tail_start as u32, tail_len as u32],
            (3,),
            &dev,
        )?;
        let tokens_gpu = hanzo_ml::dflash2_qsa::try_qsa_topk_expand(
            &s_gpu, &meta_t, cfg.blocks, cfg.ratio, out_width,
        )?
        .expect("try_qsa_topk_expand must dispatch on GPU")
        .squeeze(0)?;
        let k_sel = main
            .try_rows_by_tokens(&tokens_gpu, true)?
            .expect("try_rows_by_tokens K must dispatch on GPU");
        let v_sel = main
            .try_rows_by_tokens(&tokens_gpu, false)?
            .expect("try_rows_by_tokens V must dispatch on GPU");
        attend_single_sparse(&q_seq, &k_sel, &v_sel, heads, kv_heads, head_dim)
    };

    let y_ref = legacy_step()?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let y_fast = fast_step()?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let max_diff = y_ref
        .iter()
        .zip(&y_fast)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 2e-2,
        "zero-sync GPU QSA decode max_diff={max_diff} vs legacy"
    );

    // Warmup + 20 timed iterations (10 QSA layers/token -> report both per-layer and 10-layer cost)
    for _ in 0..3 {
        let _ = legacy_step()?;
        let _ = fast_step()?;
    }
    dev.synchronize()?;
    let t0 = std::time::Instant::now();
    for _ in 0..20 {
        let _ = legacy_step()?;
    }
    dev.synchronize()?;
    let legacy_us = t0.elapsed().as_secs_f64() * 1e6 / 20.0;

    let t1 = std::time::Instant::now();
    for _ in 0..20 {
        let _ = fast_step()?;
    }
    dev.synchronize()?;
    let fast_us = t1.elapsed().as_secs_f64() * 1e6 / 20.0;
    eprintln!(
        "[QSA Zen7 ctx={ctx} GPU] max_diff={max_diff:.5} | legacy={legacy_us:.1} us/layer ({:.2} ms/10L) | zero_sync_gpu={fast_us:.1} us/layer ({:.2} ms/10L) | speedup={:.2}x",
        legacy_us * 10.0 / 1000.0,
        fast_us * 10.0 / 1000.0,
        legacy_us / fast_us
    );
    Ok(())
}

/// Zen7 Metal long-context prefill parity & speed: compares legacy `select` + F32 `softmax_pv`
/// against dense-prefix Metal STEEL causal `sdpa` + fused masked Metal STEEL `sdpa` in `sparse`.
#[cfg(feature = "metal")]
#[test]
fn qsa_metal_prefill_zen7_parity_and_speed() -> Result<()> {
    let Some(dev) =
        crate::models::zen_dsl::test_device::metal(0, "qsa_metal_prefill_zen7_parity_and_speed")?
    else {
        return Ok(());
    };
    let cfg = Config {
        heads: 4,
        dim: 128,
        ratio: 4,
        blocks: 512,
    };
    let heads = 16usize;
    let kv_heads = 2usize;
    let head_dim = 256usize;
    let fold = heads / kv_heads;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    // Legacy F32 softmax_pv sparse helper (pre-optimization baseline).
    let legacy_sparse = |q: &Tensor, sel: &[Vec<u32>], main: &Pair| -> Result<Tensor> {
        let (h, n, hd) = q.dims3()?;
        let mut out = Vec::new();
        let mut i = 0;
        while i < n {
            let (mut tokens, mut kept, mut j) = (sel[i].clone(), sel[i].len(), i + 1);
            while j < n {
                let merged = union(&tokens, &sel[j]);
                let rows = j + 1 - i;
                let area = rows * merged.len();
                if merged.len() > UNION || area > LOGITS || area > 2 * (kept + sel[j].len()) {
                    break;
                }
                (tokens, kept, j) = (merged, kept + sel[j].len(), j + 1);
            }
            let rows = j - i;
            let width = tokens.len();
            let at = main.at(&tokens)?;
            let (k, v) = (main.keys(&at)?, main.values(&at)?);
            let mut mask = vec![0u8; rows * width];
            for (row, s) in mask.chunks_exact_mut(width).zip(&sel[i..j]) {
                let mut c = 0;
                for &t in s {
                    while tokens[c] != t {
                        c += 1;
                    }
                    row[c] = 1;
                }
            }
            let mask = Tensor::from_vec(mask, (1, rows, width), q.device())?
                .to_dtype(DType::F32)?
                .affine(1e30, -1e30)?
                .repeat((fold, 1, 1))?
                .reshape((fold * rows, width))?;
            let qg = q
                .narrow(1, i, rows)?
                .contiguous()?
                .reshape((kv_heads, fold * rows, hd))?;
            let y = softmax_pv(&qg, &k, &v, &mask)?;
            out.push(y.reshape((h, rows, hd))?);
            i = j;
        }
        Tensor::cat(&out, 1)
    };

    // 1. Parity test at seq=2641 (a=0) and chunked continuation (a=500, n=1800 crossing 2051).
    for (a, n) in [(0usize, 2641usize), (500usize, 1800usize)] {
        let total = a + n;
        let groups = total / cfg.ratio;
        let mut rng = StdRng::seed_from_u64(0x515A_0001 + a as u64);
        let iq = Tensor::from_vec(
            grid(&mut rng, n * cfg.heads * cfg.dim, 8),
            (n, cfg.heads, cfg.dim),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let kc = Tensor::from_vec(grid(&mut rng, groups * cfg.dim, 8), (groups, cfg.dim), &dev)?
            .to_dtype(DType::BF16)?;
        let q_seq = Tensor::from_vec(
            grid(&mut rng, heads * n * head_dim, 8),
            (heads, n, head_dim),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let k_full = Tensor::from_vec(
            grid(&mut rng, kv_heads * total * head_dim, 4),
            (1, kv_heads, total, head_dim),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let v_full = Tensor::from_vec(
            grid(&mut rng, kv_heads * total * head_dim, 4),
            (1, kv_heads, total, head_dim),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let main = Pair::Eager(k_full.clone(), v_full.clone());

        let run_legacy = || -> Result<Tensor> {
            let pos: Vec<usize> = (a..a + n).collect();
            let sel = select(&iq, &kc, &pos, &cfg)?;
            legacy_sparse(&q_seq, &sel, &main)
        };
        let run_fast = || -> Result<Tensor> {
            let dense_n = (cfg.width() - a).min(n);
            let kv_len = a + dense_n;
            let k_dense = k_full.narrow(2, 0, kv_len)?.contiguous()?;
            let v_dense = v_full.narrow(2, 0, kv_len)?.contiguous()?;
            let q_dense = q_seq.narrow(1, 0, dense_n)?.unsqueeze(0)?.contiguous()?;
            let y_dense =
                hanzo_nn::ops::sdpa(&q_dense, &k_dense, &v_dense, None, true, scale, 1.0)?
                    .squeeze(0)?;
            let sparse_n = n - dense_n;
            let y_sparse = try_sparse_prefill_gpu(
                &q_seq.narrow(1, dense_n, sparse_n)?,
                &iq.narrow(0, dense_n, sparse_n)?,
                &kc,
                &main,
                a + dense_n,
                &cfg,
            )?
            .expect("Metal fused QSA sparse prefill must dispatch");
            Tensor::cat(&[&y_dense, &y_sparse], 1)
        };

        let y_ref = run_legacy()?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let y_fast = run_fast()?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let max_diff = y_ref
            .iter()
            .zip(&y_fast)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 2e-2,
            "Metal QSA prefill (a={a}, n={n}) max_diff={max_diff}"
        );

        if a == 0 {
            // Warmup + timing at 2641
            let _ = run_legacy()?;
            let _ = run_fast()?;
            dev.synchronize()?;
            let t0 = std::time::Instant::now();
            let _ = run_legacy()?;
            dev.synchronize()?;
            let legacy_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t1 = std::time::Instant::now();
            let _ = run_fast()?;
            dev.synchronize()?;
            let fast_ms = t1.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "[QSA Zen7 Metal prefill seq={n}] max_diff={max_diff:.5} | legacy={legacy_ms:.1} ms/L ({:.0} ms/10L) | fused_metal={fast_ms:.1} ms/L ({:.0} ms/10L) | speedup={:.2}x",
                legacy_ms * 10.0,
                fast_ms * 10.0,
                legacy_ms / fast_ms
            );
        }
    }

    // 2. Long-context timing breakdown at seq=10537 (a=0) with BOTH realistic correlated queries
    //    (nearby tokens share ~80% of top-512 groups, like real code/text) and uniform random queries.
    for (label, correlated) in [("correlated", true), ("random", false)] {
        let n = 10537usize;
        let groups = n / cfg.ratio;
        let mut rng = StdRng::seed_from_u64(0x515A_10537);
        let iq = if correlated {
            // Smoothly varying queries across 128-token windows to model real code/text locality.
            let base = Tensor::from_vec(
                grid(&mut rng, (n.div_ceil(128)) * cfg.heads * cfg.dim, 8),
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
        } else {
            Tensor::from_vec(
                grid(&mut rng, n * cfg.heads * cfg.dim, 8),
                (n, cfg.heads, cfg.dim),
                &dev,
            )?
            .to_dtype(DType::BF16)?
        };
        let kc = Tensor::from_vec(grid(&mut rng, groups * cfg.dim, 8), (groups, cfg.dim), &dev)?
            .to_dtype(DType::BF16)?;
        let q_seq = Tensor::from_vec(
            grid(&mut rng, heads * n * head_dim, 8),
            (heads, n, head_dim),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let k_full = Tensor::from_vec(
            grid(&mut rng, kv_heads * n * head_dim, 4),
            (1, kv_heads, n, head_dim),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let v_full = Tensor::from_vec(
            grid(&mut rng, kv_heads * n * head_dim, 4),
            (1, kv_heads, n, head_dim),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let main = Pair::Eager(k_full.clone(), v_full.clone());

        dev.synchronize()?;
        let t0 = std::time::Instant::now();
        let dense_n = cfg.width().min(n);
        let k_dense = k_full.narrow(2, 0, dense_n)?.contiguous()?;
        let v_dense = v_full.narrow(2, 0, dense_n)?.contiguous()?;
        let q_dense = q_seq.narrow(1, 0, dense_n)?.unsqueeze(0)?.contiguous()?;
        let _y_dense = hanzo_nn::ops::sdpa(&q_dense, &k_dense, &v_dense, None, true, scale, 1.0)?
            .squeeze(0)?;
        dev.synchronize()?;
        let dense_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t1 = std::time::Instant::now();
        let sparse_n = n - dense_n;
        let pos: Vec<usize> = (dense_n..n).collect();
        let sel = select(&iq.narrow(0, dense_n, sparse_n)?, &kc, &pos, &cfg)?;
        dev.synchronize()?;
        let select_ms = t1.elapsed().as_secs_f64() * 1e3;

        let t2 = std::time::Instant::now();
        let _y_legacy = legacy_sparse(&q_seq.narrow(1, dense_n, sparse_n)?, &sel, &main)?;
        dev.synchronize()?;
        let legacy_sparse_ms = t2.elapsed().as_secs_f64() * 1e3;

        let t3 = std::time::Instant::now();
        let top_groups = select_top_groups_gpu(
            &iq.narrow(0, dense_n, sparse_n)?,
            &kc,
            dense_n,
            sparse_n,
            &cfg,
        )?
        .expect("select_top_groups_gpu must dispatch");
        dev.synchronize()?;
        let topk_gpu_ms = t3.elapsed().as_secs_f64() * 1e3;

        let t4 = std::time::Instant::now();
        let y_metal = crate::metal::qsa::try_qsa_sparse_prefill_eager_metal(
            &q_seq.narrow(1, dense_n, sparse_n)?,
            &k_full,
            &v_full,
            &top_groups,
            cfg.ratio,
            dense_n,
        )?
        .expect("Metal fused QSA sparse prefill must dispatch");
        dev.synchronize()?;
        let kernel_ms = t4.elapsed().as_secs_f64() * 1e3;
        let metal_total_sparse_ms = topk_gpu_ms + kernel_ms;

        let diff = (&y_metal.to_dtype(DType::F32)? - &_y_legacy.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            diff < 2e-2,
            "Metal fused QSA sparse prefill ({label}) diff={diff}"
        );

        let legacy_total = dense_ms + select_ms + legacy_sparse_ms;
        let metal_total = dense_ms + metal_total_sparse_ms;
        eprintln!(
            "[QSA Zen7 seq={n} {label}] max_diff={diff:.5} | dense_2051={dense_ms:.1}ms | legacy={:.1}ms ({:.0}ms/10L) | topk_gpu={topk_gpu_ms:.1}ms + kernel={kernel_ms:.1}ms = {metal_total:.1}ms/L ({:.0}ms/10L) | speedup={:.2}x",
            legacy_total,
            legacy_total * 10.0,
            metal_total * 10.0,
            legacy_total / metal_total,
        );
    }
    Ok(())
}

#[cfg(feature = "rocm")]
#[test]
fn rocm_qsa_sparse_prefill_and_verify_parity_and_bench() -> Result<()> {
    let Some(dev) = crate::models::zen_dsl::test_device::rocm(
        0,
        "rocm_qsa_sparse_prefill_and_verify_parity_and_bench",
    )?
    else {
        return Ok(());
    };
    let cfg = Config {
        heads: 4,
        dim: 64,
        blocks: 512,
        ratio: 4,
    };
    let (heads, kv_heads, head_dim, block_size, x_vec) =
        (16usize, 2usize, 256usize, 32usize, 8usize);

    let make_paged = |k_eager: &Tensor,
                      v_eager: &Tensor,
                      total: usize|
     -> Result<(Tensor, Tensor, Vec<u32>, Tensor)> {
        let num_blocks = total.div_ceil(block_size);
        let pad_tokens = num_blocks * block_size;
        let k_pad = if pad_tokens > total {
            Tensor::cat(
                &[
                    k_eager,
                    &Tensor::zeros(
                        (1, kv_heads, pad_tokens - total, head_dim),
                        k_eager.dtype(),
                        &dev,
                    )?,
                ],
                2,
            )?
        } else {
            k_eager.clone()
        };
        let v_pad = if pad_tokens > total {
            Tensor::cat(
                &[
                    v_eager,
                    &Tensor::zeros(
                        (1, kv_heads, pad_tokens - total, head_dim),
                        v_eager.dtype(),
                        &dev,
                    )?,
                ],
                2,
            )?
        } else {
            v_eager.clone()
        };
        let table: Vec<u32> = (0..num_blocks as u32).rev().collect();
        let inv_order: Vec<u32> = (0..num_blocks as u32).rev().collect();
        let inv_t = Tensor::from_vec(inv_order, (num_blocks,), &dev)?;

        let chunks = head_dim / x_vec;
        let k_blk = k_pad
            .squeeze(0)?
            .reshape((kv_heads, num_blocks, block_size, chunks, x_vec))?
            .permute((1, 0, 3, 2, 4))?
            .contiguous()?
            .index_select(&inv_t, 0)?
            .contiguous()?;
        let v_blk = v_pad
            .squeeze(0)?
            .reshape((kv_heads, num_blocks, block_size, head_dim))?
            .permute((1, 0, 3, 2))?
            .contiguous()?
            .index_select(&inv_t, 0)?
            .contiguous()?;
        let bt_gpu = Tensor::from_slice(&table, table.len(), &dev)?;
        Ok((k_blk, v_blk, table, bt_gpu))
    };

    let cases: &[(&str, usize, usize, DType)] = &[
        ("prefill_2641_f16", 0, 2641, DType::F16),
        ("prefill_2641_bf16", 0, 2641, DType::BF16),
        ("prefill_4096_bf16", 0, 4096, DType::BF16),
        ("dflash_s8_off4096_f16", 4096, 8, DType::F16),
        ("dflash_s8_off4096_bf16", 4096, 8, DType::BF16),
        ("dflash_s16_off4096_bf16", 4096, 16, DType::BF16),
    ];
    for &(name, a, n, dtype) in cases {
        let total = a + n;
        let groups = total / cfg.ratio;
        let mut rng = StdRng::seed_from_u64(0xB0C1_0000 + total as u64 + n as u64);
        let iq = Tensor::from_vec(
            grid(&mut rng, n * cfg.heads * cfg.dim, 8),
            (n, cfg.heads, cfg.dim),
            &dev,
        )?
        .to_dtype(dtype)?;
        let kc = Tensor::from_vec(grid(&mut rng, groups * cfg.dim, 8), (groups, cfg.dim), &dev)?
            .to_dtype(dtype)?;
        let q_seq = Tensor::from_vec(
            grid(&mut rng, heads * n * head_dim, 8),
            (heads, n, head_dim),
            &dev,
        )?
        .to_dtype(dtype)?;
        let k_full = Tensor::from_vec(
            grid(&mut rng, kv_heads * total * head_dim, 4),
            (1, kv_heads, total, head_dim),
            &dev,
        )?
        .to_dtype(dtype)?;
        let v_full = Tensor::from_vec(
            grid(&mut rng, kv_heads * total * head_dim, 4),
            (1, kv_heads, total, head_dim),
            &dev,
        )?
        .to_dtype(dtype)?;

        let main_eager = Pair::Eager(k_full.clone(), v_full.clone());
        let pos: Vec<usize> = (a..a + n).collect();
        let sel = select(&iq, &kc, &pos, &cfg)?;
        let y_ref = sparse(&q_seq, &sel, &main_eager, kv_heads)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let y_eager = try_sparse_prefill_rocm(&q_seq, &iq, &kc, &main_eager, a, &cfg)?
            .expect("ROCm fused Eager QSA must dispatch")
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let max_diff_eager = y_ref
            .iter()
            .zip(&y_eager)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let mean_diff_eager = y_ref
            .iter()
            .zip(&y_eager)
            .map(|(x, y)| (x - y).abs())
            .sum::<f32>()
            / y_ref.len() as f32;

        let (k_blk, v_blk, table, bt_gpu) = make_paged(&k_full, &v_full, total)?;
        let paged_kv = (k_blk, v_blk);
        let main_paged = Pair::paged_with_scales(
            &paged_kv,
            (None, None),
            Some(dtype),
            &table,
            Some(&bt_gpu),
            block_size,
        )?;
        let y_paged = try_sparse_prefill_rocm(&q_seq, &iq, &kc, &main_paged, a, &cfg)?
            .expect("ROCm fused Paged QSA must dispatch")
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let max_diff_paged = y_ref
            .iter()
            .zip(&y_paged)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let max_diff_ep = y_eager
            .iter()
            .zip(&y_paged)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);

        let tol = match dtype {
            DType::F16 => 1e-3f32,
            DType::BF16 => 8e-3f32,
            _ => 1e-3f32,
        };
        assert!(
            max_diff_eager <= tol && mean_diff_eager < 1e-3,
            "ROCm Eager QSA ({name}): max_diff={max_diff_eager}, mean_diff={mean_diff_eager}"
        );
        assert_eq!(
            max_diff_ep, 0.0,
            "ROCm Eager vs Paged QSA ({name}) must be bit-identical, got max_diff={max_diff_ep}"
        );

        if matches!(
            name,
            "prefill_2641_bf16"
                | "prefill_4096_bf16"
                | "dflash_s8_off4096_bf16"
                | "dflash_s16_off4096_bf16"
        ) {
            dev.synchronize()?;
            let t0 = std::time::Instant::now();
            let sel_b = select(&iq, &kc, &pos, &cfg)?;
            let _ = sparse(&q_seq, &sel_b, &main_paged, kv_heads)?;
            dev.synchronize()?;
            let legacy_ms = t0.elapsed().as_secs_f64() * 1e3;

            let _ = try_sparse_prefill_rocm(&q_seq, &iq, &kc, &main_paged, a, &cfg)?;
            dev.synchronize()?;
            let iters = if n <= 16 { 20 } else { 3 };
            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                let _ = try_sparse_prefill_rocm(&q_seq, &iq, &kc, &main_paged, a, &cfg)?;
            }
            dev.synchronize()?;
            let fused_paged_ms = (t1.elapsed().as_secs_f64() * 1e3) / iters as f64;

            let _ = try_sparse_prefill_rocm(&q_seq, &iq, &kc, &main_eager, a, &cfg)?;
            dev.synchronize()?;
            let t2 = std::time::Instant::now();
            for _ in 0..iters {
                let _ = try_sparse_prefill_rocm(&q_seq, &iq, &kc, &main_eager, a, &cfg)?;
            }
            dev.synchronize()?;
            let fused_eager_ms = (t2.elapsed().as_secs_f64() * 1e3) / iters as f64;

            eprintln!(
                "[QSA ROCm {name}] max_diff={max_diff_paged:.6} mean_diff={mean_diff_eager:.6} eager_vs_paged={max_diff_ep:.1} | legacy_paged={legacy_ms:.2} ms/L | fused_paged={fused_paged_ms:.2} ms/L ({:.2}x) | fused_eager={fused_eager_ms:.2} ms/L ({:.2}x)",
                legacy_ms / fused_paged_ms,
                legacy_ms / fused_eager_ms,
            );
        } else {
            eprintln!(
                "[QSA ROCm {name}] max_diff={max_diff_paged:.6} mean_diff={mean_diff_eager:.6} eager_vs_paged={max_diff_ep:.1} PASS"
            );
        }
    }

    // Long-context seq=10537 parity & benchmark (Paged + Eager BF16)
    let n = 10537usize;
    let groups = n / cfg.ratio;
    let mut rng = StdRng::seed_from_u64(0xB0C1_10537);
    let iq = Tensor::from_vec(
        grid(&mut rng, n * cfg.heads * cfg.dim, 8),
        (n, cfg.heads, cfg.dim),
        &dev,
    )?
    .to_dtype(DType::BF16)?;
    let kc = Tensor::from_vec(grid(&mut rng, groups * cfg.dim, 8), (groups, cfg.dim), &dev)?
        .to_dtype(DType::BF16)?;
    let q_seq = Tensor::from_vec(
        grid(&mut rng, heads * n * head_dim, 8),
        (heads, n, head_dim),
        &dev,
    )?
    .to_dtype(DType::BF16)?;
    let k_full = Tensor::from_vec(
        grid(&mut rng, kv_heads * n * head_dim, 4),
        (1, kv_heads, n, head_dim),
        &dev,
    )?
    .to_dtype(DType::BF16)?;
    let v_full = Tensor::from_vec(
        grid(&mut rng, kv_heads * n * head_dim, 4),
        (1, kv_heads, n, head_dim),
        &dev,
    )?
    .to_dtype(DType::BF16)?;
    let (k_blk, v_blk, table, bt_gpu) = make_paged(&k_full, &v_full, n)?;
    let paged_kv = (k_blk, v_blk);
    let main_paged = Pair::paged_with_scales(
        &paged_kv,
        (None, None),
        Some(DType::BF16),
        &table,
        Some(&bt_gpu),
        block_size,
    )?;
    let main_eager = Pair::Eager(k_full.clone(), v_full.clone());

    let pos: Vec<usize> = (0..n).collect();
    dev.synchronize()?;
    let t0 = std::time::Instant::now();
    let sel = select(&iq, &kc, &pos, &cfg)?;
    let y_ref = sparse(&q_seq, &sel, &main_paged, kv_heads)?;
    dev.synchronize()?;
    let legacy_ms = t0.elapsed().as_secs_f64() * 1e3;

    let _ = try_sparse_prefill_rocm(&q_seq, &iq, &kc, &main_paged, 0, &cfg)?;
    dev.synchronize()?;
    let t1 = std::time::Instant::now();
    let y_paged = try_sparse_prefill_rocm(&q_seq, &iq, &kc, &main_paged, 0, &cfg)?
        .expect("ROCm fused Paged 10537 must dispatch");
    dev.synchronize()?;
    let fused_paged_ms = t1.elapsed().as_secs_f64() * 1e3;

    let _ = try_sparse_prefill_rocm(&q_seq, &iq, &kc, &main_eager, 0, &cfg)?;
    dev.synchronize()?;
    let t2 = std::time::Instant::now();
    let y_eager = try_sparse_prefill_rocm(&q_seq, &iq, &kc, &main_eager, 0, &cfg)?
        .expect("ROCm fused Eager 10537 must dispatch");
    dev.synchronize()?;
    let fused_eager_ms = t2.elapsed().as_secs_f64() * 1e3;

    let diff_vec = (&y_paged.to_dtype(DType::F32)? - &y_ref.to_dtype(DType::F32)?)?
        .abs()?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let max_diff = diff_vec.iter().copied().fold(0.0f32, f32::max);
    let mean_diff = diff_vec.iter().sum::<f32>() / diff_vec.len() as f32;
    let ep_diff = (&y_paged.to_dtype(DType::F32)? - &y_eager.to_dtype(DType::F32)?)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    assert!(
        max_diff <= 8e-3 && mean_diff < 1e-3,
        "10537 max_diff={max_diff} mean_diff={mean_diff}"
    );
    assert_eq!(ep_diff, 0.0, "10537 eager vs paged must be bit-identical");

    eprintln!(
        "[QSA ROCm prefill_10537_bf16] max_diff={max_diff:.6} mean_diff={mean_diff:.6} eager_vs_paged={ep_diff:.1} | legacy_paged={legacy_ms:.1} ms/L ({:.0} ms/10L) | fused_paged={fused_paged_ms:.1} ms/L ({:.0} ms/10L, {:.2}x) | fused_eager={fused_eager_ms:.1} ms/L ({:.0} ms/10L, {:.2}x)",
        legacy_ms * 10.0,
        fused_paged_ms * 10.0,
        legacy_ms / fused_paged_ms,
        fused_eager_ms * 10.0,
        legacy_ms / fused_eager_ms,
    );
    Ok(())
}
