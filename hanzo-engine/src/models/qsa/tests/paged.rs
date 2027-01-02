use super::*;

/// Standard paged caches stored as `F8E4M3` (`x = 16`) read back and dequantize with per-cache
/// `k_scale`/`v_scale`, and FlashInfer HND accepts `F8E4M3` under `AttentionBackendKind::FlashInfer`.
#[test]
fn fp8_paged_rows_dequantize_with_scales_and_match_reference() -> Result<()> {
    use float8::F8E4M3;

    let dev = Device::Cpu;
    let (blocks, heads, dim, size, x, len) = (6usize, 2usize, 32usize, 4usize, 16usize, 13usize);
    let table = [5u32, 1, 3, 0];
    let mut rng = StdRng::seed_from_u64(0x7173_61f8);
    // Include values > 240 so non-unit k_scale / v_scale are exercised distinctly.
    let k_raw: Vec<f32> = (0..len * heads * dim)
        .map(|_| rng.random_range(-360.0f32..360.0))
        .collect();
    let v_raw: Vec<f32> = (0..len * heads * dim)
        .map(|_| rng.random_range(-600.0f32..600.0))
        .collect();
    let k_scale_val = 360.0f32 / 240.0;
    let v_scale_val = 600.0f32 / 240.0;

    let n = blocks * heads * dim * size;
    let mut kc = vec![F8E4M3::NAN; n];
    let mut vc = vec![F8E4M3::NAN; n];
    for t in 0..len {
        let (b, o) = (table[t / size] as usize, t % size);
        for h in 0..heads {
            for d in 0..dim {
                let src = (t * heads + h) * dim + d;
                kc[(((b * heads + h) * (dim / x) + d / x) * size + o) * x + d % x] =
                    F8E4M3::from_f32(k_raw[src] / k_scale_val);
                vc[((b * heads + h) * dim + d) * size + o] =
                    F8E4M3::from_f32(v_raw[src] / v_scale_val);
            }
        }
    }
    let kc_t = Tensor::from_vec(kc, (blocks, heads, dim / x, size, x), &dev)?;
    let vc_t = Tensor::from_vec(vc, (blocks, heads, dim, size), &dev)?;
    let ks_t = Tensor::new(k_scale_val, &dev)?;
    let vs_t = Tensor::new(v_scale_val, &dev)?;

    let tokens = [12u32, 0, 7, 3, 4, 11];
    let expected = |raw: &[f32], scale: f32, as_bf16: bool| -> Vec<f64> {
        (0..heads)
            .flat_map(|h| {
                tokens.iter().flat_map(move |&t| {
                    raw[(t as usize * heads + h) * dim..(t as usize * heads + h + 1) * dim]
                        .iter()
                        .map(move |&v| {
                            let dq = F8E4M3::from_f32(v / scale).to_f32() * scale;
                            if as_bf16 {
                                half::bf16::from_f32(dq).to_f64()
                            } else {
                                f64::from(dq)
                            }
                        })
                })
            })
            .collect()
    };

    let kv_pair = (kc_t, vc_t);
    for (target_dt, as_bf16) in [(DType::F32, false), (DType::BF16, true)] {
        let pair = Pair::paged_with_scales(
            &kv_pair,
            (Some(&ks_t), Some(&vs_t)),
            Some(target_dt),
            &table,
            None,
            size,
        )?;
        let at = pair.at(&tokens)?;
        let got_k = pair.keys(&at)?;
        let got_v = pair.values(&at)?;
        assert_eq!(got_k.dtype(), target_dt);
        assert_eq!(got_v.dtype(), target_dt);
        close(&got_k, &expected(&k_raw, k_scale_val, as_bf16), "fp8 keys")?;
        close(
            &got_v,
            &expected(&v_raw, v_scale_val, as_bf16),
            "fp8 values",
        )?;
    }

    // On CPU, AttentionBackendKind::from_cache routes to Standard which rejects rank-4 HND.
    let hnd = Tensor::zeros((blocks, heads, size, dim), DType::F8E4M3, &dev)?;
    assert!(Layout::of(&hnd, &hnd).is_err());

    // Under AttentionBackendKind::FlashInfer (CUDA sm_89+ with FLASHINFER_FP8_KV=1), HND
    // accepts F8E4M3 and dequantizes with k_scale / v_scale to match the same reference.
    assert_eq!(
        Layout::of_for_backend(&hnd, &hnd, AttentionBackendKind::FlashInfer)?,
        (Layout::Hnd, Layout::Hnd)
    );
    let mut kc_hnd = vec![F8E4M3::NAN; n];
    let mut vc_hnd = vec![F8E4M3::NAN; n];
    for t in 0..len {
        let (b, o) = (table[t / size] as usize, t % size);
        for h in 0..heads {
            for d in 0..dim {
                let src = (t * heads + h) * dim + d;
                let dst = ((b * heads + h) * size + o) * dim + d;
                kc_hnd[dst] = F8E4M3::from_f32(k_raw[src] / k_scale_val);
                vc_hnd[dst] = F8E4M3::from_f32(v_raw[src] / v_scale_val);
            }
        }
    }
    let kc_hnd_t = Tensor::from_vec(kc_hnd, (blocks, heads, size, dim), &dev)?;
    let vc_hnd_t = Tensor::from_vec(vc_hnd, (blocks, heads, size, dim), &dev)?;
    let at_hnd = At::new(&tokens, Some((&table, size)), &dev)?;
    let At::Paged { block, offset, .. } = &at_hnd else {
        unreachable!()
    };
    let got_k_hnd = Layout::Hnd.rows(&kc_hnd_t, block, offset, Some(&ks_t), Some(DType::F32))?;
    let got_v_hnd = Layout::Hnd.rows(&vc_hnd_t, block, offset, Some(&vs_t), Some(DType::F32))?;
    close(
        &got_k_hnd,
        &expected(&k_raw, k_scale_val, false),
        "fp8 hnd keys",
    )?;
    close(
        &got_v_hnd,
        &expected(&v_raw, v_scale_val, false),
        "fp8 hnd values",
    )?;
    Ok(())
}

/// Vulkan symmetric per-token Int8 (`U32`) paged KV caches (`[blocks, heads, size, wpt, 1]`
/// and `[blocks, heads, size, wpt]`) resolve to `Layout::Int8Key`/`Int8Value` and dequantize
/// selected tokens back to `F32` within the exact `1/254` symmetric int8 bound.
#[test]
fn paged_int8_qsa_cache_reads_and_dequantizes() -> Result<()> {
    let dev = Device::Cpu;
    let (blocks, heads, size, dim) = (2usize, 2usize, 4usize, 16usize);
    let wpt = hanzo_paged_attn::quant::words_per_token(dim);
    let mut k_buf = vec![0u32; blocks * heads * size * wpt];
    let mut v_buf = vec![0u32; blocks * heads * size * wpt];
    let mut ref_k = vec![0.0f32; blocks * heads * size * dim];
    let mut ref_v = vec![0.0f32; blocks * heads * size * dim];
    for b in 0..blocks {
        for h in 0..heads {
            for s in 0..size {
                let k_row: Vec<f32> = (0..dim)
                    .map(|d| ((b * 31 + h * 17 + s * 7 + d) as f32 - 20.0) * 0.25)
                    .collect();
                let v_row: Vec<f32> = (0..dim)
                    .map(|d| ((b * 13 + h * 11 + s * 5 + d) as f32 - 15.0) * 0.5)
                    .collect();
                let flat_row = (b * heads + h) * size + s;
                hanzo_paged_attn::quant::quantize_token(
                    &k_row,
                    &mut k_buf[flat_row * wpt..(flat_row + 1) * wpt],
                );
                hanzo_paged_attn::quant::quantize_token(
                    &v_row,
                    &mut v_buf[flat_row * wpt..(flat_row + 1) * wpt],
                );
                ref_k[flat_row * dim..(flat_row + 1) * dim].copy_from_slice(&k_row);
                ref_v[flat_row * dim..(flat_row + 1) * dim].copy_from_slice(&v_row);
            }
        }
    }
    let k_cache = Tensor::from_vec(k_buf, (blocks, heads, size, wpt, 1), &dev)?;
    let v_cache = Tensor::from_vec(v_buf, (blocks, heads, size, wpt), &dev)?;
    assert_eq!(
        Layout::of(&k_cache, &v_cache)?,
        (Layout::Int8Key, Layout::Int8Value)
    );
    let table = [1u32, 0u32]; // logical block 0 -> phys 1, logical block 1 -> phys 0
    let kv_pair = (k_cache, v_cache);
    let pair =
        Pair::paged_with_scales(&kv_pair, (None, None), Some(DType::F32), &table, None, size)?;
    let tokens = [0u32, 3u32, 5u32, 7u32];
    let at = pair.at(&tokens)?;
    let k_got = pair.keys(&at)?.to_vec3::<f32>()?;
    let v_got = pair.values(&at)?.to_vec3::<f32>()?;
    for (ti, &tok) in tokens.iter().enumerate() {
        let phys_b = table[tok as usize / size] as usize;
        let off = tok as usize % size;
        for h in 0..heads {
            let flat_row = (phys_b * heads + h) * size + off;
            let rk = &ref_k[flat_row * dim..(flat_row + 1) * dim];
            let rv = &ref_v[flat_row * dim..(flat_row + 1) * dim];
            let amax_k = rk.iter().fold(0.0f32, |m, &x| m.max(x.abs())).max(1e-6);
            let amax_v = rv.iter().fold(0.0f32, |m, &x| m.max(x.abs())).max(1e-6);
            for d in 0..dim {
                assert!(
                    (k_got[h][ti][d] - rk[d]).abs() / amax_k <= 1.0 / 254.0 + 1e-5,
                    "K mismatch at tok={tok} h={h} d={d}"
                );
                assert!(
                    (v_got[h][ti][d] - rv[d]).abs() / amax_v <= 1.0 / 254.0 + 1e-5,
                    "V mismatch at tok={tok} h={h} d={d}"
                );
            }
        }
    }
    Ok(())
}

/// Packed `Q4` (4-bit RHT + group-64 Lloyd-Max) and `Q3` (3-bit Polar-16 K / Polar-128 V)
/// `DType::U32` paged KV caches must resolve to their exact layouts via
/// `PackedKvFormat::from_cache_shapes`, dequantize to `[heads, n, head_dim]` with high cosine
/// similarity, and support the token-4 QSA group-close `Tensor::cat(&[&prior, &raw_2d], 0)`
/// round-trip at `head_dim = 128` (`Q3 v_wpt = 15`, `Q4 wpt = 18`) and `head_dim = 256`
/// without misrouting into Int8 `(wpt - 1) * 4`.
#[test]
fn paged_q4_and_q3_qsa_cache_reads_dequantizes_and_cats_group_close() -> Result<()> {
    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        dot / (na * nb).max(1e-12)
    }

    let dev = Device::Cpu;
    let (blocks, size) = (2usize, 4usize);
    let table = [1u32, 0u32]; // logical block 0 -> phys 1, logical block 1 -> phys 0

    for &(heads, dim) in &[(1usize, 128usize), (2usize, 256usize)] {
        // Deterministic pseudo-Gaussian test vectors per (block, head, slot).
        let mut ref_k = vec![0.0f32; blocks * heads * size * dim];
        let mut ref_v = vec![0.0f32; blocks * heads * size * dim];
        for b in 0..blocks {
            for h in 0..heads {
                for s in 0..size {
                    let flat_row = (b * heads + h) * size + s;
                    for d in 0..dim {
                        let tk = (b * 97 + h * 53 + s * 29 + d * 13 + 1) as f32;
                        let tv = (b * 89 + h * 47 + s * 23 + d * 17 + 3) as f32;
                        ref_k[flat_row * dim + d] = (tk * 0.31).sin() + 0.5 * (tk * 0.73).cos();
                        ref_v[flat_row * dim + d] = (tv * 0.27).cos() - 0.4 * (tv * 0.61).sin();
                    }
                }
            }
        }

        // 1. Q4 (4-bit RHT + group-64 Lloyd-Max): key [nb, h, bs, wpt/2, 2], value [nb, h, bs, wpt]
        let q4_wpt = hanzo_paged_attn::kv_quant::q4_words_per_token(dim);
        if dim == 128 {
            assert_eq!(q4_wpt, 18);
        }
        let mut q4_k_buf = vec![0u32; blocks * heads * size * q4_wpt];
        let mut q4_v_buf = vec![0u32; blocks * heads * size * q4_wpt];
        for row in 0..(blocks * heads * size) {
            hanzo_paged_attn::kv_quant::q4_quantize_token(
                &ref_k[row * dim..(row + 1) * dim],
                true,
                &mut q4_k_buf[row * q4_wpt..(row + 1) * q4_wpt],
            );
            hanzo_paged_attn::kv_quant::q4_quantize_token(
                &ref_v[row * dim..(row + 1) * dim],
                false,
                &mut q4_v_buf[row * q4_wpt..(row + 1) * q4_wpt],
            );
        }
        let q4_k_buf_ref = q4_k_buf.clone();
        let q4_v_buf_ref = q4_v_buf.clone();
        let q4_k = Tensor::from_vec(q4_k_buf, (blocks, heads, size, q4_wpt / 2, 2), &dev)?;
        let q4_v = Tensor::from_vec(q4_v_buf, (blocks, heads, size, q4_wpt), &dev)?;
        assert_eq!(
            Layout::of(&q4_k, &q4_v)?,
            (Layout::Q4Key(dim), Layout::Q4Value(dim))
        );
        let q4_pair_t = (q4_k, q4_v);
        let q4_pair = Pair::paged_with_scales(
            &q4_pair_t,
            (None, None),
            Some(DType::F32),
            &table,
            None,
            size,
        )?;
        let tokens = [0u32, 1u32, 2u32, 5u32, 7u32];
        let at = q4_pair.at(&tokens)?;
        let k_got = q4_pair.keys(&at)?;
        let v_got = q4_pair.values(&at)?;
        assert_eq!(k_got.dims(), &[heads, tokens.len(), dim]);
        assert_eq!(v_got.dims(), &[heads, tokens.len(), dim]);
        let k_got_v = k_got.to_vec3::<f32>()?;
        let v_got_v = v_got.to_vec3::<f32>()?;
        for (ti, &tok) in tokens.iter().enumerate() {
            let phys_b = table[tok as usize / size] as usize;
            let off = tok as usize % size;
            for h in 0..heads {
                let flat_row = (phys_b * heads + h) * size + off;
                let rk = &ref_k[flat_row * dim..(flat_row + 1) * dim];
                let rv = &ref_v[flat_row * dim..(flat_row + 1) * dim];
                let mut exact_k = vec![0.0f32; dim];
                let mut exact_v = vec![0.0f32; dim];
                hanzo_paged_attn::kv_quant::q4_dequantize_token(
                    &q4_k_buf_ref[flat_row * q4_wpt..(flat_row + 1) * q4_wpt],
                    dim,
                    &mut exact_k,
                );
                hanzo_paged_attn::kv_quant::q4_dequantize_token(
                    &q4_v_buf_ref[flat_row * q4_wpt..(flat_row + 1) * q4_wpt],
                    dim,
                    &mut exact_v,
                );
                assert_eq!(
                    k_got_v[h][ti], exact_k,
                    "Q4 K must match q4_dequantize_token bit-for-bit"
                );
                assert_eq!(
                    v_got_v[h][ti], exact_v,
                    "Q4 V must match q4_dequantize_token bit-for-bit"
                );
                let ck = cosine(&k_got_v[h][ti], rk);
                let cv = cosine(&v_got_v[h][ti], rv);
                assert!(
                    ck > 0.98,
                    "Q4 K cosine too low ({ck:.4}) dim={dim} tok={tok}"
                );
                assert!(
                    cv > 0.98,
                    "Q4 V cosine too low ({cv:.4}) dim={dim} tok={tok}"
                );
            }
        }

        // 2. Q3 (Polar-16 K / Polar-128 V): key [nb, h, bs, k_wpt, 1], value [nb, h, bs, v_wpt]
        let q3_kw = hanzo_paged_attn::kv_quant::q3_key_words_per_token(dim);
        let q3_vw = hanzo_paged_attn::kv_quant::q3_value_words_per_token(dim);
        if dim == 128 {
            assert_eq!(q3_kw, 9);
            assert_eq!(q3_vw, 15);
        }
        let mut q3_k_buf = vec![0u32; blocks * heads * size * q3_kw];
        let mut q3_v_buf = vec![0u32; blocks * heads * size * q3_vw];
        for row in 0..(blocks * heads * size) {
            hanzo_paged_attn::kv_quant::q3_quantize_key_token(
                &ref_k[row * dim..(row + 1) * dim],
                &mut q3_k_buf[row * q3_kw..(row + 1) * q3_kw],
            );
            hanzo_paged_attn::kv_quant::q3_quantize_value_token(
                &ref_v[row * dim..(row + 1) * dim],
                &mut q3_v_buf[row * q3_vw..(row + 1) * q3_vw],
            );
        }
        let q3_k_buf_ref = q3_k_buf.clone();
        let q3_v_buf_ref = q3_v_buf.clone();
        let q3_k = Tensor::from_vec(q3_k_buf, (blocks, heads, size, q3_kw, 1), &dev)?;
        let q3_v = Tensor::from_vec(q3_v_buf, (blocks, heads, size, q3_vw), &dev)?;
        assert_eq!(
            Layout::of(&q3_k, &q3_v)?,
            (Layout::Q3Key(dim), Layout::Q3Value(dim))
        );
        let q3_pair_t = (q3_k, q3_v);
        let q3_pair = Pair::paged_with_scales(
            &q3_pair_t,
            (None, None),
            Some(DType::F32),
            &table,
            None,
            size,
        )?;
        let at = q3_pair.at(&tokens)?;
        let k_got = q3_pair.keys(&at)?;
        let v_got = q3_pair.values(&at)?;
        assert_eq!(k_got.dims(), &[heads, tokens.len(), dim]);
        assert_eq!(v_got.dims(), &[heads, tokens.len(), dim]);
        let k_got_v = k_got.to_vec3::<f32>()?;
        let v_got_v = v_got.to_vec3::<f32>()?;
        for (ti, &tok) in tokens.iter().enumerate() {
            let phys_b = table[tok as usize / size] as usize;
            let off = tok as usize % size;
            for h in 0..heads {
                let flat_row = (phys_b * heads + h) * size + off;
                let rk = &ref_k[flat_row * dim..(flat_row + 1) * dim];
                let rv = &ref_v[flat_row * dim..(flat_row + 1) * dim];
                let mut exact_k = vec![0.0f32; dim];
                let mut exact_v = vec![0.0f32; dim];
                hanzo_paged_attn::kv_quant::q3_dequantize_key_token(
                    &q3_k_buf_ref[flat_row * q3_kw..(flat_row + 1) * q3_kw],
                    dim,
                    &mut exact_k,
                );
                hanzo_paged_attn::kv_quant::q3_dequantize_value_token(
                    &q3_v_buf_ref[flat_row * q3_vw..(flat_row + 1) * q3_vw],
                    dim,
                    &mut exact_v,
                );
                assert_eq!(
                    k_got_v[h][ti], exact_k,
                    "Q3 K must match q3_dequantize_key_token bit-for-bit"
                );
                assert_eq!(
                    v_got_v[h][ti], exact_v,
                    "Q3 V must match q3_dequantize_value_token bit-for-bit"
                );
                let ck = cosine(&k_got_v[h][ti], rk);
                let cv = cosine(&v_got_v[h][ti], rv);
                assert!(
                    ck > 0.85,
                    "Q3 K (Polar-16) cosine too low ({ck:.4}) dim={dim} tok={tok}"
                );
                assert!(
                    cv > 0.97,
                    "Q3 V (Polar-128) cosine too low ({cv:.4}) dim={dim} tok={tok}"
                );
            }
        }

        // 3. Exact token-4 group-close regression (heads == 1, ratio == 4, dim == 128):
        //    gather prior [0, 1, 2] -> [3, 128] and cat with raw_2d [1, 128] -> [4, 128].
        if heads == 1 && dim == 128 {
            let raw_2d = Tensor::zeros((1, dim), DType::BF16, &dev)?;
            for (label, cache_pair) in [("Q4", &q4_pair_t), ("Q3", &q3_pair_t)] {
                let idx_pair = Pair::paged_with_scales(
                    cache_pair,
                    (None, None),
                    Some(DType::BF16),
                    &table,
                    None,
                    size,
                )?;
                let prior = idx_pair
                    .values(&idx_pair.at(&[0u32, 1u32, 2u32])?)?
                    .squeeze(0)?;
                assert_eq!(prior.dims(), &[3, dim], "{label} prior shape mismatch");
                assert_eq!(prior.dtype(), DType::BF16);
                let cat_keys = Tensor::cat(&[&prior, &raw_2d], 0)?;
                assert_eq!(
                    cat_keys.dims(),
                    &[4, dim],
                    "{label} group-close cat shape mismatch"
                );
                // Also verify empty gather returns `[heads, 0, dim]`.
                let empty = idx_pair.values(&idx_pair.at(&[])?)?;
                assert_eq!(empty.dims(), &[1, 0, dim]);
            }
        }
    }

    // Unrecognized U32 packed shapes must fail cleanly instead of guessing Int8.
    let bad_k = Tensor::zeros((1, 1, 4, 7, 3), DType::U32, &dev)?;
    let bad_v = Tensor::zeros((1, 1, 4, 21), DType::U32, &dev)?;
    assert!(Layout::of(&bad_k, &bad_v).is_err());

    // Verify decode-graph packed-KV guard: dense non-closing B=1 stays graph-eligible,
    // while group-closing, sparse, and batched steps route eagerly.
    let cfg = Config {
        heads: 4,
        dim: 128,
        ratio: 4,
        blocks: 512,
    };
    assert!(!decode_graph_needs_packed_kv_read(cfg, &[0]));
    assert!(!decode_graph_needs_packed_kv_read(cfg, &[1]));
    assert!(!decode_graph_needs_packed_kv_read(cfg, &[2]));
    assert!(decode_graph_needs_packed_kv_read(cfg, &[3])); // closes group 0
    assert!(decode_graph_needs_packed_kv_read(cfg, &[cfg.width()])); // sparse
    assert!(decode_graph_needs_packed_kv_read(cfg, &[0, 1])); // batched B>1

    Ok(())
}

#[cfg(feature = "metal")]
#[test]
fn metal_paged_q4_and_q3_qsa_cache_group_close_roundtrip() -> Result<()> {
    let Ok(dev) = Device::new_metal(0) else {
        return Ok(());
    };
    let (blocks, heads, size, dim) = (2usize, 1usize, 4usize, 128usize);
    let table = [1u32, 0u32];
    let mut ref_v = vec![0.0f32; blocks * heads * size * dim];
    for (i, v) in ref_v.iter_mut().enumerate() {
        *v = ((i as f32) * 0.19).sin() + 0.3 * ((i as f32) * 0.43).cos();
    }
    let q3_kw = hanzo_paged_attn::kv_quant::q3_key_words_per_token(dim);
    let q3_vw = hanzo_paged_attn::kv_quant::q3_value_words_per_token(dim);
    let mut q3_k_buf = vec![0u32; blocks * heads * size * q3_kw];
    let mut q3_v_buf = vec![0u32; blocks * heads * size * q3_vw];
    for row in 0..(blocks * heads * size) {
        hanzo_paged_attn::kv_quant::q3_quantize_key_token(
            &ref_v[row * dim..(row + 1) * dim],
            &mut q3_k_buf[row * q3_kw..(row + 1) * q3_kw],
        );
        hanzo_paged_attn::kv_quant::q3_quantize_value_token(
            &ref_v[row * dim..(row + 1) * dim],
            &mut q3_v_buf[row * q3_vw..(row + 1) * q3_vw],
        );
    }
    let q3_k = Tensor::from_vec(q3_k_buf, (blocks, heads, size, q3_kw, 1), &dev)?;
    let q3_v = Tensor::from_vec(q3_v_buf, (blocks, heads, size, q3_vw), &dev)?;
    let pair_t = (q3_k, q3_v);
    let pair =
        Pair::paged_with_scales(&pair_t, (None, None), Some(DType::BF16), &table, None, size)?;
    let prior = pair.values(&pair.at(&[0u32, 1u32, 2u32])?)?.squeeze(0)?;
    let raw_2d = Tensor::zeros((1, dim), DType::BF16, &dev)?;
    let keys = Tensor::cat(&[&prior, &raw_2d], 0)?;
    assert_eq!(keys.dims(), &[4, dim]);
    Ok(())
}
/// dense (`<= width`, crossing group closes) and sparse (`> width`, reading back both FP8
/// `index` compressed keys and FP8 `main` K/V rows) decode steps.
#[cfg(feature = "cuda")]
#[test]
fn cuda_fp8_qsa_paged_short_and_long_context_parity() -> Result<()> {
    use crate::models::quantized_qwen3_5_moe::PropsGGUF;
    use crate::paged_attention::PagedAttention;

    let Some(dev) = crate::models::zen_dsl::test_device::cuda(
        0,
        "cuda_fp8_qsa_paged_short_and_long_context_parity",
    )?
    else {
        return Ok(());
    };
    let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
    let (heads, kv_heads, hd) = (4usize, 2usize, 64usize);
    let qsa_cfg = Config {
        heads: 2,
        dim: 64,
        ratio: 4,
        blocks: 2,
    };
    // width = 2 * 4 + 3 = 11; 20 tokens tests prefill + dense decode + group closes + sparse.
    let total_len = 20usize;
    let prefill_len = 7usize;
    let block_size = 32usize;
    let num_blocks = 2usize;
    let hidden = 64usize;
    let rot = 16usize;

    let mut rng = StdRng::seed_from_u64(0x7173_61c0);
    let mut tensors = Vec::new();
    for (name, shape, shift) in [
        ("attn_q", vec![2 * heads * hd, hidden], 0.0f32),
        ("attn_k", vec![kv_heads * hd, hidden], 0.0),
        ("attn_v", vec![kv_heads * hd, hidden], 0.0),
        ("attn_output", vec![hidden, heads * hd], 0.0),
        ("attn_q_norm", vec![hd], 1.0),
        ("attn_k_norm", vec![hd], 1.0),
        (
            "indexer.q_proj",
            vec![qsa_cfg.heads * qsa_cfg.dim, hidden],
            0.0,
        ),
        ("indexer.k_proj", vec![qsa_cfg.dim, hidden], 0.0),
        ("indexer.q_norm", vec![qsa_cfg.dim], 1.0),
        ("indexer.k_norm", vec![qsa_cfg.dim], 1.0),
    ] {
        let n: usize = shape.iter().product();
        let scale = if shape.len() == 1 { 0.15 } else { 0.25 };
        let data: Vec<f32> = (0..n)
            .map(|_| shift + rng.random_range(-scale..scale))
            .collect();
        let t = QTensor::quantize(
            &Tensor::from_vec(data, shape, &Device::Cpu)?,
            GgmlDType::F32,
        )?;
        tensors.push((format!("blk.3.{name}.weight"), t));
    }
    let path = dir.path().join("qsa_fp8.gguf");
    let mut file = std::fs::File::create(&path).map_err(hanzo_ml::Error::msg)?;
    let arch_val = gguf_file::Value::String("zen6".into());
    gguf_file::write(
        &mut file,
        &[("general.architecture", &arch_val)],
        &tensors
            .iter()
            .map(|(n, t)| (n.as_str(), t))
            .collect::<Vec<_>>(),
    )?;

    let load_pair = || -> Result<(GatedFullAttention, Indexer, Qwen3VLRotaryEmbedding)> {
        let mut files = [std::fs::File::open(&path).map_err(hanzo_ml::Error::msg)?];
        let mut readers: Vec<&mut std::fs::File> = files.iter_mut().collect();
        let mut ct = Content::from_readers(&mut readers)?;
        let props = PropsGGUF {
            head_count: heads,
            head_count_kv: kv_heads,
            block_count: 4,
            embedding_length: hidden,
            rms_norm_eps: EPS,
            max_seq_len: 64,
            rope_freq_base: THETA,
            head_dim: hd,
            rot_dim: rot,
            mrope_section: vec![4, 2, 2],
            full_attention_interval: 4,
            conv_kernel: 4,
            head_k_dim: 4,
            head_v_dim: 4,
            num_k_heads: 1,
            num_v_heads: 1,
            num_experts: None,
            num_experts_per_tok: 0,
            moe_intermediate_size: 0,
            is_moe: false,
            nextn_predict_layers: 0,
            shared_global_kv: None,
        };
        let rotary = Qwen3VLRotaryEmbedding::new(THETA, rot, &dev, vec![4, 2, 2])?;
        let pa = PagedAttention::new(hd, &dev, None)?;
        let attn = GatedFullAttention::load(
            &mut ct,
            "blk.3",
            &props,
            Arc::new(rotary.clone()),
            Some(pa),
            &dev,
            DType::BF16,
        )?
        .qsa();
        let indexer = Indexer::from_gguf(&mut ct, "blk.3", qsa_cfg, EPS, &dev)?;
        Ok((attn, indexer, rotary))
    };

    let u_data: Vec<f32> = (0..total_len * hidden)
        .map(|_| rng.random_range(-0.6f32..0.6))
        .collect();
    let u_all = Tensor::from_vec(u_data, (1, total_len, hidden), &dev)?.to_dtype(DType::BF16)?;

    let run_paged = |cache_dtype: DType| -> Result<Vec<Vec<f32>>> {
        let (attn, indexer, rotary) = load_pair()?;
        let x = 16 / cache_dtype.size_in_bytes();
        let main_cache = (
            Tensor::zeros(
                (num_blocks, kv_heads, hd / x, block_size, x),
                cache_dtype,
                &dev,
            )?,
            Tensor::zeros((num_blocks, kv_heads, hd, block_size), cache_dtype, &dev)?,
        );
        let index_cache = (
            Tensor::zeros(
                (num_blocks, 1, qsa_cfg.dim / x, block_size, x),
                cache_dtype,
                &dev,
            )?,
            Tensor::zeros((num_blocks, 1, qsa_cfg.dim, block_size), cache_dtype, &dev)?,
        );
        let mut kv_dummy = KvCache::new_normal(2, 1, 1);
        let mut idx_dummy = KvCache::new_normal(2, 1, 1);
        let loc = dev.location();
        let mut outs = Vec::new();

        let mut steps: Vec<(usize, usize)> = vec![(0, prefill_len)];
        for pos in prefill_len..total_len {
            steps.push((pos, 1));
        }
        for (offset, seq) in steps {
            let u_step = u_all.narrow(1, offset, seq)?;
            let slots: Vec<i64> = (offset..offset + seq).map(|p| p as i64).collect();
            let mut meta = PagedAttentionInputMetadata::dummy(&dev)?;
            meta.block_size = Some(block_size);
            meta.is_first_prompt_chunk = offset == 0;
            meta.slot_mappings =
                std::collections::HashMap::from([(loc, Tensor::from_vec(slots, (1, seq), &dev)?)]);
            let block_tbl = Tensor::from_vec(vec![0u32, 1u32], (1, num_blocks), &dev)?;
            meta.block_tables = Some(std::collections::HashMap::from([(loc, block_tbl)]));
            meta.block_tables_row0_cpu = Some(std::sync::Arc::new(vec![0usize, 1usize]));
            let ctx_len = (offset + seq) as u32;
            meta.context_lens = Some(std::collections::HashMap::from([(
                loc,
                Tensor::from_vec(vec![ctx_len], 1, &dev)?,
            )]));
            meta.max_context_len = Some(offset + seq);
            meta.paged_context_lens_cpu = Some(vec![offset + seq]);

            let mask = if seq > 1 {
                let mut m = vec![0.0f32; seq * seq];
                for r in 0..seq {
                    for c in (r + 1)..seq {
                        m[r * seq + c] = f32::NEG_INFINITY;
                    }
                }
                AttentionMask::Custom(
                    Tensor::from_vec(m, (1, 1, seq, seq), &dev)?.to_dtype(DType::BF16)?,
                )
            } else {
                AttentionMask::None
            };
            let pos_vec: Vec<u32> = (offset..offset + seq).map(|p| p as u32).collect();
            let planes = Tensor::from_vec(pos_vec.repeat(3), (3, 1, seq), &dev)?;
            let cos_sin = rotary.compute_cos_sin(&planes, DType::BF16)?;
            let batch = Batch::new(qsa_cfg, &[offset], seq, Some(&meta), &dev)?;
            let out = forward(
                &attn,
                &indexer,
                &u_step,
                &mask,
                &cos_sin,
                &batch,
                Store {
                    kv: &mut kv_dummy,
                    index: &mut idx_dummy,
                    paged: Some((&main_cache, &index_cache, &meta)),
                    keep: None,
                },
            )?;
            outs.push(out.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?);
        }
        Ok(outs)
    };

    let bf16_outs = run_paged(DType::BF16)?;
    let fp8_outs = run_paged(DType::F8E4M3)?;
    assert_eq!(bf16_outs.len(), fp8_outs.len());

    for (step_idx, (a, b)) in bf16_outs.iter().zip(&fp8_outs).enumerate() {
        let dot: f64 = a
            .iter()
            .zip(b)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum();
        let na: f64 = a.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
        let cos = dot / (na * nb + 1e-12);
        let max_diff = a
            .iter()
            .zip(b)
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            cos > 0.995 && max_diff < 0.15,
            "FP8 vs BF16 QSA parity failed at step {step_idx}: cos={cos:.6}, max_diff={max_diff:.6}"
        );
    }
    Ok(())
}
