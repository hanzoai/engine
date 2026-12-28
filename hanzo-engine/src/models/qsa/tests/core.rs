use super::*;

/// The production header's values give 512 groups and a width of 2051; a GDN layer, whose
/// ratio is 0, and the MTP layer, past the table, have no indexer.
#[test]
fn config_reads_gguf_keys() -> Result<()> {
    use gguf_file::Value;
    let ratios = (0..48)
        .map(|l| Value::I32(if l % 4 == 3 { 4 } else { 0 }))
        .collect();
    let metadata: HashMap<String, Value> = [
        ("indexer.head_count", Value::U32(4)),
        ("indexer.key_length", Value::U32(128)),
        ("indexer.top_k", Value::U32(2048)),
        ("compress_ratios", Value::Array(ratios)),
    ]
    .into_iter()
    .map(|(k, v)| (format!("zen6.attention.{k}"), v))
    .collect();
    let md = ContentMetadata {
        path_prefix: "zen6",
        metadata: &metadata,
    };
    let cfg = Config::from_gguf(&md, 47)?;
    assert_eq!(
        cfg,
        Some(Config {
            heads: 4,
            dim: 128,
            ratio: 4,
            blocks: 512
        })
    );
    assert_eq!(cfg.map(|c| c.width()), Some(2051));
    assert_eq!(Config::from_gguf(&md, 46)?, None);
    assert_eq!(Config::from_gguf(&md, 48)?, None);
    Ok(())
}

/// `project` and `compress`, loaded from a GGUF, match the f64 references. The raw keys sit
/// on a 1/4096 grid, so the f32 mean is exact and only the bf16 rounding separates it from the
/// f64 mean; skipping that rounding misses the reference by far more than the tolerance.
#[test]
fn indexer_matches_reference() -> Result<()> {
    let dev = Device::Cpu;
    let mut rng = StdRng::seed_from_u64(0x7173_6101);
    let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
    let path = dir.path().join("qsa.gguf");
    let tiny = Config {
        heads: 2,
        dim: 16,
        ratio: 4,
        blocks: 2,
    };
    let w = fixture(&path, &tiny, &mut rng)?;
    let (cfg, indexer) = load(&path)?;
    assert_eq!((cfg, cfg.width()), (tiny, 11));
    let rotary = Qwen3VLRotaryEmbedding::new(THETA, ROT, &dev, vec![2, 1, 1])?;

    // A chunk at positions 5..16.
    let pos: Vec<usize> = (5..16).collect();
    let u = grid(&mut rng, pos.len() * HIDDEN, 16);
    let (q, k) = indexer.project(
        &Tensor::from_vec(u.clone(), (1, pos.len(), HIDDEN), &dev)?,
        &rotary.compute_cos_sin(&planes(&pos, &dev)?, DType::F32)?,
    )?;
    let (mut want_q, mut want_k) = (Vec::new(), Vec::new());
    for (x, &p) in u.chunks(HIDDEN).zip(&pos) {
        let (q, k) = reference::project(
            &wide(x),
            &wide(&w.q),
            &wide(&w.k),
            &wide(&w.q_norm),
            f64::from(EPS),
            p,
            ROT,
            f64::from(THETA),
        );
        want_q.extend(q);
        want_k.extend(k);
    }
    assert_eq!(q.dims(), &[1, pos.len(), cfg.heads, cfg.dim]);
    close(&q, &want_q, "queries")?;
    close(&k, &want_k, "raw keys")?;

    // Groups 3, 4 and 5, roped at their first positions 12, 16 and 20.
    let groups = [3usize, 4, 5];
    let raw = grid(&mut rng, groups.len() * cfg.ratio * cfg.dim, 4096);
    let first: Vec<usize> = groups.iter().map(|j| j * cfg.ratio).collect();
    let kc = indexer.compress(
        &Tensor::from_vec(raw.clone(), (groups.len() * cfg.ratio, cfg.dim), &dev)?,
        &rotary.compute_cos_sin(&planes(&first, &dev)?, DType::F32)?,
    )?;
    let (mut want, mut plain) = (Vec::new(), Vec::new());
    for (keys, &p) in raw.chunks(cfg.ratio * cfg.dim).zip(&first) {
        let keys: Vec<Vec<f64>> = keys.chunks(cfg.dim).map(wide).collect();
        let mean: Vec<f64> = (0..cfg.dim)
            .map(|d| keys.iter().map(|k| k[d]).sum::<f64>() / cfg.ratio as f64)
            .collect();
        for (pooled, out) in [(reference::pool(&keys), &mut want), (mean, &mut plain)] {
            let mut y = reference::norm(&pooled, &wide(&w.k_norm), f64::from(EPS));
            reference::rope(&mut y, p, ROT, f64::from(THETA));
            out.extend(y);
        }
    }
    assert_eq!(kc.dims(), &[groups.len(), cfg.dim]);
    close(&kc, &want, "compressed keys")?;
    let got = kc.flatten_all()?.to_vec1::<f32>()?;
    let miss = got
        .iter()
        .zip(&plain)
        .fold(0f64, |m, (a, b)| m.max((f64::from(*a) - b).abs()));
    assert!(miss > 1e-4, "the bf16 rounding left no trace ({miss})");
    Ok(())
}

/// With bf16 activations each norm keeps x, its rms and the f32 weight `1 + w` in f32 and
/// rounds once, before RoPE (the query and the compressed key alike). RoPE at position 0 is
/// the identity, so each output is that one rounding of the f64 norm of the bf16 values the
/// indexer normed. Rounding `1 + w` to bf16 first moves many outputs an ulp. The bound is half
/// a bf16 ulp, not 1e-5, because the bf16 rounding is what is under test.
#[test]
fn norms_round_once() -> Result<()> {
    let dev = Device::Cpu;
    let mut rng = StdRng::seed_from_u64(0x7173_6105);
    let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
    let path = dir.path().join("qsa.gguf");
    let tiny = Config {
        heads: 2,
        dim: 16,
        ratio: 4,
        blocks: 2,
    };
    let w = fixture(&path, &tiny, &mut rng)?;
    let (cfg, indexer) = load(&path)?;
    let rotary = Qwen3VLRotaryEmbedding::new(THETA, ROT, &dev, vec![2, 1, 1])?;
    let origin = |n: usize| rotary.compute_cos_sin(&planes(&vec![0; n], &dev)?, DType::BF16);

    let s = 11;
    let u = Tensor::from_vec(grid(&mut rng, s * HIDDEN, 16), (1, s, HIDDEN), &dev)?
        .to_dtype(DType::BF16)?;
    let (q, _) = indexer.project(&u, &origin(s)?)?;
    let want: Vec<f64> = f64s(&indexer.q.forward(&u)?)?
        .chunks(cfg.dim)
        .flat_map(|h| reference::norm(h, &wide(&w.q_norm), f64::from(EPS)))
        .collect();
    rounded_once(&q, &want, "queries")?;

    let groups = 3;
    let raw = Tensor::from_vec(
        grid(&mut rng, groups * cfg.ratio * cfg.dim, 4096),
        (groups * cfg.ratio, cfg.dim),
        &dev,
    )?
    .to_dtype(DType::BF16)?;
    let kc = indexer.compress(&raw, &origin(groups)?)?;
    let want: Vec<f64> = f64s(&raw)?
        .chunks(cfg.ratio * cfg.dim)
        .flat_map(|keys| {
            let keys: Vec<Vec<f64>> = keys.chunks(cfg.dim).map(<[f64]>::to_vec).collect();
            reference::norm(&reference::pool(&keys), &wide(&w.k_norm), f64::from(EPS))
        })
        .collect();
    rounded_once(&kc, &want, "compressed keys")
}

/// Value descending, ties to the lower index, -0 tying +0, emitted ascending. Ordering -0
/// below +0, as a bare `total_cmp` does, would pick index 2 over index 1 at `k = 4`.
#[test]
fn top_follows_det_rule() {
    let s = [0.5, -0.0, 0.0, 0.5, -0.0, 1.0, 0.0];
    assert_eq!(top(&s, 2), vec![0, 5]);
    assert_eq!(top(&s, 4), vec![0, 1, 3, 5]);
    assert_eq!(top(&s, 5), vec![0, 1, 2, 3, 5]);
    assert_eq!(top(&s, 7), (0..7).collect::<Vec<_>>());
    assert_eq!(top(&s, 9), (0..7).collect::<Vec<_>>());
}

/// Every query of a 61-token sequence against the brute-force reference. Zero keys score
/// exactly 0 against every query and copied keys tie exactly with their source, so many rows
/// cut the ranking inside a run of equal scores, zeros and non-zeros both. The queries arrive
/// in two scrambled orders so the scored rows are not contiguous.
#[test]
fn select_matches_brute_force() -> Result<()> {
    let dev = Device::Cpu;
    let cfg = Config {
        heads: 2,
        dim: 16,
        ratio: 4,
        blocks: 3,
    };
    let (len, groups, d) = (61, 15, cfg.dim);
    let mut rng = StdRng::seed_from_u64(0x7173_6102);
    let q = grid(&mut rng, len * cfg.heads * d, 4);
    let mut kc = grid(&mut rng, groups * d, 4);
    for j in [1, 4, 6, 10, 13] {
        kc[j * d..(j + 1) * d].fill(0.0);
    }
    for (to, from) in [(9, 2), (12, 5), (14, 7)] {
        kc.copy_within(from * d..(from + 1) * d, to * d);
    }
    let keys: Vec<Vec<f64>> = kc.chunks(d).map(wide).collect();
    let kc = Tensor::from_vec(kc, (groups, d), &dev)?;
    for order in [
        (0..len).collect::<Vec<usize>>(),
        (0..len).map(|i| (i * 17) % len).collect(),
    ] {
        let rows: Vec<f32> = order
            .iter()
            .flat_map(|&p| q[p * cfg.heads * d..(p + 1) * cfg.heads * d].to_vec())
            .collect();
        let sel = select(
            &Tensor::from_vec(rows, (len, cfg.heads, d), &dev)?,
            &kc,
            &order,
            &cfg,
        )?;
        let (mut ties, mut zeros) = (0, 0);
        for (row, &p) in sel.iter().zip(&order) {
            let x = wide(&q[p * cfg.heads * d..(p + 1) * cfg.heads * d]);
            assert_eq!(
                *row,
                reference::select(&x, &keys, p, cfg.ratio, cfg.blocks),
                "query at {p}"
            );
            let mut s = reference::scores(&x, &keys, p, cfg.ratio);
            s.sort_by(|a, b| b.total_cmp(a));
            if s.len() > cfg.blocks && s[cfg.blocks - 1] == s[cfg.blocks] {
                ties += 1;
                zeros += usize::from(s[cfg.blocks] == 0.0);
            }
        }
        assert!(
            zeros > 0 && ties > zeros,
            "cuts inside ties: {ties}, at zero: {zeros}"
        );
    }
    Ok(())
}

/// Up to `width` tokens every query attends every position up to its own; one token more and
/// the last query drops a group.
#[test]
fn select_is_dense_within_budget() -> Result<()> {
    let dev = Device::Cpu;
    let cfg = Config {
        heads: 2,
        dim: 16,
        ratio: 4,
        blocks: 3,
    };
    let width = cfg.width();
    let mut rng = StdRng::seed_from_u64(0x7173_6103);
    for len in 1..=width + 1 {
        let groups = len / cfg.ratio;
        let pos: Vec<usize> = (0..len).collect();
        let sel = select(
            &Tensor::from_vec(
                grid(&mut rng, len * cfg.heads * cfg.dim, 64),
                (len, cfg.heads, cfg.dim),
                &dev,
            )?,
            &Tensor::from_vec(
                grid(&mut rng, groups * cfg.dim, 64),
                (groups, cfg.dim),
                &dev,
            )?,
            &pos,
            &cfg,
        )?;
        for (p, row) in sel.iter().enumerate() {
            if p < width {
                assert_eq!(*row, (0..=p as u32).collect::<Vec<_>>(), "len {len}, p {p}");
            } else {
                assert_eq!(row.len(), cfg.blocks * cfg.ratio, "len {len}, query at {p}");
            }
        }
    }
    Ok(())
}

/// Rows read through a block table from both paged layouts, and from an eager cache, are the
/// rows written; unwritten slots, which hold NaN, are never read.
#[test]
fn rows_read_back_through_every_layout() -> Result<()> {
    let dev = Device::Cpu;
    let (heads, dim, size, x, len) = (2usize, 8usize, 4usize, 4usize, 13usize);
    let table = [5u32, 1, 3, 0];
    let mut rng = StdRng::seed_from_u64(0x7173_6106);
    let k = grid(&mut rng, len * heads * dim, 64);
    let v = grid(&mut rng, len * heads * dim, 64);
    let tokens = [12u32, 0, 7, 3, 4, 11];
    let want = |x: &[f32]| -> Vec<f64> {
        (0..heads)
            .flat_map(|h| {
                tokens.iter().flat_map(move |&t| {
                    x[(t as usize * heads + h) * dim..(t as usize * heads + h + 1) * dim].to_vec()
                })
            })
            .map(f64::from)
            .collect()
    };

    let (standard, hnd) = paged(&k, &v, &table, (6, heads, dim, size, x))?;
    let pair = Pair::paged(&standard, &table, size)?;
    let at = pair.at(&tokens)?;
    close(&pair.keys(&at)?, &want(&k), "standard keys")?;
    close(&pair.values(&at)?, &want(&v), "standard values")?;

    let pair = Pair::Paged {
        k: &hnd.0,
        v: &hnd.1,
        k_scale: None,
        v_scale: None,
        target_dtype: None,
        layout: (Layout::Hnd, Layout::Hnd),
        table: &table,
        table_gpu: None,
        size,
    };
    let at = pair.at(&tokens)?;
    close(&pair.keys(&at)?, &want(&k), "flashinfer keys")?;
    close(&pair.values(&at)?, &want(&v), "flashinfer values")?;

    // An eager cache `[1, heads, capacity, dim]` with room past the sequence.
    let eager = |x: &[f32]| -> Result<Tensor> {
        Tensor::from_vec(x.to_vec(), (1, len, heads, dim), &dev)?
            .transpose(1, 2)?
            .pad_with_zeros(2, 0, 3)?
            .contiguous()
    };
    let pair = Pair::Eager(eager(&k)?, eager(&v)?);
    let at = pair.at(&tokens)?;
    close(&pair.keys(&at)?, &want(&k), "eager keys")?;
    close(&pair.values(&at)?, &want(&v), "eager values")
}

/// [`attend`] over selections read from a paged cache equals the f64 reference restricted to
/// each query's tokens, whether the queries group or not, and differs from plain causal
/// attention. Selections of neighbouring queries overlap by construction, so some groups hold
/// several queries.
#[test]
fn attend_equals_reference_over_selections() -> Result<()> {
    let dev = Device::Cpu;
    let (heads, kv_heads, hd, len, size) = (4usize, 2usize, 8usize, 40usize, 8usize);
    let table = [6u32, 2, 9, 0, 4];
    let mut rng = StdRng::seed_from_u64(0x7173_6104);
    let mut uniform =
        |n: usize| -> Vec<f32> { (0..n).map(|_| rng.random_range(-1.0f32..1.0)).collect() };
    let pos: Vec<usize> = (24..40).collect();
    let (q, k, v) = (
        uniform(pos.len() * heads * hd),
        uniform(len * kv_heads * hd),
        uniform(len * kv_heads * hd),
    );
    // Each query keeps groups 0 and 2 and one that walks with it, all behind it, then its
    // tail.
    let sel: Vec<Vec<u32>> = pos
        .iter()
        .map(|&p| {
            [0, 2, p / 4 - 3]
                .into_iter()
                .flat_map(|j| j * 4..j * 4 + 4)
                .chain((p + 1) / 4 * 4..=p)
                .map(|t| t as u32)
                .collect()
        })
        .collect();
    let (cache, _) = paged(&k, &v, &table, (10, kv_heads, hd, size, 4))?;
    let pair = Pair::paged(&cache, &table, size)?;
    let scale = 1.0 / (hd as f64).sqrt();
    // `[heads, n, hd]` from rows `[n, heads, hd]`.
    let qt = Tensor::from_vec(q.clone(), (pos.len(), heads, hd), &dev)?
        .transpose(0, 1)?
        .contiguous()?;
    let got = sparse(&qt, &sel, &pair, kv_heads)?;
    let want: Vec<f64> = q
        .chunks(heads * hd)
        .zip(&sel)
        .flat_map(|(x, s)| {
            reference::attend(&wide(x), &wide(&k), &wide(&v), s, kv_heads, hd, scale)
        })
        .collect();
    within(&got.transpose(0, 1)?, &want, 1e-5, "sparse attention")?;

    let causal: Vec<Vec<u32>> = pos.iter().map(|&p| (0..=p as u32).collect()).collect();
    let dense = sparse(&qt, &causal, &pair, kv_heads)?;
    let gap = (dense - &got)?.abs()?.max_all()?.to_scalar::<f32>()?;
    assert!(gap > 1e-2, "the selection changed nothing ({gap})");
    Ok(())
}

/// Up to the width the layer is its dense attention, bit for bit, however the tokens arrive:
/// the indexer's projections and index writes leave the attention alone.
#[test]
fn layer_within_width_is_dense_exactly() -> Result<()> {
    let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
    let layer = layer(dir.path())?;
    let width = LAYER_QSA.width();
    let mut rng = StdRng::seed_from_u64(0x7173_6108);
    let u = Tensor::from_vec(
        grid(&mut rng, width * HIDDEN, 64),
        (1, width, HIDDEN),
        &Device::Cpu,
    )?;
    for chunks in [vec![width], vec![5, 1, 5], vec![3, 4, 1, 1, 2]] {
        let got = run(&layer, &u, &chunks, true)?;
        let want = run(&layer, &u, &chunks, false)?;
        let gap = (got - want)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert_eq!(gap, 0.0, "chunks {chunks:?}");
    }
    Ok(())
}

/// Past the width, the layer equals attention restricted to each query's brute-force
/// selection over the compressed keys of every group closed so far, however the tokens
/// arrive: in one pass, or in chunks that split groups and cross the width, with single
/// tokens between. The selection is the f64 reference's over the same projections, so the
/// index's bookkeeping -- the open group's raw keys carried across chunks, each group closed
/// once at its last token and roped at its first -- is what is under test, with the scores,
/// the ranking and the attention.
#[test]
fn layer_equals_restricted_attention() -> Result<()> {
    let dev = Device::Cpu;
    let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
    let layer = layer(dir.path())?;
    let (attn, indexer, rotary) = &layer;
    let (heads, kv_heads, hd) = LAYER;
    let cfg = LAYER_QSA;
    let len = 37;
    let mut rng = StdRng::seed_from_u64(0x7173_6109);
    let u = Tensor::from_vec(grid(&mut rng, len * HIDDEN, 64), (1, len, HIDDEN), &dev)?;

    // The reference, from whole-sequence projections.
    let pos: Vec<usize> = (0..len).collect();
    let cos_sin = rotary.compute_cos_sin(&planes(&pos, &dev)?, DType::F32)?;
    let (q, k, v, gate) = attn.project(&u, &cos_sin)?;
    let (iq, raw) = indexer.project(&u, &cos_sin)?;
    let groups = len / cfg.ratio;
    let first: Vec<usize> = (0..groups).map(|j| j * cfg.ratio).collect();
    let kc = indexer.compress(
        &raw.get(0)?.narrow(0, 0, groups * cfg.ratio)?,
        &rotary.compute_cos_sin(&planes(&first, &dev)?, DType::F32)?,
    )?;
    let keys: Vec<Vec<f64>> = f64s(&kc)?.chunks(cfg.dim).map(<[f64]>::to_vec).collect();
    let iq = f64s(&iq)?;
    let rows = |t: &Tensor| f64s(&t.get(0)?.transpose(0, 1)?.contiguous()?);
    let (qr, kr, vr) = (rows(&q)?, rows(&k)?, rows(&v)?);
    let scale = 1.0 / (hd as f64).sqrt();
    let mut dropped = 0;
    let y: Vec<f32> = (0..len)
        .flat_map(|p| {
            let x = &iq[p * cfg.heads * cfg.dim..(p + 1) * cfg.heads * cfg.dim];
            let sel = reference::select(x, &keys, p, cfg.ratio, cfg.blocks);
            dropped += usize::from(sel.len() <= p);
            let qp = &qr[p * heads * hd..(p + 1) * heads * hd];
            reference::attend(qp, &kr, &vr, &sel, kv_heads, hd, scale)
        })
        .map(|x| x as f32)
        .collect();
    assert!(dropped > len / 2, "only {dropped} queries dropped a group");
    let want = attn.output(
        &Tensor::from_vec(y, (1, len, heads * hd), &dev)?,
        &gate,
        DType::F32,
    )?;
    let want = f64s(&want)?;

    for chunks in [vec![len], vec![13, 1, 1, 9, 6, 7], vec![2, 10, 1, 24]] {
        let got = run(&layer, &u, &chunks, true)?;
        within(&got, &want, 1e-5, &format!("chunks {chunks:?}"))?;
    }
    Ok(())
}

#[test]
fn vulkan_u32_slot_mapping_with_pad_sentinel_decodes_lengths() -> Result<()> {
    let dev = Device::Cpu;
    let loc = dev.location();
    let mut meta = PagedAttentionInputMetadata::dummy(&dev)?;
    meta.block_size = Some(32);
    // Vulkan coerces I64 slot_mappings to U32 where _PAD_SLOT_ID (-1) is u32::MAX.
    meta.slot_mappings = std::collections::HashMap::from([(
        loc,
        Tensor::from_vec(
            vec![0u32, 1u32, u32::MAX, 4u32, u32::MAX, u32::MAX],
            (2, 3),
            &dev,
        )?,
    )]);
    meta.block_tables = Some(std::collections::HashMap::from([(
        loc,
        Tensor::from_vec(vec![0u32, 1u32], (2, 1), &dev)?,
    )]));
    let batch = Batch::new(LAYER_QSA, &[0, 0], 3, Some(&meta), &dev)?;
    assert_eq!(batch.spans, vec![(0, 2), (0, 1)]);
    Ok(())
}

#[test]
fn batch_reconstructs_block_tables_from_flashinfer_csr_and_row0_cpu() -> Result<()> {
    let dev = Device::Cpu;
    let loc = dev.location();

    // 1. Multi-sequence FlashInfer decode (`block_tables = None`, CSR indptr/indices present,
    //    repeated 2x per sequence to simulate 2-token speculative verification).
    let mut meta_csr = PagedAttentionInputMetadata::dummy(&dev)?;
    meta_csr.block_size = Some(32);
    meta_csr.slot_mappings = std::collections::HashMap::from([(
        loc,
        Tensor::from_vec(vec![32i64, 33, 64, 65], (2, 2), &dev)?,
    )]);
    meta_csr.paged_kv_indptr = Some(std::collections::HashMap::from([(
        loc,
        Tensor::from_vec(vec![0i32, 2, 4, 5, 6], 5, &dev)?,
    )]));
    meta_csr.paged_kv_indices = Some(std::collections::HashMap::from([(
        loc,
        Tensor::from_vec(vec![7i32, 9, 7, 9, 12, 12, 0, 0], 8, &dev)?,
    )]));

    let batch_csr = Batch::new(LAYER_QSA, &[40, 20], 2, Some(&meta_csr), &dev)?;
    assert_eq!(
        batch_csr.tables,
        Some((vec![vec![7u32, 9u32], vec![12u32]], 32))
    );

    // 2. Single-sequence decode with cached CPU row0 block table (zero D2H copy path).
    let mut meta_row0 = PagedAttentionInputMetadata::dummy(&dev)?;
    meta_row0.block_size = Some(32);
    meta_row0.slot_mappings =
        std::collections::HashMap::from([(loc, Tensor::from_vec(vec![41i64], (1, 1), &dev)?)]);
    meta_row0.block_tables_row0_cpu = Some(std::sync::Arc::new(vec![3usize, 11usize]));

    let batch_row0 = Batch::new(LAYER_QSA, &[41], 1, Some(&meta_row0), &dev)?;
    assert_eq!(batch_row0.tables, Some((vec![vec![3u32, 11u32]], 32)));

    // 3. Multi-sequence decode (`B=4`) with plumbed CPU `slot_real_lens_cpu` and
    //    `block_tables_cpu`: must reconstruct `spans` and `tables` without reading
    //    `slot_mappings` or `block_tables` tensors (dummy 1-element `slot_mappings` would
    //    fail if touched).
    let mut meta_multi = PagedAttentionInputMetadata::dummy(&dev)?;
    meta_multi.block_size = Some(16);
    meta_multi.slot_real_lens_cpu = Some(vec![1, 1, 1, 1]);
    meta_multi.full_block_tables_cpu = Some(std::sync::Arc::new(vec![
        vec![0u32, 4],
        vec![1u32, 5, 9],
        vec![2u32],
        vec![3u32, 6],
    ]));
    let batch_multi = Batch::new(LAYER_QSA, &[17, 35, 7, 19], 1, Some(&meta_multi), &dev)?;
    assert_eq!(batch_multi.spans, vec![(17, 1), (35, 1), (7, 1), (19, 1)]);
    assert_eq!(
        batch_multi.tables,
        Some((vec![vec![0, 4], vec![1, 5, 9], vec![2], vec![3, 6]], 16))
    );
    Ok(())
}

#[test]
fn decode_graph_batched_dense_controls_handles_mixed_closing_phases() -> Result<()> {
    let cfg = Config::new(4, 64, 4, 2048)?;
    let offsets = [1usize, 3, 4, 7, 10, 11, 15, 2047];
    let (prior, gpos, mask) = decode_graph_batched_dense_controls(cfg, &offsets);
    assert_eq!(mask, vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0]);
    assert_eq!(gpos, vec![0, 0, 0, 4, 0, 8, 12, 2044]);
    assert_eq!(
        prior,
        vec![
            0, 0, 0, // pos=1 (open)
            0, 1, 2, // pos=3 (closes [0..=3])
            0, 0, 0, // pos=4 (open)
            4, 5, 6, // pos=7 (closes [4..=7])
            0, 0, 0, // pos=10 (open)
            8, 9, 10, // pos=11 (closes [8..=11])
            12, 13, 14, // pos=15 (closes [12..=15])
            2044, 2045, 2046, // pos=2047 (closes [2044..=2047])
        ]
    );
    let dense_mode = DecodeGraphMode::for_batched_step(cfg, &offsets, 128, 16);
    assert_eq!(dense_mode, DecodeGraphMode::DenseBatched);
    assert!(dense_mode.closes_group());
    assert_eq!(dense_mode.sparse_out_width(cfg), None);
    assert_eq!(dense_mode.cap_groups(), None);

    let mixed_offsets = [127usize, 2047, 8191, 16383];
    let sparse_mode = DecodeGraphMode::for_batched_step(cfg, &mixed_offsets, 1024, 16);
    assert_eq!(
        sparse_mode,
        DecodeGraphMode::SparseBatched { cap_groups: 4096 }
    );
    assert!(sparse_mode.closes_group());
    assert_eq!(sparse_mode.sparse_out_width(cfg), Some(4096));
    assert_eq!(sparse_mode.cap_groups(), Some(4096));
    assert_eq!(
        decode_graph_batched_sparse_step_words(cfg, &mixed_offsets),
        vec![
            32, 0, 0, // seq 0: visible_g=32 (dense)
            512, 0, 0, // seq 1: visible_g=512 (dense boundary)
            2048, 0, 0, // seq 2: visible_g=2048 (sparse)
            4096, 0, 0, // seq 3: visible_g=4096 (sparse)
            128, 2048, 8192, 16384, // ctx_lens
        ]
    );
    Ok(())
}
