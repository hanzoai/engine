//! Tests named `guard_*` hold behaviour that sharing must not change; they would also pass without
//! it. The rest fail without the feature.

use hanzo_ml::{DType, Device};
use rand::{rngs::StdRng, SeedableRng};

use super::*;
use crate::attention::AttentionMask;
use crate::kv_cache::NormalCache;
use crate::models::qsa::tests::{
    f64s, grid, layer, planes, within, Layer, HIDDEN, LAYER, LAYER_QSA,
};
use crate::models::quantized_zen6::tests::{
    built, gguf, hybrid_of, indexer_runs, looped_with, model, passes_logits, worst, EXPERTS,
    HIDDEN as WIDTH, STREAMS,
};
use crate::models::quantized_zen6::ModelWeights;
use crate::models::zen7_loop::{tests as loop_fixture, LoopConfig, Shape as LoopShape};
use crate::paged_attention::AttentionImplementation;
use crate::recurrence::Limits;

fn toks(n: u32) -> Vec<u32> {
    (0..n).map(|i| (i * 7 + i / 5) % 512).collect()
}

fn shared(window: usize, reuse: bool) -> impl FnOnce(&mut LoopConfig) {
    move |lc| {
        lc.kv_share = Some(KvShare { window });
        lc.index_reuse = reuse;
    }
}

const LIMITS: Limits = Limits { default: 1, max: 3 };

fn tiny(window: usize, reuse: bool) -> Result<(ModelWeights, tempfile::TempDir)> {
    looped_with(
        DType::F32,
        LIMITS,
        false,
        shared(window, reuse),
        AttentionImplementation::Eager,
    )
}

fn refusal<T>(r: Result<T>) -> String {
    r.err().expect("a refusal").to_string()
}

#[test]
fn config_fields_are_validated() -> Result<()> {
    let base =
        serde_json::to_value(loop_fixture::cfg(3, (2, 4), &[3])).map_err(hanzo_ml::Error::msg)?;
    // Absent fields stay absent.
    assert!(base.get("kv_share").is_none() && base.get("index_reuse").is_none());
    let lc: LoopConfig = serde_json::from_value(base.clone()).map_err(hanzo_ml::Error::msg)?;
    assert_eq!(lc.kv_share, None);
    assert!(!lc.index_reuse);
    assert_eq!(Share::new(lc.kv_share, lc.index_reuse)?, None);

    let with = |key: &str, value: serde_json::Value| {
        let mut v = base.clone();
        v[key] = value;
        serde_json::from_value::<LoopConfig>(v)
    };
    use serde_json::json;
    for (key, bad) in [
        ("kv_share", json!({})),
        ("kv_share", json!({"window": -1})),
        ("kv_share", json!({"window": "128"})),
        ("kv_share", json!({"window": 128, "stride": 2})),
        ("kv_share", json!(128)),
        ("index_reuse", json!("yes")),
        // A misspelled key would otherwise serve independent banks without a word.
        ("kv_shares", json!({"window": 128})),
        ("index_reused", json!(true)),
    ] {
        assert!(with(key, bad.clone()).is_err(), "{key}: {bad}");
    }
    assert_eq!(
        with("kv_share", json!({"window": 128}))
            .map_err(hanzo_ml::Error::msg)?
            .kv_share,
        Some(KvShare { window: 128 })
    );

    let load = |edit: fn(&mut LoopConfig)| {
        looped_with(
            DType::F32,
            LIMITS,
            false,
            edit,
            AttentionImplementation::Eager,
        )
    };
    let err = refusal(load(|lc| lc.kv_share = Some(KvShare { window: 0 })));
    assert!(err.contains("at least 1"), "{err}");
    let err = refusal(load(|lc| lc.index_reuse = true));
    assert!(err.contains("needs zen7_loop.kv_share"), "{err}");
    let err = refusal(load(|lc| {
        lc.kv_share = Some(KvShare { window: 4 });
        lc.loop_cd_omega = 0.1;
    }));
    assert!(err.contains("loop_cd_omega"), "{err}");
    Ok(())
}

#[test]
fn paged_and_sliding_serving_are_refused() -> Result<()> {
    // Paged attention only builds with a GPU backend, so the rule is read directly.
    let err = refusal(Share::check_serving(true));
    assert!(
        err.contains("not supported with paged attention yet"),
        "{err}"
    );
    let _sliding =
        QsaSlidingWindowConfig::scoped_test_override(Some(QsaSlidingWindowConfig::zen7()));
    let err = refusal(tiny(8, true));
    assert!(err.contains("sliding window"), "{err}");
    Ok(())
}

/// Logits of the looped tiny model without the sharing fields, as the commit before them
/// computed them: `(passes, chunks, FNV-1a over the f32 bits, first three logits)`.
#[test]
fn guard_absent_fields_are_bit_exact() -> Result<()> {
    type Case = (usize, &'static [usize], u64, [f32; 3]);
    const CASES: [Case; 9] = [
        (
            1,
            &[40],
            0x08b8e86d380a5bfb,
            [0.082935266, -0.21615246, -0.17056853],
        ),
        (
            1,
            &[13, 27],
            0x08b8e86d380a5bfb,
            [0.082935266, -0.21615246, -0.17056853],
        ),
        (
            1,
            &[30, 1, 1, 8],
            0x56495775f458a3ce,
            [0.08293526, -0.21615246, -0.17056854],
        ),
        (
            2,
            &[40],
            0x521ef6acd8f3061a,
            [0.1870575, -0.23988304, -0.121157035],
        ),
        (
            2,
            &[13, 27],
            0x521ef6acd8f3061a,
            [0.1870575, -0.23988304, -0.121157035],
        ),
        (
            2,
            &[30, 1, 1, 8],
            0x92ce2f74eaa05f5f,
            [0.18836176, -0.23994958, -0.12017217],
        ),
        (
            3,
            &[40],
            0x9caea42ed4e861da,
            [0.09315059, -0.14211164, -0.17173898],
        ),
        (
            3,
            &[13, 27],
            0x9caea42ed4e861da,
            [0.09315059, -0.14211164, -0.17173898],
        ),
        (
            3,
            &[30, 1, 1, 8],
            0xa78bce7e48ed61bf,
            [0.09402369, -0.1414213, -0.16900241],
        ),
    ];
    let t = toks(40);
    for (passes, chunks, hash, head) in CASES {
        let (m, _d) = looped_with(
            DType::F32,
            LIMITS,
            false,
            |_| {},
            AttentionImplementation::Eager,
        )?;
        let got = passes_logits(&m, &t, chunks, &[passes])?;
        let w = worst(&got[..3], &head);
        assert!(w <= 1e-4, "T={passes} {chunks:?}: {w:e}");
        // The bits depend on the CPU's kernels; they were recorded on this target.
        if cfg!(all(target_arch = "aarch64", target_os = "macos")) {
            let got = got.iter().fold(0xcbf29ce484222325u64, |h, v| {
                (h ^ u64::from(v.to_bits())).wrapping_mul(0x100000001b3)
            });
            assert_eq!(got, hash, "T={passes} {chunks:?}");
        }
    }
    Ok(())
}

/// One pass of a checkpoint that shares is the stock network, bit for bit.
#[test]
fn guard_one_pass_ignores_sharing() -> Result<()> {
    let t = toks(40);
    let plain = looped_with(
        DType::F32,
        LIMITS,
        false,
        |_| {},
        AttentionImplementation::Eager,
    )?
    .0;
    let want = passes_logits(&plain, &t, &[30, 10], &[1])?;
    let (m, _d) = tiny(8, true)?;
    assert_eq!(passes_logits(&m, &t, &[30, 10], &[1])?, want);
    Ok(())
}

/// With zero loop weights every pass has pass 0's inputs. Within the indexer's width and the
/// window, each key is then scored twice with one value, which leaves the softmax unchanged.
#[test]
fn guard_duplicated_keys_cancel() -> Result<()> {
    let t = toks(9);
    let run = |passes: usize| -> Result<Vec<f32>> {
        let (m, _d) = looped_with(
            DType::F32,
            LIMITS,
            true,
            shared(64, true),
            AttentionImplementation::Eager,
        )?;
        passes_logits(&m, &t, &[9], &[passes])
    };
    let stock = run(1)?;
    for passes in [2, 3] {
        let w = worst(&run(passes)?, &stock);
        assert!(w <= 1e-5, "T={passes}: {w:e}");
    }
    Ok(())
}

#[test]
fn guard_chunks_and_decode_match_one_pass() -> Result<()> {
    let t = toks(40);
    let plain = |chunks: &[usize], passes: usize| -> Result<Vec<f32>> {
        let (m, _d) = looped_with(
            DType::F32,
            LIMITS,
            false,
            |_| {},
            AttentionImplementation::Eager,
        )?;
        passes_logits(&m, &t, chunks, &[passes])
    };
    let cuts: [&[usize]; 3] = [&[13, 27], &[2, 10, 28], &[33, 1, 1, 1, 1, 1, 1, 1]];
    for passes in [2, 3] {
        for (i, chunks) in cuts.into_iter().enumerate() {
            // Single-token decode takes other kernels than a prompt does, with or without
            // sharing. Measured on this model, shared banks drift 0.72 to 0.90 of what
            // independent banks do, so a quarter over is allowed.
            let bound = if i < 2 {
                1e-5
            } else {
                1.25 * worst(&plain(chunks, passes)?, &plain(&[40], passes)?) + 1e-5
            };
            for (window, reuse) in [(1, true), (5, true), (5, false), (64, true)] {
                let (m, _d) = tiny(window, reuse)?;
                let whole = passes_logits(&m, &t, &[40], &[passes])?;
                assert!(whole.iter().all(|v| v.is_finite()));
                let (m, _d) = tiny(window, reuse)?;
                let w = worst(&passes_logits(&m, &t, chunks, &[passes])?, &whole);
                assert!(
                    w <= bound,
                    "window={window} reuse={reuse} T={passes} {chunks:?}: {w:e} > {bound:e}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn index_reuse_runs_no_indexer_on_later_passes() -> Result<()> {
    let t = toks(40);
    let runs = |reuse: bool, passes: usize| -> Result<Vec<usize>> {
        let (m, _d) = tiny(8, reuse)?;
        passes_logits(&m, &t, &[30, 1, 9], &[passes])?;
        Ok(indexer_runs(&m))
    };
    let stock = runs(true, 1)?;
    assert!(stock.iter().sum::<usize>() > 0);
    assert_eq!(runs(true, 2)?, stock);
    assert_eq!(runs(true, 3)?, stock);
    // Without reuse each later pass projects its queries, in the chunks that select.
    let without = runs(false, 3)?;
    assert_eq!(
        without.iter().sum::<usize>(),
        stock.iter().sum::<usize>() + 6
    );
    Ok(())
}

/// `(tokens held, bytes held, bytes allocated)` of cache entry `c`.
fn held(m: &ModelWeights, c: usize) -> Result<(usize, usize, usize)> {
    let cache = hybrid_of(m);
    let HybridLayerCache::Attention(kv) = &cache.caches[c] else {
        hanzo_ml::bail!("cache {c} is not K/V");
    };
    let (k, v) = match kv {
        KvCache::Normal { k, v } => (k.all_data(), v.all_data()),
        KvCache::Rotating { k, v } => (k.all_data(), v.all_data()),
        KvCache::Shared { .. } => (None, None),
    };
    let (Some(k), Some(v)) = (k, v) else {
        return Ok((0, 0, 0));
    };
    let tokens = match kv {
        KvCache::Rotating { k, .. } => k.current_seq_len().min(k.max_seq_len()),
        _ => kv.current_seq_len(),
    };
    let bytes = |t: &Tensor, n: usize| -> usize {
        t.dims()[0] * t.dims()[1] * n * t.dims()[3] * t.dtype().size_in_bytes()
    };
    Ok((
        tokens,
        bytes(k, tokens) + bytes(v, tokens),
        bytes(k, k.dims()[2]) + bytes(v, v.dims()[2]),
    ))
}

/// The tiny model caches its one span attention layer at 5 (pass 1) and 7 (pass 2), after 8
/// layers and the n-gram pool, and the three index entries at 9..12.
#[test]
fn pass_banks_hold_at_most_the_window() -> Result<()> {
    const WINDOW: usize = 8;
    let t = toks(220);
    let mut chunks = vec![200];
    chunks.extend([1; 20]);
    let (m, _d) = tiny(WINDOW, true)?;
    let plain = looped_with(
        DType::F32,
        LIMITS,
        false,
        |_| {},
        AttentionImplementation::Eager,
    )?
    .0;
    passes_logits(&m, &t, &chunks, &[3])?;
    passes_logits(&plain, &t, &chunks, &[3])?;
    for (bank, index) in [(5, 10), (7, 11)] {
        let (tokens, bytes, allocated) = held(&m, bank)?;
        assert_eq!((tokens, allocated), (WINDOW, bytes));
        assert_eq!(held(&m, index)?, (0, 0, 0), "a shared pass wrote an index");
        let (full_tokens, full_bytes, _) = held(&plain, bank)?;
        let index_bytes = held(&plain, index)?.1;
        assert_eq!(full_tokens, 220);
        assert_eq!(full_bytes * WINDOW, bytes * 220);
        assert!(index_bytes > 0);
        eprintln!(
            "kv_share bytes of pass bank {bank} at 220 tokens: {} (K/V {full_bytes} + index \
             {index_bytes}) independent, {bytes} shared",
            full_bytes + index_bytes
        );
    }
    assert_eq!(held(&m, 3)?.0, 220);
    assert_eq!(held(&m, 9)?.0, 220);
    assert!(NormalCache::CACHE_GROW_SIZE > WINDOW);
    Ok(())
}

#[test]
fn gguf_loop_shares() -> Result<()> {
    const T: [u32; 7] = [1, 5, 9, 3, 7, 2, 11];
    let bytes = gguf(73)?;
    let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
    let shape = LoopShape {
        streams: STREAMS,
        hidden: WIDTH,
        layers: 4,
        experts: EXPERTS,
    };
    let mut lc = loop_fixture::cfg(3, (2, 4), &[3]);
    lc.pass_bias_shape = vec![2, 2, shape.experts];
    lc.kv_share = Some(KvShare { window: 3 });
    lc.index_reuse = true;
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::json!({ "zen7_loop": lc }).to_string(),
    )
    .map_err(hanzo_ml::Error::msg)?;
    std::fs::write(
        dir.path().join(&lc.weights_file),
        loop_fixture::file(&lc, &shape, false),
    )
    .map_err(hanzo_ml::Error::msg)?;
    let looped = || -> Result<ModelWeights> {
        let mut m = model(&bytes)?;
        assert!(m.attach_loop_from_dir_with_limits(dir.path(), LIMITS)?);
        m.reset_single_slot_cache()?;
        Ok(m)
    };
    let m = looped()?;
    let whole = passes_logits(&m, &T, &[7], &[3])?;
    assert!(whole.iter().all(|v| v.is_finite()));
    assert_eq!(held(&m, 5)?.0, 3);
    let chunked = passes_logits(&looped()?, &T, &[3, 4], &[3])?;
    assert!(worst(&chunked, &whole) <= 1e-5);
    Ok(())
}

/// The rotary tables of `pos`, one row for each of `b` sequences.
fn tables((_, _, rotary): &Layer, pos: &[usize], b: usize) -> Result<(Tensor, Tensor)> {
    let (cos, sin) = rotary.compute_cos_sin(&planes(pos, &Device::Cpu)?, DType::F32)?;
    let rows = |t: &Tensor| Tensor::cat(&vec![t; b], 0);
    Ok((rows(&cos)?, rows(&sin)?))
}

/// Pass 0 then pass 1 of the layer over `u0` and `u1` `[b, len, HIDDEN]` in chunks, each on
/// fresh caches, as the loop runs one attention layer. Returns pass 1's output and the
/// indexer's runs on pass 1.
fn run(
    layer @ (attn, indexer, rotary): &Layer,
    share: Share,
    (u0, u1): (&Tensor, &Tensor),
    chunks: &[usize],
) -> Result<(Tensor, usize)> {
    let dev = Device::Cpu;
    let b_sz = u0.dim(0)?;
    let (mut kv, mut index) = (
        KvCache::new_normal(2, 4096, 16),
        KvCache::new_normal(2, 4096, 16),
    );
    let mut local = KvCache::new_rotating(2, share.window, NormalCache::CACHE_GROW_SIZE);
    let (mut a, mut runs, mut out) = (0, 0, Vec::new());
    for &n in chunks {
        let pos: Vec<usize> = (a..a + n).collect();
        let cos_sin = tables(layer, &pos, b_sz)?;
        let batch = qsa::Batch::new(indexer.cfg(), &vec![a; b_sz], n, None, &dev)?;
        let mut carry = Carry::new(share);
        carry.at(0, 0);
        let store = qsa::Store {
            kv: &mut kv,
            index: &mut index,
            paged: None,
            keep: carry.keep(),
        };
        let x = u0.narrow(1, a, n)?;
        let mask = AttentionMask::None;
        qsa::forward(attn, indexer, &x, &mask, &cos_sin, &batch, store)?;
        carry.at(1, 0);
        let before = indexer.runs();
        out.push(forward(
            attn,
            indexer,
            &u1.narrow(1, a, n)?,
            &cos_sin,
            &batch,
            &mut carry,
            &kv,
            &index,
            &mut local,
            0,
            &[],
        )?);
        runs += indexer.runs() - before;
        let KvCache::Rotating { k, .. } = &local else {
            unreachable!()
        };
        assert!(k.all_data().map_or(0, |t| t.dims()[2]) <= share.window);
        a += n;
        assert_eq!(k.current_seq_len(), a);
    }
    Ok((Tensor::cat(&out, 1)?, runs))
}

/// Pass 1 by the definition in this module's header, in f64 over whole-sequence projections:
/// each query attends to pass 0's rows of its selection and to its own pass's rows of
/// `(t - window, t]`, listed one after the other under one softmax.
fn reference(
    layer @ (attn, indexer, rotary): &Layer,
    share: Share,
    (u0, u1): (&Tensor, &Tensor),
) -> Result<Vec<f64>> {
    let dev = Device::Cpu;
    let (heads, kv_heads, hd) = LAYER;
    let cfg = LAYER_QSA;
    let (b_sz, len, _) = u0.dims3()?;
    let pos: Vec<usize> = (0..len).collect();
    let cos_sin = tables(layer, &pos, b_sz)?;
    let (_, k0, v0, _) = attn.project(u0, &cos_sin)?;
    let (q1, k1, v1, gate) = attn.project(u1, &cos_sin)?;
    let (iq0, raw0) = indexer.project(u0, &cos_sin)?;
    let iq = if share.index_reuse {
        iq0
    } else {
        indexer.project(u1, &cos_sin)?.0
    };
    let groups = len / cfg.ratio;
    let first: Vec<usize> = (0..groups).map(|j| j * cfg.ratio).collect();
    let first = rotary.compute_cos_sin(&planes(&first, &dev)?, DType::F32)?;
    let mut y = Vec::new();
    for b in 0..b_sz {
        let kc = indexer.compress(&raw0.get(b)?.narrow(0, 0, groups * cfg.ratio)?, &first)?;
        let keys: Vec<Vec<f64>> = f64s(&kc)?.chunks(cfg.dim).map(<[f64]>::to_vec).collect();
        let rows = |t: &Tensor| f64s(&t.get(b)?.transpose(0, 1)?.contiguous()?);
        let (qr, iq) = (rows(&q1)?, f64s(&iq.get(b)?)?);
        let (kr, vr) = (
            [rows(&k0)?, rows(&k1)?].concat(),
            [rows(&v0)?, rows(&v1)?].concat(),
        );
        for t in 0..len {
            let width = cfg.heads * cfg.dim;
            let mut tokens = qsa::reference::select(
                &iq[t * width..(t + 1) * width],
                &keys,
                t,
                cfg.ratio,
                cfg.blocks,
            );
            tokens.extend(((t + 1).saturating_sub(share.window)..=t).map(|j| (len + j) as u32));
            let qp = &qr[t * heads * hd..(t + 1) * heads * hd];
            let scale = 1.0 / (hd as f64).sqrt();
            y.extend(
                qsa::reference::attend(qp, &kr, &vr, &tokens, kv_heads, hd, scale)
                    .into_iter()
                    .map(|x| x as f32),
            );
        }
    }
    let y = Tensor::from_vec(y, (b_sz, len, heads * hd), &dev)?;
    f64s(&attn.output(&y, &gate, DType::F32)?)
}

#[test]
fn pass_one_matches_the_f64_reference() -> Result<()> {
    let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
    let layer = layer(dir.path())?;
    let (b, len) = (2, 37);
    let mut rng = StdRng::seed_from_u64(0x7173_610a);
    let mut input = || {
        Tensor::from_vec(
            grid(&mut rng, b * len * HIDDEN, 64),
            (b, len, HIDDEN),
            &Device::Cpu,
        )
    };
    let (u0, u1) = (input()?, input()?);
    let mut by_reuse = Vec::new();
    for index_reuse in [true, false] {
        for window in [1, 5, 64] {
            let share = Share {
                window,
                index_reuse,
            };
            let want = reference(&layer, share, (&u0, &u1))?;
            for chunks in [vec![len], vec![13, 1, 1, 9, 6, 7], vec![2, 10, 1, 24]] {
                let (got, runs) = run(&layer, share, (&u0, &u1), &chunks)?;
                within(
                    &got,
                    &want,
                    1e-5,
                    &format!("reuse={index_reuse} window={window} chunks {chunks:?}"),
                )?;
                if index_reuse {
                    assert_eq!(runs, 0, "chunks {chunks:?}");
                } else {
                    assert!(runs > 0);
                }
            }
            if window == 5 {
                by_reuse.push(want);
            }
        }
    }
    // The two selections differ on these inputs, so the reuse case tests pass 0's.
    assert_ne!(by_reuse[0], by_reuse[1]);
    Ok(())
}

#[test]
fn refuses_rows_apart_and_a_stale_bank() -> Result<()> {
    let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
    let (attn, indexer, rotary) = layer(dir.path())?;
    let dev = Device::Cpu;
    let share = Share {
        window: 4,
        index_reuse: true,
    };
    let cos_sin = rotary.compute_cos_sin(&planes(&[5, 6], &dev)?, DType::F32)?;
    for (offsets, what) in [(vec![5, 6], "at one position"), (vec![5, 5], "has seen 0")] {
        let batch = qsa::Batch::new(indexer.cfg(), &offsets, 2, None, &dev)?;
        let u = Tensor::zeros((2, 2, HIDDEN), DType::F32, &dev)?;
        let kv = KvCache::new_normal(2, 64, 8);
        let mut local = KvCache::new_rotating(2, 4, 8);
        let mut carry = Carry::new(share);
        carry.at(1, 0);
        let err = refusal(forward(
            &attn,
            &indexer,
            &u,
            &cos_sin,
            &batch,
            &mut carry,
            &kv,
            &kv,
            &mut local,
            0,
            &[],
        ));
        assert!(err.contains(what), "{err}");
    }
    Ok(())
}

/// One loop block with both `token_gate` and `kv_share`: each is honoured. Shut gates write
/// nothing, so three passes are the network at one, while the shared pass still runs over its
/// window; open gates are the shared loop without gates.
#[test]
fn token_gates_and_sharing_in_one_block() -> Result<()> {
    let t = toks(40);
    let gated = |bias: f32| {
        built(
            DType::F32,
            LIMITS,
            false,
            Some(bias),
            shared(8, true),
            AttentionImplementation::Eager,
        )
    };
    let (m, _d) = tiny(8, true)?;
    let one = passes_logits(&m, &t, &[40], &[1])?;
    let ungated = passes_logits(&tiny(8, true)?.0, &t, &[40], &[3])?;
    assert!(worst(&ungated, &one) > 1e-3);

    let (shut, _d) = gated(-200.0)?;
    assert_eq!(passes_logits(&shut, &t, &[40], &[3])?, one);
    assert_eq!(held(&shut, 5)?.0, 8, "the pass bank is not a window");
    let (open, _d) = gated(200.0)?;
    assert_eq!(passes_logits(&open, &t, &[40], &[3])?, ungated);
    assert_eq!(held(&open, 5)?.0, 8);
    Ok(())
}

/// A config that declares both loads from a directory; a key beside them that neither names is an
/// error that names the key and the file.
#[test]
fn an_unknown_key_beside_both_is_refused() -> Result<()> {
    let shape = LoopShape {
        streams: 4,
        hidden: 256,
        layers: 4,
        experts: 8,
    };
    let lc = loop_fixture::cfg(3, (2, 4), &[3]);
    let (token_gate, _) = loop_fixture::with_scalar_gates(&lc, &shape, false, 0.0);
    let mut block = serde_json::to_value(lc).map_err(hanzo_ml::Error::msg)?;
    block["token_gate"] = serde_json::to_value(token_gate).map_err(hanzo_ml::Error::msg)?;
    block["kv_share"] = serde_json::json!({"window": 8});
    block["index_reuse"] = serde_json::json!(true);

    let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
    let discover = |block: &serde_json::Value| {
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::json!({ "zen7_loop": block }).to_string(),
        )
        .map_err(hanzo_ml::Error::msg)?;
        crate::models::zen7_loop::discover_in_dir(dir.path(), &shape)
    };
    let loaded = discover(&block)?.expect("a loop");
    assert!(loaded.token_gate.is_some() && loaded.index_reuse);
    assert_eq!(loaded.kv_share, Some(KvShare { window: 8 }));

    block["kv_shares"] = serde_json::json!({"window": 8});
    let err = refusal(discover(&block));
    assert!(
        err.contains("kv_shares") && err.contains("config.json"),
        "{err}"
    );
    Ok(())
}
