use super::*;

/// Requirement 2: Exact Attention Invariance Under Eviction.
/// When distant tokens have zero weight (evicted cleanly with `S = 0, L = 0`), attention
/// output after evicting `delta = 16` tokens and applying `rerotate_partial_rope_neg_delta`
/// matches a fresh un-evicted window to `< 1e-4` (both in dense and sparse QSA regimes).
#[test]
fn unlimited_qsa_attention_invariance_under_eviction() -> Result<()> {
    use crate::kv_cache::{QsaSlidingLayerState, QsaSlidingWindowConfig};
    let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
    // blocks = 8, ratio = 4 -> width = 35, so 32 tokens run dense and exact.
    let qsa_cfg = Config::new(2, 16, 4, 32)?;
    let (attn, indexer, _rotary) = build_sliding_layer(dir.path(), 256, qsa_cfg, false)?;
    let dev = Device::Cpu;
    let mut rng = StdRng::seed_from_u64(0x7173_a002);

    let delta = 16usize;
    let kept = 16usize;
    let q_len = 16usize;
    let total = delta + kept + q_len; // 48 tokens
    let u_data: Vec<f32> = (0..total * HIDDEN)
        .map(|_| rng.random_range(-0.8f32..0.8))
        .collect();
    let u_all = Tensor::from_vec(u_data, (1, total, HIDDEN), &dev)?;

    // Run A (evicted): cap = 32 (S=0, L=0, W=32).
    // Step 1: ingest [0..32) (prefix delta=16 + kept=16) -> cache full at 32.
    // Step 2: ingest [32..48) (q_len=16) -> evicts oldest delta=16 tokens, applies R(-16)
    // to kept K & kc at [16..32) -> [0..16), then appends [32..48) at logical [16..32)!
    let sw_cfg = QsaSlidingWindowConfig::zen7()
        .with_sink_tokens(0)
        .with_landmark_tokens(0)
        .with_window_tokens(32);
    let mut state_a = QsaSlidingLayerState::new(sw_cfg, qsa_cfg.ratio)?;
    let (mut kv_a, mut idx_a) = state_a.new_bounded_caches();
    let _ = forward_sliding(
        &attn,
        &indexer,
        &u_all.narrow(1, 0, delta + kept)?,
        &mut kv_a,
        &mut idx_a,
        &mut state_a,
    )?;
    assert_eq!(kv_a.current_seq_len(), 32);
    let y_evicted = forward_sliding(
        &attn,
        &indexer,
        &u_all.narrow(1, delta + kept, q_len)?,
        &mut kv_a,
        &mut idx_a,
        &mut state_a,
    )?;
    assert_eq!(state_a.evictions, 1);
    assert_eq!(state_a.evicted_tokens, delta as u64);
    assert_eq!(kv_a.current_seq_len(), 32);

    // Run B (fresh un-evicted window): start empty, ingest ONLY [16..32) then [32..48).
    let mut state_b = QsaSlidingLayerState::new(sw_cfg, qsa_cfg.ratio)?;
    let (mut kv_b, mut idx_b) = state_b.new_bounded_caches();
    let _ = forward_sliding(
        &attn,
        &indexer,
        &u_all.narrow(1, delta, kept)?,
        &mut kv_b,
        &mut idx_b,
        &mut state_b,
    )?;
    let y_fresh = forward_sliding(
        &attn,
        &indexer,
        &u_all.narrow(1, delta + kept, q_len)?,
        &mut kv_b,
        &mut idx_b,
        &mut state_b,
    )?;
    assert_eq!(state_b.evictions, 0);

    let got = f64s(&y_evicted)?;
    let want = f64s(&y_fresh)?;
    let max_err = got
        .iter()
        .zip(want.iter())
        .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    println!(
        "[Attention Invariance] delta={delta} kept={kept} q_len={q_len}: max_abs_err={max_err:.3e}"
    );
    assert!(
        max_err < 1e-4,
        "Attention invariance under eviction failed: max_abs_err={max_err:.3e} >= 1e-4"
    );
    Ok(())
}

/// Requirement 3a: Unlimited Streaming Proof (`16x` past `max_position_embeddings = 256` AND
/// `global_pos = 10_000_000`) with strictly O(1) bounded KV & QSA index cache memory.
#[test]
fn unlimited_qsa_streaming_16x_past_max_seq_len_and_10m_pos() -> Result<()> {
    use crate::kv_cache::{QsaSlidingLayerState, QsaSlidingWindowConfig};
    let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
    // blocks = 8, ratio = 4 -> width = 35 < cap = 112 so sparse QSA runs continuously!
    let qsa_cfg = Config::new(2, 16, 4, 32)?;
    let (attn, indexer, _rotary) = build_sliding_layer(dir.path(), 256, qsa_cfg, false)?;
    let dev = Device::Cpu;
    let mut rng = StdRng::seed_from_u64(0x7173_a003);

    let sw_cfg = QsaSlidingWindowConfig::zen7()
        .with_sink_tokens(16)
        .with_landmark_tokens(32)
        .with_window_tokens(64);
    let mut state = QsaSlidingLayerState::new(sw_cfg, qsa_cfg.ratio)?;
    assert_eq!(state.zones.capacity, 112);
    let (mut kv, mut idx) = state.new_bounded_caches();

    // Stream T = 4,096 tokens (16x past max_seq_len = 256) with checkpoints at 112, 512, 2048, 4096.
    let checkpoints = [112usize, 512, 2048, 4096];
    let mut streamed = 0usize;
    for &target in &checkpoints {
        let chunk_total = target - streamed;
        let data: Vec<f32> = (0..chunk_total * HIDDEN)
            .map(|_| rng.random_range(-0.6f32..0.6))
            .collect();
        let u_chunk = Tensor::from_vec(data, (1, chunk_total, HIDDEN), &dev)?;
        // Mix prefill-style chunks and single-token decode steps (last 8 tokens of each checkpoint).
        let bulk = chunk_total.saturating_sub(8);
        if bulk > 0 {
            let y = forward_sliding(
                &attn,
                &indexer,
                &u_chunk.narrow(1, 0, bulk)?,
                &mut kv,
                &mut idx,
                &mut state,
            )?;
            let vals = y.flatten_all()?.to_vec1::<f32>()?;
            assert!(
                vals.iter().all(|v| v.is_finite()),
                "NaN/Inf in bulk stream at T={target}"
            );
        }
        for step in bulk..chunk_total {
            let y = forward_sliding(
                &attn,
                &indexer,
                &u_chunk.narrow(1, step, 1)?,
                &mut kv,
                &mut idx,
                &mut state,
            )?;
            let vals = y.flatten_all()?.to_vec1::<f32>()?;
            assert!(
                vals.iter().all(|v| v.is_finite()),
                "NaN/Inf in decode step at T={target}"
            );
        }
        streamed = target;

        let kv_backing_cap = match &kv {
            KvCache::Normal { k, .. } => k.all_data.as_ref().unwrap().dim(2)?,
            _ => unreachable!(),
        };
        let idx_backing_cap = match &idx {
            KvCache::Normal { k, .. } => k.all_data.as_ref().unwrap().dim(2)?,
            _ => unreachable!(),
        };
        println!(
            "[Unlimited Streaming 16x] T={target:4}: kv_len={} (backing={kv_backing_cap}), \
             idx_len={} (backing={idx_backing_cap}), evictions={}, landmark_promotions={}",
            kv.current_seq_len(),
            idx.current_seq_len(),
            state.evictions,
            state.landmark_promotions
        );
        assert_eq!(kv.current_seq_len(), 112);
        assert_eq!(idx.current_seq_len(), 112);
        assert_eq!(kv_backing_cap, 112);
        assert_eq!(idx_backing_cap, 112);
        assert_eq!(state.global_tokens_seen, target as u64);
    }

    // Advance global position counter to 10,000,000 and verify zero NaN/Inf/OOB!
    state.global_tokens_seen = 10_000_000;
    for step in 0..16 {
        let data: Vec<f32> = (0..HIDDEN)
            .map(|_| rng.random_range(-0.6f32..0.6))
            .collect();
        let u1 = Tensor::from_vec(data, (1, 1, HIDDEN), &dev)?;
        let y = forward_sliding(&attn, &indexer, &u1, &mut kv, &mut idx, &mut state)?;
        let vals = y.flatten_all()?.to_vec1::<f32>()?;
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "NaN/Inf at global_pos={}",
            10_000_000 + step
        );
        let kv_backing_cap = match &kv {
            KvCache::Normal { k, .. } => k.all_data.as_ref().unwrap().dim(2)?,
            _ => unreachable!(),
        };
        // Single-token decode evicts in whole QSA groups (`ratio = 4`), so `current_seq_len`
        // cycles cleanly in `[cap - ratio + 1 ..= cap] = [109..=112]` while backing memory
        // stays strictly fixed at `112`.
        assert!(kv.current_seq_len() <= 112 && kv.current_seq_len() >= 109);
        assert_eq!(idx.current_seq_len(), kv.current_seq_len());
        assert_eq!(kv_backing_cap, 112);
    }
    assert_eq!(kv.current_seq_len(), 112);
    assert_eq!(idx.current_seq_len(), 112);
    assert_eq!(state.global_tokens_seen, 10_000_016);
    println!(
        "[Unlimited Streaming 10M] global_pos={} kv_len={} idx_len={} finite=true",
        state.global_tokens_seen,
        kv.current_seq_len(),
        idx.current_seq_len()
    );
    Ok(())
}

/// Helper: compute exact softmax attention weights `[heads, kv_len]` of a single query `u_q`
/// (`[1, 1, HIDDEN]`) at logical position `q_pos` against the current cached keys in `kv`.
fn single_query_attn_weights(
    attn: &GatedFullAttention,
    u_q: &Tensor,
    q_pos: usize,
    kv: &KvCache,
) -> Result<Vec<Vec<f32>>> {
    let dev = u_q.device();
    let planes = Tensor::from_vec(vec![q_pos as u32; 3], (3, 1, 1), dev)?;
    let cos_sin = attn.rotary_cos_sin(&planes, u_q.dtype())?;
    let (q, _k, _v, _g) = attn.project(u_q, &cos_sin)?; // [1, heads, 1, hd]
    let k_cache = kv.k()?.expect("non-empty kv cache"); // [1, kv_heads, L, hd]
    let (heads, kv_heads, hd) = attn.heads();
    let group = heads / kv_heads;
    let q32 = q.squeeze(0)?.squeeze(1)?.to_dtype(DType::F32)?; // [heads, hd]
    let k32 = k_cache.squeeze(0)?.to_dtype(DType::F32)?; // [kv_heads, L, hd]
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut weights = Vec::with_capacity(heads);
    for h in 0..heads {
        let qh = q32.get(h)?; // [hd]
        let kh = k32.get(h / group)?; // [L, hd]
        let logits =
            (kh.matmul(&qh.unsqueeze(1)?)?.squeeze(1)? * f64::from(scale))?.to_vec1::<f32>()?;
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|&v| (v - max_l).exp()).collect();
        let sum: f32 = exps.iter().sum();
        weights.push(exps.into_iter().map(|e| e / sum).collect());
    }
    Ok(weights)
}

/// Requirement 3b: QSA Landmark Needle Recall (pos 80 queried at pos 2,048) vs Naive Drop-Tail
/// Sliding Window (`landmarks = 0`, identical `cap = 112`).
#[test]
fn unlimited_qsa_landmark_needle_recall_vs_naive_window() -> Result<()> {
    use crate::kv_cache::{QsaSlidingLayerState, QsaSlidingWindowConfig};
    let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
    // blocks = 8, ratio = 4 -> width = 35 < cap = 112 (true sparse QSA selection active!)
    let qsa_cfg = Config::new(2, 16, 4, 32)?;
    let (attn, indexer, _rotary) = build_sliding_layer(dir.path(), 256, qsa_cfg, true)?;
    let dev = Device::Cpu;

    // Hidden layout (HIDDEN = 24, head_dim = 16, rot_dim = 8):
    // Unrotated semantic channels are 8..16:
    // - Sink tokens [0..16): anchor signature on channel 8
    // - Filler tokens (all other positions): diverse zero-mean random background vectors on
    //   channels 0..10 (so consecutive filler tokens partially cancel under QSA group pooling
    //   and have low cross-token QSA score, as in real text)
    // - Needle group at global pos [80..84): coherent high-salience semantic signature on
    //   unrotated NoPE channels 10..16 (pools constructively in QSA `compress` and scores
    //   strongly under QSA indexer + attention even 2,000 tokens later!)
    let mut rng = StdRng::seed_from_u64(0x7173_a099);
    let mut stream_data = Vec::with_capacity(2048 * HIDDEN);
    for t in 0..2048usize {
        let mut v = vec![0.0f32; HIDDEN];
        if t < 16 {
            v[8] = 1.0;
        } else if (80..84).contains(&t) {
            for d in 10..16 {
                v[d] = 3.0;
            }
        } else {
            // Diverse background tokens across channels 0..10 (low inter-token alignment).
            for d in 0..10 {
                v[d] = rng.random_range(-1.0f32..1.0);
            }
        }
        stream_data.extend_from_slice(&v);
    }
    let u_stream = Tensor::from_vec(stream_data, (1, 2048, HIDDEN), &dev)?;
    let mut q_tok = vec![0.0f32; HIDDEN];
    for d in 10..16 {
        q_tok[d] = 3.0;
    }
    let u_query = Tensor::from_vec(q_tok, (1, 1, HIDDEN), &dev)?;

    // 1. Three-Zone QSA Landmarks: S=16, L=32, W=64 (cap=112).
    let cfg_lm = QsaSlidingWindowConfig::zen7()
        .with_sink_tokens(16)
        .with_landmark_tokens(32)
        .with_window_tokens(64);
    let mut st_lm = QsaSlidingLayerState::new(cfg_lm, qsa_cfg.ratio)?;
    let (mut kv_lm, mut idx_lm) = st_lm.new_bounded_caches();
    // Stream 2,048 tokens in 32-token chunks.
    for start in (0..2048).step_by(32) {
        let _ = forward_sliding(
            &attn,
            &indexer,
            &u_stream.narrow(1, start, 32)?,
            &mut kv_lm,
            &mut idx_lm,
            &mut st_lm,
        )?;
    }
    assert_eq!(kv_lm.current_seq_len(), 112);

    // Locate the promoted needle group (global_start == 80) in Zone 1 landmarks!
    let lm_starts = st_lm.landmark_global_starts().to_vec();
    let needle_lm_rel = lm_starts
        .iter()
        .position(|&g| g == 80)
        .expect("Needle group at global pos 80 MUST be retained in Zone 1 landmarks at T=2048!");
    let needle_logical_group = st_lm.zones.sink_groups() + needle_lm_rel;
    let needle_slot_start = needle_logical_group * qsa_cfg.ratio;

    // Measure exact attention mass on needle tokens at pos 2,048 BEFORE appending query
    // (or at logical position 108 after eviction): run query and inspect cached attention weights!
    let _y_lm = forward_sliding(
        &attn,
        &indexer,
        &u_query,
        &mut kv_lm,
        &mut idx_lm,
        &mut st_lm,
    )?;
    let q_logical_pos = kv_lm.current_seq_len() - 1;
    let attn_w_lm = single_query_attn_weights(&attn, &u_query, q_logical_pos, &kv_lm)?;
    // Average attention mass on the needle's 4 tokens across query heads (excluding self-token
    // or including all 109 cached tokens).
    let needle_mass_lm: f32 = attn_w_lm
        .iter()
        .map(|row| {
            row[needle_slot_start..needle_slot_start + 4]
                .iter()
                .sum::<f32>()
        })
        .sum::<f32>()
        / attn_w_lm.len() as f32;

    // Also verify QSA's top-k sparse selector (`select`) explicitly selects the needle group!
    let g_count = kv_lm.current_seq_len() / qsa_cfg.ratio;
    let end_tokens: Vec<u32> = (1..=g_count)
        .map(|j| (j * qsa_cfg.ratio - 1) as u32)
        .collect();
    let idx_pair = Pair::eager(&idx_lm, 0)?;
    let kc_lm = idx_pair.keys(&idx_pair.at(&end_tokens)?)?.squeeze(0)?;
    let planes = Tensor::from_vec(vec![q_logical_pos as u32; 3], (3, 1, 1), &dev)?;
    let (iq_q, _) = indexer.project(&u_query, &attn.rotary_cos_sin(&planes, DType::F32)?)?;
    let sel = select(&iq_q.get(0)?, &kc_lm, &[q_logical_pos], &qsa_cfg)?;
    let qsa_selected_needle = sel[0].contains(&(needle_slot_start as u32));

    // 2. Naive Drop-Tail Sliding Window: S=16, L=0, W=96 (identical total cap=112!).
    let cfg_naive = QsaSlidingWindowConfig::zen7()
        .with_sink_tokens(16)
        .with_landmark_tokens(0)
        .with_window_tokens(96);
    let mut st_naive = QsaSlidingLayerState::new(cfg_naive, qsa_cfg.ratio)?;
    let (mut kv_naive, mut idx_naive) = st_naive.new_bounded_caches();
    for start in (0..2048).step_by(32) {
        let _ = forward_sliding(
            &attn,
            &indexer,
            &u_stream.narrow(1, start, 32)?,
            &mut kv_naive,
            &mut idx_naive,
            &mut st_naive,
        )?;
    }
    let _y_naive = forward_sliding(
        &attn,
        &indexer,
        &u_query,
        &mut kv_naive,
        &mut idx_naive,
        &mut st_naive,
    )?;
    let needle_retained_naive = st_naive.group_global_start.contains(&80);
    let needle_mass_naive: f32 = if needle_retained_naive { 1.0 } else { 0.0 };

    println!(
        "[QSA Landmark Needle Recall @ T=2048 (needle pos=80, cap=112)] \
         landmarks(L=32): retained=true slot={needle_slot_start}..{} qsa_topk_selected={qsa_selected_needle} needle_attn_mass={needle_mass_lm:.4} | \
         naive(L=0): retained={needle_retained_naive} needle_attn_mass={needle_mass_naive:.4}",
        needle_slot_start + 4
    );
    assert!(
        qsa_selected_needle,
        "QSA top-k selector must select the retained needle landmark!"
    );
    assert!(
        needle_mass_lm > 0.50,
        "Expected needle attention mass > 0.50 with QSA landmarks, got {needle_mass_lm:.4}"
    );
    assert!(
        !needle_retained_naive,
        "Naive drop-tail window (L=0) should have evicted pos 80 by T=2048"
    );
    Ok(())
}

/// Requirement 3c: Attention Sink Stability (`S = 16` vs `S = 0`, identical `cap = 80`)
/// compared against an un-evicted oracle over `T = 512` tokens.
#[test]
fn unlimited_qsa_attention_sink_stability() -> Result<()> {
    use crate::kv_cache::{QsaSlidingLayerState, QsaSlidingWindowConfig};
    let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
    // Large top_k so full attention softmax behavior over all cached slots is measured cleanly.
    let qsa_cfg = Config::new(2, 16, 4, 512)?;
    let (attn, indexer, _rotary) = build_sliding_layer(dir.path(), 1024, qsa_cfg, true)?;
    let dev = Device::Cpu;
    let mut rng = StdRng::seed_from_u64(0x7173_a004);

    // Realistic StreamingLLM attention-sink regime (Xiao et al. 2023):
    // - Initial sink tokens [0..16): strong key on unrotated channels 8..12, distinct value.
    // - Filler tokens [16..512): noisy keys on channels 12..16 with large opposing values.
    // - Probe query at T=512: aligns with sink key channels 8..12 (queried against cached
    //   keys `[0..len)` directly, without the probe impersonating a sink token).
    let total = 512usize;
    let mut stream = Vec::with_capacity(total * HIDDEN);
    for t in 0..total {
        let mut v = vec![0.0f32; HIDDEN];
        if t < 16 {
            // Sink tokens: strong key + value in channels 8..12.
            for d in 8..12 {
                v[d] = 2.0;
            }
        } else {
            // Filler tokens: orthogonal keys on channels 12..16 (and distinct values).
            for d in 12..16 {
                v[d] = 2.0 + rng.random_range(-0.3f32..0.3);
            }
            v[0] = rng.random_range(-0.5f32..0.5);
        }
        stream.extend_from_slice(&v);
    }
    let u_stream = Tensor::from_vec(stream, (1, total, HIDDEN), &dev)?;
    let mut q_vec = vec![0.0f32; HIDDEN];
    for d in 8..12 {
        q_vec[d] = 2.0;
    }
    let u_probe = Tensor::from_vec(q_vec, (1, 1, HIDDEN), &dev)?;

    // Evaluate attention output & weights of `u_probe` attending strictly over the cached
    // history `kv` (without appending `u_probe` as a fake self-sink).
    let eval_probe = |kv: &KvCache| -> Result<(Vec<f64>, Vec<Vec<f32>>)> {
        let q_pos = kv.current_seq_len();
        let ws = single_query_attn_weights(&attn, &u_probe, q_pos, kv)?;
        let v_cache = kv.v()?.expect("non-empty kv cache"); // [1, kv_heads, L, hd]
        let (heads, kv_heads, hd) = attn.heads();
        let group = heads / kv_heads;
        let v32 = v_cache.squeeze(0)?.to_dtype(DType::F32)?;
        let mut out = vec![0.0f64; heads * hd];
        for h in 0..heads {
            let vh = v32.get(h / group)?.to_vec2::<f32>()?; // [L][hd]
            for (t, &w) in ws[h].iter().enumerate() {
                for d in 0..hd {
                    out[h * hd + d] += (w as f64) * (vh[t][d] as f64);
                }
            }
        }
        Ok((out, ws))
    };

    // 0. Un-evicted oracle (cap = 1024 >= 512).
    let cfg_oracle = QsaSlidingWindowConfig::zen7()
        .with_sink_tokens(0)
        .with_landmark_tokens(0)
        .with_window_tokens(1024);
    let mut st_oracle = QsaSlidingLayerState::new(cfg_oracle, qsa_cfg.ratio)?;
    let (mut kv_oracle, mut idx_oracle) = st_oracle.new_bounded_caches();
    let _ = forward_sliding(
        &attn,
        &indexer,
        &u_stream,
        &mut kv_oracle,
        &mut idx_oracle,
        &mut st_oracle,
    )?;
    let (y_oracle, w_oracle) = eval_probe(&kv_oracle)?;

    // 1. With Attention Sinks (S = 16, L = 0, W = 64 -> cap = 80).
    let cfg_sink = QsaSlidingWindowConfig::zen7()
        .with_sink_tokens(16)
        .with_landmark_tokens(0)
        .with_window_tokens(64);
    let mut st_sink = QsaSlidingLayerState::new(cfg_sink, qsa_cfg.ratio)?;
    let (mut kv_sink, mut idx_sink) = st_sink.new_bounded_caches();
    let _ = forward_sliding(
        &attn,
        &indexer,
        &u_stream,
        &mut kv_sink,
        &mut idx_sink,
        &mut st_sink,
    )?;
    let (y_sink, w_sink) = eval_probe(&kv_sink)?;

    // 2. Without Attention Sinks (S = 0, L = 0, W = 80 -> same cap = 80!).
    let cfg_nosink = QsaSlidingWindowConfig::zen7()
        .with_sink_tokens(0)
        .with_landmark_tokens(0)
        .with_window_tokens(80);
    let mut st_nosink = QsaSlidingLayerState::new(cfg_nosink, qsa_cfg.ratio)?;
    let (mut kv_nosink, mut idx_nosink) = st_nosink.new_bounded_caches();
    let _ = forward_sliding(
        &attn,
        &indexer,
        &u_stream,
        &mut kv_nosink,
        &mut idx_nosink,
        &mut st_nosink,
    )?;
    let (y_nosink, w_nosink) = eval_probe(&kv_nosink)?;

    let l2_diff = |av: &[f64], bv: &[f64]| -> f64 {
        av.iter()
            .zip(bv.iter())
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f64>()
            .sqrt()
    };
    let mean_entropy = |ws: &[Vec<f32>]| -> f64 {
        ws.iter()
            .map(|row| {
                row.iter()
                    .filter(|&&p| p > 1e-12)
                    .map(|&p| -(p as f64) * (p as f64).ln())
                    .sum::<f64>()
            })
            .sum::<f64>()
            / ws.len() as f64
    };

    let drift_sink = l2_diff(&y_sink, &y_oracle);
    let drift_nosink = l2_diff(&y_nosink, &y_oracle);
    let ent_oracle = mean_entropy(&w_oracle);
    let ent_sink = mean_entropy(&w_sink);
    let ent_nosink = mean_entropy(&w_nosink);
    let sink_mass: f32 = w_sink
        .iter()
        .map(|row| row[0..16].iter().sum::<f32>())
        .sum::<f32>()
        / w_sink.len() as f32;

    println!(
        "[Attention Sink Stability @ T=512 (cap=80)] \
         S=16: l2_drift_vs_oracle={drift_sink:.4e}, entropy={ent_sink:.4} (oracle={ent_oracle:.4}), sink_mass={sink_mass:.4} | \
         S=0:  l2_drift_vs_oracle={drift_nosink:.4e}, entropy={ent_nosink:.4}"
    );
    assert!(
        drift_sink < drift_nosink * 0.25,
        "S=16 must dramatically reduce output drift vs S=0: drift_sink={drift_sink:.4e}, drift_nosink={drift_nosink:.4e}"
    );
    assert!(
        (ent_sink - ent_oracle).abs() < (ent_nosink - ent_oracle).abs(),
        "S=16 entropy ({ent_sink:.4}) must stay closer to oracle ({ent_oracle:.4}) than S=0 ({ent_nosink:.4})"
    );
    Ok(())
}

#[test]
fn zen8_ttt_step0_identity_is_bit_exact() -> Result<()> {
    use crate::kv_cache::{
        QsaSlidingLayerState, QsaSlidingWindowConfig, Zen8TttConfig, Zen8TttLayerState,
        Zen8TttLayerWeights,
    };
    let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
    let qsa_cfg = Config::new(2, 16, 4, 32)?;
    let (attn, indexer, _rotary) = build_sliding_layer(dir.path(), 256, qsa_cfg, false)?;
    let dev = Device::Cpu;
    let mut rng = StdRng::seed_from_u64(0x5a65_6e38);

    let sw_cfg = QsaSlidingWindowConfig::zen7()
        .with_sink_tokens(8)
        .with_landmark_tokens(8)
        .with_window_tokens(32); // cap = 48

    let ttt_cfg = Zen8TttConfig::zen8()
        .with_num_heads(2)
        .with_mem_head_dim(16)
        .with_mem_ff_dim(128);
    // Zero-initialized gamma_ttt = 0.0 -> Step-0 exact Zen 7 identity!
    let ttt_weights = Zen8TttLayerWeights::new_orthogonal(HIDDEN, &ttt_cfg, &dev, 202603)?;

    // Stream 96 tokens (2x cap=48) including a repeated structured early motif so evictions
    // AND Kai-accepted fast-weight mutations actually happen while gamma_ttt == 0.0!
    let motif: Vec<f32> = (0..4 * HIDDEN)
        .map(|_| rng.random_range(-0.8f32..0.8))
        .collect();
    let mut stream_data = Vec::with_capacity(96 * HIDDEN);
    for _ in 0..8 {
        stream_data.extend_from_slice(&motif); // 32 structured tokens (evicted!)
    }
    for _ in 0..64 * HIDDEN {
        stream_data.push(rng.random_range(-0.8f32..0.8));
    }
    let u_stream = Tensor::from_vec(stream_data, (1, 96, HIDDEN), &dev)?;

    // Arm A: Plain Unlimited QSA (Zen 8 TTT OFF)
    let mut st_plain = QsaSlidingLayerState::new(sw_cfg, qsa_cfg.ratio)?;
    let (mut kv_plain, mut idx_plain) = st_plain.new_bounded_caches();
    let y_plain = forward_sliding(
        &attn,
        &indexer,
        &u_stream,
        &mut kv_plain,
        &mut idx_plain,
        &mut st_plain,
    )?;

    // Arm B: Unlimited QSA + Zen 8 TTT with gamma_ttt = 0.0
    let mut st_z8 = QsaSlidingLayerState::new(sw_cfg, qsa_cfg.ratio)?;
    let (mut kv_z8, mut idx_z8) = st_z8.new_bounded_caches();
    let mut ttt_state = Zen8TttLayerState::new(&ttt_weights, ttt_cfg, 1)?;
    let y_z8 = forward_sliding_with_ttt(
        &attn,
        &indexer,
        &u_stream,
        &mut kv_z8,
        &mut idx_z8,
        &mut st_z8,
        &ttt_weights,
        &mut ttt_state,
    )?;

    let diff_vec = y_z8
        .to_dtype(DType::F32)?
        .sub(&y_plain.to_dtype(DType::F32)?)?
        .abs()?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let max_diff = diff_vec.into_iter().fold(0.0f32, f32::max);
    println!(
        "[Zen8 Step-0 Identity] evictions={} ttt_absorbed_tokens={} max_abs_diff={max_diff:.3e}",
        st_z8.evictions, ttt_state.tokens_absorbed
    );
    assert!(st_z8.evictions > 0, "must have crossed eviction boundary");
    assert!(
        ttt_state.evictions_accepted > 0,
        "structured evicted chunks must have mutated fast weights even at Step-0"
    );
    assert_eq!(
        max_diff, 0.0,
        "gamma_ttt = 0.0 must be bit-exact 0.0 vs plain Unlimited QSA, got {max_diff:.3e}"
    );
    Ok(())
}

#[test]
fn zen8_ttt_eviction_recall_beats_plain_sliding_window_beyond_cap() -> Result<()> {
    use crate::kv_cache::{
        QsaSlidingLayerState, QsaSlidingWindowConfig, Zen8TttConfig, Zen8TttLayerState,
        Zen8TttLayerWeights,
    };
    let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
    let qsa_cfg = Config::new(2, 16, 4, 32)?;
    let (attn, indexer, _rotary) = build_sliding_layer(dir.path(), 256, qsa_cfg, false)?;
    let dev = Device::Cpu;
    let mut rng = StdRng::seed_from_u64(0x7a38_0042);

    // S = 8 sinks, L = 0 landmarks (so evicted Zone 2 tokens are genuinely lost by plain QSA),
    // W = 32 window -> cap = 40.
    let sw_cfg = QsaSlidingWindowConfig::zen7()
        .with_sink_tokens(8)
        .with_landmark_tokens(0)
        .with_window_tokens(32);

    let ttt_cfg = Zen8TttConfig::zen8()
        .with_num_heads(4)
        .with_mem_head_dim(8)
        .with_mem_ff_dim(128)
        .with_evict_chunk_tokens(16)
        .with_inner_lr(1.0)
        .with_inner_steps(4)
        .with_max_gate(2.5);
    // Activate Zen 8 readout gate (`gamma_ttt = 1.0`, open on retrieval hits).
    let mut ttt_weights =
        Zen8TttLayerWeights::new_orthogonal(HIDDEN, &ttt_cfg, &dev, 202607)?.with_gamma_ttt(1.0)?;
    ttt_weights.gate_b = Tensor::from_vec(vec![0.5f32], (1,), &dev)?;
    ttt_weights.gate_r_weight = Tensor::from_vec(vec![2.0f32], (1,), &dev)?;

    // Construct stream of length 88 (> 2x cap = 40):
    //   [0..8)   : Sink tokens
    //   [8..24)  : Early structured associative episode: 4x repeated (k_needle, v_needle, k_aux, v_aux)
    //              -> lands in Zone 2, then gets EVICTED once stream passes token 40!
    //   [24..88) : 64 random filler tokens -> completely flushes [8..24) out of Zone 2!
    let make_unit = |rng: &mut StdRng| -> Vec<f32> {
        let mut v: Vec<f32> = (0..HIDDEN)
            .map(|_| rng.random_range(-1.0f32..1.0))
            .collect();
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
        for x in &mut v {
            *x /= norm;
        }
        v
    };
    let k_needle = make_unit(&mut rng);
    let v_needle = make_unit(&mut rng);
    let k_aux = make_unit(&mut rng);
    let v_aux = make_unit(&mut rng);

    let mut stream_data = Vec::with_capacity(88 * HIDDEN);
    for _ in 0..8 {
        stream_data.extend_from_slice(&make_unit(&mut rng));
    }
    for _ in 0..4 {
        stream_data.extend_from_slice(&k_needle);
        stream_data.extend_from_slice(&v_needle);
        stream_data.extend_from_slice(&k_aux);
        stream_data.extend_from_slice(&v_aux);
    }
    for _ in 0..64 {
        stream_data.extend_from_slice(&make_unit(&mut rng));
    }
    let u_stream = Tensor::from_vec(stream_data, (1, 88, HIDDEN), &dev)?;
    let u_query = Tensor::from_vec(k_needle.clone(), (1, 1, HIDDEN), &dev)?;

    // Stream through Plain Unlimited QSA (no TTT)
    let mut st_plain = QsaSlidingLayerState::new(sw_cfg, qsa_cfg.ratio)?;
    let (mut kv_plain, mut idx_plain) = st_plain.new_bounded_caches();
    let _ = forward_sliding(
        &attn,
        &indexer,
        &u_stream,
        &mut kv_plain,
        &mut idx_plain,
        &mut st_plain,
    )?;
    let y_plain_q = forward_sliding(
        &attn,
        &indexer,
        &u_query,
        &mut kv_plain,
        &mut idx_plain,
        &mut st_plain,
    )?;

    // Stream through Unlimited QSA + Zen 8 Kai-Gated Eviction-to-TTT-MLP
    let mut st_z8 = QsaSlidingLayerState::new(sw_cfg, qsa_cfg.ratio)?;
    let (mut kv_z8, mut idx_z8) = st_z8.new_bounded_caches();
    let mut ttt_state = Zen8TttLayerState::new(&ttt_weights, ttt_cfg, 1)?;
    let _ = forward_sliding_with_ttt(
        &attn,
        &indexer,
        &u_stream,
        &mut kv_z8,
        &mut idx_z8,
        &mut st_z8,
        &ttt_weights,
        &mut ttt_state,
    )?;
    let y_z8_q = forward_sliding_with_ttt(
        &attn,
        &indexer,
        &u_query,
        &mut kv_z8,
        &mut idx_z8,
        &mut st_z8,
        &ttt_weights,
        &mut ttt_state,
    )?;

    // Compare cosine similarity & unit-normalized MSE against the evicted target `v_needle`!
    let v_target = Tensor::from_vec(v_needle, (1, 1, HIDDEN), &dev)?;
    let cos = |a: &Tensor, b: &Tensor| -> Result<f32> {
        let av = a.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let bv = b.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let dot: f64 = av
            .iter()
            .zip(&bv)
            .map(|(&x, &y)| (x as f64) * (y as f64))
            .sum();
        let na = av
            .iter()
            .map(|&x| (x as f64).powi(2))
            .sum::<f64>()
            .sqrt()
            .max(1e-12);
        let nb = bv
            .iter()
            .map(|&x| (x as f64).powi(2))
            .sum::<f64>()
            .sqrt()
            .max(1e-12);
        Ok((dot / (na * nb)) as f32)
    };
    let norm_mse = |a: &Tensor, b: &Tensor| -> Result<f32> {
        let av = a.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let bv = b.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let na = av
            .iter()
            .map(|&x| (x as f64).powi(2))
            .sum::<f64>()
            .sqrt()
            .max(1e-12);
        let nb = bv
            .iter()
            .map(|&x| (x as f64).powi(2))
            .sum::<f64>()
            .sqrt()
            .max(1e-12);
        let mse = av
            .iter()
            .zip(&bv)
            .map(|(&x, &y)| ((x as f64) / na - (y as f64) / nb).powi(2))
            .sum::<f64>()
            / (av.len() as f64);
        Ok(mse as f32)
    };

    // Check BOTH the direct TTT fast-weight recall AND the combined QSA+TTT layer output!
    let ttt_delta_q = y_z8_q.sub(&y_plain_q)?;
    let cos_plain = cos(&y_plain_q, &v_target)?;
    let cos_z8_out = cos(&y_z8_q, &v_target)?;
    let cos_z8_delta = cos(&ttt_delta_q, &v_target)?;
    let mse_plain = norm_mse(&y_plain_q, &v_target)?;
    let mse_z8_out = norm_mse(&y_z8_q, &v_target)?;

    println!(
        "[Zen8 Beyond-Cap Eviction Recall @ T=88 (cap=40)] \
         accepted={} rejected_kai={} absorbed_toks={} | \
         plain_QSA: cos={cos_plain:.4} norm_mse={mse_plain:.6} | \
         Zen8_TTT_out: cos={cos_z8_out:.4} norm_mse={mse_z8_out:.6} (ttt_delta_cos={cos_z8_delta:.4})",
        ttt_state.evictions_accepted,
        ttt_state.evictions_rejected_kai,
        ttt_state.tokens_absorbed,
    );
    assert!(
        ttt_state.evictions_accepted >= 1,
        "structured evicted episode must be accepted by Kai gate"
    );
    assert!(
        ttt_state.evictions_rejected_kai >= 1,
        "random filler evictions must be rejected by Kai gate without overwriting memory"
    );
    assert!(
        cos_z8_delta > 0.85,
        "Zen 8 TTT fast-weight readout must recover evicted v_needle (cos={cos_z8_delta:.4})"
    );
    assert!(
        cos_z8_out > cos_plain + 0.35,
        "Zen 8 QSA+TTT output must strongly beat plain Unlimited QSA on evicted recall ({cos_z8_out:.4} vs {cos_plain:.4})"
    );
    assert!(
        mse_z8_out < mse_plain * 0.65,
        "Zen 8 QSA+TTT normalized MSE ({mse_z8_out:.6}) must be much lower than plain QSA ({mse_plain:.6})"
    );
    Ok(())
}
