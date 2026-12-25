use std::time::Instant;

#[cfg(any(feature = "cuda", feature = "metal"))]
use hanzo_ml::{DType, Device, Result, Tensor};
#[cfg(any(feature = "cuda", feature = "metal"))]
use hanzo_nn::Linear;

#[cfg(any(feature = "cuda", feature = "metal"))]
use super::layers::{BlockConv, CandidateSelector};
use super::proposer::{
    adaptive_plain_decode_label, AdaptiveDFlashGate, AdaptiveDecision, ADAPTIVE_COOLDOWN_SKIP_SEQS,
    ADAPTIVE_COOLDOWN_TRIGGER, ADAPTIVE_PROBE_STEPS, ADAPTIVE_WARMUP_ROUNDS,
};
use std::sync::atomic::Ordering;

#[test]
fn dflash_adaptive_gate_expands_on_high_acceptance_and_retains_seqs() {
    use std::time::Duration;
    let mut gate = AdaptiveDFlashGate::new(16, true);
    let t0 = Instant::now();
    let mut pos = 100usize;

    // First 4 warmup rounds start at bs=8; committing 7 tokens/round at 20ms/round
    // (~2.86 ms/tok) still probes plain decode (15ms/tok), confirms a net speedup,
    // and expands back to checkpoint max_bs=16.
    let mut now = t0;
    for _ in 0..ADAPTIVE_WARMUP_ROUNDS {
        let dec = gate.on_step(1, pos, now);
        assert_eq!(dec, AdaptiveDecision::Draft(8));
        pos += 7;
        now += Duration::from_millis(20);
    }
    for _ in 0..ADAPTIVE_PROBE_STEPS {
        assert_eq!(gate.on_step(1, pos, now), AdaptiveDecision::ProbePlain);
        pos += 1;
        now += Duration::from_millis(15);
    }
    let dec_after = gate.on_step(1, pos, now);
    assert_eq!(dec_after, AdaptiveDecision::Draft(16));
    assert!(!gate.is_paused_for_seq(Some(1)));

    // retain_seqs drops finished sequences cleanly.
    gate.retain_seqs(&[2]);
    assert!(!gate.seqs.contains_key(&1));
}

#[test]
fn dflash_adaptive_gate_high_acceptance_stands_down_when_slower_than_plain() {
    use std::time::Duration;
    let mut gate = AdaptiveDFlashGate::new_for_device(8, true, false);
    let mut now = Instant::now();
    let mut pos = 100usize;

    // High acceptance (7.75 tok/round) at 2154ms/round (~277.9 ms/tok) vs 34ms/tok plain
    // must NOT lock active; PlainProbe catches the slowdown and stands down.
    for c in [8usize, 8, 8, 7] {
        assert_eq!(gate.on_step(3, pos, now), AdaptiveDecision::Draft(8));
        pos += c;
        now += Duration::from_millis(2154);
    }
    for _ in 0..ADAPTIVE_PROBE_STEPS {
        assert_eq!(gate.on_step(3, pos, now), AdaptiveDecision::ProbePlain);
        pos += 1;
        now += Duration::from_millis(34);
    }
    assert_eq!(gate.on_step(3, pos, now), AdaptiveDecision::Paused);
    assert!(gate.is_paused_for_seq(Some(3)));
    assert!(gate
        .stand_down_reason(3)
        .is_some_and(|r| r.starts_with("slower_than_plain_probe(")));
}

#[test]
fn dflash_adaptive_gate_probes_borderline_and_stands_down_when_slower() {
    use std::time::Duration;
    let mut gate = AdaptiveDFlashGate::new(16, true);
    let t0 = Instant::now();
    let mut now = t0;
    let mut pos = 100usize;

    // Seq 1: borderline 3.25 commit/round at 110ms/round (~33.85 ms/tok),
    // plain m=1 probe takes 32ms (est CUDA-graph = 27.2 ms/tok, non-CUDA = 32.0 ms/tok)
    // -> stands down on both CUDA and non-CUDA builds.
    let commits = [3, 4, 3, 3];
    for c in commits {
        assert_eq!(gate.on_step(1, pos, now), AdaptiveDecision::Draft(8));
        pos += c;
        now += Duration::from_millis(110);
    }
    for _ in 0..ADAPTIVE_PROBE_STEPS {
        assert_eq!(gate.on_step(1, pos, now), AdaptiveDecision::ProbePlain);
        assert!(!gate.is_paused_for_seq(Some(1)));
        pos += 1;
        now += Duration::from_millis(32);
    }
    assert_eq!(gate.on_step(1, pos, now), AdaptiveDecision::Paused);
    assert!(gate.is_paused_for_seq(Some(1)));
    assert!(gate
        .stand_down_reason(1)
        .is_some_and(|r| r.starts_with("slower_than_plain_probe(")));

    // Seq 2: same 3.25 commit/round at 90ms/round (~27.7 ms/tok),
    // plain m=1 probe takes 125ms (est = 106.25 ms/tok CUDA, 125ms non-CUDA) -> stays active.
    pos = 500;
    for c in commits {
        assert_eq!(gate.on_step(2, pos, now), AdaptiveDecision::Draft(8));
        pos += c;
        now += Duration::from_millis(90);
    }
    for _ in 0..ADAPTIVE_PROBE_STEPS {
        assert_eq!(gate.on_step(2, pos, now), AdaptiveDecision::ProbePlain);
        pos += 1;
        now += Duration::from_millis(125);
    }
    assert_eq!(gate.on_step(2, pos, now), AdaptiveDecision::Draft(8));
    assert!(!gate.is_paused_for_seq(Some(2)));
    assert_eq!(gate.stand_down_reason(2), None);
    assert!(gate.is_paused_for_seq(Some(1)));

    // Seq 3: 34ms plain probe sits in the CUDA-graph discount window (34 * 0.85 = 28.9ms <= 33.85ms
    // on CUDA -> Paused; 34.0ms > 33.85ms without CUDA graph discount -> stays active).
    pos = 900;
    for c in commits {
        assert_eq!(gate.on_step(3, pos, now), AdaptiveDecision::Draft(8));
        pos += c;
        now += Duration::from_millis(110);
    }
    for _ in 0..ADAPTIVE_PROBE_STEPS {
        assert_eq!(gate.on_step(3, pos, now), AdaptiveDecision::ProbePlain);
        pos += 1;
        now += Duration::from_millis(34);
    }
    let expected_seq3 = if cfg!(feature = "cuda") {
        AdaptiveDecision::Paused
    } else {
        AdaptiveDecision::Draft(8)
    };
    assert_eq!(gate.on_step(3, pos, now), expected_seq3);
}

#[test]
fn dflash_adaptive_gate_immediately_stands_down_on_collapsing_acceptance() {
    use std::time::Duration;
    let mut gate = AdaptiveDFlashGate::new(16, true);
    let mut now = Instant::now();
    let mut pos = 50usize;

    for _ in 0..ADAPTIVE_WARMUP_ROUNDS {
        assert_eq!(gate.on_step(7, pos, now), AdaptiveDecision::Draft(8));
        pos += 1; // 0 drafts accepted
        now += Duration::from_millis(40);
    }
    assert_eq!(gate.on_step(7, pos, now), AdaptiveDecision::Paused);
    assert!(gate.is_paused_for_seq(Some(7)));
    assert!(gate
        .stand_down_reason(7)
        .is_some_and(|r| r.starts_with("warmup_low_commit(")));
}

#[test]
fn dflash_adaptive_gate_consecutive_stand_downs_trigger_cooldown_reprobe_and_reset() {
    use std::time::Duration;

    // Helper: drive a sequence through warmup + plain probe where spec (29ms/tok)
    // is slower than plain (15ms/tok) so it stands down.
    let drive_slow_stand_down =
        |gate: &mut AdaptiveDFlashGate, seq_id: usize, now: &mut Instant| {
            let mut pos = 100usize;
            for c in [3usize, 4, 3, 3] {
                assert_eq!(gate.on_step(seq_id, pos, *now), AdaptiveDecision::Draft(8));
                pos += c;
                *now += Duration::from_millis(95); // ~29 ms/tok
            }
            for _ in 0..ADAPTIVE_PROBE_STEPS {
                assert_eq!(
                    gate.on_step(seq_id, pos, *now),
                    AdaptiveDecision::ProbePlain
                );
                pos += 1;
                *now += Duration::from_millis(15); // 15 ms/tok plain
            }
            assert_eq!(gate.on_step(seq_id, pos, *now), AdaptiveDecision::Paused);
            assert!(gate.is_paused_for_seq(Some(seq_id)));
        };

    // Helper: drive a sequence through warmup + plain probe where spec beats plain.
    let drive_fast_active = |gate: &mut AdaptiveDFlashGate, seq_id: usize, now: &mut Instant| {
        let mut pos = 100usize;
        for c in [3usize, 4, 3, 3] {
            assert_eq!(gate.on_step(seq_id, pos, *now), AdaptiveDecision::Draft(8));
            pos += c;
            *now += Duration::from_millis(60); // ~18.5 ms/tok
        }
        for _ in 0..ADAPTIVE_PROBE_STEPS {
            assert_eq!(
                gate.on_step(seq_id, pos, *now),
                AdaptiveDecision::ProbePlain
            );
            pos += 1;
            *now += Duration::from_millis(45); // 45 ms/tok plain
        }
        assert_eq!(gate.on_step(seq_id, pos, *now), AdaptiveDecision::Draft(8));
        assert!(!gate.is_paused_for_seq(Some(seq_id)));
    };

    assert_eq!(adaptive_plain_decode_label(true), "CUDA-graph decode");
    assert_eq!(adaptive_plain_decode_label(false), "plain decode");

    let mut gate = AdaptiveDFlashGate::new_for_device(16, true, false);
    let mut now = Instant::now();

    // 1. Two slow stand-downs do not yet trigger cooldown.
    drive_slow_stand_down(&mut gate, 1, &mut now);
    assert_eq!(gate.consecutive_stand_downs.load(Ordering::Acquire), 1);
    assert_eq!(gate.cooldown_skip_remaining.load(Ordering::Acquire), 0);
    assert!(!gate.is_paused_for_seq(Some(2)));

    drive_slow_stand_down(&mut gate, 2, &mut now);
    assert_eq!(gate.consecutive_stand_downs.load(Ordering::Acquire), 2);
    assert_eq!(gate.cooldown_skip_remaining.load(Ordering::Acquire), 0);
    assert!(!gate.is_paused_for_seq(Some(3)));

    // 2. Third consecutive stand-down triggers cooldown for ADAPTIVE_COOLDOWN_SKIP_SEQS (32).
    drive_slow_stand_down(&mut gate, 3, &mut now);
    assert_eq!(
        gate.consecutive_stand_downs.load(Ordering::Acquire),
        ADAPTIVE_COOLDOWN_TRIGGER
    );
    assert_eq!(
        gate.cooldown_skip_remaining.load(Ordering::Acquire),
        ADAPTIVE_COOLDOWN_SKIP_SEQS
    );
    assert!(gate.is_globally_in_cooldown());

    // 3. Next 32 sequences skip probing immediately with 0 draft rounds; multiple decode
    //    steps on the same skipped sequence only consume 1 cooldown slot.
    for offset in 0..ADAPTIVE_COOLDOWN_SKIP_SEQS {
        let seq_id = 100 + offset;
        assert!(gate.is_paused_for_seq(Some(seq_id)));
        assert_eq!(gate.on_step(seq_id, 50, now), AdaptiveDecision::Paused);
        assert_eq!(gate.on_step(seq_id, 51, now), AdaptiveDecision::Paused);
        assert_eq!(gate.on_step(seq_id, 52, now), AdaptiveDecision::Paused);
        assert!(gate
            .stand_down_reason(seq_id)
            .is_some_and(|r| r.starts_with("cooldown_skip(")));
        assert_eq!(
            gate.cooldown_skip_remaining.load(Ordering::Acquire),
            ADAPTIVE_COOLDOWN_SKIP_SEQS - 1 - offset
        );
        gate.retain_seqs(&[]);
    }
    assert_eq!(gate.cooldown_skip_remaining.load(Ordering::Acquire), 0);
    assert!(!gate.is_globally_in_cooldown());

    // 4. Re-probe fires on the 33rd sequence; if it still stands down, cooldown re-arms
    //    immediately after just that 1 probe sequence.
    let reprobe_fail_id = 200;
    assert!(!gate.is_paused_for_seq(Some(reprobe_fail_id)));
    drive_slow_stand_down(&mut gate, reprobe_fail_id, &mut now);
    assert_eq!(
        gate.cooldown_skip_remaining.load(Ordering::Acquire),
        ADAPTIVE_COOLDOWN_SKIP_SEQS
    );
    gate.retain_seqs(&[]);

    // Drain the re-armed cooldown window.
    for offset in 0..ADAPTIVE_COOLDOWN_SKIP_SEQS {
        let seq_id = 300 + offset;
        assert_eq!(gate.on_step(seq_id, 50, now), AdaptiveDecision::Paused);
        gate.retain_seqs(&[]);
    }
    assert_eq!(gate.cooldown_skip_remaining.load(Ordering::Acquire), 0);

    // 5. Re-probe succeeds (fast speculative sequence) -> resets consecutive stand-downs
    //    and cooldown completely!
    let reprobe_ok_id = 400;
    assert!(!gate.is_paused_for_seq(Some(reprobe_ok_id)));
    drive_fast_active(&mut gate, reprobe_ok_id, &mut now);
    assert_eq!(gate.consecutive_stand_downs.load(Ordering::Acquire), 0);
    assert_eq!(gate.cooldown_skip_remaining.load(Ordering::Acquire), 0);
    assert!(!gate.is_globally_in_cooldown());

    // Subsequent slow sequence only increments counter to 1 (does not re-arm cooldown).
    drive_slow_stand_down(&mut gate, 401, &mut now);
    assert_eq!(gate.consecutive_stand_downs.load(Ordering::Acquire), 1);
    assert_eq!(gate.cooldown_skip_remaining.load(Ordering::Acquire), 0);
    assert!(!gate.is_paused_for_seq(Some(402)));

    // A high-acceptance warmup sequence mid-streak that beats PlainProbe also resets consecutive stand-downs.
    drive_slow_stand_down(&mut gate, 402, &mut now);
    assert_eq!(gate.consecutive_stand_downs.load(Ordering::Acquire), 2);
    let mut pos = 100usize;
    for _ in 0..ADAPTIVE_WARMUP_ROUNDS {
        assert_eq!(gate.on_step(403, pos, now), AdaptiveDecision::Draft(8));
        pos += 7;
        now += Duration::from_millis(20);
    }
    for _ in 0..ADAPTIVE_PROBE_STEPS {
        assert_eq!(gate.on_step(403, pos, now), AdaptiveDecision::ProbePlain);
        pos += 1;
        now += Duration::from_millis(15);
    }
    assert_eq!(gate.on_step(403, pos, now), AdaptiveDecision::Draft(16));
    assert_eq!(gate.consecutive_stand_downs.load(Ordering::Acquire), 0);
    assert_eq!(gate.cooldown_skip_remaining.load(Ordering::Acquire), 0);
}

#[cfg(feature = "cuda")]
#[test]
fn dflash2_cuda_block_conv_and_residual_match_cpu() -> Result<()> {
    let Ok(cuda_dev) = Device::new_cuda(0) else {
        return Ok(());
    };
    let cpu = Device::Cpu;
    let (slots, hidden, kernel, group_size) = (16usize, 256usize, 2usize, 16usize);
    let groups = hidden / group_size;

    let base_v: Vec<f32> = (0..(2 * kernel * hidden))
        .map(|i| ((i as f32) * 0.031 - 0.5).sin() * 0.5)
        .collect();
    let proj_v: Vec<f32> = (0..(2 * kernel * groups * hidden))
        .map(|i| ((i as f32) * 0.017 + 0.2).cos() * 0.005)
        .collect();
    let x_v: Vec<f32> = (0..(slots * hidden))
        .map(|i| ((i as f32) * 0.023 - 0.8).sin())
        .collect();
    let res_v: Vec<f32> = (0..(slots * hidden))
        .map(|i| ((i as f32) * 0.011 + 0.4).cos() * 0.7)
        .collect();

    let cpu_f32 = BlockConv {
        base_kernel: Tensor::from_vec(base_v.clone(), (2, kernel, hidden), &cpu)?,
        kernel_projection: Linear::new(
            Tensor::from_vec(proj_v.clone(), (2 * kernel * groups, hidden), &cpu)?,
            None,
        ),
        kernel_size: kernel,
        group_size,
        groups,
    };
    let x_cpu_f32 = Tensor::from_vec(x_v.clone(), (slots, hidden), &cpu)?;
    let res_cpu_f32 = Tensor::from_vec(res_v.clone(), (slots, hidden), &cpu)?;
    let (pre_ref_f32, taps_ref_f32) = cpu_f32.prepare(&x_cpu_f32)?;
    let fin_ref_f32 = cpu_f32.finish_residual(&pre_ref_f32, &taps_ref_f32, &res_cpu_f32)?;

    for dt in [DType::F32, DType::F16, DType::BF16] {
        let kernel_tol = match dt {
            DType::F32 => 1e-6,
            DType::F16 => 2e-3,
            DType::BF16 => 2e-2,
            _ => unreachable!(),
        };
        let e2e_tol = match dt {
            DType::F32 => 1e-4,
            DType::F16 => 5e-3,
            DType::BF16 => 4e-2,
            _ => unreachable!(),
        };
        let cuda_conv = BlockConv {
            base_kernel: Tensor::from_vec(base_v.clone(), (2, kernel, hidden), &cuda_dev)?
                .to_dtype(dt)?,
            kernel_projection: Linear::new(
                Tensor::from_vec(proj_v.clone(), (2 * kernel * groups, hidden), &cuda_dev)?
                    .to_dtype(dt)?,
                None,
            ),
            kernel_size: kernel,
            group_size,
            groups,
        };

        let x_cuda = Tensor::from_vec(x_v.clone(), (slots, hidden), &cuda_dev)?.to_dtype(dt)?;
        let res_cuda = Tensor::from_vec(res_v.clone(), (slots, hidden), &cuda_dev)?.to_dtype(dt)?;

        let taps_exact_cuda = taps_ref_f32.to_dtype(dt)?.to_device(&cuda_dev)?;
        let pre_exact_cuda = cuda_conv.convolve(&x_cuda, &taps_exact_cuda, 0, None)?;
        let fin_exact_cuda =
            cuda_conv.convolve(&pre_exact_cuda, &taps_exact_cuda, 1, Some(&res_cuda))?;
        let pre_exact_diff = (&pre_exact_cuda.to_device(&cpu)?.to_dtype(DType::F32)?
            - &pre_ref_f32)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        let fin_exact_diff = (&fin_exact_cuda.to_device(&cpu)?.to_dtype(DType::F32)?
            - &fin_ref_f32)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            pre_exact_diff <= kernel_tol && fin_exact_diff <= kernel_tol,
            "dflash2_block_conv kernel mismatch dt={dt:?}: pre={pre_exact_diff} fin={fin_exact_diff}"
        );

        let (pre_cuda, taps_cuda) = cuda_conv.prepare(&x_cuda)?;
        let fin_cuda = cuda_conv.finish_residual(&pre_cuda, &taps_cuda, &res_cuda)?;

        let pre_diff = (&pre_cuda.to_device(&cpu)?.to_dtype(DType::F32)? - &pre_ref_f32)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        let fin_diff = (&fin_cuda.to_device(&cpu)?.to_dtype(DType::F32)? - &fin_ref_f32)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            pre_diff <= e2e_tol && fin_diff <= e2e_tol,
            "dflash2_block_conv e2e mismatch dt={dt:?}: pre={pre_diff} fin={fin_diff}"
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn dflash2_cuda_topk_and_greedy_walk_match_cpu() -> Result<()> {
    let Ok(cuda_dev) = Device::new_cuda(0) else {
        return Ok(());
    };
    let cpu = Device::Cpu;
    let (rows, vocab, k) = (8usize, 4096usize, 64usize);
    let mut logits_v: Vec<f32> = (0..(rows * vocab))
        .map(|i| ((i as f32) * 0.137 - 2.3).sin() * 5.0)
        .collect();
    logits_v[5] = 100.0;
    logits_v[19] = 100.0;
    logits_v[777] = f32::NAN;
    logits_v[vocab + 12] = f32::NEG_INFINITY;

    let logits_cuda = Tensor::from_vec(logits_v.clone(), (rows, vocab), &cuda_dev)?;
    let (vals_cuda, ids_cuda) = hanzo_ml::dflash2_qsa::try_dflash2_topk(&logits_cuda, k)?
        .expect("canonical DSL dflash2_topk available on CUDA");
    let got_vals = vals_cuda.to_vec2::<f32>()?;
    let got_ids = ids_cuda.to_vec2::<u32>()?;
    for r in 0..rows {
        let (want_ids, want_vals) = top_k_of(&logits_v[r * vocab..(r + 1) * vocab], k);
        assert_eq!(got_ids[r], want_ids, "topk ids mismatch at row {r}");
        for j in 0..k {
            assert!(
                (got_vals[r][j] - want_vals[j]).abs() < 1e-6,
                "topk val mismatch at ({r}, {j})"
            );
        }
    }

    let (slots, hidden, rank, top_k) = (15usize, 64usize, 128usize, 32usize);
    let w_h: Vec<f32> = (0..(rank * hidden))
        .map(|i| ((i as f32) * 0.029).sin() * 0.2)
        .collect();
    let pred_v: Vec<f32> = (0..(vocab * rank))
        .map(|i| ((i as f32) * 0.017 - 0.3).cos() * 0.3)
        .collect();
    let succ_v: Vec<f32> = (0..(vocab * rank))
        .map(|i| ((i as f32) * 0.023 + 0.1).sin() * 0.3)
        .collect();
    let hid_v: Vec<f32> = (0..(slots * hidden))
        .map(|i| ((i as f32) * 0.041).cos())
        .collect();
    let walk_logits_v: Vec<f32> = (0..(slots * vocab))
        .map(|i| ((i as f32) * 0.071 - 1.1).sin() * 2.0)
        .collect();

    let sel_cpu = CandidateSelector {
        hidden_projection: Linear::new(Tensor::from_vec(w_h.clone(), (rank, hidden), &cpu)?, None),
        predecessor_codebook: Tensor::from_vec(pred_v.clone(), (vocab, rank), &cpu)?,
        successor_codebook: Tensor::from_vec(succ_v.clone(), (vocab, rank), &cpu)?,
        top_k,
    };
    let sel_cuda = CandidateSelector {
        hidden_projection: Linear::new(Tensor::from_vec(w_h, (rank, hidden), &cuda_dev)?, None),
        predecessor_codebook: Tensor::from_vec(pred_v, (vocab, rank), &cuda_dev)?,
        successor_codebook: Tensor::from_vec(succ_v, (vocab, rank), &cuda_dev)?,
        top_k,
    };

    let (want_toks, _) = sel_cpu.walk_inner(
        &Tensor::from_vec(hid_v.clone(), (slots, hidden), &cpu)?,
        &Tensor::from_vec(walk_logits_v.clone(), (slots, vocab), &cpu)?,
        42,
        0.0,
        false,
    )?;
    let (got_toks, got_logits) = sel_cuda.walk_inner(
        &Tensor::from_vec(hid_v, (slots, hidden), &cuda_dev)?,
        &Tensor::from_vec(walk_logits_v, (slots, vocab), &cuda_dev)?,
        42,
        0.0,
        false,
    )?;
    assert!(got_logits.is_none());
    assert_eq!(
        got_toks, want_toks,
        "CUDA greedy walk tokens mismatch vs CPU"
    );
    Ok(())
}

#[cfg(feature = "metal")]
#[test]
fn dflash2_metal_block_conv_topk_and_walk_match_cpu() -> Result<()> {
    let Ok(metal) = Device::new_metal(0) else {
        return Ok(());
    };
    let cpu = Device::Cpu;
    let (slots, hidden, kernel, group_size) = (7usize, 256usize, 2usize, 16usize);
    let groups = hidden / group_size;

    let x_v: Vec<f32> = (0..slots * hidden)
        .map(|i| (((i * 19 + 3) % 71) as f32 - 35.0) * 0.03)
        .collect();
    let dyn_v: Vec<f32> = (0..slots * 2 * kernel * groups)
        .map(|i| (((i * 13 + 7) % 53) as f32 - 26.0) * 0.02)
        .collect();
    let base_v: Vec<f32> = (0..2 * kernel * hidden)
        .map(|i| (((i * 23 + 11) % 67) as f32 - 33.0) * 0.02)
        .collect();
    let res_v: Vec<f32> = (0..slots * hidden)
        .map(|i| (((i * 31 + 5) % 59) as f32 - 29.0) * 0.02)
        .collect();

    for dt in [DType::F32, DType::BF16, DType::F16] {
        let tol = if dt == DType::F32 { 1e-4 } else { 2e-2 };
        let x_c = Tensor::from_vec(x_v.clone(), (slots, hidden), &cpu)?.to_dtype(dt)?;
        let d_c =
            Tensor::from_vec(dyn_v.clone(), (slots, 2, kernel, groups), &cpu)?.to_dtype(dt)?;
        let b_c = Tensor::from_vec(base_v.clone(), (2, kernel, hidden), &cpu)?.to_dtype(dt)?;
        let r_c = Tensor::from_vec(res_v.clone(), (slots, hidden), &cpu)?.to_dtype(dt)?;

        let conv_c = BlockConv {
            kernel_projection: Linear::new(Tensor::zeros((1, 1), dt, &cpu)?, None),
            base_kernel: b_c.clone(),
            kernel_size: kernel,
            group_size,
            groups,
        };
        let want_pre = conv_c.convolve(&x_c, &d_c, 0, None)?.to_dtype(DType::F32)?;
        let want_fin = conv_c
            .finish_residual(&x_c, &d_c, &r_c)?
            .to_dtype(DType::F32)?;

        let x_m = x_c.to_device(&metal)?;
        let d_m = d_c.to_device(&metal)?;
        let b_m = b_c.to_device(&metal)?;
        let r_m = r_c.to_device(&metal)?;

        let conv_m = BlockConv {
            kernel_projection: Linear::new(Tensor::zeros((1, 1), dt, &metal)?, None),
            base_kernel: b_m,
            kernel_size: kernel,
            group_size,
            groups,
        };
        let got_pre = conv_m
            .convolve(&x_m, &d_m, 0, None)?
            .to_device(&cpu)?
            .to_dtype(DType::F32)?;
        let got_fin = conv_m
            .finish_residual(&x_m, &d_m, &r_m)?
            .to_device(&cpu)?
            .to_dtype(DType::F32)?;

        let pre_diff = (&want_pre - &got_pre)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        let fin_diff = (&want_fin - &got_fin)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            pre_diff <= tol && fin_diff <= tol,
            "Metal block_conv mismatch dt={dt:?}: pre={pre_diff} fin={fin_diff}"
        );
    }

    // Top-k + greedy walk match CPU at realistic vocab/rank dimensions.
    let (vocab, rank, top_k) = (4096usize, 64usize, 16usize);
    let logits_v: Vec<f32> = (0..slots * vocab)
        .map(|i| (((i * 41 + 17) % 1009) as f32 - 504.0) * 0.01)
        .collect();
    let w_h: Vec<f32> = (0..rank * hidden)
        .map(|i| (((i * 17 + 3) % 83) as f32 - 41.0) * 0.01)
        .collect();
    let pred_v: Vec<f32> = (0..vocab * rank)
        .map(|i| (((i * 29 + 11) % 73) as f32 - 36.0) * 0.01)
        .collect();
    let succ_v: Vec<f32> = (0..vocab * rank)
        .map(|i| (((i * 37 + 19) % 79) as f32 - 39.0) * 0.01)
        .collect();
    let hid_v: Vec<f32> = (0..slots * hidden)
        .map(|i| (((i * 43 + 5) % 89) as f32 - 44.0) * 0.02)
        .collect();

    let sel_cpu = CandidateSelector {
        hidden_projection: Linear::new(Tensor::from_vec(w_h.clone(), (rank, hidden), &cpu)?, None),
        predecessor_codebook: Tensor::from_vec(pred_v.clone(), (vocab, rank), &cpu)?,
        successor_codebook: Tensor::from_vec(succ_v.clone(), (vocab, rank), &cpu)?,
        top_k,
    };
    let sel_metal = CandidateSelector {
        hidden_projection: Linear::new(Tensor::from_vec(w_h, (rank, hidden), &metal)?, None),
        predecessor_codebook: Tensor::from_vec(pred_v, (vocab, rank), &metal)?,
        successor_codebook: Tensor::from_vec(succ_v, (vocab, rank), &metal)?,
        top_k,
    };
    let (want_toks, _) = sel_cpu.walk_inner(
        &Tensor::from_vec(hid_v.clone(), (slots, hidden), &cpu)?,
        &Tensor::from_vec(logits_v.clone(), (slots, vocab), &cpu)?,
        42,
        0.0,
        false,
    )?;
    let (got_toks, got_logits) = sel_metal.walk_inner(
        &Tensor::from_vec(hid_v, (slots, hidden), &metal)?,
        &Tensor::from_vec(logits_v, (slots, vocab), &metal)?,
        42,
        0.0,
        false,
    )?;
    assert!(got_logits.is_none());
    assert_eq!(got_toks, want_toks, "Metal greedy walk mismatch vs CPU");
    Ok(())
}
