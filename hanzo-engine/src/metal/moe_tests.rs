use super::*;

/// Deterministic PRNG so every CPU numerical test is 100% reproducible.
struct Lcg(u64);

impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 32) as u32
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u32() >> 8) as f32 / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }

    fn vec_f32(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_f32(scale)).collect()
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// Completely independent naive dense FP64-accumulated MoE reference loop.
#[allow(clippy::too_many_arguments)]
fn naive_dense_moe(
    x: &[f32],
    gate_w: &[f32],
    up_w: &[f32],
    down_w: &[f32],
    topk_ids: &[u32],
    topk_weights: &[f32],
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_dim: usize,
    inter_dim: usize,
    swiglu_limit: Option<f32>,
) -> Vec<f32> {
    let mut out = vec![0.0f32; num_tokens * hidden_dim];
    for tok in 0..num_tokens {
        let mut acc = vec![0.0f64; hidden_dim];
        for slot in 0..top_k {
            let e = topk_ids[tok * top_k + slot] as usize;
            let rw = f64::from(topk_weights[tok * top_k + slot]);
            if e >= num_experts || rw == 0.0 {
                continue;
            }
            let mut inter = vec![0.0f64; inter_dim];
            for i in 0..inter_dim {
                let mut g = 0.0f64;
                let mut u = 0.0f64;
                for h in 0..hidden_dim {
                    let xv = f64::from(x[tok * hidden_dim + h]);
                    g += xv * f64::from(gate_w[(e * inter_dim + i) * hidden_dim + h]);
                    u += xv * f64::from(up_w[(e * inter_dim + i) * hidden_dim + h]);
                }
                if let Some(lim) = swiglu_limit {
                    let lim64 = f64::from(lim);
                    g = g.min(lim64);
                    u = u.clamp(-lim64, lim64);
                }
                inter[i] = (g / (1.0 + (-g).exp())) * u;
            }
            for h in 0..hidden_dim {
                let mut d = 0.0f64;
                for i in 0..inter_dim {
                    d += inter[i] * f64::from(down_w[(e * hidden_dim + h) * inter_dim + i]);
                }
                acc[h] += rw * d;
            }
        }
        for h in 0..hidden_dim {
            #[allow(clippy::cast_possible_truncation)]
            {
                out[tok * hidden_dim + h] = acc[h] as f32;
            }
        }
    }
    out
}

#[test]
fn test_config_validation_and_zen7_default() {
    let zen7 = MetalIndexedMoeConfig::zen7_default();
    assert_eq!(zen7.num_experts, 256);
    assert_eq!(zen7.top_k, 8);
    assert_eq!(zen7.hidden_dim, 2048);
    assert_eq!(zen7.intermediate_dim, 512);
    assert_eq!(zen7.q4_group_size, 64);
    assert!(zen7.validate().is_ok());
    assert!(zen7.validate_q4().is_ok());

    // Invalid geometries must be rejected cleanly.
    assert!(MetalIndexedMoeConfig::new(0, 8, 64, 64).validate().is_err());
    assert!(MetalIndexedMoeConfig::new(8, 0, 64, 64).validate().is_err());
    assert!(MetalIndexedMoeConfig::new(4, 8, 64, 64).validate().is_err());
    assert!(MetalIndexedMoeConfig::new(8, 2, 0, 64).validate().is_err());
    assert!(MetalIndexedMoeConfig::new(8, 2, 64, 0).validate().is_err());
    assert!(zen7.with_swiglu_limit(Some(0.0)).validate().is_err());
    assert!(zen7.with_swiglu_limit(Some(-1.0)).validate().is_err());
    assert!(zen7.with_swiglu_limit(Some(f32::NAN)).validate().is_err());
    assert!(zen7.with_swiglu_limit(Some(7.0)).validate().is_ok());

    // Q4 validation rejects non-64 group size or unaligned hidden/inter dims.
    assert!(zen7.with_q4_group_size(32).validate_q4().is_err());
    assert!(MetalIndexedMoeConfig::new(16, 4, 96, 64)
        .validate_q4()
        .is_err());
    assert!(MetalIndexedMoeConfig::new(16, 4, 64, 80)
        .validate_q4()
        .is_err());
}

#[test]
fn test_embedded_msl_contains_all_kernel_entrypoints() {
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        for sym in [
            MetalIndexedMoeDispatch::gemv_kernel_name(dtype).unwrap(),
            MetalIndexedMoeDispatch::swiglu_act_kernel_name(dtype).unwrap(),
            MetalIndexedMoeDispatch::swiglu_combine_kernel_name(dtype).unwrap(),
            MetalIndexedMoeDispatch::q4_group64_kernel_name(dtype).unwrap(),
        ] {
            let needle = format!("void {sym}(");
            assert!(
                METAL_INDEXED_MOE_SOURCE.contains(&needle),
                "missing MSL kernel symbol `{sym}` in indexed_moe.metal"
            );
        }
    }
    assert!(MetalIndexedMoeDispatch::gemv_kernel_name(DType::U32).is_none());
    assert!(MetalIndexedMoeDispatch::q4_group64_kernel_name(DType::U8).is_none());
}

#[test]
fn test_dispatch_grid_sizing_zen7_decode_and_batched() {
    let zen7 = MetalIndexedMoeConfig::zen7_default();
    let dispatch = MetalIndexedMoeDispatch::new(zen7).unwrap();
    assert_eq!(dispatch.config(), &zen7);

    // Decode M=1, top_k=8, inter=512 -> 512/4 = 128 threadgroups along X.
    let g_gate = MetalIndexedMoeDispatch::gemv_dispatch_grid(1, 8, 512).unwrap();
    assert_eq!(g_gate.grid, (128, 8, 1));
    assert_eq!(g_gate.threadgroup, (32, 4, 1));
    assert_eq!(
        MetalIndexedMoeDispatch::q4_group64_dispatch_grid(1, 8, 512).unwrap(),
        g_gate
    );

    // Non-multiple-of-4 output dimension rounds up cleanly.
    let g_odd = MetalIndexedMoeDispatch::gemv_dispatch_grid(3, 8, 513).unwrap();
    assert_eq!(g_odd.grid, (129, 8, 3));
    assert_eq!(g_odd.threadgroup, (32, 4, 1));

    // Combine grid: M=16, hidden=2048 -> 2048/256 = 8 threadgroups x 16 tokens.
    let g_comb = MetalIndexedMoeDispatch::swiglu_combine_dispatch_grid(16, 2048).unwrap();
    assert_eq!(g_comb.grid, (8, 16, 1));
    assert_eq!(g_comb.threadgroup, (256, 1, 1));

    // Zero dimensions rejected.
    assert!(MetalIndexedMoeDispatch::gemv_dispatch_grid(0, 8, 512).is_err());
    assert!(MetalIndexedMoeDispatch::swiglu_act_dispatch_grid(1, 0, 512).is_err());
    assert!(MetalIndexedMoeDispatch::swiglu_combine_dispatch_grid(1, 0).is_err());
}

#[test]
fn test_zen7_256_expert_topk8_decode_parity_vs_naive_dense() {
    let mut rng = Lcg(0x7E27_0256);
    let cfg = MetalIndexedMoeConfig::new(256, 8, 64, 32);
    let num_tokens = 1;

    let x = rng.vec_f32(num_tokens * cfg.hidden_dim, 0.5);
    let gate_w = rng.vec_f32(cfg.num_experts * cfg.intermediate_dim * cfg.hidden_dim, 0.2);
    let up_w = rng.vec_f32(cfg.num_experts * cfg.intermediate_dim * cfg.hidden_dim, 0.2);
    let down_w = rng.vec_f32(cfg.num_experts * cfg.hidden_dim * cfg.intermediate_dim, 0.2);

    // Spread routes across the entire 0..255 expert table including edge indices 0 and 255.
    let topk_ids = vec![0u32, 17, 63, 128, 179, 211, 240, 255];
    let raw_w = [0.22f32, 0.18, 0.15, 0.13, 0.11, 0.09, 0.07, 0.05];
    let topk_weights = raw_w.to_vec();

    let got = cpu_indexed_moe_reference(
        &cfg,
        &x,
        &gate_w,
        &up_w,
        &down_w,
        &topk_ids,
        &topk_weights,
        num_tokens,
    )
    .unwrap();
    let want = naive_dense_moe(
        &x,
        &gate_w,
        &up_w,
        &down_w,
        &topk_ids,
        &topk_weights,
        num_tokens,
        cfg.num_experts,
        cfg.top_k,
        cfg.hidden_dim,
        cfg.intermediate_dim,
        cfg.swiglu_limit,
    );

    let err = max_abs_diff(&got, &want);
    assert!(err < 1e-5, "Zen 7 256-expert top_k=8 parity error {err}");
}

#[test]
fn test_batched_prefill_multi_token_routing_parity() {
    let mut rng = Lcg(42);
    // Non-multiple-of-4 dimensions test the scalar tail path contract too.
    let cfg = MetalIndexedMoeConfig::new(32, 4, 19, 13);
    let num_tokens = 5;

    let x = rng.vec_f32(num_tokens * cfg.hidden_dim, 0.6);
    let gate_w = rng.vec_f32(
        cfg.num_experts * cfg.intermediate_dim * cfg.hidden_dim,
        0.25,
    );
    let up_w = rng.vec_f32(
        cfg.num_experts * cfg.intermediate_dim * cfg.hidden_dim,
        0.25,
    );
    let down_w = rng.vec_f32(
        cfg.num_experts * cfg.hidden_dim * cfg.intermediate_dim,
        0.25,
    );
    let topk_ids = vec![
        0, 5, 11, 31, // tok 0
        3, 7, 15, 29, // tok 1
        1, 2, 16, 17, // tok 2
        8, 9, 24, 25, // tok 3
        4, 12, 20, 28, // tok 4
    ];
    let topk_weights = vec![
        0.4, 0.3, 0.2, 0.1, // tok 0
        0.25, 0.25, 0.25, 0.25, // tok 1
        0.5, 0.2, 0.2, 0.1, // tok 2
        0.1, 0.2, 0.3, 0.4, // tok 3
        0.7, 0.1, 0.1, 0.1, // tok 4
    ];

    let got = cpu_indexed_moe_reference(
        &cfg,
        &x,
        &gate_w,
        &up_w,
        &down_w,
        &topk_ids,
        &topk_weights,
        num_tokens,
    )
    .unwrap();
    let want = naive_dense_moe(
        &x,
        &gate_w,
        &up_w,
        &down_w,
        &topk_ids,
        &topk_weights,
        num_tokens,
        cfg.num_experts,
        cfg.top_k,
        cfg.hidden_dim,
        cfg.intermediate_dim,
        None,
    );

    let err = max_abs_diff(&got, &want);
    assert!(err < 1e-5, "batched multi-token parity error {err}");
}

#[test]
fn test_swiglu_combine_fusion_parity_with_and_without_clamp() {
    let mut rng = Lcg(99);
    let num_tokens = 3;
    let top_k = 8;
    let dim = 24;
    let gate = rng.vec_f32(num_tokens * top_k * dim, 4.0);
    let up = rng.vec_f32(num_tokens * top_k * dim, 4.0);
    let topk_weights = rng.vec_f32(num_tokens * top_k, 0.5);

    for limit in [None, Some(1.5f32)] {
        let fused = cpu_indexed_moe_swiglu_combine_reference(
            &gate,
            &up,
            &topk_weights,
            num_tokens,
            top_k,
            dim,
            true,
            limit,
        )
        .unwrap();

        // Reference: two-step activate then weighted sum.
        let activated: Vec<f32> = gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| swiglu_elem_f32(g, u, limit))
            .collect();
        let two_step = cpu_indexed_moe_swiglu_combine_reference(
            &activated,
            &activated,
            &topk_weights,
            num_tokens,
            top_k,
            dim,
            false,
            None,
        )
        .unwrap();

        let err = max_abs_diff(&fused, &two_step);
        assert!(
            err < 1e-6,
            "SwiGLU combine fusion mismatch for limit={limit:?}: {err}"
        );
    }

    // Verify asymmetric clamp contract: negative gate is NOT clamped while up IS clamped to [-limit, limit].
    let v_neg_gate = swiglu_elem_f32(-5.0, -5.0, Some(1.5));
    let expected = (-5.0f32 / (1.0 + 5.0f32.exp())) * (-1.5f32);
    assert!((v_neg_gate - expected).abs() < 1e-6);
}

#[test]
fn test_q4_group64_zen7_256_expert_topk8_parity_vs_dequant_dense() {
    let mut rng = Lcg(0x0464_0256);
    let cfg = MetalIndexedMoeConfig::new(256, 8, 128, 64);
    let num_tokens = 2;

    let x = rng.vec_f32(num_tokens * cfg.hidden_dim, 0.5);
    let gate_fp = rng.vec_f32(cfg.num_experts * cfg.intermediate_dim * cfg.hidden_dim, 0.2);
    let up_fp = rng.vec_f32(cfg.num_experts * cfg.intermediate_dim * cfg.hidden_dim, 0.2);
    let down_fp = rng.vec_f32(cfg.num_experts * cfg.hidden_dim * cfg.intermediate_dim, 0.2);

    let (gq, gs, gb) = pack_afq_q4_group64(
        &gate_fp,
        cfg.num_experts,
        cfg.intermediate_dim,
        cfg.hidden_dim,
    )
    .unwrap();
    let (uq, us, ub) = pack_afq_q4_group64(
        &up_fp,
        cfg.num_experts,
        cfg.intermediate_dim,
        cfg.hidden_dim,
    )
    .unwrap();
    let (dq, ds, db) = pack_afq_q4_group64(
        &down_fp,
        cfg.num_experts,
        cfg.hidden_dim,
        cfg.intermediate_dim,
    )
    .unwrap();

    let topk_ids = vec![
        0, 31, 64, 95, 128, 160, 223, 255, // tok 0
        7, 42, 88, 111, 144, 199, 230, 254, // tok 1
    ];
    let topk_weights = vec![
        0.20, 0.16, 0.14, 0.13, 0.12, 0.10, 0.08, 0.07, // tok 0
        0.25, 0.15, 0.15, 0.12, 0.11, 0.09, 0.08, 0.05, // tok 1
    ];

    let q4_out = cpu_indexed_moe_q4_g64_reference(
        &cfg,
        &x,
        (&gq, &gs, &gb),
        (&uq, &us, &ub),
        (&dq, &ds, &db),
        &topk_ids,
        &topk_weights,
        num_tokens,
    )
    .unwrap();

    // Compare against dense MoE executed over explicitly dequantized AFQ Q4 weights.
    let gate_deq = dequantize_afq_q4_group64(
        &gq,
        &gs,
        &gb,
        cfg.num_experts,
        cfg.intermediate_dim,
        cfg.hidden_dim,
    )
    .unwrap();
    let up_deq = dequantize_afq_q4_group64(
        &uq,
        &us,
        &ub,
        cfg.num_experts,
        cfg.intermediate_dim,
        cfg.hidden_dim,
    )
    .unwrap();
    let down_deq = dequantize_afq_q4_group64(
        &dq,
        &ds,
        &db,
        cfg.num_experts,
        cfg.hidden_dim,
        cfg.intermediate_dim,
    )
    .unwrap();

    let dense_deq_out = cpu_indexed_moe_reference(
        &cfg,
        &x,
        &gate_deq,
        &up_deq,
        &down_deq,
        &topk_ids,
        &topk_weights,
        num_tokens,
    )
    .unwrap();

    let err = max_abs_diff(&q4_out, &dense_deq_out);
    assert!(
        err < 1e-5,
        "Q4_G64 Zen 7 256-expert top_k=8 parity vs dequantized dense: {err}"
    );
}

#[test]
fn test_q4_group64_pack_unpack_exact_affine_invariants() {
    // Group 0: exact 16-level grid [0..15] * 0.1 - 0.5 -> zero quantization error.
    // Group 1: constant group (all 0.375) -> scale = 1.0, bias = 0.375, all nibbles = 0.
    let mut weights = vec![0.0f32; 128];
    for i in 0..64 {
        let level = (i % 16) as f32;
        weights[i] = -0.5 + level * 0.1;
    }
    for v in &mut weights[64..128] {
        *v = 0.375;
    }

    let (w_q, scales, biases) = pack_afq_q4_group64(&weights, 1, 1, 128).unwrap();
    assert_eq!(w_q.len(), 16);
    assert_eq!(scales.len(), 2);
    assert_eq!(biases.len(), 2);

    // Verify LSB-first nibble packing for first word (levels 0..7).
    assert_eq!(w_q[0], 0x7654_3210u32);
    // Constant group must pack to all zeros with scale 1.0 and bias 0.375.
    assert_eq!(scales[1], 1.0);
    assert_eq!(biases[1], 0.375);
    assert!(w_q[8..16].iter().all(|&word| word == 0));

    let roundtrip = dequantize_afq_q4_group64(&w_q, &scales, &biases, 1, 1, 128).unwrap();
    let err = max_abs_diff(&weights, &roundtrip);
    assert!(err < 1e-6, "exact affine Q4 roundtrip error {err}");

    // Verify fused algebraic identity: scale * sum(x*q) + bias * sum(x) == sum(x * w_deq).
    let mut rng = Lcg(7);
    let x = rng.vec_f32(128, 1.0);
    let ids = [0u32];
    let fused = cpu_indexed_moe_q4_g64_gemv_reference(
        &x, &w_q, &scales, &biases, &ids, 1, 1, 1, 1, 128, false,
    )
    .unwrap();
    let dense =
        cpu_indexed_moe_gemv_reference(&x, &roundtrip, &ids, 1, 1, 1, 1, 128, false).unwrap();
    assert!(max_abs_diff(&fused, &dense) < 1e-5);
}

#[test]
fn test_zero_routing_weights_and_partial_zero_weights() {
    let mut rng = Lcg(123);
    let cfg = MetalIndexedMoeConfig::new(8, 4, 16, 8);
    let x = rng.vec_f32(cfg.hidden_dim, 1.0);
    let gate_w = rng.vec_f32(cfg.num_experts * cfg.intermediate_dim * cfg.hidden_dim, 0.3);
    let up_w = rng.vec_f32(cfg.num_experts * cfg.intermediate_dim * cfg.hidden_dim, 0.3);
    let down_w = rng.vec_f32(cfg.num_experts * cfg.hidden_dim * cfg.intermediate_dim, 0.3);
    let topk_ids = vec![0u32, 3, 5, 7];

    // All-zero weights produce exact zeros.
    let zeros = cpu_indexed_moe_reference(
        &cfg,
        &x,
        &gate_w,
        &up_w,
        &down_w,
        &topk_ids,
        &[0.0, 0.0, 0.0, 0.0],
        1,
    )
    .unwrap();
    assert!(zeros.iter().all(|&v| v == 0.0));

    // Partial zero weights: routing [0.0, 0.6, 0.0, 0.4] must match 2-expert [3, 7] with [0.6, 0.4].
    let partial = cpu_indexed_moe_reference(
        &cfg,
        &x,
        &gate_w,
        &up_w,
        &down_w,
        &topk_ids,
        &[0.0, 0.6, 0.0, 0.4],
        1,
    )
    .unwrap();
    let cfg2 = MetalIndexedMoeConfig::new(8, 2, 16, 8);
    let active_only = cpu_indexed_moe_reference(
        &cfg2,
        &x,
        &gate_w,
        &up_w,
        &down_w,
        &[3u32, 7],
        &[0.6, 0.4],
        1,
    )
    .unwrap();
    assert!(max_abs_diff(&partial, &active_only) < 1e-6);
}

#[test]
fn test_out_of_bounds_expert_id_safety_yields_zero_contribution() {
    let mut rng = Lcg(555);
    let cfg = MetalIndexedMoeConfig::new(4, 2, 64, 64);
    let x = rng.vec_f32(cfg.hidden_dim, 0.5);
    let gate_w = rng.vec_f32(cfg.num_experts * cfg.intermediate_dim * cfg.hidden_dim, 0.2);
    let up_w = rng.vec_f32(cfg.num_experts * cfg.intermediate_dim * cfg.hidden_dim, 0.2);
    let down_w = rng.vec_f32(cfg.num_experts * cfg.hidden_dim * cfg.intermediate_dim, 0.2);

    // Slot 1 has an invalid expert id (u32::MAX / num_experts) — must safely zero-contribute.
    for bad_id in [4u32, u32::MAX] {
        let dense_oob = cpu_indexed_moe_reference(
            &cfg,
            &x,
            &gate_w,
            &up_w,
            &down_w,
            &[2u32, bad_id],
            &[0.7, 0.3],
            1,
        )
        .unwrap();
        let dense_valid = cpu_indexed_moe_reference(
            &cfg,
            &x,
            &gate_w,
            &up_w,
            &down_w,
            &[2u32, 0u32],
            &[0.7, 0.0],
            1,
        )
        .unwrap();
        assert!(max_abs_diff(&dense_oob, &dense_valid) < 1e-6);

        let (gq, gs, gb) = pack_afq_q4_group64(
            &gate_w,
            cfg.num_experts,
            cfg.intermediate_dim,
            cfg.hidden_dim,
        )
        .unwrap();
        let (uq, us, ub) =
            pack_afq_q4_group64(&up_w, cfg.num_experts, cfg.intermediate_dim, cfg.hidden_dim)
                .unwrap();
        let (dq, ds, db) = pack_afq_q4_group64(
            &down_w,
            cfg.num_experts,
            cfg.hidden_dim,
            cfg.intermediate_dim,
        )
        .unwrap();
        let q4_oob = cpu_indexed_moe_q4_g64_reference(
            &cfg,
            &x,
            (&gq, &gs, &gb),
            (&uq, &us, &ub),
            (&dq, &ds, &db),
            &[2u32, bad_id],
            &[0.7, 0.3],
            1,
        )
        .unwrap();
        let q4_valid = cpu_indexed_moe_q4_g64_reference(
            &cfg,
            &x,
            (&gq, &gs, &gb),
            (&uq, &us, &ub),
            (&dq, &ds, &db),
            &[2u32, 0u32],
            &[0.7, 0.0],
            1,
        )
        .unwrap();
        assert!(max_abs_diff(&q4_oob, &q4_valid) < 1e-6);
    }
}

#[test]
fn test_duplicate_expert_ids_in_topk_accumulate_additively() {
    let mut rng = Lcg(777);
    let cfg_dup = MetalIndexedMoeConfig::new(8, 2, 16, 12);
    let cfg_one = MetalIndexedMoeConfig::new(8, 1, 16, 12);
    let x = rng.vec_f32(16, 0.8);
    let gate_w = rng.vec_f32(8 * 12 * 16, 0.25);
    let up_w = rng.vec_f32(8 * 12 * 16, 0.25);
    let down_w = rng.vec_f32(8 * 16 * 12, 0.25);

    let dup = cpu_indexed_moe_reference(
        &cfg_dup,
        &x,
        &gate_w,
        &up_w,
        &down_w,
        &[5u32, 5u32],
        &[0.35, 0.65],
        1,
    )
    .unwrap();
    let single =
        cpu_indexed_moe_reference(&cfg_one, &x, &gate_w, &up_w, &down_w, &[5u32], &[1.0], 1)
            .unwrap();
    assert!(max_abs_diff(&dup, &single) < 1e-6);
}

#[test]
fn test_empty_tokens_and_buffer_length_validation() {
    let cfg = MetalIndexedMoeConfig::new(4, 2, 64, 64);
    let w = vec![0.0f32; 4 * 64 * 64];
    let (wq, sc, bi) = pack_afq_q4_group64(&w, 4, 64, 64).unwrap();

    // num_tokens == 0 returns empty Vec cleanly.
    assert!(
        cpu_indexed_moe_reference(&cfg, &[], &w, &w, &w, &[], &[], 0)
            .unwrap()
            .is_empty()
    );
    assert!(cpu_indexed_moe_q4_g64_reference(
        &cfg,
        &[],
        (&wq, &sc, &bi),
        (&wq, &sc, &bi),
        (&wq, &sc, &bi),
        &[],
        &[],
        0
    )
    .unwrap()
    .is_empty());

    // Mismatched slice lengths return Err cleanly.
    assert!(cpu_indexed_moe_reference(&cfg, &[1.0], &w, &w, &w, &[0, 1], &[0.5, 0.5], 1).is_err());
    assert!(cpu_indexed_moe_reference(
        &cfg,
        &vec![0.0f32; 64],
        &w[..10],
        &w,
        &w,
        &[0, 1],
        &[0.5, 0.5],
        1
    )
    .is_err());
    assert!(cpu_indexed_moe_swiglu_combine_reference(
        &[1.0; 4],
        &[1.0; 2],
        &[0.5, 0.5],
        1,
        2,
        2,
        true,
        None
    )
    .is_err());
}

#[test]
fn test_metal_availability_flag_matches_feature() {
    // Pure compile-time + env check; never touches GPU hardware.
    if std::env::var(ENV_DISABLE_METAL_INDEXED_MOE).is_err() {
        assert_eq!(metal_indexed_moe_available(), cfg!(feature = "metal"));
    }
}
