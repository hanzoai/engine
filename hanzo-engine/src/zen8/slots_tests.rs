use hanzo_ml::{DType, Device, Result, Tensor, Var};

use crate::zen8::{DeltaProductConfig, DeltaProductState, DeltaProductWrite, Zen8RuntimeConfig};

use super::*;

fn row_rms_vec(t: &Tensor) -> Result<Vec<f32>> {
    let rows = t.to_dtype(DType::F32)?.contiguous()?.to_vec2::<f32>()?;
    Ok(rows
        .into_iter()
        .map(|r| {
            let ms = r.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>()
                / usize_to_f64(r.len());
            f64_to_f32(ms.sqrt())
        })
        .collect())
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
    let va = a
        .to_dtype(DType::F32)?
        .contiguous()?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let vb = b
        .to_dtype(DType::F32)?
        .contiguous()?
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert_eq!(va.len(), vb.len());
    Ok(va
        .iter()
        .zip(vb.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max))
}

fn deterministic_embed_table(vocab: usize, hidden: usize) -> Result<Tensor> {
    let mut data = Vec::with_capacity(vocab * hidden);
    for v in 0..vocab {
        let scale = 0.25 + 0.08 * ((v % 17) as f32);
        for d in 0..hidden {
            let angle = ((v * 13 + d * 7 + 1) as f32) * 0.23;
            data.push(scale * angle.sin() + 0.05 * ((v + d) as f32 * 0.11).cos());
        }
    }
    Tensor::from_vec(data, (vocab, hidden), &Device::Cpu)
}

#[test]
fn slot_config_defaults_serde_and_validation() -> Result<()> {
    let def = SlotConfig::default();
    assert!(!def.enabled);
    assert_eq!(def.mode, SlotMode::Suffix);
    assert_eq!(def.num_slots, 4);
    assert_eq!(def.phase1_passes, 1);
    assert_eq!(def.phase2_passes, 1);
    assert_eq!(def.top_k, 128);
    assert!((def.temperature - 1.0).abs() < 1e-7);
    assert!(!def.hard_argmax);
    assert!((def.rms_eps - 1e-6).abs() < 1e-12);
    assert!(def.adaptive_halt_entropy.is_none());
    assert_eq!(def.total_passes(), Some(2));
    def.validate()?;
    def.validate_with_max_passes(9)?;

    // Serde roundtrip with empty JSON object fills defaults cleanly
    let from_empty: SlotConfig = serde_json::from_str("{}").unwrap();
    assert_eq!(from_empty, def);
    let serialized = serde_json::to_string(&def).unwrap();
    let roundtrip: SlotConfig = serde_json::from_str(&serialized).unwrap();
    assert_eq!(roundtrip, def);

    // Unknown fields rejected strictly via deny_unknown_fields
    let unknown_field = serde_json::from_str::<SlotConfig>(r#"{"enabled": false, "bogus": 1}"#);
    assert!(unknown_field.is_err());

    // Snake-case mode serde check
    for (json_mode, expected) in [
        ("\"suffix\"", SlotMode::Suffix),
        ("\"prefix\"", SlotMode::Prefix),
        ("\"fixed\"", SlotMode::Fixed),
    ] {
        let parsed: SlotMode = serde_json::from_str(json_mode).unwrap();
        assert_eq!(parsed, expected);
    }

    // Fail-closed boundary validation (including subnormal temperature whose reciprocal overflows f32)
    let subnormal_tau = f32::from_bits(1);
    for bad in [
        SlotConfig {
            num_slots: 0,
            ..def.clone()
        },
        SlotConfig {
            num_slots: MAX_SLOTS + 1,
            ..def.clone()
        },
        SlotConfig {
            phase1_passes: 0,
            ..def.clone()
        },
        SlotConfig {
            phase2_passes: 0,
            ..def.clone()
        },
        SlotConfig {
            top_k: 0,
            ..def.clone()
        },
        SlotConfig {
            temperature: 0.0,
            ..def.clone()
        },
        SlotConfig {
            temperature: -0.0,
            ..def.clone()
        },
        SlotConfig {
            temperature: -0.5,
            ..def.clone()
        },
        SlotConfig {
            temperature: subnormal_tau,
            ..def.clone()
        },
        SlotConfig {
            temperature: f32::NAN,
            ..def.clone()
        },
        SlotConfig {
            temperature: f32::INFINITY,
            ..def.clone()
        },
        SlotConfig {
            temperature: f32::NEG_INFINITY,
            ..def.clone()
        },
        SlotConfig {
            rms_eps: 0.0,
            ..def.clone()
        },
        SlotConfig {
            rms_eps: -1e-6,
            ..def.clone()
        },
        SlotConfig {
            rms_eps: f32::NAN,
            ..def.clone()
        },
        SlotConfig {
            rms_eps: f32::INFINITY,
            ..def.clone()
        },
        SlotConfig {
            adaptive_halt_entropy: Some(-0.01),
            ..def.clone()
        },
        SlotConfig {
            adaptive_halt_entropy: Some(f32::NAN),
            ..def.clone()
        },
        SlotConfig {
            adaptive_halt_entropy: Some(f32::INFINITY),
            ..def.clone()
        },
    ] {
        assert!(bad.validate().is_err(), "expected invalid config: {bad:?}");
    }

    // Max passes ceiling and usize overflow protection
    let over_max = SlotConfig {
        phase1_passes: 5,
        phase2_passes: 5,
        ..def.clone()
    };
    assert!(over_max.validate_with_max_passes(9).is_err());
    let overflow = SlotConfig {
        phase1_passes: usize::MAX,
        phase2_passes: 1,
        ..def
    };
    assert!(overflow.validate_with_max_passes(9).is_err());
    assert_eq!(overflow.total_passes(), None);
    Ok(())
}

#[test]
fn embed_rms_exact_and_fail_closed() -> Result<()> {
    let e_in = Tensor::from_vec(
        vec![
            2.0f32, 0.0, 0.0, 0.0, // rms = 1.0
            0.0, 4.0, 0.0, 0.0, // rms = 2.0
            0.0, 0.0, 0.0, 0.0, // clamped to 1e-12 -> rms = 1e-6
        ],
        (3, 4),
        &Device::Cpu,
    )?;
    let rho = embed_rms(&e_in)?;
    let expected = (1.0 + 2.0 + 1e-6) / 3.0;
    assert!((rho - expected as f32).abs() < 1e-6, "rho={rho}");

    // Transposed (non-contiguous) embedding table works identically
    let e_t_src = e_in.t()?; // [4, 3]
    let rho_t = embed_rms(&e_t_src.t()?)?;
    assert!((rho_t - rho).abs() < 1e-6);

    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let e_bad = Tensor::from_vec(vec![1.0f32, bad_val, 0.0, 0.0], (2, 2), &Device::Cpu)?;
        assert!(embed_rms(&e_bad).is_err());
    }
    let e_1d = Tensor::from_vec(vec![1.0f32, 2.0], (2,), &Device::Cpu)?;
    assert!(embed_rms(&e_1d).is_err());
    let e_3d = Tensor::zeros((1, 2, 2), DType::F32, &Device::Cpu)?;
    assert!(embed_rms(&e_3d).is_err());
    Ok(())
}

#[test]
fn project_slot_soft_topk_k1_k4_k128_and_k_gt_v_clamping() -> Result<()> {
    let vocab = 160usize;
    let hidden = 16usize;
    let e_in = deterministic_embed_table(vocab, hidden)?;
    let rho = embed_rms(&e_in)?;

    let logits_vec: Vec<f32> = (0..(2 * vocab))
        .map(|i| (((i * 19 + 3) % 97) as f32) * 0.07 - 3.0)
        .collect();
    let logits = Tensor::from_vec(logits_vec, (2, vocab), &Device::Cpu)?;

    for k in [1usize, 4, 128] {
        let cfg = SlotConfig {
            enabled: true,
            top_k: k,
            temperature: 1.0,
            hard_argmax: false,
            ..Default::default()
        };
        let proj = project_slot(&logits, &e_in, rho, &cfg)?;
        assert_eq!(proj.tensor.dims(), &[2, hidden]);
        assert_eq!(proj.top1_token.len(), 2);
        for (b, r) in row_rms_vec(&proj.tensor)?.iter().enumerate() {
            assert!(
                (*r - rho).abs() < 1e-5,
                "k={k} batch={b}: RMS {r} != rho {rho}"
            );
        }
        if k == 1 {
            for b in 0..2 {
                assert!((proj.top1_prob[b] - 1.0).abs() < 1e-6);
                assert!(proj.entropy[b].abs() < 1e-6);
                assert!((proj.effective_support[b] - 1.0).abs() < 1e-5);
            }
        } else {
            for b in 0..2 {
                assert!(
                    proj.effective_support[b] >= 1.0
                        && proj.effective_support[b] <= (k as f32) + 1e-3
                );
            }
        }
    }

    // k > V clamping: top_k = 128 on small V = 16 matches top_k = 16 cleanly without panic
    let small_v = 16usize;
    let small_e = deterministic_embed_table(small_v, 8)?;
    let small_rho = embed_rms(&small_e)?;
    let small_logits = Tensor::from_vec(
        (0..(3 * small_v))
            .map(|i| ((i as f32) * 0.31).sin() * 2.5)
            .collect(),
        (3, small_v),
        &Device::Cpu,
    )?;
    let cfg_exact_v = SlotConfig {
        enabled: true,
        top_k: small_v,
        temperature: 1.0,
        ..Default::default()
    };
    let cfg_k_gt_v = SlotConfig {
        enabled: true,
        top_k: 128,
        temperature: 1.0,
        ..Default::default()
    };
    let p_exact = project_slot(&small_logits, &small_e, small_rho, &cfg_exact_v)?;
    let p_clamped = project_slot(&small_logits, &small_e, small_rho, &cfg_k_gt_v)?;
    assert!(max_abs_diff(&p_exact.tensor, &p_clamped.tensor)? < 1e-6);
    assert_eq!(p_exact.top1_token, p_clamped.top1_token);
    for b in 0..3 {
        assert!((p_exact.top1_prob[b] - p_clamped.top1_prob[b]).abs() < 1e-6);
        assert!((p_exact.entropy[b] - p_clamped.entropy[b]).abs() < 1e-6);
        assert!((p_exact.effective_support[b] - p_clamped.effective_support[b]).abs() < 1e-5);
    }
    Ok(())
}

#[test]
fn project_slot_non_contiguous_logits_and_transposed_e_in() -> Result<()> {
    // Realistic inference path: all_logits is [B=3, T=4, V=12]; last-token slice is non-contiguous.
    let batch = 3usize;
    let seq_len = 4usize;
    let vocab = 12usize;
    let hidden = 8usize;

    let all_data: Vec<f32> = (0..(batch * seq_len * vocab))
        .map(|i| (((i * 17 + 5) % 53) as f32) * 0.11 - 2.5)
        .collect();
    let all_logits_var = Var::from_tensor(&Tensor::from_vec(
        all_data,
        (batch, seq_len, vocab),
        &Device::Cpu,
    )?)?;
    // Non-contiguous strided view [B, V]
    let last_logits_strided = all_logits_var
        .as_tensor()
        .narrow(1, seq_len - 1, 1)?
        .squeeze(1)?;
    assert!(
        !last_logits_strided.is_contiguous(),
        "test requires a genuinely non-contiguous narrowed slice"
    );
    let last_logits_contig = last_logits_strided.contiguous()?;

    // Transposed tied LM head weight: w is [d, V], so e_in = w.t() is non-contiguous [V, d]
    let w_data: Vec<f32> = (0..(hidden * vocab))
        .map(|i| ((i as f32) * 0.29).sin() * 0.9 + 0.1)
        .collect();
    let w_var = Var::from_tensor(&Tensor::from_vec(w_data, (hidden, vocab), &Device::Cpu)?)?;
    let e_transposed = w_var.as_tensor().t()?;
    assert!(
        !e_transposed.is_contiguous(),
        "test requires a genuinely non-contiguous transposed e_in"
    );
    let e_contig = e_transposed.contiguous()?;

    let rho = embed_rms(&e_transposed)?;
    let rho_contig = embed_rms(&e_contig)?;
    assert!((rho - rho_contig).abs() < 1e-6);

    for hard_argmax in [false, true] {
        let cfg = SlotConfig {
            enabled: true,
            top_k: 5,
            temperature: 0.75,
            hard_argmax,
            ..Default::default()
        };
        let proj_strided = project_slot(&last_logits_strided, &e_transposed, rho, &cfg)?;
        let proj_contig = project_slot(&last_logits_contig, &e_contig, rho, &cfg)?;

        assert_eq!(proj_strided.top1_token, proj_contig.top1_token);
        assert!(
            max_abs_diff(&proj_strided.tensor, &proj_contig.tensor)? < 1e-6,
            "hard_argmax={hard_argmax}: non-contiguous projection diverged from contiguous reference"
        );
        for b in 0..batch {
            assert!((proj_strided.top1_prob[b] - proj_contig.top1_prob[b]).abs() < 1e-6);
            assert!((proj_strided.entropy[b] - proj_contig.entropy[b]).abs() < 1e-6);
        }

        // Verify backward flows cleanly through both strided logits and transposed e_in in soft mode
        if !hard_argmax {
            let weights = Tensor::from_vec(
                (0..(batch * hidden))
                    .map(|i| ((i as f32) * 0.37).cos())
                    .collect(),
                (batch, hidden),
                &Device::Cpu,
            )?;
            let loss = (proj_strided.tensor * weights)?.sum_all()?;
            let grads = loss.backward()?;
            let lg = grads
                .get(all_logits_var.as_tensor())
                .expect("soft mode must backprop through narrowed logits");
            let wg = grads
                .get(w_var.as_tensor())
                .expect("soft mode must backprop through transposed e_in");
            let lg_vals = lg.flatten_all()?.to_vec1::<f32>()?;
            let wg_vals = wg.flatten_all()?.to_vec1::<f32>()?;
            assert!(lg_vals.iter().all(|g| g.is_finite()));
            assert!(wg_vals.iter().all(|g| g.is_finite()));
            assert!(lg_vals.iter().any(|g| g.abs() > 1e-6));
            assert!(wg_vals.iter().any(|g| g.abs() > 1e-6));
        }
    }
    Ok(())
}

#[test]
fn project_slot_temperature_extremes_and_hard_argmax_matches_k1_soft() -> Result<()> {
    let e_in = deterministic_embed_table(16, 8)?;
    let rho = embed_rms(&e_in)?;
    let logits_var = Var::from_tensor(&Tensor::from_vec(
        vec![
            -1.0f32, 0.2, 0.5, -0.3, 1.1, 3.4, 0.8, -0.9, 0.1, 0.0, -0.5, 0.7, 1.4, -0.2, 0.3,
            0.6, // batch 0 winner: 5
            0.1, -0.4, 0.9, 0.2, -0.7, 0.5, 0.0, 1.2, -0.2, 0.8, 0.3, 2.9, -0.6, 0.4, 0.7,
            -0.1, // batch 1 winner: 11
        ],
        (2, 16),
        &Device::Cpu,
    )?)?;

    let mut entropies = Vec::new();
    let mut supports = Vec::new();
    for tau in [0.05f32, 1.0, 10.0] {
        let cfg = SlotConfig {
            enabled: true,
            top_k: 16,
            temperature: tau,
            hard_argmax: false,
            ..Default::default()
        };
        let proj = project_slot(logits_var.as_tensor(), &e_in, rho, &cfg)?;
        assert_eq!(proj.top1_token, vec![5, 11]);
        for r in row_rms_vec(&proj.tensor)? {
            assert!((r - rho).abs() < 1e-5);
        }
        entropies.push(proj.entropy);
        supports.push(proj.effective_support);
    }
    for b in 0..2 {
        assert!(entropies[0][b] < entropies[1][b] && entropies[1][b] < entropies[2][b]);
        assert!(supports[0][b] < supports[1][b] && supports[1][b] < supports[2][b]);
    }

    let soft_k1 = project_slot(
        logits_var.as_tensor(),
        &e_in,
        rho,
        &SlotConfig {
            enabled: true,
            top_k: 1,
            temperature: 1.0,
            hard_argmax: false,
            ..Default::default()
        },
    )?;
    let hard = project_slot(
        logits_var.as_tensor(),
        &e_in,
        rho,
        &SlotConfig {
            enabled: true,
            top_k: 128,
            temperature: 1.0,
            hard_argmax: true,
            ..Default::default()
        },
    )?;
    assert_eq!(soft_k1.top1_token, hard.top1_token);
    assert!(max_abs_diff(&soft_k1.tensor, &hard.tensor)? < 1e-5);

    let hard_grads = hard.tensor.sum_all()?.backward()?;
    assert!(hard_grads.get(logits_var.as_tensor()).is_none());

    let soft_k4 = project_slot(
        logits_var.as_tensor(),
        &e_in,
        rho,
        &SlotConfig {
            enabled: true,
            top_k: 4,
            temperature: 1.0,
            hard_argmax: false,
            ..Default::default()
        },
    )?;
    let target = Tensor::from_vec(
        (0..16).map(|i| ((i as f32) * 0.43).cos()).collect(),
        (2, 8),
        &Device::Cpu,
    )?;
    let soft_grads = (soft_k4.tensor * target)?.sum_all()?.backward()?;
    let l_grad = soft_grads
        .get(logits_var.as_tensor())
        .expect("soft top-k must propagate gradients to logits");
    let grad_vals = l_grad.flatten_all()?.to_vec1::<f32>()?;
    assert!(grad_vals.iter().all(|g| g.is_finite()));
    assert!(grad_vals.iter().any(|g| g.abs() > 1e-6));
    Ok(())
}

#[test]
fn project_slot_bf16_f16_dtypes_and_zero_zbar_autograd_and_trainable_e_in() -> Result<()> {
    // (a) BF16 & F16 dtype preservation + backward through logits
    let e_f32 = deterministic_embed_table(12, 8)?;
    let logits_f32 = Tensor::from_vec(
        (0..24).map(|i| ((i as f32) * 0.21).sin() * 1.5).collect(),
        (2, 12),
        &Device::Cpu,
    )?;
    for dtype in [DType::BF16, DType::F16] {
        let e_typed = e_f32.to_dtype(dtype)?;
        let rho = embed_rms(&e_typed)?;
        let logits_var = Var::from_tensor(&logits_f32.to_dtype(dtype)?)?;

        for hard_argmax in [false, true] {
            let cfg = SlotConfig {
                enabled: true,
                top_k: 4,
                temperature: 1.0,
                hard_argmax,
                ..Default::default()
            };
            let proj = project_slot(logits_var.as_tensor(), &e_typed, rho, &cfg)?;
            assert_eq!(proj.tensor.dtype(), dtype);
            assert_eq!(proj.tensor.dims(), &[2, 8]);
            for r in row_rms_vec(&proj.tensor)? {
                assert!(
                    (r - rho).abs() < 2e-2,
                    "dtype={dtype:?} hard={hard_argmax}: RMS {r} drifted from rho {rho}"
                );
            }
            if !hard_argmax {
                // Backward from F32 loss cast over typed slot must produce finite non-zero grad
                let probe = Tensor::from_vec(
                    (0..16).map(|i| ((i as f32) * 0.33).cos()).collect(),
                    (2, 8),
                    &Device::Cpu,
                )?;
                let loss = (proj.tensor.to_dtype(DType::F32)? * probe)?.sum_all()?;
                let grads = loss.backward()?;
                let lg = grads
                    .get(logits_var.as_tensor())
                    .expect("soft mode must backprop through BF16/F16 logits");
                let vals = lg.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                assert!(vals.iter().all(|g| g.is_finite()));
                assert!(vals.iter().any(|g| g.abs() > 1e-6));
            }
        }
    }

    // (b) Backward through z_bar == 0 AND trainable e_in (Var) produces finite gradients (no NaN)
    let e_zero_var = Var::from_tensor(&Tensor::from_vec(
        vec![
            0.0f32, 0.0, 0.0, 0.0, // zero row -> z_bar == 0 when selected
            1.0, -1.0, 1.0, -1.0, //
        ],
        (2, 4),
        &Device::Cpu,
    )?)?;
    let logits_zero_var =
        Var::from_tensor(&Tensor::from_vec(vec![10.0f32, -10.0], (1, 2), &Device::Cpu)?)?;
    let rho = embed_rms(e_zero_var.as_tensor())?;
    let cfg_k1 = SlotConfig {
        enabled: true,
        top_k: 1,
        temperature: 1.0,
        rms_eps: 1e-6,
        hard_argmax: false,
        ..Default::default()
    };
    let proj_zero = project_slot(
        logits_zero_var.as_tensor(),
        e_zero_var.as_tensor(),
        rho,
        &cfg_k1,
    )?;
    let grads_zero = proj_zero.tensor.sum_all()?.backward()?;
    if let Some(lg) = grads_zero.get(logits_zero_var.as_tensor()) {
        assert!(lg.flatten_all()?.to_vec1::<f32>()?.iter().all(|g| g.is_finite()));
    }
    let eg_zero = grads_zero
        .get(e_zero_var.as_tensor())
        .expect("trainable e_in must receive gradient even at z_bar == 0");
    let eg_vals = eg_zero.flatten_all()?.to_vec1::<f32>()?;
    assert!(
        eg_vals.iter().all(|g| g.is_finite()),
        "z_bar == 0 backward produced non-finite gradient: {eg_vals:?}"
    );
    assert!(eg_vals.iter().any(|g| g.abs() > 1e-6));

    // Trainable e_in with non-zero soft k=2 blend
    let e_train = Var::from_tensor(&deterministic_embed_table(6, 4)?)?;
    let l_train = Var::from_tensor(&Tensor::from_vec(
        vec![1.0f32, 0.5, -0.2, 0.1, -0.8, 0.3],
        (1, 6),
        &Device::Cpu,
    )?)?;
    let rho_t = embed_rms(e_train.as_tensor())?;
    let proj_t = project_slot(
        l_train.as_tensor(),
        e_train.as_tensor(),
        rho_t,
        &SlotConfig {
            enabled: true,
            top_k: 3,
            ..Default::default()
        },
    )?;
    let probe = Tensor::from_vec(vec![0.5f32, -0.7, 0.3, 0.9], (1, 4), &Device::Cpu)?;
    let g_t = (proj_t.tensor * probe)?.sum_all()?.backward()?;
    let eg_t = g_t
        .get(e_train.as_tensor())
        .expect("trainable e_in must receive gradient")
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert!(eg_t.iter().all(|g| g.is_finite()));
    assert!(eg_t.iter().any(|g| g.abs() > 1e-6));
    Ok(())
}

#[test]
fn project_slot_v1_and_signed_zero_ties_and_large_rms_eps() -> Result<()> {
    // V == 1 edge case in both soft and hard_argmax modes
    let e_v1 = Tensor::from_vec(vec![2.0f32, -2.0, 2.0, -2.0], (1, 4), &Device::Cpu)?;
    let rho_v1 = embed_rms(&e_v1)?;
    let logits_v1 = Tensor::from_vec(vec![0.42f32, -3.5], (2, 1), &Device::Cpu)?;
    for hard_argmax in [false, true] {
        let cfg = SlotConfig {
            enabled: true,
            top_k: 128,
            hard_argmax,
            ..Default::default()
        };
        let proj = project_slot(&logits_v1, &e_v1, rho_v1, &cfg)?;
        assert_eq!(proj.top1_token, vec![0, 0]);
        for b in 0..2 {
            assert!((proj.top1_prob[b] - 1.0).abs() < 1e-6);
            assert!(proj.entropy[b].abs() < 1e-6);
            assert!((proj.effective_support[b] - 1.0).abs() < 1e-5);
        }
        for r in row_rms_vec(&proj.tensor)? {
            assert!((r - rho_v1).abs() < 1e-5);
        }
    }

    // -0.0 / +0.0 exact ties must break deterministically to smallest index (0)
    let e_tie = deterministic_embed_table(4, 4)?;
    let rho_tie = embed_rms(&e_tie)?;
    let tie_logits_a = Tensor::from_vec(vec![-0.0f32, 0.0, -0.0, 0.0], (1, 4), &Device::Cpu)?;
    let tie_logits_b = Tensor::from_vec(vec![0.0f32, -0.0, 0.0, -0.0], (1, 4), &Device::Cpu)?;
    for hard_argmax in [false, true] {
        let cfg = SlotConfig {
            enabled: true,
            top_k: 2,
            hard_argmax,
            ..Default::default()
        };
        let pa = project_slot(&tie_logits_a, &e_tie, rho_tie, &cfg)?;
        let pb = project_slot(&tie_logits_b, &e_tie, rho_tie, &cfg)?;
        assert_eq!(pa.top1_token, vec![0]);
        assert_eq!(pb.top1_token, vec![0]);
        assert!(max_abs_diff(&pa.tensor, &pb.tensor)? < 1e-6);
    }

    // Very large rms_eps (> sqrt(f32::MAX) ~ 1.84e19) must not overflow eps_sq to Inf
    let huge_eps_cfg = SlotConfig {
        enabled: true,
        top_k: 2,
        rms_eps: 1e20,
        ..Default::default()
    };
    let proj_huge = project_slot(&tie_logits_a, &e_tie, rho_tie, &huge_eps_cfg)?;
    let vals = proj_huge.tensor.flatten_all()?.to_vec1::<f32>()?;
    assert!(vals.iter().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn project_slot_zero_and_near_zero_rms_guard_and_fail_closed() -> Result<()> {
    let e_in = Tensor::from_vec(
        vec![
            0.0f32, 0.0, 0.0, 0.0, // exact zero
            1e-8, -1e-8, 1e-8, -1e-8, // rms = 1e-8 < 1e-6
            2.0, -2.0, 2.0, -2.0, // rms = 2.0
        ],
        (3, 4),
        &Device::Cpu,
    )?;
    let rho = embed_rms(&e_in)?;
    let cfg = SlotConfig {
        enabled: true,
        top_k: 1,
        temperature: 1.0,
        rms_eps: 1e-6,
        hard_argmax: false,
        ..Default::default()
    };

    let pick_zero = Tensor::from_vec(vec![10.0f32, 0.0, 0.0], (1, 3), &Device::Cpu)?;
    let p_zero = project_slot(&pick_zero, &e_in, rho, &cfg)?;
    let z0 = p_zero.tensor.flatten_all()?.to_vec1::<f32>()?;
    assert!(z0.iter().all(|&v| v.is_finite() && v == 0.0));

    let pick_tiny = Tensor::from_vec(vec![0.0f32, 10.0, 0.0], (1, 3), &Device::Cpu)?;
    let p_tiny = project_slot(&pick_tiny, &e_in, rho, &cfg)?;
    let z1 = p_tiny.tensor.flatten_all()?.to_vec1::<f32>()?;
    let expected_mag = 1e-8 * rho / 1e-6;
    assert!(z1.iter().all(|&v| v.is_finite()));
    assert!((z1[0] - expected_mag).abs() < 1e-5);
    assert!((z1[1] + expected_mag).abs() < 1e-5);

    let hard_cfg = SlotConfig {
        hard_argmax: true,
        ..cfg.clone()
    };
    let p_zero_hard = project_slot(&pick_zero, &e_in, rho, &hard_cfg)?;
    assert!(p_zero_hard
        .tensor
        .flatten_all()?
        .to_vec1::<f32>()?
        .iter()
        .all(|&v| v.is_finite() && v == 0.0));

    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let bad_logits = Tensor::from_vec(vec![0.1f32, bad_val, 0.3], (1, 3), &Device::Cpu)?;
        assert!(project_slot(&bad_logits, &e_in, rho, &cfg).is_err());
        assert!(project_slot(&bad_logits, &e_in, rho, &hard_cfg).is_err());
    }
    let good_logits = Tensor::from_vec(vec![0.1f32, 0.2, 0.3], (1, 3), &Device::Cpu)?;
    for bad_tau in [0.0f32, -0.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let bad_cfg = SlotConfig {
            temperature: bad_tau,
            ..cfg.clone()
        };
        assert!(project_slot(&good_logits, &e_in, rho, &bad_cfg).is_err());
    }
    let bad_e = Tensor::from_vec(
        vec![
            1.0f32,
            f32::NAN,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
        ],
        (3, 4),
        &Device::Cpu,
    )?;
    assert!(project_slot(&pick_zero, &bad_e, rho, &cfg).is_err());
    assert!(project_slot(&pick_zero, &bad_e, rho, &hard_cfg).is_err());
    assert!(project_slot(
        &good_logits,
        &bad_e,
        rho,
        &SlotConfig {
            top_k: 3,
            ..cfg.clone()
        }
    )
    .is_err());
    assert!(project_slot(&good_logits, &e_in, 0.0, &cfg).is_err());
    assert!(project_slot(&good_logits, &e_in, -1.0, &cfg).is_err());
    assert!(project_slot(&good_logits, &e_in, f32::NAN, &cfg).is_err());
    let wrong_v_logits = Tensor::zeros((1, 4), DType::F32, &Device::Cpu)?;
    assert!(project_slot(&wrong_v_logits, &e_in, rho, &cfg).is_err());
    Ok(())
}

#[test]
fn row_rms_matching_across_batches_hidden_dims_and_scale_invariance() -> Result<()> {
    let vocab = 24usize;
    for &batch in &[1usize, 4] {
        for &hidden in &[4usize, 16, 64] {
            let e_in = deterministic_embed_table(vocab, hidden)?;
            let rho = embed_rms(&e_in)?;
            let logits = Tensor::from_vec(
                (0..(batch * vocab))
                    .map(|i| (((i * 11 + hidden) % 41) as f32) * 0.12 - 2.0)
                    .collect(),
                (batch, vocab),
                &Device::Cpu,
            )?;
            for hard_argmax in [false, true] {
                let cfg = SlotConfig {
                    enabled: true,
                    top_k: 8,
                    temperature: 0.8,
                    hard_argmax,
                    ..Default::default()
                };
                let proj = project_slot(&logits, &e_in, rho, &cfg)?;
                assert_eq!(proj.tensor.dims(), &[batch, hidden]);
                for (b, r) in row_rms_vec(&proj.tensor)?.iter().enumerate() {
                    assert!(
                        (*r - rho).abs() < 1e-5,
                        "B={batch} d={hidden} hard={hard_argmax} b={b}: RMS {r} != rho {rho}"
                    );
                }
            }
        }
    }

    let base_e = deterministic_embed_table(16, 16)?;
    let base_rho = embed_rms(&base_e)?;
    let logits = Tensor::from_vec(
        (0..64).map(|i| ((i as f32) * 0.27).sin() * 2.0).collect(),
        (4, 16),
        &Device::Cpu,
    )?;
    let cfg = SlotConfig {
        enabled: true,
        top_k: 6,
        temperature: 0.9,
        hard_argmax: false,
        rms_eps: 1e-7,
        ..Default::default()
    };
    let base_unit =
        (project_slot(&logits, &base_e, base_rho, &cfg)?.tensor / f64::from(base_rho))?;
    let base_fixed_rho = project_slot(&logits, &base_e, 1.0, &cfg)?.tensor;

    for &scale in &[0.01f64, 7.5, 100.0] {
        let scaled_e = (&base_e * scale)?;
        let scaled_rho = embed_rms(&scaled_e)?;
        assert!((f64::from(scaled_rho) - f64::from(base_rho) * scale).abs() < 1e-4 * scale);

        let proj_scaled = project_slot(&logits, &scaled_e, scaled_rho, &cfg)?;
        let unit_scaled = (proj_scaled.tensor / f64::from(scaled_rho))?;
        assert!(max_abs_diff(&base_unit, &unit_scaled)? < 1e-5);

        let fixed_scaled = project_slot(&logits, &scaled_e, 1.0, &cfg)?.tensor;
        assert!(max_abs_diff(&base_fixed_rho, &fixed_scaled)? < 1e-5);
    }
    Ok(())
}

#[test]
fn attach_slots_prefix_suffix_and_fixed_layouts_and_error_guards() -> Result<()> {
    let prompt = Tensor::from_vec(
        vec![
            10.0f32, 10.0, 20.0, 20.0, 30.0, 30.0, // batch 0: BOS, x2, x3
            11.0, 11.0, 21.0, 21.0, 31.0, 31.0, // batch 1: BOS, x2, x3
        ],
        (2, 3, 2),
        &Device::Cpu,
    )?;
    let slots = Tensor::from_vec(
        vec![
            1.0f32, 2.0, 3.0, 4.0, // batch 0: z1, z2
            5.0, 6.0, 7.0, 8.0, // batch 1: z1, z2
        ],
        (2, 2, 2),
        &Device::Cpu,
    )?;

    // Prefix: [BOS, z1, z2, x2, x3]
    let pref = attach_slots(&prompt, &slots, SlotMode::Prefix)?;
    assert_eq!(pref.dims(), &[2, 5, 2]);
    assert_eq!(
        pref.narrow(0, 0, 1)?.squeeze(0)?.to_vec2::<f32>()?,
        vec![
            vec![10.0, 10.0],
            vec![1.0, 2.0],
            vec![3.0, 4.0],
            vec![20.0, 20.0],
            vec![30.0, 30.0],
        ]
    );
    let pref_layout = SlotLayout::new(3, 2, SlotMode::Prefix)?;
    assert!(!pref_layout.can_reuse_full_prompt_kv());
    assert_eq!(pref_layout.kv_prefix_len, 1);
    assert_eq!(pref_layout.slot_range, 1..3);
    assert!(pref_layout.reuse_plan().is_err());
    assert!(max_abs_diff(&pref_layout.extract_slots(&pref)?, &slots)? < 1e-7);

    // Suffix: [BOS, x2, x3, z1, z2]
    let suff = attach_slots(&prompt, &slots, SlotMode::Suffix)?;
    assert_eq!(suff.dims(), &[2, 5, 2]);
    assert_eq!(
        suff.narrow(0, 0, 1)?.squeeze(0)?.to_vec2::<f32>()?,
        vec![
            vec![10.0, 10.0],
            vec![20.0, 20.0],
            vec![30.0, 30.0],
            vec![1.0, 2.0],
            vec![3.0, 4.0],
        ]
    );
    let suff_layout = SlotLayout::new(3, 2, SlotMode::Suffix)?;
    assert!(suff_layout.can_reuse_full_prompt_kv());
    assert_eq!(suff_layout.kv_prefix_len, 3);
    assert_eq!(suff_layout.slot_range, 3..5);
    assert!(max_abs_diff(&suff_layout.extract_slots(&suff)?, &slots)? < 1e-7);
    let plan = suff_layout.reuse_plan()?;
    assert_eq!(plan.kv_prefix_len, 3);
    assert_eq!(plan.slot_positions, 3..5);

    // Fixed: [BOS, z_last, x2, x3] -> [2, 4, 2]
    let fixed = attach_slots(&prompt, &slots, SlotMode::Fixed)?;
    assert_eq!(fixed.dims(), &[2, 4, 2]);
    assert_eq!(
        fixed.narrow(0, 0, 1)?.squeeze(0)?.to_vec2::<f32>()?,
        vec![
            vec![10.0, 10.0],
            vec![3.0, 4.0],
            vec![20.0, 20.0],
            vec![30.0, 30.0],
        ]
    );
    let fixed_layout = SlotLayout::new(3, 2, SlotMode::Fixed)?;
    assert_eq!(fixed_layout.active_slots, 1);
    assert_eq!(fixed_layout.total_seq_len, 4);
    assert_eq!(fixed_layout.slot_range, 1..2);

    // T=1 edge case (BOS only)
    let bos_only = Tensor::from_vec(vec![10.0f32, 10.0, 11.0, 11.0], (2, 1, 2), &Device::Cpu)?;
    assert_eq!(attach_slots(&bos_only, &slots, SlotMode::Prefix)?.dims(), &[2, 3, 2]);
    assert_eq!(attach_slots(&bos_only, &slots, SlotMode::Fixed)?.dims(), &[2, 2, 2]);

    // T==0, M==0, B==0, d==0, shape mismatch, and dtype mismatch all fail closed
    assert!(SlotLayout::new(0, 2, SlotMode::Suffix).is_err());
    assert!(SlotLayout::new(3, 0, SlotMode::Suffix).is_err());
    let empty_t = Tensor::zeros((2, 0, 2), DType::F32, &Device::Cpu)?;
    let empty_m = Tensor::zeros((2, 0, 2), DType::F32, &Device::Cpu)?;
    let empty_b = Tensor::zeros((0, 5, 2), DType::F32, &Device::Cpu)?;
    let empty_d = Tensor::zeros((2, 5, 0), DType::F32, &Device::Cpu)?;
    assert!(attach_slots(&empty_t, &slots, SlotMode::Suffix).is_err());
    assert!(attach_slots(&prompt, &empty_m, SlotMode::Suffix).is_err());
    assert!(suff_layout.extract_slots(&empty_b).is_err());
    assert!(suff_layout.extract_slots(&empty_d).is_err());
    assert!(suff_layout.replace_slots(&empty_b, &slots).is_err());
    assert!(suff_layout.replace_slots(&empty_d, &slots).is_err());

    let wrong_b = Tensor::zeros((1, 2, 2), DType::F32, &Device::Cpu)?;
    assert!(attach_slots(&prompt, &wrong_b, SlotMode::Suffix).is_err());
    let wrong_d = Tensor::zeros((2, 2, 3), DType::F32, &Device::Cpu)?;
    assert!(attach_slots(&prompt, &wrong_d, SlotMode::Prefix).is_err());
    let slots_bf16 = slots.to_dtype(DType::BF16)?;
    assert!(attach_slots(&prompt, &slots_bf16, SlotMode::Suffix).is_err());
    assert!(suff_layout.replace_slots(&suff, &slots_bf16).is_err());
    Ok(())
}

#[test]
fn causal_slot_swap_flips_output_deterministically_with_zero_false_flips() -> Result<()> {
    let vocab = 6usize;
    let mut e_data = vec![0.0f32; vocab * vocab];
    for i in 0..vocab {
        e_data[i * vocab + i] = 1.0;
    }
    let e_in = Tensor::from_vec(e_data, (vocab, vocab), &Device::Cpu)?;
    let rho = embed_rms(&e_in)?;
    let cfg = SlotConfig {
        enabled: true,
        num_slots: 3,
        top_k: vocab,
        temperature: 0.25,
        hard_argmax: false,
        ..Default::default()
    };

    let make_slots = |ans: usize| -> Result<Tensor> {
        let mut per_slot = Vec::with_capacity(3);
        for m in 0..3 {
            let mut l = vec![-2.0f32; vocab];
            l[ans] = 6.0 + (m as f32) * 0.25;
            let t = Tensor::from_vec(l, (1, vocab), &Device::Cpu)?;
            let proj = project_slot(&t, &e_in, rho, &cfg)?;
            per_slot.push(proj.tensor.unsqueeze(1)?);
        }
        let refs: Vec<&Tensor> = per_slot.iter().collect();
        Tensor::cat(&refs, 1)
    };

    let make_prompt = |bias_scale: f32| -> Result<Tensor> {
        let mut p = vec![0.0f32; 3 * vocab];
        for t in 0..3 {
            p[t * vocab] = bias_scale;
        }
        Tensor::from_vec(p, (1, 3, vocab), &Device::Cpu)
    };

    let phase2_predict = |assembled: &Tensor| -> Result<usize> {
        let pooled = assembled.mean(1)?;
        let scores = pooled.matmul(&e_in.t()?)?.squeeze(0)?.to_vec1::<f32>()?;
        let (argmax, _) = scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .expect("non-empty scores");
        Ok(argmax)
    };

    let pairs = [(1usize, 2usize), (2, 3), (3, 4), (4, 1)];
    let mut control_trials = 0usize;
    let mut control_false_flips = 0usize;
    let mut swap_trials = 0usize;
    let mut swap_successes = 0usize;

    for &(ans_a, ans_b) in &pairs {
        let prompt_a = make_prompt(0.05)?;
        let prompt_b = make_prompt(0.08)?;
        let slots_a = make_slots(ans_a)?;
        let slots_b = make_slots(ans_b)?;

        for mode in [SlotMode::Suffix, SlotMode::Prefix, SlotMode::Fixed] {
            let native_a = attach_slots(&prompt_a, &slots_a, mode)?;
            let native_b = attach_slots(&prompt_b, &slots_b, mode)?;
            control_trials += 2;
            if phase2_predict(&native_a)? != ans_a {
                control_false_flips += 1;
            }
            if phase2_predict(&native_b)? != ans_b {
                control_false_flips += 1;
            }

            let swapped_ab = swap_into_sequence(&prompt_a, &slots_b, mode)?;
            let swapped_ba = swap_into_sequence(&prompt_b, &slots_a, mode)?;
            swap_trials += 2;
            if phase2_predict(&swapped_ab)? == ans_b {
                swap_successes += 1;
            }
            if phase2_predict(&swapped_ba)? == ans_a {
                swap_successes += 1;
            }

            let layout = SlotLayout::new(3, 3, mode)?;
            let donor_slice = if mode == SlotMode::Fixed {
                slots_b.narrow(1, 2, 1)?
            } else {
                slots_b.clone()
            };
            let replaced = layout.replace_slots(&native_a, &donor_slice)?;
            assert_eq!(phase2_predict(&replaced)?, ans_b);
        }
    }

    assert_eq!(control_trials, 24);
    assert_eq!(control_false_flips, 0);
    assert_eq!(swap_successes, swap_trials);

    let donor_var = Var::from_tensor(&make_slots(2)?)?;
    let detached = swap_slots(donor_var.as_tensor())?;
    let grads = detached.sum_all()?.backward()?;
    assert!(grads.get(donor_var.as_tensor()).is_none());

    let nan_donor = Tensor::from_vec(vec![0.0f32, f32::NAN, 0.0, 0.0], (1, 2, 2), &Device::Cpu)?;
    assert!(swap_slots(&nan_donor).is_err());

    let s1 = make_slots(1)?;
    let s2 = make_slots(2)?;
    let batched = Tensor::cat(&[&s1, &s2], 0)?;
    let permuted = permute_slots(&batched, &[1, 0])?;
    assert!(max_abs_diff(&permuted.narrow(0, 0, 1)?, &s2)? < 1e-7);
    assert!(max_abs_diff(&permuted.narrow(0, 1, 1)?, &s1)? < 1e-7);
    assert!(permute_slots(&batched, &[0, 2]).is_err());
    Ok(())
}

#[test]
fn fixed_slot_100_step_o1_memory_and_rms_stability() -> Result<()> {
    let vocab = 16usize;
    let hidden = 8usize;
    let e_in = deterministic_embed_table(vocab, hidden)?;
    let rho = embed_rms(&e_in)?;

    let batch = 2usize;
    let prompt_len = 5usize;
    let prompt_data: Vec<f32> = (0..(batch * prompt_len * hidden))
        .map(|i| ((i as f32) * 0.19).cos() * 0.4)
        .collect();
    let prompt = Tensor::from_vec(prompt_data, (batch, prompt_len, hidden), &Device::Cpu)?;
    let expected_bos = prompt.narrow(1, 0, 1)?;
    let expected_tail = prompt.narrow(1, 1, prompt_len - 1)?;

    let cfg = SlotConfig {
        enabled: true,
        mode: SlotMode::Fixed,
        num_slots: 1,
        top_k: 8,
        temperature: 0.7,
        hard_argmax: false,
        rms_eps: 1e-6,
        ..Default::default()
    };

    let init_logits = Tensor::zeros((batch, vocab), DType::F32, &Device::Cpu)?;
    let init_proj = project_slot(&init_logits, &e_in, rho, &cfg)?;
    let mut assembled = attach_slots(&prompt, &init_proj.tensor.unsqueeze(1)?, SlotMode::Fixed)?;
    assert_eq!(assembled.dims(), &[batch, prompt_len + 1, hidden]);

    let mut w_data = Vec::with_capacity(hidden * vocab);
    for d in 0..hidden {
        for v in 0..vocab {
            w_data.push((((d * 11 + v * 5) as f32) * 0.29).sin() * 1.3);
        }
    }
    let lm_head = Tensor::from_vec(w_data, (hidden, vocab), &Device::Cpu)?;

    for step in 0..100usize {
        let pooled = assembled.mean(1)?;
        let step_bias = Tensor::new(((step as f32) * 0.13).sin() * 0.2, &Device::Cpu)?;
        let logits = pooled.matmul(&lm_head)?.broadcast_add(&step_bias)?;

        let proj = project_slot(&logits, &e_in, rho, &cfg)?;
        for (b, rms) in row_rms_vec(&proj.tensor)?.iter().enumerate() {
            assert!(
                (*rms - rho).abs() < 1e-4,
                "step {step} batch {b}: slot RMS ({rms}) deviated from rho ({rho}) by >= 1e-4"
            );
        }

        assembled = overwrite_slot(&assembled, &proj.tensor)?;
        assert_eq!(assembled.dims(), &[batch, prompt_len + 1, hidden]);

        let active_slot = assembled.narrow(1, 1, 1)?.squeeze(1)?;
        for (b, rms) in row_rms_vec(&active_slot)?.iter().enumerate() {
            assert!(
                (*rms - rho).abs() < 1e-4,
                "step {step} batch {b}: active slot RMS ({rms}) != rho ({rho})"
            );
        }
    }

    assert!(max_abs_diff(&assembled.narrow(1, 0, 1)?, &expected_bos)? == 0.0);
    assert!(max_abs_diff(&assembled.narrow(1, 2, prompt_len - 1)?, &expected_tail)? == 0.0);
    Ok(())
}

#[test]
fn reuse_plan_deltaproduct_roundtrip_verify_and_atomic_restore() -> Result<()> {
    let dp_cfg = DeltaProductConfig::rank2(2, 4, 4);
    let prompt_len = 4usize;
    let num_slots = 3usize;

    let prompt_writes: Vec<Vec<Vec<f64>>> = (0..prompt_len)
        .map(|t| {
            vec![
                vec![
                    ((t + 1) as f64) * 0.3,
                    ((t + 2) as f64) * -0.2,
                    0.5,
                    ((t + 3) as f64) * 0.1,
                ],
                vec![0.4, ((t + 1) as f64) * 0.25, -0.3, 0.2],
            ]
        })
        .collect();
    let slot_writes: Vec<Vec<Vec<f64>>> = (0..num_slots)
        .map(|m| {
            vec![
                vec![0.2, ((m + 1) as f64) * 0.4, -0.1, 0.7],
                vec![-0.5, 0.3, ((m + 2) as f64) * 0.2, 0.1],
            ]
        })
        .collect();

    let step_token = |layer: &mut DeltaProductState, vecs: &[Vec<f64>]| -> Result<()> {
        let writes: Vec<Vec<DeltaProductWrite<'_>>> = (0..layer.config().num_heads)
            .map(|_| {
                vec![DeltaProductWrite {
                    key: &vecs[0],
                    value: &vecs[1],
                    beta: 0.9,
                }]
            })
            .collect();
        layer.step_uniform_alpha(0.95, &writes, None)?;
        Ok(())
    };

    // Path A: Reference full re-prefill over [x_1..x_T, z_1..z_M]
    let mut ref_session = Zen8SessionRuntime::new(Zen8RuntimeConfig {
        enabled: true,
        ttt_e2e: None,
        deltaproduct: Some(dp_cfg.clone()),
        num_recurrent_layers: 2,
    })?;
    for tok in prompt_writes.iter().chain(slot_writes.iter()) {
        for layer in &mut ref_session.deltaproduct_layers {
            step_token(layer, tok)?;
        }
    }

    // Path B: Suffix reuse via DeltaProductSnapshot (bit-exact 0.0 drift)
    let mut reuse_session = Zen8SessionRuntime::new(Zen8RuntimeConfig {
        enabled: true,
        ttt_e2e: None,
        deltaproduct: Some(dp_cfg.clone()),
        num_recurrent_layers: 2,
    })?;
    for tok in &prompt_writes {
        for layer in &mut reuse_session.deltaproduct_layers {
            step_token(layer, tok)?;
        }
    }

    let prompt_embeds = Tensor::zeros((1, prompt_len, 4), DType::F32, &Device::Cpu)?;
    let slot_embeds = Tensor::ones((1, num_slots, 4), DType::F32, &Device::Cpu)?;
    let (assembled, plan) = ReusePlan::attach_with_plan(
        &prompt_embeds,
        &slot_embeds,
        &reuse_session.deltaproduct_layers,
        &Device::Cpu,
    )?;
    assert_eq!(assembled.dims(), &[1, prompt_len + num_slots, 4]);
    assert_eq!(plan.prefill_tokens_saved(), prompt_len);
    assert_eq!(plan.incremental_len(), num_slots);
    assert_eq!(plan.slot_positions, prompt_len..(prompt_len + num_slots));
    assert_eq!(plan.recurrent_snapshots.len(), 2);
    plan.verify()?;

    // Advance phase-1 past T, then restore and run ONLY z_1..z_M
    for layer in &mut reuse_session.deltaproduct_layers {
        step_token(layer, &slot_writes[0])?;
        step_token(layer, &slot_writes[1])?;
    }
    assert!(ReusePlan::capture_session(prompt_len, num_slots, &reuse_session, &Device::Cpu).is_err());

    plan.restore_session(&mut reuse_session)?;
    assert_eq!(reuse_session.deltaproduct_layers[0].seqlen_offset(), prompt_len);
    for slot_tok in &slot_writes {
        for layer in &mut reuse_session.deltaproduct_layers {
            step_token(layer, slot_tok)?;
        }
    }
    for (idx, (r_layer, u_layer)) in ref_session
        .deltaproduct_layers
        .iter()
        .zip(reuse_session.deltaproduct_layers.iter())
        .enumerate()
    {
        assert_eq!(r_layer.seqlen_offset(), prompt_len + num_slots);
        assert_eq!(
            r_layer.snapshot().sha256,
            u_layer.snapshot().sha256,
            "layer {idx} suffix reuse diverged from full re-prefill"
        );
    }

    // Path C: RecurrentStateSnapshot-only round-trip
    let mut rec_only_plan = plan.clone();
    rec_only_plan.state_snapshots.clear();
    let mut rec_session = Zen8SessionRuntime::new(Zen8RuntimeConfig {
        enabled: true,
        ttt_e2e: None,
        deltaproduct: Some(dp_cfg.clone()),
        num_recurrent_layers: 2,
    })?;
    rec_only_plan.restore_session(&mut rec_session)?;
    assert_eq!(rec_session.deltaproduct_layers[0].seqlen_offset(), prompt_len);
    for slot_tok in &slot_writes {
        for layer in &mut rec_session.deltaproduct_layers {
            step_token(layer, slot_tok)?;
        }
    }
    for (r_layer, c_layer) in ref_session
        .deltaproduct_layers
        .iter()
        .zip(rec_session.deltaproduct_layers.iter())
    {
        let max_diff = r_layer
            .snapshot()
            .state
            .iter()
            .zip(c_layer.snapshot().state.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_diff < 1e-5);
    }

    // Verify metadata checks (kv_prefix_len == 0, total_seq_len mismatch, slot_positions, parity)
    let mut bad_zero_prefix = plan.clone();
    bad_zero_prefix.kv_prefix_len = 0;
    assert!(bad_zero_prefix.verify().is_err());

    let mut bad_total = plan.clone();
    bad_total.total_seq_len += 1;
    assert!(bad_total.verify().is_err());

    let mut bad_range = plan.clone();
    bad_range.slot_positions = 0..plan.total_seq_len;
    assert!(bad_range.verify().is_err());

    let mut bad_parity = plan.clone();
    bad_parity.recurrent_snapshots.pop();
    assert!(bad_parity.verify().is_err());

    // Layer-count mismatch rejected fail-closed
    let mut single_layer = vec![DeltaProductState::new(dp_cfg.clone())?];
    assert!(plan.restore_layers(&mut single_layer).is_err());
    assert!(rec_only_plan.restore_layers(&mut single_layer).is_err());

    // NaN snapshot rejection in both state_snapshots and recurrent_snapshots
    let mut nan_state_plan = plan.clone();
    nan_state_plan.state_snapshots[1].state[0] = f64::NAN;
    assert!(nan_state_plan.verify().is_err());
    assert!(nan_state_plan.restore_session(&mut reuse_session).is_err());

    let mut nan_rec_plan = rec_only_plan.clone();
    nan_rec_plan.recurrent_snapshots[1].recurrent_state =
        Tensor::from_vec(vec![f32::NAN; 32], (1, 2, 4, 4), &Device::Cpu)?;
    assert!(nan_rec_plan.verify().is_err());
    assert!(nan_rec_plan.restore_session(&mut rec_session).is_err());

    // Mid-layer atomicity: layer 0 is valid, layer 1 has a mismatched shape ->
    // restore_layers MUST fail AND leave layer 0 bit-exact untouched!
    let mut atomic_layers = vec![
        DeltaProductState::new(dp_cfg.clone())?,
        DeltaProductState::new(DeltaProductConfig::rank2(3, 4, 4))?, // layer 1 has 3 heads != 2
    ];
    step_token(&mut atomic_layers[0], &slot_writes[0])?;
    step_token(&mut atomic_layers[1], &slot_writes[0])?;
    let layer0_before = atomic_layers[0].snapshot();
    let layer1_before = atomic_layers[1].snapshot();

    // Test atomicity via state_snapshots path
    assert!(plan.restore_layers(&mut atomic_layers).is_err());
    assert_eq!(atomic_layers[0].snapshot().sha256, layer0_before.sha256);
    assert_eq!(atomic_layers[0].seqlen_offset(), layer0_before.seqlen_offset);
    assert_eq!(atomic_layers[1].snapshot().sha256, layer1_before.sha256);

    // Test atomicity via recurrent_snapshots-only path
    assert!(rec_only_plan.restore_layers(&mut atomic_layers).is_err());
    assert_eq!(atomic_layers[0].snapshot().sha256, layer0_before.sha256);
    assert_eq!(atomic_layers[0].seqlen_offset(), layer0_before.seqlen_offset);
    assert_eq!(atomic_layers[1].snapshot().sha256, layer1_before.sha256);
    Ok(())
}

#[test]
fn adaptive_halt_entropy_triggers_on_peaked_and_guards_invalid_thresholds() -> Result<()> {
    let e_in = Tensor::from_vec(
        vec![
            1.0f32, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0, //
        ],
        (4, 4),
        &Device::Cpu,
    )?;
    let rho = embed_rms(&e_in)?;
    let cfg = SlotConfig {
        enabled: true,
        top_k: 4,
        temperature: 1.0,
        adaptive_halt_entropy: Some(0.1),
        ..Default::default()
    };

    let uniform = Tensor::zeros((2, 4), DType::F32, &Device::Cpu)?;
    let proj_unif = project_slot(&uniform, &e_in, rho, &cfg)?;
    assert!(!cfg.should_halt_phase1(&proj_unif));
    assert_eq!(cfg.should_halt_batch(&proj_unif), vec![false, false]);

    let mixed = Tensor::from_vec(
        vec![10.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        (2, 4),
        &Device::Cpu,
    )?;
    let proj_mixed = project_slot(&mixed, &e_in, rho, &cfg)?;
    assert!(!cfg.should_halt_phase1(&proj_mixed));
    assert_eq!(cfg.should_halt_batch(&proj_mixed), vec![true, false]);

    let peaked = Tensor::from_vec(
        vec![10.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 12.0],
        (2, 4),
        &Device::Cpu,
    )?;
    let proj_peaked = project_slot(&peaked, &e_in, rho, &cfg)?;
    assert!(cfg.should_halt_phase1(&proj_peaked));
    assert_eq!(cfg.should_halt_batch(&proj_peaked), vec![true, true]);

    // Guard against unvalidated non-finite or negative adaptive_halt_entropy thresholds
    for bad_th in [f32::INFINITY, f32::NAN, -1.0] {
        let bad_cfg = SlotConfig {
            adaptive_halt_entropy: Some(bad_th),
            ..cfg.clone()
        };
        assert!(!bad_cfg.should_halt_phase1(&proj_peaked));
        assert_eq!(bad_cfg.should_halt_batch(&proj_peaked), vec![false, false]);
    }
    Ok(())
}
