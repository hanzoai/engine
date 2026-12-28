use std::mem::size_of;

use hanzo_wgpu::{
    lora_backward, lora_forward, matmul_f32, q4_dequantize, q4_gemv, q4_pack, rmsnorm, sdpa_causal,
    validate_all_shaders, validate_task_policy, validate_wgsl_shader, CommunityTaskExecutor,
    CommunityTaskRequest, ComputeTier, LoraBackwardParams, MatmulParams, Q4GemvParams,
    RmsNormParams, SdpaParams, ShaderSpec, TaskKind, TaskOutput, TaskPayload, WgpuBackendKind,
    WgpuError, ALL_SHADERS, PROTOCOL_VERSION, Q4_DEFAULT_GROUP_SIZE,
};

/// Deterministic LCG pseudo-random f32 generator in `[-1.0, 1.0]` for reproducible tests.
fn det_vec(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let bits = ((state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
            bits * 2.0 - 1.0
        })
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn wgsl_all_five_shaders_pass_strict_naga_and_baseline_webgpu_validation() {
    assert_eq!(ALL_SHADERS.len(), 5);

    // Uniform struct sizes must be exact multiples of 16 bytes for WGSL uniform buffers.
    assert_eq!(size_of::<MatmulParams>(), 16);
    assert_eq!(size_of::<Q4GemvParams>(), 16);
    assert_eq!(size_of::<RmsNormParams>(), 16);
    assert_eq!(size_of::<SdpaParams>(), 32);
    assert_eq!(size_of::<LoraBackwardParams>(), 32);

    let reports = validate_all_shaders().expect("all 5 WGSL shaders must validate cleanly");
    assert_eq!(reports.len(), 5);

    let names: Vec<&str> = reports.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(
        names,
        vec!["matmul_f32", "q4_gemv", "rmsnorm", "sdpa", "lora_backward"]
    );

    for report in &reports {
        assert_eq!(report.sha256.len(), 64);
        assert_eq!(report.uniform_bindings, 1);
        assert_eq!(report.uniform_size_bytes % 16, 0);
        assert!(report.storage_bindings <= 8);
        assert!(!report.entry_points.is_empty());
    }
}

#[test]
fn wgsl_validator_rejects_non_baseline_extensions_and_bad_syntax() {
    let ext_shader = ShaderSpec {
        name: "bad_ext",
        file: "bad_ext.wgsl",
        source: "enable f16;\n@compute @workgroup_size(1) fn main() {}\n",
        entry_points: &["main"],
        workgroup_size: [1, 1, 1],
        uniform_size_bytes: 16,
        storage_bindings: 0,
        description: "extension test",
    };
    let err = validate_wgsl_shader(&ext_shader).unwrap_err();
    assert!(matches!(err, WgpuError::ShaderValidation { .. }));

    let broken_shader = ShaderSpec {
        name: "broken_syntax",
        file: "broken.wgsl",
        source: "@compute @workgroup_size(1) fn main( { broken }",
        entry_points: &["main"],
        workgroup_size: [1, 1, 1],
        uniform_size_bytes: 16,
        storage_bindings: 0,
        description: "syntax test",
    };
    let err = validate_wgsl_shader(&broken_shader).unwrap_err();
    assert!(matches!(err, WgpuError::ShaderParse { .. }));
}

#[test]
fn numeric_matmul_f32_arbitrary_and_tiled_shapes() {
    for &(m, n, k) in &[(16, 16, 16), (19, 17, 23), (35, 29, 41), (1, 13, 33)] {
        let a = det_vec(m * k, (m * 101 + k) as u64);
        let b = det_vec(k * n, (k * 211 + n) as u64);
        let got = matmul_f32(&a, &b, m, n, k).expect("matmul_f32 succeeds");

        // Independent f64 oracle
        let mut expected = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut sum = 0.0f64;
                for i in 0..k {
                    sum += (a[r * k + i] as f64) * (b[i * n + c] as f64);
                }
                expected[r * n + c] = sum as f32;
            }
        }

        let err = max_abs_diff(&got, &expected);
        assert!(
            err < 1e-5,
            "matmul_f32 ({m}x{k} @ {k}x{n}) max_abs_diff={err} >= 1e-5"
        );
    }
}

#[test]
fn numeric_q4_pack_and_q4_gemv_accuracy_within_4bit_bound() {
    // Test both exact multiple of group_size=32 and arbitrary tail (k=70).
    for &(m, k) in &[(12, 64), (9, 70)] {
        let w = det_vec(m * k, (m * 313 + k) as u64);
        let x = det_vec(k, (k * 419) as u64);

        let q4 = q4_pack(&w, m, k, Q4_DEFAULT_GROUP_SIZE).expect("q4_pack succeeds");
        let w_deq = q4_dequantize(&q4);

        // Verify per-element dequantization error is strictly within half a quantization step.
        // Since weights are in [-1, 1], max group range <= 2.0, half step <= 2.0 / 30.0 = 0.0667.
        let max_deq_err = max_abs_diff(&w, &w_deq);
        assert!(
            max_deq_err <= (2.0 / 30.0) + 1e-5,
            "Q4 dequant error {max_deq_err} exceeded theoretical half-step bound"
        );

        // Exact parity between fused q4_gemv and dense matmul(dequant(W_q4), x).
        let y_q4 = q4_gemv(&q4, &x).expect("q4_gemv succeeds");
        let y_deq_dense = matmul_f32(&w_deq, &x, m, 1, k).expect("dense deq matmul");
        let fused_err = max_abs_diff(&y_q4, &y_deq_dense);
        assert!(
            fused_err < 1e-5,
            "q4_gemv vs dequant dense matmul diff={fused_err} >= 1e-5"
        );

        // Bound against full-precision W @ x: |e^T x| <= sum_j |e_j| * |x_j| <= max_deq_err * ||x||_1.
        let y_fp32 = matmul_f32(&w, &x, m, 1, k).expect("fp32 matmul");
        let l1_x: f32 = x.iter().map(|v| v.abs()).sum();
        let fp32_err = max_abs_diff(&y_q4, &y_fp32);
        assert!(
            fp32_err <= max_deq_err * l1_x + 1e-4,
            "q4_gemv error {fp32_err} exceeded analytic bound {}",
            max_deq_err * l1_x
        );
    }
}

#[test]
fn numeric_rmsnorm_matches_f64_oracle_within_1e6() {
    let rows = 5;
    let cols = 300; // > WG_SIZE=256 to exercise multi-stride reduction
    let eps = 1e-6f32;
    let x = det_vec(rows * cols, 777);
    let weight = det_vec(cols, 888);

    let got = rmsnorm(&x, &weight, rows, cols, eps).expect("rmsnorm succeeds");

    let mut expected = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let mut sq = 0.0f64;
        for c in 0..cols {
            let v = x[r * cols + c] as f64;
            sq += v * v;
        }
        let inv_rms = 1.0f64 / (sq / (cols as f64) + eps as f64).sqrt();
        for c in 0..cols {
            expected[r * cols + c] =
                ((x[r * cols + c] as f64) * inv_rms * (weight[c] as f64)) as f32;
        }
    }

    let err = max_abs_diff(&got, &expected);
    assert!(err < 1e-6, "rmsnorm max_abs_diff={err} >= 1e-6");

    // Unit-weight RMS of each normalized row must equal ~1.0.
    let ones = vec![1.0f32; cols];
    let unit_normed = rmsnorm(&x, &ones, rows, cols, eps).expect("unit rmsnorm");
    for r in 0..rows {
        let mean_sq = unit_normed[r * cols..(r + 1) * cols]
            .iter()
            .map(|v| v * v)
            .sum::<f32>()
            / (cols as f32);
        assert!(
            (mean_sq - 1.0).abs() < 1e-4,
            "row {r} unit RMS^2={mean_sq} not ~1.0"
        );
    }
}

#[test]
fn numeric_sdpa_causal_masking_softmax_sum_stability_and_kv_offset() {
    let num_heads = 2;
    let seq_len = 8;
    let head_dim = 16;

    let q = det_vec(num_heads * seq_len * head_dim, 1001);
    let k = det_vec(num_heads * seq_len * head_dim, 1002);
    let v = det_vec(num_heads * seq_len * head_dim, 1003);

    // 1. Softmax sum = 1.0 check: V = all 1s => output must be all 1s.
    let ones_v = vec![1.0f32; num_heads * seq_len * head_dim];
    let out_ones = sdpa_causal(
        &q, &k, &ones_v, num_heads, seq_len, seq_len, head_dim, true, 0,
    )
    .expect("sdpa ones");
    for (idx, &val) in out_ones.iter().enumerate() {
        assert!(
            (val - 1.0).abs() < 1e-6,
            "softmax sum invariant violated at {idx}: {val}"
        );
    }

    // 2. Causal masking check: mutating future positions k_pos > 3 must NOT change q_pos <= 3.
    let baseline =
        sdpa_causal(&q, &k, &v, num_heads, seq_len, seq_len, head_dim, true, 0).expect("sdpa");
    let mut k_mut = k.clone();
    let mut v_mut = v.clone();
    for h in 0..num_heads {
        for pos in 4..seq_len {
            for d in 0..head_dim {
                let idx = (h * seq_len + pos) * head_dim + d;
                k_mut[idx] = 42.0;
                v_mut[idx] = -99.0;
            }
        }
    }
    let mutated = sdpa_causal(
        &q, &k_mut, &v_mut, num_heads, seq_len, seq_len, head_dim, true, 0,
    )
    .expect("sdpa mutated");
    for h in 0..num_heads {
        for pos in 0..=3 {
            let start = (h * seq_len + pos) * head_dim;
            let end = start + head_dim;
            let diff = max_abs_diff(&baseline[start..end], &mutated[start..end]);
            assert_eq!(diff, 0.0, "future KV leaked into causal q_pos={pos}");
        }
    }

    // 3. Numerical stability with extreme logits (scores > 1000 would overflow naive exp).
    let q_huge: Vec<f32> = q.iter().map(|&x| x * 100.0).collect();
    let k_huge: Vec<f32> = k.iter().map(|&x| x * 100.0).collect();
    let out_huge = sdpa_causal(
        &q_huge, &k_huge, &v, num_heads, seq_len, seq_len, head_dim, true, 0,
    )
    .expect("sdpa extreme logits");
    assert!(
        out_huge.iter().all(|x| x.is_finite()),
        "online max subtraction produced non-finite value on extreme logits"
    );

    // 4. KV-cache single-token decode (seq_q=1, kv_offset=5) matches prefill row q_pos=5.
    let target_pos = 5;
    let mut q_step = Vec::with_capacity(num_heads * head_dim);
    for h in 0..num_heads {
        let start = (h * seq_len + target_pos) * head_dim;
        q_step.extend_from_slice(&q[start..start + head_dim]);
    }
    let out_step = sdpa_causal(
        &q_step, &k, &v, num_heads, 1, seq_len, head_dim, true, target_pos,
    )
    .expect("sdpa kv decode");
    for h in 0..num_heads {
        let prefill_row = &baseline
            [(h * seq_len + target_pos) * head_dim..(h * seq_len + target_pos + 1) * head_dim];
        let decode_row = &out_step[h * head_dim..(h + 1) * head_dim];
        let diff = max_abs_diff(prefill_row, decode_row);
        assert!(diff < 1e-6, "kv_offset decode mismatch: {diff}");
    }
}

#[test]
fn numeric_lora_backward_matches_finite_difference_gradients_within_1e4() {
    let batch = 4;
    let in_dim = 11;
    let out_dim = 9;
    let rank = 6;
    let alpha = 15.0f32;

    let x = det_vec(batch * in_dim, 2001);
    let a = det_vec(rank * in_dim, 2002);
    let b = det_vec(out_dim * rank, 2003);
    let dy = det_vec(batch * out_dim, 2004);

    let grads = lora_backward(&x, &a, &b, &dy, batch, in_dim, out_dim, rank, alpha)
        .expect("lora_backward succeeds");

    // Helper: scalar objective L(A, B) = sum(lora_forward(X, A, B) * dY) computed in f64
    // so central finite differences are accurate to ~1e-6 without f32 cancellation noise.
    let eval_loss_f64 = |a_buf: &[f64], b_buf: &[f64]| -> f64 {
        let scale = (alpha as f64) / (rank as f64);
        let mut h = vec![0.0f64; batch * rank];
        for t in 0..batch {
            for r in 0..rank {
                let mut acc = 0.0f64;
                for i in 0..in_dim {
                    acc += (x[t * in_dim + i] as f64) * a_buf[r * in_dim + i];
                }
                h[t * rank + r] = acc;
            }
        }
        let mut loss = 0.0f64;
        for t in 0..batch {
            for o in 0..out_dim {
                let mut y_to = 0.0f64;
                for r in 0..rank {
                    y_to += h[t * rank + r] * b_buf[o * rank + r];
                }
                loss += (y_to * scale) * (dy[t * out_dim + o] as f64);
            }
        }
        loss
    };

    // Sanity check lora_forward matches f64 objective
    let y_fwd = lora_forward(&x, &a, &b, batch, in_dim, out_dim, rank, alpha).expect("lora_fwd");
    let fwd_loss: f64 = y_fwd
        .iter()
        .zip(dy.iter())
        .map(|(&y, &g)| (y as f64) * (g as f64))
        .sum();
    let a64: Vec<f64> = a.iter().map(|&v| v as f64).collect();
    let b64: Vec<f64> = b.iter().map(|&v| v as f64).collect();
    assert!((fwd_loss - eval_loss_f64(&a64, &b64)).abs() < 1e-4);

    let eps = 1e-5f64;

    // Finite-difference check for every element of dB
    let mut max_db_err = 0.0f32;
    let mut b_work = b64.clone();
    for idx in 0..b_work.len() {
        let orig = b_work[idx];
        b_work[idx] = orig + eps;
        let l_plus = eval_loss_f64(&a64, &b_work);
        b_work[idx] = orig - eps;
        let l_minus = eval_loss_f64(&a64, &b_work);
        b_work[idx] = orig;

        let num_grad = ((l_plus - l_minus) / (2.0 * eps)) as f32;
        let err = (grads.db[idx] - num_grad).abs();
        if err > max_db_err {
            max_db_err = err;
        }
    }
    assert!(
        max_db_err < 1e-4,
        "LoRA dB finite-difference max_err={max_db_err} >= 1e-4"
    );

    // Finite-difference check for every element of dA
    let mut max_da_err = 0.0f32;
    let mut a_work = a64.clone();
    for idx in 0..a_work.len() {
        let orig = a_work[idx];
        a_work[idx] = orig + eps;
        let l_plus = eval_loss_f64(&a_work, &b64);
        a_work[idx] = orig - eps;
        let l_minus = eval_loss_f64(&a_work, &b64);
        a_work[idx] = orig;

        let num_grad = ((l_plus - l_minus) / (2.0 * eps)) as f32;
        let err = (grads.da[idx] - num_grad).abs();
        if err > max_da_err {
            max_da_err = err;
        }
    }
    assert!(
        max_da_err < 1e-4,
        "LoRA dA finite-difference max_err={max_da_err} >= 1e-4"
    );
}

#[test]
fn community_task_executor_runs_all_four_typed_workloads() {
    let executor =
        CommunityTaskExecutor::cpu_reference(ComputeTier::Tier2Desktop).expect("cpu executor");

    // 1. inference_shard
    let k = 64;
    let m = 8;
    let proj_q4 = q4_pack(&det_vec(m * k, 3001), m, k, Q4_DEFAULT_GROUP_SIZE).unwrap();
    let req_inf = CommunityTaskRequest {
        protocol_version: PROTOCOL_VERSION.to_string(),
        task_id: "zen8-shard-001".to_string(),
        kind: "inference_shard".to_string(),
        dataset_split: Some("public_dev".to_string()),
        command: None,
        shell: None,
        payload: TaskPayload::InferenceShard {
            hidden: det_vec(k, 3002),
            norm_weight: vec![1.0; k],
            eps: 1e-6,
            proj_q4,
        },
    };
    let receipt_inf = executor.execute(&req_inf).expect("inference_shard ok");
    assert_eq!(receipt_inf.kind, TaskKind::InferenceShard);
    assert_eq!(receipt_inf.backend, WgpuBackendKind::CpuReference);
    assert_eq!(receipt_inf.shader_digests.len(), 5);
    assert_eq!(receipt_inf.output_digest_sha256.len(), 64);
    assert!(matches!(
        receipt_inf.output,
        TaskOutput::InferenceShard { ref logits } if logits.len() == m
    ));

    // 2. lora_step
    let req_lora = CommunityTaskRequest {
        protocol_version: PROTOCOL_VERSION.to_string(),
        task_id: "zen8-lora-002".to_string(),
        kind: "lora_step".to_string(),
        dataset_split: Some("community_train".to_string()),
        command: None,
        shell: None,
        payload: TaskPayload::LoraStep {
            batch: 2,
            in_dim: 8,
            out_dim: 6,
            rank: 4,
            alpha: 8.0,
            x: det_vec(16, 3010),
            a: det_vec(32, 3011),
            b: det_vec(24, 3012),
            dy: det_vec(12, 3013),
        },
    };
    let receipt_lora = executor.execute(&req_lora).expect("lora_step ok");
    assert_eq!(receipt_lora.kind, TaskKind::LoraStep);
    assert_eq!(receipt_lora.elements_computed, 6 * 4 + 4 * 8);

    // 3. hmem_embed
    let req_embed = CommunityTaskRequest {
        protocol_version: PROTOCOL_VERSION.to_string(),
        task_id: "zen8-hmem-003".to_string(),
        kind: "hmem_embed".to_string(),
        dataset_split: None,
        command: None,
        shell: None,
        payload: TaskPayload::HmemEmbed {
            rows: 3,
            in_dim: 12,
            embed_dim: 16,
            x: det_vec(36, 3020),
            proj_w: det_vec(12 * 16, 3021),
            norm_weight: vec![1.0; 16],
            eps: 1e-6,
        },
    };
    let receipt_embed = executor.execute(&req_embed).expect("hmem_embed ok");
    assert_eq!(receipt_embed.kind, TaskKind::HmemEmbed);
    if let TaskOutput::HmemEmbed { embeddings } = &receipt_embed.output {
        for r in 0..3 {
            let norm: f32 = embeddings[r * 16..(r + 1) * 16]
                .iter()
                .map(|v| v * v)
                .sum::<f32>()
                .sqrt();
            assert!(
                (norm - 1.0).abs() < 1e-5,
                "HMEM embedding row {r} not unit norm: {norm}"
            );
        }
    } else {
        panic!("expected HmemEmbed output");
    }

    // 4. verifier_eval
    let q = det_vec(2 * 4 * 8, 3030);
    let k_mat = det_vec(2 * 4 * 8, 3031);
    let v_mat = det_vec(2 * 4 * 8, 3032);
    let ref_out = sdpa_causal(&q, &k_mat, &v_mat, 2, 4, 4, 8, true, 0).unwrap();
    let req_ver = CommunityTaskRequest {
        protocol_version: PROTOCOL_VERSION.to_string(),
        task_id: "zen8-verifier-004".to_string(),
        kind: "verifier_eval".to_string(),
        dataset_split: Some("public_verifier".to_string()),
        command: None,
        shell: None,
        payload: TaskPayload::VerifierEval {
            num_heads: 2,
            seq_q: 4,
            seq_kv: 4,
            head_dim: 8,
            q,
            k: k_mat,
            v: v_mat,
            reference_out: ref_out,
        },
    };
    let receipt_ver = executor.execute(&req_ver).expect("verifier_eval ok");
    assert_eq!(receipt_ver.kind, TaskKind::VerifierEval);
    if let TaskOutput::VerifierEval { max_abs_diff, .. } = receipt_ver.output {
        assert!(max_abs_diff < 1e-6);
    } else {
        panic!("expected VerifierEval output");
    }
}

#[test]
fn community_task_executor_fail_closed_rejects_shell_and_blind_holdouts() {
    let executor =
        CommunityTaskExecutor::cpu_reference(ComputeTier::Tier0Browser).expect("cpu executor");

    let valid_payload = TaskPayload::HmemEmbed {
        rows: 1,
        in_dim: 4,
        embed_dim: 4,
        x: vec![1.0; 4],
        proj_w: vec![1.0; 16],
        norm_weight: vec![1.0; 4],
        eps: 1e-6,
    };

    // Reject explicit `command` field.
    let shell_cmd = CommunityTaskRequest {
        protocol_version: PROTOCOL_VERSION.to_string(),
        task_id: "task-shell-1".to_string(),
        kind: "hmem_embed".to_string(),
        dataset_split: None,
        command: Some("uname -a".to_string()),
        shell: None,
        payload: valid_payload.clone(),
    };
    assert!(matches!(
        executor.execute(&shell_cmd),
        Err(WgpuError::PolicyViolation { .. })
    ));

    // Reject explicit `shell` field.
    let shell_field = CommunityTaskRequest {
        protocol_version: PROTOCOL_VERSION.to_string(),
        task_id: "task-shell-2".to_string(),
        kind: "hmem_embed".to_string(),
        dataset_split: None,
        command: None,
        shell: Some("/bin/sh -c id".to_string()),
        payload: valid_payload.clone(),
    };
    assert!(matches!(
        executor.execute(&shell_field),
        Err(WgpuError::PolicyViolation { .. })
    ));

    // Reject shell-like task kinds.
    for bad_kind in ["shell", "exec", "bash", "cmd", "eval_code"] {
        let req = CommunityTaskRequest {
            protocol_version: PROTOCOL_VERSION.to_string(),
            task_id: "task-bad-kind".to_string(),
            kind: bad_kind.to_string(),
            dataset_split: None,
            command: None,
            shell: None,
            payload: valid_payload.clone(),
        };
        assert!(
            matches!(
                validate_task_policy(&req),
                Err(WgpuError::PolicyViolation { .. })
            ),
            "kind '{bad_kind}' must be rejected as PolicyViolation"
        );
    }

    // Reject blind / sealed / private holdout splits.
    for bad_split in [
        "blind_holdout",
        "sealed_holdout_v1",
        "zen8-private-holdout",
        "BLIND_EVAL",
    ] {
        let req = CommunityTaskRequest {
            protocol_version: PROTOCOL_VERSION.to_string(),
            task_id: "task-split-check".to_string(),
            kind: "hmem_embed".to_string(),
            dataset_split: Some(bad_split.to_string()),
            command: None,
            shell: None,
            payload: valid_payload.clone(),
        };
        assert!(
            matches!(
                executor.execute(&req),
                Err(WgpuError::PolicyViolation { .. })
            ),
            "dataset_split '{bad_split}' must be rejected"
        );
    }

    // Reject holdout reference in task_id.
    let holdout_id = CommunityTaskRequest {
        protocol_version: PROTOCOL_VERSION.to_string(),
        task_id: "zen8-blind-holdout-42".to_string(),
        kind: "hmem_embed".to_string(),
        dataset_split: None,
        command: None,
        shell: None,
        payload: valid_payload.clone(),
    };
    assert!(matches!(
        executor.execute(&holdout_id),
        Err(WgpuError::PolicyViolation { .. })
    ));

    // Reject mismatched kind vs payload.
    let mismatched = CommunityTaskRequest {
        protocol_version: PROTOCOL_VERSION.to_string(),
        task_id: "task-mismatch".to_string(),
        kind: "lora_step".to_string(),
        dataset_split: None,
        command: None,
        shell: None,
        payload: valid_payload.clone(),
    };
    assert!(matches!(
        executor.execute(&mismatched),
        Err(WgpuError::PolicyViolation { .. })
    ));

    // Reject unknown protocol version.
    let bad_proto = CommunityTaskRequest {
        protocol_version: "community-zen8/v0".to_string(),
        task_id: "task-proto".to_string(),
        kind: "hmem_embed".to_string(),
        dataset_split: None,
        command: None,
        shell: None,
        payload: valid_payload,
    };
    assert!(matches!(
        executor.execute(&bad_proto),
        Err(WgpuError::PolicyViolation { .. })
    ));
}

#[cfg(feature = "native-wgpu")]
#[test]
#[ignore = "requires explicit GPU authorization via Science gpu-jobs or HANZO_WGPU_LIVE_GPU=1"]
fn live_wgpu_adapter_parity_all_five_kernels() {
    if std::env::var("HANZO_WGPU_LIVE_GPU").as_deref() != Ok("1") {
        return;
    }

    let ctx = hanzo_wgpu::WgpuContext::new_blocking(wgpu::PowerPreference::LowPower)
        .expect("wgpu adapter");

    // 1. matmul_f32
    let a = det_vec(19 * 23, 1);
    let b = det_vec(23 * 17, 2);
    let gpu_c = ctx.matmul_f32(&a, &b, 19, 17, 23).unwrap();
    let cpu_c = matmul_f32(&a, &b, 19, 17, 23).unwrap();
    assert!(max_abs_diff(&gpu_c, &cpu_c) < 1e-4);

    // 2. q4_gemv
    let w = det_vec(12 * 64, 3);
    let x = det_vec(64, 4);
    let q4 = q4_pack(&w, 12, 64, Q4_DEFAULT_GROUP_SIZE).unwrap();
    let gpu_y = ctx.q4_gemv(&q4, &x).unwrap();
    let cpu_y = q4_gemv(&q4, &x).unwrap();
    assert!(max_abs_diff(&gpu_y, &cpu_y) < 1e-4);

    // 3. rmsnorm
    let rx = det_vec(4 * 128, 5);
    let rw = det_vec(128, 6);
    let gpu_rms = ctx.rmsnorm(&rx, &rw, 4, 128, 1e-6).unwrap();
    let cpu_rms = rmsnorm(&rx, &rw, 4, 128, 1e-6).unwrap();
    assert!(max_abs_diff(&gpu_rms, &cpu_rms) < 1e-5);

    // 4. sdpa_causal
    let q = det_vec(2 * 8 * 16, 7);
    let k = det_vec(2 * 8 * 16, 8);
    let v = det_vec(2 * 8 * 16, 9);
    let gpu_o = ctx.sdpa_causal(&q, &k, &v, 2, 8, 8, 16, true, 0).unwrap();
    let cpu_o = sdpa_causal(&q, &k, &v, 2, 8, 8, 16, true, 0).unwrap();
    assert!(max_abs_diff(&gpu_o, &cpu_o) < 1e-4);

    // 5. lora_backward
    let lx = det_vec(4 * 16, 10);
    let la = det_vec(6 * 16, 11);
    let lb = det_vec(12 * 6, 12);
    let ldy = det_vec(4 * 12, 13);
    let gpu_g = ctx
        .lora_backward(&lx, &la, &lb, &ldy, 4, 16, 12, 6, 12.0)
        .unwrap();
    let cpu_g = lora_backward(&lx, &la, &lb, &ldy, 4, 16, 12, 6, 12.0).unwrap();
    assert!(max_abs_diff(&gpu_g.h, &cpu_g.h) < 1e-4);
    assert!(max_abs_diff(&gpu_g.db, &cpu_g.db) < 1e-4);
    assert!(max_abs_diff(&gpu_g.da, &cpu_g.da) < 1e-4);
}
