use super::helpers::{
    build_gathered_causal_mask, format_sdpa_output_for_mask, format_token_major_output_for_mask,
    resolve_decode_kv_len, try_paged_lsa,
};
use super::*;

/// Simulate the canonical caller reshape used in `Qwen3_5TextModel::FullAttention`,
/// `Qwen3_5MoeTextModel`, `Qwen3Next`, `Llama`, `Qwen3`, etc.:
/// `!matches!(mask, None)` -> `y.transpose(1, 2)?.reshape((b, s, ()))?`,
/// `None` -> `y.reshape((b, s, ()))?`.
fn caller_reshape(y: Tensor, mask: &AttentionMask, b_sz: usize, seq_len: usize) -> Result<Tensor> {
    if !matches!(mask, AttentionMask::None) {
        y.transpose(1, 2)?.reshape((b_sz, seq_len, ()))
    } else {
        y.reshape((b_sz, seq_len, ()))
    }
}

/// Regression test for Bug #1 (FlashInfer paged prefill returning 3D `[B*S, H, D]` for
/// `AttentionMask::CausalFlash`, causing callers to transpose `(H, D)`!) and Bug #2
/// (gathered-prefix / chunked-prefill SDPA returning 4D `[B, H, S, D]` for
/// `AttentionMask::None`, causing callers to skip `.transpose(1, 2)` and scramble `(H, S)`!).
#[test]
fn paged_attention_output_formatting_matches_caller_contract_across_all_masks() -> Result<()> {
    let dev = Device::Cpu;
    let custom_mask = AttentionMask::Custom(Tensor::zeros((1, 1), DType::F32, &dev)?);

    for (b_sz, seq_len, heads, head_dim) in [
        (1usize, 8usize, 8usize, 16usize), // single-seq Qwen3.5 Chunk 1 / Chunk 2
        (4, 8, 8, 16),                     // multi-seq `--max-seqs 4` batch
        (4, 1, 8, 16),                     // multi-seq decode / 1-token suffix
        (1, 1, 8, 16),                     // single-seq 1-token first prompt / decode
    ] {
        // Construct an unambiguous ground-truth tensor in `[B, S, H, D]` where every element
        // encodes `(b, s, h, d)` uniquely.
        let mut expected_bshd = Vec::with_capacity(b_sz * seq_len * heads * head_dim);
        for b in 0..b_sz {
            for s in 0..seq_len {
                for h in 0..heads {
                    for d in 0..head_dim {
                        expected_bshd.push(((b * 10_000 + s * 1_000 + h * 100 + d) as f32) * 0.01);
                    }
                }
            }
        }
        let expected_flat = Tensor::from_vec(
            expected_bshd.clone(),
            (b_sz, seq_len, heads * head_dim),
            &dev,
        )?
        .flatten_all()?
        .to_vec1::<f32>()?;

        // Head-major 4D `[B, H, S, D]` (as returned by `Sdpa::run_attention`).
        let sdpa_4d = Tensor::from_vec(
            expected_bshd.clone(),
            (b_sz, seq_len, heads, head_dim),
            &dev,
        )?
        .transpose(1, 2)?
        .contiguous()?;
        // Token-major 3D `[B * S, H, D]` (as returned by `flashinfer_prefill_scaled`).
        let token_major_3d =
            Tensor::from_vec(expected_bshd, (b_sz * seq_len, heads, head_dim), &dev)?;

        for mask in [
            AttentionMask::CausalFlash,
            custom_mask.clone(),
            AttentionMask::None,
        ] {
            let from_sdpa = format_sdpa_output_for_mask(
                sdpa_4d.clone(),
                &mask,
                b_sz,
                seq_len,
                heads,
                head_dim,
            )?;
            let got_sdpa = caller_reshape(from_sdpa, &mask, b_sz, seq_len)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(
                got_sdpa, expected_flat,
                "SDPA output layout mismatch for mask={mask:?} shape=({b_sz},{seq_len},{heads},{head_dim})"
            );

            let from_fi = format_token_major_output_for_mask(
                token_major_3d.clone(),
                &mask,
                b_sz,
                seq_len,
                heads,
                head_dim,
            )?;
            let got_fi = caller_reshape(from_fi, &mask, b_sz, seq_len)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(
                got_fi, expected_flat,
                "FlashInfer token-major output layout mismatch for mask={mask:?} shape=({b_sz},{seq_len},{heads},{head_dim})"
            );
        }
    }
    Ok(())
}

/// Heterogeneous multi-seq gathered-KV batches (e.g., 4 sequences with different prefix hit
/// lengths sharing a suffix length of 4) must receive a per-row 4D causal + valid-KV mask so
/// shorter rows neither attend future tokens nor attend right-padded zero KV slots.
#[test]
fn gathered_causal_mask_isolates_heterogeneous_multiseq_kv_lengths() -> Result<()> {
    let dev = Device::Cpu;
    let kv_lens = [6usize, 10, 8, 12];
    let query_lens = [4usize, 4, 4, 4];
    let seq_len = 4;
    let max_kv = 12;

    let mask = build_gathered_causal_mask(
        AttentionMask::None,
        &kv_lens,
        &query_lens,
        seq_len,
        max_kv,
        None,
        true,
        &dev,
        DType::F32,
    )?;
    let AttentionMask::Custom(t) = mask else {
        panic!("expected Custom 4D mask for heterogeneous multi-seq kv_lens");
    };
    assert_eq!(t.dims(), &[4, 1, 4, 12]);
    let vals = t.squeeze(1)?.to_vec3::<f32>()?;
    for (b, (&kv_len, &q_len)) in kv_lens.iter().zip(query_lens.iter()).enumerate() {
        let past = kv_len - q_len;
        for q in 0..seq_len {
            let max_allowed = past + q;
            for k in 0..max_kv {
                let allowed = k < kv_len && k <= max_allowed;
                assert_eq!(
                    vals[b][q][k].is_finite(),
                    allowed,
                    "row={b} q={q} k={k} kv_len={kv_len} past={past}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn decode_kv_len_uses_max_verify_context_len() -> Result<()> {
    let mut meta = PagedAttentionInputMetadata::dummy(&Device::Cpu)?;
    // Simulate 16 staged speculative tokens at base_len = 8192: [8193..=8208].
    let staged_lens: Vec<usize> = (8193..=8208).collect();
    meta.full_paged_context_lens_cpu = Some(staged_lens.clone());
    meta.full_max_context_len = Some(8208);
    assert_eq!(resolve_decode_kv_len(&meta, true, None), 8208);

    // Even when CPU vector is absent and only device tensor is passed, max() must win over first().
    meta.full_paged_context_lens_cpu = None;
    meta.full_max_context_len = None;
    let staged_u32: Vec<u32> = staged_lens.iter().map(|&v| v as u32).collect();
    let dev_lens = Tensor::from_vec(staged_u32, (16,), &Device::Cpu)?;
    assert_eq!(resolve_decode_kv_len(&meta, true, Some(&dev_lens)), 8208);
    Ok(())
}

#[test]
fn try_paged_lsa_bypasses_concurrent_multi_sequence_batches() -> Result<()> {
    let dev = Device::Cpu;
    let q = Tensor::zeros((2, 4, 1, 16), DType::F32, &dev)?;
    let kc = Tensor::zeros((4, 2, 16, 16), DType::F32, &dev)?;
    let vc = Tensor::zeros((4, 2, 16, 16), DType::F32, &dev)?;
    let bt = Tensor::zeros((2, 4), DType::U32, &dev)?;
    let sdpa_params = SdpaParams {
        n_kv_groups: 2,
        softcap: None,
        softmax_scale: 0.25,
        sliding_window: None,
        sinks: None,
    };
    let out = try_paged_lsa(
        &q,
        &kc,
        &vc,
        None,
        None,
        &bt,
        None,
        8192,
        true,
        &AttentionMask::None,
        None,
        &sdpa_params,
        None,
    )?;
    assert!(out.is_none());
    Ok(())
}

#[test]
fn try_paged_lsa_errors_on_missing_pinned_layer_under_graph_context() -> Result<()> {
    let dev = Device::Cpu;
    let q = Tensor::zeros((1, 4, 1, 16), DType::F32, &dev)?;
    let kc = Tensor::zeros((4, 2, 16, 16), DType::F32, &dev)?;
    let vc = Tensor::zeros((4, 2, 16, 16), DType::F32, &dev)?;
    let bt = Tensor::zeros((1, 4), DType::U32, &dev)?;
    let tail_step = Tensor::zeros((2,), DType::U32, &dev)?;
    let tail_mask = Tensor::zeros((1, 1, 1, 64), DType::F32, &dev)?;
    let topk_meta = Tensor::zeros((3,), DType::U32, &dev)?;

    let _guard = crate::attention::enter_lsa_graph_context(crate::attention::LsaGraphContext {
        config_gen: crate::attention::lsa_config_gen(),
        tail_start: 0,
        tail_valid_len: 32,
        tail_cap: 64,
        tail_step,
        tail_mask,
        topk_meta,
        tail_scratch: std::sync::Arc::new(std::collections::HashMap::new()),
        layers: std::sync::Arc::new(std::collections::HashMap::new()),
    });

    // Non-bypassed layer missing from LsaGraphContext must abort capture instead of
    // falling through into eager paged_lsa_sdpa.
    let sdpa_params = SdpaParams {
        n_kv_groups: 2,
        softcap: None,
        softmax_scale: 0.25,
        sliding_window: None,
        sinks: None,
    };
    let err = try_paged_lsa(
        &q,
        &kc,
        &vc,
        None,
        None,
        &bt,
        None,
        32_768,
        true,
        &AttentionMask::None,
        None,
        &sdpa_params,
        None,
    )
    .expect_err("missing pinned layer must return Err under LsaGraphContext");
    assert!(
        err.to_string().contains("missing pinned layer"),
        "unexpected error: {err}"
    );

    // Eager-bypassed sliding-window layers still return Ok(None).
    let sw_params = SdpaParams {
        sliding_window: Some(128),
        ..sdpa_params
    };
    let out = try_paged_lsa(
        &q,
        &kc,
        &vc,
        None,
        None,
        &bt,
        None,
        32_768,
        true,
        &AttentionMask::None,
        None,
        &sw_params,
        None,
    )?;
    assert!(out.is_none());
    Ok(())
}
