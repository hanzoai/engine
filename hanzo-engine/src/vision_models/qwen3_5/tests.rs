use super::*;
use hanzo_ml::Var;

#[test]
fn qwen35_config_resolves_27b_and_9b_hadamard_blocks() {
    let paths = [
        ("/data/models/zen6-source/27B-mlx-meta/config.json", 1024usize),
        (
            "/data/models/hf/hub/models--prism-ml--Ternary-Bonsai-2-9B-mlx-2bit/snapshots/f4e28a59531731c41b6dfac88cf271bd58f0a287/config.json",
            4096usize,
        ),
    ];
    for (path, expected_block) in paths {
        if let Ok(raw) = std::fs::read_to_string(path) {
            let cfg: Config = serde_json::from_str(&raw).unwrap();
            let resolved = cfg.resolved_text_config();
            let qcfg = resolved.quantization_config.as_ref().unwrap();
            assert_eq!(qcfg.afq_at("language_model.lm_head"), Some((2, 128)));
            assert_eq!(
                qcfg.afq_hadamard_block_at("language_model.lm_head"),
                Some(expected_block)
            );
            assert_eq!(
                qcfg.afq_hadamard_block_at("language_model.model.embed_tokens"),
                Some(expected_block)
            );
            assert_eq!(
                qcfg.afq_hadamard_block_at("language_model.model.layers.0.linear_attn.in_proj_qkv"),
                Some(expected_block)
            );
        }
    }
}

#[test]
fn qwen35_decode_mrope_position_ids_tracks_device_rope_positions() -> Result<()> {
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    let devices = vec![Device::Cpu];
    #[cfg(any(feature = "cuda", feature = "metal"))]
    let mut devices = vec![Device::Cpu];
    #[cfg(feature = "cuda")]
    if let Ok(cuda_dev) = Device::new_cuda(0) {
        devices.push(cuda_dev);
    }
    #[cfg(feature = "metal")]
    if let Ok(metal_dev) = Device::new_metal(0) {
        devices.push(metal_dev);
    }

    for dev in devices {
        let init = Tensor::from_vec(vec![10u32, 25], (2,), &dev)?;
        let var = Var::from_tensor(&init)?;

        #[cfg(feature = "metal")]
        let p0_tensor = crate::pipeline::metal_graph::run_in_metal_graph_batch(&dev, || {
            decode_mrope_position_ids(var.as_tensor(), None)
        })?;
        #[cfg(not(feature = "metal"))]
        let p0_tensor = decode_mrope_position_ids(var.as_tensor(), None)?;
        let p0 = p0_tensor.to_vec3::<i64>()?;
        assert_eq!(
            p0,
            vec![
                vec![vec![10], vec![25]],
                vec![vec![10], vec![25]],
                vec![vec![10], vec![25]]
            ]
        );

        let deltas = Tensor::from_vec(vec![-4i64, -9], (2, 1), &dev)?;
        var.set(&Tensor::from_vec(vec![11u32, 26], (2,), &dev)?)?;
        #[cfg(feature = "metal")]
        let p1_tensor = crate::pipeline::metal_graph::run_in_metal_graph_batch(&dev, || {
            decode_mrope_position_ids(var.as_tensor(), Some(&deltas))
        })?;
        #[cfg(not(feature = "metal"))]
        let p1_tensor = decode_mrope_position_ids(var.as_tensor(), Some(&deltas))?;
        let p1 = p1_tensor.to_vec3::<i64>()?;
        assert_eq!(
            p1,
            vec![
                vec![vec![7], vec![17]],
                vec![vec![7], vec![17]],
                vec![vec![7], vec![17]]
            ]
        );
    }
    Ok(())
}

#[test]
fn qwen35_text_mrope_position_ids_preserves_heterogeneous_multiseq_offsets() -> Result<()> {
    let offsets = [32usize, 64, 0, 96];
    let pos = text_mrope_position_ids(&offsets, 4, &Device::Cpu)?.to_vec3::<i64>()?;
    let expected_plane = vec![
        vec![32, 33, 34, 35],
        vec![64, 65, 66, 67],
        vec![0, 1, 2, 3],
        vec![96, 97, 98, 99],
    ];
    assert_eq!(
        pos,
        vec![
            expected_plane.clone(),
            expected_plane.clone(),
            expected_plane
        ]
    );
    Ok(())
}

/// Gate 10 regression test: on Metal Qwen3.5 (`head_dim = 256`, no sliding window), a 129.5K-token
/// causal mask request MUST return `AttentionMask::CausalFlash` without allocating an `O(N^2)`
/// `[129500, 129500]` (~67-128 GB) dense mask tensor, and Metal `CausalFlash` SDPA must match
/// dense causal attention output on both cold (`q_len == kv_len`) and warm/chunked
/// (`q_len < kv_len`) shapes.
#[cfg(feature = "metal")]
#[test]
fn qwen35_metal_long_context_causal_flash_avoids_quadratic_mask_and_matches_eager() -> Result<()> {
    use crate::attention::{Sdpa, SdpaParams};
    use crate::pipeline::text_models_inputs_processor::FlashParams;

    let Ok(metal_dev) = Device::new_metal(0) else {
        return Ok(());
    };

    // 1. 129,500-token input must NOT materialize a dense [129500, 129500] mask (~67-128 GB OOM).
    let long_ids = Tensor::zeros((1, 129_500), DType::U32, &metal_dev)?;
    let offsets = [0usize];
    let mask = CausalMasker.make_causal_mask_with_head_dim(
        &long_ids,
        &offsets.as_slice() as &dyn PastKvLenCache,
        DType::BF16,
        &CausalMaskConfig::default(),
        256,
    )?;
    assert!(
        matches!(mask, AttentionMask::CausalFlash),
        "expected AttentionMask::CausalFlash for 129.5K Metal Qwen3.5 prefill, got {mask:?}"
    );

    // 2. Single-token input still emits AttentionMask::None.
    let one_tok = Tensor::zeros((1, 1), DType::U32, &metal_dev)?;
    let one_mask = CausalMasker.make_causal_mask_with_head_dim(
        &one_tok,
        &[129_500usize].as_slice() as &dyn PastKvLenCache,
        DType::BF16,
        &CausalMaskConfig::default(),
        256,
    )?;
    assert!(matches!(one_mask, AttentionMask::None));

    // 3. Numerical parity: CausalFlash (zero-mask Metal steel_attention) vs eager dense mask
    //    for Qwen3.5 GQA head_dim=256 in BF16/F16 (plus head_dim=128 in F32) on both cold
    //    prefill (past=0) and chunked/warm prefill (past=48, q_len=19 -> kv_len=67).
    let (b_sz, n_heads, n_kv_heads) = (1usize, 8usize, 2usize);
    let make_tensor =
        |shape: (usize, usize, usize, usize), dtype: DType, salt: f32| -> Result<Tensor> {
            let n = shape.0 * shape.1 * shape.2 * shape.3;
            let data: Vec<f32> = (0..n)
                .map(|i| ((i as f32 * 0.371_9 + salt).sin() * 0.5) + ((i % 11) as f32 - 5.0) * 0.04)
                .collect();
            Tensor::from_vec(data, shape, &metal_dev)?.to_dtype(dtype)
        };

    for (dtype, head_dim, tol) in [
        (DType::BF16, 256usize, 2e-3f32),
        (DType::F16, 256usize, 1e-3f32),
        (DType::F32, 128usize, 1e-4f32),
    ] {
        let sdpa_params = SdpaParams {
            n_kv_groups: n_heads / n_kv_heads,
            softcap: None,
            softmax_scale: 1.0 / (head_dim as f32).sqrt(),
            sliding_window: None,
            sinks: None,
        };
        for (past_len, q_len) in [(0usize, 37usize), (48usize, 19usize)] {
            let kv_len = past_len + q_len;
            let q = make_tensor((b_sz, n_heads, q_len, head_dim), dtype, 0.1)?;
            let k = make_tensor((b_sz, n_kv_heads, kv_len, head_dim), dtype, 1.7)?;
            let v = make_tensor((b_sz, n_kv_heads, kv_len, head_dim), dtype, 3.1)?;

            let dummy_ids = Tensor::zeros((b_sz, q_len), DType::U32, &metal_dev)?;
            let past_offsets = [past_len];
            let dense_mask = CausalMasker.make_causal_mask(
                &dummy_ids,
                &past_offsets.as_slice() as &dyn PastKvLenCache,
                dtype,
                &CausalMaskConfig {
                    force_custom: true,
                    ..Default::default()
                },
            )?;
            assert!(dense_mask.is_custom());

            let flash_mask = CausalMasker.make_causal_mask_with_head_dim(
                &dummy_ids,
                &past_offsets.as_slice() as &dyn PastKvLenCache,
                dtype,
                &CausalMaskConfig::default(),
                head_dim,
            )?;
            assert!(matches!(flash_mask, AttentionMask::CausalFlash));

            let fp = FlashParams::empty(true);
            let eager_out = Sdpa
                .run_attention(&q, &k, &v, &dense_mask, Some(&fp), &sdpa_params)?
                .to_dtype(DType::F32)?;
            let flash_out_with_fp = Sdpa
                .run_attention(&q, &k, &v, &flash_mask, Some(&fp), &sdpa_params)?
                .to_dtype(DType::F32)?;
            let flash_out_no_fp = Sdpa
                .run_attention(&q, &k, &v, &flash_mask, None, &sdpa_params)?
                .to_dtype(DType::F32)?;

            for (label, got) in [
                ("with FlashParams", flash_out_with_fp),
                ("without FlashParams", flash_out_no_fp),
            ] {
                let max_diff = eager_out
                    .sub(&got)?
                    .abs()?
                    .flatten_all()?
                    .max(0)?
                    .to_scalar::<f32>()?;
                assert!(
                    max_diff < tol,
                    "Metal CausalFlash ({label}, {dtype:?}, d={head_dim}) vs eager causal mismatch for past={past_len}, q={q_len}: max_diff={max_diff}"
                );
            }
        }
    }

    Ok(())
}
