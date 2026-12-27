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
