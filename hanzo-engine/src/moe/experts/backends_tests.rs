use super::*;
use hanzo_ml::Device;
use regex::Regex;

const E: usize = 4;
const INTER: usize = 6;
const HIDDEN: usize = 8;

fn write_st(path: &std::path::Path, tensors: Vec<(String, Tensor)>) {
    hanzo_ml::safetensors::save(&tensors.into_iter().collect(), path).unwrap();
}

fn loader_vb(
    path: &std::path::Path,
    make_dummy_regexes: Option<Arc<Vec<Regex>>>,
) -> ShardedVarBuilder {
    unsafe {
        hanzo_quant::ShardedSafeTensors::sharded(
            &[path],
            DType::F32,
            &Device::Cpu,
            make_dummy_regexes,
            Arc::new(|_| true),
        )
        .unwrap()
    }
}

fn assert_close(a: &Tensor, b: &Tensor) {
    assert_eq!(a.dims(), b.dims(), "shape mismatch");
    let diff = (a - b)
        .unwrap()
        .abs()
        .unwrap()
        .max_all()
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
    assert!(diff < 1e-5, "tensor mismatch: {diff}");
}

#[test]
fn fast_load_unquantized_matches_across_layouts() -> Result<()> {
    let cfg = MoEExpertsConfig {
        num_experts: E,
        num_experts_per_tok: 2,
        hidden_size: HIDDEN,
        moe_intermediate_size: INTER,
    };
    let comm = Arc::new(hanzo_quant::Comm::from_device(
        hanzo_quant::Id::new(),
        &Device::Cpu,
        0,
        1,
    )?);

    let gate_up = Tensor::randn(0f32, 0.25f32, (E, 2 * INTER, HIDDEN), &Device::Cpu)?;
    let expected_gate = gate_up.narrow(1, 0, INTER)?.contiguous()?;
    let expected_up = gate_up.narrow(1, INTER, INTER)?.contiguous()?;
    let down = Tensor::randn(0f32, 0.25f32, (E, HIDDEN, INTER), &Device::Cpu)?;
    let xs_3d = Tensor::randn(0f32, 1f32, (3, 1, HIDDEN), &Device::Cpu)?;
    let topk_ids = Tensor::new(&[[0u32, 2], [1, 3], [2, 0]], &Device::Cpu)?;

    let check_weights = |w: &FastExpertsWeights| -> Result<Tensor> {
        assert!(!w.sharded);
        assert_close(&w.fused_gate_proj.dequantize_w()?, &expected_gate);
        assert_close(&w.fused_up_proj.dequantize_w()?, &expected_up);
        assert_close(&w.fused_down_proj.dequantize_w()?, &down);
        let gate = w.fused_gate_proj.gather_forward(&xs_3d, &topk_ids)?;
        let up = w.fused_up_proj.gather_forward(&xs_3d, &topk_ids)?;
        w.fused_down_proj
            .gather_forward(&(up * gate.silu()?)?, &topk_ids)
    };

    // Combined canonical
    let dir_canon = tempfile::tempdir()?;
    let file_canon = dir_canon.path().join("model.safetensors");
    write_st(
        &file_canon,
        vec![
            ("experts.gate_up_proj".to_string(), gate_up.clone()),
            ("experts.down_proj".to_string(), down.clone()),
        ],
    );
    let w_canon = FastExpertsWeights::load_unquantized(
        &cfg,
        loader_vb(&file_canon, None).pp("experts"),
        &comm,
    )?;
    let out_canon = check_weights(&w_canon)?;

    // Combined transposed
    let dir_trans = tempfile::tempdir()?;
    let file_trans = dir_trans.path().join("model.safetensors");
    write_st(
        &file_trans,
        vec![
            (
                "experts.gate_up_proj".to_string(),
                gate_up.transpose(1, 2)?.contiguous()?,
            ),
            (
                "experts.down_proj".to_string(),
                down.transpose(1, 2)?.contiguous()?,
            ),
        ],
    );
    let w_trans = FastExpertsWeights::load_unquantized(
        &cfg,
        loader_vb(&file_trans, None).pp("experts"),
        &comm,
    )?;
    let out_trans = check_weights(&w_trans)?;

    // Per-expert layout
    let dir_per = tempfile::tempdir()?;
    let file_per = dir_per.path().join("model.safetensors");
    let mut tensors = Vec::new();
    for i in 0..E {
        tensors.push((
            format!("experts.{i}.gate_proj.weight"),
            gate_up.get(i)?.narrow(0, 0, INTER)?.contiguous()?,
        ));
        tensors.push((
            format!("experts.{i}.up_proj.weight"),
            gate_up.get(i)?.narrow(0, INTER, INTER)?.contiguous()?,
        ));
        tensors.push((format!("experts.{i}.down_proj.weight"), down.get(i)?));
    }
    write_st(&file_per, tensors);
    let w_per = FastExpertsWeights::load_unquantized(
        &cfg,
        loader_vb(&file_per, None).pp("experts"),
        &comm,
    )?;
    let out_per = check_weights(&w_per)?;

    assert_close(&out_canon, &out_trans);
    assert_close(&out_canon, &out_per);
    Ok(())
}

#[test]
fn fast_load_unquantized_uqff_dummy_and_missing_error() -> Result<()> {
    let cfg = MoEExpertsConfig {
        num_experts: E,
        num_experts_per_tok: 2,
        hidden_size: HIDDEN,
        moe_intermediate_size: INTER,
    };
    let comm = Arc::new(hanzo_quant::Comm::from_device(
        hanzo_quant::Id::new(),
        &Device::Cpu,
        0,
        1,
    )?);
    let dir = tempfile::tempdir()?;
    let file = dir.path().join("model.safetensors");
    write_st(
        &file,
        vec![(
            "unrelated".to_string(),
            Tensor::zeros((1,), DType::F32, &Device::Cpu)?,
        )],
    );

    // Missing weights without UQFF dummy regexes must return an error.
    let err =
        FastExpertsWeights::load_unquantized(&cfg, loader_vb(&file, None).pp("experts"), &comm);
    assert!(err.is_err());

    // UQFF dummy regex matching per-expert or combined weights creates dummy placeholders.
    for pat in [
        r"experts\.0\.gate_proj\.weight$",
        r"experts\.gate_up_proj\.weight$",
    ] {
        let regexes = Arc::new(vec![Regex::new(pat).unwrap()]);
        let w = FastExpertsWeights::load_unquantized(
            &cfg,
            loader_vb(&file, Some(regexes)).pp("experts"),
            &comm,
        )?;
        assert!(w.fused_gate_proj.dummy_info().is_some());
        assert!(w.fused_up_proj.dummy_info().is_some());
        assert!(w.fused_down_proj.dummy_info().is_some());
        assert!(!w.sharded);
    }
    Ok(())
}

#[test]
fn fast_experts_cpu_forward_matches_rocm_reference_and_feature_gate() -> Result<()> {
    use crate::layers::Activation;
    use crate::moe::experts::forward::{MoEForward, MoEForwardConfig, MoEForwardShape};
    use crate::rocm::moe::{
        rocm_cpu_indexed_moe_reference, rocm_indexed_moe_available, RocmIndexedMoeConfig,
    };

    // Pure feature-gate cleanliness: on CPU-only builds without `--features rocm`,
    // `rocm_indexed_moe_available()` is false and `FastExpertsWeights::forward_impl`
    // executes cleanly via `forward_gather` with exact parity against the ROCm reference.
    if std::env::var(crate::rocm::moe::ENV_DISABLE_ROCM_INDEXED_MOE).is_err() {
        assert_eq!(rocm_indexed_moe_available(), cfg!(feature = "rocm"));
    }

    let num_experts = 8usize;
    let top_k = 2usize;
    let hidden = 16usize;
    let inter = 12usize;
    let num_tokens = 3usize;

    let gate_w = Tensor::randn(0f32, 0.25f32, (num_experts, inter, hidden), &Device::Cpu)?;
    let up_w = Tensor::randn(0f32, 0.25f32, (num_experts, inter, hidden), &Device::Cpu)?;
    let down_w = Tensor::randn(0f32, 0.25f32, (num_experts, hidden, inter), &Device::Cpu)?;

    let wrap = |w: Tensor| -> Result<Arc<dyn QuantMethod>> {
        Ok(Arc::new(UnquantLinear::new(
            QuantMethodConfig::Unquantized(Linear::new(w, None)),
        )?))
    };
    let fast = FastExpertsWeights {
        fused_gate_proj: wrap(gate_w.clone())?,
        fused_up_proj: wrap(up_w.clone())?,
        fused_down_proj: wrap(down_w.clone())?,
        sharded: false,
    };

    let xs = Tensor::randn(0f32, 0.5f32, (1, num_tokens, hidden), &Device::Cpu)?;
    let xs_flat = xs.reshape((num_tokens, hidden))?;
    let topk_ids = Tensor::new(&[[0u32, 5], [2, 7], [1, 4]], &Device::Cpu)?;
    let topk_weights = Tensor::new(&[[0.6f32, 0.4], [0.7, 0.3], [0.25, 0.75]], &Device::Cpu)?;

    let fwd = MoEForward {
        xs: &xs,
        xs_flat: &xs_flat,
        topk_weights: &topk_weights,
        topk_ids: &topk_ids,
        original_dtype: DType::F32,
        shape: MoEForwardShape::new(1, num_tokens, hidden),
    };
    let fwd_cfg = MoEForwardConfig {
        num_experts,
        num_experts_per_tok: top_k,
        act: Activation::Silu,
        swiglu_limit: Some(2.0),
    };
    let got = fast.forward_impl(&fwd, fwd_cfg)?;

    let rocm_cfg = RocmIndexedMoeConfig::new(num_experts, top_k, hidden, inter)
        .with_swiglu_limit(Some(2.0))
        .with_gcn_arch("gfx1151");
    let want_vec = rocm_cpu_indexed_moe_reference(
        &rocm_cfg,
        &xs_flat.flatten_all()?.to_vec1::<f32>()?,
        &gate_w.flatten_all()?.to_vec1::<f32>()?,
        &up_w.flatten_all()?.to_vec1::<f32>()?,
        &down_w.flatten_all()?.to_vec1::<f32>()?,
        &topk_ids.flatten_all()?.to_vec1::<u32>()?,
        &topk_weights.flatten_all()?.to_vec1::<f32>()?,
        num_tokens,
    )?;
    let want = Tensor::from_vec(want_vec, (num_tokens, hidden), &Device::Cpu)?;
    assert_close(&got, &want);
    Ok(())
}
