//! Parallel-layer bias over every pre-quantized loader: the row-, column- and replicated layers all
//! compute `x W^T + b` with one bias, without one when none is declared, and after a UQFF round trip.

use std::{
    collections::HashMap,
    sync::{atomic::AtomicUsize, Arc},
};

use hanzo_ml::{DType, Device, Result, Tensor};

use crate::{
    ColumnParallelLayer, Comm, Id, IsqType, MXFP4Layer, QuantMethod, QuantizeOntoGuard,
    QuantizedConfig, QuantizedSerde, ReplicatedLayer, RowParallelLayer, ShardedSafeTensors,
    ShardedVarBuilder,
};

/// Weight shape of every layer but the block-FP8 ones.
const N: usize = 16;
const K: usize = 64;

type Tensors = HashMap<String, Tensor>;

fn comm() -> Result<Arc<Comm>> {
    Ok(Arc::new(Comm::from_device(Id::new(), &Device::Cpu, 0, 1)?))
}

/// The module `m` of a checkpoint holding these tensors.
fn module(tensors: &[(&str, Tensor)]) -> ShardedVarBuilder {
    let map: Tensors = tensors
        .iter()
        .map(|(name, t)| (format!("m.{name}"), t.clone()))
        .collect();
    ShardedSafeTensors::wrap_with_dummy_regexes(Box::new(map), DType::F32, Device::Cpu, None)
        .pp("m")
}

fn config(json: &str) -> Option<QuantizedConfig> {
    Some(serde_json::from_str(json).unwrap())
}

fn afq_config() -> Option<QuantizedConfig> {
    config(r#"{"bits": 4, "group_size": 32}"#)
}

fn modelopt() -> Option<QuantizedConfig> {
    Some(QuantizedConfig::ModelOpt {
        quant_algo: Some("MIXED_PRECISION".into()),
        quantized_layers: HashMap::new(),
        config_groups: HashMap::new(),
        ignore: Vec::new(),
    })
}

fn compressed() -> Option<QuantizedConfig> {
    Some(QuantizedConfig::CompressedTensors {
        format: Some("nvfp4-pack-quantized".into()),
        quantization_status: None,
        config_groups: HashMap::new(),
        ignore: Vec::new(),
    })
}

fn weight(n: usize, k: usize) -> Result<Tensor> {
    Tensor::randn(0f32, 1f32, (n, k), &Device::Cpu)
}

fn max_abs(t: &Tensor) -> Result<f32> {
    t.to_dtype(DType::F32)?.abs()?.max_all()?.to_scalar()
}

/// A bias no element of which can be mistaken for quantization error: each is 4 to 8 in size.
fn bias(n: usize) -> Result<Tensor> {
    let values: Vec<f32> = (0..n)
        .map(|i| (4.0 + (i % 5) as f32) * if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    Tensor::from_vec(values, n, &Device::Cpu)
}

/// The three parallel layers over one module.
fn layers(
    cfg: &Option<QuantizedConfig>,
    n: usize,
    k: usize,
    with_bias: bool,
    vb: &ShardedVarBuilder,
) -> Result<[(&'static str, Arc<dyn QuantMethod>); 3]> {
    let comm = comm()?;
    Ok([
        (
            "column",
            ColumnParallelLayer::new(k, n, cfg, with_bias, &comm, vb.clone())?,
        ),
        (
            "row",
            RowParallelLayer::new(k, n, cfg, with_bias, &comm, vb.clone())?,
        ),
        (
            "replicated",
            ReplicatedLayer::new(k, n, cfg, with_bias, vb.clone())?,
        ),
    ])
}

/// `layer(x)` is `x W^T + b` for the layer's own dequantized `W`, within `tol` of the largest
/// element of `x W^T`. `tol` covers a forward that also quantizes its activations.
fn assert_applies(
    what: &str,
    layer: &Arc<dyn QuantMethod>,
    b: Option<&Tensor>,
    tol: f32,
) -> Result<()> {
    let w = layer.dequantize_w()?.to_dtype(DType::F32)?;
    let x = Tensor::randn(0f32, 0.25f32, (3, w.dim(1)?), &Device::Cpu)?;
    let plain = x.matmul(&w.t()?)?;
    let want = match b {
        Some(b) => plain.broadcast_add(b)?,
        None => plain.clone(),
    };
    let got = layer.forward(&x)?.to_dtype(DType::F32)?;
    let err = max_abs(&(&got - &want)?)?;
    let allowed = tol * max_abs(&plain)?;
    assert!(err <= allowed, "{what}: off by {err}, allowed {allowed}");
    if let Some(b) = b {
        let twice = max_abs(&(got - want.broadcast_add(b)?)?)?;
        assert!(twice > 2.0, "{what}: cannot be told from a doubled bias");
    }
    Ok(())
}

fn round_trip(kind: &str, layer: &Arc<dyn QuantMethod>) -> Result<Arc<dyn QuantMethod>> {
    let data = layer.serialize()?;
    let (cpu, comm, guard) = (Device::Cpu, comm()?, QuantizeOntoGuard::new());
    match kind {
        "column" => ColumnParallelLayer::deserialize(data, &cpu, &comm, guard),
        "row" => RowParallelLayer::deserialize(data, &cpu, &comm, guard),
        _ => ReplicatedLayer::deserialize(data, &cpu, &comm, guard),
    }
}

/// Load `tensors` plus a bias through all three layers, then check them as loaded and after two
/// UQFF round trips when the inner type has a UQFF form.
fn check(
    what: &str,
    cfg: &Option<QuantizedConfig>,
    (n, k): (usize, usize),
    tensors: &[(&str, Tensor)],
    tol: f32,
    uqff: bool,
) -> Result<()> {
    let b = bias(n)?;
    let mut with_bias = tensors.to_vec();
    with_bias.push(("bias", b.clone()));
    let vb = module(&with_bias);
    for (kind, layer) in layers(cfg, n, k, true, &vb)? {
        let what = format!("{what} {kind}");
        assert_applies(&what, &layer, Some(&b), tol)?;
        if uqff {
            let once = round_trip(kind, &layer)?;
            assert_applies(&format!("{what} reloaded"), &once, Some(&b), tol)?;
            let twice = round_trip(kind, &once)?;
            assert_applies(&format!("{what} reloaded twice"), &twice, Some(&b), tol)?;
        }
    }

    // Without a bias, and with a stored one the model does not declare.
    for vb in [module(tensors), vb] {
        for (kind, layer) in layers(cfg, n, k, false, &vb)? {
            let what = format!("{what} {kind} no bias");
            assert_applies(&what, &layer, None, tol)?;
            if uqff {
                assert_applies(&what, &round_trip(kind, &layer)?, None, tol)?;
            }
        }
    }
    Ok(())
}

/// The MLX 4-bit layout of `w`: packed `weight`, `scales` and `biases` per group of 32.
fn afq4(w: &Tensor) -> Result<[(&'static str, Tensor); 3]> {
    let (q, scales, biases) =
        crate::afq::ops::afq_quantize_op(w, crate::AfqGroupSize::Low, crate::AfqBits::Four)?;
    Ok([("weight", q), ("scales", scales), ("biases", biases)])
}

#[test]
fn afq_4bit_adds_its_bias_once() -> Result<()> {
    let w = weight(N, K)?;
    let tensors = afq4(&w)?;
    check("afq", &afq_config(), (N, K), &tensors, 1e-5, true)?;

    // The weight behind that reference is the checkpoint's, to 4-bit precision.
    let layer = &layers(&afq_config(), N, K, false, &module(&tensors))?[0].1;
    let off = max_abs(&(layer.dequantize_w()? - &w)?)?;
    assert!(off < 0.15 * max_abs(&w)?, "4-bit weight off by {off}");
    Ok(())
}

/// A missing bias tensor stays a load error where the inner loader requires it.
#[test]
fn afq_declared_bias_must_exist() -> Result<()> {
    let vb = module(&afq4(&weight(N, K)?)?);
    let comm = comm()?;
    assert!(ColumnParallelLayer::new(K, N, &afq_config(), true, &comm, vb.clone()).is_err());
    assert!(RowParallelLayer::new(K, N, &afq_config(), true, &comm, vb).is_err());
    Ok(())
}

/// ISQ and a LoRA merge requantize the weight and keep the one bias.
#[test]
fn afq_requantized_keeps_one_bias() -> Result<()> {
    let b = bias(N)?;
    let mut tensors = afq4(&weight(N, K)?)?.to_vec();
    tensors.push(("bias", b.clone()));
    for (kind, layer) in layers(&afq_config(), N, K, true, &module(&tensors))? {
        let merged = layer.add_delta_w(&Tensor::zeros((N, K), DType::F32, &Device::Cpu)?)?;
        assert_applies(&format!("{kind} merged"), &merged, Some(&b), 1e-5)?;

        let isq = layer.apply_isq(
            Some(IsqType::F8Q8),
            Device::Cpu,
            &AtomicUsize::new(0),
            None,
            QuantizeOntoGuard::new(),
        )?;
        assert_applies(&format!("{kind} F8Q8"), &isq, Some(&b), 0.05)?;
        let reloaded = round_trip(kind, &isq)?;
        assert_applies(&format!("{kind} F8Q8 reloaded"), &reloaded, Some(&b), 0.05)?;
    }
    Ok(())
}

/// A module the AFQ recipe excludes loads unquantized, bias included.
#[test]
fn afq_excluded_module_adds_its_bias_once() -> Result<()> {
    let cfg = config(r#"{"bits": 4, "group_size": 32, "m": false}"#);
    check(
        "excluded",
        &cfg,
        (N, K),
        &[("weight", weight(N, K)?)],
        1e-5,
        true,
    )
}

fn nvfp4_scales() -> Result<Tensor> {
    Tensor::rand(0.01f32, 0.05f32, (N, K / 16), &Device::Cpu)?.to_dtype(DType::F8E4M3)
}

fn codes(len: usize, shape: (usize, usize)) -> Result<Tensor> {
    let bytes: Vec<u8> = (0..len).map(|i| (i * 37 % 251) as u8).collect();
    Tensor::from_vec(bytes, shape, &Device::Cpu)
}

#[test]
fn nvfp4_adds_its_bias_once() -> Result<()> {
    let one = Tensor::new(1f32, &Device::Cpu)?;
    let q = codes(N * K / 2, (N, K / 2))?;
    let mo = [
        ("weight", q.clone()),
        ("weight_scale", nvfp4_scales()?),
        ("weight_scale_2", one.clone()),
    ];
    check("nvfp4 modelopt", &modelopt(), (N, K), &mo, 1e-5, true)?;
    let ct = [
        ("weight_packed", q),
        ("weight_scale", nvfp4_scales()?),
        ("weight_global_scale", one),
    ];
    check("nvfp4 compressed", &compressed(), (N, K), &ct, 1e-5, true)
}

#[test]
fn modelopt_fp8_and_float_add_their_bias_once() -> Result<()> {
    let fp8 = |n, k| (weight(n, k)? * 40.0)?.to_dtype(DType::F8E4M3);
    let per_tensor = [
        ("weight", fp8(N, K)?),
        ("weight_scale", Tensor::new(0.025f32, &Device::Cpu)?),
    ];
    check("pertensor fp8", &modelopt(), (N, K), &per_tensor, 0.1, true)?;

    let (n, k) = (128, 128);
    let blockwise = [
        ("weight", fp8(n, k)?),
        (
            "weight_scale_inv",
            Tensor::new(&[[0.025f32]], &Device::Cpu)?,
        ),
    ];
    check("block fp8", &modelopt(), (n, k), &blockwise, 0.1, false)?;

    let float = [("weight", weight(N, K)?)];
    check("modelopt float", &modelopt(), (N, K), &float, 1e-5, true)
}

/// Loaders that never read the bias here: the parallel layer holds it.
#[test]
fn inner_without_bias_leaves_it_to_the_parallel_layer() -> Result<()> {
    let tensors = [("weight", weight(N, K)?)];
    let gptq = Some(QuantizedConfig::GptqAwq {
        bits: 4,
        group_size: 32,
        checkpoint_format: None,
        is_awq: false,
    });
    let fp8 = Some(QuantizedConfig::Fp8 {
        weight_block_size: Some(vec![128, 128]),
    });
    let b = bias(N)?;
    let vb = module(&[tensors[0].clone(), ("bias", b.clone())]);
    let comm = comm()?;
    for (what, cfg) in [("gptq float", gptq), ("fp8 float", fp8), ("none", None)] {
        for (kind, layer) in [
            (
                "column",
                ColumnParallelLayer::new(K, N, &cfg, true, &comm, vb.clone())?,
            ),
            (
                "row",
                RowParallelLayer::new(K, N, &cfg, true, &comm, vb.clone())?,
            ),
        ] {
            let what = format!("{what} {kind}");
            assert_applies(&what, &layer, Some(&b), 1e-5)?;
            assert_applies(&what, &round_trip(kind, &layer)?, Some(&b), 1e-5)?;
        }
    }
    Ok(())
}

#[test]
fn bitsandbytes_adds_its_bias_once() -> Result<()> {
    let state =
        format!(r#"{{"blocksize": 64, "shape": [{N}, {K}], "dtype": "float32"}}"#).into_bytes();
    let state_len = state.len();
    let map = Tensor::from_vec(
        (0..16).map(|i| (i as f32 - 8.0) / 8.0).collect::<Vec<_>>(),
        16,
        &Device::Cpu,
    )?;
    let tensors = [
        ("weight", codes(N * K / 2, (N, K / 2))?.flatten_all()?),
        ("weight.quant_map", map),
        (
            "weight.absmax",
            Tensor::ones(N * K / 64, DType::F32, &Device::Cpu)?,
        ),
        (
            "weight.quant_state.bitsandbytes__nf4",
            Tensor::from_vec(state, state_len, &Device::Cpu)?,
        ),
    ];
    let cfg = Some(QuantizedConfig::Bitsandbytes {
        bnb_4bit_quant_type: Some("nf4".into()),
    });
    check("bnb", &cfg, (N, K), &tensors, 1e-5, false)
}

/// MXFP4 loads only on CUDA or Metal; its UQFF form runs on the CPU.
#[test]
fn mxfp4_from_uqff_adds_its_bias_once() -> Result<()> {
    let b = bias(N)?;
    let inner = MXFP4Layer::quantize(&weight(N, K)?, Some(b.clone()), &Device::Cpu)?;
    for kind in ["column", "row", "replicated"] {
        let data = inner.serialize()?;
        let (cpu, comm, guard) = (Device::Cpu, comm()?, QuantizeOntoGuard::new());
        let layer = match kind {
            "column" => ColumnParallelLayer::deserialize(data, &cpu, &comm, guard)?,
            "row" => RowParallelLayer::deserialize(data, &cpu, &comm, guard)?,
            _ => ReplicatedLayer::deserialize(data, &cpu, &comm, guard)?,
        };
        assert_applies(&format!("mxfp4 {kind}"), &layer, Some(&b), 1e-5)?;
        let again = round_trip(kind, &layer)?;
        assert_applies(&format!("mxfp4 {kind} reloaded"), &again, Some(&b), 1e-5)?;
    }
    Ok(())
}

/// `has_bias` is what the fused kernels consult before they skip the bias.
#[test]
fn has_bias_reports_the_bias_a_layer_adds() -> Result<()> {
    let b = bias(N)?;
    let mut tensors = afq4(&weight(N, K)?)?.to_vec();
    tensors.push(("bias", b));
    let vb = module(&tensors);
    for (kind, layer) in layers(&afq_config(), N, K, true, &vb)? {
        assert!(layer.has_bias(), "afq {kind}");
    }
    let raw = crate::linear(K, N, &afq_config(), vb)?;
    assert!(raw.has_bias(), "afq linear");
    Ok(())
}
