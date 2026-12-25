use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use half::{bf16, f16};
use hanzo_ml::{DType, Device, Module, Result, Tensor, Var};
use hanzo_quant::{
    quantize_activations_nvfp4, ColumnParallelLayer, Comm, Id, NVFP4Layer, QuantMethod,
    QuantMethodConfig, QuantizedConfig, RowParallelLayer, ShardedSafeTensors, ShardedVarBuilder,
    UnquantLinear,
};

use super::*;

fn round_rn(v: f32, dtype: DType) -> f32 {
    match dtype {
        DType::BF16 => bf16::from_f32(v).to_f32(),
        DType::F16 => f16::from_f32(v).to_f32(),
        _ => v,
    }
}

fn ref_rms_norm_rn(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    let dtype = x.dtype();
    let dims = x.dims().to_vec();
    let k = *dims.last().unwrap();
    let m = x.elem_count() / k;
    let xv = to_f32(x)?;
    let wv = to_f32(weight)?;
    let inv_k = 1.0f32 / (k as f32);
    let mut out = vec![0.0f32; m * k];
    for r in 0..m {
        let off = r * k;
        let sum_sq: f32 = xv[off..off + k].iter().map(|v| v * v).sum();
        let inv_rms = 1.0f32 / (sum_sq * inv_k + eps).sqrt();
        for j in 0..k {
            out[off + j] = round_rn((xv[off + j] * inv_rms) * wv[j], dtype);
        }
    }
    Tensor::from_vec(out, dims, &Device::Cpu)?.to_dtype(dtype)
}

fn ref_add_rn(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let dtype = a.dtype();
    let av = to_f32(a)?;
    let bv = to_f32(b)?;
    let sum: Vec<f32> = av
        .iter()
        .zip(&bv)
        .map(|(&x, &y)| round_rn(x + y, dtype))
        .collect();
    Tensor::from_vec(sum, a.dims(), &Device::Cpu)?.to_dtype(dtype)
}

fn vb_from_tensors(
    tensors: HashMap<String, Tensor>,
    dtype: DType,
    dev: &Device,
) -> Result<ShardedVarBuilder> {
    static NEXT_ID: AtomicU64 = AtomicU64::new(0);
    let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "hanzo-zen6-nvfp4-fused-{}-{seq}.safetensors",
        std::process::id()
    ));
    hanzo_ml::safetensors::save(&tensors, &path)?;
    let vb =
        unsafe { ShardedSafeTensors::sharded(&[&path], dtype, dev, None, Arc::new(|_| true))? };
    let _ = std::fs::remove_file(&path);
    Ok(vb)
}

fn pattern(len: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            ((s >> 8) as f32 / 8_388_608.0 - 1.0) * 1.5
        })
        .collect()
}

fn nvfp4_tensors(n: usize, k: usize, seed: usize) -> Result<(Tensor, Tensor)> {
    let packed: Vec<u8> = (0..n * k / 2)
        .map(|i| ((i * 37 + seed * 13 + 11) % 256) as u8)
        .collect();
    let scales: Vec<f32> = (0..n * (k / 16))
        .map(|i| [0.5f32, 1.0, 2.0, 0.25, 1.5][(i + seed) % 5])
        .collect();
    Ok((
        Tensor::from_vec(packed, (n, k / 2), &Device::Cpu)?,
        Tensor::from_vec(scales, (n, k / 16), &Device::Cpu)?.to_dtype(DType::F8E4M3)?,
    ))
}

fn nvfp4_layer(
    n: usize,
    k: usize,
    input_scale: Option<f32>,
    dtype: DType,
    seed: usize,
) -> Result<Arc<dyn QuantMethod>> {
    let (weight, weight_scale) = nvfp4_tensors(n, k, seed)?;
    let layer = NVFP4Layer::new(QuantMethodConfig::NVFP4 {
        weight,
        weight_scale,
        weight_scale_2: Some(Tensor::new(0.75f32, &Device::Cpu)?),
        input_scale: input_scale
            .map(|s| Tensor::new(s, &Device::Cpu))
            .transpose()?,
        bias: None,
        dequant_dtype: dtype,
    })?;
    Ok(Arc::new(layer))
}

fn column_parallel_nvfp4(
    n: usize,
    k: usize,
    input_scale: f32,
    dtype: DType,
    seed: usize,
) -> Result<Arc<dyn QuantMethod>> {
    let (weight, weight_scale) = nvfp4_tensors(n, k, seed)?;
    let mut tensors = HashMap::new();
    tensors.insert("weight".to_string(), weight);
    tensors.insert("weight_scale".to_string(), weight_scale);
    tensors.insert(
        "weight_scale_2".to_string(),
        Tensor::new(0.75f32, &Device::Cpu)?,
    );
    tensors.insert(
        "input_scale".to_string(),
        Tensor::new(input_scale, &Device::Cpu)?,
    );
    let vb = vb_from_tensors(tensors, dtype, &Device::Cpu)?;
    let qcfg = Some(QuantizedConfig::ModelOpt {
        quant_algo: Some("NVFP4".to_string()),
        ignore: vec![],
        quantized_layers: HashMap::new(),
        config_groups: HashMap::new(),
    });
    let comm = Arc::new(Comm::from_device(Id::new(), &Device::Cpu, 0, 1)?);
    ColumnParallelLayer::new(k, n, &qcfg, false, &comm, vb)
}

fn unquant_layer(n: usize, k: usize, dtype: DType) -> Result<Arc<dyn QuantMethod>> {
    let w = Tensor::from_vec(pattern(n * k, 91), (n, k), &Device::Cpu)?.to_dtype(dtype)?;
    Ok(Arc::new(UnquantLinear::new(
        QuantMethodConfig::Unquantized(hanzo_nn::Linear::new(w, None)),
    )?))
}

fn to_f32(t: &Tensor) -> Result<Vec<f32>> {
    t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn gemma_norm(raw_w: Tensor, eps: f64, add_unit_offset: bool) -> Result<GemmaRmsNorm> {
    let mut map = HashMap::new();
    map.insert("weight".to_string(), raw_w.clone());
    let vb = vb_from_tensors(map, raw_w.dtype(), raw_w.device())?;
    GemmaRmsNorm::new_with_offset(raw_w.dim(0)?, eps, add_unit_offset, vb)
}

#[test]
fn fused_qkv_and_gdn_quad_match_unfused_bit_exact() -> Result<()> {
    let eps = 1e-6f64;
    let scale = 0.015f32;
    for dtype in [DType::BF16, DType::F16] {
        for (b, s, k) in [(1usize, 1usize, 128usize), (2, 5, 128)] {
            let x = Tensor::from_vec(pattern(b * s * k, 17 + s as u32), (b, s, k), &Device::Cpu)?
                .to_dtype(dtype)?;
            let w = Tensor::from_vec(pattern(k, 29), k, &Device::Cpu)?.to_dtype(dtype)?;
            let norm = RmsNorm::from_w(w.clone(), eps)?;

            let q = nvfp4_layer(64, k, Some(scale), dtype, 1)?;
            let kp = nvfp4_layer(32, k, Some(scale), dtype, 2)?;
            let v = nvfp4_layer(32, k, Some(scale), dtype, 3)?;
            let z = nvfp4_layer(64, k, Some(scale), dtype, 4)?;

            let (_, fused_qkv) = try_fused_rms_norm_project_with_policy(
                &x,
                None,
                NormSpec::from_rms(&norm),
                &[&*q, &*kp, &*v],
                false,
            )?
            .expect("CPU reference fusion must engage");
            let (_, fused_quad) = try_fused_rms_norm_project_with_policy(
                &x,
                None,
                NormSpec::from_rms(&norm),
                &[&*q, &*kp, &*v, &*z],
                false,
            )?
            .expect("GDN quad fusion must engage");
            let (_, fused_single) = try_fused_rms_norm_project_with_policy(
                &x,
                None,
                NormSpec::from_rms(&norm),
                &[&*q],
                false,
            )?
            .expect("single-projection fusion must engage");

            let normed_rn = ref_rms_norm_rn(&x, &w, eps as f32)?;
            let normed_ops = norm.forward(&x)?;
            let pre = quantize_activations_nvfp4(&normed_rn.reshape((b * s, k))?, scale)?;
            for (idx, (got, layer)) in fused_qkv.iter().zip([&q, &kp, &v]).enumerate() {
                let want = layer.forward_prequantized(&pre)?.reshape((b, s, ()))?;
                assert_eq!(got.dims(), want.dims());
                assert_eq!(to_f32(got)?, to_f32(&want)?, "QKV idx={idx} {dtype:?}");
                let unfused_dense = layer.forward(&normed_ops)?;
                let cos = cosine_sim(&to_f32(got)?, &to_f32(&unfused_dense)?);
                assert!(
                    cos > 0.96,
                    "QKV idx={idx} {dtype:?} cosine={cos} drift vs unfused RmsNorm+forward"
                );
            }
            assert_eq!(to_f32(&fused_single[0])?, to_f32(&fused_qkv[0])?);
            let want_z = z.forward_prequantized(&pre)?.reshape((b, s, ()))?;
            assert_eq!(to_f32(&fused_quad[3])?, to_f32(&want_z)?);
        }
    }
    Ok(())
}

#[test]
fn gemma_plus_one_vs_prefolded_and_qrms_norm_parity() -> Result<()> {
    let (b, s, k) = (2usize, 3usize, 128usize);
    let eps = 1e-6f64;
    let scale = 0.015f32;
    let x =
        Tensor::from_vec(pattern(b * s * k, 41), (b, s, k), &Device::Cpu)?.to_dtype(DType::BF16)?;
    let raw_w = Tensor::from_vec(pattern(k, 53), k, &Device::Cpu)?.to_dtype(DType::BF16)?;
    let prefolded_w = (&raw_w + 1.0)?;

    let gemma_plus1 = gemma_norm(raw_w.clone(), eps, true)?;
    let gemma_folded = gemma_norm(prefolded_w.clone(), eps, false)?;
    let qrms = QRmsNorm::from_weight(prefolded_w, eps);

    let q = nvfp4_layer(64, k, Some(scale), DType::BF16, 5)?;
    let kp = nvfp4_layer(32, k, Some(scale), DType::BF16, 6)?;

    let (_, out_plus1) = try_fused_rms_norm_project_with_policy(
        &x,
        None,
        NormSpec::from_gemma(&gemma_plus1),
        &[&*q, &*kp],
        false,
    )?
    .unwrap();
    let (_, out_folded) = try_fused_rms_norm_project_with_policy(
        &x,
        None,
        NormSpec::from_gemma(&gemma_folded),
        &[&*q, &*kp],
        false,
    )?
    .unwrap();
    let (_, out_qrms) = try_fused_rms_norm_project_with_policy(
        &x,
        None,
        NormSpec::from_qrms(&qrms),
        &[&*q, &*kp],
        false,
    )?
    .unwrap();

    let normed_rn = ref_rms_norm_rn(&x, gemma_plus1.weight(), eps as f32)?;
    let normed_ops = gemma_plus1.forward(&x)?;
    let pre = quantize_activations_nvfp4(&normed_rn.reshape((b * s, k))?, scale)?;
    for (i, layer) in [&q, &kp].into_iter().enumerate() {
        let want = to_f32(&layer.forward_prequantized(&pre)?.reshape((b, s, ()))?)?;
        assert_eq!(to_f32(&out_plus1[i])?, want, "Gemma +1 mismatch idx={i}");
        assert_eq!(
            to_f32(&out_folded[i])?,
            want,
            "Gemma folded mismatch idx={i}"
        );
        assert_eq!(to_f32(&out_qrms[i])?, want, "QRmsNorm mismatch idx={i}");
        let unfused_dense = layer.forward(&normed_ops)?;
        assert!(
            cosine_sim(&to_f32(&out_plus1[i])?, &to_f32(&unfused_dense)?) > 0.985,
            "Gemma +1 cosine drift vs unfused GemmaRmsNorm+forward"
        );
    }

    let unoffset = gemma_norm(raw_w, eps, false)?;
    let (_, out_wrong) = try_fused_rms_norm_project_with_policy(
        &x,
        None,
        NormSpec::from_gemma(&unoffset),
        &[&*q],
        false,
    )?
    .unwrap();
    assert_ne!(to_f32(&out_wrong[0])?, to_f32(&out_plus1[0])?);
    Ok(())
}

#[test]
fn fused_residual_add_and_column_parallel_shared_parity() -> Result<()> {
    let (b, s, k) = (2usize, 4usize, 128usize);
    let eps = 1e-5f64;
    let scale = 0.015f32;
    let x =
        Tensor::from_vec(pattern(b * s * k, 61), (b, s, k), &Device::Cpu)?.to_dtype(DType::BF16)?;
    let res =
        Tensor::from_vec(pattern(b * s * k, 71), (b, s, k), &Device::Cpu)?.to_dtype(DType::BF16)?;
    let w = Tensor::from_vec(pattern(k, 83), k, &Device::Cpu)?.to_dtype(DType::BF16)?;
    let norm = QRmsNorm::from_weight(w, eps);

    let gate = column_parallel_nvfp4(64, k, scale, DType::BF16, 7)?;
    let up = column_parallel_nvfp4(64, k, scale, DType::BF16, 8)?;
    assert_eq!(gate.nvfp4_input_scale(), Some(scale));
    assert!(gate.as_nvfp4().is_some());

    let (res_out, outs) = try_fused_rms_norm_project_with_policy(
        &x,
        Some(&res),
        NormSpec::from_qrms(&norm),
        &[&*gate, &*up],
        false,
    )?
    .unwrap();
    let res_out = res_out.expect("residual_out must be present");
    let want_sum_rn = ref_add_rn(&x, &res)?;
    assert_eq!(to_f32(&res_out)?, to_f32(&want_sum_rn)?);
    let (want_sum_ops, want_normed_ops) = norm.forward_of_sum(&x, &res)?;
    for (a, b) in to_f32(&res_out)?.iter().zip(to_f32(&want_sum_ops)?) {
        let bf16_ulp = f32::from_bits(b.abs().to_bits() & 0x7f80_0000) / 128.0 + 1e-4;
        assert!((a - b).abs() <= bf16_ulp, "residual ULP drift: {a} vs {b}");
    }

    let want_normed_rn = ref_rms_norm_rn(&want_sum_rn, norm.weight(), eps as f32)?;
    let shared =
        try_shared_nvfp4_project_with_policy(&want_normed_rn, &[&*gate, &*up], false)?.unwrap();
    assert_eq!(to_f32(&outs[0])?, to_f32(&shared[0])?);
    assert_eq!(to_f32(&outs[1])?, to_f32(&shared[1])?);
    assert!(
        cosine_sim(
            &to_f32(&outs[0])?,
            &to_f32(&gate.forward(&want_normed_ops)?)?
        ) > 0.985
    );
    assert!(cosine_sim(&to_f32(&outs[1])?, &to_f32(&up.forward(&want_normed_ops)?)?) > 0.985);
    Ok(())
}

#[test]
fn fail_closed_on_mismatched_scale_non_nvfp4_dtype_or_autograd() -> Result<()> {
    let (b, s, k) = (1usize, 2usize, 128usize);
    let x =
        Tensor::from_vec(pattern(b * s * k, 97), (b, s, k), &Device::Cpu)?.to_dtype(DType::BF16)?;
    let w = Tensor::ones(k, DType::BF16, &Device::Cpu)?;
    let norm = QRmsNorm::from_weight(w, 1e-6);

    let q = nvfp4_layer(64, k, Some(0.5), DType::BF16, 1)?;
    let k_same = nvfp4_layer(32, k, Some(0.5), DType::BF16, 2)?;
    let k_diff = nvfp4_layer(32, k, Some(0.25), DType::BF16, 3)?;
    let k_noscale = nvfp4_layer(32, k, None, DType::BF16, 4)?;
    let v_unquant = unquant_layer(32, k, DType::BF16)?;

    // Production default on CPU (non-SM12x) fails closed to unfused path.
    assert!(
        try_fused_rms_norm_qkv(&x, NormSpec::from_qrms(&norm), &*q, &*k_same, &*k_same)?.is_none()
    );
    assert!(try_shared_nvfp4_qkv(&x, &*q, &*k_same, &*k_same)?.is_none());

    // Differing input_scale across siblings fails closed.
    assert!(try_fused_rms_norm_project_with_policy(
        &x,
        None,
        NormSpec::from_qrms(&norm),
        &[&*q, &*k_diff],
        false
    )?
    .is_none());
    assert!(try_shared_nvfp4_project_with_policy(&x, &[&*q, &*k_diff], false)?.is_none());

    // Non-NVFP4 or uncalibrated sibling fails closed.
    assert!(try_fused_rms_norm_project_with_policy(
        &x,
        None,
        NormSpec::from_qrms(&norm),
        &[&*q, &*v_unquant],
        false
    )?
    .is_none());
    assert!(try_fused_rms_norm_project_with_policy(
        &x,
        None,
        NormSpec::from_qrms(&norm),
        &[&*q, &*k_noscale],
        false
    )?
    .is_none());

    // Norm weight dtype mismatch (F32 weight with BF16 input) fails closed.
    let norm_f32 = QRmsNorm::from_weight(Tensor::ones(k, DType::F32, &Device::Cpu)?, 1e-6);
    assert!(try_fused_rms_norm_project_with_policy(
        &x,
        None,
        NormSpec::from_qrms(&norm_f32),
        &[&*q, &*k_same],
        false
    )?
    .is_none());

    // Training/autograd Var input fails closed.
    let x_var = Var::from_tensor(&x)?;
    assert!(try_fused_rms_norm_project_with_policy(
        x_var.as_tensor(),
        None,
        NormSpec::from_qrms(&norm),
        &[&*q, &*k_same],
        false
    )?
    .is_none());
    Ok(())
}

fn row_parallel_nvfp4(
    n: usize,
    k: usize,
    input_scale: f32,
    dtype: DType,
    seed: usize,
) -> Result<Arc<dyn QuantMethod>> {
    let (weight, weight_scale) = nvfp4_tensors(n, k, seed)?;
    let mut tensors = HashMap::new();
    tensors.insert("weight".to_string(), weight);
    tensors.insert("weight_scale".to_string(), weight_scale);
    tensors.insert(
        "weight_scale_2".to_string(),
        Tensor::new(0.75f32, &Device::Cpu)?,
    );
    tensors.insert(
        "input_scale".to_string(),
        Tensor::new(input_scale, &Device::Cpu)?,
    );
    let vb = vb_from_tensors(tensors, dtype, &Device::Cpu)?;
    let qcfg = Some(QuantizedConfig::ModelOpt {
        quant_algo: Some("NVFP4".to_string()),
        ignore: vec![],
        quantized_layers: HashMap::new(),
        config_groups: HashMap::new(),
    });
    let comm = Arc::new(Comm::from_device(Id::new(), &Device::Cpu, 0, 1)?);
    RowParallelLayer::new(k, n, &qcfg, false, &comm, vb)
}

fn ref_swiglu_rounded(g: &Tensor, u: &Tensor, dtype: DType) -> Result<Tensor> {
    let g = g.to_dtype(DType::F32)?;
    let u = u.to_dtype(DType::F32)?;
    ((g.clone() / (g.neg()?.exp()? + 1.0)?)? * u)?.to_dtype(dtype)
}

#[test]
fn fused_swiglu_nvfp4_down_parity_separate_and_merged_views() -> Result<()> {
    let scale = 0.015f32;
    for dtype in [DType::BF16, DType::F16] {
        for (b, s, k, n) in [(1usize, 1usize, 128usize, 64usize), (2, 5, 256, 64)] {
            let gate =
                Tensor::from_vec(pattern(b * s * k, 131 + s as u32), (b, s, k), &Device::Cpu)?
                    .to_dtype(dtype)?;
            let up = Tensor::from_vec(pattern(b * s * k, 257 + k as u32), (b, s, k), &Device::Cpu)?
                .to_dtype(dtype)?;
            let down = row_parallel_nvfp4(n, k, scale, dtype, 11)?;

            let got_3d = try_fused_swiglu_nvfp4_down_with_policy(&gate, &up, &*down, false)?
                .expect("CPU reference fused SwiGLU down_proj must engage");
            assert_eq!(got_3d.dims(), &[b, s, n]);

            // Merged 2D [M, 2*K] zero-copy strided views (shared_gate_up_proj pattern).
            let m = b * s;
            let gate_2d = gate.reshape((m, k))?;
            let up_2d = up.reshape((m, k))?;
            let merged_2d = Tensor::cat(&[&gate_2d, &up_2d], 1)?;
            let g_view = merged_2d.narrow(1, 0, k)?;
            let u_view = merged_2d.narrow(1, k, k)?;
            let got_merged =
                try_fused_swiglu_nvfp4_down_with_policy(&g_view, &u_view, &*down, false)?
                    .expect("merged strided view must engage");
            assert_eq!(got_merged.dims(), &[m, n]);
            assert_eq!(to_f32(&got_merged)?, to_f32(&got_3d)?);

            // Bit-exact against ref_swiglu_rounded -> quantize_activations_nvfp4 -> forward_prequantized.
            let act_rn = ref_swiglu_rounded(&gate_2d, &up_2d, dtype)?;
            let pre = quantize_activations_nvfp4(&act_rn, scale)?;
            let want_prequant = down.forward_prequantized(&pre)?;
            assert_eq!(
                to_f32(&got_3d)?,
                to_f32(&want_prequant)?,
                "fused SwiGLU down_proj mismatch {dtype:?} b={b} s={s} k={k}"
            );

            // High cosine agreement vs unfused dense forward.
            let unfused = down.forward(&act_rn)?;
            let cos = cosine_sim(&to_f32(&got_3d)?, &to_f32(&unfused)?);
            assert!(
                cos > 0.96,
                "fused SwiGLU down_proj {dtype:?} cosine={cos} drift vs unfused forward"
            );
        }
    }
    Ok(())
}

#[test]
fn fused_swiglu_nvfp4_down_fail_closed_guards() -> Result<()> {
    let (m, k, n) = (2usize, 128usize, 64usize);
    let gate =
        Tensor::from_vec(pattern(m * k, 311), (m, k), &Device::Cpu)?.to_dtype(DType::BF16)?;
    let up = Tensor::from_vec(pattern(m * k, 419), (m, k), &Device::Cpu)?.to_dtype(DType::BF16)?;
    let down_nvfp4 = nvfp4_layer(n, k, Some(0.5), DType::BF16, 12)?;
    let down_noscale = nvfp4_layer(n, k, None, DType::BF16, 13)?;
    let down_unquant = unquant_layer(n, k, DType::BF16)?;

    // Production default on CPU (non-SM12x) fails closed.
    assert!(try_fused_swiglu_nvfp4_down(&gate, &up, &*down_nvfp4)?.is_none());

    // Non-NVFP4 or uncalibrated down_proj fails closed.
    assert!(try_fused_swiglu_nvfp4_down_with_policy(&gate, &up, &*down_unquant, false)?.is_none());
    assert!(try_fused_swiglu_nvfp4_down_with_policy(&gate, &up, &*down_noscale, false)?.is_none());

    // Unaligned K % 64 != 0 fails closed.
    let g48 = Tensor::zeros((m, 48), DType::BF16, &Device::Cpu)?;
    let u48 = Tensor::zeros((m, 48), DType::BF16, &Device::Cpu)?;
    let down48 = nvfp4_layer(n, 48, Some(0.5), DType::BF16, 14)?;
    assert!(try_fused_swiglu_nvfp4_down_with_policy(&g48, &u48, &*down48, false)?.is_none());

    // Shape/dtype mismatch fails closed.
    let u_f16 = up.to_dtype(DType::F16)?;
    assert!(try_fused_swiglu_nvfp4_down_with_policy(&gate, &u_f16, &*down_nvfp4, false)?.is_none());
    let u_bad = Tensor::zeros((m + 1, k), DType::BF16, &Device::Cpu)?;
    assert!(try_fused_swiglu_nvfp4_down_with_policy(&gate, &u_bad, &*down_nvfp4, false)?.is_none());

    // Training/autograd Var inputs fail closed.
    let gate_var = Var::from_tensor(&gate)?;
    let up_var = Var::from_tensor(&up)?;
    assert!(try_fused_swiglu_nvfp4_down_with_policy(
        gate_var.as_tensor(),
        &up,
        &*down_nvfp4,
        false
    )?
    .is_none());
    assert!(try_fused_swiglu_nvfp4_down_with_policy(
        &gate,
        up_var.as_tensor(),
        &*down_nvfp4,
        false
    )?
    .is_none());
    Ok(())
}

#[test]
fn fused_rms_norm_pair_with_norm_parity_and_offset() -> Result<()> {
    let eps = 1e-6f64;
    let scale = 0.015f32;
    for dtype in [DType::BF16, DType::F16] {
        for add_unit_offset in [false, true] {
            for (b, s, k) in [(1usize, 1usize, 128usize), (2, 4, 128)] {
                let x =
                    Tensor::from_vec(pattern(b * s * k, 521 + s as u32), (b, s, k), &Device::Cpu)?
                        .to_dtype(dtype)?;
                let res =
                    Tensor::from_vec(pattern(b * s * k, 613 + b as u32), (b, s, k), &Device::Cpu)?
                        .to_dtype(dtype)?;
                let raw_w = Tensor::from_vec(pattern(k, 719), k, &Device::Cpu)?.to_dtype(dtype)?;
                let gemma = gemma_norm(raw_w, eps, add_unit_offset)?;
                let qrms = QRmsNorm::from_weight(gemma.weight().clone(), eps);

                let a = column_parallel_nvfp4(64, k, scale, dtype, 21)?;
                let b_proj = column_parallel_nvfp4(64, k, scale, dtype, 22)?;
                let merged = column_parallel_nvfp4(128, k, scale, dtype, 23)?;

                let (res_out, normed, a_out, b_out) = try_fused_rms_norm_pair_with_norm_and_policy(
                    &x,
                    Some(&res),
                    NormSpec::from_gemma(&gemma),
                    &*a,
                    &*b_proj,
                    false,
                )?
                .expect("CPU reference fused pair_with_norm must engage");
                let res_out = res_out.expect("residual_out must be present");

                let (res_s, normed_s, merged_out) = try_fused_rms_norm_single_with_norm_and_policy(
                    &x,
                    Some(&res),
                    NormSpec::from_qrms(&qrms),
                    &*merged,
                    false,
                )?
                .expect("CPU reference fused single_with_norm must engage");
                let res_s = res_s.expect("single residual_out must be present");

                let want_sum_rn = ref_add_rn(&x, &res)?;
                let want_normed_rn = ref_rms_norm_rn(&want_sum_rn, gemma.weight(), eps as f32)?;
                assert_eq!(to_f32(&res_out)?, to_f32(&want_sum_rn)?);
                assert_eq!(to_f32(&res_s)?, to_f32(&want_sum_rn)?);
                assert_eq!(normed.dims(), &[b, s, k]);
                assert_eq!(normed.dtype(), dtype);
                assert_eq!(to_f32(&normed)?, to_f32(&want_normed_rn)?);
                assert_eq!(to_f32(&normed_s)?, to_f32(&want_normed_rn)?);

                let shared =
                    try_shared_nvfp4_project_with_policy(&want_normed_rn, &[&*a, &*b_proj], false)?
                        .unwrap();
                assert_eq!(to_f32(&a_out)?, to_f32(&shared[0])?);
                assert_eq!(to_f32(&b_out)?, to_f32(&shared[1])?);

                // Verify close parity against unfused QRmsNorm::forward_of_sum + dense forward.
                let (want_sum_ops, want_normed_ops) = qrms.forward_of_sum(&x, &res)?;
                assert!(cosine_sim(&to_f32(&res_out)?, &to_f32(&want_sum_ops)?) > 0.9999);
                assert!(cosine_sim(&to_f32(&normed)?, &to_f32(&want_normed_ops)?) > 0.9999);
                assert!(
                    cosine_sim(&to_f32(&a_out)?, &to_f32(&a.forward(&want_normed_ops)?)?) > 0.96,
                    "a_out drift dtype={dtype:?} offset={add_unit_offset}"
                );
                assert!(
                    cosine_sim(
                        &to_f32(&b_out)?,
                        &to_f32(&b_proj.forward(&want_normed_ops)?)?
                    ) > 0.96,
                    "b_out drift dtype={dtype:?} offset={add_unit_offset}"
                );
                assert!(
                    cosine_sim(
                        &to_f32(&merged_out)?,
                        &to_f32(&merged.forward(&want_normed_ops)?)?
                    ) > 0.96,
                    "merged_out drift dtype={dtype:?} offset={add_unit_offset}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn fused_rms_norm_pair_with_norm_fail_closed_guards() -> Result<()> {
    let (b, s, k) = (1usize, 3usize, 128usize);
    let x = Tensor::from_vec(pattern(b * s * k, 811), (b, s, k), &Device::Cpu)?
        .to_dtype(DType::BF16)?;
    let res = Tensor::from_vec(pattern(b * s * k, 823), (b, s, k), &Device::Cpu)?
        .to_dtype(DType::BF16)?;
    let norm = QRmsNorm::from_weight(Tensor::ones(k, DType::BF16, &Device::Cpu)?, 1e-6);

    let a = nvfp4_layer(64, k, Some(0.5), DType::BF16, 31)?;
    let b_same = nvfp4_layer(64, k, Some(0.5), DType::BF16, 32)?;
    let b_diff = nvfp4_layer(64, k, Some(0.25), DType::BF16, 33)?;
    let b_unquant = unquant_layer(64, k, DType::BF16)?;

    // Production default on CPU (non-SM12x) fails closed.
    assert!(try_fused_rms_norm_pair_with_norm(
        &x,
        Some(&res),
        NormSpec::from_qrms(&norm),
        &*a,
        &*b_same
    )?
    .is_none());

    // Mismatched input_scale, non-NVFP4 sibling, mismatched residual shape, or autograd fail closed.
    assert!(try_fused_rms_norm_pair_with_norm_and_policy(
        &x,
        Some(&res),
        NormSpec::from_qrms(&norm),
        &*a,
        &*b_diff,
        false
    )?
    .is_none());
    assert!(try_fused_rms_norm_pair_with_norm_and_policy(
        &x,
        Some(&res),
        NormSpec::from_qrms(&norm),
        &*a,
        &*b_unquant,
        false
    )?
    .is_none());
    let bad_res = Tensor::zeros((b, s + 1, k), DType::BF16, &Device::Cpu)?;
    assert!(try_fused_rms_norm_pair_with_norm_and_policy(
        &x,
        Some(&bad_res),
        NormSpec::from_qrms(&norm),
        &*a,
        &*b_same,
        false
    )?
    .is_none());
    let x_var = Var::from_tensor(&x)?;
    assert!(try_fused_rms_norm_pair_with_norm_and_policy(
        x_var.as_tensor(),
        Some(&res),
        NormSpec::from_qrms(&norm),
        &*a,
        &*b_same,
        false
    )?
    .is_none());
    Ok(())
}

#[test]
fn fused_moe_forward_with_nvfp4_norm_matches_unfused_end_to_end() -> Result<()> {
    use crate::models::quantized_qwen3_5_moe::{Banks, FusedMoe};

    let (b, s, h, inter, experts, topk) = (2usize, 3usize, 128usize, 64usize, 4usize, 2usize);
    let eps = 1e-6f64;
    let scale = 0.015f32;
    let dtype = DType::BF16;

    let x = Tensor::from_vec(pattern(b * s * h, 901), (b, s, h), &Device::Cpu)?.to_dtype(dtype)?;
    let res =
        Tensor::from_vec(pattern(b * s * h, 907), (b, s, h), &Device::Cpu)?.to_dtype(dtype)?;
    let raw_w = Tensor::from_vec(pattern(h, 919), h, &Device::Cpu)?.to_dtype(dtype)?;
    let norm = QRmsNorm::from_weight((&raw_w + 1.0)?, eps);

    let router = unquant_layer(experts, h, dtype)?;
    let shared_gate = unquant_layer(1, h, dtype)?;

    // Build stacked NVFP4 routed expert banks (Banks::Quant) with shared gate/up gs.
    let mut exp_tensors = HashMap::new();
    for e in 0..experts {
        for (proj, n, k, seed, in_s) in [
            ("gate_proj", inter, h, 40 + e, 0.5f32),
            ("up_proj", inter, h, 50 + e, 0.25f32),
            ("down_proj", h, inter, 60 + e, 0.5f32),
        ] {
            let (wq, ws) = nvfp4_tensors(n, k, seed)?;
            exp_tensors.insert(format!("{e}.{proj}.weight"), wq);
            exp_tensors.insert(format!("{e}.{proj}.weight_scale"), ws);
            exp_tensors.insert(
                format!("{e}.{proj}.weight_scale_2"),
                Tensor::new(0.75f32, &Device::Cpu)?,
            );
            exp_tensors.insert(
                format!("{e}.{proj}.input_scale"),
                Tensor::new(in_s, &Device::Cpu)?,
            );
        }
    }
    let exp_vb = vb_from_tensors(exp_tensors, dtype, &Device::Cpu)?;
    let banks_gate = NVFP4Layer::experts(
        exp_vb.clone(),
        "gate_proj",
        &["up_proj"],
        experts,
        inter,
        h,
        dtype,
    )?;
    let banks_up = NVFP4Layer::experts(
        exp_vb.clone(),
        "up_proj",
        &["gate_proj"],
        experts,
        inter,
        h,
        dtype,
    )?;
    let banks_down = NVFP4Layer::experts(exp_vb, "down_proj", &[], experts, h, inter, dtype)?;

    let sh_gate = column_parallel_nvfp4(inter, h, scale, dtype, 71)?;
    let sh_up = column_parallel_nvfp4(inter, h, scale, dtype, 72)?;
    let sh_down = row_parallel_nvfp4(h, inter, scale, dtype, 73)?;

    let moe = FusedMoe::from_test_parts(
        router,
        Banks::Quant([
            Arc::new(banks_gate),
            Arc::new(banks_up),
            Arc::new(banks_down),
        ]),
        shared_gate,
        sh_gate,
        sh_up,
        None,
        sh_down,
        topk,
        dtype,
    );

    // Production default on CPU fails closed cleanly.
    assert!(moe
        .forward_with_nvfp4_norm(&x, Some(&res), NormSpec::from_qrms(&norm), None)?
        .is_none());

    // CPU reference policy executes fused RMSNorm+residual -> NVFP4 shared expert + router/routed.
    let (res_out, ffn_fused) = moe
        .forward_with_nvfp4_norm_with_policy(
            &x,
            Some(&res),
            NormSpec::from_qrms(&norm),
            None,
            false,
        )?
        .expect("CPU reference FusedMoe::forward_with_nvfp4_norm must engage");
    let res_out = res_out.expect("residual_out must be present");

    let (want_mid, want_normed) = norm.forward_of_sum(&x, &res)?;
    let ffn_unfused = moe.forward(&want_normed)?;

    assert!(cosine_sim(&to_f32(&res_out)?, &to_f32(&want_mid)?) > 0.9999);
    let cos = cosine_sim(&to_f32(&ffn_fused)?, &to_f32(&ffn_unfused)?);
    assert!(
        cos > 0.985,
        "FusedMoe::forward_with_nvfp4_norm cosine={cos} drift vs unfused forward_of_sum+forward"
    );
    Ok(())
}

#[test]
fn fused_final_rms_norm_lm_head_matches_unfused_and_fails_closed() -> Result<()> {
    let eps = 1e-6f64;
    let scale = 0.015f32;
    let vocab = 256usize;

    for dtype in [DType::BF16, DType::F16] {
        for add_unit_offset in [false, true] {
            for (b, s, k) in [(1usize, 1usize, 128usize), (2, 3, 128)] {
                let x =
                    Tensor::from_vec(pattern(b * s * k, 1009 + s as u32), (b, s, k), &Device::Cpu)?
                        .to_dtype(dtype)?;
                let raw_w = Tensor::from_vec(pattern(k, 1021), k, &Device::Cpu)?.to_dtype(dtype)?;
                let gemma = gemma_norm(raw_w, eps, add_unit_offset)?;
                let qrms = QRmsNorm::from_weight(gemma.weight().clone(), eps);
                let lm_head = column_parallel_nvfp4(vocab, k, scale, dtype, 81)?;

                let (res_g, logits_g) = try_fused_rms_norm_single_with_policy(
                    &x,
                    None,
                    NormSpec::from_gemma(&gemma),
                    &*lm_head,
                    false,
                )?
                .expect("Gemma final norm -> NVFP4 lm_head must engage");
                assert!(res_g.is_none());

                let (res_q, logits_q) = try_fused_rms_norm_single_with_policy(
                    &x,
                    None,
                    NormSpec::from_qrms(&qrms),
                    &*lm_head,
                    false,
                )?
                .expect("QRmsNorm final norm -> NVFP4 lm_head must engage");
                assert!(res_q.is_none());

                let (res_n, normed_n, logits_n) = try_fused_rms_norm_single_with_norm_and_policy(
                    &x,
                    None,
                    NormSpec::from_gemma(&gemma),
                    &*lm_head,
                    false,
                )?
                .expect("final norm -> (normed, NVFP4 lm_head) must engage");
                assert!(res_n.is_none());

                let normed_rn = ref_rms_norm_rn(&x, gemma.weight(), eps as f32)?;
                let pre = quantize_activations_nvfp4(&normed_rn.reshape((b * s, k))?, scale)?;
                let want_prequant = lm_head.forward_prequantized(&pre)?.reshape((b, s, vocab))?;

                assert_eq!(logits_g.dims(), &[b, s, vocab]);
                assert_eq!(to_f32(&logits_g)?, to_f32(&want_prequant)?);
                assert_eq!(to_f32(&logits_q)?, to_f32(&want_prequant)?);
                assert_eq!(to_f32(&logits_n)?, to_f32(&want_prequant)?);
                assert_eq!(to_f32(&normed_n)?, to_f32(&normed_rn)?);

                // Close parity against unfused norm.forward + lm_head.forward.
                let unfused_norm = gemma.forward(&x)?;
                let unfused_logits = lm_head.forward(&unfused_norm)?;
                let cos = cosine_sim(&to_f32(&logits_g)?, &to_f32(&unfused_logits)?);
                assert!(
                    cos > 0.96,
                    "final norm->lm_head cosine={cos} drift dtype={dtype:?} offset={add_unit_offset}"
                );
            }
        }
    }

    // Fail-closed guards: non-SM12x default, BF16 lm_head, uncalibrated NVFP4, dtype mismatch, Var.
    let k = 128usize;
    let x =
        Tensor::from_vec(pattern(2 * k, 1103), (1, 2, k), &Device::Cpu)?.to_dtype(DType::BF16)?;
    let norm = QRmsNorm::from_weight(Tensor::ones(k, DType::BF16, &Device::Cpu)?, eps);
    let nvfp4 = nvfp4_layer(vocab, k, Some(scale), DType::BF16, 82)?;
    let nvfp4_uncal = nvfp4_layer(vocab, k, None, DType::BF16, 83)?;
    let bf16_head = unquant_layer(vocab, k, DType::BF16)?;

    assert!(try_fused_rms_norm_single(&x, None, NormSpec::from_qrms(&norm), &*nvfp4)?.is_none());
    assert!(
        try_fused_rms_norm_single_with_norm(&x, None, NormSpec::from_qrms(&norm), &*nvfp4)?
            .is_none()
    );
    assert!(try_fused_rms_norm_single_with_policy(
        &x,
        None,
        NormSpec::from_qrms(&norm),
        &*bf16_head,
        false
    )?
    .is_none());
    assert!(try_fused_rms_norm_single_with_policy(
        &x,
        None,
        NormSpec::from_qrms(&norm),
        &*nvfp4_uncal,
        false
    )?
    .is_none());
    let norm_f32 = QRmsNorm::from_weight(Tensor::ones(k, DType::F32, &Device::Cpu)?, eps);
    assert!(try_fused_rms_norm_single_with_policy(
        &x,
        None,
        NormSpec::from_qrms(&norm_f32),
        &*nvfp4,
        false
    )?
    .is_none());
    let x_var = Var::from_tensor(&x)?;
    assert!(try_fused_rms_norm_single_with_policy(
        x_var.as_tensor(),
        None,
        NormSpec::from_qrms(&norm),
        &*nvfp4,
        false
    )?
    .is_none());
    Ok(())
}
