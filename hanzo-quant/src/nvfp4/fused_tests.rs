use float8::F8E4M3;
use hanzo_ml::{DType, Device, Result, Tensor};

use super::*;
use crate::quantize::nvfp4 as quantize_nvfp4_linear;

fn ref_rms_norm(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    let dtype = x.dtype();
    let (m, k) = x.dims2()?;
    let xv = x.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let wv = weight
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let inv_k = 1.0f32 / (k as f32);
    let mut out = vec![0.0f32; m * k];
    for r in 0..m {
        let off = r * k;
        let sum_sq: f32 = xv[off..off + k].iter().map(|v| v * v).sum();
        let inv_rms = 1.0f32 / (sum_sq * inv_k + eps).sqrt();
        for j in 0..k {
            out[off + j] = round_to_dtype((xv[off + j] * inv_rms) * wv[j], dtype);
        }
    }
    Tensor::from_vec(out, (m, k), &Device::Cpu)?.to_dtype(dtype)
}

fn make_pattern(len: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            ((s >> 8) as f32 / 8_388_608.0 - 1.0) * 1.75
        })
        .collect()
}

fn make_nvfp4_weight(n: usize, k: usize, seed: usize) -> Result<(Tensor, Tensor)> {
    let packed: Vec<u8> = (0..n * k / 2)
        .map(|i| ((i * 37 + seed * 13 + 11) % 256) as u8)
        .collect();
    let scales: Vec<f32> = (0..n * (k / NVFP4_BLOCK_SIZE))
        .map(|i| [0.5f32, 1.0, 2.0, 0.25, 1.5][(i + seed) % 5])
        .collect();
    Ok((
        Tensor::from_vec(packed, (n, k / 2), &Device::Cpu)?,
        Tensor::from_vec(scales, (n, k / NVFP4_BLOCK_SIZE), &Device::Cpu)?
            .to_dtype(DType::F8E4M3)?,
    ))
}

#[test]
fn nvfp4_fused_rmsnorm_bit_exact_vs_separate() -> Result<()> {
    let eps = 1e-6f32;
    let input_scale = 0.375f32;
    for dtype in [DType::BF16, DType::F16] {
        for (m, k) in [
            (1usize, 64usize),
            (4, 128),
            (17, 256),
            (127, 64),
            (128, 64),
            (129, 128),
        ] {
            let x = Tensor::from_vec(make_pattern(m * k, 42 + m as u32), (m, k), &Device::Cpu)?
                .to_dtype(dtype)?;
            let w = Tensor::from_vec(make_pattern(k, 99 + k as u32), k, &Device::Cpu)?
                .to_dtype(dtype)?;

            let fused = rms_norm_quantize_nvfp4(&x, None, &w, eps, input_scale)?;
            assert!(fused.residual_out().is_none());
            assert_eq!((fused.m(), fused.k(), fused.dtype()), (m, k, dtype));
            assert_eq!(fused.input_scale(), input_scale);

            let normed = ref_rms_norm(&x, &w, eps)?;
            let (want_codes, want_scales_lin) = quantize_nvfp4_linear(&normed, 1.0 / input_scale)?;
            let want_bits: Vec<u8> = want_scales_lin
                .flatten_all()?
                .to_vec1::<F8E4M3>()?
                .into_iter()
                .map(|v| v.to_bits())
                .collect();
            let want_swizzled = swizzle_scales_host(&want_bits, m, k)?;

            assert_eq!(
                fused.packed().flatten_all()?.to_vec1::<u8>()?,
                want_codes.flatten_all()?.to_vec1::<u8>()?,
                "packed FP4 mismatch dtype={dtype:?} m={m} k={k}"
            );
            assert_eq!(
                fused.scale_swizzled().flatten_all()?.to_vec1::<u8>()?,
                want_swizzled,
                "swizzled FP8 scales (incl. zeroed padding) mismatch dtype={dtype:?} m={m} k={k}"
            );
        }
    }
    Ok(())
}

#[test]
fn nvfp4_fused_rmsnorm_with_residual_bit_exact() -> Result<()> {
    let eps = 1e-5f32;
    let input_scale = 0.5f32;
    for dtype in [DType::BF16, DType::F16] {
        let (m, k) = (7usize, 256usize);
        let x =
            Tensor::from_vec(make_pattern(m * k, 101), (m, k), &Device::Cpu)?.to_dtype(dtype)?;
        let res =
            Tensor::from_vec(make_pattern(m * k, 202), (m, k), &Device::Cpu)?.to_dtype(dtype)?;
        let w = Tensor::from_vec(make_pattern(k, 303), k, &Device::Cpu)?.to_dtype(dtype)?;

        let fused = rms_norm_quantize_nvfp4(&x, Some(&res), &w, eps, input_scale)?;
        // Reference x + residual using exact IEEE-754 RN conversion (matching CUDA
        // `__float2bfloat16_rn` / `__float2half_rn`).
        let x_f32 = x.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let r_f32 = res.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let sum_rn: Vec<f32> = x_f32
            .iter()
            .zip(&r_f32)
            .map(|(a, b)| round_to_dtype(a + b, dtype))
            .collect();
        let x_plus_res = Tensor::from_vec(sum_rn, (m, k), &Device::Cpu)?.to_dtype(dtype)?;
        let got_res = fused
            .residual_out()
            .expect("residual_out must be present")
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let want_res = x_plus_res
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(got_res, want_res, "residual sum mismatch for {dtype:?}");

        let separate = rms_norm_quantize_nvfp4(&x_plus_res, None, &w, eps, input_scale)?;
        assert_eq!(
            fused.packed().flatten_all()?.to_vec1::<u8>()?,
            separate.packed().flatten_all()?.to_vec1::<u8>()?,
        );
        assert_eq!(
            fused.scale_swizzled().flatten_all()?.to_vec1::<u8>()?,
            separate.scale_swizzled().flatten_all()?.to_vec1::<u8>()?,
        );
    }
    Ok(())
}

#[test]
fn nvfp4_sibling_projection_reuse_matches_separate_matmul() -> Result<()> {
    let (m, k) = (5usize, 128usize);
    let eps = 1e-6f32;
    let input_scale = 0.25f32;
    let x =
        Tensor::from_vec(make_pattern(m * k, 7), (m, k), &Device::Cpu)?.to_dtype(DType::BF16)?;
    let norm_w = Tensor::from_vec(make_pattern(k, 19), k, &Device::Cpu)?.to_dtype(DType::BF16)?;

    // One fused RMSNorm + quantize shared across Q, K, V sibling projections.
    let shared = rms_norm_quantize_nvfp4(&x, None, &norm_w, eps, input_scale)?;
    let normed = ref_rms_norm(&x, &norm_w, eps)?;
    let (a_codes, a_scales) = quantize_nvfp4_linear(&normed, 1.0 / input_scale)?;
    let a_deq = nvfp4_dequantize(&a_codes, &a_scales, None, DType::F32)?;

    for (proj_idx, (n, w_global, with_bias)) in [
        (64usize, 0.75f32, false),
        (32, 0.50, true),
        (96, 1.25, true),
    ]
    .into_iter()
    .enumerate()
    {
        let (wq, ws) = make_nvfp4_weight(n, k, proj_idx + 1)?;
        let bias = if with_bias {
            Some(
                Tensor::from_vec(make_pattern(n, 500 + proj_idx as u32), n, &Device::Cpu)?
                    .to_dtype(DType::BF16)?,
            )
        } else {
            None
        };
        let got = matmul_prequantized(&shared, &wq, &ws, w_global, bias.as_ref())?;
        let w_deq = nvfp4_dequantize(&wq, &ws, None, DType::F32)?;
        let want_vals: Vec<f32> = a_deq
            .matmul(&w_deq.t()?)?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(|v| round_to_dtype((v * w_global) * input_scale, DType::BF16))
            .collect();
        let mut want = Tensor::from_vec(want_vals, (m, n), &Device::Cpu)?.to_dtype(DType::BF16)?;
        if let Some(b) = &bias {
            want = want.broadcast_add(b)?;
        }
        assert_eq!(
            got.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
            want.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
            "sibling projection {proj_idx} mismatch"
        );
    }
    Ok(())
}

#[test]
fn nvfp4_scale_swizzle_round_trip_and_zero_padding() -> Result<()> {
    for (rows, k) in [
        (1usize, 16usize),
        (3, 48),
        (127, 64),
        (128, 128),
        (130, 192),
    ] {
        let cols = k / NVFP4_BLOCK_SIZE;
        let linear: Vec<u8> = (0..rows * cols)
            .map(|i| ((i * 29 + 7) % 251 + 1) as u8)
            .collect();
        let swizzled = swizzle_scales_host(&linear, rows, k)?;
        assert_eq!(swizzled.len(), swizzled_scale_bytes(rows, k)?);
        let nonzero = swizzled.iter().filter(|&&b| b != 0).count();
        assert_eq!(nonzero, linear.len(), "padding slots must be zero");
        let back = unswizzle_scales_host(&swizzled, rows, k)?;
        assert_eq!(back, linear);
    }
    Ok(())
}

#[test]
fn nvfp4_fused_error_and_alignment_guards() -> Result<()> {
    let x64 = Tensor::zeros((2, 64), DType::BF16, &Device::Cpu)?;
    let w64 = Tensor::ones(64, DType::BF16, &Device::Cpu)?;

    let x24 = Tensor::zeros((2, 24), DType::BF16, &Device::Cpu)?;
    let w24 = Tensor::ones(24, DType::BF16, &Device::Cpu)?;
    assert!(rms_norm_quantize_nvfp4(&x24, None, &w24, 1e-6, 1.0).is_err());

    let xf32 = Tensor::zeros((2, 64), DType::F32, &Device::Cpu)?;
    let wf32 = Tensor::ones(64, DType::F32, &Device::Cpu)?;
    assert!(rms_norm_quantize_nvfp4(&xf32, None, &wf32, 1e-6, 1.0).is_err());

    assert!(rms_norm_quantize_nvfp4(&x64, None, &w64, -1e-6, 1.0).is_err());
    assert!(rms_norm_quantize_nvfp4(&x64, None, &w64, f32::NAN, 1.0).is_err());
    assert!(rms_norm_quantize_nvfp4(&x64, None, &w64, 1e-6, 0.0).is_err());
    assert!(rms_norm_quantize_nvfp4(&x64, None, &w64, 1e-6, -0.5).is_err());
    assert!(rms_norm_quantize_nvfp4(&x64, None, &w64, 1e-6, f32::INFINITY).is_err());

    let bad_res = Tensor::zeros((3, 64), DType::BF16, &Device::Cpu)?;
    assert!(rms_norm_quantize_nvfp4(&x64, Some(&bad_res), &w64, 1e-6, 1.0).is_err());
    let bad_w = Tensor::ones(32, DType::BF16, &Device::Cpu)?;
    assert!(rms_norm_quantize_nvfp4(&x64, None, &bad_w, 1e-6, 1.0).is_err());

    let x_nc = Tensor::zeros((64, 2), DType::BF16, &Device::Cpu)?.t()?;
    let res_ok = Tensor::zeros((2, 64), DType::BF16, &Device::Cpu)?;
    assert!(rms_norm_quantize_nvfp4(&x_nc, Some(&res_ok), &w64, 1e-6, 1.0).is_err());

    let pre64 = rms_norm_quantize_nvfp4(&x64, None, &w64, 1e-6, 1.0)?;
    let (wq_bad_n, ws_bad_n) = make_nvfp4_weight(48, 64, 1)?;
    assert!(matmul_prequantized(&pre64, &wq_bad_n, &ws_bad_n, 1.0, None).is_err());

    let x32 = Tensor::zeros((2, 32), DType::BF16, &Device::Cpu)?;
    let w32 = Tensor::ones(32, DType::BF16, &Device::Cpu)?;
    let pre32 = rms_norm_quantize_nvfp4(&x32, None, &w32, 1e-6, 1.0)?;
    let (wq_bad_k, ws_bad_k) = make_nvfp4_weight(32, 32, 2)?;
    assert!(matmul_prequantized(&pre32, &wq_bad_k, &ws_bad_k, 1.0, None).is_err());
    Ok(())
}

#[test]
fn nvfp4_layer_forward_prequantized_matches_matmul_prequantized() -> Result<()> {
    use crate::{NVFP4Layer, QuantMethod, QuantMethodConfig};
    let (m, n, k) = (4usize, 64usize, 128usize);
    let (wq, ws) = make_nvfp4_weight(n, k, 9)?;
    let w_global = 0.75f32;
    let w_s2 = Tensor::new(w_global, &Device::Cpu)?;
    let bias = Tensor::from_vec(make_pattern(n, 777), n, &Device::Cpu)?.to_dtype(DType::BF16)?;

    let layer = NVFP4Layer::new(QuantMethodConfig::NVFP4 {
        weight: wq.clone(),
        weight_scale: ws.clone(),
        weight_scale_2: Some(w_s2),
        input_scale: Some(Tensor::new(0.5f32, &Device::Cpu)?),
        bias: Some(bias.clone()),
        dequant_dtype: DType::BF16,
    })?;

    let x =
        Tensor::from_vec(make_pattern(m * k, 314), (m, k), &Device::Cpu)?.to_dtype(DType::BF16)?;
    let norm_w = Tensor::from_vec(make_pattern(k, 271), k, &Device::Cpu)?.to_dtype(DType::BF16)?;
    let pre = rms_norm_quantize_nvfp4(&x, None, &norm_w, 1e-6, 0.5)?;

    let via_layer = layer
        .forward_prequantized(&pre)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let via_fn = matmul_prequantized(&pre, &wq, &ws, w_global, Some(&bias))?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;

    for (i, (a, b)) in via_layer.iter().zip(&via_fn).enumerate() {
        assert!(
            (a - b).abs() <= 0.02 * b.abs().max(1.0),
            "forward_prequantized idx={i}: layer={a}, fn={b}"
        );
    }
    Ok(())
}

#[test]
fn nvfp4_standalone_quantize_activations_bit_exact() -> Result<()> {
    let input_scale = 0.375f32;
    for dtype in [DType::BF16, DType::F16] {
        for (m, k) in [(1usize, 64usize), (5, 128), (129, 64)] {
            let x = Tensor::from_vec(make_pattern(m * k, 73 + m as u32), (m, k), &Device::Cpu)?
                .to_dtype(dtype)?;
            let pre = quantize_activations_nvfp4(&x, input_scale)?;
            assert!(pre.residual_out().is_none());
            assert_eq!((pre.m(), pre.k(), pre.dtype()), (m, k, dtype));
            assert_eq!(pre.input_scale(), input_scale);

            let (want_codes, want_scales) = quantize_nvfp4_linear(&x, 1.0 / input_scale)?;
            let want_bits: Vec<u8> = want_scales
                .flatten_all()?
                .to_vec1::<F8E4M3>()?
                .into_iter()
                .map(|v| v.to_bits())
                .collect();
            let want_swizzled = swizzle_scales_host(&want_bits, m, k)?;

            assert_eq!(
                pre.packed().flatten_all()?.to_vec1::<u8>()?,
                want_codes.flatten_all()?.to_vec1::<u8>()?,
            );
            assert_eq!(
                pre.scale_swizzled().flatten_all()?.to_vec1::<u8>()?,
                want_swizzled,
            );
        }
    }
    Ok(())
}

fn ref_swiglu_rounded(g: &Tensor, u: &Tensor, dtype: DType) -> Result<Tensor> {
    let g = g.to_dtype(DType::F32)?;
    let u = u.to_dtype(DType::F32)?;
    ((g.clone() / (g.neg()?.exp()? + 1.0)?)? * u)?.to_dtype(dtype)
}

#[test]
fn nvfp4_fused_swiglu_bit_exact_vs_swiglu_rounded_and_quantize() -> Result<()> {
    let input_scale = 0.375f32;
    let hint = Tensor::from_vec(vec![input_scale], 1, &Device::Cpu)?;
    for dtype in [DType::BF16, DType::F16] {
        for (m, k) in [
            (1usize, 64usize),
            (4, 128),
            (17, 256),
            (128, 64),
            (129, 128),
        ] {
            let gate = Tensor::from_vec(make_pattern(m * k, 401 + m as u32), (m, k), &Device::Cpu)?
                .to_dtype(dtype)?;
            let up = Tensor::from_vec(make_pattern(m * k, 809 + k as u32), (m, k), &Device::Cpu)?
                .to_dtype(dtype)?;

            let fused = swiglu_quantize_nvfp4(&gate, &up, input_scale, Some(&hint))?;
            assert!(fused.residual_out().is_none());
            assert_eq!((fused.m(), fused.k(), fused.dtype()), (m, k, dtype));
            assert_eq!(fused.input_scale(), input_scale);

            // Merged [M, 2*K] zero-copy strided views (row stride = 2*K).
            let merged = Tensor::cat(&[&gate, &up], 1)?;
            let g_view = merged.narrow(1, 0, k)?;
            let u_view = merged.narrow(1, k, k)?;
            let fused_strided = swiglu_quantize_nvfp4(&g_view, &u_view, input_scale, None)?;

            let act = ref_swiglu_rounded(&gate, &up, dtype)?;
            let separate = quantize_activations_nvfp4(&act, input_scale)?;

            let want_packed = separate.packed().flatten_all()?.to_vec1::<u8>()?;
            let want_scales = separate.scale_swizzled().flatten_all()?.to_vec1::<u8>()?;
            assert_eq!(
                fused.packed().flatten_all()?.to_vec1::<u8>()?,
                want_packed,
                "packed FP4 mismatch dtype={dtype:?} m={m} k={k}"
            );
            assert_eq!(
                fused.scale_swizzled().flatten_all()?.to_vec1::<u8>()?,
                want_scales,
                "swizzled FP8 scales (incl. zeroed padding) mismatch dtype={dtype:?} m={m} k={k}"
            );
            assert_eq!(
                fused_strided.packed().flatten_all()?.to_vec1::<u8>()?,
                want_packed,
                "strided merged packed FP4 mismatch dtype={dtype:?} m={m} k={k}"
            );
            assert_eq!(
                fused_strided
                    .scale_swizzled()
                    .flatten_all()?
                    .to_vec1::<u8>()?,
                want_scales,
                "strided merged swizzled FP8 scales mismatch dtype={dtype:?} m={m} k={k}"
            );
        }
    }
    Ok(())
}

#[test]
fn nvfp4_fused_swiglu_error_and_alignment_guards() -> Result<()> {
    let g64 = Tensor::zeros((2, 64), DType::BF16, &Device::Cpu)?;
    let u64 = Tensor::zeros((2, 64), DType::BF16, &Device::Cpu)?;
    let g24 = Tensor::zeros((2, 24), DType::BF16, &Device::Cpu)?;
    let u24 = Tensor::zeros((2, 24), DType::BF16, &Device::Cpu)?;
    assert!(swiglu_quantize_nvfp4(&g24, &u24, 1.0, None).is_err());

    let gf32 = Tensor::zeros((2, 64), DType::F32, &Device::Cpu)?;
    let uf32 = Tensor::zeros((2, 64), DType::F32, &Device::Cpu)?;
    assert!(swiglu_quantize_nvfp4(&gf32, &uf32, 1.0, None).is_err());

    let u_f16 = Tensor::zeros((2, 64), DType::F16, &Device::Cpu)?;
    assert!(swiglu_quantize_nvfp4(&g64, &u_f16, 1.0, None).is_err());

    let u_bad_shape = Tensor::zeros((3, 64), DType::BF16, &Device::Cpu)?;
    assert!(swiglu_quantize_nvfp4(&g64, &u_bad_shape, 1.0, None).is_err());

    assert!(swiglu_quantize_nvfp4(&g64, &u64, 0.0, None).is_err());
    assert!(swiglu_quantize_nvfp4(&g64, &u64, -0.5, None).is_err());
    assert!(swiglu_quantize_nvfp4(&g64, &u64, f32::NAN, None).is_err());
    assert!(swiglu_quantize_nvfp4(&g64, &u64, f32::INFINITY, None).is_err());
    Ok(())
}

#[test]
fn nvfp4_fused_rmsnorm_with_norm_bit_exact_vs_separate() -> Result<()> {
    let eps = 1e-6f32;
    let input_scale = 0.375f32;
    for dtype in [DType::BF16, DType::F16] {
        for add_unit_offset in [false, true] {
            for with_residual in [false, true] {
                for (m, k) in [(1usize, 64usize), (7, 128), (129, 64)] {
                    let x = Tensor::from_vec(
                        make_pattern(m * k, 501 + m as u32),
                        (m, k),
                        &Device::Cpu,
                    )?
                    .to_dtype(dtype)?;
                    let res = with_residual
                        .then(|| {
                            Tensor::from_vec(
                                make_pattern(m * k, 607 + k as u32),
                                (m, k),
                                &Device::Cpu,
                            )?
                            .to_dtype(dtype)
                        })
                        .transpose()?;
                    let raw_w = Tensor::from_vec(make_pattern(k, 709 + k as u32), k, &Device::Cpu)?
                        .to_dtype(dtype)?;
                    let eff_w = if add_unit_offset {
                        (&raw_w + 1.0)?
                    } else {
                        raw_w
                    };

                    let (res_out, normed, pre) = rms_norm_quantize_nvfp4_with_norm(
                        &x,
                        res.as_ref(),
                        &eff_w,
                        eps,
                        input_scale,
                    )?;
                    assert_eq!(res_out.is_some(), with_residual);
                    assert_eq!(normed.dims(), &[m, k]);
                    assert_eq!(normed.dtype(), dtype);
                    assert_eq!((pre.m(), pre.k(), pre.dtype()), (m, k, dtype));
                    assert_eq!(pre.input_scale(), input_scale);

                    let x_eff = match &res {
                        Some(r) => {
                            let xf = x.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                            let rf = r.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                            let sum_rn: Vec<f32> = xf
                                .iter()
                                .zip(&rf)
                                .map(|(a, b)| round_to_dtype(a + b, dtype))
                                .collect();
                            let want_res =
                                Tensor::from_vec(sum_rn, (m, k), &Device::Cpu)?.to_dtype(dtype)?;
                            assert_eq!(
                                res_out
                                    .as_ref()
                                    .unwrap()
                                    .to_dtype(DType::F32)?
                                    .flatten_all()?
                                    .to_vec1::<f32>()?,
                                want_res
                                    .to_dtype(DType::F32)?
                                    .flatten_all()?
                                    .to_vec1::<f32>()?,
                                "residual_out mismatch dtype={dtype:?} offset={add_unit_offset}"
                            );
                            want_res
                        }
                        None => x.clone(),
                    };

                    let want_normed = ref_rms_norm(&x_eff, &eff_w, eps)?;
                    assert_eq!(
                        normed.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
                        want_normed
                            .to_dtype(DType::F32)?
                            .flatten_all()?
                            .to_vec1::<f32>()?,
                        "normed mismatch dtype={dtype:?} offset={add_unit_offset} res={with_residual} m={m} k={k}"
                    );

                    let want_pre = quantize_activations_nvfp4(&want_normed, input_scale)?;
                    assert_eq!(
                        pre.packed().flatten_all()?.to_vec1::<u8>()?,
                        want_pre.packed().flatten_all()?.to_vec1::<u8>()?,
                        "prequant packed mismatch dtype={dtype:?} offset={add_unit_offset} res={with_residual}"
                    );
                    assert_eq!(
                        pre.scale_swizzled().flatten_all()?.to_vec1::<u8>()?,
                        want_pre.scale_swizzled().flatten_all()?.to_vec1::<u8>()?,
                        "prequant swizzled scale mismatch dtype={dtype:?} offset={add_unit_offset} res={with_residual}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn nvfp4_stacked_gather_forward_prequantized_matches_gather_forward() -> Result<()> {
    use crate::{NVFP4Layer, QuantMethod};
    use std::collections::HashMap;
    use std::sync::Arc;

    let (experts, n, k, tokens, topk) = (4usize, 32usize, 64usize, 3usize, 2usize);
    let mut tensors = HashMap::new();
    for e in 0..experts {
        for (proj, seed, in_scale) in [("gate_proj", 10 + e, 0.5f32), ("up_proj", 30 + e, 0.25f32)]
        {
            let (wq, ws) = make_nvfp4_weight(n, k, seed)?;
            tensors.insert(format!("{e}.{proj}.weight"), wq);
            tensors.insert(format!("{e}.{proj}.weight_scale"), ws);
            tensors.insert(
                format!("{e}.{proj}.weight_scale_2"),
                Tensor::new(0.75f32, &Device::Cpu)?,
            );
            tensors.insert(
                format!("{e}.{proj}.input_scale"),
                Tensor::new(in_scale, &Device::Cpu)?,
            );
        }
    }
    let path = std::env::temp_dir().join(format!(
        "hanzo-nvfp4-stacked-prequant-{}.safetensors",
        std::process::id()
    ));
    hanzo_ml::safetensors::save(&tensors, &path)?;
    let vb = unsafe {
        crate::ShardedSafeTensors::sharded(
            &[&path],
            DType::BF16,
            &Device::Cpu,
            None,
            Arc::new(|_| true),
        )?
    };
    let _ = std::fs::remove_file(&path);

    let gate = NVFP4Layer::experts(
        vb.clone(),
        "gate_proj",
        &["up_proj"],
        experts,
        n,
        k,
        DType::BF16,
    )?;
    let up = NVFP4Layer::experts(vb, "up_proj", &["gate_proj"], experts, n, k, DType::BF16)?;
    let g_nv = gate
        .as_nvfp4()
        .expect("stacked gate must expose NVFP4Layer");
    let u_nv = up.as_nvfp4().expect("stacked up must expose NVFP4Layer");
    let gs = g_nv.stacked_activation_gs().expect("stacked gs must exist");
    assert_eq!(
        Some(gs.to_bits()),
        u_nv.stacked_activation_gs().map(f32::to_bits)
    );

    let x = Tensor::from_vec(make_pattern(tokens * k, 911), (tokens, k), &Device::Cpu)?
        .to_dtype(DType::BF16)?;
    let ids = Tensor::from_vec(vec![0u32, 2, 1, 3, 2, 0], (tokens, topk), &Device::Cpu)?;

    let (codes, scales) = crate::quantize::nvfp4(&x, gs)?;
    let g_pre = g_nv.gather_forward_prequantized(&codes, &scales, &ids, false, DType::BF16)?;
    let u_pre = u_nv.gather_forward_prequantized(&codes, &scales, &ids, false, DType::BF16)?;
    let g_ref = gate.gather_forward(&x, &ids)?;
    let u_ref = up.gather_forward(&x, &ids)?;

    assert_eq!(
        g_pre
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?,
        g_ref
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?,
    );
    assert_eq!(
        u_pre
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?,
        u_ref
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?,
    );
    Ok(())
}
