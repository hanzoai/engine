#![allow(unused_imports)]

use half::{bf16, f16};
use hanzo_ml::{DType, Device, Result, Tensor};
use hanzo_nn::{Linear, Module};

use crate::blockwise_fp8::ops;

#[test]
fn test_fp8_blockwise_dequant() -> Result<()> {
    let dev = &Device::Cpu;
    let weight = Tensor::ones((5, 5), DType::F8E4M3, dev)?;
    let weight_block_size = vec![2, 2];
    let inv_scales = Tensor::arange(0f32, (3 * 3) as f32, dev)?.reshape((3, 3))?;

    let dequant =
        ops::fp8_blockwise_dequantize(&weight, &inv_scales, weight_block_size, DType::F32)?;

    let res = dequant.to_vec2::<f32>()?;
    assert_eq!(
        res,
        vec![
            vec![0., 0., 1., 1., 2.],
            vec![0., 0., 1., 1., 2.],
            vec![3., 3., 4., 4., 5.],
            vec![3., 3., 4., 4., 5.],
            vec![6., 6., 7., 7., 8.],
        ]
    );
    Ok(())
}

#[test]
fn test_fp8_blockwise_dequant_bf16() -> Result<()> {
    let dev = &Device::Cpu;
    let weight = Tensor::ones((5, 5), DType::F8E4M3, dev)?;
    let weight_block_size = vec![2, 2];
    let inv_scales = Tensor::arange(0f32, (3 * 3) as f32, dev)?.reshape((3, 3))?;

    let dequant =
        ops::fp8_blockwise_dequantize(&weight, &inv_scales, weight_block_size, DType::BF16)?;

    let res = dequant.to_vec2::<bf16>()?;
    let expected: Vec<Vec<bf16>> = [
        [0., 0., 1., 1., 2.],
        [0., 0., 1., 1., 2.],
        [3., 3., 4., 4., 5.],
        [3., 3., 4., 4., 5.],
        [6., 6., 7., 7., 8.],
    ]
    .iter()
    .map(|row| row.iter().map(|&v| bf16::from_f32(v)).collect())
    .collect();
    assert_eq!(res, expected);
    Ok(())
}

#[test]
fn test_blockwise_fp8_gemm() -> Result<()> {
    use crate::quantize::Fp8Mode;

    let dev = Device::cuda_if_available(0)?;
    let (m, n, k) = (16usize, 256usize, 256usize);
    let weight_block_size = vec![128, 128];

    let weight_vals: Vec<f32> = (0..(n * k))
        .map(|i| (((i * 37 + 13) % 29) as f32 - 14.0) * 0.5)
        .collect();
    let weight_cpu =
        Tensor::from_vec(weight_vals, (n, k), &Device::Cpu)?.to_dtype(DType::F8E4M3)?;
    let scale_cpu = Tensor::from_vec(vec![0.02f32, 0.03, 0.015, 0.025], (2, 2), &Device::Cpu)?;
    let xs_vals: Vec<f32> = (0..(m * k))
        .map(|i| (((i * 19 + 7) % 23) as f32 - 11.0) * 0.1)
        .collect();
    let xs_cpu = Tensor::from_vec(xs_vals, (m, k), &Device::Cpu)?.to_dtype(DType::BF16)?;

    let weight = weight_cpu.to_device(&dev)?;
    let scale = scale_cpu.to_device(&dev)?;
    let xs = xs_cpu.to_device(&dev)?;

    let weight_dq_f32 =
        ops::fp8_blockwise_dequantize(&weight, &scale, weight_block_size.clone(), DType::F32)?;
    let ref_f32 = xs.to_dtype(DType::F32)?.matmul(&weight_dq_f32.t()?)?;
    assert_eq!((m, n), ref_f32.dims2()?);

    let weight_dq_bf16 =
        ops::fp8_blockwise_dequantize(&weight, &scale, weight_block_size.clone(), DType::BF16)?;
    let lin_bf16 = Linear::new(weight_dq_bf16.clone(), None).forward(&xs)?;
    assert_eq!((m, n), lin_bf16.dims2()?);
    assert_eq!(DType::BF16, lin_bf16.dtype());
    let ref_bf16_weights_f32 = xs
        .to_dtype(DType::F32)?
        .matmul(&weight_dq_bf16.to_dtype(DType::F32)?.t()?)?;
    assert_within_ulp(
        "blockwise_fp8_linear_bf16",
        &lin_bf16,
        &ref_bf16_weights_f32,
    )?;

    let ref_vec = ref_f32
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let lin_vec = lin_bf16
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let rms = (ref_vec.iter().map(|v| v * v).sum::<f32>() / ref_vec.len() as f32).sqrt();
    let lin_max_diff = ref_vec
        .iter()
        .zip(lin_vec.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(
        lin_max_diff <= rms * 0.05 + 1e-2,
        "BF16 linear diverged from F32 dequant matmul: max_abs_diff={lin_max_diff}, rms={rms}"
    );

    let w8a8_ref = ops::w8a8_reference(
        &xs_cpu,
        &weight_cpu,
        &scale_cpu,
        &weight_block_size,
        Fp8Mode::Linear,
    )?;
    assert_eq!((m, n), w8a8_ref.dims2()?);
    assert_eq!(DType::BF16, w8a8_ref.dtype());

    let w8a8_vec = w8a8_ref
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let max_abs_diff = ref_vec
        .iter()
        .zip(w8a8_vec.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(
        max_abs_diff <= rms * 0.15 + 1e-2,
        "w8a8 reference diverged from F32 matmul: max_abs_diff={max_abs_diff}, rms={rms}"
    );

    #[cfg(feature = "cuda")]
    if dev.is_cuda() {
        let cuda_out =
            ops::fp8_blockwise_matmul(&xs, &weight, &scale, &weight_block_size, Fp8Mode::Linear)?;
        assert_eq!((m, n), cuda_out.dims2()?);
        assert_eq!(DType::BF16, cuda_out.dtype());
        assert_within_ulp("blockwise_fp8_gemm_cuda", &cuda_out, &w8a8_ref)?;
    }
    Ok(())
}

/// Random block-FP8 weights `[.., N, K]` with scales around a real checkpoint's.
#[cfg(any(feature = "cuda", feature = "metal"))]
fn fp8_weight(shape: &[usize], dev: &Device) -> Result<(Tensor, Tensor)> {
    let n = shape[shape.len() - 2];
    let k = shape[shape.len() - 1];
    let w = (Tensor::randn(0f32, 1f32, shape, &Device::Cpu)? * 100.0)?
        .clamp(-448f32, 448f32)?
        .to_dtype(DType::F8E4M3)?;
    let mut sshape = shape[..shape.len() - 2].to_vec();
    sshape.extend([n.div_ceil(128), k.div_ceil(128)]);
    let s = Tensor::rand(1e-4f32, 3e-4f32, sshape.as_slice(), &Device::Cpu)?;
    Ok((w.to_device(dev)?, s.to_device(dev)?))
}

/// Within 1 bf16 ulp of the reference plus 2^-10 * rms(reference) per row.
fn assert_within_ulp(what: &str, got: &Tensor, want: &Tensor) -> Result<()> {
    let g = got.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
    let w = want.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
    let cols = *w.dims().last().unwrap();
    let g = g.flatten_all()?.to_vec1::<f32>()?;
    let w = w.flatten_all()?.to_vec1::<f32>()?;
    for (r, (gr, wr)) in g.chunks(cols).zip(w.chunks(cols)).enumerate() {
        let rms = (wr.iter().map(|v| v * v).sum::<f32>() / cols as f32).sqrt();
        for (i, (a, b)) in gr.iter().zip(wr).enumerate() {
            let ulp = f32::from_bits(b.abs().to_bits() & 0x7f80_0000) / 128.0;
            let bound = ulp + rms / 1024.0;
            assert!(
                (a - b).abs() <= bound,
                "{what}: row {r} col {i}: {a} vs {b} (bound {bound})"
            );
        }
    }
    Ok(())
}

#[cfg(feature = "metal")]
#[test]
fn test_fp8_blockwise_dequant_metal_vs_cpu_all_dtypes() -> Result<()> {
    let Ok(metal_dev) = Device::new_metal(0) else {
        return Ok(());
    };
    // Cover non-aligned dims and non-square blocks.
    let cases: &[((usize, usize), [usize; 2])] = &[
        ((5, 5), [2, 2]),
        ((13, 19), [4, 6]),
        ((131, 257), [128, 128]),
    ];
    for &((h, w), blk) in cases {
        let vals: Vec<f32> = (0..(h * w))
            .map(|i| {
                // Span subnormals, normals, and high range [256..448] with both signs
                let raw = ((i * 73 + 11) % 256) as u8;
                let byte = if (raw & 0x7F) == 0x7F { 0x7E } else { raw };
                float8::F8E4M3::from_bits(byte).to_f32()
            })
            .collect();
        let w_cpu = Tensor::from_vec(vals, (h, w), &Device::Cpu)?.to_dtype(DType::F8E4M3)?;
        let gy = h.div_ceil(blk[0]);
        let gx = w.div_ceil(blk[1]);
        let s_vals: Vec<f32> = (0..(gy * gx))
            .map(|i| 0.01 + ((i * 17 + 3) % 23) as f32 * 0.005)
            .collect();
        let s_cpu = Tensor::from_vec(s_vals, (gy, gx), &Device::Cpu)?;
        let w_m = w_cpu.to_device(&metal_dev)?;
        let s_m = s_cpu.to_device(&metal_dev)?;

        for out_ty in [DType::F32, DType::F16, DType::BF16] {
            let want = ops::fp8_blockwise_dequantize(&w_cpu, &s_cpu, blk.to_vec(), out_ty)?;
            let got = ops::fp8_blockwise_dequantize(&w_m, &s_m, blk.to_vec(), out_ty)?;
            assert_eq!(got.dtype(), out_ty);
            assert_eq!(got.dims(), want.dims());
            let want_v = want.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let got_v = got
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let max_diff = want_v
                .iter()
                .zip(got_v.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                max_diff <= 1e-5,
                "metal dequant mismatch ({h}x{w}) blk={blk:?} dt={out_ty:?}: max_diff={max_diff}"
            );
        }
    }
    Ok(())
}

#[cfg(feature = "metal")]
#[test]
fn test_fp8_blockwise_quant_metal_vs_cpu_all_dtypes() -> Result<()> {
    let Ok(metal_dev) = Device::new_metal(0) else {
        return Ok(());
    };
    let cases: &[((usize, usize), [usize; 2])] = &[
        ((5, 5), [2, 2]),
        ((13, 19), [4, 6]),
        ((131, 259), [128, 128]),
        ((32, 64), [16, 16]),
    ];
    for &((h, w), blk) in cases {
        let data: Vec<f32> = (0..(h * w))
            .map(|i| {
                // Include an all-zero block when i < 16 on small shapes, plus varied magnitudes.
                if h == 32 && i < 16 {
                    0.0
                } else {
                    (((i * 37 + 13) % 97) as f32 - 48.0) * 0.09
                }
            })
            .collect();
        let x_f32 = Tensor::from_vec(data, (h, w), &Device::Cpu)?;

        for dt in [DType::F32, DType::F16, DType::BF16] {
            let x_cpu = x_f32.to_dtype(dt)?;
            let x_metal = x_cpu.to_device(&metal_dev)?;

            let (q_cpu, s_cpu) = ops::fp8_blockwise_quantize(&x_cpu, blk.to_vec())?;
            let (q_m, s_m) = ops::fp8_blockwise_quantize(&x_metal, blk.to_vec())?;

            assert_eq!(q_m.shape(), q_cpu.shape());
            assert_eq!(q_m.dtype(), DType::F8E4M3);
            assert_eq!(s_m.shape(), s_cpu.shape());
            assert_eq!(s_m.dtype(), DType::F32);

            // Scales must match closely
            let s_want = s_cpu.flatten_all()?.to_vec1::<f32>()?;
            let s_got = s_m
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            for (i, (a, b)) in s_got.iter().zip(s_want.iter()).enumerate() {
                assert!(
                    (a - b).abs() <= b.abs() * 1e-5 + 1e-12,
                    "scale[{i}] mismatch ({h}x{w}) blk={blk:?} dt={dt:?}: got={a} want={b}"
                );
            }

            // Dequantized values must match CPU reference within tight FP8 ULP tolerance
            let dq_cpu = ops::fp8_blockwise_dequantize(&q_cpu, &s_cpu, blk.to_vec(), DType::F32)?;
            let dq_m = ops::fp8_blockwise_dequantize(&q_m, &s_m, blk.to_vec(), DType::F32)?;
            let v_want = dq_cpu.flatten_all()?.to_vec1::<f32>()?;
            let v_got = dq_m
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let max_diff = v_want
                .iter()
                .zip(v_got.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                max_diff <= 1e-4,
                "quant->dequant parity failed ({h}x{w}) blk={blk:?} dt={dt:?}: max_diff={max_diff}"
            );
        }
    }
    Ok(())
}

#[cfg(feature = "metal")]
#[test]
fn test_fp8_blockwise_matmul_and_linear_metal_vs_cpu() -> Result<()> {
    use crate::quantize::Fp8Mode;
    use crate::{BlockwiseFP8Linear, QuantMethod, QuantMethodConfig};

    let Ok(metal_dev) = Device::new_metal(0) else {
        return Ok(());
    };

    // Includes non-block-aligned N (192, 131) and aligned N (256), plus M = 1, 4, 17.
    for &(n, k) in &[(256usize, 256usize), (192, 256), (131, 384)] {
        let (w_cpu, s_cpu) = fp8_weight(&[n, k], &Device::Cpu)?;
        let (w_m, s_m) = (w_cpu.to_device(&metal_dev)?, s_cpu.to_device(&metal_dev)?);

        for dt in [DType::F32, DType::F16, DType::BF16] {
            for &m in &[1usize, 4, 17] {
                let x_cpu = Tensor::randn(0f32, 1f32, (m, k), &Device::Cpu)?.to_dtype(dt)?;
                let x_m = x_cpu.to_device(&metal_dev)?;

                let want =
                    ops::w8a8_reference(&x_cpu, &w_cpu, &s_cpu, &[128, 128], Fp8Mode::Linear)?;
                let got =
                    ops::fp8_blockwise_matmul(&x_m, &w_m, &s_m, &[128, 128], Fp8Mode::Linear)?;
                assert_eq!(got.dtype(), dt);
                assert_eq!(got.dims2()?, (m, n));
                assert_within_ulp(
                    &format!("metal_w8a8 ({n}x{k}) m={m} dt={dt:?}"),
                    &got,
                    &want,
                )?;
            }
        }

        // Verify BlockwiseFP8Linear::forward_raw with 3D batched input and bias on Metal.
        let bias_cpu = Tensor::randn(0f32, 0.2f32, (n,), &Device::Cpu)?.to_dtype(DType::BF16)?;
        let lin_cpu = BlockwiseFP8Linear::new(QuantMethodConfig::BlockwiseFP8 {
            weight: w_cpu.clone(),
            weight_scale_inv: s_cpu.clone(),
            bias: Some(bias_cpu.clone()),
            dequant_dtype: DType::BF16,
            weight_block_size: vec![128, 128],
        })?;
        let lin_m = BlockwiseFP8Linear::new(QuantMethodConfig::BlockwiseFP8 {
            weight: w_m.clone(),
            weight_scale_inv: s_m.clone(),
            bias: Some(bias_cpu.to_device(&metal_dev)?),
            dequant_dtype: DType::BF16,
            weight_block_size: vec![128, 128],
        })?;
        let x3_cpu = Tensor::randn(0f32, 1f32, (2, 3, k), &Device::Cpu)?.to_dtype(DType::BF16)?;
        let want3 = lin_cpu.forward_raw(&x3_cpu)?;
        let got3 = lin_m.forward_raw(&x3_cpu.to_device(&metal_dev)?)?;
        assert_eq!(got3.dims(), &[2, 3, n]);
        assert_eq!(got3.dtype(), DType::BF16);
        assert_within_ulp(&format!("metal_linear3d ({n}x{k})"), &got3, &want3)?;
    }
    Ok(())
}

#[cfg(feature = "metal")]
#[test]
fn test_fp8_indexed_moe_metal_vs_cpu() -> Result<()> {
    use crate::{BlockwiseFP8Linear, QuantMethod, QuantMethodConfig};

    let Ok(metal_dev) = Device::new_metal(0) else {
        return Ok(());
    };
    let (e, n, k, topk) = (6usize, 192usize, 256usize, 3usize);
    let (w_cpu, s_cpu) = fp8_weight(&[e, n, k], &Device::Cpu)?;
    let (w_m, s_m) = (w_cpu.to_device(&metal_dev)?, s_cpu.to_device(&metal_dev)?);

    let lin_cpu = BlockwiseFP8Linear::new(QuantMethodConfig::BlockwiseFP8 {
        weight: w_cpu,
        weight_scale_inv: s_cpu,
        bias: None,
        dequant_dtype: DType::BF16,
        weight_block_size: vec![128, 128],
    })?;
    let lin_m = BlockwiseFP8Linear::new(QuantMethodConfig::BlockwiseFP8 {
        weight: w_m,
        weight_scale_inv: s_m,
        bias: None,
        dequant_dtype: DType::BF16,
        weight_block_size: vec![128, 128],
    })?;

    for dt in [DType::F32, DType::F16, DType::BF16] {
        for &m in &[1usize, 5] {
            let ids_vec: Vec<u32> = (0..m * topk).map(|i| ((i * 5 + 1) % e) as u32).collect();
            let ids_cpu = Tensor::from_vec(ids_vec, (m, topk), &Device::Cpu)?;
            let ids_m = ids_cpu.to_device(&metal_dev)?;
            for &rows in &[1usize, topk] {
                let x_cpu = Tensor::randn(0f32, 1f32, (m, rows, k), &Device::Cpu)?.to_dtype(dt)?;
                let want = lin_cpu.gather_forward_raw(&x_cpu, &ids_cpu)?;
                let got = lin_m.gather_forward_raw(&x_cpu.to_device(&metal_dev)?, &ids_m)?;
                assert_eq!(got.dims(), &[m, topk, n]);
                assert_eq!(got.dtype(), dt);
                assert_within_ulp(
                    &format!("metal_moe m={m} rows={rows} dt={dt:?}"),
                    &got,
                    &want,
                )?;
            }
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn test_fp8_blockwise_dequant_cuda() -> Result<()> {
    let truth = {
        let dev = &Device::Cpu;
        let weight = Tensor::ones((5, 5), DType::F8E4M3, dev)?;
        let inv_scales = Tensor::arange(0f32, 9f32, dev)?.reshape((3, 3))?;
        ops::fp8_blockwise_dequantize(&weight, &inv_scales, vec![2, 2], DType::F32)?
            .to_vec2::<f32>()?
    };
    let test = {
        let dev = &Device::new_cuda(0)?;
        let weight = Tensor::ones((5, 5), DType::F8E4M3, &Device::Cpu)?.to_device(dev)?;
        let inv_scales = Tensor::arange(0f32, 9f32, dev)?.reshape((3, 3))?;
        ops::fp8_blockwise_dequantize(&weight, &inv_scales, vec![2, 2], DType::F32)?
            .to_vec2::<f32>()?
    };
    assert_eq!(test, truth);
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn test_fp8_blockwise_dequant_cuda_bf16() -> Result<()> {
    let truth = {
        let dev = &Device::Cpu;
        let weight = Tensor::ones((5, 5), DType::F8E4M3, dev)?;
        let inv_scales = Tensor::arange(0f32, 9f32, dev)?.reshape((3, 3))?;
        ops::fp8_blockwise_dequantize(&weight, &inv_scales, vec![2, 2], DType::BF16)?
            .to_vec2::<bf16>()?
    };
    let test = {
        let dev = &Device::new_cuda(0)?;
        let weight = Tensor::ones((5, 5), DType::F8E4M3, &Device::Cpu)?.to_device(dev)?;
        let inv_scales = Tensor::arange(0f32, 9f32, dev)?.reshape((3, 3))?;
        ops::fp8_blockwise_dequantize(&weight, &inv_scales, vec![2, 2], DType::BF16)?
            .to_vec2::<bf16>()?
    };
    assert_eq!(test, truth);
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn test_fp8_blockwise_quant_dequant_roundtrip() -> Result<()> {
    let dev = &Device::new_cuda(0)?;
    let input = Tensor::randn(0f32, 2f32, (8, 8), dev)?;
    let weight_block_size = vec![4, 4];
    let (quantized, scales) = ops::fp8_blockwise_quantize(&input, weight_block_size.clone())?;
    assert_eq!(quantized.shape(), input.shape());
    assert_eq!(scales.dims2()?, (2, 2));
    let dequantized =
        ops::fp8_blockwise_dequantize(&quantized, &scales, weight_block_size, input.dtype())?;
    let input_vec = input.to_vec2::<f32>()?;
    let dequant_vec = dequantized.to_vec2::<f32>()?;
    let max_error = input_vec
        .iter()
        .flatten()
        .zip(dequant_vec.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(max_error < 0.16, "Max error {max_error} is too large");
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn w8a8_matmul_matches_reference() -> Result<()> {
    use crate::quantize::Fp8Mode;
    let Ok(dev) = Device::new_cuda(0) else {
        return Ok(());
    };
    for (n, k) in [
        (10240, 2560),
        (6144, 2560),
        (2560, 6144),
        (640, 2560),
        (2560, 640),
    ] {
        let (w, s) = fp8_weight(&[n, k], &Device::Cpu)?;
        let (wg, sg) = (w.to_device(&dev)?, s.to_device(&dev)?);
        for m in [1, 4, 5, 64, 300] {
            let x = Tensor::randn(0f32, 1f32, (m, k), &Device::Cpu)?.to_dtype(DType::BF16)?;
            let want = ops::w8a8_reference(&x, &w, &s, &[128, 128], Fp8Mode::Linear)?;
            let got = ops::fp8_blockwise_matmul(
                &x.to_device(&dev)?,
                &wg,
                &sg,
                &[128, 128],
                Fp8Mode::Linear,
            )?;
            assert_eq!(got.dtype(), DType::BF16);
            assert_within_ulp(&format!("({n},{k}) m={m}"), &got, &want)?;
        }
        let x = Tensor::randn(0f32, 1f32, (3, k), &Device::Cpu)?;
        let got =
            ops::fp8_blockwise_matmul(&x.to_device(&dev)?, &wg, &sg, &[128, 128], Fp8Mode::Linear)?;
        assert_eq!(got.dtype(), DType::F32);
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn w8a8_indexed_moe_matches_reference() -> Result<()> {
    use crate::quantize::{fp8, Fp8Mode};
    let Ok(dev) = Device::new_cuda(0) else {
        return Ok(());
    };
    let (e, n, k, topk) = (8, 256, 640, 3);
    let (w, s) = fp8_weight(&[e, n, k], &Device::Cpu)?;
    let (wg, sg) = (w.to_device(&dev)?, s.to_device(&dev)?);
    for m in [1usize, 17] {
        let ids: Vec<u32> = (0..m * topk).map(|i| ((i * 5 + 3) % e) as u32).collect();
        let ids = Tensor::from_vec(ids, (m, topk), &Device::Cpu)?;
        for rows in [1, topk] {
            let x = Tensor::randn(0f32, 1f32, (m, rows, k), &Device::Cpu)?.to_dtype(DType::BF16)?;
            let got = ops::fp8_indexed_moe_gemm(
                &x.to_device(&dev)?,
                &wg,
                &sg,
                &ids.to_device(&dev)?,
                &[128, 128],
            )?;
            let (qa, sa) = fp8(&x.reshape((m * rows, k))?, Fp8Mode::Gather)?;
            let a = qa
                .to_dtype(DType::F32)?
                .reshape((m * rows, k / 128, 128))?
                .broadcast_mul(&sa.unsqueeze(2)?)?
                .reshape((m, rows, k))?;
            let idv = ids.to_vec2::<u32>()?;
            let mut want = Vec::new();
            for t in 0..m {
                for j in 0..topk {
                    let ex = idv[t][j] as usize;
                    let wd = ops::fp8_blockwise_dequantize(
                        &w.get(ex)?,
                        &s.get(ex)?,
                        vec![128, 128],
                        DType::F32,
                    )?;
                    let r = if rows > 1 { j } else { 0 };
                    want.push(
                        a.get(t)?
                            .get(r)?
                            .unsqueeze(0)?
                            .matmul(&wd.t()?)?
                            .squeeze(0)?,
                    );
                }
            }
            let want = Tensor::stack(&want, 0)?
                .reshape((m, topk, n))?
                .to_dtype(DType::BF16)?;
            assert_within_ulp(&format!("moe m={m} rows={rows}"), &got, &want)?;
        }
    }
    Ok(())
}

#[cfg(has_blockwise_fp8_cutlass_kernels)]
#[test]
fn w8a8_matmul_cutlass_parity_with_simt() -> Result<()> {
    use crate::blockwise_fp8::cutlass;
    use crate::quantize::{fp8, Fp8Mode};

    let Ok(dev) = Device::new_cuda(0) else {
        return Ok(());
    };
    let Device::Cuda(cuda) = &dev else {
        unreachable!()
    };
    if !cutlass::device_supported(cuda) {
        return Ok(());
    }

    let shapes = [
        (16384usize, 2560usize),
        (10240, 2560),
        (6144, 2560),
        (2560, 6144),
        (1280, 2560),
        (2560, 640),
    ];
    let rows_list = [1usize, 4, 8, 16, 64, 512, 4096];

    for &(n, k) in &shapes {
        let (wg, sg) = fp8_weight(&[n, k], &dev)?;
        let x_max = Tensor::randn(0f32, 1f32, (4096, k), &Device::Cpu)?
            .to_dtype(DType::BF16)?
            .to_device(&dev)?;
        let (qa_all, sa_all) = fp8(&x_max, Fp8Mode::Linear)?;

        for &m in &rows_list {
            let qa = qa_all.narrow(0, 0, m)?;
            let sa = sa_all.narrow(0, 0, m)?;
            let got = ops::w8a8_matmul(&qa, &sa, &wg, &sg, &[128, 128], DType::BF16)?;
            let want = ops::w8a8_matmul_simt(&qa, &sa, &wg, &sg, &[128, 128], DType::BF16)?;
            assert_eq!(got.dims2()?, (m, n));
            assert_eq!(got.dtype(), DType::BF16);
            assert_within_ulp(&format!("cutlass_vs_simt ({n},{k}) M={m}"), &got, &want)?;
        }
    }
    Ok(())
}

#[cfg(has_blockwise_fp8_cutlass_kernels)]
#[test]
fn w8a8_matmul_capturable_in_cuda_graph() -> Result<()> {
    use crate::blockwise_fp8::cutlass;
    use crate::quantize::{fp8, Fp8Mode};
    use hanzo_ml::cuda::cudarc::driver::sys;

    let Ok(dev) = Device::new_cuda(0) else {
        return Ok(());
    };
    let Device::Cuda(cuda) = dev.clone() else {
        unreachable!()
    };
    if !cutlass::device_supported(&cuda) {
        return Ok(());
    }

    unsafe { cuda.disable_event_tracking() };
    let stream = cuda.cuda_stream();

    let cases = [
        (1usize, 2560usize, 640usize),
        (8, 2560, 6144),
        (128, 6144, 2560),
        (512, 1280, 2560),
    ];
    let mut inputs = Vec::new();
    for &(m, n, k) in &cases {
        let (wg, sg) = fp8_weight(&[n, k], &dev)?;
        let x = Tensor::randn(0f32, 1f32, (m, k), &Device::Cpu)?
            .to_dtype(DType::BF16)?
            .to_device(&dev)?;
        let (qa, sa) = fp8(&x, Fp8Mode::Linear)?;
        inputs.push((qa, sa, wg, sg));
    }

    for (qa, sa, wg, sg) in &inputs {
        ops::w8a8_matmul(qa, sa, wg, sg, &[128, 128], DType::BF16)?;
    }
    stream.synchronize().map_err(hanzo_ml::Error::wrap)?;

    stream
        .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
        .map_err(hanzo_ml::Error::wrap)?;
    let captured: Result<Vec<Tensor>> = inputs
        .iter()
        .map(|(qa, sa, wg, sg)| ops::w8a8_matmul(qa, sa, wg, sg, &[128, 128], DType::BF16))
        .collect();
    let graph = stream
        .end_capture(
            sys::CUgraphInstantiate_flags_enum::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        )
        .map_err(hanzo_ml::Error::wrap)?
        .expect("capture produced a graph");
    let outputs = captured?;

    let (mut kernels, mut memsets) = (0usize, 0usize);
    unsafe {
        let mut count = 0usize;
        sys::cuGraphGetNodes(graph.cu_graph(), std::ptr::null_mut(), &mut count)
            .result()
            .map_err(hanzo_ml::Error::wrap)?;
        let mut nodes = vec![std::ptr::null_mut(); count];
        sys::cuGraphGetNodes(graph.cu_graph(), nodes.as_mut_ptr(), &mut count)
            .result()
            .map_err(hanzo_ml::Error::wrap)?;
        for node in nodes {
            let mut kind = sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_EMPTY;
            sys::cuGraphNodeGetType(node, &mut kind)
                .result()
                .map_err(hanzo_ml::Error::wrap)?;
            match kind {
                sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_KERNEL => kernels += 1,
                sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_MEMSET => memsets += 1,
                _ => {}
            }
        }
    }
    assert_eq!(kernels, 4, "one kernel per w8a8_matmul call");
    assert_eq!(memsets, 0, "zero memsets inside w8a8_matmul graph");

    graph.launch().map_err(hanzo_ml::Error::wrap)?;
    stream.synchronize().map_err(hanzo_ml::Error::wrap)?;

    for (i, ((qa, sa, wg, sg), out)) in inputs.iter().zip(&outputs).enumerate() {
        let eager = ops::w8a8_matmul(qa, sa, wg, sg, &[128, 128], DType::BF16)?;
        let got_bits: Vec<u16> = out
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<bf16>()?
            .into_iter()
            .map(bf16::to_bits)
            .collect();
        let want_bits: Vec<u16> = eager
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<bf16>()?
            .into_iter()
            .map(bf16::to_bits)
            .collect();
        assert_eq!(
            got_bits, want_bits,
            "case {i}: graph replay differs from eager"
        );
    }
    Ok(())
}
