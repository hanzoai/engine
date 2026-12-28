use std::collections::HashMap;
use std::sync::{atomic::AtomicUsize, Arc};

use hanzo_ml::{DType, Device, Result, Tensor};

use super::*;
use crate::{AfqModuleSpec, FP8Linear, ShardedSafeTensors};

fn dense_sylvester_fwht(
    x: &[f32],
    rows: usize,
    width: usize,
    block: usize,
    signs: &[f32],
    inverse: bool,
) -> Vec<f32> {
    let scale = 1.0f32 / (block as f32).sqrt();
    let mut out = vec![0.0f32; rows * width];
    for r in 0..rows {
        let src = &x[r * width..(r + 1) * width];
        let dst = &mut out[r * width..(r + 1) * width];
        for b0 in (0..width).step_by(block) {
            for i in 0..block {
                let mut sum = 0.0f32;
                for j in 0..block {
                    let v = if inverse {
                        src[b0 + j]
                    } else {
                        src[b0 + j] * signs[b0 + j]
                    };
                    let h = if ((i & j).count_ones() & 1) == 0 {
                        scale
                    } else {
                        -scale
                    };
                    sum += v * h;
                }
                dst[b0 + i] = if inverse { sum * signs[b0 + i] } else { sum };
            }
        }
    }
    out
}

#[test]
fn fwht_typed_forward_and_inverse_match_sylvester_reference() -> Result<()> {
    for &block in &[64usize, 1024, 4096] {
        let width = if block == 64 { 128 } else { block };
        let rows = 3usize;
        let x_host: Vec<f32> = (0..(rows * width))
            .map(|i| ((i as f32) * 0.0137 - 1.7).sin())
            .collect();
        let signs_host: Vec<f32> = (0..width)
            .map(|i| if (i * 7 + 3) % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let want_fwd = if block <= 1024 {
            Some(dense_sylvester_fwht(
                &x_host,
                rows,
                width,
                block,
                &signs_host,
                false,
            ))
        } else {
            None
        };

        #[allow(unused_mut)]
        let mut devices = vec![Device::Cpu];
        #[cfg(feature = "cuda")]
        if let Ok(cuda_dev) = Device::new_cuda(0) {
            devices.push(cuda_dev);
        }

        let mut cpu_fwd_out: Option<Vec<f32>> = None;
        let mut cpu_inv_out: Option<Vec<f32>> = None;

        for dev in &devices {
            let x = Tensor::from_vec(x_host.clone(), (rows, width), dev)?;
            let signs = Tensor::from_vec(signs_host.clone(), (width,), dev)?;
            let fwd = fwht_typed(&x, block, &signs, false, DType::F32)?;
            let roundtrip = fwht_typed(&fwd, block, &signs, true, DType::F32)?;
            let fwd_v = fwd.flatten_all()?.to_vec1::<f32>()?;
            let rt_v = roundtrip.flatten_all()?.to_vec1::<f32>()?;

            if let Some(ref want) = want_fwd {
                let max_err = fwd_v
                    .iter()
                    .zip(want.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(max_err < 1e-4, "fwht block={block} max_err={max_err}");
            }
            let rt_err = rt_v
                .iter()
                .zip(x_host.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                rt_err < 1e-4,
                "fwht roundtrip block={block} rt_err={rt_err}"
            );

            if dev.is_cpu() {
                cpu_fwd_out = Some(fwd_v);
                cpu_inv_out = Some(
                    fwht_typed(&x, block, &signs, true, DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?,
                );
            } else {
                let cf = cpu_fwd_out.as_ref().unwrap();
                let ci = cpu_inv_out.as_ref().unwrap();
                let cuda_inv = fwht_typed(&x, block, &signs, true, DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let fwd_diff = fwd_v
                    .iter()
                    .zip(cf.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let inv_diff = cuda_inv
                    .iter()
                    .zip(ci.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(fwd_diff < 1e-4 && inv_diff < 1e-4);

                for dt in [DType::F16, DType::BF16] {
                    let x_h = x.to_dtype(dt)?;
                    let y_h = fwht_typed(&x_h, block, &signs, false, dt)?;
                    assert_eq!(y_h.dtype(), dt);
                    let z_h = fwht_typed(&y_h, block, &signs, true, dt)?;
                    let err = (&z_h.to_dtype(DType::F32)? - &x_h.to_dtype(DType::F32)?)?
                        .abs()?
                        .flatten_all()?
                        .max(0)?
                        .to_scalar::<f32>()?;
                    assert!(
                        err < 3e-2,
                        "half roundtrip block={block} dt={dt:?} err={err}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn afq_signs_fail_closed_when_hadamard_block_zero_and_succeed_with_spec() -> Result<()> {
    #[allow(unused_mut)]
    let mut devices = vec![Device::Cpu];
    #[cfg(feature = "cuda")]
    if let Ok(cuda_dev) = Device::new_cuda(0) {
        devices.push(cuda_dev);
    }

    for dev in devices {
        for &block in &[1024usize, 4096] {
            let in_dim = block;
            let out_dim = 8usize;
            let gs = 128usize;
            let packed_k = in_dim * 2 / 32;
            let groups = in_dim / gs;

            let w_vals: Vec<u32> = (0..(out_dim * packed_k))
                .map(|i| 0x5555_5555u32 ^ ((i as u32).wrapping_mul(0x0101_0101) & 0xaaaa_aaaau32))
                .collect();
            let s_vals: Vec<f32> = (0..(out_dim * groups))
                .map(|i| 0.05 + ((i % 7) as f32) * 0.01)
                .collect();
            let b_vals: Vec<f32> = s_vals.iter().map(|s| -s).collect();
            let sign_vals: Vec<f32> = (0..in_dim)
                .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
                .collect();

            let mut map = HashMap::new();
            map.insert(
                "language_model.lm_head.weight".to_string(),
                Tensor::from_vec(w_vals, (out_dim, packed_k), &dev)?,
            );
            map.insert(
                "language_model.lm_head.scales".to_string(),
                Tensor::from_vec(s_vals, (out_dim, groups), &dev)?.to_dtype(DType::F16)?,
            );
            map.insert(
                "language_model.lm_head.biases".to_string(),
                Tensor::from_vec(b_vals, (out_dim, groups), &dev)?.to_dtype(DType::F16)?,
            );
            map.insert(
                "language_model.lm_head.signs".to_string(),
                Tensor::from_vec(sign_vals, (in_dim,), &dev)?,
            );

            let vb = ShardedSafeTensors::wrap_with_dummy_regexes(
                Box::new(map),
                DType::F16,
                dev.clone(),
                None,
            );

            let missing_block_cfg: QuantizedConfig =
                serde_json::from_str(r#"{"bits": 2, "group_size": 128, "mode": "affine"}"#)
                    .unwrap();
            assert!(
                AfqLayer::afq_linear_b(
                    in_dim,
                    out_dim,
                    &missing_block_cfg,
                    false,
                    vb.pp("language_model.lm_head")
                )
                .is_err(),
                "must fail closed when signs exist and hadamard_block is 0"
            );
            assert!(AfqLayer::afq_embed(
                out_dim,
                in_dim,
                &missing_block_cfg,
                vb.pp("language_model.lm_head")
            )
            .is_err());
            assert!(AfqLayer::afq_linear_typed(
                in_dim,
                out_dim,
                2,
                128,
                false,
                vb.pp("language_model.lm_head")
            )
            .is_err());

            let mut cfg = missing_block_cfg;
            cfg.with_afq_module_specs(&[AfqModuleSpec {
                path: "lm_head".to_string(),
                block,
                embedding: false,
                dtype: Some("float16".to_string()),
            }]);
            let lin = AfqLayer::afq_linear_b(
                in_dim,
                out_dim,
                &cfg,
                false,
                vb.pp("language_model.lm_head"),
            )?;
            let emb = AfqLayer::afq_embed(out_dim, in_dim, &cfg, vb.pp("language_model.lm_head"))?;
            assert_eq!(emb.hadamard_block(), block);

            let w_deq_raw = lin.dequantize_w()?;
            let w_deq = w_deq_raw.to_dtype(DType::F32)?;
            let ids = Tensor::from_vec(vec![0u32, 3, 7], (3,), &dev)?;
            let emb_f16 = emb.embed(&ids, w_deq_raw.dtype())?.to_dtype(DType::F32)?;
            let ref_rows = w_deq.index_select(&ids, 0)?;
            let emb_f16_err = (&emb_f16 - &ref_rows)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            assert!(
                emb_f16_err < 1e-6,
                "embed f16 mismatch block={block} err={emb_f16_err}"
            );
            let emb_rows = emb.embed(&ids, DType::F32)?;
            let emb_err = (&emb_rows - &ref_rows)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            assert!(
                emb_err < 2.5e-3,
                "embed f32 mismatch block={block} err={emb_err}"
            );

            for &m in &[4usize, 40] {
                let x_vals: Vec<f32> = (0..(m * in_dim))
                    .map(|i| ((i as f32) * 0.019 - 0.4).cos() * 0.5)
                    .collect();
                let x = Tensor::from_vec(x_vals, (m, in_dim), &dev)?.to_dtype(DType::F16)?;
                let y = lin.forward_raw(&x)?.to_dtype(DType::F32)?;
                let y_ref = x.to_dtype(DType::F32)?.matmul(&w_deq.t()?)?;
                let mm_err = (&y - &y_ref)?
                    .abs()?
                    .flatten_all()?
                    .max(0)?
                    .to_scalar::<f32>()?;
                assert!(
                    mm_err < 5e-2,
                    "afq forward mismatch m={m} block={block} dev={dev:?} err={mm_err}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn afq_and_fp8_apply_isq_re_quantize_without_panicking() -> Result<()> {
    let dev = Device::Cpu;
    let w = Tensor::randn(0f32, 0.5f32, (64, 64), &dev)?;
    let b = Tensor::randn(0f32, 0.1f32, (64,), &dev)?;
    let x = Tensor::randn(0f32, 1.0f32, (2, 64), &dev)?;

    let afq = Arc::new(AfqLayer::new(QuantMethodConfig::Afq {
        weight: w.clone(),
        bias: Some(b.clone()),
        bits: AfqBits::Eight,
        group_size: AfqGroupSize::Low,
    })?);
    let n_quantized = AtomicUsize::new(0);
    let guard = QuantizeOntoGuard::new();

    for target in [
        None,
        Some(IsqType::AFQ4),
        Some(IsqType::F8E4M3),
        Some(IsqType::Q8_0),
    ] {
        let converted =
            afq.clone()
                .apply_isq(target, dev.clone(), &n_quantized, None, guard.clone())?;
        let out = converted.forward(&x)?;
        assert_eq!(out.dims(), &[2, 64]);
    }

    let fp8 = Arc::new(FP8Linear::new(QuantMethodConfig::FP8 {
        lin: Linear::new(w, Some(b)),
        dtype: DType::F8E4M3,
    })?);
    for target in [None, Some(IsqType::AFQ4), Some(IsqType::Q8_0)] {
        let converted =
            fp8.clone()
                .apply_isq(target, dev.clone(), &n_quantized, None, guard.clone())?;
        let out = converted.forward(&x)?;
        assert_eq!(out.dims(), &[2, 64]);
    }
    Ok(())
}
