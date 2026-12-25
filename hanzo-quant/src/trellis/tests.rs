//! Comprehensive unit tests for Hadamard-rotated trellis quantization (`oQh v2`):
//! - Codebook invariants & 16x16 tile pack/unpack roundtrips
//! - Roundtrip quantize/dequantize MSE & cosine similarity across B3, B3_5, B4, B6
//! - Proof that Hadamard rotation strictly reduces MSE on outlier-heavy weights
//! - `TrellisLayer::forward` parity vs BF16/F32 reference for decode (M=1) and prefill (M=8)
//! - `omlx_oqh` v2 mixed-precision `config.json` deserialization & loader dispatch
//! - Live Apple Silicon Metal GPU parity (`Device::new_metal(0)` vs CPU `max_abs_diff < 1e-3`)

use std::collections::HashMap;

use hanzo_ml::{DType, Device, Result, Tensor};

use crate::{
    trellis::{
        codebook::{
            codebook_for_bits, dequantize_row16, gaussian_codebook_256, pack_tile_16x16,
            unpack_tile_16x16, viterbi_quantize_row16, CODEBOOK_SIZE, TILE_DIM,
        },
        ops::{trellis_dequantize, trellis_quantize},
        OqhResolvedModule, TrellisBits, TrellisConfig, TrellisLayer,
    },
    QuantMethod, QuantizedConfig, ShardedSafeTensors,
};

/// Deterministic Box-Muller standard normal generator for reproducible tests.
fn deterministic_gaussian(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed ^ 0x517c_c1b7_2722_0a95;
    let mut next_u = || -> f64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        // Map to (0, 1) open interval.
        (((state >> 11) as f64) + 0.5) / ((1u64 << 53) as f64)
    };
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let u1 = next_u().max(1e-12);
        let u2 = next_u();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        out.push((r * theta.cos()) as f32);
        if out.len() < len {
            out.push((r * theta.sin()) as f32);
        }
    }
    out
}

fn mse_and_cosine(a: &[f32], b: &[f32]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let mut sse = 0.0f64;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xd = x as f64;
        let yd = y as f64;
        let d = xd - yd;
        sse += d * d;
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    let mse = sse / (a.len().max(1) as f64);
    let cos = dot / ((na.sqrt() * nb.sqrt()).max(1e-15));
    (mse, cos)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn test_codebook_symmetry_and_tile_pack_roundtrip() {
    let cb256 = gaussian_codebook_256();
    assert_eq!(cb256.len(), CODEBOOK_SIZE);
    for i in 1..CODEBOOK_SIZE {
        assert!(
            cb256[i] > cb256[i - 1],
            "codebook must be strictly ascending at {i}"
        );
    }
    for i in 0..CODEBOOK_SIZE / 2 {
        assert!(
            (cb256[i] + cb256[CODEBOOK_SIZE - 1 - i]).abs() < 1e-5,
            "codebook must be odd-symmetric at {i}"
        );
    }

    // Verify 16x16 tile pack/unpack and Viterbi -> dequant exact bit-identity for all rates.
    let vals_vec = deterministic_gaussian(TILE_DIM, 42);
    let mut row_vals = [0.0f32; TILE_DIM];
    row_vals.copy_from_slice(&vals_vec);

    for bits in [
        TrellisBits::B3,
        TrellisBits::B3_5,
        TrellisBits::B4,
        TrellisBits::B6,
    ] {
        let cb = codebook_for_bits(bits);
        let mut packed_row = vec![0u8; bits.row_bytes()];
        let recon = viterbi_quantize_row16(&row_vals, bits, cb, &mut packed_row);
        let decoded = dequantize_row16(bits, &packed_row, cb, 1.0);
        for c in 0..TILE_DIM {
            assert_eq!(
                recon[c].to_bits(),
                decoded[c].to_bits(),
                "Viterbi recon vs dequant mismatch for {bits:?} col {c}"
            );
        }

        // 16x16 tile pack/unpack roundtrip.
        let mut syms = [[0u8; TILE_DIM]; TILE_DIM];
        let mask: u8 = match bits {
            TrellisBits::B3 => 0x7,
            TrellisBits::B3_5 => 0x7F,
            TrellisBits::B4 => 0xF,
            TrellisBits::B6 => 0x3F,
        };
        let active_cols = if bits == TrellisBits::B3_5 { 8 } else { 16 };
        for r in 0..TILE_DIM {
            for c in 0..active_cols {
                syms[r][c] = ((r * 13 + c * 7 + 5) as u8) & mask;
            }
        }
        let mut tile_buf = vec![0u8; bits.tile_bytes()];
        pack_tile_16x16(bits, &syms, &mut tile_buf);
        let unpacked = unpack_tile_16x16(bits, &tile_buf);
        for r in 0..TILE_DIM {
            for c in 0..active_cols {
                assert_eq!(
                    syms[r][c], unpacked[r][c],
                    "tile pack/unpack mismatch for {bits:?} at ({r},{c})"
                );
            }
        }
    }
}

#[test]
fn test_roundtrip_mse_and_cosine_similarity_all_rates() -> Result<()> {
    let (n, k) = (64, 128);
    let w_data = deterministic_gaussian(n * k, 1337);
    let w = Tensor::from_slice(&w_data, (n, k), &Device::Cpu)?;

    let mut prev_mse = f64::INFINITY;
    for (bits, min_cos) in [
        (TrellisBits::B3, 0.985),
        (TrellisBits::B3_5, 0.990),
        (TrellisBits::B4, 0.995),
        (TrellisBits::B6, 0.999),
    ] {
        let cfg = TrellisConfig::new(bits).with_hadamard(64, 7);
        let qt = trellis_quantize(&w, &cfg)?;
        let w_hat = trellis_dequantize(&qt, DType::F32)?;
        let w_hat_vec = w_hat.flatten_all()?.to_vec1::<f32>()?;
        let (mse, cos) = mse_and_cosine(&w_data, &w_hat_vec);
        let snr_db = -10.0 * mse.log10();
        eprintln!(
            "[trellis roundtrip] bits={:?} bpw={:.3} MSE={:.6} SNR={:.2}dB cos={:.6}",
            bits,
            qt.effective_bpw(),
            mse,
            snr_db,
            cos
        );
        assert!(
            cos > min_cos,
            "bits={bits:?} expected cos > {min_cos}, got {cos:.6} (MSE={mse:.6})"
        );
        assert!(
            mse < prev_mse,
            "expected strictly decreasing MSE with higher bit-rate: {bits:?} mse={mse:.6} >= prev={prev_mse:.6}"
        );
        prev_mse = mse;
    }
    Ok(())
}

#[test]
fn test_hadamard_rotation_reduces_outlier_mse() -> Result<()> {
    let (n, k) = (64, 128);
    let mut w_data = deterministic_gaussian(n * k, 2026);
    // Inject strong structured channel outliers (2% of columns with 16x spikes, modeling LLM weights).
    for r in 0..n {
        let sign = if r % 2 == 0 { 1.0 } else { -1.0 };
        w_data[r * k + 3] = sign * 16.0;
        w_data[r * k + 71] = -sign * 14.5;
    }
    let w = Tensor::from_slice(&w_data, (n, k), &Device::Cpu)?;

    for bits in [TrellisBits::B3, TrellisBits::B3_5, TrellisBits::B4] {
        let unrot_cfg = TrellisConfig::new(bits).with_hadamard(0, 0);
        let rot_cfg = TrellisConfig::new(bits).with_hadamard(64, 99);

        let qt_unrot = trellis_quantize(&w, &unrot_cfg)?;
        let qt_rot = trellis_quantize(&w, &rot_cfg)?;

        let w_unrot = trellis_dequantize(&qt_unrot, DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let w_rot = trellis_dequantize(&qt_rot, DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let (mse_unrot, cos_unrot) = mse_and_cosine(&w_data, &w_unrot);
        let (mse_rot, cos_rot) = mse_and_cosine(&w_data, &w_rot);
        let ratio = mse_unrot / mse_rot.max(1e-12);
        eprintln!(
            "[outlier Hadamard gain] bits={:?} unrotated_MSE={:.5} (cos={:.5}) -> rotated_MSE={:.5} (cos={:.5}) ({:.2}x lower MSE)",
            bits, mse_unrot, cos_unrot, mse_rot, cos_rot, ratio
        );
        assert!(
            mse_rot < mse_unrot * 0.35,
            "Hadamard rotation must dramatically reduce outlier MSE for {bits:?}: rot={mse_rot:.5} vs unrot={mse_unrot:.5}"
        );
        assert!(
            cos_rot > cos_unrot && cos_rot > 0.985,
            "Hadamard rotation must improve outlier cosine similarity for {bits:?}: rot={cos_rot:.5} vs unrot={cos_unrot:.5}"
        );
    }
    Ok(())
}

#[test]
fn test_trellis_layer_forward_parity_decode_and_prefill() -> Result<()> {
    let (n, k) = (50, 128); // Non-multiple-of-16 N to test tail tile bounds!
    let w_data = deterministic_gaussian(n * k, 31415);
    let b_data = deterministic_gaussian(n, 27182);
    let w_f32 = Tensor::from_slice(&w_data, (n, k), &Device::Cpu)?;
    let b_f32 = Tensor::from_slice(&b_data, (n,), &Device::Cpu)?;

    for (bits, min_cos) in [
        (TrellisBits::B3, 0.980),
        (TrellisBits::B3_5, 0.990),
        (TrellisBits::B4, 0.994),
        (TrellisBits::B6, 0.999),
    ] {
        let cfg = TrellisConfig::new(bits).with_hadamard(64, 1234);
        let layer_f32 = TrellisLayer::from_weight(&w_f32, Some(b_f32.clone()), cfg.clone())?;
        let w_deq = layer_f32.dequantize_w()?;

        for m in [1usize, 8usize] {
            let x_data = deterministic_gaussian(m * k, 500 + m as u64);
            let x_f32 = Tensor::from_slice(&x_data, (m, k), &Device::Cpu)?;

            let y_trellis = layer_f32.forward(&x_f32)?;
            let y_deq_ref = x_f32.matmul(&w_deq.t()?)?.broadcast_add(&b_f32)?;
            let y_orig_ref = x_f32.matmul(&w_f32.t()?)?.broadcast_add(&b_f32)?;

            let yt = y_trellis.flatten_all()?.to_vec1::<f32>()?;
            let yd = y_deq_ref.flatten_all()?.to_vec1::<f32>()?;
            let yo = y_orig_ref.flatten_all()?.to_vec1::<f32>()?;

            let alg_diff = max_abs_diff(&yt, &yd);
            assert!(
                alg_diff < 1e-4,
                "F32 algebraic parity failed for {bits:?} M={m}: max_abs_diff={alg_diff}"
            );
            let (_, cos_orig) = mse_and_cosine(&yo, &yt);
            assert!(
                cos_orig > min_cos,
                "F32 fidelity vs original ref failed for {bits:?} M={m}: cos={cos_orig:.6} <= {min_cos}"
            );

            // BF16 autocast forward parity.
            let x_bf16 = x_f32.to_dtype(DType::BF16)?;
            let y_bf16 = layer_f32.forward_autocast(&x_bf16)?;
            assert_eq!(y_bf16.dtype(), DType::BF16);
            let y_bf16_f32 = y_bf16
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let (_, cos_bf16) = mse_and_cosine(&yo, &y_bf16_f32);
            assert!(
                cos_bf16 > min_cos - 0.002,
                "BF16 fidelity failed for {bits:?} M={m}: cos={cos_bf16:.6}"
            );
        }

        // Verify 3D input shape preservation [B=2, S=3, K] -> [2, 3, N].
        let x_3d = Tensor::from_slice(
            &deterministic_gaussian(2 * 3 * k, 888),
            (2, 3, k),
            &Device::Cpu,
        )?;
        let y_3d = layer_f32.forward(&x_3d)?;
        assert_eq!(y_3d.dims(), &[2, 3, n]);
    }
    Ok(())
}

#[test]
fn test_omlx_oqh_v2_config_deserialization() -> Result<()> {
    // Realistic omlx_oqh v2 mixed-precision plan (modeled on Zen7-35B-A3B-Unbound-oQ3h-mtp):
    // 3-bit, 3.5-bit, 4-bit, 6-bit trellis + 4/6/8-bit affine fallbacks + unquantized exclusions.
    let json = r#"{
        "quant_method": "omlx_oqh",
        "omlx_oqh_version": 2,
        "bits": 3.5,
        "group_size": 64,
        "hadamard_block": 64,
        "hadamard_seed": 42,
        "row_scale": true,
        "language_model.model.layers.0.mlp.switch_mlp.down_proj": {
            "bits": 3,
            "mode": "trellis",
            "hadamard_block": 128
        },
        "language_model.model.layers.0.mlp.switch_mlp.gate_proj": {
            "bits": 3.5,
            "mode": "trellis"
        },
        "language_model.model.layers.0.mlp.shared_expert.up_proj": {
            "bits": 4,
            "mode": "trellis",
            "row_scale": true
        },
        "language_model.model.layers.0.self_attn.q_proj": {
            "bits": 6,
            "mode": "trellis",
            "hadamard_block": 64
        },
        "language_model.model.embed_tokens": {
            "bits": 4,
            "group_size": 64,
            "mode": "affine"
        },
        "language_model.lm_head": {
            "bits": 6,
            "group_size": 64,
            "mode": "affine"
        },
        "language_model.model.layers.0.mlp.gate": {
            "bits": 8,
            "group_size": 64,
            "mode": "affine"
        },
        "language_model.model.layers.0.attn_hyper_connection.input_mix_weight_down": false
    }"#;

    let cfg: QuantizedConfig = serde_json::from_str(json).expect("omlx_oqh v2 config must parse");
    assert_eq!(cfg.name(), "omlx_oqh");
    assert_eq!(cfg.pack_factor(DType::BF16), 4);

    // 3-bit trellis with custom block=128
    assert_eq!(
        cfg.oqh_at("language_model.model.layers.0.mlp.switch_mlp.down_proj"),
        Some(OqhResolvedModule::Trellis(TrellisConfig {
            bits: TrellisBits::B3,
            hadamard_block: 128,
            hadamard_seed: 42,
            row_scale: true,
            omlx_oqh_version: 2,
        }))
    );

    // 3.5-bit trellis inheriting default block=64
    assert_eq!(
        cfg.oqh_at("language_model.model.layers.0.mlp.switch_mlp.gate_proj"),
        Some(OqhResolvedModule::Trellis(TrellisConfig {
            bits: TrellisBits::B3_5,
            hadamard_block: 64,
            hadamard_seed: 42,
            row_scale: true,
            omlx_oqh_version: 2,
        }))
    );

    // 4-bit trellis
    assert_eq!(
        cfg.oqh_at("language_model.model.layers.0.mlp.shared_expert.up_proj"),
        Some(OqhResolvedModule::Trellis(TrellisConfig {
            bits: TrellisBits::B4,
            hadamard_block: 64,
            hadamard_seed: 42,
            row_scale: true,
            omlx_oqh_version: 2,
        }))
    );

    // 6-bit trellis
    assert_eq!(
        cfg.oqh_at("language_model.model.layers.0.self_attn.q_proj"),
        Some(OqhResolvedModule::Trellis(TrellisConfig {
            bits: TrellisBits::B6,
            hadamard_block: 64,
            hadamard_seed: 42,
            row_scale: true,
            omlx_oqh_version: 2,
        }))
    );

    // Affine 4/6/8-bit fallbacks
    assert_eq!(
        cfg.oqh_at("language_model.model.embed_tokens"),
        Some(OqhResolvedModule::Affine {
            bits: 4,
            group_size: 64,
            hadamard_block: 0,
        })
    );
    assert_eq!(
        cfg.oqh_at("language_model.lm_head"),
        Some(OqhResolvedModule::Affine {
            bits: 6,
            group_size: 64,
            hadamard_block: 0,
        })
    );
    assert_eq!(
        cfg.oqh_at("language_model.model.layers.0.mlp.gate"),
        Some(OqhResolvedModule::Affine {
            bits: 8,
            group_size: 64,
            hadamard_block: 0,
        })
    );

    // Unquantized exclusion
    assert_eq!(
        cfg.oqh_at("language_model.model.layers.0.attn_hyper_connection.input_mix_weight_down"),
        None
    );

    // Unlisted module inherits top-level 3.5-bit trellis default
    assert_eq!(
        cfg.oqh_at("language_model.model.layers.9.mlp.switch_mlp.up_proj"),
        Some(OqhResolvedModule::Trellis(TrellisConfig {
            bits: TrellisBits::B3_5,
            hadamard_block: 64,
            hadamard_seed: 42,
            row_scale: true,
            omlx_oqh_version: 2,
        }))
    );

    // End-to-end linear_no_bias load from pre-packed trellis tensors via ShardedVarBuilder.
    let (n, k) = (32, 64);
    let w = Tensor::from_slice(&deterministic_gaussian(n * k, 77), (n, k), &Device::Cpu)?;
    let tcfg = TrellisConfig::new(TrellisBits::B3_5).with_hadamard(64, 42);
    let qt = trellis_quantize(&w, &tcfg)?;

    let mut tensors: HashMap<String, Tensor> = HashMap::new();
    let pfx = "language_model.model.layers.0.mlp.switch_mlp.gate_proj";
    tensors.insert(format!("{pfx}.trellis_tiles"), qt.tiles.clone());
    tensors.insert(format!("{pfx}.row_scales"), qt.row_scales.clone());
    tensors.insert(format!("{pfx}.signs"), qt.signs.clone().unwrap());
    let vb = ShardedSafeTensors::wrap(Box::new(tensors), DType::F32, Device::Cpu).pp(pfx);
    assert_eq!(cfg.get_bits_name(&vb), "3.5 bits (trellis)");

    let loaded = crate::linear_no_bias(k, n, &Some(cfg), vb)?;
    assert_eq!(loaded.name(), "omlx_oqh_trellis");
    let x = Tensor::from_slice(&deterministic_gaussian(k, 88), (1, k), &Device::Cpu)?;
    let y = loaded.forward(&x)?;
    assert_eq!(y.dims(), &[1, n]);
    Ok(())
}

#[cfg(feature = "metal")]
#[test]
fn test_metal_gpu_parity_all_rates() -> Result<()> {
    let metal_dev = match Device::new_metal(0) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("Skipping Metal trellis parity test (no Metal device: {e})");
            return Ok(());
        }
    };

    let (n, k) = (68, 128); // Non-multiple-of-16 N to exercise Metal boundary guards too!
    let w_data = deterministic_gaussian(n * k, 9001);
    let b_data = deterministic_gaussian(n, 9002);
    let w_cpu = Tensor::from_slice(&w_data, (n, k), &Device::Cpu)?;
    let b_cpu = Tensor::from_slice(&b_data, (n,), &Device::Cpu)?;
    let w_metal = w_cpu.to_device(&metal_dev)?;
    let b_metal = b_cpu.to_device(&metal_dev)?;

    for bits in [
        TrellisBits::B3,
        TrellisBits::B3_5,
        TrellisBits::B4,
        TrellisBits::B6,
    ] {
        for hadamard_block in [0usize, 64usize] {
            let cfg = TrellisConfig::new(bits).with_hadamard(hadamard_block, 17);
            let layer_cpu = TrellisLayer::from_weight(&w_cpu, Some(b_cpu.clone()), cfg.clone())?;
            let layer_metal = TrellisLayer::from_weight(&w_metal, Some(b_metal.clone()), cfg)?;

            // Test M=1 (decode), M=4 (max fused Metal decode), and M=8 (prefill fallback).
            for m in [1usize, 4usize, 8usize] {
                let x_data = deterministic_gaussian(m * k, 7000 + m as u64);
                let x_cpu = Tensor::from_slice(&x_data, (m, k), &Device::Cpu)?;
                let x_metal = x_cpu.to_device(&metal_dev)?;

                let y_cpu = layer_cpu.forward(&x_cpu)?.flatten_all()?.to_vec1::<f32>()?;
                let y_metal = layer_metal
                    .forward(&x_metal)?
                    .to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;

                let diff = max_abs_diff(&y_cpu, &y_metal);
                assert!(
                    diff < 1e-3,
                    "Metal vs CPU F32 parity failed for bits={bits:?} hadamard={hadamard_block} M={m}: max_abs_diff={diff}"
                );

                // Also test F16 fused Metal decode path for M=1.
                if m == 1 {
                    let x_f16_cpu = x_cpu.to_dtype(DType::F16)?;
                    let x_f16_metal = x_f16_cpu.to_device(&metal_dev)?;
                    let y_f16_cpu = layer_cpu
                        .forward(&x_f16_cpu)?
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    let y_f16_metal = layer_metal
                        .forward(&x_f16_metal)?
                        .to_device(&Device::Cpu)?
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    let f16_diff = max_abs_diff(&y_f16_cpu, &y_f16_metal);
                    assert!(
                        f16_diff < 5e-2,
                        "Metal vs CPU F16 parity failed for bits={bits:?} hadamard={hadamard_block}: max_abs_diff={f16_diff}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[cfg(feature = "metal")]
fn reference_fwht_cpu(
    data: &[f32],
    m_rows: usize,
    k_in: usize,
    block: usize,
    signs: Option<&[f32]>,
    inverse: bool,
) -> Vec<f32> {
    let mut out = data.to_vec();
    let scale = 1.0f32 / (block as f32).sqrt();
    for m in 0..m_rows {
        let row = &mut out[m * k_in..(m + 1) * k_in];
        if !inverse {
            if let Some(sv) = signs {
                for (v, &s) in row.iter_mut().zip(sv.iter()) {
                    *v *= s;
                }
            }
        }
        for blk in row.chunks_exact_mut(block) {
            let mut stride = 1usize;
            while stride < block {
                let step = stride * 2;
                let mut base = 0usize;
                while base < block {
                    for j in 0..stride {
                        let a = blk[base + j];
                        let b = blk[base + j + stride];
                        blk[base + j] = a + b;
                        blk[base + j + stride] = a - b;
                    }
                    base += step;
                }
                stride = step;
            }
            for v in blk.iter_mut() {
                *v *= scale;
            }
        }
        if inverse {
            if let Some(sv) = signs {
                for (v, &s) in row.iter_mut().zip(sv.iter()) {
                    *v *= s;
                }
            }
        }
    }
    out
}

#[cfg(feature = "metal")]
#[test]
fn test_metal_fwht_parity_all_blocks_dtypes_and_signs() -> Result<()> {
    use crate::trellis::{
        metal_ops::trellis_fwht_metal,
        ops::{apply_hadamard_rotation, deterministic_hadamard_signs},
    };

    let metal_dev = match Device::new_metal(0) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("Skipping Metal FWHT parity test (no Metal device: {e})");
            return Ok(());
        }
    };

    let k_in = 512usize; // Divisible by all {16, 32, 64, 128, 256}
    let signs_cpu = deterministic_hadamard_signs(k_in, 0xC0FFEE, &Device::Cpu)?;
    let signs_vec = signs_cpu.to_vec1::<f32>()?;
    let signs_metal = signs_cpu.to_device(&metal_dev)?;

    let mut worst_f32 = 0.0f32;
    let mut worst_f16 = 0.0f32;
    let mut worst_bf16 = 0.0f32;

    for block_size in [16usize, 32, 64, 128, 256] {
        for m in [1usize, 4, 17, 64] {
            let x_data = deterministic_gaussian(m * k_in, 10_000 + (block_size * m) as u64);
            let x_cpu_f32 = Tensor::from_slice(&x_data, (m, k_in), &Device::Cpu)?;

            for with_signs in [false, true] {
                for inverse in [false, true] {
                    let s_slice = with_signs.then_some(signs_vec.as_slice());
                    let s_metal_opt = with_signs.then_some(&signs_metal);
                    let ref_f32 =
                        reference_fwht_cpu(&x_data, m, k_in, block_size, s_slice, inverse);

                    for (dtype, tol) in [
                        (DType::F32, 1e-5f32),
                        (DType::F16, 1e-2f32),
                        (DType::BF16, 1e-2f32),
                    ] {
                        let x_typed_cpu = if dtype == DType::F32 {
                            x_cpu_f32.clone()
                        } else {
                            x_cpu_f32.to_dtype(dtype)?
                        };
                        let x_metal = x_typed_cpu.to_device(&metal_dev)?;

                        let y_metal = if with_signs && m == 17 && !inverse {
                            // Exercise wired apply_hadamard_rotation path as well.
                            apply_hadamard_rotation(&x_metal, &signs_metal, block_size, inverse)?
                        } else {
                            trellis_fwht_metal(&x_metal, s_metal_opt, block_size, inverse)?
                        };
                        assert_eq!(y_metal.dtype(), dtype);
                        assert_eq!(y_metal.dims(), &[m, k_in]);

                        let y_got = y_metal
                            .to_device(&Device::Cpu)?
                            .to_dtype(DType::F32)?
                            .flatten_all()?
                            .to_vec1::<f32>()?;
                        // For F16/BF16 compare against reference computed on quantized input
                        // and cast to output dtype (matching apply_hadamard_rotation semantics).
                        let ref_vec = if dtype == DType::F32 {
                            ref_f32.clone()
                        } else {
                            let x_q = x_typed_cpu
                                .to_dtype(DType::F32)?
                                .flatten_all()?
                                .to_vec1::<f32>()?;
                            let ref_q =
                                reference_fwht_cpu(&x_q, m, k_in, block_size, s_slice, inverse);
                            Tensor::from_vec(ref_q, (m * k_in,), &Device::Cpu)?
                                .to_dtype(dtype)?
                                .to_dtype(DType::F32)?
                                .to_vec1::<f32>()?
                        };
                        let diff = max_abs_diff(&y_got, &ref_vec);
                        match dtype {
                            DType::F32 => worst_f32 = worst_f32.max(diff),
                            DType::F16 => worst_f16 = worst_f16.max(diff),
                            DType::BF16 => worst_bf16 = worst_bf16.max(diff),
                            _ => {}
                        }
                        assert!(
                            diff < tol,
                            "Metal FWHT parity failed: block={block_size} M={m} signs={with_signs} inv={inverse} dtype={dtype:?} diff={diff} (tol={tol})"
                        );
                    }
                }
            }
        }
    }

    // Verify 3D shape preservation [2, 3, 512] -> [2, 3, 512] and exact roundtrip H^-1(H(x)) == x.
    let x3_data = deterministic_gaussian(2 * 3 * k_in, 7777);
    let x3 = Tensor::from_slice(&x3_data, (2, 3, k_in), &Device::Cpu)?.to_device(&metal_dev)?;
    let fwd = apply_hadamard_rotation(&x3, &signs_metal, 128, false)?;
    let inv = apply_hadamard_rotation(&fwd, &signs_metal, 128, true)?;
    assert_eq!(inv.dims(), &[2, 3, k_in]);
    let inv_vec = inv
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let rt_diff = max_abs_diff(&x3_data, &inv_vec);
    assert!(rt_diff < 1e-5, "Metal FWHT 3D roundtrip diff={rt_diff}");

    eprintln!(
        "[metal fwht parity] PASS across blocks={{16,32,64,128,256}} M={{1,4,17,64}} signs={{false,true}} inv={{false,true}} | max_diff F32={worst_f32:.2e} F16={worst_f16:.2e} BF16={worst_bf16:.2e} roundtrip={rt_diff:.2e}"
    );
    Ok(())
}

#[cfg(feature = "metal")]
#[test]
fn test_metal_prefill_mm_parity_all_rates_dtypes_and_shapes() -> Result<()> {
    use crate::trellis::{
        metal_ops::trellis_prefill_mm_metal,
        ops::{trellis_dequantize_rotated, trellis_matmul},
    };

    let metal_dev = match Device::new_metal(0) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("Skipping Metal prefill MM parity test (no Metal device: {e})");
            return Ok(());
        }
    };

    // Exercise non-multiple-of-32 N (70) and non-multiple-of-64 K (144, plus unaligned K=138 unrotated).
    let mut worst_f32 = 0.0f32;
    let mut worst_f16 = 0.0f32;
    let mut worst_bf16 = 0.0f32;

    for (n_out, k_in, hadamard_block) in [(70usize, 144usize, 0usize), (70, 128, 64), (50, 138, 0)]
    {
        let w_data = deterministic_gaussian(n_out * k_in, 20_000 + (n_out * k_in) as u64);
        let w_metal =
            Tensor::from_slice(&w_data, (n_out, k_in), &Device::Cpu)?.to_device(&metal_dev)?;

        for bits in [
            TrellisBits::B3,
            TrellisBits::B3_5,
            TrellisBits::B4,
            TrellisBits::B6,
        ] {
            let cfg = TrellisConfig::new(bits).with_hadamard(hadamard_block, 31);
            let qt = trellis_quantize(&w_metal, &cfg)?;
            let w_rot_f32 = trellis_dequantize_rotated(&qt)?;
            let w_rot_t = w_rot_f32.t()?.contiguous()?;

            for m in [5usize, 8, 16, 33, 64] {
                let x_data = deterministic_gaussian(m * k_in, 30_000 + (m * 97 + k_in) as u64);
                let x_cpu_f32 = Tensor::from_slice(&x_data, (m, k_in), &Device::Cpu)?;

                for (dtype, tol) in [
                    (DType::F32, 1e-4f32),
                    (DType::F16, 2e-2f32),
                    (DType::BF16, 1.5e-1f32),
                ] {
                    let x_metal = if dtype == DType::F32 {
                        x_cpu_f32.to_device(&metal_dev)?
                    } else {
                        x_cpu_f32.to_dtype(dtype)?.to_device(&metal_dev)?
                    };

                    // Reference: dequantize_rotated + F32 matmul (after rotation if enabled).
                    let x_for_ref = if let Some(ref signs) = qt.signs {
                        crate::trellis::ops::apply_hadamard_rotation(
                            &x_metal.to_dtype(DType::F32)?,
                            signs,
                            qt.hadamard_block,
                            false,
                        )?
                    } else {
                        x_metal.to_dtype(DType::F32)?
                    };
                    let y_ref = x_for_ref
                        .matmul(&w_rot_t)?
                        .to_device(&Device::Cpu)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;

                    // Test wired trellis_matmul (M > 4 dispatches trellis_prefill_mm_metal)
                    // and direct trellis_prefill_mm_metal when unrotated.
                    let y_got_t = if hadamard_block == 0 && m == 33 {
                        trellis_prefill_mm_metal(&x_metal, &qt)?
                    } else {
                        trellis_matmul(&x_metal, &qt)?
                    };
                    assert_eq!(y_got_t.dtype(), dtype);
                    assert_eq!(y_got_t.dims(), &[m, n_out]);

                    let y_got = y_got_t
                        .to_device(&Device::Cpu)?
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;

                    let diff = max_abs_diff(&y_got, &y_ref);
                    match dtype {
                        DType::F32 => worst_f32 = worst_f32.max(diff),
                        DType::F16 => worst_f16 = worst_f16.max(diff),
                        DType::BF16 => worst_bf16 = worst_bf16.max(diff),
                        _ => {}
                    }
                    assert!(
                        diff < tol,
                        "Metal prefill MM parity failed: shape=({n_out},{k_in}) had={hadamard_block} bits={bits:?} M={m} dtype={dtype:?} diff={diff} (tol={tol})"
                    );
                }
            }
        }
    }

    eprintln!(
        "[metal prefill mm parity] PASS across B3/B3_5/B4/B6 M={{5,8,16,33,64}} N={{70,50}} K={{144,128,138}} | max_diff F32={worst_f32:.2e} F16={worst_f16:.2e} BF16={worst_bf16:.2e}"
    );
    Ok(())
}

#[cfg(feature = "metal")]
#[test]
fn test_metal_fwht_and_prefill_timing() -> Result<()> {
    use std::time::Instant;

    use crate::trellis::{
        metal_ops::{trellis_fwht_metal, trellis_prefill_mm_metal},
        ops::{deterministic_hadamard_signs, trellis_dequantize_rotated, trellis_matmul},
    };

    let metal_dev = match Device::new_metal(0) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("Skipping Metal trellis timing test (no Metal device: {e})");
            return Ok(());
        }
    };

    let (m_rows, n_out, k_in, block_size) = (64usize, 1024usize, 1024usize, 128usize);
    let x_f16 = Tensor::from_slice(
        &deterministic_gaussian(m_rows * k_in, 42_001),
        (m_rows, k_in),
        &Device::Cpu,
    )?
    .to_dtype(DType::F16)?
    .to_device(&metal_dev)?;
    let signs = deterministic_hadamard_signs(k_in, 42_002, &metal_dev)?;
    let w_f32 = Tensor::from_slice(
        &deterministic_gaussian(n_out * k_in, 42_003),
        (n_out, k_in),
        &Device::Cpu,
    )?
    .to_device(&metal_dev)?;
    let qt = trellis_quantize(
        &w_f32,
        &TrellisConfig::new(TrellisBits::B3_5).with_hadamard(block_size, 42_002),
    )?;

    // Multi-op tensor FWHT reference (log2(block_size) separate Metal tensor launches).
    let tensor_fwht_ref = |x: &Tensor| -> Result<Tensor> {
        let mut h = x.to_dtype(DType::F32)?.broadcast_mul(&signs)?.reshape((
            m_rows,
            k_in / block_size,
            block_size,
        ))?;
        let mut stride = 1usize;
        while stride < block_size {
            let pairs = block_size / (2 * stride);
            let r = h.reshape((m_rows, k_in / block_size, pairs, 2, stride))?;
            let a = r.narrow(3, 0, 1)?;
            let b = r.narrow(3, 1, 1)?;
            let sum = (&a + &b)?;
            let diff = (&a - &b)?;
            h = Tensor::cat(&[&sum, &diff], 3)?.reshape((m_rows, k_in / block_size, block_size))?;
            stride *= 2;
        }
        let scale = 1.0f64 / (block_size as f64).sqrt();
        (h.reshape((m_rows, k_in))? * scale)?.to_dtype(DType::F16)
    };

    // Warm up Metal pipelines.
    let _ = trellis_fwht_metal(&x_f16, Some(&signs), block_size, false)?;
    let _ = tensor_fwht_ref(&x_f16)?;
    let _ = trellis_matmul(&x_f16, &qt)?;
    let _ = trellis_prefill_mm_metal(&x_f16, &qt)?;
    let _ = trellis_dequantize_rotated(&qt)?.to_dtype(DType::F16)?.t()?;
    metal_dev.synchronize()?;

    let iters = 20usize;

    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = trellis_fwht_metal(&x_f16, Some(&signs), block_size, false)?;
    }
    metal_dev.synchronize()?;
    let fwht_metal_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;

    let t1 = Instant::now();
    for _ in 0..iters {
        let _ = tensor_fwht_ref(&x_f16)?;
    }
    metal_dev.synchronize()?;
    let fwht_tensor_ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;

    let t2 = Instant::now();
    for _ in 0..iters {
        let _ = trellis_matmul(&x_f16, &qt)?;
    }
    metal_dev.synchronize()?;
    let prefill_fused_ms = t2.elapsed().as_secs_f64() * 1e3 / iters as f64;

    let deq_iters = 5usize;
    let t3 = Instant::now();
    for _ in 0..deq_iters {
        let xr = tensor_fwht_ref(&x_f16)?;
        let wr = trellis_dequantize_rotated(&qt)?.to_dtype(DType::F16)?;
        let _ = xr.matmul(&wr.t()?)?;
    }
    metal_dev.synchronize()?;
    let prefill_fallback_ms = t3.elapsed().as_secs_f64() * 1e3 / deq_iters as f64;

    eprintln!(
        "[metal trellis timing M={m_rows} N={n_out} K={k_in} B={block_size} B3_5 F16] FWHT: single-launch={fwht_metal_ms:.3}ms vs multi-op-tensor={fwht_tensor_ms:.3}ms ({:.2}x) | Prefill end-to-end: zero-mat={prefill_fused_ms:.3}ms vs dequant+GEMM={prefill_fallback_ms:.3}ms ({:.2}x)",
        fwht_tensor_ms / fwht_metal_ms.max(1e-6),
        prefill_fallback_ms / prefill_fused_ms.max(1e-6),
    );
    Ok(())
}
