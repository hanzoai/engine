//! Live Apple Silicon Metal parity tests for `trellis_moe_decode_mv_metal`.

use hanzo_ml::{DType, Device, Result, Tensor};

use crate::trellis::{
    apply_hadamard_rotation, trellis_dequantize_rotated, trellis_moe_decode_mv_metal,
    trellis_quantize, TrellisBits, TrellisConfig, TILE_DIM,
};

fn deterministic_gaussian(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed ^ 0x517c_c1b7_2722_0a95;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u1 = (((state >> 40) as f32) + 0.5) / ((1u32 << 24) as f32);
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u2 = ((state >> 40) as f32) / ((1u32 << 24) as f32);
        let z = (-2.0f32 * u1.ln()).sqrt() * (2.0f32 * std::f32::consts::PI * u2).cos();
        out.push(z);
    }
    out
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn test_metal_trellis_moe_decode_mv_parity() -> Result<()> {
    let metal_dev = match Device::new_metal(0) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("Skipping Metal trellis MoE parity test (no Metal device: {e})");
            return Ok(());
        }
    };

    let (e_cnt, topk) = (16usize, 4usize);
    let mut worst_f32 = 0.0f32;
    let mut worst_f16 = 0.0f32;
    let mut worst_bf16 = 0.0f32;

    // Cover both aligned (64x128, hadamard=64) and non-multiple-of-16 tail dims (50x138, hadamard=0).
    let shapes = [(64usize, 128usize, 64usize), (50usize, 138usize, 0usize)];
    let bit_plans = [
        TrellisBits::B3,
        TrellisBits::B3_5,
        TrellisBits::B4,
        TrellisBits::B6,
    ];

    for (s_idx, &(n_out, k_in, had_block)) in shapes.iter().enumerate() {
        let scale = 1.0f32 / (k_in as f32).sqrt();
        for (b_idx, &bits) in bit_plans.iter().enumerate() {
            let cfg = TrellisConfig::new(bits).with_hadamard(had_block, 19);
            let mut experts = Vec::with_capacity(e_cnt);
            let mut w_rot_cpu = Vec::with_capacity(e_cnt);
            for e in 0..e_cnt {
                let raw: Vec<f32> = deterministic_gaussian(
                    n_out * k_in,
                    10_000 + (s_idx as u64) * 1000 + (b_idx as u64) * 100 + e as u64,
                )
                .into_iter()
                .map(|v| v * scale)
                .collect();
                let w =
                    Tensor::from_vec(raw, (n_out, k_in), &Device::Cpu)?.to_device(&metal_dev)?;
                let qt = trellis_quantize(&w, &cfg)?;
                w_rot_cpu.push(trellis_dequantize_rotated(&qt)?.to_device(&Device::Cpu)?);
                experts.push(qt);
            }

            let expert_bytes =
                n_out.div_ceil(TILE_DIM) * k_in.div_ceil(TILE_DIM) * bits.tile_bytes();
            let packed = Tensor::stack(
                &experts.iter().map(|q| q.tiles.clone()).collect::<Vec<_>>(),
                0,
            )?
            .reshape((e_cnt, expert_bytes))?
            .contiguous()?;
            let row_scales = Tensor::stack(
                &experts
                    .iter()
                    .map(|q| q.row_scales.clone())
                    .collect::<Vec<_>>(),
                0,
            )?
            .contiguous()?;
            let codebook = experts[0].codebook.clone();
            let signs = experts[0].signs.clone();

            for &t_tokens in &[1usize, 4usize] {
                let total_slots = t_tokens * topk;
                let ids_vec: Vec<u32> = (0..total_slots)
                    .map(|s| ((s * 5 + b_idx * 3 + t_tokens) % e_cnt) as u32)
                    .collect();

                for &input_per_slot in &[false, true] {
                    let x_rows = if input_per_slot {
                        total_slots
                    } else {
                        t_tokens
                    };
                    let x_cpu = Tensor::from_vec(
                        deterministic_gaussian(x_rows * k_in, 50_000 + total_slots as u64),
                        (x_rows, k_in),
                        &Device::Cpu,
                    )?;
                    let x_rot_cpu = if let Some(ref s) = signs {
                        apply_hadamard_rotation(
                            &x_cpu,
                            &s.to_device(&Device::Cpu)?,
                            had_block,
                            false,
                        )?
                    } else {
                        x_cpu.clone()
                    };

                    for (dtype, tol) in [
                        (DType::F32, 1e-4f32),
                        (DType::F16, 1e-2f32),
                        (DType::BF16, 1e-2f32),
                    ] {
                        let x_rot_dt = x_rot_cpu.to_dtype(dtype)?;
                        let x_rot_ref = x_rot_dt.to_dtype(DType::F32)?;
                        let mut ref_rows = Vec::with_capacity(total_slots);
                        for (slot, &eid) in ids_vec.iter().enumerate() {
                            let xr = if input_per_slot { slot } else { slot / topk };
                            let row = x_rot_ref
                                .narrow(0, xr, 1)?
                                .matmul(&w_rot_cpu[eid as usize].t()?)?;
                            ref_rows.push(row);
                        }
                        let y_ref = Tensor::cat(&ref_rows, 0)?
                            .to_dtype(dtype)?
                            .to_dtype(DType::F32)?
                            .flatten_all()?
                            .to_vec1::<f32>()?;
                        let x_rot_m = x_rot_dt.to_device(&metal_dev)?;
                        let ids_m = match (b_idx + usize::from(input_per_slot)) % 3 {
                            0 => Tensor::from_slice(&ids_vec, (total_slots,), &metal_dev)?,
                            1 => {
                                let i32v: Vec<i32> = ids_vec.iter().map(|&v| v as i32).collect();
                                Tensor::from_slice(&i32v, (total_slots,), &metal_dev)?
                            }
                            _ => {
                                let i64v: Vec<i64> = ids_vec.iter().map(|&v| v as i64).collect();
                                Tensor::from_slice(&i64v, (total_slots,), &metal_dev)?
                            }
                        };

                        let y_m = trellis_moe_decode_mv_metal(
                            &x_rot_m,
                            &packed,
                            &row_scales,
                            &codebook,
                            &ids_m,
                            t_tokens,
                            topk,
                            n_out,
                            k_in,
                            bits,
                            input_per_slot,
                        )?;
                        assert_eq!(y_m.dtype(), dtype);
                        assert_eq!(y_m.dims(), &[total_slots, n_out]);

                        let y_got = y_m
                            .to_device(&Device::Cpu)?
                            .to_dtype(DType::F32)?
                            .flatten_all()?
                            .to_vec1::<f32>()?;
                        let d = max_abs_diff(&y_got, &y_ref);
                        match dtype {
                            DType::F32 => worst_f32 = worst_f32.max(d),
                            DType::F16 => worst_f16 = worst_f16.max(d),
                            DType::BF16 => worst_bf16 = worst_bf16.max(d),
                            _ => {}
                        }
                        assert!(
                            d < tol,
                            "MoE decode parity failed: ({n_out},{k_in}) bits={bits:?} T={t_tokens} per_slot={input_per_slot} dtype={dtype:?} diff={d} (tol={tol})"
                        );
                    }
                }
            }

            // Bounds guard: out-of-range expert_id must produce zero without GPU fault.
            if s_idx == 0 && b_idx == 0 {
                let x_m = Tensor::ones((1, k_in), DType::F32, &metal_dev)?;
                let bad_ids = Tensor::from_slice(&[e_cnt as u32, u32::MAX], (2,), &metal_dev)?;
                let y_bad = trellis_moe_decode_mv_metal(
                    &x_m,
                    &packed,
                    &row_scales,
                    &codebook,
                    &bad_ids,
                    1,
                    2,
                    n_out,
                    k_in,
                    bits,
                    false,
                )?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
                assert!(y_bad.iter().all(|&v| v == 0.0));
            }
        }
    }

    eprintln!(
        "[metal trellis moe decode parity] PASS E={e_cnt} topk={topk} T={{1,4}} B3/B3_5/B4/B6 per_slot={{false,true}} U32/I32/I64 | max_diff F32={worst_f32:.2e} F16={worst_f16:.2e} BF16={worst_bf16:.2e}"
    );
    Ok(())
}
