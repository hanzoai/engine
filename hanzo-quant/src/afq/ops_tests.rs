use hanzo_ml::{DType, Device, Result, Tensor, D};

use crate::{
    afq::ops::{
        afq_dequantize_op, afq_gather_qmm_rhs_sorted, afq_gather_qmm_rhs_sorted_gate_up, afq_mm_op,
        afq_quantize_op, metal_arg_sort_u32_1d, metal_moe_weighted_reduce_flat,
    },
    AfqBits, AfqGroupSize,
};

fn run_afq_roundtrip(bits: AfqBits) -> Result<f32> {
    let device = Device::new_metal(0)?;
    let group_size = AfqGroupSize::Low;
    let xs = Tensor::randn(0f32, 1f32, (32, 32), &device)?;
    let (w_q, scales, biases) = afq_quantize_op(&xs, group_size, bits)?;
    let ys = afq_dequantize_op(&w_q, &scales, &biases, group_size, bits)?;
    let rmse = (xs - ys)?
        .sqr()?
        .mean(D::Minus1)?
        .sqrt()?
        .mean_all()?
        .to_dtype(DType::F32)?
        .to_scalar::<f32>()?;
    Ok(rmse)
}

#[test]
fn test_afq_eight() -> Result<()> {
    let rmse = run_afq_roundtrip(AfqBits::Eight)?;
    assert!(rmse < 0.005, "{rmse}");
    Ok(())
}

#[test]
fn test_afq_six() -> Result<()> {
    let rmse = run_afq_roundtrip(AfqBits::Six)?;
    assert!(rmse < 0.02, "{rmse}");
    Ok(())
}

#[test]
fn test_afq_four() -> Result<()> {
    let rmse = run_afq_roundtrip(AfqBits::Four)?;
    assert!(rmse < 0.09, "{rmse}");
    Ok(())
}

#[test]
fn test_afq_three() -> Result<()> {
    let rmse = run_afq_roundtrip(AfqBits::Three)?;
    assert!(rmse < 0.17, "{rmse}");
    Ok(())
}

#[test]
fn test_afq_two() -> Result<()> {
    let rmse = run_afq_roundtrip(AfqBits::Two)?;
    assert!(rmse < 0.40, "{rmse}");
    Ok(())
}

#[test]
fn test_metal_arg_sort_u32_1d() -> Result<()> {
    let device = Device::new_metal(0)?;
    for n in [1024usize, 4096, 8192, 32768] {
        let data: Vec<u32> = (0..n as u32).rev().collect();
        let t = Tensor::from_vec(data, (n,), &device)?;
        let perm = metal_arg_sort_u32_1d(&t)?;
        let p = perm.to_vec1::<u32>()?;
        for (i, &val) in p.iter().enumerate() {
            assert_eq!(
                val,
                (n - 1 - i) as u32,
                "n={n} idx={i}: perm[{i}]={val} expected {}",
                n - 1 - i
            );
        }
        let sorted_keys = t.gather(&perm, 0)?.to_vec1::<u32>()?;
        for (i, &val) in sorted_keys.iter().enumerate() {
            assert_eq!(val, i as u32, "n={n} sorted[{i}]={val} expected {i}");
        }
    }
    Ok(())
}

#[test]
fn test_argsort_large() -> Result<()> {
    let device = Device::new_metal(0)?;
    for n in [1024usize, 4096, 8192, 16384, 32768] {
        let data: Vec<u32> = (0..n as u32).rev().collect();
        let t = Tensor::from_vec(data, (n,), &device)?;
        let perm = t.arg_sort_last_dim(true)?;
        let p = perm.to_vec1::<u32>()?;
        let ok = p[0] == (n - 1) as u32 && p[n - 1] == 0;
        println!("n={n} perm[0]={} perm[-1]={} ok={ok}", p[0], p[n - 1]);
    }
    Ok(())
}

#[test]
fn test_afq_gather_qmm_rhs_sorted_matches_dequant_ref() -> Result<()> {
    let device = Device::new_metal(0)?;
    let group_size = AfqGroupSize::Med;
    let bits = AfqBits::Eight;

    let cases: &[(usize, usize, usize, usize)] = &[
        (4, 64, 64, 64),
        (4, 17, 64, 64),
        (4, 64, 96, 64),
        (4, 64, 64, 128),
        (8, 128, 704, 2816),
        (8, 200, 704, 2816),
        (8, 512, 704, 2816),
        (8, 600, 704, 2816),
        (8, 2048, 704, 2816),
    ];
    for &(num_experts, m, n, k) in cases {
        let w = Tensor::randn(0f32, 0.02f32, (num_experts, n, k), &device)?;
        let (w_q, scales, biases) = afq_quantize_op(&w, group_size, bits)?;
        let w_dequant = afq_dequantize_op(&w_q, &scales, &biases, group_size, bits)?;
        let x = Tensor::randn(0f32, 1f32, (m, k), &device)?;

        let mut sorted: Vec<u32> = (0..m)
            .map(|i| ((i * 7 + 13) % num_experts) as u32)
            .collect();
        sorted.sort();
        let sorted_ids = Tensor::from_vec(sorted, (m,), &device)?;

        let y_new =
            afq_gather_qmm_rhs_sorted(&x, &w_q, &scales, &biases, &sorted_ids, group_size, bits)?;
        let w_sel = w_dequant.index_select(&sorted_ids, 0)?;
        let y_ref = x
            .unsqueeze(1)?
            .matmul(&w_sel.transpose(1, 2)?)?
            .squeeze(1)?;
        let diff = (y_new - y_ref.clone())?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        let scale = y_ref.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            diff <= scale * 1e-2,
            "case e={num_experts} m={m} n={n} k={k}: max diff {diff} exceeds 1e-2 * |ref| ({})",
            scale * 1e-2
        );
    }
    Ok(())
}

#[test]
fn test_metal_moe_weighted_reduce_flat_matches_ref() -> Result<()> {
    let device = Device::new_metal(0)?;
    let cases: &[(usize, usize, usize)] = &[(2, 2, 8), (4, 8, 64), (4096, 8, 2816)];
    for &(num_tokens, topk, hidden) in cases {
        let m = num_tokens * topk;
        let inputs = Tensor::randn(0f32, 1f32, (m, hidden), &device)?.to_dtype(DType::BF16)?;
        let topk_weights = Tensor::randn(0f32, 0.5f32, (num_tokens, topk), &device)?;

        let y_new = metal_moe_weighted_reduce_flat(&inputs, &topk_weights, num_tokens, topk)?;
        let y_ref = inputs
            .reshape((num_tokens, topk, hidden))?
            .to_dtype(DType::F32)?
            .broadcast_mul(&topk_weights.unsqueeze(D::Minus1)?)?
            .sum(D::Minus2)?
            .to_dtype(DType::BF16)?;
        let diff = (y_new - y_ref.clone())?
            .abs()?
            .max_all()?
            .to_dtype(DType::F32)?
            .to_scalar::<f32>()?;
        let scale = y_ref
            .abs()?
            .max_all()?
            .to_dtype(DType::F32)?
            .to_scalar::<f32>()?
            .max(1e-3);
        assert!(
            diff <= scale * 5e-2,
            "num_tokens={num_tokens} topk={topk} hidden={hidden}: diff {diff} > 5e-2 * |ref|"
        );
    }
    Ok(())
}

#[test]
fn test_afq_gather_qmm_rhs_sorted_gate_up_matches_dequant_ref() -> Result<()> {
    let device = Device::new_metal(0)?;
    let group_size = AfqGroupSize::Med;
    let bits = AfqBits::Eight;

    let cases: &[(usize, usize, usize, usize)] =
        &[(4, 64, 64, 64), (8, 128, 704, 2816), (8, 600, 704, 2816)];
    for &(num_experts, m, n, k) in cases {
        let wg = Tensor::randn(0f32, 0.02f32, (num_experts, n, k), &device)?;
        let wu = Tensor::randn(0f32, 0.02f32, (num_experts, n, k), &device)?;
        let (wg_q, sg, bg) = afq_quantize_op(&wg, group_size, bits)?;
        let (wu_q, su, bu) = afq_quantize_op(&wu, group_size, bits)?;
        let wg_d = afq_dequantize_op(&wg_q, &sg, &bg, group_size, bits)?;
        let wu_d = afq_dequantize_op(&wu_q, &su, &bu, group_size, bits)?;

        let x = Tensor::randn(0f32, 1f32, (m, k), &device)?;
        let mut sorted: Vec<u32> = (0..m)
            .map(|i| ((i * 7 + 13) % num_experts) as u32)
            .collect();
        sorted.sort();
        let sorted_ids = Tensor::from_vec(sorted, (m,), &device)?;

        let y_new = afq_gather_qmm_rhs_sorted_gate_up(
            &x,
            &wg_q,
            &sg,
            &bg,
            &wu_q,
            &su,
            &bu,
            &sorted_ids,
            group_size,
            bits,
            0,
        )?;

        let wg_sel = wg_d.index_select(&sorted_ids, 0)?;
        let wu_sel = wu_d.index_select(&sorted_ids, 0)?;
        let gate = x
            .unsqueeze(1)?
            .matmul(&wg_sel.transpose(1, 2)?)?
            .squeeze(1)?;
        let up = x
            .unsqueeze(1)?
            .matmul(&wu_sel.transpose(1, 2)?)?
            .squeeze(1)?;
        let y_ref = (gate.silu()? * up)?;
        let diff = (y_new - y_ref.clone())?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        let scale = y_ref.abs()?.max_all()?.to_scalar::<f32>()?.max(1e-6);
        assert!(
            diff <= scale * 5e-2,
            "case e={num_experts} m={m} n={n} k={k}: gate_up diff {diff} > 5e-2 * {scale}"
        );
    }
    Ok(())
}

#[test]
fn test_afq_mm_metal_non_contiguous_and_asymmetric_gather_broadcast() -> Result<()> {
    let Ok(device) = Device::new_metal(0) else {
        return Ok(());
    };
    let group_size = AfqGroupSize::Med;
    let bits = AfqBits::Four;
    let (m, n, k) = (16usize, 64usize, 256usize);

    let w = Tensor::randn(0f32, 0.2f32, (n, k), &device)?;
    let (w_q, scales, biases) = afq_quantize_op(&w, group_size, bits)?;
    let w_deq = afq_dequantize_op(&w_q, &scales, &biases, group_size, bits)?;

    // Non-contiguous transposed input (hits split-K and qmm_t paths cleanly)
    let x_t = Tensor::randn(0f32, 1f32, (k, m), &device)?.t()?;
    assert!(!x_t.is_contiguous());
    let y_got = afq_mm_op(
        &x_t, &w_q, &scales, &biases, None, None, group_size, bits, true,
    )?;
    let y_ref = x_t.contiguous()?.matmul(&w_deq.t()?)?;
    let diff = (y_got - y_ref.clone())?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    let scale = y_ref.abs()?.max_all()?.to_scalar::<f32>()?.max(1e-4);
    assert!(
        diff <= scale * 1e-2,
        "non-contiguous afq_mm_op diff {diff} > 1e-2 * {scale}"
    );

    // Asymmetric lhs_indices (shape [2, 3]) vs rhs_indices (shape [1, 3]) broadcast
    let w_bank = Tensor::randn(0f32, 0.2f32, (4, n, k), &device)?;
    let (wb_q, sb, bb) = afq_quantize_op(&w_bank, group_size, bits)?;
    let wb_deq = afq_dequantize_op(&wb_q, &sb, &bb, group_size, bits)?;
    let x_bank = Tensor::randn(0f32, 1f32, (2, 1, k), &device)?;
    let lhs_idx = Tensor::from_vec(vec![0u32, 0, 0, 1, 1, 1], (2, 3), &device)?;
    let rhs_idx = Tensor::from_vec(vec![0u32, 2, 3], (1, 3), &device)?;
    let y_moe = afq_mm_op(
        &x_bank,
        &wb_q,
        &sb,
        &bb,
        Some(&lhs_idx),
        Some(&rhs_idx),
        group_size,
        bits,
        true,
    )?;
    assert_eq!(y_moe.dims(), &[2, 3, 1, n]);
    // Verify slot (1, 2) matches x_bank[1] @ wb_deq[3].T
    let slot_got = y_moe.get(1)?.get(2)?;
    let slot_ref = x_bank.get(1)?.matmul(&wb_deq.get(3)?.t()?)?;
    let moe_diff = (slot_got - slot_ref.clone())?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    let moe_scale = slot_ref.abs()?.max_all()?.to_scalar::<f32>()?.max(1e-4);
    assert!(
        moe_diff <= moe_scale * 1e-2,
        "asymmetric broadcast moe diff {moe_diff} > 1e-2 * {moe_scale}"
    );
    Ok(())
}
