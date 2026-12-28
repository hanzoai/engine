//! Exact CPU reference implementations for native Apple Metal indexed sparse MoE kernels.

use hanzo_ml::Result;

use super::{MetalIndexedMoeConfig, METAL_INDEXED_MOE_Q4_GROUP_SIZE, METAL_INDEXED_MOE_Q4_PER_U32};

// ============================================================================
// Exact CPU Reference Implementations (Zero GPU Dispatch)
// ============================================================================

/// Scalar SwiGLU with optional asymmetric DeepSeek-V4 / Zen 7 clamp matching `indexed_moe.metal`.
#[inline]
pub fn swiglu_elem_f32(gate: f32, up: f32, swiglu_limit: Option<f32>) -> f32 {
    let (g, u) = match swiglu_limit {
        Some(limit) => (gate.min(limit), up.clamp(-limit, limit)),
        None => (gate, up),
    };
    let silu_g = g / (1.0f32 + (-g).exp());
    silu_g * u
}

/// Pack ENK FP32 expert weights `[num_experts, out_dim, in_dim]` into MLX affine 4-bit
/// `group_size = 64` representation (`w_q`, `scales`, `biases`) matching `hanzo-quant` AFQ.
pub fn pack_afq_q4_group64(
    weights: &[f32],
    num_experts: usize,
    out_dim: usize,
    in_dim: usize,
) -> Result<(Vec<u32>, Vec<f32>, Vec<f32>)> {
    if !in_dim.is_multiple_of(METAL_INDEXED_MOE_Q4_GROUP_SIZE) {
        hanzo_ml::bail!(
            "pack_afq_q4_group64: in_dim ({in_dim}) must be a multiple of {}",
            METAL_INDEXED_MOE_Q4_GROUP_SIZE
        );
    }
    let expected_len = num_experts
        .checked_mul(out_dim)
        .and_then(|v| v.checked_mul(in_dim))
        .ok_or_else(|| hanzo_ml::Error::Msg("pack_afq_q4_group64: size overflow".to_string()))?;
    if weights.len() != expected_len {
        hanzo_ml::bail!(
            "pack_afq_q4_group64: expected {} weights, got {}",
            expected_len,
            weights.len()
        );
    }

    let rows = num_experts * out_dim;
    let num_groups = in_dim / METAL_INDEXED_MOE_Q4_GROUP_SIZE;
    let packed_words = in_dim / METAL_INDEXED_MOE_Q4_PER_U32;

    let mut w_q = vec![0u32; rows * packed_words];
    let mut scales = vec![0.0f32; rows * num_groups];
    let mut biases = vec![0.0f32; rows * num_groups];

    for row in 0..rows {
        let row_w = &weights[row * in_dim..(row + 1) * in_dim];
        let row_q = &mut w_q[row * packed_words..(row + 1) * packed_words];
        let row_s = &mut scales[row * num_groups..(row + 1) * num_groups];
        let row_b = &mut biases[row * num_groups..(row + 1) * num_groups];

        for g in 0..num_groups {
            let grp = &row_w
                [g * METAL_INDEXED_MOE_Q4_GROUP_SIZE..(g + 1) * METAL_INDEXED_MOE_Q4_GROUP_SIZE];
            let (min_v, max_v) = grp
                .iter()
                .fold((f32::MAX, f32::MIN), |(mn, mx), &v| (mn.min(v), mx.max(v)));
            let scale = if (max_v - min_v).abs() < 1e-12 {
                1.0f32
            } else {
                (max_v - min_v) / 15.0f32
            };
            let bias = min_v;
            row_s[g] = scale;
            row_b[g] = bias;

            for word_in_group in 0..8usize {
                let mut packed = 0u32;
                for nib in 0..8usize {
                    let elem = grp[word_in_group * 8 + nib];
                    let q_f = ((elem - bias) / scale).round().clamp(0.0, 15.0);
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    let q = (q_f as u32) & 0xFu32;
                    packed |= q << (nib * 4);
                }
                row_q[g * 8 + word_in_group] = packed;
            }
        }
    }

    Ok((w_q, scales, biases))
}

/// Dequantize MLX affine 4-bit `group_size = 64` expert weights back to FP32 ENK layout.
pub fn dequantize_afq_q4_group64(
    w_q: &[u32],
    scales: &[f32],
    biases: &[f32],
    num_experts: usize,
    out_dim: usize,
    in_dim: usize,
) -> Result<Vec<f32>> {
    if !in_dim.is_multiple_of(METAL_INDEXED_MOE_Q4_GROUP_SIZE) {
        hanzo_ml::bail!(
            "dequantize_afq_q4_group64: in_dim ({in_dim}) must be a multiple of {}",
            METAL_INDEXED_MOE_Q4_GROUP_SIZE
        );
    }
    let rows = num_experts * out_dim;
    let num_groups = in_dim / METAL_INDEXED_MOE_Q4_GROUP_SIZE;
    let packed_words = in_dim / METAL_INDEXED_MOE_Q4_PER_U32;
    if w_q.len() != rows * packed_words
        || scales.len() != rows * num_groups
        || biases.len() != rows * num_groups
    {
        hanzo_ml::bail!(
            "dequantize_afq_q4_group64: shape mismatch (w_q={}, scales={}, biases={})",
            w_q.len(),
            scales.len(),
            biases.len()
        );
    }

    let mut out = vec![0.0f32; rows * in_dim];
    for row in 0..rows {
        for g in 0..num_groups {
            let sc = scales[row * num_groups + g];
            let bi = biases[row * num_groups + g];
            for word_in_group in 0..8usize {
                let packed = w_q[row * packed_words + g * 8 + word_in_group];
                for nib in 0..8usize {
                    let q = (packed >> (nib * 4)) & 0xFu32;
                    #[allow(clippy::cast_precision_loss)]
                    let val = bi + (q as f32) * sc;
                    out[row * in_dim
                        + g * METAL_INDEXED_MOE_Q4_GROUP_SIZE
                        + word_in_group * 8
                        + nib] = val;
                }
            }
        }
    }
    Ok(out)
}

/// CPU reference for `indexed_moe_gemv_{f32,f16,bf16}` matching the MSL indexing and bounds contract.
#[allow(clippy::too_many_arguments)]
pub fn cpu_indexed_moe_gemv_reference(
    x: &[f32],
    weights: &[f32],
    topk_ids: &[u32],
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    out_dim: usize,
    in_dim: usize,
    input_per_route: bool,
) -> Result<Vec<f32>> {
    let expected_x = if input_per_route {
        num_tokens * top_k * in_dim
    } else {
        num_tokens * in_dim
    };
    let expected_w = num_experts * out_dim * in_dim;
    let expected_ids = num_tokens * top_k;
    if x.len() != expected_x {
        hanzo_ml::bail!(
            "cpu_indexed_moe_gemv_reference: x len {} != expected {expected_x}",
            x.len()
        );
    }
    if weights.len() != expected_w {
        hanzo_ml::bail!(
            "cpu_indexed_moe_gemv_reference: weights len {} != expected {expected_w}",
            weights.len()
        );
    }
    if topk_ids.len() != expected_ids {
        hanzo_ml::bail!(
            "cpu_indexed_moe_gemv_reference: topk_ids len {} != expected {expected_ids}",
            topk_ids.len()
        );
    }

    let mut out = vec![0.0f32; num_tokens * top_k * out_dim];
    for tok in 0..num_tokens {
        for slot in 0..top_k {
            let route_idx = tok * top_k + slot;
            let expert_id = topk_ids[route_idx] as usize;
            let out_slice = &mut out[route_idx * out_dim..(route_idx + 1) * out_dim];
            if expert_id >= num_experts {
                out_slice.fill(0.0);
                continue;
            }
            let x_row = if input_per_route {
                &x[route_idx * in_dim..(route_idx + 1) * in_dim]
            } else {
                &x[tok * in_dim..(tok + 1) * in_dim]
            };
            let expert_w =
                &weights[expert_id * out_dim * in_dim..(expert_id + 1) * out_dim * in_dim];
            for (n, out_val) in out_slice.iter_mut().enumerate() {
                let w_row = &expert_w[n * in_dim..(n + 1) * in_dim];
                let mut acc = 0.0f32;
                for (&xv, &wv) in x_row.iter().zip(w_row.iter()) {
                    acc = xv.mul_add(wv, acc);
                }
                *out_val = acc;
            }
        }
    }
    Ok(out)
}

/// CPU reference for `indexed_moe_swiglu_combine` (both `apply_swiglu = true` fused SwiGLU+combine
/// and `apply_swiglu = false` weighted scatter-add combine).
#[allow(clippy::too_many_arguments)]
pub fn cpu_indexed_moe_swiglu_combine_reference(
    gate: &[f32],
    up: &[f32],
    topk_weights: &[f32],
    num_tokens: usize,
    top_k: usize,
    dim: usize,
    apply_swiglu: bool,
    swiglu_limit: Option<f32>,
) -> Result<Vec<f32>> {
    let expected_vals = num_tokens * top_k * dim;
    let expected_tw = num_tokens * top_k;
    if gate.len() != expected_vals {
        hanzo_ml::bail!(
            "cpu_indexed_moe_swiglu_combine_reference: gate len {} != expected {expected_vals}",
            gate.len()
        );
    }
    if apply_swiglu && up.len() != expected_vals {
        hanzo_ml::bail!(
            "cpu_indexed_moe_swiglu_combine_reference: up len {} != expected {expected_vals}",
            up.len()
        );
    }
    if topk_weights.len() != expected_tw {
        hanzo_ml::bail!(
            "cpu_indexed_moe_swiglu_combine_reference: topk_weights len {} != expected {expected_tw}",
            topk_weights.len()
        );
    }

    let mut out = vec![0.0f32; num_tokens * dim];
    for tok in 0..num_tokens {
        for d in 0..dim {
            let mut acc = 0.0f32;
            for slot in 0..top_k {
                let w = topk_weights[tok * top_k + slot];
                if w == 0.0f32 {
                    continue;
                }
                let elem_idx = (tok * top_k + slot) * dim + d;
                let val = if apply_swiglu {
                    swiglu_elem_f32(gate[elem_idx], up[elem_idx], swiglu_limit)
                } else {
                    gate[elem_idx]
                };
                acc = w.mul_add(val, acc);
            }
            out[tok * dim + d] = acc;
        }
    }
    Ok(out)
}

/// Full end-to-end CPU reference for dense indexed sparse MoE (`gate -> up -> SwiGLU -> down -> combine`),
/// mirroring [`MetalIndexedMoeDispatch::try_forward_unquantized`] stage-for-stage.
#[allow(clippy::too_many_arguments)]
pub fn cpu_indexed_moe_reference(
    config: &MetalIndexedMoeConfig,
    x: &[f32],
    gate_w: &[f32],
    up_w: &[f32],
    down_w: &[f32],
    topk_ids: &[u32],
    topk_weights: &[f32],
    num_tokens: usize,
) -> Result<Vec<f32>> {
    config.validate()?;
    if num_tokens == 0 {
        if !x.is_empty() || !topk_ids.is_empty() || !topk_weights.is_empty() {
            hanzo_ml::bail!("cpu_indexed_moe_reference: non-empty slices for num_tokens == 0");
        }
        return Ok(Vec::new());
    }

    let gate = cpu_indexed_moe_gemv_reference(
        x,
        gate_w,
        topk_ids,
        num_tokens,
        config.num_experts,
        config.top_k,
        config.intermediate_dim,
        config.hidden_dim,
        false,
    )?;
    let up = cpu_indexed_moe_gemv_reference(
        x,
        up_w,
        topk_ids,
        num_tokens,
        config.num_experts,
        config.top_k,
        config.intermediate_dim,
        config.hidden_dim,
        false,
    )?;
    let hidden: Vec<f32> = gate
        .iter()
        .zip(up.iter())
        .map(|(&g, &u)| swiglu_elem_f32(g, u, config.swiglu_limit))
        .collect();
    let down = cpu_indexed_moe_gemv_reference(
        &hidden,
        down_w,
        topk_ids,
        num_tokens,
        config.num_experts,
        config.top_k,
        config.hidden_dim,
        config.intermediate_dim,
        true,
    )?;
    cpu_indexed_moe_swiglu_combine_reference(
        &down,
        &down,
        topk_weights,
        num_tokens,
        config.top_k,
        config.hidden_dim,
        false,
        config.swiglu_limit,
    )
}

/// CPU reference for `indexed_moe_q4_group64` matching the MSL fused affine dequant+dot formulation:
/// `acc += scale * sum(x * q) + bias * sum(x)` per 64-element group.
#[allow(clippy::too_many_arguments)]
pub fn cpu_indexed_moe_q4_g64_gemv_reference(
    x: &[f32],
    w_q: &[u32],
    scales: &[f32],
    biases: &[f32],
    topk_ids: &[u32],
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    out_dim: usize,
    in_dim: usize,
    input_per_route: bool,
) -> Result<Vec<f32>> {
    if !in_dim.is_multiple_of(METAL_INDEXED_MOE_Q4_GROUP_SIZE) {
        hanzo_ml::bail!(
            "cpu_indexed_moe_q4_g64_gemv_reference: in_dim ({in_dim}) must be a multiple of {}",
            METAL_INDEXED_MOE_Q4_GROUP_SIZE
        );
    }
    let num_groups = in_dim / METAL_INDEXED_MOE_Q4_GROUP_SIZE;
    let packed_words = in_dim / METAL_INDEXED_MOE_Q4_PER_U32;
    let expected_x = if input_per_route {
        num_tokens * top_k * in_dim
    } else {
        num_tokens * in_dim
    };
    let rows = num_experts * out_dim;
    if x.len() != expected_x
        || w_q.len() != rows * packed_words
        || scales.len() != rows * num_groups
        || biases.len() != rows * num_groups
        || topk_ids.len() != num_tokens * top_k
    {
        hanzo_ml::bail!("cpu_indexed_moe_q4_g64_gemv_reference: buffer length mismatch");
    }

    let mut out = vec![0.0f32; num_tokens * top_k * out_dim];
    for tok in 0..num_tokens {
        for slot in 0..top_k {
            let route_idx = tok * top_k + slot;
            let expert_id = topk_ids[route_idx] as usize;
            let out_slice = &mut out[route_idx * out_dim..(route_idx + 1) * out_dim];
            if expert_id >= num_experts {
                out_slice.fill(0.0);
                continue;
            }
            let x_row = if input_per_route {
                &x[route_idx * in_dim..(route_idx + 1) * in_dim]
            } else {
                &x[tok * in_dim..(tok + 1) * in_dim]
            };

            for (n, out_val) in out_slice.iter_mut().enumerate() {
                let expert_row = expert_id * out_dim + n;
                let w_row = &w_q[expert_row * packed_words..(expert_row + 1) * packed_words];
                let s_row = &scales[expert_row * num_groups..(expert_row + 1) * num_groups];
                let b_row = &biases[expert_row * num_groups..(expert_row + 1) * num_groups];

                let mut acc = 0.0f32;
                for g in 0..num_groups {
                    let sc = s_row[g];
                    let bi = b_row[g];
                    for word_in_group in 0..8usize {
                        let packed = w_row[g * 8 + word_in_group];
                        let x_base = g * METAL_INDEXED_MOE_Q4_GROUP_SIZE + word_in_group * 8;
                        let mut qdot = 0.0f32;
                        let mut xsum = 0.0f32;
                        for nib in 0..8usize {
                            let xv = x_row[x_base + nib];
                            let q = (packed >> (nib * 4)) & 0xFu32;
                            #[allow(clippy::cast_precision_loss)]
                            {
                                qdot = xv.mul_add(q as f32, qdot);
                            }
                            xsum += xv;
                        }
                        acc = sc.mul_add(qdot, bi.mul_add(xsum, acc));
                    }
                }
                *out_val = acc;
            }
        }
    }
    Ok(out)
}

/// Full end-to-end CPU reference for MLX affine 4-bit (`group_size = 64`) indexed sparse MoE,
/// mirroring [`MetalIndexedMoeDispatch::try_forward_q4_group64`] stage-for-stage.
#[allow(clippy::too_many_arguments)]
pub fn cpu_indexed_moe_q4_g64_reference(
    config: &MetalIndexedMoeConfig,
    x: &[f32],
    gate_q: (&[u32], &[f32], &[f32]),
    up_q: (&[u32], &[f32], &[f32]),
    down_q: (&[u32], &[f32], &[f32]),
    topk_ids: &[u32],
    topk_weights: &[f32],
    num_tokens: usize,
) -> Result<Vec<f32>> {
    config.validate_q4()?;
    if num_tokens == 0 {
        if !x.is_empty() || !topk_ids.is_empty() || !topk_weights.is_empty() {
            hanzo_ml::bail!(
                "cpu_indexed_moe_q4_g64_reference: non-empty slices for num_tokens == 0"
            );
        }
        return Ok(Vec::new());
    }

    let gate = cpu_indexed_moe_q4_g64_gemv_reference(
        x,
        gate_q.0,
        gate_q.1,
        gate_q.2,
        topk_ids,
        num_tokens,
        config.num_experts,
        config.top_k,
        config.intermediate_dim,
        config.hidden_dim,
        false,
    )?;
    let up = cpu_indexed_moe_q4_g64_gemv_reference(
        x,
        up_q.0,
        up_q.1,
        up_q.2,
        topk_ids,
        num_tokens,
        config.num_experts,
        config.top_k,
        config.intermediate_dim,
        config.hidden_dim,
        false,
    )?;
    let hidden: Vec<f32> = gate
        .iter()
        .zip(up.iter())
        .map(|(&g, &u)| swiglu_elem_f32(g, u, config.swiglu_limit))
        .collect();
    let down = cpu_indexed_moe_q4_g64_gemv_reference(
        &hidden,
        down_q.0,
        down_q.1,
        down_q.2,
        topk_ids,
        num_tokens,
        config.num_experts,
        config.top_k,
        config.hidden_dim,
        config.intermediate_dim,
        true,
    )?;
    cpu_indexed_moe_swiglu_combine_reference(
        &down,
        &down,
        topk_weights,
        num_tokens,
        config.top_k,
        config.hidden_dim,
        false,
        config.swiglu_limit,
    )
}
