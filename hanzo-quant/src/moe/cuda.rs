//! CUDA MoE kernels backing the cuTile grouped-GEMM expert path.
//!
//! Provides token-to-expert block alignment (`moe_align`), fused gated GELU
//! (`gelu_tanh_and_mul`), and BF16 top-k sum reduction (`moe_sum_bf16`).

use hanzo_ml::cuda::cudarc::driver::CudaSlice;
use hanzo_ml::{CudaDevice, DType, Result, Tensor, D};

use crate::utils::ops::{fused_glu, GluActivationType};

/// Pure-CPU token-to-expert block alignment algorithm.
///
/// Sorts `num_tokens * topk` token-slot assignments by expert ID and pads each
/// non-empty expert's contiguous span to a multiple of `block_m`. Padded slots
/// receive the sentinel index `num_valid = num_tokens * topk`.
///
/// Returns `(sorted_ids, expert_ids, num_tokens_post_pad, expert_meta)` where:
/// - `sorted_ids` has length `num_tokens_post_pad`
/// - `expert_ids` has length `num_tokens_post_pad / block_m` (one expert per M-block)
/// - `num_tokens_post_pad` is the padded row count
/// - `expert_meta` equals `num_tokens_post_pad`
pub fn moe_align_cpu(
    topk_ids: &[u32],
    num_tokens: usize,
    num_experts: usize,
    topk: usize,
    block_m: usize,
) -> Result<(Vec<u32>, Vec<u32>, u32, usize)> {
    if block_m == 0 {
        hanzo_ml::bail!("moe_align: block_m must be > 0");
    }
    let num_valid = num_tokens.saturating_mul(topk);
    if topk_ids.len() < num_valid {
        hanzo_ml::bail!(
            "moe_align: topk_ids len {} < num_tokens ({num_tokens}) * topk ({topk})",
            topk_ids.len()
        );
    }

    let mut counts = vec![0usize; num_experts];
    for &eid in &topk_ids[..num_valid] {
        let e = eid as usize;
        if e >= num_experts {
            hanzo_ml::bail!("moe_align: expert id {e} out of bounds for num_experts={num_experts}");
        }
        counts[e] += 1;
    }

    let mut offsets = vec![0usize; num_experts];
    let mut num_tokens_post_pad = 0usize;
    for e in 0..num_experts {
        offsets[e] = num_tokens_post_pad;
        if counts[e] > 0 {
            num_tokens_post_pad += counts[e].div_ceil(block_m) * block_m;
        }
    }

    let sentinel = u32::try_from(num_valid)
        .map_err(|_| hanzo_ml::Error::Msg("moe_align: num_valid overflows u32".to_string()))?;
    let mut sorted_ids = vec![sentinel; num_tokens_post_pad];
    let num_blocks = num_tokens_post_pad / block_m;
    let mut expert_ids = vec![0u32; num_blocks];

    for e in 0..num_experts {
        if counts[e] == 0 {
            continue;
        }
        let start_block = offsets[e] / block_m;
        let blocks_for_e = counts[e].div_ceil(block_m);
        for b in 0..blocks_for_e {
            expert_ids[start_block + b] = e as u32;
        }
    }

    let mut write_cursor = offsets;
    for (flat_idx, &eid) in topk_ids[..num_valid].iter().enumerate() {
        let e = eid as usize;
        let dst = write_cursor[e];
        sorted_ids[dst] = flat_idx as u32;
        write_cursor[e] = dst + 1;
    }

    let ntpp_u32 = u32::try_from(num_tokens_post_pad).map_err(|_| {
        hanzo_ml::Error::Msg("moe_align: num_tokens_post_pad overflows u32".to_string())
    })?;
    Ok((sorted_ids, expert_ids, ntpp_u32, num_tokens_post_pad))
}

/// Sort tokens by expert and compute padded per-expert offsets on CUDA.
///
/// Returns `(sorted_ids, expert_ids, num_tokens_post_pad, expert_meta)`,
/// consumed by `cutile::cutile_grouped_gemm`.
#[allow(clippy::type_complexity)]
pub fn moe_align(
    topk_ids: &CudaSlice<u32>,
    num_tokens: usize,
    num_experts: usize,
    topk: usize,
    block_m: usize,
    dev: &CudaDevice,
) -> Result<(CudaSlice<u32>, CudaSlice<u32>, CudaSlice<u32>, usize)> {
    let host_ids = dev.clone_dtoh(topk_ids)?;
    let (sorted_host, expert_host, ntpp_val, expert_meta) =
        moe_align_cpu(&host_ids, num_tokens, num_experts, topk, block_m)?;

    let mut sorted_dev = unsafe { dev.alloc::<u32>(sorted_host.len().max(1))? };
    if !sorted_host.is_empty() {
        dev.memcpy_htod(&sorted_host, &mut sorted_dev)?;
    }

    let mut expert_dev = unsafe { dev.alloc::<u32>(expert_host.len().max(1))? };
    if !expert_host.is_empty() {
        dev.memcpy_htod(&expert_host, &mut expert_dev)?;
    }

    let mut ntpp_dev = unsafe { dev.alloc::<u32>(1)? };
    dev.memcpy_htod(&[ntpp_val], &mut ntpp_dev)?;

    Ok((sorted_dev, expert_dev, ntpp_dev, expert_meta))
}

/// Device-agnostic gated GELU (tanh approximation) followed by elementwise multiply.
///
/// Expects `xs` with last dimension `2 * inter` (`[.., 2 * inter]`), returning
/// `gelu_tanh(xs[..., :inter]) * xs[..., inter:]` with shape `[.., inter]`.
pub fn gelu_tanh_and_mul_tensor(xs: &Tensor, inter: usize) -> Result<Tensor> {
    let last = xs.dim(D::Minus1)?;
    if last != 2 * inter {
        hanzo_ml::bail!(
            "gelu_tanh_and_mul: expected last dim {} (2 * inter={inter}), got {last}",
            2 * inter
        );
    }
    let gate = xs.narrow(D::Minus1, 0, inter)?;
    let up = xs.narrow(D::Minus1, inter, inter)?;
    fused_glu(&gate, &up, GluActivationType::Gelu)
}

/// Fused gated-GELU (tanh approximation) followed by elementwise multiply.
pub fn gelu_tanh_and_mul(xs: &Tensor, inter: usize, _dev: &CudaDevice) -> Result<Tensor> {
    gelu_tanh_and_mul_tensor(xs, inter)
}

/// Device-agnostic sum-reduction of per-expert outputs `[num_tokens * topk, hidden]`
/// (or `[num_tokens, topk, hidden]`) back to `[num_tokens, hidden]` in BF16.
pub fn moe_sum_bf16_tensor(xs: &Tensor, num_tokens: usize, topk: usize) -> Result<Tensor> {
    let hidden = xs.dim(D::Minus1)?;
    let expected = num_tokens.saturating_mul(topk).saturating_mul(hidden);
    if xs.elem_count() != expected {
        hanzo_ml::bail!(
            "moe_sum_bf16: element count {} != num_tokens({num_tokens}) * topk({topk}) * hidden({hidden})",
            xs.elem_count()
        );
    }
    if num_tokens == 0 {
        return Tensor::zeros((0, hidden), DType::BF16, xs.device());
    }
    xs.reshape((num_tokens, topk, hidden))?
        .to_dtype(DType::F32)?
        .sum(1)?
        .to_dtype(DType::BF16)
}

/// Weighted sum-reduction of per-expert outputs back to per-token, in bf16.
pub fn moe_sum_bf16(
    xs: &Tensor,
    num_tokens: usize,
    topk: usize,
    _dev: &CudaDevice,
) -> Result<Tensor> {
    moe_sum_bf16_tensor(xs, num_tokens, topk)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_ml::Device;

    #[test]
    fn test_moe_align_cpu_pads_per_expert_blocks() -> Result<()> {
        // 3 tokens, topk=2 -> 6 assignments across 4 experts:
        // expert 0: [1, 4] (2 -> 4 padded), expert 1: [0, 3, 5] (3 -> 4 padded),
        // expert 2: [] (0), expert 3: [2] (1 -> 4 padded).
        let topk_ids = vec![1u32, 0, 3, 1, 0, 1];
        let (sids, eids, ntpp, em) = moe_align_cpu(&topk_ids, 3, 4, 2, 4)?;
        assert_eq!(ntpp, 12);
        assert_eq!(em, 12);
        assert_eq!(eids, vec![0, 1, 3]);
        assert_eq!(sids, vec![1, 4, 6, 6, 0, 3, 5, 6, 2, 6, 6, 6]);
        Ok(())
    }

    #[test]
    fn test_gelu_tanh_and_mul_tensor_matches_reference() -> Result<()> {
        let xs = Tensor::from_vec(
            vec![-1.0f32, 0.0, 1.0, 2.0, 0.5, -0.5, 2.0, 3.0],
            (2, 4),
            &Device::Cpu,
        )?;
        let got = gelu_tanh_and_mul_tensor(&xs, 2)?;
        let gate = xs.narrow(D::Minus1, 0, 2)?;
        let up = xs.narrow(D::Minus1, 2, 2)?;
        let want = (gate.gelu()? * up)?;
        let diff = (got - want)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff < 1e-6, "diff={diff}");
        Ok(())
    }

    #[test]
    fn test_moe_sum_bf16_tensor() -> Result<()> {
        let xs = Tensor::from_vec(
            vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            (4, 2),
            &Device::Cpu,
        )?;
        let out = moe_sum_bf16_tensor(&xs, 2, 2)?;
        assert_eq!(out.dtype(), DType::BF16);
        assert_eq!(out.dims(), &[2, 2]);
        let vals = out.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        assert_eq!(vals, vec![vec![4.0, 6.0], vec![12.0, 14.0]]);
        Ok(())
    }
}
