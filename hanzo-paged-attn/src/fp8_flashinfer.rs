//! Native FP8 (`F8E4M3`) KV-cache contract, architecture gating, and CPU reference oracle
//! for the FlashInfer paged-attention path (`reshape_and_cache`, `gather`, `decode`, `prefill`).
//!
//! This module is always compiled (including CPU-only builds) so that:
//! - Dispatch policy (`sm_89+`, head dims `{64, 128, 256}`, `BF16/F16` Q + `F8E4M3/U8` KV,
//!   HND/NHD 4D layout validation) has a single source of truth shared with `hanzo-engine`.
//! - Exact `F8E4M3` `__NV_SATFINITE` quantization / dequantization and `k_scale` / `v_scale`
//!   attention factoring can be verified on CPU against the Standard `reshape_and_cache` semantics.

use float8::F8E4M3;
use hanzo_ml::DType;

/// Minimum CUDA SM compute capability (`major * 10 + minor`) for native FlashInfer FP8 KV cache
/// (Ada `sm_89`, Hopper `sm_90a`, Blackwell `sm_100a`/`sm_120a`/`sm_121a`).
pub const FLASHINFER_FP8_MIN_SM: u32 = 89;

/// Head dimensions instantiated in `flashinfer_fp8.cu` for both decode and causal prefill
/// (covering Zen 6 / 7 / 8 architectures).
pub const FLASHINFER_FP8_SUPPORTED_HEAD_SIZES: &[usize] = &[64, 128, 256];

/// GQA group sizes (`num_qo_heads / num_kv_heads`) instantiated in FlashInfer decode.
pub const FLASHINFER_FP8_DECODE_GROUP_SIZES: &[usize] = &[1, 2, 3, 4, 6, 8];

/// Maximum finite magnitude representable in IEEE/OCP FP8 E4M3FN (`0b0_1111_110` = 448.0).
pub const FP8_E4M3_MAX: f32 = 448.0;

/// Paged KV cache layout matching FlashInfer's `flashinfer::QKVLayout` enum discriminants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum FlashInferKvLayout {
    /// `[num_blocks, block_size, num_kv_heads, head_size]` (`flashinfer::QKVLayout::kNHD = 0`).
    Nhd = 0,
    /// `[num_blocks, num_kv_heads, block_size, head_size]` (`flashinfer::QKVLayout::kHND = 1`).
    Hnd = 1,
}

impl FlashInferKvLayout {
    #[inline]
    pub const fn code(self) -> u32 {
        self as u32
    }

    /// Flat element offset into a contiguous 4D FlashInfer KV cache buffer.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub const fn cache_index(
        self,
        block_idx: usize,
        head_idx: usize,
        block_offset: usize,
        dim_idx: usize,
        num_heads: usize,
        block_size: usize,
        head_size: usize,
    ) -> usize {
        match self {
            Self::Nhd => {
                ((block_idx * block_size + block_offset) * num_heads + head_idx) * head_size
                    + dim_idx
            }
            Self::Hnd => {
                ((block_idx * num_heads + head_idx) * block_size + block_offset) * head_size
                    + dim_idx
            }
        }
    }

    /// Extract `(num_blocks, num_kv_heads, block_size, head_size)` from a 4D cache tensor shape.
    #[inline]
    pub const fn unpack_dims4(
        self,
        dims: (usize, usize, usize, usize),
    ) -> (usize, usize, usize, usize) {
        match self {
            Self::Nhd => (dims.0, dims.2, dims.1, dims.3),
            Self::Hnd => (dims.0, dims.1, dims.2, dims.3),
        }
    }
}

/// Returns `true` if `dtype` is a valid 1-byte FP8 E4M3 KV cache storage dtype (`F8E4M3` or raw `U8`).
#[inline]
pub const fn is_flashinfer_fp8_kv_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::F8E4M3 | DType::U8)
}

/// Returns `true` if `dtype` is a valid query/output dtype for FlashInfer FP8 KV kernels.
#[inline]
pub const fn is_flashinfer_fp8_q_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::F16 | DType::BF16)
}

/// Returns `true` when the runtime CUDA compute capability (`major * 10 + minor`) supports
/// native FlashInfer FP8 KV execution (`sm_89+`).
#[inline]
pub const fn supports_flashinfer_fp8_arch(cuda_sm: Option<u32>) -> bool {
    match cuda_sm {
        Some(sm) => sm >= FLASHINFER_FP8_MIN_SM,
        None => false,
    }
}

/// Returns `true` when `head_size` is instantiated for native FlashInfer FP8 KV decode & prefill.
#[inline]
pub fn supports_flashinfer_fp8_head_size(head_size: usize) -> bool {
    FLASHINFER_FP8_SUPPORTED_HEAD_SIZES.contains(&head_size)
}

/// Validates that `key_dims` and `value_dims` are identical 4D FlashInfer layouts with a supported
/// FP8 head dimension (the trailing dimension is `head_size` for both HND and NHD).
#[inline]
pub fn supports_flashinfer_fp8_cache_shape(key_dims: &[usize], value_dims: &[usize]) -> bool {
    key_dims.len() == 4 && key_dims == value_dims && supports_flashinfer_fp8_head_size(key_dims[3])
}

/// Quantize a single `f32` value into FP8 E4M3FN with `scale`, matching CUDA's
/// `__nv_cvt_float_to_fp8(x / scale, __NV_SATFINITE, __NV_E4M3)` used by `reshape_and_cache`
/// and `reshape_and_cache_flashinfer_fp8`:
/// - `NaN` maps to canonical E4M3 `NaN`.
/// - Finite and infinite values outside `[-448.0, +448.0]` saturate to `±448.0`.
/// - Values in range round to nearest even (IEEE 754 RN).
#[inline]
pub fn quantize_f32_to_e4m3_satfinite(x: f32, scale: f32) -> F8E4M3 {
    let scaled = x / scale;
    if scaled.is_nan() {
        return F8E4M3::NAN;
    }
    let clamped = scaled.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX);
    F8E4M3::from_f32(clamped)
}

/// Dequantize a single FP8 E4M3FN code with `scale`, matching CUDA's
/// `__half2float(__nv_cvt_fp8_to_halfraw(code, __NV_E4M3)) * scale`.
#[inline]
pub fn dequantize_e4m3_to_f32(code: F8E4M3, scale: f32) -> f32 {
    code.to_f32() * scale
}

/// CPU reference implementation of `reshape_and_cache_flashinfer_fp8` for both HND and NHD layouts.
///
/// Writes `key`/`value` (`[num_tokens, num_heads, head_size]`) quantized to `F8E4M3` using
/// `k_scale`/`v_scale` into `key_cache`/`value_cache` at positions specified by `slot_mapping`
/// (negative slots are padding and skipped).
#[allow(clippy::too_many_arguments)]
pub fn reshape_and_cache_flashinfer_fp8_cpu(
    key: &[f32],
    value: &[f32],
    key_cache: &mut [u8],
    value_cache: &mut [u8],
    slot_mapping: &[i64],
    num_heads: usize,
    head_size: usize,
    block_size: usize,
    layout: FlashInferKvLayout,
    k_scale: f32,
    v_scale: f32,
) {
    let n = num_heads * head_size;
    for (token_idx, &slot) in slot_mapping.iter().enumerate() {
        if slot < 0 {
            continue;
        }
        let slot = slot as usize;
        let block_idx = slot / block_size;
        let block_offset = slot % block_size;
        let src_base = token_idx * n;
        for i in 0..n {
            let head_idx = i / head_size;
            let dim_idx = i % head_size;
            let dst_idx = layout.cache_index(
                block_idx,
                head_idx,
                block_offset,
                dim_idx,
                num_heads,
                block_size,
                head_size,
            );
            key_cache[dst_idx] =
                quantize_f32_to_e4m3_satfinite(key[src_base + i], k_scale).to_bits();
            value_cache[dst_idx] =
                quantize_f32_to_e4m3_satfinite(value[src_base + i], v_scale).to_bits();
        }
    }
}

/// CPU reference implementation of Standard `reshape_and_cache` (`[num_blocks, num_heads,
/// head_size/x, block_size, x]` for K and `[num_blocks, num_heads, head_size, block_size]` for V)
/// for verifying exact FP8 quantization parity against [`reshape_and_cache_flashinfer_fp8_cpu`].
#[allow(clippy::too_many_arguments)]
pub fn reshape_and_cache_standard_fp8_cpu(
    key: &[f32],
    value: &[f32],
    key_cache: &mut [u8],
    value_cache: &mut [u8],
    slot_mapping: &[i64],
    num_heads: usize,
    head_size: usize,
    block_size: usize,
    x: usize,
    k_scale: f32,
    v_scale: f32,
) {
    let n = num_heads * head_size;
    for (token_idx, &slot) in slot_mapping.iter().enumerate() {
        if slot < 0 {
            continue;
        }
        let slot = slot as usize;
        let block_idx = slot / block_size;
        let block_offset = slot % block_size;
        let src_base = token_idx * n;
        for i in 0..n {
            let head_idx = i / head_size;
            let head_offset = i % head_size;
            let x_idx = head_offset / x;
            let x_offset = head_offset % x;
            let tgt_k = block_idx * num_heads * (head_size / x) * block_size * x
                + head_idx * (head_size / x) * block_size * x
                + x_idx * block_size * x
                + block_offset * x
                + x_offset;
            let tgt_v = block_idx * num_heads * head_size * block_size
                + head_idx * head_size * block_size
                + head_offset * block_size
                + block_offset;
            key_cache[tgt_k] = quantize_f32_to_e4m3_satfinite(key[src_base + i], k_scale).to_bits();
            value_cache[tgt_v] =
                quantize_f32_to_e4m3_satfinite(value[src_base + i], v_scale).to_bits();
        }
    }
}

/// CPU reference implementation of `gather_kv_cache_flashinfer_fp8` for both HND and NHD layouts.
#[allow(clippy::too_many_arguments)]
pub fn gather_kv_cache_flashinfer_fp8_cpu(
    key_cache: &[u8],
    value_cache: &[u8],
    block_table: &[i32],
    block_table_stride: usize,
    cu_seq_lens: &[i32],
    num_kv_heads: usize,
    head_size: usize,
    block_size: usize,
    layout: FlashInferKvLayout,
    k_scale: f32,
    v_scale: f32,
) -> (Vec<f32>, Vec<f32>) {
    let num_seqs = cu_seq_lens.len().saturating_sub(1);
    let num_tokens = *cu_seq_lens.last().unwrap_or(&0) as usize;
    let n = num_kv_heads * head_size;
    let mut k_out = vec![0.0f32; num_tokens * n];
    let mut v_out = vec![0.0f32; num_tokens * n];

    for seq_id in 0..num_seqs {
        let start = cu_seq_lens[seq_id] as usize;
        let end = cu_seq_lens[seq_id + 1] as usize;
        for token_id in start..end {
            let seq_offset = token_id - start;
            let table_idx = seq_offset / block_size;
            let slot = seq_offset % block_size;
            let block_idx = block_table[seq_id * block_table_stride + table_idx] as usize;
            let out_base = token_id * n;
            for i in 0..n {
                let head_idx = i / head_size;
                let dim_idx = i % head_size;
                let cache_idx = layout.cache_index(
                    block_idx,
                    head_idx,
                    slot,
                    dim_idx,
                    num_kv_heads,
                    block_size,
                    head_size,
                );
                k_out[out_base + i] =
                    dequantize_e4m3_to_f32(F8E4M3::from_bits(key_cache[cache_idx]), k_scale);
                v_out[out_base + i] =
                    dequantize_e4m3_to_f32(F8E4M3::from_bits(value_cache[cache_idx]), v_scale);
            }
        }
    }

    (k_out, v_out)
}

/// Reference FlashInfer `ScaledDefaultAttention` computation over raw FP8 KV codes using
/// factored `k_scale` (folded into `effective_sm_scale = sm_scale * k_scale`) and `v_scale`
/// (applied post-softmax in `OutputTransform`), matching `flashinfer_fp8.cu` exactly.
///
/// Supports both single-token decode (`causal = false`, `q_len = 1`) and causal prefill
/// (`causal = true`), with optional `window_left` and `logits_soft_cap`.
#[allow(clippy::too_many_arguments)]
pub fn flashinfer_fp8_attention_factored_cpu(
    q: &[f32],    // [q_len, num_qo_heads, head_size]
    k_fp8: &[u8], // [kv_len, num_kv_heads, head_size] (raw F8E4M3 bytes)
    v_fp8: &[u8], // [kv_len, num_kv_heads, head_size] (raw F8E4M3 bytes)
    q_len: usize,
    kv_len: usize,
    num_qo_heads: usize,
    num_kv_heads: usize,
    head_size: usize,
    sm_scale: f32,
    k_scale: f32,
    v_scale: f32,
    causal: bool,
    window_left: Option<usize>,
    logits_soft_cap: Option<f32>,
) -> Vec<f32> {
    let group_size = num_qo_heads / num_kv_heads;
    let effective_sm_scale = sm_scale * k_scale;
    let softcap = logits_soft_cap.filter(|&c| c > 0.0);
    let mut out = vec![0.0f32; q_len * num_qo_heads * head_size];

    for qi in 0..q_len {
        for qh in 0..num_qo_heads {
            let kvh = qh / group_size;
            let q_base = (qi * num_qo_heads + qh) * head_size;
            let mut logits = vec![f32::NEG_INFINITY; kv_len];
            let mut max_logit = f32::NEG_INFINITY;

            for ki in 0..kv_len {
                if causal && ki + q_len > kv_len + qi {
                    continue;
                }
                if let Some(w) = window_left {
                    if ki + q_len + w < kv_len + qi {
                        continue;
                    }
                }
                let k_base = (ki * num_kv_heads + kvh) * head_size;
                let mut dot = 0.0f32;
                for d in 0..head_size {
                    let kf = F8E4M3::from_bits(k_fp8[k_base + d]).to_f32();
                    dot += q[q_base + d] * kf;
                }
                let logit = match softcap {
                    Some(cap) => cap * (dot * (effective_sm_scale / cap)).tanh(),
                    None => dot * effective_sm_scale,
                };
                logits[ki] = logit;
                if logit > max_logit {
                    max_logit = logit;
                }
            }

            if !max_logit.is_finite() {
                continue;
            }
            let mut sum_exp = 0.0f32;
            let mut weights = vec![0.0f32; kv_len];
            for ki in 0..kv_len {
                if logits[ki].is_finite() {
                    let w = (logits[ki] - max_logit).exp();
                    weights[ki] = w;
                    sum_exp += w;
                }
            }
            let inv_d = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
            let out_base = q_base;
            for d in 0..head_size {
                let mut acc = 0.0f32;
                for ki in 0..kv_len {
                    if weights[ki] > 0.0 {
                        let v_base = (ki * num_kv_heads + kvh) * head_size;
                        let vf = F8E4M3::from_bits(v_fp8[v_base + d]).to_f32();
                        acc += weights[ki] * vf;
                    }
                }
                out[out_base + d] = acc * inv_d * v_scale;
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e4m3_satfinite_clamping_and_roundtrip_match_reshape_and_cache() {
        // Finite clamping matches CUDA __nv_cvt_float_to_fp8(..., __NV_SATFINITE, __NV_E4M3).
        assert_eq!(quantize_f32_to_e4m3_satfinite(1000.0, 1.0).to_f32(), 448.0);
        assert_eq!(
            quantize_f32_to_e4m3_satfinite(-1000.0, 1.0).to_f32(),
            -448.0
        );
        assert_eq!(
            quantize_f32_to_e4m3_satfinite(f32::INFINITY, 1.0).to_f32(),
            448.0
        );
        assert_eq!(
            quantize_f32_to_e4m3_satfinite(f32::NEG_INFINITY, 1.0).to_f32(),
            -448.0
        );
        assert!(quantize_f32_to_e4m3_satfinite(f32::NAN, 1.0).is_nan());
        assert_eq!(quantize_f32_to_e4m3_satfinite(0.0, 2.5).to_f32(), 0.0);

        // Scaled roundtrip: values well within E4M3 dynamic range preserve exact powers/fractions.
        let scale = 0.125f32;
        for &val in &[-12.0f32, -1.5, -0.25, 0.0, 0.25, 1.5, 12.0, 48.0] {
            let q = quantize_f32_to_e4m3_satfinite(val, scale);
            let dq = dequantize_e4m3_to_f32(q, scale);
            assert!(
                (dq - val).abs() <= 1e-6,
                "exact E4M3 value {val} (scale={scale}) roundtripped to {dq}"
            );
        }
    }

    #[test]
    fn reshape_and_cache_flashinfer_fp8_matches_standard_bit_for_bit() {
        let num_blocks = 4;
        let num_heads = 2;
        let block_size = 8;
        let head_size = 64;
        let x = 16; // 16 / sizeof(F8E4M3)
        let num_tokens = 6;
        let k_scale = 0.0375f32;
        let v_scale = 0.0625f32;

        // Include a negative padding slot (-1) to verify padding tokens are skipped identically.
        let slot_mapping: Vec<i64> = vec![0, 9, -1, 17, 25, 3];
        let mut key = vec![0.0f32; num_tokens * num_heads * head_size];
        let mut value = vec![0.0f32; num_tokens * num_heads * head_size];
        for i in 0..key.len() {
            let phase = (i as f32) * 0.173;
            key[i] = phase.sin() * 20.0; // exercises overflow clamping at scale=0.0375 (>16.8)
            value[i] = phase.cos() * 15.0;
        }

        let cache_elems = num_blocks * num_heads * block_size * head_size;
        let mut std_k = vec![0xAAu8; cache_elems];
        let mut std_v = vec![0x55u8; cache_elems];
        reshape_and_cache_standard_fp8_cpu(
            &key,
            &value,
            &mut std_k,
            &mut std_v,
            &slot_mapping,
            num_heads,
            head_size,
            block_size,
            x,
            k_scale,
            v_scale,
        );

        for layout in [FlashInferKvLayout::Hnd, FlashInferKvLayout::Nhd] {
            let mut fi_k = vec![0xAAu8; cache_elems];
            let mut fi_v = vec![0x55u8; cache_elems];
            reshape_and_cache_flashinfer_fp8_cpu(
                &key,
                &value,
                &mut fi_k,
                &mut fi_v,
                &slot_mapping,
                num_heads,
                head_size,
                block_size,
                layout,
                k_scale,
                v_scale,
            );

            // Every written slot must contain bit-identical E4M3 bytes to Standard reshape_and_cache.
            for &slot in &slot_mapping {
                if slot < 0 {
                    continue;
                }
                let slot = slot as usize;
                let block_idx = slot / block_size;
                let block_offset = slot % block_size;
                for h in 0..num_heads {
                    for d in 0..head_size {
                        let fi_idx = layout.cache_index(
                            block_idx,
                            h,
                            block_offset,
                            d,
                            num_heads,
                            block_size,
                            head_size,
                        );
                        let std_k_idx = block_idx * num_heads * (head_size / x) * block_size * x
                            + h * (head_size / x) * block_size * x
                            + (d / x) * block_size * x
                            + block_offset * x
                            + (d % x);
                        let std_v_idx = block_idx * num_heads * head_size * block_size
                            + h * head_size * block_size
                            + d * block_size
                            + block_offset;
                        assert_eq!(
                            fi_k[fi_idx], std_k[std_k_idx],
                            "K byte mismatch for layout={layout:?} slot={slot} h={h} d={d}"
                        );
                        assert_eq!(
                            fi_v[fi_idx], std_v[std_v_idx],
                            "V byte mismatch for layout={layout:?} slot={slot} h={h} d={d}"
                        );
                    }
                }
            }

            // Verify gather dequantizes back to exact quantized values for contiguous logical blocks.
            let block_table = [0i32, 1, 2, 3];
            let cu_seq_lens = [0i32, 1];
            let (gk, gv) = gather_kv_cache_flashinfer_fp8_cpu(
                &fi_k,
                &fi_v,
                &block_table,
                4,
                &cu_seq_lens,
                num_heads,
                head_size,
                block_size,
                layout,
                k_scale,
                v_scale,
            );
            for i in 0..(num_heads * head_size) {
                let expected_k = dequantize_e4m3_to_f32(
                    quantize_f32_to_e4m3_satfinite(key[i], k_scale),
                    k_scale,
                );
                let expected_v = dequantize_e4m3_to_f32(
                    quantize_f32_to_e4m3_satfinite(value[i], v_scale),
                    v_scale,
                );
                assert_eq!(gk[i].to_bits(), expected_k.to_bits());
                assert_eq!(gv[i].to_bits(), expected_v.to_bits());
            }
        }
    }

    #[test]
    fn factored_k_v_scale_attention_matches_explicit_dequant_for_zen_head_dims() {
        let k_scale = 0.045f32;
        let v_scale = 0.0825f32;
        let num_qo_heads = 4;
        let num_kv_heads = 2;
        let kv_len = 12;

        for &head_size in FLASHINFER_FP8_SUPPORTED_HEAD_SIZES {
            let sm_scale = 1.0f32 / (head_size as f32).sqrt();
            let mut k_raw = vec![0.0f32; kv_len * num_kv_heads * head_size];
            let mut v_raw = vec![0.0f32; kv_len * num_kv_heads * head_size];
            let mut k_fp8 = vec![0u8; k_raw.len()];
            let mut v_fp8 = vec![0u8; v_raw.len()];
            let mut k_dequant = vec![0.0f32; k_raw.len()];
            let mut v_dequant = vec![0.0f32; v_raw.len()];

            for i in 0..k_raw.len() {
                k_raw[i] = ((i as f32) * 0.213).sin() * 6.0;
                v_raw[i] = ((i as f32) * 0.137).cos() * 8.0;
                let kq = quantize_f32_to_e4m3_satfinite(k_raw[i], k_scale);
                let vq = quantize_f32_to_e4m3_satfinite(v_raw[i], v_scale);
                k_fp8[i] = kq.to_bits();
                v_fp8[i] = vq.to_bits();
                k_dequant[i] = dequantize_e4m3_to_f32(kq, k_scale);
                v_dequant[i] = dequantize_e4m3_to_f32(vq, v_scale);
            }

            // Test both decode (q_len=1, causal=false) and causal prefill (q_len=4, causal=true),
            // with and without logits softcap + sliding window.
            for &(q_len, causal, window, softcap) in &[
                (1usize, false, None, None),
                (1, false, Some(6), Some(30.0f32)),
                (4, true, None, None),
                (4, true, Some(5), Some(50.0f32)),
            ] {
                let mut q = vec![0.0f32; q_len * num_qo_heads * head_size];
                for (i, slot) in q.iter_mut().enumerate() {
                    *slot = ((i as f32) * 0.311).sin() * 1.5;
                }

                // Factored FlashInfer formulation (sm_scale * k_scale, output * v_scale).
                let out_factored = flashinfer_fp8_attention_factored_cpu(
                    &q,
                    &k_fp8,
                    &v_fp8,
                    q_len,
                    kv_len,
                    num_qo_heads,
                    num_kv_heads,
                    head_size,
                    sm_scale,
                    k_scale,
                    v_scale,
                    causal,
                    window,
                    softcap,
                );

                // Explicit dequantization reference (Q @ (K_fp8 * k_scale)^T, softmax @ (V_fp8 * v_scale)).
                let mut out_explicit = vec![0.0f32; q.len()];
                let group_size = num_qo_heads / num_kv_heads;
                for qi in 0..q_len {
                    for qh in 0..num_qo_heads {
                        let kvh = qh / group_size;
                        let q_base = (qi * num_qo_heads + qh) * head_size;
                        let mut logits = vec![f32::NEG_INFINITY; kv_len];
                        let mut m = f32::NEG_INFINITY;
                        for ki in 0..kv_len {
                            if causal && ki + q_len > kv_len + qi {
                                continue;
                            }
                            if let Some(w) = window {
                                if ki + q_len + w < kv_len + qi {
                                    continue;
                                }
                            }
                            let k_base = (ki * num_kv_heads + kvh) * head_size;
                            let mut dot = 0.0f32;
                            for d in 0..head_size {
                                dot += q[q_base + d] * k_dequant[k_base + d];
                            }
                            let logit = match softcap {
                                Some(cap) => cap * (dot * sm_scale / cap).tanh(),
                                None => dot * sm_scale,
                            };
                            logits[ki] = logit;
                            m = m.max(logit);
                        }
                        let mut d_sum = 0.0f32;
                        let mut probs = vec![0.0f32; kv_len];
                        for ki in 0..kv_len {
                            if logits[ki].is_finite() {
                                probs[ki] = (logits[ki] - m).exp();
                                d_sum += probs[ki];
                            }
                        }
                        for d in 0..head_size {
                            let mut acc = 0.0f32;
                            for ki in 0..kv_len {
                                if probs[ki] > 0.0 {
                                    let v_base = (ki * num_kv_heads + kvh) * head_size;
                                    acc += (probs[ki] / d_sum) * v_dequant[v_base + d];
                                }
                            }
                            out_explicit[q_base + d] = acc;
                        }
                    }
                }

                let max_err = out_factored
                    .iter()
                    .zip(&out_explicit)
                    .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
                assert!(
                    max_err < 5e-5,
                    "head_size={head_size} q_len={q_len} causal={causal} window={window:?} softcap={softcap:?}: max_err={max_err}"
                );
            }
        }
    }

    #[test]
    fn arch_and_shape_helpers_gate_sm89_plus_and_supported_head_dims() {
        assert!(!supports_flashinfer_fp8_arch(None));
        assert!(!supports_flashinfer_fp8_arch(Some(75)));
        assert!(!supports_flashinfer_fp8_arch(Some(80)));
        assert!(!supports_flashinfer_fp8_arch(Some(86)));
        assert!(supports_flashinfer_fp8_arch(Some(89)));
        assert!(supports_flashinfer_fp8_arch(Some(90)));
        assert!(supports_flashinfer_fp8_arch(Some(100)));
        assert!(supports_flashinfer_fp8_arch(Some(120)));
        assert!(supports_flashinfer_fp8_arch(Some(121)));

        for hd in [64usize, 128, 256] {
            assert!(supports_flashinfer_fp8_cache_shape(
                &[4, 2, 16, hd],
                &[4, 2, 16, hd]
            ));
        }
        assert!(!supports_flashinfer_fp8_cache_shape(
            &[4, 2, 16, 512],
            &[4, 2, 16, 512]
        ));
        assert!(!supports_flashinfer_fp8_cache_shape(
            &[4, 2, 4, 16, 16],
            &[4, 2, 64, 16]
        ));
    }
}
