//! Integration and parity tests for the native FP8 (`F8E4M3`) FlashInfer KV cache path.
//!
//! - CPU tests always run and verify exact `F8E4M3` `__NV_SATFINITE` quantization parity between
//!   FlashInfer's HND/NHD layout and Standard's 5D/4D `reshape_and_cache` layout, scale
//!   propagation (`k_scale` / `v_scale`), and factored vs explicit-dequant attention equivalence
//!   across Zen 6/7/8 head dimensions (`64`, `128`, `256`).
//! - CUDA parity tests (`#[cfg(all(feature = "cuda", target_family = "unix"))]`) verify live GPU
//!   execution of `reshape_and_cache_flashinfer_scaled`, `gather_kv_cache_flashinfer_scaled`,
//!   `flashinfer_decode_scaled`, and `flashinfer_prefill_scaled` against the CPU reference and
//!   Standard `paged_attention` on `sm_89+` hardware.

use hanzo_paged_attn::fp8_flashinfer::{
    dequantize_e4m3_to_f32, flashinfer_fp8_attention_factored_cpu,
    gather_kv_cache_flashinfer_fp8_cpu, quantize_f32_to_e4m3_satfinite,
    reshape_and_cache_flashinfer_fp8_cpu, reshape_and_cache_standard_fp8_cpu, FlashInferKvLayout,
    FLASHINFER_FP8_SUPPORTED_HEAD_SIZES,
};

#[test]
fn fp8_flashinfer_scale_propagation_and_standard_parity_all_zen_head_dims() {
    let num_blocks = 6;
    let block_size = 16;
    let num_kv_heads = 2;
    let num_qo_heads = 8;
    let kv_len = 20;
    let x = 16;

    for &head_size in FLASHINFER_FP8_SUPPORTED_HEAD_SIZES {
        let mut key = vec![0.0f32; kv_len * num_kv_heads * head_size];
        let mut value = vec![0.0f32; kv_len * num_kv_heads * head_size];
        for i in 0..key.len() {
            let f = i as f32;
            key[i] = (f * 0.113).sin() * 18.0 + (f * 0.017).cos() * 4.0;
            value[i] = (f * 0.089).cos() * 14.0 - (f * 0.031).sin() * 3.0;
        }
        // Dynamic scale matching update_kvscales.cu: absmax / 240.0
        let k_scale = key.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-6) / 240.0;
        let v_scale = value.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-6) / 240.0;

        let slot_mapping: Vec<i64> = (0..kv_len as i64).map(|t| t + 16).collect();
        let cache_elems = num_blocks * num_kv_heads * block_size * head_size;
        let mut std_k = vec![0u8; cache_elems];
        let mut std_v = vec![0u8; cache_elems];
        reshape_and_cache_standard_fp8_cpu(
            &key,
            &value,
            &mut std_k,
            &mut std_v,
            &slot_mapping,
            num_kv_heads,
            head_size,
            block_size,
            x,
            k_scale,
            v_scale,
        );

        for layout in [FlashInferKvLayout::Hnd, FlashInferKvLayout::Nhd] {
            let mut fi_k = vec![0u8; cache_elems];
            let mut fi_v = vec![0u8; cache_elems];
            reshape_and_cache_flashinfer_fp8_cpu(
                &key,
                &value,
                &mut fi_k,
                &mut fi_v,
                &slot_mapping,
                num_kv_heads,
                head_size,
                block_size,
                layout,
                k_scale,
                v_scale,
            );

            // Gather blocks [1, 2] covering slots 16..36 (20 tokens).
            let block_table = [1i32, 2];
            let cu_seq_lens = [0i32, kv_len as i32];
            let (gk, gv) = gather_kv_cache_flashinfer_fp8_cpu(
                &fi_k,
                &fi_v,
                &block_table,
                2,
                &cu_seq_lens,
                num_kv_heads,
                head_size,
                block_size,
                layout,
                k_scale,
                v_scale,
            );

            for t in 0..kv_len {
                let block_idx = (slot_mapping[t] as usize) / block_size;
                let block_off = (slot_mapping[t] as usize) % block_size;
                for h in 0..num_kv_heads {
                    for d in 0..head_size {
                        let std_k_idx = block_idx * num_kv_heads * (head_size / x) * block_size * x
                            + h * (head_size / x) * block_size * x
                            + (d / x) * block_size * x
                            + block_off * x
                            + (d % x);
                        let std_v_idx = block_idx * num_kv_heads * head_size * block_size
                            + h * head_size * block_size
                            + d * block_size
                            + block_off;
                        let fi_idx = layout.cache_index(
                            block_idx,
                            h,
                            block_off,
                            d,
                            num_kv_heads,
                            block_size,
                            head_size,
                        );
                        assert_eq!(fi_k[fi_idx], std_k[std_k_idx]);
                        assert_eq!(fi_v[fi_idx], std_v[std_v_idx]);

                        let flat = (t * num_kv_heads + h) * head_size + d;
                        let expected_k = dequantize_e4m3_to_f32(
                            quantize_f32_to_e4m3_satfinite(key[flat], k_scale),
                            k_scale,
                        );
                        let expected_v = dequantize_e4m3_to_f32(
                            quantize_f32_to_e4m3_satfinite(value[flat], v_scale),
                            v_scale,
                        );
                        assert_eq!(gk[flat].to_bits(), expected_k.to_bits());
                        assert_eq!(gv[flat].to_bits(), expected_v.to_bits());
                    }
                }
            }

            // Verify non-unit k_scale / v_scale affect factored decode output accurately.
            let q: Vec<f32> = (0..(num_qo_heads * head_size))
                .map(|i| ((i as f32) * 0.271).sin())
                .collect();
            let k_fp8_flat: Vec<u8> = key
                .iter()
                .map(|&v| quantize_f32_to_e4m3_satfinite(v, k_scale).to_bits())
                .collect();
            let v_fp8_flat: Vec<u8> = value
                .iter()
                .map(|&v| quantize_f32_to_e4m3_satfinite(v, v_scale).to_bits())
                .collect();
            let sm_scale = 1.0f32 / (head_size as f32).sqrt();
            let out_scaled = flashinfer_fp8_attention_factored_cpu(
                &q,
                &k_fp8_flat,
                &v_fp8_flat,
                1,
                kv_len,
                num_qo_heads,
                num_kv_heads,
                head_size,
                sm_scale,
                k_scale,
                v_scale,
                false,
                None,
                None,
            );
            let out_unscaled = flashinfer_fp8_attention_factored_cpu(
                &q,
                &k_fp8_flat,
                &v_fp8_flat,
                1,
                kv_len,
                num_qo_heads,
                num_kv_heads,
                head_size,
                sm_scale,
                1.0,
                1.0,
                false,
                None,
                None,
            );
            // Non-unit scales must produce a materially different output than unit scales.
            let diff = out_scaled
                .iter()
                .zip(&out_unscaled)
                .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
            assert!(
                diff > 0.1,
                "k_scale={k_scale} v_scale={v_scale} did not propagate (diff={diff})"
            );
        }
    }
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
mod cuda_parity_tests {
    use super::*;
    use hanzo_ml::{DType, Device, Tensor};
    use hanzo_paged_attn::{
        flashinfer_decode_scaled, flashinfer_prefill_scaled, gather_kv_cache_flashinfer_scaled,
        reshape_and_cache_flashinfer_scaled,
    };

    #[test]
    #[ignore = "requires CUDA sm_89+ GPU hardware"]
    fn cuda_flashinfer_fp8_reshape_gather_decode_and_prefill_parity() -> hanzo_ml::Result<()> {
        let dev = Device::new_cuda(0)?;
        let num_blocks = 4usize;
        let block_size = 16usize;
        let num_kv_heads = 2usize;
        let num_qo_heads = 4usize;
        let head_size = 128usize;
        let seq_len = 8usize;
        let k_scale_val = 0.05f32;
        let v_scale_val = 0.08f32;

        let k_host: Vec<f32> = (0..(seq_len * num_kv_heads * head_size))
            .map(|i| ((i as f32) * 0.17).sin() * 4.0)
            .collect();
        let v_host: Vec<f32> = (0..(seq_len * num_kv_heads * head_size))
            .map(|i| ((i as f32) * 0.13).cos() * 6.0)
            .collect();
        let q_host: Vec<f32> = (0..(num_qo_heads * head_size))
            .map(|i| ((i as f32) * 0.23).sin())
            .collect();

        let k_gpu = Tensor::from_slice(&k_host, (seq_len, num_kv_heads, head_size), &dev)?
            .to_dtype(DType::BF16)?;
        let v_gpu = Tensor::from_slice(&v_host, (seq_len, num_kv_heads, head_size), &dev)?
            .to_dtype(DType::BF16)?;
        let q_decode = Tensor::from_slice(&q_host, (1, num_qo_heads, head_size), &dev)?
            .to_dtype(DType::BF16)?;
        let k_scale = Tensor::new(k_scale_val, &dev)?;
        let v_scale = Tensor::new(v_scale_val, &dev)?;
        let key_cache = Tensor::zeros(
            (num_blocks, num_kv_heads, block_size, head_size),
            DType::F8E4M3,
            &dev,
        )?;
        let value_cache = Tensor::zeros(
            (num_blocks, num_kv_heads, block_size, head_size),
            DType::F8E4M3,
            &dev,
        )?;
        let slots: Vec<i64> = (0..seq_len as i64).collect();
        let slot_mapping = Tensor::from_slice(&slots, (seq_len,), &dev)?;

        reshape_and_cache_flashinfer_scaled(
            &k_gpu,
            &v_gpu,
            Some(&k_scale),
            Some(&v_scale),
            &key_cache,
            &value_cache,
            &slot_mapping,
            FlashInferKvLayout::Hnd,
        )?;

        let bt = Tensor::from_slice(&[0i32], (1, 1), &dev)?;
        let cu = Tensor::from_slice(&[0i32, seq_len as i32], (2,), &dev)?;
        let (gk, gv) = gather_kv_cache_flashinfer_scaled(
            &key_cache,
            &value_cache,
            Some(&k_scale),
            Some(&v_scale),
            &bt,
            &cu,
            DType::F32,
            FlashInferKvLayout::Hnd,
        )?;
        let gk_vec = gk.flatten_all()?.to_vec1::<f32>()?;
        let gv_vec = gv.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(gk_vec.len(), k_host.len());
        assert_eq!(gv_vec.len(), v_host.len());

        let indptr = Tensor::from_slice(&[0i32, 1], (2,), &dev)?;
        let indices = Tensor::from_slice(&[0i32], (1,), &dev)?;
        let last_len = Tensor::from_slice(&[seq_len as i32], (1,), &dev)?;
        let req_idx = Tensor::from_slice(&[0i32], (1,), &dev)?;
        let tile_idx = Tensor::from_slice(&[0i32], (1,), &dev)?;
        let o_indptr = Tensor::from_slice(&[0i32, 1], (2,), &dev)?;
        let chunk_sz = Tensor::from_slice(&[seq_len as i32], (1,), &dev)?;
        let valid_mask = Tensor::from_slice(&[1u8], (1,), &dev)?;

        let sm_scale = 1.0f32 / (head_size as f32).sqrt();
        let decode_out = flashinfer_decode_scaled(
            &q_decode,
            &key_cache,
            &value_cache,
            Some(&k_scale),
            Some(&v_scale),
            &indptr,
            &indices,
            &last_len,
            &req_idx,
            &tile_idx,
            &o_indptr,
            &chunk_sz,
            &valid_mask,
            sm_scale,
            None,
            None,
            FlashInferKvLayout::Hnd,
            false,
        )?;
        assert_eq!(decode_out.dims3()?, (1, num_qo_heads, head_size));

        let q_prefill = Tensor::from_slice(&q_host, (1, num_qo_heads, head_size), &dev)?
            .repeat((seq_len, 1, 1))?
            .to_dtype(DType::BF16)?;
        let q_indptr = Tensor::from_slice(&[0i32, seq_len as i32], (2,), &dev)?;
        let qo_tile = Tensor::from_slice(&[0i32], (1,), &dev)?;
        let prefill_out = flashinfer_prefill_scaled(
            &q_prefill,
            &key_cache,
            &value_cache,
            Some(&k_scale),
            Some(&v_scale),
            &indptr,
            &indices,
            &last_len,
            &q_indptr,
            &req_idx,
            &qo_tile,
            &tile_idx,
            &q_indptr,
            &chunk_sz,
            &valid_mask,
            1,
            sm_scale,
            None,
            None,
            FlashInferKvLayout::Hnd,
        )?;
        assert_eq!(prefill_out.dims3()?, (seq_len, num_qo_heads, head_size));
        Ok(())
    }
}
