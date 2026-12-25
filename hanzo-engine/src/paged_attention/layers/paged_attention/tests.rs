use super::helpers::{resolve_decode_kv_len, try_paged_lsa};
use super::*;

#[test]
fn decode_kv_len_uses_max_verify_context_len() -> Result<()> {
    let mut meta = PagedAttentionInputMetadata::dummy(&Device::Cpu)?;
    // Simulate 16 staged speculative tokens at base_len = 8192: [8193..=8208].
    let staged_lens: Vec<usize> = (8193..=8208).collect();
    meta.full_paged_context_lens_cpu = Some(staged_lens.clone());
    meta.full_max_context_len = Some(8208);
    assert_eq!(resolve_decode_kv_len(&meta, true, None), 8208);

    // Even when CPU vector is absent and only device tensor is passed, max() must win over first().
    meta.full_paged_context_lens_cpu = None;
    meta.full_max_context_len = None;
    let staged_u32: Vec<u32> = staged_lens.iter().map(|&v| v as u32).collect();
    let dev_lens = Tensor::from_vec(staged_u32, (16,), &Device::Cpu)?;
    assert_eq!(resolve_decode_kv_len(&meta, true, Some(&dev_lens)), 8208);
    Ok(())
}

#[test]
fn try_paged_lsa_bypasses_concurrent_multi_sequence_batches() -> Result<()> {
    let dev = Device::Cpu;
    let q = Tensor::zeros((2, 4, 1, 16), DType::F32, &dev)?;
    let kc = Tensor::zeros((4, 2, 16, 16), DType::F32, &dev)?;
    let vc = Tensor::zeros((4, 2, 16, 16), DType::F32, &dev)?;
    let bt = Tensor::zeros((2, 4), DType::U32, &dev)?;
    let sdpa_params = SdpaParams {
        n_kv_groups: 2,
        softcap: None,
        softmax_scale: 0.25,
        sliding_window: None,
        sinks: None,
    };
    let out = try_paged_lsa(
        &q,
        &kc,
        &vc,
        None,
        None,
        &bt,
        None,
        8192,
        true,
        &AttentionMask::None,
        None,
        &sdpa_params,
        None,
    )?;
    assert!(out.is_none());
    Ok(())
}
