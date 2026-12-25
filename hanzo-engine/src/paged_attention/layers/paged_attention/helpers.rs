use std::collections::HashMap;

use hanzo_ml::{DType, Device, Result, Tensor};
#[allow(unused_imports)]
use hanzo_paged_attn::reshape_and_cache;
#[cfg(all(feature = "cuda", target_family = "unix"))]
use hanzo_paged_attn::{
    fp8_flashinfer::FlashInferKvLayout, gather_kv_cache_flashinfer_scaled,
    reshape_and_cache_flashinfer_scaled,
};

use crate::{
    attention::{AttentionMask, SdpaParams},
    paged_attention::{AttentionBackendKind, _PAD_SLOT_ID},
    pipeline::text_models_inputs_processor::{FlashParams, PagedAttentionInputMetadata},
};

pub(super) fn resolve_tensor_for_device(
    tensors: &HashMap<hanzo_ml::DeviceLocation, Tensor>,
    device: &Device,
    what: &str,
) -> Result<Tensor> {
    if let Some(tensor) = tensors.get(&device.location()) {
        return Ok(tensor.clone());
    }
    if let Some(tensor) = tensors.values().next() {
        return tensor.to_device(device);
    }
    hanzo_ml::bail!("Missing {what} tensor for {:?}", device.location())
}

pub(super) fn cumulative_seqlens_from_lengths(
    lengths: &[usize],
    device: &Device,
) -> Result<Tensor> {
    let mut cumulative = Vec::with_capacity(lengths.len() + 1);
    cumulative.push(0u32);
    for &len in lengths {
        #[allow(clippy::cast_possible_truncation)]
        cumulative.push(cumulative.last().copied().unwrap_or(0) + len as u32);
    }
    Tensor::new(&cumulative[..], &Device::Cpu)?.to_device(device)
}

pub(super) fn block_aligned_window_start(
    full_len: usize,
    window: usize,
    block_size: usize,
) -> usize {
    let window_start = full_len.saturating_sub(window);
    (window_start / block_size) * block_size
}

pub(super) fn block_aligned_window_len_for_query(
    full_len: usize,
    query_len: usize,
    window: usize,
    block_size: usize,
) -> usize {
    let block_start = block_aligned_window_start(full_len, window, block_size);
    let query_start = full_len.saturating_sub(query_len);
    if block_start <= query_start {
        full_len - block_start
    } else {
        full_len
    }
}

pub(super) fn cache_block_size(key_cache: &Tensor, value_cache: &Tensor) -> Result<usize> {
    match AttentionBackendKind::from_cache(key_cache, value_cache) {
        AttentionBackendKind::FlashInfer => Ok(key_cache.dims4()?.2),
        // int8-packed key cache [nb, nkv, block_size, wpt, 1] carries block_size at index 2;
        // the f32 Standard layout [nb, nkv, head_size/x, block_size, x] carries it at index 3.
        AttentionBackendKind::Standard if key_cache.dtype() == DType::U32 => {
            Ok(key_cache.dims5()?.2)
        }
        AttentionBackendKind::Standard => Ok(key_cache.dims5()?.3),
    }
}

pub(super) fn cache_kv_shape(key_cache: &Tensor, value_cache: &Tensor) -> Result<(usize, usize)> {
    match AttentionBackendKind::from_cache(key_cache, value_cache) {
        AttentionBackendKind::FlashInfer => {
            let (_, num_kv_heads, _, head_size) = key_cache.dims4()?;
            Ok((num_kv_heads, head_size))
        }
        // Packed U32 quantized KV cache (Int8 / Q4 / Q3): decode exact head_size from shape.
        AttentionBackendKind::Standard if key_cache.dtype() == DType::U32 => {
            let k_dims = key_cache.dims5()?;
            let v_dims = value_cache.dims4()?;
            if let Some(fmt) =
                hanzo_paged_attn::kv_quant::PackedKvFormat::from_cache_shapes(k_dims, v_dims)
            {
                Ok((k_dims.1, fmt.head_size()))
            } else {
                let (_, num_kv_heads, _block_size, wpt, _) = k_dims;
                Ok((num_kv_heads, (wpt - 1) * 4))
            }
        }
        AttentionBackendKind::Standard => {
            let (_, num_kv_heads, head_size_blocks, _, x) = key_cache.dims5()?;
            Ok((num_kv_heads, head_size_blocks * x))
        }
    }
}

pub(super) fn cache_input_is_packed(tensor: &Tensor) -> Result<bool> {
    let (_, heads, head_size) = tensor.dims3()?;
    let stride = tensor.stride();
    Ok(stride[2] == 1 && stride[1] == head_size && stride[0] == heads * head_size)
}

pub(super) fn write_kv_cache(
    key: &Tensor,
    value: &Tensor,
    k_scale: Option<&Tensor>,
    v_scale: Option<&Tensor>,
    key_cache: &mut Tensor,
    value_cache: &mut Tensor,
    slot_mapping: &Tensor,
) -> Result<()> {
    let key_packed;
    let key = if cache_input_is_packed(key)? {
        key
    } else {
        key_packed = key.contiguous()?;
        &key_packed
    };
    let value_packed;
    let value = if cache_input_is_packed(value)? {
        value
    } else {
        value_packed = value.contiguous()?;
        &value_packed
    };
    match AttentionBackendKind::from_cache(key_cache, value_cache) {
        AttentionBackendKind::FlashInfer => {
            #[cfg(all(feature = "cuda", target_family = "unix"))]
            {
                reshape_and_cache_flashinfer_scaled(
                    key,
                    value,
                    k_scale,
                    v_scale,
                    key_cache,
                    value_cache,
                    slot_mapping,
                    FlashInferKvLayout::Hnd,
                )
            }
            #[cfg(not(all(feature = "cuda", target_family = "unix")))]
            {
                unreachable!("FlashInfer cache is only available with CUDA")
            }
        }
        AttentionBackendKind::Standard => reshape_and_cache(
            key,
            value,
            k_scale,
            v_scale,
            key_cache,
            value_cache,
            slot_mapping,
        ),
    }
}

pub(super) fn gather_kv_cache_for_layout(
    key_cache: &Tensor,
    value_cache: &Tensor,
    k_scale: Option<&Tensor>,
    v_scale: Option<&Tensor>,
    block_tables: &Tensor,
    cu_kv: &Tensor,
    dtype: DType,
) -> Result<(Tensor, Tensor)> {
    match AttentionBackendKind::from_cache(key_cache, value_cache) {
        AttentionBackendKind::FlashInfer => {
            #[cfg(all(feature = "cuda", target_family = "unix"))]
            {
                gather_kv_cache_flashinfer_scaled(
                    key_cache,
                    value_cache,
                    k_scale,
                    v_scale,
                    block_tables,
                    cu_kv,
                    dtype,
                    FlashInferKvLayout::Hnd,
                )
            }
            #[cfg(not(all(feature = "cuda", target_family = "unix")))]
            {
                unreachable!("FlashInfer cache is only available with CUDA")
            }
        }
        AttentionBackendKind::Standard => hanzo_paged_attn::gather_kv_cache(
            key_cache,
            value_cache,
            k_scale,
            v_scale,
            block_tables,
            cu_kv,
            dtype,
        ),
    }
}

pub(super) fn new_token_lens_from_slot_mapping(
    slot_mapping: &Tensor,
    batch_size: usize,
    seq_len: usize,
) -> Result<Vec<usize>> {
    let slot_mapping_cpu = slot_mapping.to_device(&Device::Cpu)?;
    let slot_mapping_cpu = if slot_mapping_cpu.dims().len() == 2 {
        slot_mapping_cpu
    } else {
        slot_mapping_cpu.reshape((batch_size, seq_len))?
    };
    let rows: Vec<Vec<i64>> = match slot_mapping_cpu.dtype() {
        DType::I64 => slot_mapping_cpu.to_vec2::<i64>()?,
        DType::I32 => slot_mapping_cpu
            .to_vec2::<i32>()?
            .into_iter()
            .map(|row| row.into_iter().map(i64::from).collect())
            .collect(),
        DType::U32 => slot_mapping_cpu
            .to_vec2::<u32>()?
            .into_iter()
            .map(|row| row.into_iter().map(|v| i64::from(v as i32)).collect())
            .collect(),
        other => hanzo_ml::bail!("unexpected slot_mapping dtype {other:?}"),
    };
    Ok(rows
        .into_iter()
        .map(|row| row.into_iter().filter(|&slot| slot != _PAD_SLOT_ID).count())
        .collect())
}

pub(super) fn unpack_gathered_kv(
    packed: &Tensor,
    kv_lens: &[usize],
    num_kv_heads: usize,
    head_size: usize,
    device: &Device,
) -> Result<Tensor> {
    let max_kv = kv_lens.iter().copied().max().unwrap_or(0);
    let mut start = 0;
    let mut unpacked = Vec::with_capacity(kv_lens.len());

    for &kv_len in kv_lens {
        let mut seq = packed
            .narrow(0, start, kv_len)?
            .transpose(0, 1)?
            .unsqueeze(0)?;
        if kv_len < max_kv {
            let pad = Tensor::zeros(
                (1, num_kv_heads, max_kv - kv_len, head_size),
                packed.dtype(),
                device,
            )?;
            seq = Tensor::cat(&[&seq, &pad], 2)?;
        }
        unpacked.push(seq);
        start += kv_len;
    }

    if unpacked.len() == 1 {
        return Ok(unpacked.pop().unwrap());
    }
    Tensor::cat(&unpacked, 0)
}

pub(super) fn adjust_kv_mask(mask: &Tensor, kv_seq_len: usize) -> Result<Tensor> {
    let mask_dims = mask.dims();
    match mask.rank() {
        2 if mask_dims[1] > kv_seq_len => mask.narrow(1, mask_dims[1] - kv_seq_len, kv_seq_len),
        3 if mask_dims[2] > kv_seq_len => mask.narrow(2, mask_dims[2] - kv_seq_len, kv_seq_len),
        4 if mask_dims[3] > kv_seq_len => mask.narrow(3, mask_dims[3] - kv_seq_len, kv_seq_len),
        _ => Ok(mask.clone()),
    }
}

pub(super) fn supports_packed_varlen_sdpa(query: &Tensor) -> bool {
    crate::attention::fused_varlen(query.device(), query.dtype())
}

pub(super) fn resolve_decode_kv_len(
    input_metadata: &PagedAttentionInputMetadata,
    use_full: bool,
    device_context_lens: Option<&Tensor>,
) -> usize {
    if use_full {
        input_metadata
            .full_paged_context_lens_cpu
            .as_ref()
            .and_then(|v| v.iter().copied().max())
            .or(input_metadata.full_max_context_len)
    } else {
        input_metadata
            .paged_context_lens_cpu
            .as_ref()
            .and_then(|v| v.iter().copied().max())
            .or(input_metadata.max_context_len)
    }
    .or_else(|| {
        device_context_lens
            .and_then(|t| t.to_device(&Device::Cpu).ok())
            .and_then(|t| match t.dtype() {
                DType::U32 => t
                    .to_vec1::<u32>()
                    .ok()
                    .and_then(|v| v.into_iter().max())
                    .map(|v| v as usize),
                DType::I32 => t
                    .to_vec1::<i32>()
                    .ok()
                    .and_then(|v| v.into_iter().max())
                    .map(|v| v as usize),
                _ => None,
            })
    })
    .unwrap_or(0)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_paged_lsa(
    query_4d: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    k_scale: Option<&Tensor>,
    v_scale: Option<&Tensor>,
    block_tables: &Tensor,
    block_tables_row0_cpu: Option<&[usize]>,
    kv_len: usize,
    allow_tail_close: bool,
    attention_mask: &AttentionMask,
    alibi_slopes: Option<&Tensor>,
    sdpa_params: &SdpaParams,
    flash_params: Option<&FlashParams>,
) -> Result<Option<Tensor>> {
    let Some(lsa_cfg) = crate::attention::LsaConfig::global() else {
        return Ok(None);
    };
    let policy_lsa_cfg;
    let lsa_cfg: &crate::attention::LsaConfig = match crate::policy::active_qsa_top_k() {
        Some(top_k) => {
            policy_lsa_cfg = lsa_cfg.with_policy_top_k(top_k, kv_len);
            &policy_lsa_cfg
        }
        None => &lsa_cfg,
    };
    let (batch_size, attention_heads, seq_len, head_size) = query_4d.dims4()?;
    if batch_size != 1
        || !lsa_cfg.active_for_seq_len(kv_len)
        || sdpa_params.sliding_window.is_some()
        || sdpa_params.sinks.is_some()
        || alibi_slopes.is_some()
        || flash_params.is_some_and(|fp| !fp.causal)
        || key_cache.dtype() == DType::U32
    {
        return Ok(None);
    }

    let block_size = cache_block_size(key_cache, value_cache)?;
    let needed_blocks = kv_len.div_ceil(block_size);
    let bt_owned: Vec<usize>;
    let bt_usize: &[usize] = if let Some(row0) = block_tables_row0_cpu {
        if needed_blocks == 0 || row0.is_empty() {
            return Ok(None);
        }
        let take_cols = needed_blocks.min(row0.len());
        &row0[..take_cols]
    } else {
        let max_bt_cols = block_tables.dim(1)?;
        let take_cols = needed_blocks.min(max_bt_cols);
        if take_cols == 0 {
            return Ok(None);
        }
        let bt_row_tensor = block_tables
            .narrow(0, 0, 1)?
            .narrow(1, 0, take_cols)?
            .to_device(&Device::Cpu)?;
        let bt_vec: Vec<i32> = match bt_row_tensor.dtype() {
            DType::I32 => bt_row_tensor.flatten_all()?.to_vec1::<i32>()?,
            DType::U32 => bt_row_tensor
                .flatten_all()?
                .to_vec1::<u32>()?
                .into_iter()
                .map(|v| v as i32)
                .collect(),
            other => hanzo_ml::bail!("unexpected block_tables dtype {other:?}"),
        };
        bt_owned = bt_vec.iter().map(|&v| v as usize).collect();
        &bt_owned
    };

    let dev = query_4d.device();
    let dtype = query_4d.dtype();
    let q_offset = kv_len.saturating_sub(seq_len);

    let out = crate::attention::paged_lsa_sdpa(
        query_4d,
        &crate::attention::PagedKvGather {
            key_cache,
            block_size,
            block_table: bt_usize,
            kv_len,
            q_offset,
            allow_tail_close,
        },
        |start_tok, end_tok| {
            let gather_start = (start_tok / block_size) * block_size;
            let first_blk = gather_start / block_size;
            let last_blk = end_tok.div_ceil(block_size).min(bt_usize.len());
            let gather_len = end_tok - gather_start;
            let bt_slice = block_tables
                .narrow(0, 0, 1)?
                .narrow(1, first_blk, last_blk - first_blk)?
                .contiguous()?;
            let cu_kv = Tensor::from_slice(&[0u32, gather_len as u32], (2,), dev)?;
            let (k_g, v_g) = gather_kv_cache_for_layout(
                key_cache,
                value_cache,
                k_scale,
                v_scale,
                &bt_slice,
                &cu_kv,
                dtype,
            )?;
            let offset = start_tok - gather_start;
            let slice_len = end_tok - start_tok;
            let k_4d = k_g
                .narrow(0, offset, slice_len)?
                .unsqueeze(0)?
                .transpose(1, 2)?;
            let v_4d = v_g
                .narrow(0, offset, slice_len)?
                .unsqueeze(0)?
                .transpose(1, 2)?;
            Ok((k_4d, v_4d))
        },
        sdpa_params,
        lsa_cfg,
    )?;

    if !matches!(attention_mask, AttentionMask::None) {
        Ok(Some(out))
    } else {
        Ok(Some(out.transpose(1, 2)?.contiguous()?.reshape((
            seq_len,
            attention_heads,
            head_size,
        ))?))
    }
}
