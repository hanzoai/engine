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

/// Format a 4D head-major SDPA output `[B, H, S, D]` to match the caller's mask-keyed reshape:
/// - `!matches!(attention_mask, AttentionMask::None)` (`Custom` | `CausalFlash`): callers apply
///   `y.transpose(1, 2)?.reshape((b_sz, seq_len, ()))?`, so return `[B, H, S, D]`.
/// - `AttentionMask::None`: callers apply `y.reshape((b_sz, seq_len, ()))?` directly, so return
///   3D token-major `[B * S, H, D]`.
pub(super) fn format_sdpa_output_for_mask(
    out: Tensor,
    attention_mask: &AttentionMask,
    batch_size: usize,
    seq_len: usize,
    attention_heads: usize,
    head_size: usize,
) -> Result<Tensor> {
    if !matches!(attention_mask, AttentionMask::None) {
        Ok(out)
    } else if seq_len == 1 {
        out.reshape((batch_size, attention_heads, head_size))
    } else {
        out.transpose(1, 2)?.contiguous()?.reshape((
            batch_size * seq_len,
            attention_heads,
            head_size,
        ))
    }
}

/// Format a 3D token-major kernel output `[B * S, H, D]` (e.g. FlashInfer prefill) to match the
/// caller's mask-keyed reshape:
/// - `!matches!(attention_mask, AttentionMask::None)` (`Custom` | `CausalFlash`): return 4D
///   head-major `[B, H, S, D]` so `y.transpose(1, 2)?.reshape((b_sz, seq_len, ()))?` is exact.
/// - `AttentionMask::None`: keep 3D token-major `[B * S, H, D]`.
#[cfg_attr(not(all(feature = "cuda", target_family = "unix")), allow(dead_code))]
pub(super) fn format_token_major_output_for_mask(
    out: Tensor,
    attention_mask: &AttentionMask,
    batch_size: usize,
    seq_len: usize,
    attention_heads: usize,
    head_size: usize,
) -> Result<Tensor> {
    if !matches!(attention_mask, AttentionMask::None) {
        out.reshape((batch_size, seq_len, attention_heads, head_size))?
            .transpose(1, 2)?
            .contiguous()
    } else {
        Ok(out)
    }
}

/// Build the exact attention mask for non-packed gathered-KV SDPA (`[B, H, seq_len, max_kv]`).
///
/// When a multi-sequence batch has heterogeneous `kv_lens` or `query_lens`, a shared 2D mask
/// cannot mask each row's distinct causal boundary and right-padded zero KV slots, so this emits
/// an exact 4D per-row mask `[B, 1, seq_len, max_kv]`. For uniform single- or multi-sequence
/// batches it preserves an existing custom mask or synthesizes a 2D causal/SWA mask when the
/// caller passed `AttentionMask::None` on a continuing chunk (`seq_len > 1`).
#[allow(clippy::too_many_arguments)]
pub(super) fn build_gathered_causal_mask(
    existing_mask: AttentionMask,
    kv_lens: &[usize],
    query_lens: &[usize],
    seq_len: usize,
    max_kv: usize,
    sliding_window: Option<usize>,
    causal: bool,
    device: &Device,
    dtype: DType,
) -> Result<AttentionMask> {
    let batch_size = kv_lens.len();
    let heterogeneous = batch_size > 1
        && (kv_lens.iter().any(|&len| len != max_kv)
            || query_lens.iter().any(|&q_len| q_len != seq_len));
    if heterogeneous && max_kv > 0 {
        let mut data = Vec::with_capacity(batch_size * seq_len * max_kv);
        for (&kv_len, &q_len) in kv_lens.iter().zip(query_lens.iter()) {
            let past_len = kv_len.saturating_sub(q_len);
            let max_valid_q = q_len.saturating_sub(1);
            for q_idx in 0..seq_len {
                let eff_q = q_idx.min(max_valid_q);
                let q_pos = past_len + eff_q;
                let min_k = sliding_window.map_or(0, |w| (q_pos + 1).saturating_sub(w));
                for k_idx in 0..max_kv {
                    let valid_k = k_idx < kv_len;
                    let causal_ok = !causal || k_idx <= q_pos;
                    let swa_ok = k_idx >= min_k;
                    if valid_k && causal_ok && swa_ok {
                        data.push(0.0f32);
                    } else {
                        data.push(f32::NEG_INFINITY);
                    }
                }
            }
        }
        let mask = Tensor::from_vec(data, (batch_size, 1, seq_len, max_kv), &Device::Cpu)?
            .to_device(device)?
            .to_dtype(dtype)?;
        return Ok(AttentionMask::Custom(mask));
    }
    if matches!(existing_mask, AttentionMask::None) && seq_len > 1 && causal {
        let past_len = max_kv.saturating_sub(seq_len);
        return crate::layers_masker::CausalMasker.make_causal_mask(
            &Tensor::zeros((batch_size, seq_len), DType::U32, device)?,
            &[past_len].as_slice(),
            dtype,
            &crate::layers_masker::CausalMaskConfig {
                sliding_window,
                force_custom: true,
            },
        );
    }
    Ok(existing_mask)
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
    if let Some(ctx) = crate::attention::current_lsa_graph_context() {
        let (batch_size, attention_heads, seq_len, head_size) = query_4d.dims4()?;
        if batch_size == 1 && seq_len == 1 {
            if sdpa_params.sliding_window.is_some()
                || sdpa_params.sinks.is_some()
                || alibi_slopes.is_some()
                || flash_params.is_some_and(|fp| !fp.causal)
                || key_cache.dtype() == DType::U32
            {
                return Ok(None);
            }
            let layer_key = {
                let (storage, _) = key_cache.storage_and_layout();
                &*storage as *const _ as usize
            };
            let Some(pinned) = ctx.layer(layer_key) else {
                if let Some(raw_lsa_cfg) = crate::attention::LsaConfig::global() {
                    let policy_lsa_cfg;
                    let eff_lsa_cfg: &crate::attention::LsaConfig =
                        match crate::policy::active_qsa_top_k() {
                            Some(top_k) => {
                                policy_lsa_cfg = raw_lsa_cfg.with_policy_top_k(top_k, kv_len);
                                &policy_lsa_cfg
                            }
                            None => &raw_lsa_cfg,
                        };
                    if !eff_lsa_cfg.active_for_seq_len(kv_len) {
                        return Ok(None);
                    }
                }
                return Err(hanzo_ml::Error::msg(format!(
                    "LSA graph capture missing pinned layer (layer_key={layer_key:#x})"
                )));
            };
            let (h_kv, d_h, d_v) = (pinned.plan.h_kv, pinned.plan.d_h, pinned.plan.d_v);
            let (k_tail, v_tail) = ctx.tail_buffers(h_kv, d_h, d_v).ok_or_else(|| {
                hanzo_ml::Error::msg(format!(
                    "try_paged_lsa: missing tail scratch buffers for ({h_kv}, {d_h}, {d_v})"
                ))
            })?;
            #[cfg(all(feature = "cuda", target_family = "unix"))]
            {
                let bt_2d = if block_tables.rank() == 1 {
                    block_tables.unsqueeze(0)?
                } else if block_tables.dim(0)? == 1 {
                    block_tables.clone()
                } else {
                    block_tables.narrow(0, 0, 1)?
                };
                let bt_c = if bt_2d.is_contiguous() {
                    bt_2d
                } else {
                    bt_2d.contiguous()?
                };
                hanzo_paged_attn::gather_kv_cache_tail_into(
                    key_cache,
                    value_cache,
                    k_tail,
                    v_tail,
                    k_scale,
                    v_scale,
                    &bt_c,
                    &ctx.tail_step,
                    ctx.tail_cap,
                )?;
            }
            #[cfg(not(all(feature = "cuda", target_family = "unix")))]
            {
                let _ = (k_scale, v_scale, block_tables);
                hanzo_ml::bail!(
                    "try_paged_lsa: active LsaGraphContext requires CUDA gather_kv_cache_tail_into"
                );
            }
            let out = crate::attention::attend_lsa_graph(
                query_4d,
                k_tail,
                v_tail,
                &ctx.tail_mask,
                &ctx.topk_meta,
                sdpa_params,
                &pinned.eff_cfg,
                layer_key,
            )?;
            return format_sdpa_output_for_mask(
                out,
                attention_mask,
                batch_size,
                seq_len,
                attention_heads,
                head_size,
            )
            .map(Some);
        }
    }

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

    format_sdpa_output_for_mask(
        out,
        attention_mask,
        batch_size,
        seq_len,
        attention_heads,
        head_size,
    )
    .map(Some)
}
