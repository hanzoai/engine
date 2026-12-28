use crate::cuda::backend::flashinfer_fp8::{
    cuda_storage, float_ptr, fp8_cache_ptr, optional_scale_ptr, validate_optional_scale,
};
use crate::cuda::backend::slice_ptr;
use crate::cuda::ffi::{
    gather_kv_cache_flashinfer_fp8 as ffi_gather_kv_cache_flashinfer_fp8,
    reshape_and_cache_flashinfer_fp8 as ffi_reshape_and_cache_flashinfer_fp8,
};
use crate::fp8_flashinfer::{is_flashinfer_fp8_kv_dtype, FlashInferKvLayout};
use hanzo_ml::backend::BackendStorage;
use hanzo_ml::{DType, IndexOp, Result, Tensor};

fn kv_input_dtype_code(dtype: DType, op: &str) -> Result<u32> {
    match dtype {
        DType::F16 => Ok(0),
        DType::BF16 => Ok(1),
        DType::F32 => Ok(2),
        other => hanzo_ml::bail!("{op} only supports f16, bf16, f32 inputs (got {other:?})"),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn reshape_and_cache_flashinfer_fp8(
    key: &Tensor,
    value: &Tensor,
    k_scale: Option<&Tensor>,
    v_scale: Option<&Tensor>,
    key_cache: &Tensor,
    value_cache: &Tensor,
    slot_mapping: &Tensor,
    layout: FlashInferKvLayout,
) -> Result<()> {
    if !crate::cuda::USE_FP8 {
        hanzo_ml::bail!("FP8 is not supported in this CUDA build.");
    }
    let dtype = key.dtype();
    if value.dtype() != dtype {
        hanzo_ml::bail!(
            "reshape_and_cache_flashinfer_fp8 key/value dtype mismatch: {:?} vs {:?}",
            key.dtype(),
            value.dtype()
        );
    }
    let cache_dtype = key_cache.dtype();
    if !is_flashinfer_fp8_kv_dtype(cache_dtype) || value_cache.dtype() != cache_dtype {
        hanzo_ml::bail!(
            "reshape_and_cache_flashinfer_fp8 expects matching F8E4M3/U8 caches, got {:?} and {:?}",
            key_cache.dtype(),
            value_cache.dtype()
        );
    }
    if slot_mapping.dtype() != DType::I64 {
        hanzo_ml::bail!("reshape_and_cache_flashinfer_fp8 expects i64 slot_mapping");
    }
    validate_optional_scale(k_scale, "k_scale")?;
    validate_optional_scale(v_scale, "v_scale")?;

    let (num_tokens, num_heads, head_size) = key.dims3()?;
    if value.dims3()? != (num_tokens, num_heads, head_size) {
        hanzo_ml::bail!(
            "reshape_and_cache_flashinfer_fp8 key/value shape mismatch: {:?} vs {:?}",
            key.shape(),
            value.shape()
        );
    }
    if value_cache.dims4()? != key_cache.dims4()? {
        hanzo_ml::bail!("reshape_and_cache_flashinfer_fp8 cache shape mismatch");
    }
    let (_, cache_heads, block_size, cache_head_size) = layout.unpack_dims4(key_cache.dims4()?);
    if cache_heads != num_heads || cache_head_size != head_size {
        hanzo_ml::bail!(
            "reshape_and_cache_flashinfer_fp8 cache shape {:?} (layout={layout:?}) incompatible with key {:?}",
            key_cache.shape(),
            key.shape()
        );
    }
    if slot_mapping.dims1()? != num_tokens {
        hanzo_ml::bail!(
            "reshape_and_cache_flashinfer_fp8 slot_mapping length mismatch: expected {num_tokens}, got {}",
            slot_mapping.dims1()?
        );
    }
    if num_tokens == 0 {
        return Ok(());
    }

    let dtype_code = kv_input_dtype_code(dtype, "reshape_and_cache_flashinfer_fp8")?;
    let (key_s, key_l) = key.storage_and_layout();
    let (value_s, value_l) = value.storage_and_layout();
    let (kc_s, kc_l) = key_cache.storage_and_layout();
    let (vc_s, vc_l) = value_cache.storage_and_layout();
    let (slot_s, slot_l) = slot_mapping.storage_and_layout();

    let key_s = cuda_storage(&key_s, "key")?;
    let value_s = cuda_storage(&value_s, "value")?;
    let kc_s = cuda_storage(&kc_s, "key_cache")?;
    let vc_s = cuda_storage(&vc_s, "value_cache")?;
    let slot_s = cuda_storage(&slot_s, "slot_mapping")?;

    let (key_ptr, _key_guard) = float_ptr(key_s, key_l, dtype)?;
    let (value_ptr, _value_guard) = float_ptr(value_s, value_l, dtype)?;
    let (kc_ptr, _kc_guard) = fp8_cache_ptr(kc_s, kc_l, cache_dtype)?;
    let (vc_ptr, _vc_guard) = fp8_cache_ptr(vc_s, vc_l, cache_dtype)?;
    let (slot_ptr, _slot_guard) = slice_ptr(slot_s.as_cuda_slice::<i64>()?, slot_l.start_offset());

    let ks_storage = k_scale.map(|t| t.storage_and_layout());
    let vs_storage = v_scale.map(|t| t.storage_and_layout());
    let (k_scale_ptr, _ks_guard) = optional_scale_ptr(&ks_storage, "k_scale")?;
    let (v_scale_ptr, _vs_guard) = optional_scale_ptr(&vs_storage, "v_scale")?;

    let status = unsafe {
        ffi_reshape_and_cache_flashinfer_fp8(
            key_ptr as *const core::ffi::c_void,
            value_ptr as *const core::ffi::c_void,
            kc_ptr as *const core::ffi::c_void,
            vc_ptr as *const core::ffi::c_void,
            slot_ptr as *const core::ffi::c_long,
            num_tokens as i32,
            num_heads as i32,
            head_size as i32,
            block_size as i32,
            key_l.stride()[0] as i32,
            value_l.stride()[0] as i32,
            dtype_code,
            layout.code(),
            k_scale_ptr,
            v_scale_ptr,
            key_s.device().cuda_stream().cu_stream(),
        )
    };
    if status != 0 {
        hanzo_ml::bail!("reshape_and_cache_flashinfer_fp8 failed with status {status}");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gather_kv_cache_flashinfer_fp8(
    key_cache: &Tensor,
    value_cache: &Tensor,
    k_scale: Option<&Tensor>,
    v_scale: Option<&Tensor>,
    block_table: &Tensor,
    cu_seq_lens: &Tensor,
    out_dtype: DType,
    layout: FlashInferKvLayout,
) -> Result<(Tensor, Tensor)> {
    if !crate::cuda::USE_FP8 {
        hanzo_ml::bail!("FP8 is not supported in this CUDA build.");
    }
    let cache_dtype = key_cache.dtype();
    if !is_flashinfer_fp8_kv_dtype(cache_dtype) || value_cache.dtype() != cache_dtype {
        hanzo_ml::bail!(
            "gather_kv_cache_flashinfer_fp8 expects matching F8E4M3/U8 caches, got {:?} and {:?}",
            key_cache.dtype(),
            value_cache.dtype()
        );
    }
    let out_code = kv_input_dtype_code(out_dtype, "gather_kv_cache_flashinfer_fp8")?;
    validate_optional_scale(k_scale, "k_scale")?;
    validate_optional_scale(v_scale, "v_scale")?;

    if value_cache.dims4()? != key_cache.dims4()? {
        hanzo_ml::bail!("gather_kv_cache_flashinfer_fp8 cache shape mismatch");
    }
    let (_, num_kv_heads, block_size, head_size) = layout.unpack_dims4(key_cache.dims4()?);

    let block_table = block_table.contiguous()?;
    let cu_seq_lens = cu_seq_lens.contiguous()?;
    if !matches!(block_table.dtype(), DType::I32 | DType::U32)
        || !matches!(cu_seq_lens.dtype(), DType::I32 | DType::U32)
    {
        hanzo_ml::bail!("gather_kv_cache_flashinfer_fp8 expects i32/u32 metadata");
    }

    let cu_len = cu_seq_lens.dims1()?;
    let num_seqs = cu_len - 1;
    let num_tokens = if cu_seq_lens.dtype() == DType::I32 {
        cu_seq_lens.i(cu_len - 1)?.to_scalar::<i32>()? as usize
    } else {
        cu_seq_lens.i(cu_len - 1)?.to_scalar::<u32>()? as usize
    };

    let k_out = unsafe {
        Tensor::empty(
            (num_tokens, num_kv_heads, head_size),
            out_dtype,
            key_cache.device(),
        )?
    };
    let v_out = unsafe {
        Tensor::empty(
            (num_tokens, num_kv_heads, head_size),
            out_dtype,
            value_cache.device(),
        )?
    };
    if num_tokens == 0 {
        return Ok((k_out, v_out));
    }

    {
        let (kc_s, kc_l) = key_cache.storage_and_layout();
        let (vc_s, vc_l) = value_cache.storage_and_layout();
        let (ko_s, ko_l) = k_out.storage_and_layout();
        let (vo_s, vo_l) = v_out.storage_and_layout();
        let (bt_s, bt_l) = block_table.storage_and_layout();
        let (cu_s, cu_l) = cu_seq_lens.storage_and_layout();

        let kc_s = cuda_storage(&kc_s, "key_cache")?;
        let (kc_ptr, _kc_g) = fp8_cache_ptr(kc_s, kc_l, cache_dtype)?;
        let (vc_ptr, _vc_g) =
            fp8_cache_ptr(cuda_storage(&vc_s, "value_cache")?, vc_l, cache_dtype)?;
        let (ko_ptr, _ko_g) = float_ptr(cuda_storage(&ko_s, "k_out")?, ko_l, out_dtype)?;
        let (vo_ptr, _vo_g) = float_ptr(cuda_storage(&vo_s, "v_out")?, vo_l, out_dtype)?;
        let bt_c = cuda_storage(&bt_s, "block_table")?;
        let (bt_ptr, _bt_g) = if block_table.dtype() == DType::I32 {
            slice_ptr(bt_c.as_cuda_slice::<i32>()?, bt_l.start_offset())
        } else {
            slice_ptr(bt_c.as_cuda_slice::<u32>()?, bt_l.start_offset())
        };
        let cu_c = cuda_storage(&cu_s, "cu_seq_lens")?;
        let (cu_ptr, _cu_g) = if cu_seq_lens.dtype() == DType::I32 {
            slice_ptr(cu_c.as_cuda_slice::<i32>()?, cu_l.start_offset())
        } else {
            slice_ptr(cu_c.as_cuda_slice::<u32>()?, cu_l.start_offset())
        };
        let (_, block_table_stride) = bt_l.shape().dims2()?;

        let ks_storage = k_scale.map(|t| t.storage_and_layout());
        let vs_storage = v_scale.map(|t| t.storage_and_layout());
        let (k_scale_ptr, _ks_g) = optional_scale_ptr(&ks_storage, "k_scale")?;
        let (v_scale_ptr, _vs_g) = optional_scale_ptr(&vs_storage, "v_scale")?;

        let status = unsafe {
            ffi_gather_kv_cache_flashinfer_fp8(
                kc_ptr as *const core::ffi::c_void,
                vc_ptr as *const core::ffi::c_void,
                ko_ptr as *const core::ffi::c_void,
                vo_ptr as *const core::ffi::c_void,
                k_scale_ptr,
                v_scale_ptr,
                bt_ptr as *const i32,
                cu_ptr as *const i32,
                num_tokens as i32,
                num_seqs as i32,
                block_size as i32,
                block_table_stride as i32,
                num_kv_heads as i32,
                head_size as i32,
                out_code,
                layout.code(),
                kc_s.device().cuda_stream().cu_stream(),
            )
        };
        if status != 0 {
            hanzo_ml::bail!("gather_kv_cache_flashinfer_fp8 failed with status {status}");
        }
    }

    Ok((k_out, v_out))
}

#[allow(clippy::too_many_arguments)]
pub fn reshape_and_cache_flashinfer_scaled(
    key: &Tensor,
    value: &Tensor,
    k_scale: Option<&Tensor>,
    v_scale: Option<&Tensor>,
    key_cache: &Tensor,
    value_cache: &Tensor,
    slot_mapping: &Tensor,
    layout: FlashInferKvLayout,
) -> Result<()> {
    if is_flashinfer_fp8_kv_dtype(key_cache.dtype())
        || is_flashinfer_fp8_kv_dtype(value_cache.dtype())
    {
        return reshape_and_cache_flashinfer_fp8(
            key,
            value,
            k_scale,
            v_scale,
            key_cache,
            value_cache,
            slot_mapping,
            layout,
        );
    }
    if layout != FlashInferKvLayout::Hnd {
        hanzo_ml::bail!(
            "reshape_and_cache_flashinfer only supports HND layout for non-FP8 caches (got {layout:?})"
        );
    }
    crate::cuda::backend::flashinfer::reshape_and_cache_flashinfer(
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gather_kv_cache_flashinfer_scaled(
    key_cache: &Tensor,
    value_cache: &Tensor,
    k_scale: Option<&Tensor>,
    v_scale: Option<&Tensor>,
    block_table: &Tensor,
    cu_seq_lens: &Tensor,
    out_dtype: DType,
    layout: FlashInferKvLayout,
) -> Result<(Tensor, Tensor)> {
    if is_flashinfer_fp8_kv_dtype(key_cache.dtype())
        || is_flashinfer_fp8_kv_dtype(value_cache.dtype())
    {
        return gather_kv_cache_flashinfer_fp8(
            key_cache,
            value_cache,
            k_scale,
            v_scale,
            block_table,
            cu_seq_lens,
            out_dtype,
            layout,
        );
    }
    if layout != FlashInferKvLayout::Hnd {
        hanzo_ml::bail!(
            "gather_kv_cache_flashinfer only supports HND layout for non-FP8 caches (got {layout:?})"
        );
    }
    crate::cuda::backend::flashinfer::gather_kv_cache_flashinfer(
        key_cache,
        value_cache,
        block_table,
        cu_seq_lens,
        out_dtype,
    )
}
