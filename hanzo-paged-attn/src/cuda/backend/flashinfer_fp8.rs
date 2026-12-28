use crate::cuda::backend::slice_ptr;
use crate::cuda::ffi::{
    flashinfer_decode_fp8 as ffi_flashinfer_decode_fp8,
    flashinfer_prefill_fp8 as ffi_flashinfer_prefill_fp8,
};
use crate::fp8_flashinfer::{
    is_flashinfer_fp8_kv_dtype, is_flashinfer_fp8_q_dtype, supports_flashinfer_fp8_head_size,
    FlashInferKvLayout,
};
use float8::F8E4M3;
use hanzo_ml::backend::BackendStorage;
use hanzo_ml::{CudaStorage, DType, Layout, Result, Storage, Tensor};

pub(crate) fn cuda_storage<'a>(storage: &'a Storage, name: &str) -> Result<&'a CudaStorage> {
    match storage {
        Storage::Cuda(s) => Ok(s),
        _ => hanzo_ml::bail!("{name} must be a cuda tensor"),
    }
}

fn q_dtype_code(dtype: DType, op: &str) -> Result<u32> {
    match dtype {
        DType::F16 => Ok(0),
        DType::BF16 => Ok(1),
        other => hanzo_ml::bail!("{op} only supports f16/bf16 query tensors (got {other:?})"),
    }
}

pub(crate) fn validate_optional_scale(scale: Option<&Tensor>, name: &str) -> Result<()> {
    if let Some(t) = scale {
        if t.dtype() != DType::F32 {
            hanzo_ml::bail!("{name} must be f32, got {:?}", t.dtype());
        }
        if t.elem_count() != 1 {
            hanzo_ml::bail!(
                "{name} must be a 1-element scalar tensor, got {:?}",
                t.shape()
            );
        }
    }
    Ok(())
}

pub(crate) fn fp8_cache_ptr<'a>(
    storage: &'a CudaStorage,
    layout: &Layout,
    dtype: DType,
) -> Result<(u64, hanzo_ml::cuda::cudarc::driver::SyncOnDrop<'a>)> {
    match dtype {
        DType::F8E4M3 => Ok(slice_ptr(
            storage.as_cuda_slice::<F8E4M3>()?,
            layout.start_offset(),
        )),
        DType::U8 => Ok(slice_ptr(
            storage.as_cuda_slice::<u8>()?,
            layout.start_offset(),
        )),
        other => hanzo_ml::bail!("expected F8E4M3 or U8 FP8 cache storage, got {other:?}"),
    }
}

pub(crate) fn float_ptr<'a>(
    storage: &'a CudaStorage,
    layout: &Layout,
    dtype: DType,
) -> Result<(u64, hanzo_ml::cuda::cudarc::driver::SyncOnDrop<'a>)> {
    match dtype {
        DType::F16 => Ok(slice_ptr(
            storage.as_cuda_slice::<half::f16>()?,
            layout.start_offset(),
        )),
        DType::BF16 => Ok(slice_ptr(
            storage.as_cuda_slice::<half::bf16>()?,
            layout.start_offset(),
        )),
        DType::F32 => Ok(slice_ptr(
            storage.as_cuda_slice::<f32>()?,
            layout.start_offset(),
        )),
        other => hanzo_ml::bail!("expected f16/bf16/f32 tensor, got {other:?}"),
    }
}

pub(crate) fn optional_scale_ptr<'a, 'b, S: std::ops::Deref<Target = Storage>>(
    guard_pair: &'a Option<(S, &'b Layout)>,
    name: &str,
) -> Result<(
    *const f32,
    Option<hanzo_ml::cuda::cudarc::driver::SyncOnDrop<'a>>,
)> {
    if let Some((ref s, l)) = guard_pair {
        let s = cuda_storage(s, name)?;
        let (ptr, guard) = slice_ptr(s.as_cuda_slice::<f32>()?, l.start_offset());
        Ok((ptr as *const f32, Some(guard)))
    } else {
        Ok((std::ptr::null(), None))
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn flashinfer_decode_fp8(
    query: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    k_scale: Option<&Tensor>,
    v_scale: Option<&Tensor>,
    paged_kv_indptr: &Tensor,
    paged_kv_indices: &Tensor,
    paged_kv_last_page_len: &Tensor,
    request_indices: &Tensor,
    kv_tile_indices: &Tensor,
    o_indptr: &Tensor,
    kv_chunk_size: &Tensor,
    block_valid_mask: &Tensor,
    sm_scale: f32,
    window_left: Option<usize>,
    logits_soft_cap: Option<f32>,
    layout: FlashInferKvLayout,
    use_tensor_cores: bool,
) -> Result<Tensor> {
    if !crate::cuda::USE_FP8 {
        hanzo_ml::bail!("FP8 is not supported in this CUDA build.");
    }
    let q_dtype = query.dtype();
    if !is_flashinfer_fp8_q_dtype(q_dtype) {
        hanzo_ml::bail!("flashinfer_decode_fp8 only supports f16/bf16 query (got {q_dtype:?})");
    }
    let cache_dtype = key_cache.dtype();
    if !is_flashinfer_fp8_kv_dtype(cache_dtype) || value_cache.dtype() != cache_dtype {
        hanzo_ml::bail!(
            "flashinfer_decode_fp8 expects matching F8E4M3/U8 caches, got {:?} and {:?}",
            key_cache.dtype(),
            value_cache.dtype()
        );
    }
    validate_optional_scale(k_scale, "k_scale")?;
    validate_optional_scale(v_scale, "v_scale")?;

    for (name, tensor) in [
        ("paged_kv_indptr", paged_kv_indptr),
        ("paged_kv_indices", paged_kv_indices),
        ("paged_kv_last_page_len", paged_kv_last_page_len),
        ("request_indices", request_indices),
        ("kv_tile_indices", kv_tile_indices),
        ("o_indptr", o_indptr),
        ("kv_chunk_size", kv_chunk_size),
    ] {
        if tensor.dtype() != DType::I32 {
            hanzo_ml::bail!("flashinfer_decode_fp8 expects {name} to be i32");
        }
    }
    if block_valid_mask.dtype() != DType::U8 {
        hanzo_ml::bail!("flashinfer_decode_fp8 expects block_valid_mask to be u8");
    }

    let (batch_size, num_qo_heads, head_size) = query.dims3()?;
    if !supports_flashinfer_fp8_head_size(head_size) {
        hanzo_ml::bail!("flashinfer_decode_fp8 received unsupported head_size {head_size}");
    }
    if value_cache.dims4()? != key_cache.dims4()? {
        hanzo_ml::bail!("flashinfer_decode_fp8 cache shape mismatch");
    }
    let (_, num_kv_heads, page_size, cache_head_size) = layout.unpack_dims4(key_cache.dims4()?);
    if cache_head_size != head_size {
        hanzo_ml::bail!(
            "flashinfer_decode_fp8 cache shape {:?} incompatible with query {:?}",
            key_cache.shape(),
            query.shape()
        );
    }
    let padded_batch_size = request_indices.dims1()?;
    if paged_kv_indptr.dims1()? != batch_size + 1
        || paged_kv_last_page_len.dims1()? != batch_size
        || padded_batch_size < batch_size
        || kv_tile_indices.dims1()? != padded_batch_size
        || o_indptr.dims1()? != batch_size + 1
        || kv_chunk_size.dims1()? != 1
        || block_valid_mask.dims1()? != padded_batch_size
    {
        hanzo_ml::bail!("flashinfer_decode_fp8 metadata shapes are invalid");
    }

    let out = unsafe {
        Tensor::empty(
            (batch_size, num_qo_heads, head_size),
            q_dtype,
            query.device(),
        )?
    };
    let split_kv = padded_batch_size > batch_size;
    let tmp_v = if split_kv {
        Some(unsafe {
            Tensor::empty(
                (padded_batch_size, num_qo_heads, head_size),
                q_dtype,
                query.device(),
            )?
        })
    } else {
        None
    };
    let tmp_s = if split_kv {
        Some(unsafe {
            Tensor::empty(
                (padded_batch_size, num_qo_heads),
                DType::F32,
                query.device(),
            )?
        })
    } else {
        None
    };

    {
        let q_code = q_dtype_code(q_dtype, "flashinfer_decode_fp8")?;
        let (q_s, q_l) = query.storage_and_layout();
        let (kc_s, kc_l) = key_cache.storage_and_layout();
        let (vc_s, vc_l) = value_cache.storage_and_layout();
        let (indptr_s, indptr_l) = paged_kv_indptr.storage_and_layout();
        let (indices_s, indices_l) = paged_kv_indices.storage_and_layout();
        let (last_s, last_l) = paged_kv_last_page_len.storage_and_layout();
        let (req_s, req_l) = request_indices.storage_and_layout();
        let (tile_s, tile_l) = kv_tile_indices.storage_and_layout();
        let (o_ind_s, o_ind_l) = o_indptr.storage_and_layout();
        let (chunk_s, chunk_l) = kv_chunk_size.storage_and_layout();
        let (mask_s, mask_l) = block_valid_mask.storage_and_layout();
        let (out_s, out_l) = out.storage_and_layout();

        let q_s = cuda_storage(&q_s, "query")?;
        let (q_ptr, _q_g) = float_ptr(q_s, q_l, q_dtype)?;
        let (kc_ptr, _kc_g) = fp8_cache_ptr(cuda_storage(&kc_s, "key_cache")?, kc_l, cache_dtype)?;
        let (vc_ptr, _vc_g) =
            fp8_cache_ptr(cuda_storage(&vc_s, "value_cache")?, vc_l, cache_dtype)?;
        let (out_ptr, _out_g) = float_ptr(cuda_storage(&out_s, "out")?, out_l, q_dtype)?;
        let (indptr_ptr, _g1) = slice_ptr(
            cuda_storage(&indptr_s, "paged_kv_indptr")?.as_cuda_slice::<i32>()?,
            indptr_l.start_offset(),
        );
        let (indices_ptr, _g2) = slice_ptr(
            cuda_storage(&indices_s, "paged_kv_indices")?.as_cuda_slice::<i32>()?,
            indices_l.start_offset(),
        );
        let (last_ptr, _g3) = slice_ptr(
            cuda_storage(&last_s, "paged_kv_last_page_len")?.as_cuda_slice::<i32>()?,
            last_l.start_offset(),
        );
        let (req_ptr, _g4) = slice_ptr(
            cuda_storage(&req_s, "request_indices")?.as_cuda_slice::<i32>()?,
            req_l.start_offset(),
        );
        let (tile_ptr, _g5) = slice_ptr(
            cuda_storage(&tile_s, "kv_tile_indices")?.as_cuda_slice::<i32>()?,
            tile_l.start_offset(),
        );
        let (o_ind_ptr, _g6) = slice_ptr(
            cuda_storage(&o_ind_s, "o_indptr")?.as_cuda_slice::<i32>()?,
            o_ind_l.start_offset(),
        );
        let (chunk_ptr, _g7) = slice_ptr(
            cuda_storage(&chunk_s, "kv_chunk_size")?.as_cuda_slice::<i32>()?,
            chunk_l.start_offset(),
        );
        let (mask_ptr, _g8) = slice_ptr(
            cuda_storage(&mask_s, "block_valid_mask")?.as_cuda_slice::<u8>()?,
            mask_l.start_offset(),
        );

        let ks_storage = k_scale.map(|t| t.storage_and_layout());
        let vs_storage = v_scale.map(|t| t.storage_and_layout());
        let (k_scale_ptr, _ks_g) = optional_scale_ptr(&ks_storage, "k_scale")?;
        let (v_scale_ptr, _vs_g) = optional_scale_ptr(&vs_storage, "v_scale")?;

        let tmp_v_storage = tmp_v.as_ref().map(|t| t.storage_and_layout());
        let tmp_s_storage = tmp_s.as_ref().map(|t| t.storage_and_layout());
        let (tmp_v_ptr, _tmp_v_g) = if let Some((ref s, l)) = tmp_v_storage {
            let (p, g) = float_ptr(cuda_storage(s, "tmp_v")?, l, q_dtype)?;
            (p, Some(g))
        } else {
            (0, None)
        };
        let (tmp_s_ptr, _tmp_s_g) = if let Some((ref s, l)) = tmp_s_storage {
            let (p, g) = slice_ptr(
                cuda_storage(s, "tmp_s")?.as_cuda_slice::<f32>()?,
                l.start_offset(),
            );
            (p, Some(g))
        } else {
            (0, None)
        };

        let status = unsafe {
            ffi_flashinfer_decode_fp8(
                q_ptr as *const core::ffi::c_void,
                kc_ptr as *const core::ffi::c_void,
                vc_ptr as *const core::ffi::c_void,
                k_scale_ptr,
                v_scale_ptr,
                indptr_ptr as *const i32,
                indices_ptr as *const i32,
                last_ptr as *const i32,
                req_ptr as *const i32,
                tile_ptr as *const i32,
                o_ind_ptr as *const i32,
                chunk_ptr as *const i32,
                mask_ptr as *const u8,
                out_ptr as *const core::ffi::c_void,
                tmp_v_ptr as *const core::ffi::c_void,
                tmp_s_ptr as *const core::ffi::c_void,
                batch_size as i32,
                padded_batch_size as i32,
                num_qo_heads as i32,
                num_kv_heads as i32,
                head_size as i32,
                page_size as i32,
                q_l.stride()[0] as i32,
                q_l.stride()[1] as i32,
                sm_scale,
                window_left.map_or(-1, |w| w as i32),
                logits_soft_cap.unwrap_or(0.0),
                q_code,
                layout.code(),
                use_tensor_cores,
                q_s.device().cuda_stream().cu_stream(),
            )
        };
        if status != 0 {
            hanzo_ml::bail!("flashinfer_decode_fp8 rejected this layer; see stderr for the reason");
        }
    }

    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn flashinfer_prefill_fp8(
    query: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    k_scale: Option<&Tensor>,
    v_scale: Option<&Tensor>,
    paged_kv_indptr: &Tensor,
    paged_kv_indices: &Tensor,
    paged_kv_last_page_len: &Tensor,
    q_indptr: &Tensor,
    request_indices: &Tensor,
    qo_tile_indices: &Tensor,
    kv_tile_indices: &Tensor,
    o_indptr: &Tensor,
    kv_chunk_size: &Tensor,
    block_valid_mask: &Tensor,
    batch_size: usize,
    sm_scale: f32,
    window_left: Option<usize>,
    logits_soft_cap: Option<f32>,
    layout: FlashInferKvLayout,
) -> Result<Tensor> {
    if !crate::cuda::USE_FP8 {
        hanzo_ml::bail!("FP8 is not supported in this CUDA build.");
    }
    let q_dtype = query.dtype();
    if !is_flashinfer_fp8_q_dtype(q_dtype) {
        hanzo_ml::bail!("flashinfer_prefill_fp8 only supports f16/bf16 query (got {q_dtype:?})");
    }
    let cache_dtype = key_cache.dtype();
    if !is_flashinfer_fp8_kv_dtype(cache_dtype) || value_cache.dtype() != cache_dtype {
        hanzo_ml::bail!(
            "flashinfer_prefill_fp8 expects matching F8E4M3/U8 caches, got {:?} and {:?}",
            key_cache.dtype(),
            value_cache.dtype()
        );
    }
    validate_optional_scale(k_scale, "k_scale")?;
    validate_optional_scale(v_scale, "v_scale")?;

    for (name, tensor) in [
        ("paged_kv_indptr", paged_kv_indptr),
        ("paged_kv_indices", paged_kv_indices),
        ("paged_kv_last_page_len", paged_kv_last_page_len),
        ("q_indptr", q_indptr),
        ("request_indices", request_indices),
        ("qo_tile_indices", qo_tile_indices),
        ("kv_tile_indices", kv_tile_indices),
        ("o_indptr", o_indptr),
        ("kv_chunk_size", kv_chunk_size),
    ] {
        if tensor.dtype() != DType::I32 {
            hanzo_ml::bail!("flashinfer_prefill_fp8 expects {name} to be i32");
        }
    }
    if block_valid_mask.dtype() != DType::U8 {
        hanzo_ml::bail!("flashinfer_prefill_fp8 expects block_valid_mask to be u8");
    }

    let (total_q, num_qo_heads, head_size) = query.dims3()?;
    if !supports_flashinfer_fp8_head_size(head_size) {
        hanzo_ml::bail!("flashinfer_prefill_fp8 received unsupported head_size {head_size}");
    }
    if value_cache.dims4()? != key_cache.dims4()? {
        hanzo_ml::bail!("flashinfer_prefill_fp8 cache shape mismatch");
    }
    let (_, num_kv_heads, page_size, cache_head_size) = layout.unpack_dims4(key_cache.dims4()?);
    if cache_head_size != head_size {
        hanzo_ml::bail!(
            "flashinfer_prefill_fp8 cache shape {:?} incompatible with query {:?}",
            key_cache.shape(),
            query.shape()
        );
    }
    let padded_batch_size = request_indices.dims1()?;
    if paged_kv_indptr.dims1()? != batch_size + 1
        || paged_kv_last_page_len.dims1()? != batch_size
        || q_indptr.dims1()? != batch_size + 1
        || qo_tile_indices.dims1()? != padded_batch_size
        || kv_tile_indices.dims1()? != padded_batch_size
        || o_indptr.dims1()? != batch_size + 1
        || kv_chunk_size.dims1()? != 1
        || block_valid_mask.dims1()? != padded_batch_size
    {
        hanzo_ml::bail!("flashinfer_prefill_fp8 metadata shapes are invalid");
    }

    let out =
        unsafe { Tensor::empty((total_q, num_qo_heads, head_size), q_dtype, query.device())? };

    {
        let q_code = q_dtype_code(q_dtype, "flashinfer_prefill_fp8")?;
        let (q_s, q_l) = query.storage_and_layout();
        let (kc_s, kc_l) = key_cache.storage_and_layout();
        let (vc_s, vc_l) = value_cache.storage_and_layout();
        let (indptr_s, indptr_l) = paged_kv_indptr.storage_and_layout();
        let (indices_s, indices_l) = paged_kv_indices.storage_and_layout();
        let (last_s, last_l) = paged_kv_last_page_len.storage_and_layout();
        let (q_ind_s, q_ind_l) = q_indptr.storage_and_layout();
        let (req_s, req_l) = request_indices.storage_and_layout();
        let (qo_tile_s, qo_tile_l) = qo_tile_indices.storage_and_layout();
        let (kv_tile_s, kv_tile_l) = kv_tile_indices.storage_and_layout();
        let (o_ind_s, o_ind_l) = o_indptr.storage_and_layout();
        let (chunk_s, chunk_l) = kv_chunk_size.storage_and_layout();
        let (mask_s, mask_l) = block_valid_mask.storage_and_layout();
        let (out_s, out_l) = out.storage_and_layout();

        let q_s = cuda_storage(&q_s, "query")?;
        let (q_ptr, _q_g) = float_ptr(q_s, q_l, q_dtype)?;
        let (kc_ptr, _kc_g) = fp8_cache_ptr(cuda_storage(&kc_s, "key_cache")?, kc_l, cache_dtype)?;
        let (vc_ptr, _vc_g) =
            fp8_cache_ptr(cuda_storage(&vc_s, "value_cache")?, vc_l, cache_dtype)?;
        let (out_ptr, _out_g) = float_ptr(cuda_storage(&out_s, "out")?, out_l, q_dtype)?;
        let (indptr_ptr, _g1) = slice_ptr(
            cuda_storage(&indptr_s, "paged_kv_indptr")?.as_cuda_slice::<i32>()?,
            indptr_l.start_offset(),
        );
        let (indices_ptr, _g2) = slice_ptr(
            cuda_storage(&indices_s, "paged_kv_indices")?.as_cuda_slice::<i32>()?,
            indices_l.start_offset(),
        );
        let (last_ptr, _g3) = slice_ptr(
            cuda_storage(&last_s, "paged_kv_last_page_len")?.as_cuda_slice::<i32>()?,
            last_l.start_offset(),
        );
        let (q_ind_ptr, _g4) = slice_ptr(
            cuda_storage(&q_ind_s, "q_indptr")?.as_cuda_slice::<i32>()?,
            q_ind_l.start_offset(),
        );
        let (req_ptr, _g5) = slice_ptr(
            cuda_storage(&req_s, "request_indices")?.as_cuda_slice::<i32>()?,
            req_l.start_offset(),
        );
        let (qo_tile_ptr, _g6) = slice_ptr(
            cuda_storage(&qo_tile_s, "qo_tile_indices")?.as_cuda_slice::<i32>()?,
            qo_tile_l.start_offset(),
        );
        let (kv_tile_ptr, _g7) = slice_ptr(
            cuda_storage(&kv_tile_s, "kv_tile_indices")?.as_cuda_slice::<i32>()?,
            kv_tile_l.start_offset(),
        );
        let (o_ind_ptr, _g8) = slice_ptr(
            cuda_storage(&o_ind_s, "o_indptr")?.as_cuda_slice::<i32>()?,
            o_ind_l.start_offset(),
        );
        let (chunk_ptr, _g9) = slice_ptr(
            cuda_storage(&chunk_s, "kv_chunk_size")?.as_cuda_slice::<i32>()?,
            chunk_l.start_offset(),
        );
        let (mask_ptr, _g10) = slice_ptr(
            cuda_storage(&mask_s, "block_valid_mask")?.as_cuda_slice::<u8>()?,
            mask_l.start_offset(),
        );

        let ks_storage = k_scale.map(|t| t.storage_and_layout());
        let vs_storage = v_scale.map(|t| t.storage_and_layout());
        let (k_scale_ptr, _ks_g) = optional_scale_ptr(&ks_storage, "k_scale")?;
        let (v_scale_ptr, _vs_g) = optional_scale_ptr(&vs_storage, "v_scale")?;

        let status = unsafe {
            ffi_flashinfer_prefill_fp8(
                q_ptr as *const core::ffi::c_void,
                kc_ptr as *const core::ffi::c_void,
                vc_ptr as *const core::ffi::c_void,
                k_scale_ptr,
                v_scale_ptr,
                indptr_ptr as *const i32,
                indices_ptr as *const i32,
                last_ptr as *const i32,
                q_ind_ptr as *const i32,
                req_ptr as *const i32,
                qo_tile_ptr as *const i32,
                kv_tile_ptr as *const i32,
                o_ind_ptr as *const i32,
                chunk_ptr as *const i32,
                mask_ptr as *const u8,
                out_ptr as *const core::ffi::c_void,
                batch_size as i32,
                padded_batch_size as i32,
                total_q as i32,
                num_qo_heads as i32,
                num_kv_heads as i32,
                head_size as i32,
                page_size as i32,
                q_l.stride()[0] as i32,
                q_l.stride()[1] as i32,
                sm_scale,
                window_left.map_or(-1, |w| w as i32),
                logits_soft_cap.unwrap_or(0.0),
                q_code,
                layout.code(),
                q_s.device().cuda_stream().cu_stream(),
            )
        };
        if status != 0 {
            hanzo_ml::bail!("flashinfer_prefill_fp8 failed with status {status}");
        }
    }

    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn flashinfer_decode_scaled(
    query: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    k_scale: Option<&Tensor>,
    v_scale: Option<&Tensor>,
    paged_kv_indptr: &Tensor,
    paged_kv_indices: &Tensor,
    paged_kv_last_page_len: &Tensor,
    request_indices: &Tensor,
    kv_tile_indices: &Tensor,
    o_indptr: &Tensor,
    kv_chunk_size: &Tensor,
    block_valid_mask: &Tensor,
    sm_scale: f32,
    window_left: Option<usize>,
    logits_soft_cap: Option<f32>,
    layout: FlashInferKvLayout,
    use_tensor_cores: bool,
) -> Result<Tensor> {
    if is_flashinfer_fp8_kv_dtype(key_cache.dtype())
        || is_flashinfer_fp8_kv_dtype(value_cache.dtype())
    {
        return flashinfer_decode_fp8(
            query,
            key_cache,
            value_cache,
            k_scale,
            v_scale,
            paged_kv_indptr,
            paged_kv_indices,
            paged_kv_last_page_len,
            request_indices,
            kv_tile_indices,
            o_indptr,
            kv_chunk_size,
            block_valid_mask,
            sm_scale,
            window_left,
            logits_soft_cap,
            layout,
            use_tensor_cores,
        );
    }
    if layout != FlashInferKvLayout::Hnd {
        hanzo_ml::bail!(
            "flashinfer_decode only supports HND layout for non-FP8 caches (got {layout:?})"
        );
    }
    crate::cuda::backend::flashinfer::flashinfer_decode(
        query,
        key_cache,
        value_cache,
        paged_kv_indptr,
        paged_kv_indices,
        paged_kv_last_page_len,
        request_indices,
        kv_tile_indices,
        o_indptr,
        kv_chunk_size,
        block_valid_mask,
        sm_scale,
        window_left,
        logits_soft_cap,
        use_tensor_cores,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn flashinfer_prefill_scaled(
    query: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    k_scale: Option<&Tensor>,
    v_scale: Option<&Tensor>,
    paged_kv_indptr: &Tensor,
    paged_kv_indices: &Tensor,
    paged_kv_last_page_len: &Tensor,
    q_indptr: &Tensor,
    request_indices: &Tensor,
    qo_tile_indices: &Tensor,
    kv_tile_indices: &Tensor,
    o_indptr: &Tensor,
    kv_chunk_size: &Tensor,
    block_valid_mask: &Tensor,
    batch_size: usize,
    sm_scale: f32,
    window_left: Option<usize>,
    logits_soft_cap: Option<f32>,
    layout: FlashInferKvLayout,
) -> Result<Tensor> {
    if is_flashinfer_fp8_kv_dtype(key_cache.dtype())
        || is_flashinfer_fp8_kv_dtype(value_cache.dtype())
    {
        return flashinfer_prefill_fp8(
            query,
            key_cache,
            value_cache,
            k_scale,
            v_scale,
            paged_kv_indptr,
            paged_kv_indices,
            paged_kv_last_page_len,
            q_indptr,
            request_indices,
            qo_tile_indices,
            kv_tile_indices,
            o_indptr,
            kv_chunk_size,
            block_valid_mask,
            batch_size,
            sm_scale,
            window_left,
            logits_soft_cap,
            layout,
        );
    }
    if layout != FlashInferKvLayout::Hnd {
        hanzo_ml::bail!(
            "flashinfer_prefill only supports HND layout for non-FP8 caches (got {layout:?})"
        );
    }
    crate::cuda::backend::flashinfer::flashinfer_prefill(
        query,
        key_cache,
        value_cache,
        paged_kv_indptr,
        paged_kv_indices,
        paged_kv_last_page_len,
        q_indptr,
        request_indices,
        qo_tile_indices,
        kv_tile_indices,
        o_indptr,
        kv_chunk_size,
        block_valid_mask,
        batch_size,
        sm_scale,
        window_left,
        logits_soft_cap,
    )
}
