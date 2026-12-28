use crate::cuda::backend::flashinfer::is_flashinfer_cache;
use crate::cuda::backend::flashinfer_fp8_cache::gather_kv_cache_flashinfer_scaled;
use crate::cuda::backend::slice_ptr;
use crate::cuda::ffi::{
    gather_kv_cache as ffi_gather_kv_cache, gather_kv_cache_packed as ffi_gather_kv_cache_packed,
    gather_kv_cache_tail_into as ffi_gather_kv_cache_tail_into,
};
use crate::fp8_flashinfer::FlashInferKvLayout;
use crate::kv_quant::PackedKvFormat;
use float8::F8E4M3;
use hanzo_ml::backend::BackendStorage;
use hanzo_ml::{DType, IndexOp, Result, Storage, Tensor};

pub fn gather_kv_cache(
    key_cache: &Tensor,   // [num_blocks, kv_heads, head_size/x, block_size, x]
    value_cache: &Tensor, // [num_blocks, kv_heads, head_size, block_size]
    k_scale: Option<&Tensor>,
    v_scale: Option<&Tensor>,
    block_table: &Tensor, // [batch, max_blocks]
    cu_seq_lens: &Tensor, // [batch + 1]
    out_dtype: DType,
) -> Result<(Tensor, Tensor)> {
    if is_flashinfer_cache(key_cache, value_cache) {
        return gather_kv_cache_flashinfer_scaled(
            key_cache,
            value_cache,
            k_scale,
            v_scale,
            block_table,
            cu_seq_lens,
            out_dtype,
            FlashInferKvLayout::Hnd,
        );
    }

    let cache_dtype = key_cache.dtype();
    if value_cache.dtype() != cache_dtype {
        hanzo_ml::bail!(
            "gather_kv_cache expects matching cache dtypes, got {:?} and {:?}",
            cache_dtype,
            value_cache.dtype()
        );
    }

    let block_table = block_table.contiguous()?;
    let cu_seq_lens = cu_seq_lens.contiguous()?;

    if !matches!(block_table.dtype(), DType::I32 | DType::U32) {
        hanzo_ml::bail!(
            "gather_kv_cache expects i32/u32 block_table (got {:?})",
            block_table.dtype()
        );
    }
    if !matches!(cu_seq_lens.dtype(), DType::I32 | DType::U32) {
        hanzo_ml::bail!(
            "gather_kv_cache expects i32/u32 cu_seq_lens (got {:?})",
            cu_seq_lens.dtype()
        );
    }

    if cache_dtype == DType::U32 {
        let k_dims5 = key_cache.dims5()?;
        let v_dims4 = value_cache.dims4()?;
        let fmt = PackedKvFormat::from_cache_shapes(k_dims5, v_dims4).ok_or_else(|| {
            hanzo_ml::Error::Msg(format!(
                "unrecognized packed U32 KV cache shapes: key_cache={k_dims5:?}, value_cache={v_dims4:?}"
            ))
        })?;
        let is_q3: u32 = match fmt {
            PackedKvFormat::Q4 { .. } => 0,
            PackedKvFormat::Q3 { .. } => 1,
            PackedKvFormat::Int8 { .. } => {
                hanzo_ml::bail!(
                    "Int8 U32 KV cache gather is not supported on CUDA; use Q4, Q3, or F8E4M3"
                )
            }
        };
        let num_kv_heads = k_dims5.1;
        let block_size = k_dims5.2;
        let head_size = fmt.head_size();
        let cu_seq_lens_len = cu_seq_lens.dims1()?;
        let num_seqs = cu_seq_lens_len - 1;
        let num_tokens = if cu_seq_lens.dtype() == DType::I32 {
            cu_seq_lens.i(cu_seq_lens_len - 1)?.to_scalar::<i32>()? as usize
        } else {
            cu_seq_lens.i(cu_seq_lens_len - 1)?.to_scalar::<u32>()? as usize
        };
        if num_tokens == 0 {
            return Ok((
                Tensor::zeros((0, num_kv_heads, head_size), out_dtype, key_cache.device())?,
                Tensor::zeros((0, num_kv_heads, head_size), out_dtype, key_cache.device())?,
            ));
        }
        let k_out = Tensor::zeros(
            (num_tokens, num_kv_heads, head_size),
            out_dtype,
            key_cache.device(),
        )?;
        let v_out = Tensor::zeros(
            (num_tokens, num_kv_heads, head_size),
            out_dtype,
            key_cache.device(),
        )?;
        let out_dtype_code: u32 = match out_dtype {
            DType::F16 => 0,
            DType::BF16 => 1,
            DType::F32 => 2,
            other => hanzo_ml::bail!(
                "gather_kv_cache only supports f16, bf16, f32 output (got {other:?})"
            ),
        };
        {
            let (kc_s, kc_l) = key_cache.storage_and_layout();
            let kc_s = match &*kc_s {
                Storage::Cuda(s) => s,
                _ => hanzo_ml::bail!("key_cache must be a cuda tensor"),
            };
            let (vc_s, vc_l) = value_cache.storage_and_layout();
            let vc_s = match &*vc_s {
                Storage::Cuda(s) => s,
                _ => hanzo_ml::bail!("value_cache must be a cuda tensor"),
            };
            let (kc_ptr, _kc_guard) = slice_ptr(kc_s.as_cuda_slice::<u32>()?, kc_l.start_offset());
            let (vc_ptr, _vc_guard) = slice_ptr(vc_s.as_cuda_slice::<u32>()?, vc_l.start_offset());

            let (ko_s, ko_l) = k_out.storage_and_layout();
            let ko_s = match &*ko_s {
                Storage::Cuda(s) => s,
                _ => hanzo_ml::bail!("k_out must be a cuda tensor"),
            };
            let (vo_s, vo_l) = v_out.storage_and_layout();
            let vo_s = match &*vo_s {
                Storage::Cuda(s) => s,
                _ => hanzo_ml::bail!("v_out must be a cuda tensor"),
            };
            let (ko_ptr, _ko_guard) = match out_dtype {
                DType::F16 => slice_ptr(ko_s.as_cuda_slice::<half::f16>()?, ko_l.start_offset()),
                DType::BF16 => slice_ptr(ko_s.as_cuda_slice::<half::bf16>()?, ko_l.start_offset()),
                DType::F32 => slice_ptr(ko_s.as_cuda_slice::<f32>()?, ko_l.start_offset()),
                _ => unreachable!(),
            };
            let (vo_ptr, _vo_guard) = match out_dtype {
                DType::F16 => slice_ptr(vo_s.as_cuda_slice::<half::f16>()?, vo_l.start_offset()),
                DType::BF16 => slice_ptr(vo_s.as_cuda_slice::<half::bf16>()?, vo_l.start_offset()),
                DType::F32 => slice_ptr(vo_s.as_cuda_slice::<f32>()?, vo_l.start_offset()),
                _ => unreachable!(),
            };
            let (bt_s, bt_l) = block_table.storage_and_layout();
            let bt_s = match &*bt_s {
                Storage::Cuda(s) => s,
                _ => hanzo_ml::bail!("block_table must be a cuda tensor"),
            };
            let (bt_ptr, _bt_guard) = slice_ptr(bt_s.as_cuda_slice::<u32>()?, bt_l.start_offset());
            let (cu_s, cu_l) = cu_seq_lens.storage_and_layout();
            let cu_s = match &*cu_s {
                Storage::Cuda(s) => s,
                _ => hanzo_ml::bail!("cu_seq_lens must be a cuda tensor"),
            };
            let (cu_ptr, _cu_guard) = if cu_seq_lens.dtype() == DType::I32 {
                slice_ptr(cu_s.as_cuda_slice::<i32>()?, cu_l.start_offset())
            } else {
                slice_ptr(cu_s.as_cuda_slice::<u32>()?, cu_l.start_offset())
            };
            let (_, block_table_stride) = bt_l.shape().dims2()?;
            let dev = kc_s.device();
            unsafe {
                ffi_gather_kv_cache_packed(
                    kc_ptr as *const core::ffi::c_void,
                    vc_ptr as *const core::ffi::c_void,
                    ko_ptr as *const core::ffi::c_void,
                    vo_ptr as *const core::ffi::c_void,
                    bt_ptr as *const i32,
                    cu_ptr as *const i32,
                    num_tokens as i32,
                    num_seqs as i32,
                    block_size as i32,
                    block_table_stride as i32,
                    num_kv_heads as i32,
                    head_size as i32,
                    fmt.key_words_per_token() as i32,
                    fmt.value_words_per_token() as i32,
                    is_q3,
                    out_dtype_code,
                    dev.cuda_stream().cu_stream(),
                );
            }
        }
        return Ok((k_out, v_out));
    }

    // Extract dimensions from cache shapes
    let k_dims = key_cache.dims5()?;
    let num_kv_heads = k_dims.1;
    let head_size_over_x = k_dims.2;
    let block_size = k_dims.3;
    let x = k_dims.4;
    let head_size = head_size_over_x * x;

    // num_tokens = cu_seq_lens[-1], num_seqs = len(cu_seq_lens) - 1
    let cu_seq_lens_len = cu_seq_lens.dims1()?;
    let num_seqs = cu_seq_lens_len - 1;
    let num_tokens = if cu_seq_lens.dtype() == DType::I32 {
        cu_seq_lens.i(cu_seq_lens_len - 1)?.to_scalar::<i32>()? as usize
    } else {
        cu_seq_lens.i(cu_seq_lens_len - 1)?.to_scalar::<u32>()? as usize
    };

    if num_tokens == 0 {
        let k_out = Tensor::zeros((0, num_kv_heads, head_size), out_dtype, key_cache.device())?;
        let v_out = Tensor::zeros((0, num_kv_heads, head_size), out_dtype, key_cache.device())?;
        return Ok((k_out, v_out));
    }

    let k_out = Tensor::zeros(
        (num_tokens, num_kv_heads, head_size),
        out_dtype,
        key_cache.device(),
    )?;
    let v_out = Tensor::zeros(
        (num_tokens, num_kv_heads, head_size),
        out_dtype,
        key_cache.device(),
    )?;

    let out_dtype_code: u32 = match out_dtype {
        DType::F16 => 0,
        DType::BF16 => 1,
        DType::F32 => 2,
        other => {
            hanzo_ml::bail!("gather_kv_cache only supports f16, bf16, f32 output (got {other:?})")
        }
    };
    let cache_dtype_code: u32 = match cache_dtype {
        DType::F16 => 0,
        DType::BF16 => 1,
        DType::F32 => 2,
        DType::F8E4M3 => 3,
        other => hanzo_ml::bail!(
            "gather_kv_cache only supports f16, bf16, f32, f8e4m3 cache (got {other:?})"
        ),
    };

    // Scope all storage borrows so k_out/v_out can be moved in the return.
    {
        let (kc_s, kc_l) = key_cache.storage_and_layout();
        let kc_s = match &*kc_s {
            Storage::Cuda(s) => s,
            _ => hanzo_ml::bail!("key_cache must be a cuda tensor"),
        };
        let (vc_s, vc_l) = value_cache.storage_and_layout();
        let vc_s = match &*vc_s {
            Storage::Cuda(s) => s,
            _ => hanzo_ml::bail!("value_cache must be a cuda tensor"),
        };

        // Get cache pointers - handle FP8 vs regular dtype
        let (kc_ptr, _kc_guard) = if cache_dtype_code == 3 {
            slice_ptr(kc_s.as_cuda_slice::<F8E4M3>()?, kc_l.start_offset())
        } else {
            match cache_dtype {
                DType::F16 => slice_ptr(kc_s.as_cuda_slice::<half::f16>()?, kc_l.start_offset()),
                DType::BF16 => slice_ptr(kc_s.as_cuda_slice::<half::bf16>()?, kc_l.start_offset()),
                DType::F32 => slice_ptr(kc_s.as_cuda_slice::<f32>()?, kc_l.start_offset()),
                _ => unreachable!(),
            }
        };
        let (vc_ptr, _vc_guard) = if cache_dtype_code == 3 {
            slice_ptr(vc_s.as_cuda_slice::<F8E4M3>()?, vc_l.start_offset())
        } else {
            match cache_dtype {
                DType::F16 => slice_ptr(vc_s.as_cuda_slice::<half::f16>()?, vc_l.start_offset()),
                DType::BF16 => slice_ptr(vc_s.as_cuda_slice::<half::bf16>()?, vc_l.start_offset()),
                DType::F32 => slice_ptr(vc_s.as_cuda_slice::<f32>()?, vc_l.start_offset()),
                _ => unreachable!(),
            }
        };

        // Get output pointers
        let (ko_s, ko_l) = k_out.storage_and_layout();
        let ko_s = match &*ko_s {
            Storage::Cuda(s) => s,
            _ => hanzo_ml::bail!("k_out must be a cuda tensor"),
        };
        let (vo_s, vo_l) = v_out.storage_and_layout();
        let vo_s = match &*vo_s {
            Storage::Cuda(s) => s,
            _ => hanzo_ml::bail!("v_out must be a cuda tensor"),
        };
        let (ko_ptr, _ko_guard) = match out_dtype {
            DType::F16 => slice_ptr(ko_s.as_cuda_slice::<half::f16>()?, ko_l.start_offset()),
            DType::BF16 => slice_ptr(ko_s.as_cuda_slice::<half::bf16>()?, ko_l.start_offset()),
            DType::F32 => slice_ptr(ko_s.as_cuda_slice::<f32>()?, ko_l.start_offset()),
            _ => unreachable!(),
        };
        let (vo_ptr, _vo_guard) = match out_dtype {
            DType::F16 => slice_ptr(vo_s.as_cuda_slice::<half::f16>()?, vo_l.start_offset()),
            DType::BF16 => slice_ptr(vo_s.as_cuda_slice::<half::bf16>()?, vo_l.start_offset()),
            DType::F32 => slice_ptr(vo_s.as_cuda_slice::<f32>()?, vo_l.start_offset()),
            _ => unreachable!(),
        };

        // Block table and cu_seq_lens
        let (bt_s, bt_l) = block_table.storage_and_layout();
        let bt_s = match &*bt_s {
            Storage::Cuda(s) => s,
            _ => hanzo_ml::bail!("block_table must be a cuda tensor"),
        };
        let (bt_ptr, _bt_guard) = slice_ptr(bt_s.as_cuda_slice::<u32>()?, bt_l.start_offset());

        let (cu_s, cu_l) = cu_seq_lens.storage_and_layout();
        let cu_s = match &*cu_s {
            Storage::Cuda(s) => s,
            _ => hanzo_ml::bail!("cu_seq_lens must be a cuda tensor"),
        };
        let (cu_ptr, _cu_guard) = if cu_seq_lens.dtype() == DType::I32 {
            slice_ptr(cu_s.as_cuda_slice::<i32>()?, cu_l.start_offset())
        } else {
            slice_ptr(cu_s.as_cuda_slice::<u32>()?, cu_l.start_offset())
        };

        // Scale pointers, hoist storage guards so they outlive the pointers
        let _ks_storage = k_scale.map(|ks| ks.storage_and_layout());
        let (k_scale_ptr, _ks_guard) = if let Some((ref s, l)) = _ks_storage {
            let s = match &**s {
                Storage::Cuda(s) => s,
                _ => hanzo_ml::bail!("k_scale must be a cuda tensor"),
            };
            let (ptr, guard) = slice_ptr(s.as_cuda_slice::<f32>()?, l.start_offset());
            (ptr as *const f32, Some(guard))
        } else {
            (std::ptr::null(), None)
        };
        let _vs_storage = v_scale.map(|vs| vs.storage_and_layout());
        let (v_scale_ptr, _vs_guard) = if let Some((ref s, l)) = _vs_storage {
            let s = match &**s {
                Storage::Cuda(s) => s,
                _ => hanzo_ml::bail!("v_scale must be a cuda tensor"),
            };
            let (ptr, guard) = slice_ptr(s.as_cuda_slice::<f32>()?, l.start_offset());
            (ptr as *const f32, Some(guard))
        } else {
            (std::ptr::null(), None)
        };

        let (_, block_table_stride) = bt_l.shape().dims2()?;

        let dev = kc_s.device();

        unsafe {
            ffi_gather_kv_cache(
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
                x as i32,
                dev.cuda_stream().cu_stream(),
                out_dtype_code,
                cache_dtype_code,
            );
        }
    }

    Ok((k_out, v_out))
}

#[allow(clippy::too_many_arguments)]
pub fn gather_kv_cache_tail_into(
    key_cache: &Tensor,   // [num_blocks, kv_heads, head_size/x, block_size, x]
    value_cache: &Tensor, // [num_blocks, kv_heads, head_size, block_size]
    k_out: &Tensor,       // pre-allocated [1, h_kv, tail_cap, d]
    v_out: &Tensor,       // pre-allocated [1, h_kv, tail_cap, d]
    k_scale: Option<&Tensor>,
    v_scale: Option<&Tensor>,
    block_table: &Tensor, // [1, max_blocks] i32 or u32
    tail_step: &Tensor,   // [2] u32: [tail_start, tail_valid_len]
    tail_cap: usize,
) -> Result<()> {
    let cache_dtype = key_cache.dtype();
    if value_cache.dtype() != cache_dtype {
        hanzo_ml::bail!(
            "gather_kv_cache_tail_into expects matching cache dtypes, got {:?} and {:?}",
            cache_dtype,
            value_cache.dtype()
        );
    }

    let out_dtype = k_out.dtype();
    if v_out.dtype() != out_dtype {
        hanzo_ml::bail!(
            "gather_kv_cache_tail_into expects matching output dtypes, got {:?} and {:?}",
            out_dtype,
            v_out.dtype()
        );
    }
    if !key_cache.is_contiguous() || !value_cache.is_contiguous() {
        hanzo_ml::bail!("gather_kv_cache_tail_into expects contiguous key_cache and value_cache");
    }
    if !k_out.is_contiguous() || !v_out.is_contiguous() {
        hanzo_ml::bail!("gather_kv_cache_tail_into expects contiguous k_out and v_out");
    }

    let k_dims = key_cache.dims5()?;
    let v_dims = value_cache.dims4()?;
    let num_kv_heads = k_dims.1;
    let head_size_over_x = k_dims.2;
    let block_size = k_dims.3;
    let x = k_dims.4;
    let head_size = head_size_over_x * x;
    if num_kv_heads == 0 || head_size == 0 || block_size == 0 || x == 0 {
        hanzo_ml::bail!(
            "gather_kv_cache_tail_into expects non-zero dimensions (got num_kv_heads={num_kv_heads}, head_size={head_size}, block_size={block_size}, x={x})"
        );
    }
    if v_dims.0 != k_dims.0
        || v_dims.1 != num_kv_heads
        || v_dims.2 != head_size
        || v_dims.3 != block_size
    {
        hanzo_ml::bail!(
            "gather_kv_cache_tail_into shape mismatch between key_cache {k_dims:?} and value_cache {v_dims:?}"
        );
    }

    let expected_out = (1, num_kv_heads, tail_cap, head_size);
    if k_out.dims4()? != expected_out || v_out.dims4()? != expected_out {
        hanzo_ml::bail!(
            "gather_kv_cache_tail_into expects k_out/v_out shape {expected_out:?}, got {:?} and {:?}",
            k_out.dims4()?,
            v_out.dims4()?
        );
    }

    if !block_table.is_contiguous() {
        hanzo_ml::bail!("gather_kv_cache_tail_into expects contiguous block_table");
    }
    if !matches!(block_table.dtype(), DType::I32 | DType::U32) {
        hanzo_ml::bail!(
            "gather_kv_cache_tail_into expects i32/u32 block_table (got {:?})",
            block_table.dtype()
        );
    }
    let (bt_batch, _) = block_table.dims2()?;
    if bt_batch != 1 {
        hanzo_ml::bail!(
            "gather_kv_cache_tail_into expects block_table batch size 1 (got {bt_batch})"
        );
    }

    if !tail_step.is_contiguous() {
        hanzo_ml::bail!("gather_kv_cache_tail_into expects contiguous tail_step");
    }
    if tail_step.dtype() != DType::U32 {
        hanzo_ml::bail!(
            "gather_kv_cache_tail_into expects u32 tail_step (got {:?})",
            tail_step.dtype()
        );
    }
    if tail_step.dims1()? != 2 {
        hanzo_ml::bail!(
            "gather_kv_cache_tail_into expects tail_step shape [2] (got {:?})",
            tail_step.shape()
        );
    }

    let out_dtype_code: u32 = match out_dtype {
        DType::F16 => 0,
        DType::BF16 => 1,
        DType::F32 => 2,
        other => hanzo_ml::bail!(
            "gather_kv_cache_tail_into only supports f16, bf16, f32 output (got {other:?})"
        ),
    };
    let cache_dtype_code: u32 = match cache_dtype {
        DType::F16 => 0,
        DType::BF16 => 1,
        DType::F32 => 2,
        DType::F8E4M3 => 3,
        other => hanzo_ml::bail!(
            "gather_kv_cache_tail_into only supports f16, bf16, f32, f8e4m3 cache (got {other:?})"
        ),
    };
    if cache_dtype != DType::F8E4M3 && cache_dtype != out_dtype {
        hanzo_ml::bail!(
            "gather_kv_cache_tail_into expects matching cache and output dtypes for non-FP8 cache, got cache={cache_dtype:?} and out={out_dtype:?}"
        );
    }
    if cache_dtype_code == 3 && (k_scale.is_none() || v_scale.is_none()) {
        hanzo_ml::bail!(
            "gather_kv_cache_tail_into requires k_scale and v_scale for F8E4M3 cache"
        );
    }

    if tail_cap == 0 {
        return Ok(());
    }

    let (kc_s, kc_l) = key_cache.storage_and_layout();
    let kc_s = match &*kc_s {
        Storage::Cuda(s) => s,
        _ => hanzo_ml::bail!("key_cache must be a cuda tensor"),
    };
    let (vc_s, vc_l) = value_cache.storage_and_layout();
    let vc_s = match &*vc_s {
        Storage::Cuda(s) => s,
        _ => hanzo_ml::bail!("value_cache must be a cuda tensor"),
    };

    let (kc_ptr, _kc_guard) = if cache_dtype_code == 3 {
        slice_ptr(kc_s.as_cuda_slice::<F8E4M3>()?, kc_l.start_offset())
    } else {
        match cache_dtype {
            DType::F16 => slice_ptr(kc_s.as_cuda_slice::<half::f16>()?, kc_l.start_offset()),
            DType::BF16 => slice_ptr(kc_s.as_cuda_slice::<half::bf16>()?, kc_l.start_offset()),
            DType::F32 => slice_ptr(kc_s.as_cuda_slice::<f32>()?, kc_l.start_offset()),
            _ => unreachable!(),
        }
    };
    let (vc_ptr, _vc_guard) = if cache_dtype_code == 3 {
        slice_ptr(vc_s.as_cuda_slice::<F8E4M3>()?, vc_l.start_offset())
    } else {
        match cache_dtype {
            DType::F16 => slice_ptr(vc_s.as_cuda_slice::<half::f16>()?, vc_l.start_offset()),
            DType::BF16 => slice_ptr(vc_s.as_cuda_slice::<half::bf16>()?, vc_l.start_offset()),
            DType::F32 => slice_ptr(vc_s.as_cuda_slice::<f32>()?, vc_l.start_offset()),
            _ => unreachable!(),
        }
    };

    let (ko_s, ko_l) = k_out.storage_and_layout();
    let ko_s = match &*ko_s {
        Storage::Cuda(s) => s,
        _ => hanzo_ml::bail!("k_out must be a cuda tensor"),
    };
    let (vo_s, vo_l) = v_out.storage_and_layout();
    let vo_s = match &*vo_s {
        Storage::Cuda(s) => s,
        _ => hanzo_ml::bail!("v_out must be a cuda tensor"),
    };
    let (ko_ptr, _ko_guard) = match out_dtype {
        DType::F16 => slice_ptr(ko_s.as_cuda_slice::<half::f16>()?, ko_l.start_offset()),
        DType::BF16 => slice_ptr(ko_s.as_cuda_slice::<half::bf16>()?, ko_l.start_offset()),
        DType::F32 => slice_ptr(ko_s.as_cuda_slice::<f32>()?, ko_l.start_offset()),
        _ => unreachable!(),
    };
    let (vo_ptr, _vo_guard) = match out_dtype {
        DType::F16 => slice_ptr(vo_s.as_cuda_slice::<half::f16>()?, vo_l.start_offset()),
        DType::BF16 => slice_ptr(vo_s.as_cuda_slice::<half::bf16>()?, vo_l.start_offset()),
        DType::F32 => slice_ptr(vo_s.as_cuda_slice::<f32>()?, vo_l.start_offset()),
        _ => unreachable!(),
    };

    let (bt_s, bt_l) = block_table.storage_and_layout();
    let bt_s = match &*bt_s {
        Storage::Cuda(s) => s,
        _ => hanzo_ml::bail!("block_table must be a cuda tensor"),
    };
    let (bt_ptr, _bt_guard) = if block_table.dtype() == DType::I32 {
        slice_ptr(bt_s.as_cuda_slice::<i32>()?, bt_l.start_offset())
    } else {
        slice_ptr(bt_s.as_cuda_slice::<u32>()?, bt_l.start_offset())
    };

    let (ts_s, ts_l) = tail_step.storage_and_layout();
    let ts_s = match &*ts_s {
        Storage::Cuda(s) => s,
        _ => hanzo_ml::bail!("tail_step must be a cuda tensor"),
    };
    let (ts_ptr, _ts_guard) = slice_ptr(ts_s.as_cuda_slice::<u32>()?, ts_l.start_offset());

    let _ks_storage = k_scale.map(|ks| ks.storage_and_layout());
    let (k_scale_ptr, _ks_guard) = if let Some((ref s, l)) = _ks_storage {
        let s = match &**s {
            Storage::Cuda(s) => s,
            _ => hanzo_ml::bail!("k_scale must be a cuda tensor"),
        };
        let (ptr, guard) = slice_ptr(s.as_cuda_slice::<f32>()?, l.start_offset());
        (ptr as *const f32, Some(guard))
    } else {
        (std::ptr::null(), None)
    };
    let _vs_storage = v_scale.map(|vs| vs.storage_and_layout());
    let (v_scale_ptr, _vs_guard) = if let Some((ref s, l)) = _vs_storage {
        let s = match &**s {
            Storage::Cuda(s) => s,
            _ => hanzo_ml::bail!("v_scale must be a cuda tensor"),
        };
        let (ptr, guard) = slice_ptr(s.as_cuda_slice::<f32>()?, l.start_offset());
        (ptr as *const f32, Some(guard))
    } else {
        (std::ptr::null(), None)
    };

    let dev = kc_s.device();
    unsafe {
        ffi_gather_kv_cache_tail_into(
            kc_ptr as *const core::ffi::c_void,
            vc_ptr as *const core::ffi::c_void,
            ko_ptr as *const core::ffi::c_void,
            vo_ptr as *const core::ffi::c_void,
            k_scale_ptr,
            v_scale_ptr,
            bt_ptr as *const i32,
            ts_ptr as *const u32,
            tail_cap as i32,
            block_size as i32,
            num_kv_heads as i32,
            head_size as i32,
            x as i32,
            dev.cuda_stream().cu_stream(),
            out_dtype_code,
            cache_dtype_code,
        );
    }

    Ok(())
}
