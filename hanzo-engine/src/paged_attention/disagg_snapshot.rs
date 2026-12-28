//! Bit-exact PagedAttention KV block snapshot export and hydration for `HZHS` v1
//! disaggregated prefill/decode handoff.
//!
//! Captures a sequence's allocated physical KV blocks from [`CacheEngine`] while preserving
//! exact tensor layout, dtype, and co-located quantization scales (`F32`, `BF16`, `F16`,
//! `F8E4M3`, packed `Int8`, and packed `Q4`), and restores them into newly allocated physical
//! blocks on a target decode engine.

use anyhow::{bail, Context, Result};
use float8::F8E4M3;
use half::{bf16, f16};
use hanzo_ml::{DType, Device, Tensor};

use crate::cluster::hybrid_state::{AttentionKvLayerState, AttentionKvPlane, KvLayout, StateDType};

use super::{CacheEngine, KVCacheManager, PagedCacheType};

/// Maps a runtime `(DType, PagedCacheType)` pair to its canonical `HZHS` v1 [`StateDType`].
pub fn ml_dtype_to_state_dtype(dtype: DType, cache_type: PagedCacheType) -> Result<StateDType> {
    match (dtype, cache_type) {
        (DType::F32, _) => Ok(StateDType::F32),
        (DType::BF16, _) => Ok(StateDType::BF16),
        (DType::F16, _) => Ok(StateDType::F16),
        (DType::F8E4M3, _) => Ok(StateDType::Fp8E4M3),
        (DType::U32, PagedCacheType::Int8) => Ok(StateDType::Int8),
        (DType::U32, PagedCacheType::Q4) => Ok(StateDType::Int4),
        (DType::U32, PagedCacheType::Q3) => bail!(
            "PagedCacheType::Q3 uses asymmetric K/V word widths not yet representable in HZHS v1"
        ),
        (other_dt, other_ct) => bail!(
            "unsupported PagedAttention KV dtype/cache_type combination ({other_dt:?}, {other_ct:?}) for HZHS v1"
        ),
    }
}

/// Converts a contiguous or strided [`Tensor`] on any device to canonical little-endian raw bytes
/// preserving exact bit patterns without precision conversion.
pub fn tensor_to_le_bytes(tensor: &Tensor) -> hanzo_ml::Result<Vec<u8>> {
    let flat = tensor
        .to_device(&Device::Cpu)?
        .contiguous()?
        .flatten_all()?;
    match flat.dtype() {
        DType::F32 => {
            let vals = flat.to_vec1::<f32>()?;
            let mut out = Vec::with_capacity(vals.len().saturating_mul(4));
            for v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        DType::BF16 => {
            let vals = flat.to_vec1::<bf16>()?;
            let mut out = Vec::with_capacity(vals.len().saturating_mul(2));
            for v in vals {
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            Ok(out)
        }
        DType::F16 => {
            let vals = flat.to_vec1::<f16>()?;
            let mut out = Vec::with_capacity(vals.len().saturating_mul(2));
            for v in vals {
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            Ok(out)
        }
        DType::F8E4M3 => {
            let vals = flat.to_vec1::<F8E4M3>()?;
            let mut out = Vec::with_capacity(vals.len());
            for v in vals {
                out.push(v.to_bits());
            }
            Ok(out)
        }
        DType::U32 => {
            let vals = flat.to_vec1::<u32>()?;
            let mut out = Vec::with_capacity(vals.len().saturating_mul(4));
            for v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        other => hanzo_ml::bail!("tensor_to_le_bytes: unsupported dtype {other:?}"),
    }
}

/// Reconstructs a [`Tensor`] of `shape` and `dtype` on `device` from canonical little-endian raw
/// bytes, preserving exact bit patterns.
pub fn tensor_from_le_bytes(
    bytes: &[u8],
    shape: &[usize],
    dtype: DType,
    device: &Device,
) -> hanzo_ml::Result<Tensor> {
    let elem_count: usize = shape
        .iter()
        .copied()
        .try_fold(1usize, usize::checked_mul)
        .ok_or_else(|| hanzo_ml::Error::Msg("tensor_from_le_bytes: shape overflow".to_string()))?;
    let expected_bytes = elem_count
        .checked_mul(dtype.size_in_bytes())
        .ok_or_else(|| {
            hanzo_ml::Error::Msg("tensor_from_le_bytes: byte count overflow".to_string())
        })?;
    if bytes.len() != expected_bytes {
        hanzo_ml::bail!(
            "tensor_from_le_bytes: expected {expected_bytes} bytes for shape {shape:?} ({dtype:?}), got {}",
            bytes.len()
        );
    }

    let cpu_tensor = match dtype {
        DType::F32 => {
            let mut vals = Vec::with_capacity(elem_count);
            for c in bytes.chunks_exact(4) {
                vals.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            Tensor::from_vec(vals, shape, &Device::Cpu)?
        }
        DType::BF16 => {
            let mut vals = Vec::with_capacity(elem_count);
            for c in bytes.chunks_exact(2) {
                vals.push(bf16::from_bits(u16::from_le_bytes([c[0], c[1]])));
            }
            Tensor::from_vec(vals, shape, &Device::Cpu)?
        }
        DType::F16 => {
            let mut vals = Vec::with_capacity(elem_count);
            for c in bytes.chunks_exact(2) {
                vals.push(f16::from_bits(u16::from_le_bytes([c[0], c[1]])));
            }
            Tensor::from_vec(vals, shape, &Device::Cpu)?
        }
        DType::F8E4M3 => {
            let vals: Vec<F8E4M3> = bytes.iter().copied().map(F8E4M3::from_bits).collect();
            Tensor::from_vec(vals, shape, &Device::Cpu)?
        }
        DType::U32 => {
            let mut vals = Vec::with_capacity(elem_count);
            for c in bytes.chunks_exact(4) {
                vals.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            Tensor::from_vec(vals, shape, &Device::Cpu)?
        }
        other => hanzo_ml::bail!("tensor_from_le_bytes: unsupported dtype {other:?}"),
    };

    if device.is_cpu() {
        Ok(cpu_tensor)
    } else {
        cpu_tensor.to_device(device)
    }
}

/// Computes `(num_kv_heads, effective_head_dim, block_bytes)` for a paged K/V tensor pair so that
/// `AttentionKvLayerState` carries the exact raw bytes of every block (including co-located
/// quantization scales for packed `Int8` and `Q4`) while satisfying `HZHS` v1 validation.
fn inspect_layer_geometry(
    k_tensor: &Tensor,
    v_tensor: &Tensor,
    block_size: usize,
    state_dtype: StateDType,
) -> Result<(u32, u32, usize)> {
    if block_size == 0 {
        bail!("paged block_size must be > 0");
    }
    let k_dims = k_tensor.dims();
    let v_dims = v_tensor.dims();
    if k_dims.len() < 3 || v_dims.len() < 3 {
        bail!("unexpected paged KV tensor ranks: K={k_dims:?}, V={v_dims:?}");
    }
    if k_dims[0] != v_dims[0] {
        bail!(
            "mismatched num_gpu_blocks between K ({}) and V ({})",
            k_dims[0],
            v_dims[0]
        );
    }

    let k_block_elems: usize = k_dims[1..].iter().product();
    let v_block_elems: usize = v_dims[1..].iter().product();
    let k_block_bytes = k_block_elems
        .checked_mul(k_tensor.dtype().size_in_bytes())
        .context("K block byte size overflow")?;
    let v_block_bytes = v_block_elems
        .checked_mul(v_tensor.dtype().size_in_bytes())
        .context("V block byte size overflow")?;
    if k_block_bytes != v_block_bytes {
        bail!(
            "asymmetric K/V per-block byte sizes (K={k_block_bytes}, V={v_block_bytes}) are not representable in HZHS v1"
        );
    }

    let num_kv_heads = k_dims[1];
    if num_kv_heads == 0 {
        bail!("num_kv_heads must be > 0");
    }
    let denom = num_kv_heads
        .checked_mul(block_size)
        .context("kv_heads * block_size overflow")?;
    if k_block_bytes % denom != 0 {
        bail!(
            "per-block byte count {k_block_bytes} is not divisible by num_kv_heads({num_kv_heads}) * block_size({block_size})"
        );
    }
    let bytes_per_head_tok = k_block_bytes / denom;
    let effective_head_dim = match state_dtype {
        StateDType::F32 => {
            if bytes_per_head_tok % 4 != 0 {
                bail!("F32 KV bytes_per_head_tok {bytes_per_head_tok} not divisible by 4");
            }
            bytes_per_head_tok / 4
        }
        StateDType::BF16 | StateDType::F16 => {
            if bytes_per_head_tok % 2 != 0 {
                bail!("16-bit KV bytes_per_head_tok {bytes_per_head_tok} not divisible by 2");
            }
            bytes_per_head_tok / 2
        }
        StateDType::Fp8E4M3 | StateDType::Int8 => bytes_per_head_tok,
        StateDType::Int4 => bytes_per_head_tok
            .checked_mul(2)
            .context("Int4 effective head_dim overflow")?,
    };

    Ok((
        u32::try_from(num_kv_heads).context("num_kv_heads exceeds u32")?,
        u32::try_from(effective_head_dim).context("head_dim exceeds u32")?,
        k_block_bytes,
    ))
}

/// Captures a sequence's live PagedAttention KV blocks across all materialized layers of
/// `cache_engine` into an `HZHS` v1 [`AttentionKvPlane`], preserving exact layout, dtype, and
/// quantization scales.
pub fn export_paged_kv_blocks(
    cache_engine: &CacheEngine,
    cache_type: PagedCacheType,
    block_size: usize,
    block_ids: &[usize],
) -> Result<AttentionKvPlane> {
    if block_size == 0 {
        bail!("export_paged_kv_blocks: block_size must be > 0");
    }
    let block_size_u32 = u32::try_from(block_size).context("block_size exceeds u32")?;
    let seq_slots = block_ids
        .len()
        .checked_mul(block_size)
        .context("block_ids.len() * block_size overflow")?;
    let seq_len_u32 = u32::try_from(seq_slots).context("seq_len exceeds u32")?;
    let paged_block_ids: Vec<u32> = block_ids
        .iter()
        .map(|&id| u32::try_from(id).context("block_id exceeds u32"))
        .collect::<Result<_>>()?;

    let guard = cache_engine.get_kv_cache();
    let mut layers = Vec::with_capacity(guard.len());

    for (layer_idx, (k_cache, v_cache)) in guard.iter().enumerate() {
        // Skip lazy unmaterialized higher-pass placeholders (0-element CPU tensors).
        if k_cache.elem_count() == 0 || v_cache.elem_count() == 0 {
            continue;
        }
        if k_cache.dtype() != v_cache.dtype() {
            bail!(
                "layer {layer_idx} has mismatched K/V dtypes ({:?} vs {:?})",
                k_cache.dtype(),
                v_cache.dtype()
            );
        }
        let state_dtype = ml_dtype_to_state_dtype(k_cache.dtype(), cache_type)?;
        let (num_kv_heads, head_dim, block_bytes) =
            inspect_layer_geometry(k_cache, v_cache, block_size, state_dtype)?;

        let num_gpu_blocks = k_cache.dims()[0];
        let mut k_bytes = Vec::with_capacity(block_ids.len().saturating_mul(block_bytes));
        let mut v_bytes = Vec::with_capacity(block_ids.len().saturating_mul(block_bytes));

        for &block_id in block_ids {
            if block_id >= num_gpu_blocks {
                bail!(
                    "layer {layer_idx}: block_id {block_id} out of range (num_gpu_blocks={num_gpu_blocks})"
                );
            }
            let k_blk = k_cache.narrow(0, block_id, 1)?;
            let v_blk = v_cache.narrow(0, block_id, 1)?;
            k_bytes.extend_from_slice(&tensor_to_le_bytes(&k_blk)?);
            v_bytes.extend_from_slice(&tensor_to_le_bytes(&v_blk)?);
        }

        let layer_state = AttentionKvLayerState {
            layer_index: u32::try_from(layer_idx).context("layer_index exceeds u32")?,
            num_kv_heads,
            head_dim,
            seq_len: seq_len_u32,
            dtype: state_dtype,
            layout: KvLayout::PagedBlocks {
                block_size: block_size_u32,
            },
            k_bytes,
            v_bytes,
            paged_block_ids: paged_block_ids.clone(),
        };
        layer_state
            .validate()
            .map_err(|e| anyhow::anyhow!("exported KV layer {layer_idx} validation failed: {e}"))?;
        layers.push(layer_state);
    }

    Ok(AttentionKvPlane { layers })
}

/// Hydrates an `HZHS` v1 [`AttentionKvPlane`] into `target_block_ids` of `cache_engine`,
/// verifying exact layout, dtype, block count, and per-block byte geometry before writing any
/// device memory. Returns the number of hydrated layers.
pub fn import_paged_kv_blocks(
    cache_engine: &CacheEngine,
    cache_type: PagedCacheType,
    block_size: usize,
    plane: &AttentionKvPlane,
    target_block_ids: &[usize],
) -> Result<usize> {
    if block_size == 0 {
        bail!("import_paged_kv_blocks: block_size must be > 0");
    }
    let expected_block_size = u32::try_from(block_size).context("block_size exceeds u32")?;
    let guard = cache_engine.get_kv_cache();

    // First pass: validate ALL layers before mutating any block in-place (atomic fail-closed).
    let mut layer_plans: Vec<(usize, usize, Vec<usize>, Vec<usize>, DType, Device)> =
        Vec::with_capacity(plane.layers.len());

    for layer in &plane.layers {
        let layer_idx = usize::try_from(layer.layer_index).context("layer_index overflow")?;
        let (k_cache, v_cache) = guard.get(layer_idx).ok_or_else(|| {
            anyhow::anyhow!(
                "target CacheEngine has {} layers, missing KV layer {}",
                guard.len(),
                layer_idx
            )
        })?;
        if k_cache.elem_count() == 0 || v_cache.elem_count() == 0 {
            bail!(
                "target CacheEngine layer {layer_idx} is unmaterialized; call ensure_passes before import"
            );
        }
        match layer.layout {
            KvLayout::PagedBlocks { block_size: src_bs } => {
                if src_bs != expected_block_size {
                    bail!(
                        "KV layer {layer_idx} block_size mismatch: snapshot={src_bs}, target={expected_block_size}"
                    );
                }
            }
            other => {
                bail!(
                    "KV layer {layer_idx} has layout {other:?}, expected PagedBlocks {{ block_size: {expected_block_size} }}"
                );
            }
        }
        if layer.paged_block_ids.len() != target_block_ids.len() {
            bail!(
                "KV layer {layer_idx} block count mismatch: snapshot has {} blocks, target provided {}",
                layer.paged_block_ids.len(),
                target_block_ids.len()
            );
        }

        let target_state_dtype = ml_dtype_to_state_dtype(k_cache.dtype(), cache_type)?;
        if layer.dtype != target_state_dtype {
            bail!(
                "KV layer {layer_idx} dtype mismatch: snapshot={:?}, target={:?}",
                layer.dtype,
                target_state_dtype
            );
        }
        let (target_heads, target_head_dim, block_bytes) =
            inspect_layer_geometry(k_cache, v_cache, block_size, target_state_dtype)?;
        if layer.num_kv_heads != target_heads || layer.head_dim != target_head_dim {
            bail!(
                "KV layer {layer_idx} geometry mismatch: snapshot=({} heads, dim {}), target=({target_heads} heads, dim {target_head_dim})",
                layer.num_kv_heads,
                layer.head_dim
            );
        }
        let expected_total_bytes = target_block_ids
            .len()
            .checked_mul(block_bytes)
            .context("total layer bytes overflow")?;
        if layer.k_bytes.len() != expected_total_bytes
            || layer.v_bytes.len() != expected_total_bytes
        {
            bail!(
                "KV layer {layer_idx} payload size mismatch: expected {expected_total_bytes} bytes, got K={} V={}",
                layer.k_bytes.len(),
                layer.v_bytes.len()
            );
        }

        let num_gpu_blocks = k_cache.dims()[0];
        for &target_id in target_block_ids {
            if target_id >= num_gpu_blocks {
                bail!(
                    "KV layer {layer_idx}: target block_id {target_id} out of range (num_gpu_blocks={num_gpu_blocks})"
                );
            }
        }

        let mut k_blk_shape = Vec::with_capacity(k_cache.dims().len());
        k_blk_shape.push(1);
        k_blk_shape.extend_from_slice(&k_cache.dims()[1..]);
        let mut v_blk_shape = Vec::with_capacity(v_cache.dims().len());
        v_blk_shape.push(1);
        v_blk_shape.extend_from_slice(&v_cache.dims()[1..]);

        layer_plans.push((
            layer_idx,
            block_bytes,
            k_blk_shape,
            v_blk_shape,
            k_cache.dtype(),
            k_cache.device().clone(),
        ));
    }

    // Second pass: write every validated block into the target CacheEngine.
    for (layer, (layer_idx, block_bytes, k_blk_shape, v_blk_shape, ml_dtype, device)) in
        plane.layers.iter().zip(layer_plans.iter())
    {
        let (k_cache, v_cache) = &guard[*layer_idx];
        for (i, &target_id) in target_block_ids.iter().enumerate() {
            let start = i * block_bytes;
            let end = start + block_bytes;
            let k_blk =
                tensor_from_le_bytes(&layer.k_bytes[start..end], k_blk_shape, *ml_dtype, device)?;
            let v_blk =
                tensor_from_le_bytes(&layer.v_bytes[start..end], v_blk_shape, *ml_dtype, device)?;
            k_cache.slice_set(&k_blk, 0, target_id)?;
            v_cache.slice_set(&v_blk, 0, target_id)?;
        }
    }

    Ok(plane.layers.len())
}

/// Allocates fresh physical blocks in `kv_manager` for `request_id` covering `prompt_len` tokens
/// and hydrates `plane` into them. Rolls back block allocation on error so no blocks leak.
pub fn allocate_and_import_paged_kv_blocks(
    cache_engine: &CacheEngine,
    cache_type: PagedCacheType,
    kv_manager: &mut KVCacheManager,
    request_id: usize,
    prompt_len: usize,
    plane: &AttentionKvPlane,
) -> Result<Vec<usize>> {
    let block_size = kv_manager.block_size();
    let Some(block_ids) = kv_manager.allocate_slots(request_id, prompt_len, &[]) else {
        bail!(
            "KVCacheManager has insufficient free blocks for request {request_id} (prompt_len={prompt_len}, free_blocks={})",
            kv_manager.num_free_blocks()
        );
    };
    if let Err(err) =
        import_paged_kv_blocks(cache_engine, cache_type, block_size, plane, &block_ids)
    {
        kv_manager.free(request_id);
        return Err(err);
    }
    Ok(block_ids)
}
