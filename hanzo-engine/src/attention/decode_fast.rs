#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

#[cfg(any(feature = "vulkan", feature = "rocm"))]
use super::SdpaParams;
#[cfg(feature = "vulkan")]
use super::VkGraphAttn;
#[cfg(any(feature = "vulkan", feature = "rocm"))]
use hanzo_ml::{Result, Tensor};

// Vulkan single-query (decode) attention: one fused on-GPU kernel (online softmax, GQA-aware) in
// place of repeat_kv + QK^T bmm + softmax + *V bmm + the contiguous glue (~10 dispatches/layer -> 1).
// Returns None (caller falls back to eager) unless: on Vulkan, q_len==1, head_dim is a power of two
// <= 128, and there's no softcap/sliding-window (the kernel handles neither). q:[B,H,1,D] attends the
// full cache k/v:[B,Hkv,L,D]; a lone decode query sees only past keys so no mask is needed.
#[cfg(feature = "vulkan")]
pub(super) fn vulkan_decode_attn(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    sdpa_params: &SdpaParams,
) -> Result<Option<Tensor>> {
    use hanzo_ml::{DType, Device};
    if !crate::perf_flags::vulkan_fused_attn_enabled() {
        return Ok(None);
    }
    let (_b, h, q_len, d) = q.dims4()?;
    if q_len != 1
        || d != 128
        || q.dtype() != DType::F32
        || k.dtype() != DType::F32
        || v.dtype() != DType::F32
        || sdpa_params.softcap.is_some()
        || sdpa_params.sliding_window.is_some()
    {
        return Ok(None);
    }
    if !matches!(q.device(), Device::Vulkan(_)) {
        return Ok(None);
    }
    let hkv = k.dim(1)?;
    if hkv == 0 || h % hkv != 0 {
        return Ok(None);
    }
    let q = q.contiguous()?;
    let kv_readable = |t: &Tensor| t.layout().start_offset() == 0 && t.stride().last() == Some(&1);
    let (k, v) = if kv_readable(k) && kv_readable(v) && k.stride() == v.stride() {
        (k.clone(), v.clone())
    } else {
        (k.contiguous()?, v.contiguous()?)
    };
    let out = hanzo_nn::ops::sdpa(&q, &k, &v, None, false, sdpa_params.softmax_scale, 1.0)?;
    Ok(Some(out))
}

// ROCm single-query (decode) attention: one fused GQA-aware online-softmax kernel in place of
// repeat_kv (cat -> copy2d) + QK^T bmm + softmax + *V bmm + the per-layer `.contiguous()` copy of the
// whole active KV cache (~10 dispatches + ~653 copyBufferRectAligned/token -> 1).
#[cfg(feature = "rocm")]
pub(super) fn rocm_decode_attn(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    sdpa_params: &SdpaParams,
) -> Result<Option<Tensor>> {
    use hanzo_ml::DType;
    let (_b, h, q_len, d) = q.dims4()?;
    if q_len != 1
        || d != 128
        || !matches!(q.dtype(), DType::F16 | DType::BF16)
        || q.dtype() != k.dtype()
        || q.dtype() != v.dtype()
        || sdpa_params.softcap.is_some_and(|x| x != 1.0)
        || sdpa_params.sliding_window.is_some()
    {
        return Ok(None);
    }
    if !q.device().is_rocm() {
        return Ok(None);
    }
    let hkv = k.dim(1)?;
    if hkv == 0 || h % hkv != 0 || k.dim(3)? != d || v.dim(3)? != d {
        return Ok(None);
    }
    let dim_contig = |t: &Tensor| t.stride().last() == Some(&1);
    let (k, v) = if dim_contig(k) && dim_contig(v) {
        (k.clone(), v.clone())
    } else {
        (k.contiguous()?, v.contiguous()?)
    };
    let out = hanzo_nn::attention::rocm_flash_attn_decode(q, &k, &v, sdpa_params.softmax_scale)?;
    Ok(Some(out))
}

/// Fused GQA flash SDPA over the FULL fixed-shape KV cache for the decode command-graph.
#[cfg(feature = "vulkan")]
pub(super) fn vk_sdpa_graph(
    q: &Tensor,
    k_full: &Tensor,
    v_full: &Tensor,
    g: &VkGraphAttn,
    b: usize,
    n_head: usize,
    head_dim: usize,
) -> Result<Tensor> {
    use hanzo_ml::{backend::BackendStorage, DType, Storage};
    let out = Tensor::zeros((b, n_head, 1, head_dim), DType::F32, q.device())?;
    {
        let (qs, _) = q.storage_and_layout();
        let (ks, _) = k_full.storage_and_layout();
        let (vs, _) = v_full.storage_and_layout();
        let (os, _) = out.storage_and_layout();
        let (
            Storage::Vulkan(q_vk),
            Storage::Vulkan(k_vk),
            Storage::Vulkan(v_vk),
            Storage::Vulkan(o_vk),
        ) = (&*qs, &*ks, &*vs, &*os)
        else {
            hanzo_ml::bail!("vk sdpa graph: expected vulkan storage for q/k/v/out");
        };
        if vk_sdpa_split_graph() {
            q_vk.device().sdpa_decode_split_vk_graph(
                q_vk,
                k_vk,
                v_vk,
                o_vk,
                g.meta(),
                b,
                n_head,
                g.n_kv(),
                head_dim,
                g.softmax_scale(),
                vk_sdpa_nsplit(),
                g.kv_batch_stride(),
                g.kv_head_stride(),
                g.key_stride(),
            )?;
        } else {
            q_vk.device().sdpa_blk_vk_graph(
                q_vk,
                k_vk,
                v_vk,
                o_vk,
                g.scale(),
                g.meta(),
                b,
                n_head,
                1,
            )?;
        }
    }
    Ok(out)
}

#[cfg(feature = "vulkan")]
fn vk_sdpa_split_graph() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("VK_SDPA_SPLIT_OFF")
            .map(|v| v == "0")
            .unwrap_or(true)
    })
}

#[cfg(feature = "vulkan")]
fn vk_sdpa_nsplit() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VK_SDPA_NSPLIT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(8)
    })
}
