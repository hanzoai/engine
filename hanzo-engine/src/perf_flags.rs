//! Hardware-autotuned performance feature flags.
//!
//! All verified hardware optimizations are unconditionally enabled by default based on
//! probed hardware capabilities — zero environment variables required. Unhardened
//! experimental paths remain disabled until they meet bit-exactness and stability bars.

/// Whether CUDA decode graph capture/replay is enabled for a given CUDA compute capability
/// (`major * 10 + minor`, e.g. `80` for Ampere A100, `89` for Ada, `90` for Hopper,
/// `100` for Blackwell B200, `120` for Blackwell RTX 5090/Pro 6000, `121` for Blackwell GB10).
///
/// Automatically disables CUDA decode graph capture on Blackwell GB10 (`sm_121`) unified-memory
/// devices where 35B NVFP4 graph capture/instantiation can hang, while keeping CUDA decode
/// graphs ON across Ampere, Ada, Hopper, and discrete Blackwell (`sm_100`/`sm_120`).
pub const fn cuda_decode_graphs_enabled_for_sm(sm_cap: Option<u32>) -> bool {
    !matches!(sm_cap, Some(121))
}

/// Hardware-autotuned CUDA decode graph policy for a concrete runtime [`hanzo_ml::Device`].
pub fn cuda_decode_graphs_enabled_for_device(device: &hanzo_ml::Device) -> bool {
    device.is_cuda()
        && cuda_decode_graphs_enabled_for_sm(crate::utils::normal::cuda_device_compute_cap(device))
}

pub(crate) const fn cuda_graphs_enabled() -> bool {
    true
}

// Fused GQA flash-SDPA decode kernel (sdpa_blk) on Vulkan: one dispatch replaces the
// repeat_kv + QK^T bmm + softmax + V bmm chain.
#[cfg(feature = "vulkan")]
pub(crate) const fn vulkan_fused_attn_enabled() -> bool {
    true
}

// Vulkan decode command-graph: capture the single-token decode forward once and replay it per
// token, collapsing per-token re-record + resubmit into one queue submit with fail-closed
// fallback on any capture/replay error.
#[cfg(feature = "vulkan")]
pub(crate) const fn vulkan_graphs_enabled() -> bool {
    true
}

// Dense fixed-shape prefill graph capture (single-sequence, offset-0 first prompt chunk).
// Kept off until bit-exact for chunked/large prefill; eager prefill remains the default.
#[cfg(feature = "cuda")]
pub(crate) const fn cuda_prefill_graphs_enabled() -> bool {
    false
}

#[cfg(feature = "metal")]
pub(crate) const fn metal_graphs_enabled() -> bool {
    true
}

// ROCm/HIP decode graphs: coherent and bit-exact with stable device-resident metadata buffers
// (`flags = 0`, refreshed full-attention context spans) and fail-closed eager fallback.
#[cfg(feature = "rocm")]
pub(crate) const fn rocm_graphs_enabled() -> bool {
    true
}

// FlashInfer paged decode attention kernel (CUDA).
pub(crate) const fn flashinfer_decode_enabled() -> bool {
    true
}

// FlashInfer paged prefill (`BatchPrefillWithPagedKVCache`, `MaskMode::kCausal`) on CUDA/Unix.
#[cfg(all(feature = "cuda", target_family = "unix"))]
pub(crate) const fn flashinfer_prefill_enabled() -> bool {
    true
}

// Absorbed-MLA decode (DeepSeek weight absorption). Kept off until hardened; gates both the
// model's decode path and the KV-cache shape `ContentConfig` preallocates so they always agree.
pub(crate) const fn mla_absorb_enabled() -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_decode_graphs_autotune_by_sm_capability() {
        // Ampere, Ada, Hopper, and discrete Blackwell keep CUDA decode graphs enabled.
        for sm in [80, 86, 89, 90, 100, 120] {
            assert!(
                cuda_decode_graphs_enabled_for_sm(Some(sm)),
                "expected CUDA decode graphs enabled on sm_{sm}"
            );
        }
        // Unprobed CUDA defaults to enabled.
        assert!(cuda_decode_graphs_enabled_for_sm(None));

        // Blackwell GB10 (sm_121) unified memory auto-tunes decode graphs off to avoid
        // NVFP4 graph capture/instantiation hangs.
        assert!(!cuda_decode_graphs_enabled_for_sm(Some(121)));

        // Non-CUDA devices report false for device-level CUDA decode graph enablement.
        assert!(!cuda_decode_graphs_enabled_for_device(
            &hanzo_ml::Device::Cpu
        ));
    }

    #[test]
    fn verified_optimizations_are_default_on_and_unhardened_paths_off() {
        assert!(cuda_graphs_enabled());
        assert!(flashinfer_decode_enabled());
        assert!(!mla_absorb_enabled());

        #[cfg(feature = "cuda")]
        assert!(!cuda_prefill_graphs_enabled());

        #[cfg(all(feature = "cuda", target_family = "unix"))]
        assert!(flashinfer_prefill_enabled());

        #[cfg(feature = "metal")]
        assert!(metal_graphs_enabled());

        #[cfg(feature = "rocm")]
        assert!(rocm_graphs_enabled());

        #[cfg(feature = "vulkan")]
        {
            assert!(vulkan_graphs_enabled());
            assert!(vulkan_fused_attn_enabled());
        }
    }
}
