use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use hanzo_ml::{DType, Device, DeviceLocation, Tensor};
use hanzo_paged_attn::fp8_flashinfer::{
    is_flashinfer_fp8_kv_dtype, is_flashinfer_fp8_q_dtype, supports_flashinfer_fp8_arch,
    supports_flashinfer_fp8_cache_shape, supports_flashinfer_fp8_head_size, FLASHINFER_FP8_MIN_SM,
    FLASHINFER_FP8_SUPPORTED_HEAD_SIZES,
};

use super::config::ModelConfigLike;
use crate::pipeline::text_models_inputs_processor::FLASHINFER_DECODE_GROUP_SIZES;

#[cfg(any(
    all(feature = "cuda", target_family = "unix"),
    feature = "metal",
    feature = "rocm",
    feature = "vulkan"
))]
pub const STANDARD_PAGED_ATTENTION_MAX_HEAD_SIZE: usize = 256;
#[cfg(all(feature = "cuda", target_family = "unix"))]
pub const FLASHINFER_PREFILL_MAX_HEAD_SIZE: usize = 256;
#[cfg(any(
    all(feature = "cuda", target_family = "unix"),
    feature = "metal",
    feature = "rocm",
    feature = "vulkan"
))]
pub const FLASHINFER_DECODE_MAX_HEAD_SIZE: usize = 512;
#[cfg(all(feature = "cuda", target_family = "unix"))]
pub const FLASHINFER_TENSOR_CORE_DECODE_ENABLED: bool = false;
#[cfg(all(feature = "cuda", target_family = "unix"))]
pub const FLASHINFER_TENSOR_CORE_DECODE_MAX_HEAD_SIZE: usize = 256;

/// Minimum CUDA SM compute capability (`sm_89+`) required for native FlashInfer FP8 KV cache.
#[allow(dead_code)]
pub const FLASHINFER_FP8_KV_MIN_SM: u32 = FLASHINFER_FP8_MIN_SM;
/// Head dimensions supported by the native FlashInfer FP8 KV decode & prefill kernels.
#[allow(dead_code)]
pub const FLASHINFER_FP8_KV_HEAD_SIZES: &[usize] = FLASHINFER_FP8_SUPPORTED_HEAD_SIZES;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionBackendKind {
    Standard,
    FlashInfer,
}

pub(crate) fn cached_cuda_compute_cap(device: &Device) -> Option<u32> {
    static CACHE: OnceLock<Mutex<HashMap<DeviceLocation, Option<u32>>>> = OnceLock::new();
    if !device.is_cuda() {
        return None;
    }
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let loc = device.location();
    if let Ok(guard) = map.lock() {
        if let Some(&cap) = guard.get(&loc) {
            return cap;
        }
    }
    let cap = crate::utils::normal::cuda_device_compute_cap(device);
    if let Ok(mut guard) = map.lock() {
        guard.insert(loc, cap);
    }
    cap
}

/// Returns `true` when this binary was compiled with CUDA FP8 (`F8E4M3`) FlashInfer support.
#[inline]
pub(crate) fn flashinfer_fp8_kv_compiled() -> bool {
    #[cfg(all(feature = "cuda", target_family = "unix"))]
    {
        hanzo_paged_attn::USE_FP8
    }
    #[cfg(not(all(feature = "cuda", target_family = "unix")))]
    {
        false
    }
}

/// Pure predicate: can a layer with `(act_dtype, kv_dtype, k_head_dim, v_head_dim)` allocate
/// and route a native FlashInfer FP8 (`F8E4M3` / `U8`) HND KV cache on a device with
/// `(is_cuda, cuda_sm)`?
#[allow(clippy::too_many_arguments)]
pub(crate) fn supports_flashinfer_fp8_kv_layout(
    is_cuda: bool,
    cuda_sm: Option<u32>,
    fp8_compiled: bool,
    flashinfer_fp8_kv_enabled: bool,
    act_dtype: DType,
    kv_dtype: DType,
    k_head_dim: usize,
    v_head_dim: usize,
) -> bool {
    is_cuda
        && fp8_compiled
        && flashinfer_fp8_kv_enabled
        && supports_flashinfer_fp8_arch(cuda_sm)
        && is_flashinfer_fp8_q_dtype(act_dtype)
        && is_flashinfer_fp8_kv_dtype(kv_dtype)
        && k_head_dim == v_head_dim
        && supports_flashinfer_fp8_head_size(k_head_dim)
}

/// Returns `true` when every attention layer of `model_config` can execute native FlashInfer FP8
/// (`F8E4M3`) KV cache on `device` with `act_dtype` under the active compile-time and runtime
/// feature gates (`USE_FP8`, `sm_89+`, `FLASHINFER_DECODE`, `FLASHINFER_FP8_KV`).
pub(crate) fn supports_flashinfer_fp8_kv_for_model(
    model_config: &dyn ModelConfigLike,
    act_dtype: DType,
    device: &Device,
) -> bool {
    if !cfg!(all(feature = "cuda", target_family = "unix")) || !device.is_cuda() {
        return false;
    }
    let cuda_sm = cached_cuda_compute_cap(device);
    let fp8_compiled = flashinfer_fp8_kv_compiled();
    let decode_enabled = crate::perf_flags::flashinfer_decode_enabled();
    let fp8_kv_enabled = crate::perf_flags::flashinfer_fp8_kv_enabled();
    (0..model_config.num_layers()).all(|layer_idx| {
        supports_flashinfer_fp8_kv_layer(
            model_config.attention_layer_spec(layer_idx),
            act_dtype,
            DType::F8E4M3,
            cuda_sm,
            fp8_compiled,
            decode_enabled,
            fp8_kv_enabled,
        )
    })
}

/// Pure backend-selection predicate for a paged KV cache pair `(key_cache, value_cache)`.
///
/// Native FP8 (`F8E4M3` / `U8` 4D HND/NHD) KV caches route through FlashInfer on `sm_89+`
/// (Ada / Hopper / Blackwell `sm_121a`) for head dims `{64, 128, 256}` when `FLASHINFER_FP8_KV`
/// is enabled and the binary was compiled with FP8 support; older archs (`< sm_89`), unsupported
/// head dims/layouts, packed `U32` caches (`Int8`/`Q4`/`Q3`), or `FLASHINFER_FP8_KV=0` fail
/// closed to [`AttentionBackendKind::Standard`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn select_backend_for_cache(
    key_dtype: DType,
    value_dtype: DType,
    key_dims: &[usize],
    value_dims: &[usize],
    is_cuda: bool,
    cuda_sm: Option<u32>,
    fp8_compiled: bool,
    flashinfer_fp8_kv_enabled: bool,
) -> AttentionBackendKind {
    if !is_cuda || key_dtype != value_dtype {
        return AttentionBackendKind::Standard;
    }
    // Packed U32 quantized KV caches (`Int8`/`Q4`/`Q3`) always route through Standard.
    if key_dtype == DType::U32 {
        return AttentionBackendKind::Standard;
    }
    // FlashInfer requires identical 4D HND/NHD cache tensors.
    if key_dims.len() != 4 || key_dims != value_dims {
        return AttentionBackendKind::Standard;
    }
    if is_flashinfer_fp8_kv_dtype(key_dtype) {
        if fp8_compiled
            && flashinfer_fp8_kv_enabled
            && supports_flashinfer_fp8_arch(cuda_sm)
            && supports_flashinfer_fp8_cache_shape(key_dims, value_dims)
        {
            return AttentionBackendKind::FlashInfer;
        }
        return AttentionBackendKind::Standard;
    }
    if matches!(key_dtype, DType::F16 | DType::BF16 | DType::F32) {
        return AttentionBackendKind::FlashInfer;
    }
    AttentionBackendKind::Standard
}

/// Pure layer-level dispatch predicate for native FlashInfer FP8 (`Q: BF16/F16, KV: F8E4M3/U8`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn supports_flashinfer_fp8_kv_layer(
    spec: AttentionLayerSpec,
    q_dtype: DType,
    kv_dtype: DType,
    cuda_sm: Option<u32>,
    fp8_compiled: bool,
    flashinfer_decode_enabled: bool,
    flashinfer_fp8_kv_enabled: bool,
) -> bool {
    flashinfer_decode_enabled
        && flashinfer_fp8_kv_enabled
        && fp8_compiled
        && supports_flashinfer_fp8_arch(cuda_sm)
        && is_flashinfer_fp8_q_dtype(q_dtype)
        && is_flashinfer_fp8_kv_dtype(kv_dtype)
        && spec.k_head_dim == spec.v_head_dim
        && supports_flashinfer_fp8_head_size(spec.k_head_dim)
        && decode_group_supported(spec.q_heads, spec.kv_heads)
}

impl AttentionBackendKind {
    pub fn from_cache(key_cache: &Tensor, value_cache: &Tensor) -> Self {
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        {
            let is_cuda = key_cache.device().is_cuda() && value_cache.device().is_cuda();
            let cuda_sm = if is_cuda && is_flashinfer_fp8_kv_dtype(key_cache.dtype()) {
                cached_cuda_compute_cap(key_cache.device())
            } else {
                None
            };
            select_backend_for_cache(
                key_cache.dtype(),
                value_cache.dtype(),
                key_cache.dims(),
                value_cache.dims(),
                is_cuda,
                cuda_sm,
                hanzo_paged_attn::USE_FP8,
                crate::perf_flags::flashinfer_fp8_kv_enabled(),
            )
        }
        #[cfg(not(all(feature = "cuda", target_family = "unix")))]
        {
            let _ = (key_cache, value_cache);
            Self::Standard
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AttentionLayerSpec {
    pub q_heads: usize,
    pub kv_heads: usize,
    pub k_head_dim: usize,
    pub v_head_dim: usize,
}

pub trait AttentionBackend {
    fn kind(&self) -> AttentionBackendKind;
    fn supports_layer(&self, spec: AttentionLayerSpec) -> bool;
}

pub struct FlashInferAttentionBackend;

impl FlashInferAttentionBackend {
    /// Returns `true` when `spec` with `(q_dtype, kv_dtype)` can execute via FlashInfer on
    /// `device`, including native `BF16/F16 Q + F8E4M3/U8 KV` on `sm_89+` when
    /// `FLASHINFER_FP8_KV` is enabled.
    #[allow(dead_code)]
    pub fn supports_layer_with_dtypes(
        &self,
        spec: AttentionLayerSpec,
        q_dtype: DType,
        kv_dtype: DType,
        device: &Device,
    ) -> bool {
        if !cfg!(all(feature = "cuda", target_family = "unix")) || !device.is_cuda() {
            return false;
        }
        if is_flashinfer_fp8_kv_dtype(kv_dtype) {
            #[cfg(all(feature = "cuda", target_family = "unix"))]
            let fp8_compiled = hanzo_paged_attn::USE_FP8;
            #[cfg(not(all(feature = "cuda", target_family = "unix")))]
            let fp8_compiled = false;
            return supports_flashinfer_fp8_kv_layer(
                spec,
                q_dtype,
                kv_dtype,
                cached_cuda_compute_cap(device),
                fp8_compiled,
                crate::perf_flags::flashinfer_decode_enabled(),
                crate::perf_flags::flashinfer_fp8_kv_enabled(),
            );
        }
        if kv_dtype == DType::U32 || q_dtype != kv_dtype {
            return false;
        }
        self.supports_layer(spec)
    }
}

impl AttentionBackend for FlashInferAttentionBackend {
    fn kind(&self) -> AttentionBackendKind {
        AttentionBackendKind::FlashInfer
    }

    fn supports_layer(&self, spec: AttentionLayerSpec) -> bool {
        if !cfg!(feature = "cuda") || !crate::perf_flags::flashinfer_decode_enabled() {
            return false;
        }
        spec.k_head_dim == spec.v_head_dim
            && matches!(spec.k_head_dim, 64 | 128 | 256 | 512)
            && decode_group_supported(spec.q_heads, spec.kv_heads)
    }
}

fn decode_group_supported(q_heads: usize, kv_heads: usize) -> bool {
    kv_heads != 0
        && q_heads.is_multiple_of(kv_heads)
        && FLASHINFER_DECODE_GROUP_SIZES.contains(&(q_heads / kv_heads))
}

#[cfg(test)]
mod tests {
    use super::{
        decode_group_supported, select_backend_for_cache, supports_flashinfer_fp8_kv_layer,
        AttentionBackendKind, AttentionLayerSpec,
    };
    use hanzo_ml::{DType, Device, Tensor};
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn decode_groups_match_the_kernel_instantiations() {
        for group in [1, 2, 3, 4, 6, 8] {
            assert!(decode_group_supported(group * 2, 2), "group {group}");
        }
        for group in [5, 7, 9, 16] {
            assert!(!decode_group_supported(group * 2, 2), "group {group}");
        }
        assert!(!decode_group_supported(24, 5));
        assert!(!decode_group_supported(24, 0));
    }

    #[test]
    fn cpu_fp8_kv_cache_routes_to_standard_backend() {
        let k = Tensor::zeros((2, 4, 16, 64), DType::F8E4M3, &Device::Cpu).unwrap();
        let v = Tensor::zeros((2, 4, 16, 64), DType::F8E4M3, &Device::Cpu).unwrap();
        assert_eq!(
            AttentionBackendKind::from_cache(&k, &v),
            AttentionBackendKind::Standard
        );
        let backend = super::FlashInferAttentionBackend;
        let spec = AttentionLayerSpec {
            q_heads: 16,
            kv_heads: 2,
            k_head_dim: 128,
            v_head_dim: 128,
        };
        assert!(!backend.supports_layer_with_dtypes(
            spec,
            DType::BF16,
            DType::F8E4M3,
            &Device::Cpu
        ));
        assert_eq!(super::FLASHINFER_FP8_KV_MIN_SM, 89);
        assert_eq!(super::FLASHINFER_FP8_KV_HEAD_SIZES, &[64, 128, 256]);
    }

    #[test]
    fn fp8_kv_selects_flashinfer_on_sm89_plus_and_falls_back_on_sm80_or_override() {
        for sm in [89u32, 90, 100, 120, 121] {
            for hd in [64usize, 128, 256] {
                for kv_dt in [DType::F8E4M3, DType::U8] {
                    assert_eq!(
                        select_backend_for_cache(
                            kv_dt,
                            kv_dt,
                            &[8, 4, 16, hd],
                            &[8, 4, 16, hd],
                            true,
                            Some(sm),
                            true,
                            true,
                        ),
                        AttentionBackendKind::FlashInfer,
                        "expected FlashInfer for sm_{sm} hd={hd} dt={kv_dt:?}"
                    );
                }
            }
        }

        // Fail closed on pre-Ada architectures (< sm_89) and unknown SM.
        for sm in [None, Some(75), Some(80), Some(86)] {
            assert_eq!(
                select_backend_for_cache(
                    DType::F8E4M3,
                    DType::F8E4M3,
                    &[8, 4, 16, 128],
                    &[8, 4, 16, 128],
                    true,
                    sm,
                    true,
                    true,
                ),
                AttentionBackendKind::Standard,
                "expected Standard fallback for sm={sm:?}"
            );
        }

        // Fail closed when FLASHINFER_FP8_KV=0, without FP8 compilation, unsupported head dim,
        // Standard 5D/4D layout, or packed U32 cache.
        assert_eq!(
            select_backend_for_cache(
                DType::F8E4M3,
                DType::F8E4M3,
                &[8, 4, 16, 128],
                &[8, 4, 16, 128],
                true,
                Some(121),
                true,
                false,
            ),
            AttentionBackendKind::Standard
        );
        assert_eq!(
            select_backend_for_cache(
                DType::F8E4M3,
                DType::F8E4M3,
                &[8, 4, 16, 128],
                &[8, 4, 16, 128],
                true,
                Some(121),
                false,
                true,
            ),
            AttentionBackendKind::Standard
        );
        assert_eq!(
            select_backend_for_cache(
                DType::F8E4M3,
                DType::F8E4M3,
                &[8, 4, 16, 512],
                &[8, 4, 16, 512],
                true,
                Some(121),
                true,
                true,
            ),
            AttentionBackendKind::Standard
        );
        assert_eq!(
            select_backend_for_cache(
                DType::F8E4M3,
                DType::F8E4M3,
                &[8, 4, 8, 16, 16],
                &[8, 4, 128, 16],
                true,
                Some(121),
                true,
                true,
            ),
            AttentionBackendKind::Standard
        );
        assert_eq!(
            select_backend_for_cache(
                DType::U32,
                DType::U32,
                &[8, 4, 16, 128],
                &[8, 4, 16, 128],
                true,
                Some(121),
                true,
                true,
            ),
            AttentionBackendKind::Standard
        );
    }

    #[test]
    fn fp8_kv_layer_dispatch_checks_q_dtype_sm_and_env_override() {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let keys = [
            "ENGINE_FLASHINFER_FP8_KV",
            "FLASHINFER_FP8_KV",
            "HANZO_FLASHINFER_FP8_KV",
            "ENGINE_PERF",
            "PERF",
            "HANZO_PERF",
        ];
        for k in keys {
            std::env::remove_var(k);
        }

        // Default true when unset.
        assert!(crate::perf_flags::resolve_flashinfer_fp8_kv_env());

        let zen7_spec = AttentionLayerSpec {
            q_heads: 16,
            kv_heads: 2,
            k_head_dim: 256,
            v_head_dim: 256,
        };
        for q_dt in [DType::BF16, DType::F16] {
            assert!(supports_flashinfer_fp8_kv_layer(
                zen7_spec,
                q_dt,
                DType::F8E4M3,
                Some(121),
                true,
                true,
                crate::perf_flags::resolve_flashinfer_fp8_kv_env(),
            ));
        }
        // F32 query is rejected (FlashInfer FP8 kernels instantiate F16/BF16 Q only).
        assert!(!supports_flashinfer_fp8_kv_layer(
            zen7_spec,
            DType::F32,
            DType::F8E4M3,
            Some(121),
            true,
            true,
            true,
        ));
        // sm_80 falls back cleanly.
        assert!(!supports_flashinfer_fp8_kv_layer(
            zen7_spec,
            DType::BF16,
            DType::F8E4M3,
            Some(80),
            true,
            true,
            true,
        ));

        // Explicit FLASHINFER_FP8_KV=0 forces fallback even on sm_121.
        std::env::set_var("FLASHINFER_FP8_KV", "0");
        let enabled = crate::perf_flags::resolve_flashinfer_fp8_kv_env();
        assert!(!enabled);
        assert!(!supports_flashinfer_fp8_kv_layer(
            zen7_spec,
            DType::BF16,
            DType::F8E4M3,
            Some(121),
            true,
            true,
            enabled,
        ));

        for k in keys {
            std::env::remove_var(k);
        }
    }
}
