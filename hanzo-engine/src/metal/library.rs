//! Precompiled Metal shader library loader for `hanzo-engine` kernels.
//!
//! Embeds `hanzo_engine.metallib` built by `build_metal.rs` (containing `gdn.metal`,
//! `indexed_moe.metal`, `qsa.metal`, `ssm.metal`, and IEEE-safe `sampler_metal.metal`).
//! When built with `METAL_PRECOMPILE=0`, the embedded slice is empty and callers fall back
//! cleanly to lazy runtime compilation via `Device::new_library_with_source`.

#[cfg(feature = "metal")]
use hanzo_metal_kernels::metal::{Device as MetalRawDevice, Library};
#[cfg(feature = "metal")]
use hanzo_ml::Result;
#[cfg(feature = "metal")]
use objc2_metal::MTLDevice;
#[cfg(feature = "metal")]
use std::sync::OnceLock;

#[cfg(all(feature = "metal", target_os = "macos"))]
const ENGINE_KERNELS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/hanzo_engine.metallib"));
#[cfg(all(feature = "metal", target_os = "ios"))]
const ENGINE_KERNELS: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/hanzo_engine_ios.metallib"));
#[cfg(all(feature = "metal", target_os = "tvos"))]
const ENGINE_KERNELS: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/hanzo_engine_tvos.metallib"));
#[cfg(all(
    feature = "metal",
    not(any(target_os = "macos", target_os = "ios", target_os = "tvos"))
))]
const ENGINE_KERNELS: &[u8] = &[];

#[cfg(feature = "metal")]
static PRECOMPILED_ENGINE_LIBRARY: OnceLock<Library> = OnceLock::new();

/// Returns `true` when `hanzo-engine` embedded a precompiled `.metallib` at build time.
#[cfg(feature = "metal")]
#[allow(clippy::const_is_empty)]
pub fn has_precompiled_library() -> bool {
    !ENGINE_KERNELS.is_empty()
}

/// Loads the embedded precompiled `.metallib` if available, or returns `Ok(None)` when built
/// with `METAL_PRECOMPILE=0` so callers can fall back to runtime source compilation.
#[cfg(feature = "metal")]
#[allow(clippy::const_is_empty)]
pub fn try_load_precompiled_library(device: &MetalRawDevice) -> Result<Option<Library>> {
    if ENGINE_KERNELS.is_empty() {
        return Ok(None);
    }
    if let Some(lib) = PRECOMPILED_ENGINE_LIBRARY.get() {
        return Ok(Some(lib.clone()));
    }
    let data = dispatch2::DispatchData::from_static_bytes(ENGINE_KERNELS);
    let raw_lib = device
        .as_ref()
        .newLibraryWithData_error(&data)
        .map_err(|e| {
            hanzo_ml::Error::Msg(format!(
                "Failed to load precompiled hanzo_engine.metallib: {e}"
            ))
        })?;
    let lib = Library::new(raw_lib);
    Ok(Some(PRECOMPILED_ENGINE_LIBRARY.get_or_init(|| lib).clone()))
}

#[cfg(all(test, feature = "metal"))]
mod tests {
    use super::*;
    use hanzo_ml::Device;

    #[test]
    fn engine_metallib_loads_all_kernel_families() -> Result<()> {
        let dev = Device::new_metal(0)?;
        let Device::Metal(metal_dev) = dev else {
            return Ok(());
        };
        let raw = metal_dev.metal_device();
        let Some(lib) = try_load_precompiled_library(raw)? else {
            assert!(!has_precompiled_library());
            return Ok(());
        };
        assert!(has_precompiled_library());
        for fn_name in [
            "gated_delta_rule_128_64",
            "indexed_moe_gemv_f32",
            "qsa_sparse_prefill_bf16_hd256",
            "ssm_scan_c1",
            "metal_top1_batched_f32",
            "metal_topk_batched_f32",
        ] {
            lib.get_function(fn_name, None).map_err(|e| {
                hanzo_ml::Error::Msg(format!(
                    "Missing kernel '{fn_name}' in precompiled hanzo_engine.metallib: {e}"
                ))
            })?;
        }
        Ok(())
    }
}
