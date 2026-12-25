//! ROCm/HIP decode graph capture + replay, mirroring `cuda_graph.rs` 1:1 for the
//! position-invariant paged decode forward across GGUF, Normal (BF16 / FP8 /
//! Safetensors), and Multimodal (VLM) pipelines.
//!
//! Position-invariant paged decode makes the per-token step shape-invariant:
//! paged attention reads `context_lens` / `full_context_lens` from device memory
//! and takes only the bucketed `max_context_len` / `full_max_context_len` (a
//! shape/capacity bound) as a host scalar, and decode RoPE indexes a device
//! `rope_positions` tensor. The only per-token-varying inputs are therefore the
//! *contents* of a fixed set of stable device buffers (`input_ids`,
//! `slot_mappings`, `context_lens`, `block_tables`, `full_context_lens`,
//! `full_block_tables`, `rope_positions`, plus optional `recurrent_state_indices`
//! and QSA control buffers). This module captures the whole decode forward into
//! a `hipGraph` once per bucket and, on every subsequent token, refreshes those
//! buffers in place via `Var::set` (an in-place strided device copy into stable
//! storage) and replays the graph with a single `hipGraphLaunch`, collapsing
//! per-token launch/scheduling overhead.

use std::collections::HashMap;

#[cfg(feature = "rocm")]
use hanzo_ml::rocm_backend::rocm_rs::hip::bindings as hip;
use hanzo_ml::{DType, DeviceLocation, Tensor};
#[cfg(feature = "rocm")]
use hanzo_ml::{Device, RocmDevice};

use crate::models::qsa;
use crate::pipeline::text_models_inputs_processor::PagedAttentionInputMetadata;

mod buffers;
pub(crate) mod multimodal;
pub(crate) mod normal;

#[cfg(test)]
mod tests;

pub(crate) use buffers::RocmDecodeGraphMetadataBuffers;

/// Instantiate flags = 0 (no AutoFreeOnLaunch).
///
/// `hipGraphInstantiateFlagAutoFreeOnLaunch` is correct ONLY when paired with a
/// graph-ordered (stream-ordered) allocator, where per-launch temporaries are
/// graph alloc-nodes the flag deterministically re-frees/re-allocates each
/// launch (the CUDA path). The ROCm backend has NO graph-ordered allocator —
/// every buffer is a plain `hipMalloc` whose fixed pointer is baked into the
/// kernel nodes and reserved out of the caching pool for the graph's lifetime
/// (see `wrappers::PoolInner`). Under that contract AutoFreeOnLaunch makes the
/// runtime recycle the reserved scratch/logits across launches, so the cached
/// `logits` read back frozen data. flags = 0 keeps the baked pointers stable
/// across replays, which is exactly the buffer-address-stability invariant this
/// path depends on.
#[cfg(feature = "rocm")]
const ROCM_GRAPH_INSTANTIATE_FLAGS: ::std::os::raw::c_ulonglong = 0;

/// Relaxed capture mode: tolerates the rocBLAS / JIT-module launches the decode
/// forward performs without aborting capture (mirrors CUDA's RELAXED mode).
#[cfg(feature = "rocm")]
const ROCM_CAPTURE_MODE_RELAXED: hip::hipStreamCaptureMode =
    hip::hipStreamCaptureMode_hipStreamCaptureModeRelaxed;

pub(crate) const ROCM_DECODE_GRAPH_CACHE_CAPACITY: usize = 32;

/// Number of eager steps to defer HIP graph capture while FP8 (`F8E4M3`) KV
/// cache scale calibration is active. Mirrors
/// `paged_attention::layers::paged_attention::KV_SCALE_UPDATE_ITERATION` on
/// GPU builds and uses the identical constant on pure-CPU unit-test builds.
#[cfg(any(
    all(feature = "cuda", target_family = "unix"),
    feature = "metal",
    feature = "rocm",
    feature = "vulkan"
))]
pub(crate) const FP8_KV_SCALE_WARMUP_STEPS: u64 =
    crate::paged_attention::layers::paged_attention::KV_SCALE_UPDATE_ITERATION as u64;
#[cfg(not(any(
    all(feature = "cuda", target_family = "unix"),
    feature = "metal",
    feature = "rocm",
    feature = "vulkan"
)))]
pub(crate) const FP8_KV_SCALE_WARMUP_STEPS: u64 = 128;

/// Default graph handle type used by pipeline state containers: real HIP graph
/// handle under `feature = "rocm"`, unit placeholder under CPU unit tests.
#[cfg(feature = "rocm")]
pub(crate) type DefaultRocmHandle = RocmGraphHandle;
#[cfg(not(feature = "rocm"))]
pub(crate) type DefaultRocmHandle = ();

/// Owns a captured + instantiated HIP graph for one decode bucket. Mirrors
/// `CudaGraphHandle`.
#[cfg(feature = "rocm")]
pub(crate) struct RocmGraphHandle {
    graph: hip::hipGraph_t,
    exec: hip::hipGraphExec_t,
    /// Kept alive so the captured stream outlives the graph; the device owns the
    /// real stream, this is the handle we replay onto.
    device: RocmDevice,
}

// The raw HIP graph/exec pointers are only ever touched on the owning device's
// stream; the handle is moved between the capture and the cached entry. Mirrors
// `unsafe impl Send for CudaGraphHandle`.
#[cfg(feature = "rocm")]
unsafe impl Send for RocmGraphHandle {}

#[cfg(feature = "rocm")]
impl Drop for RocmGraphHandle {
    fn drop(&mut self) {
        // Quiesce the stream before tearing down so no in-flight replay reads the
        // graph we are about to destroy (mirrors cuda_graph.rs Drop).
        let _ = self.device.synchronize();
        if !self.exec.is_null() {
            unsafe {
                let _ = hip::hipGraphExecDestroy(self.exec);
            }
            self.exec = std::ptr::null_mut();
        }
        if !self.graph.is_null() {
            unsafe {
                let _ = hip::hipGraphDestroy(self.graph);
            }
            self.graph = std::ptr::null_mut();
        }
    }
}

#[cfg(feature = "rocm")]
impl RocmGraphHandle {
    /// Ends capture on the device stream and instantiates the executable graph.
    /// Returns `Ok(None)` if capture produced no graph (caller falls back to
    /// eager). Mirrors `CudaGraphHandle::end_capture`.
    pub(crate) fn end_capture(device: &RocmDevice) -> hanzo_ml::Result<Option<Self>> {
        let stream = device.stream().as_raw();
        let mut graph: hip::hipGraph_t = std::ptr::null_mut();
        let result = unsafe { hip::hipStreamEndCapture(stream, &mut graph) };
        if result != hip::hipError_t_hipSuccess {
            return Err(hanzo_ml::Error::msg(format!("{result:?}"))
                .context("ROCm graph stream end capture failed"));
        }
        if graph.is_null() {
            return Ok(None);
        }

        let mut exec: hip::hipGraphExec_t = std::ptr::null_mut();
        let result = unsafe {
            hip::hipGraphInstantiateWithFlags(&mut exec, graph, ROCM_GRAPH_INSTANTIATE_FLAGS)
        };
        if result != hip::hipError_t_hipSuccess {
            unsafe {
                let _ = hip::hipGraphDestroy(graph);
            }
            return Err(hanzo_ml::Error::msg(format!("{result:?}"))
                .context("ROCm graph instantiate failed"));
        }

        Ok(Some(Self {
            graph,
            exec,
            device: device.clone(),
        }))
    }

    /// Uploads the executable graph to the device ahead of the first replay so the
    /// first `launch` does not pay the upload cost. Mirrors `CudaGraphHandle::upload`.
    pub(crate) fn upload(&self) -> hanzo_ml::Result<()> {
        let stream = self.device.stream().as_raw();
        let result = unsafe { hip::hipGraphUpload(self.exec, stream) };
        if result != hip::hipError_t_hipSuccess {
            return Err(
                hanzo_ml::Error::msg(format!("{result:?}")).context("ROCm graph upload failed")
            );
        }
        Ok(())
    }

    /// Replays the captured decode forward in one launch. Mirrors
    /// `CudaGraphHandle::launch`.
    pub(crate) fn launch(&self) -> hanzo_ml::Result<()> {
        let stream = self.device.stream().as_raw();
        let result = unsafe { hip::hipGraphLaunch(self.exec, stream) };
        if result != hip::hipError_t_hipSuccess {
            return Err(
                hanzo_ml::Error::msg(format!("{result:?}")).context("ROCm graph launch failed")
            );
        }
        Ok(())
    }
}

/// Bucket key for a captured decode graph. Two decode steps share a graph iff
/// they agree on device, input shape/dtype, the bucketed windowed/full context
/// capacities, recurrence/personalization/QSA state, and the shape/dtype/location
/// of every rebindable metadata tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RocmDecodeGraphKey {
    device: DeviceLocation,
    input_shape: Vec<usize>,
    input_dtype: DType,
    max_context_len: Option<usize>,
    full_max_context_len: Option<usize>,
    recurrent_slot: Option<usize>,
    recurrent_pool_gen: u64,
    overlay_rev: u32,
    passes: usize,
    personalization_sig: u64,
    personalization_gen: u64,
    qsa_mode: Option<qsa::DecodeGraphMode>,
    tensors: Vec<RocmGraphTensorKey>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RocmGraphTensorKey {
    name: &'static str,
    location: DeviceLocation,
    shape: Vec<usize>,
    dtype: DType,
}

impl RocmDecodeGraphKey {
    pub(crate) fn new(
        input_ids: &Tensor,
        metadata: &PagedAttentionInputMetadata,
        block_size: usize,
    ) -> hanzo_ml::Result<Self> {
        let mut tensors = Vec::new();
        push_graph_tensor_keys("slot_mappings", Some(&metadata.slot_mappings), &mut tensors);
        push_graph_tensor_keys("block_tables", metadata.block_tables.as_ref(), &mut tensors);
        push_graph_tensor_keys("context_lens", metadata.context_lens.as_ref(), &mut tensors);
        push_graph_tensor_keys(
            "full_block_tables",
            metadata.full_block_tables.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "full_context_lens",
            metadata.full_context_lens.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "rope_positions",
            metadata.rope_positions.as_ref(),
            &mut tensors,
        );
        tensors.sort_by(|a, b| {
            a.name.cmp(b.name).then_with(|| {
                device_location_sort_key(&a.location).cmp(&device_location_sort_key(&b.location))
            })
        });

        Ok(Self {
            device: input_ids.device().location(),
            input_shape: input_ids.dims().to_vec(),
            input_dtype: input_ids.dtype(),
            max_context_len: bucket_context_len(metadata.block_tables.as_ref(), block_size),
            full_max_context_len: bucket_context_len(
                metadata.full_block_tables.as_ref(),
                block_size,
            ),
            recurrent_slot: None,
            recurrent_pool_gen: 0,
            overlay_rev: 0,
            passes: 1,
            personalization_sig: 0,
            personalization_gen: 0,
            qsa_mode: None,
            tensors,
        })
    }

    pub(crate) fn with_recurrent_slot(mut self, recurrent_slot: Option<usize>) -> Self {
        self.recurrent_slot = recurrent_slot;
        self
    }

    pub(crate) fn with_recurrent_pool_gen(mut self, recurrent_pool_gen: u64) -> Self {
        self.recurrent_pool_gen = recurrent_pool_gen;
        self
    }

    pub(crate) fn recurrent_pool_gen(&self) -> u64 {
        self.recurrent_pool_gen
    }

    pub(crate) fn with_overlay_rev(mut self, overlay_rev: u32) -> Self {
        self.overlay_rev = overlay_rev;
        self
    }

    pub(crate) fn with_passes(mut self, passes: usize) -> Self {
        self.passes = passes;
        self
    }

    pub(crate) fn with_personalization(
        mut self,
        personalization_sig: u64,
        personalization_gen: u64,
    ) -> Self {
        self.personalization_sig = personalization_sig;
        self.personalization_gen = personalization_gen;
        self
    }

    pub(crate) fn personalization_gen(&self) -> u64 {
        self.personalization_gen
    }

    pub(crate) fn with_qsa_mode(
        mut self,
        qsa_cfg: Option<qsa::Config>,
        seqlen_offsets: &[usize],
        metadata: &PagedAttentionInputMetadata,
        block_size: usize,
    ) -> Self {
        self.qsa_mode = match (qsa_cfg, seqlen_offsets) {
            (Some(cfg), &[offset]) => {
                let table_blocks = buffers::qsa_table_blocks_from_metadata(metadata);
                Some(qsa::DecodeGraphMode::for_step(
                    cfg,
                    offset,
                    table_blocks,
                    block_size,
                ))
            }
            (Some(cfg), offsets)
                if offsets.len() > 1 && offsets.iter().all(|&o| o + 1 <= cfg.width()) =>
            {
                Some(qsa::DecodeGraphMode::DenseBatched)
            }
            _ => None,
        };
        self
    }
}

pub(crate) fn rocm_decode_graphs_enabled() -> bool {
    crate::perf_flags::rocm_graphs_enabled()
}

pub(crate) fn zen6_rocm_decode_graphs_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        match crate::engine_env_var("ENGINE_ZEN6_ROCM_GRAPHS", "HANZO_ZEN6_ROCM_GRAPHS") {
            Ok(v) => !matches!(
                v.trim(),
                "0" | "false" | "FALSE" | "no" | "NO" | "off" | "OFF"
            ),
            Err(_) => true,
        }
    })
}

/// If the stream is mid-capture, end (and discard) the capture so a failed
/// partial capture does not leave the stream in capturing state, then drain the
/// stream so any error latched during capture (e.g. `hipErrorStreamCaptureImplicit`)
/// is cleared before the caller falls back to eager execution. Without the final
/// drain a failed capture leaves the stream invalidated and the next eager launch
/// fails with `hipErrorStreamCaptureInvalidated`. Mirrors `end_cuda_capture_discard`
/// but adds the explicit reset the ROCm runtime needs.
#[cfg(feature = "rocm")]
pub(crate) fn end_rocm_capture_discard(device: &RocmDevice) {
    let stream = device.stream().as_raw();
    unsafe {
        // A capture invalidated mid-flight (e.g. by hipErrorStreamCaptureImplicit)
        // stays in the capturing state until `hipStreamEndCapture` terminates it.
        // The terminating call itself returns the invalidation error and may need
        // to be repeated until the stream reports it is no longer capturing, so we
        // loop (bounded) rather than calling it once.
        for _ in 0..8 {
            let mut status: hip::hipStreamCaptureStatus =
                hip::hipStreamCaptureStatus_hipStreamCaptureStatusNone;
            let info = hip::hipStreamIsCapturing(stream, &mut status);
            if info != hip::hipError_t_hipSuccess
                || status == hip::hipStreamCaptureStatus_hipStreamCaptureStatusNone
            {
                break;
            }
            let mut graph: hip::hipGraph_t = std::ptr::null_mut();
            let _ = hip::hipStreamEndCapture(stream, &mut graph);
            if !graph.is_null() {
                let _ = hip::hipGraphDestroy(graph);
            }
        }
        // Drain the whole device and clear the sticky/last error the failed capture
        // latched, so the next (eager) launch starts from a clean state. A plain
        // stream sync is insufficient here: the device-wide sync resets the capture
        // bookkeeping the runtime keyed to the aborted sequence.
        let _ = hip::hipDeviceSynchronize();
        let _ = hip::hipGetLastError();
    }
    let _ = device.synchronize();
    unsafe {
        let _ = hip::hipGetLastError();
    }
}

/// Begins capture on the device stream in RELAXED mode.
#[cfg(feature = "rocm")]
pub(crate) fn begin_rocm_capture(device: &RocmDevice) -> hanzo_ml::Result<()> {
    let stream = device.stream().as_raw();
    let result = unsafe { hip::hipStreamBeginCapture(stream, ROCM_CAPTURE_MODE_RELAXED) };
    if result != hip::hipError_t_hipSuccess {
        return Err(
            hanzo_ml::Error::msg(format!("{result:?}")).context("ROCm graph begin capture failed")
        );
    }
    Ok(())
}

/// Extracts the [`RocmDevice`] from a hanzo-ml [`Device`], or errors if it is not
/// a ROCm device.
#[cfg(feature = "rocm")]
pub(crate) fn rocm_device(device: &Device) -> hanzo_ml::Result<RocmDevice> {
    match device {
        Device::Rocm(d) => Ok(d.clone()),
        _ => hanzo_ml::bail!("ROCm decode graph expected a ROCm device"),
    }
}

/// Captures `forward` into an instantiated + uploaded [`RocmGraphHandle`] with
/// RAII-guarded caching-pool reservation (`begin_graph_capture_scope` /
/// `end_graph_capture_scope`) and GDN capture-mode guards. On any failure the
/// aborted stream capture is discarded and drained before the capture scope ends
/// so subsequent eager execution never sees `hipErrorStreamCaptureInvalidated`.
#[cfg(feature = "rocm")]
pub(crate) fn capture_rocm_graph(
    device: &Device,
    forward: impl FnOnce() -> hanzo_ml::Result<Tensor>,
) -> hanzo_ml::Result<(RocmGraphHandle, Tensor)> {
    let device = rocm_device(device)?;
    device.begin_graph_capture_scope();
    struct CaptureScopeGuard<'a>(&'a RocmDevice);
    impl Drop for CaptureScopeGuard<'_> {
        fn drop(&mut self) {
            self.0.end_graph_capture_scope();
        }
    }
    let scope_guard = CaptureScopeGuard(&device);
    let gdn_capture_guard = crate::models::gdn::enter_graph_capture();

    begin_rocm_capture(&device)?;
    let logits = match forward() {
        Ok(logits) => logits,
        Err(err) => {
            end_rocm_capture_discard(&device);
            return Err(err);
        }
    };

    let graph = match RocmGraphHandle::end_capture(&device) {
        Ok(Some(graph)) => graph,
        Ok(None) => {
            let _ = device.synchronize();
            return Err(hanzo_ml::Error::msg("ROCm graph capture returned no graph"));
        }
        Err(err) => {
            end_rocm_capture_discard(&device);
            return Err(err);
        }
    };
    drop(gdn_capture_guard);
    drop(scope_guard);

    graph.upload()?;
    Ok((graph, logits))
}

fn device_location_sort_key(location: &DeviceLocation) -> (u8, usize) {
    match location {
        DeviceLocation::Cpu => (0, 0),
        DeviceLocation::Cuda { gpu_id } => (1, *gpu_id),
        DeviceLocation::Metal { gpu_id } => (2, *gpu_id),
        #[cfg(feature = "rocm")]
        DeviceLocation::Rocm { gpu_id } => (3, *gpu_id),
        #[allow(unreachable_patterns)]
        _ => (u8::MAX, 0),
    }
}

fn push_graph_tensor_keys(
    name: &'static str,
    map: Option<&HashMap<DeviceLocation, Tensor>>,
    keys: &mut Vec<RocmGraphTensorKey>,
) {
    if let Some(map) = map {
        keys.extend(map.iter().map(|(location, tensor)| RocmGraphTensorKey {
            name,
            location: *location,
            shape: tensor.dims().to_vec(),
            dtype: tensor.dtype(),
        }));
    }
}

fn bucket_context_len(
    map: Option<&HashMap<DeviceLocation, Tensor>>,
    block_size: usize,
) -> Option<usize> {
    map.and_then(|map| map.values().next())
        .and_then(|tensor| tensor.dims().last().copied())
        .map(|blocks| blocks * block_size)
}
