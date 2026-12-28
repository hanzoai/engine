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
use std::fmt;

use hanzo_kernel::compiler::HwProfile;
use hanzo_kernel::graph_contract::{
    GraphCaptureAudit, GraphNodeSpec, GraphViolation, NativeGraphContract, NativeGraphKind,
    NATIVE_GRAPH_MAX_DISPATCHES_PER_BUFFER,
};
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
/// `logits` read back frozen data. `flags = 0` keeps the baked pointers stable
/// across replays, matching `NativeGraphContract::for_kind(HipGraph).forbids_auto_free_on_launch`.
pub(crate) const ROCM_GRAPH_INSTANTIATE_FLAGS: u64 = 0;

/// Maximum dispatches permitted in one captured HIP graph (matches
/// [`NATIVE_GRAPH_MAX_DISPATCHES_PER_BUFFER`]).
pub(crate) const ROCM_GRAPH_MAX_DISPATCHES_PER_BUFFER: usize =
    NATIVE_GRAPH_MAX_DISPATCHES_PER_BUFFER;

/// Canonical compile/plan-time native graph contract for AMD ROCm `HipGraph`.
pub(crate) const fn rocm_graph_contract() -> NativeGraphContract {
    NativeGraphContract::for_kind(NativeGraphKind::HipGraph)
}

/// Canonical AMD ROCm GPU targets verified for `HipGraph` capture (`Unsupported` fails closed).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum RocmGraphArch {
    Gfx1151,
    Gfx1201,
    Gfx942,
    Gfx950,
    Unsupported(String),
}

impl RocmGraphArch {
    pub(crate) fn parse(raw: &str) -> Self {
        let base = raw.trim().split(':').next().unwrap_or("").trim();
        match base.to_ascii_lowercase().as_str() {
            "gfx1151" => Self::Gfx1151,
            "gfx1201" => Self::Gfx1201,
            "gfx942" => Self::Gfx942,
            "gfx950" => Self::Gfx950,
            _ => Self::Unsupported(raw.trim().to_string()),
        }
    }

    pub(crate) fn canonical_name(&self) -> &str {
        match self {
            Self::Gfx1151 => "gfx1151",
            Self::Gfx1201 => "gfx1201",
            Self::Gfx942 => "gfx942",
            Self::Gfx950 => "gfx950",
            Self::Unsupported(s) => s.as_str(),
        }
    }

    pub(crate) const fn is_supported(&self) -> bool {
        !matches!(self, Self::Unsupported(_))
    }

    pub(crate) const fn is_unified_memory(&self) -> bool {
        matches!(self, Self::Gfx1151)
    }

    pub(crate) const fn hw_profile(&self) -> Option<HwProfile> {
        match self {
            Self::Gfx1151 | Self::Gfx1201 => Some(HwProfile::AmdRadeon8060S),
            Self::Gfx942 | Self::Gfx950 => Some(HwProfile::AmdInstinct),
            Self::Unsupported(_) => None,
        }
    }

    pub(crate) const fn contract(&self) -> Option<NativeGraphContract> {
        if self.is_supported() {
            Some(rocm_graph_contract())
        } else {
            None
        }
    }

    #[cfg(feature = "rocm")]
    pub(crate) fn from_rocm_device(device: &RocmDevice) -> Self {
        let mut props = unsafe { std::mem::zeroed::<hip::hipDeviceProp_tR0600>() };
        let status = unsafe { hip::hipGetDevicePropertiesR0600(&mut props, device.ordinal()) };
        if status != hip::hipError_t_hipSuccess {
            return Self::Unsupported(format!("hip_props_err:{status:?}"));
        }
        let end = props
            .gcnArchName
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(props.gcnArchName.len());
        let bytes: Vec<u8> = props.gcnArchName[..end].iter().map(|&c| c as u8).collect();
        Self::parse(&String::from_utf8_lossy(&bytes))
    }
}

pub(crate) fn check_rocm_arch_capture_gate(arch_name: &str) -> Result<RocmGraphArch, String> {
    let arch = RocmGraphArch::parse(arch_name);
    if arch.is_supported() {
        Ok(arch)
    } else {
        Err(format!(
            "unsupported ROCm arch `{}` for HipGraph capture",
            arch_name.trim()
        ))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RocmCapturePreconditions {
    pub(crate) arch: RocmGraphArch,
    pub(crate) instantiate_flags: u64,
    pub(crate) pool_reservation_active: bool,
    pub(crate) const_cache_pinned: bool,
    pub(crate) device_indirect_step_meta: bool,
    pub(crate) forbids_sync_transfers: bool,
    pub(crate) distinct_devices: usize,
}

impl RocmCapturePreconditions {
    pub(crate) fn for_arch(arch: RocmGraphArch) -> Self {
        Self {
            arch,
            instantiate_flags: ROCM_GRAPH_INSTANTIATE_FLAGS,
            pool_reservation_active: true,
            const_cache_pinned: true,
            device_indirect_step_meta: true,
            forbids_sync_transfers: true,
            distinct_devices: 1,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RocmCaptureAuditError {
    UnsupportedArch(String),
    ZeroDispatches,
    ContractViolations(Vec<GraphViolation>),
}

impl fmt::Display for RocmCaptureAuditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedArch(msg) => f.write_str(msg),
            Self::ZeroDispatches => f.write_str("ROCm HipGraph plan has zero GPU dispatches"),
            Self::ContractViolations(vs) => write!(f, "ROCm HipGraph violations: {vs:?}"),
        }
    }
}

/// Compile/plan-time `NativeGraphContract::for_kind(HipGraph)` audit gate for ROCm decode plans.
///
/// Enforces architecture gating (`gfx1151`/`gfx1201`/`gfx942`/`gfx950`), `instantiate_flags == 0`
/// + graph-lifetime pool reservation, pinned DSL const-cache, device-indirect step metadata,
/// zero synchronous H2D/D2H (`HIP 906` prevention), single-device locality, and the per-buffer
/// dispatch cap (`4096`). Fails closed on any violation.
pub(crate) fn audit_rocm_capture_plan(
    preconditions: &RocmCapturePreconditions,
    nodes: &[GraphNodeSpec],
) -> Result<GraphCaptureAudit, RocmCaptureAuditError> {
    if !preconditions.arch.is_supported() {
        return Err(RocmCaptureAuditError::UnsupportedArch(format!(
            "unsupported ROCm arch `{}` for HipGraph capture",
            preconditions.arch.canonical_name()
        )));
    }
    let contract = rocm_graph_contract();
    let mut audit = GraphCaptureAudit::new(contract);
    let kind = NativeGraphKind::HipGraph;
    if preconditions.instantiate_flags != ROCM_GRAPH_INSTANTIATE_FLAGS
        || !preconditions.pool_reservation_active
    {
        audit
            .violations
            .push(GraphViolation::UnpinnedScratchInCapture {
                kind,
                node: "rocm_graph:pool_reservation_and_flags0".into(),
            });
    }
    let checks: [(bool, GraphViolation); 3] = [
        (
            contract.requires_const_pinning && !preconditions.const_cache_pinned,
            GraphViolation::UnpinnedConstMeta {
                kind,
                node: "rocm_graph:dsl_const_cache".into(),
            },
        ),
        (
            contract.requires_device_indirect_step_meta && !preconditions.device_indirect_step_meta,
            GraphViolation::HostBakedDynamicScalar {
                kind,
                node: "rocm_graph:step_metadata".into(),
            },
        ),
        (
            contract.forbids_sync_htod_in_capture && !preconditions.forbids_sync_transfers,
            GraphViolation::BlockingSyncHtod {
                kind,
                node: "rocm_graph:hip906_sync_transfer_guard".into(),
            },
        ),
    ];
    for (failed, violation) in checks {
        if failed {
            audit.violations.push(violation);
        }
    }
    for node in nodes {
        audit.record_node(node);
    }
    audit.finalize(preconditions.distinct_devices);
    if !audit.violations.is_empty() {
        return Err(RocmCaptureAuditError::ContractViolations(audit.violations));
    }
    if audit.total_dispatches == 0 {
        return Err(RocmCaptureAuditError::ZeroDispatches);
    }
    Ok(audit)
}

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
            hip::hipGraphInstantiateWithFlags(
                &mut exec,
                graph,
                ROCM_GRAPH_INSTANTIATE_FLAGS as ::std::os::raw::c_ulonglong,
            )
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
    kv_generation: u64,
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
            kv_generation: crate::paged_attention::KV_GENERATION
                .load(std::sync::atomic::Ordering::Acquire),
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

    #[allow(dead_code)]
    pub(crate) fn recurrent_slot(&self) -> Option<usize> {
        self.recurrent_slot
    }

    #[allow(dead_code)]
    pub(crate) fn is_stale_for_generation(&self, pool_gen: u64, pers_gen: u64) -> bool {
        self.recurrent_pool_gen != pool_gen || self.personalization_gen != pers_gen
    }

    #[allow(dead_code)]
    pub(crate) fn is_single_device(&self) -> bool {
        self.tensors.iter().all(|t| t.location == self.device)
    }

    #[allow(dead_code)]
    pub(crate) fn validate_device_locality(&self) -> Result<(), GraphViolation> {
        let mut distinct = vec![self.device];
        for t in &self.tensors {
            if !distinct.contains(&t.location) {
                distinct.push(t.location);
            }
        }
        if distinct.len() > 1 {
            return Err(GraphViolation::MultiDeviceCaptureUnsupported {
                kind: NativeGraphKind::HipGraph,
                distinct_devices: distinct.len(),
            });
        }
        Ok(())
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
    let arch = RocmGraphArch::from_rocm_device(&device);
    if !arch.is_supported() {
        hanzo_ml::bail!(
            "ROCm HipGraph capture gated off for unsupported target `{}` (supported: gfx1151, gfx1201, gfx942, gfx950)",
            arch.canonical_name()
        );
    }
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

#[cfg(test)]
mod contract_tests {
    use super::*;
    use hanzo_ml::Device;

    fn assert_violation(
        res: Result<GraphCaptureAudit, RocmCaptureAuditError>,
        pred: impl Fn(&GraphViolation) -> bool,
    ) {
        assert!(matches!(
            res,
            Err(RocmCaptureAuditError::ContractViolations(ref vs)) if vs.iter().any(&pred)
        ));
    }

    #[test]
    fn rocm_contract_invariants_and_arch_gate_parity() {
        let c = rocm_graph_contract();
        assert_eq!(c.kind, NativeGraphKind::HipGraph);
        assert_eq!(ROCM_GRAPH_INSTANTIATE_FLAGS, 0);
        assert!(
            c.forbids_auto_free_on_launch
                && c.requires_const_pinning
                && c.requires_device_indirect_step_meta
                && c.forbids_sync_htod_in_capture
                && c.coalesces_single_command_buffer
        );
        assert_eq!(
            c.max_dispatches_per_buffer,
            ROCM_GRAPH_MAX_DISPATCHES_PER_BUFFER
        );

        let cases = [
            (
                "gfx1151:sramecc-:xnack-",
                RocmGraphArch::Gfx1151,
                true,
                HwProfile::AmdRadeon8060S,
            ),
            (
                "GFX1201",
                RocmGraphArch::Gfx1201,
                false,
                HwProfile::AmdRadeon8060S,
            ),
            (
                "gfx942:sramecc+:xnack-",
                RocmGraphArch::Gfx942,
                false,
                HwProfile::AmdInstinct,
            ),
            (
                "gfx950",
                RocmGraphArch::Gfx950,
                false,
                HwProfile::AmdInstinct,
            ),
        ];
        for (raw, expected, uma, hw) in cases {
            let arch = check_rocm_arch_capture_gate(raw).unwrap();
            assert_eq!(arch, expected);
            assert_eq!(arch.is_unified_memory(), uma);
            assert_eq!(arch.hw_profile(), Some(hw));
            assert_eq!(arch.contract(), Some(c));
        }
        for bad in ["", "gfx900", "gfx1030", "gfx1100", "unknown"] {
            assert!(check_rocm_arch_capture_gate(bad).is_err());
            let parsed = RocmGraphArch::parse(bad);
            assert!(
                !parsed.is_supported()
                    && parsed.hw_profile().is_none()
                    && parsed.contract().is_none()
            );
        }
    }

    #[test]
    fn rocm_capture_plan_audit_enforces_pool_const_hip906_and_budget() {
        let clean = vec![
            GraphNodeSpec::clean("hip_paged_attn_v2").with_dispatch_count(2),
            GraphNodeSpec::clean("hip_gdn_step").with_dispatch_count(1),
        ];
        for arch in [
            RocmGraphArch::Gfx1151,
            RocmGraphArch::Gfx1201,
            RocmGraphArch::Gfx942,
            RocmGraphArch::Gfx950,
        ] {
            let pre = RocmCapturePreconditions::for_arch(arch);
            let audit = audit_rocm_capture_plan(&pre, &clean).expect("clean HIP plan must pass");
            assert!(audit.is_clean() && audit.total_dispatches == 3);
        }

        let bad_arch = RocmCapturePreconditions::for_arch(RocmGraphArch::parse("gfx1030"));
        assert!(matches!(
            audit_rocm_capture_plan(&bad_arch, &clean),
            Err(RocmCaptureAuditError::UnsupportedArch(_))
        ));

        let pre = RocmCapturePreconditions::for_arch(RocmGraphArch::Gfx1151);
        let mut p = pre.clone();
        p.instantiate_flags = 1;
        assert_violation(audit_rocm_capture_plan(&p, &clean), |v| {
            matches!(v, GraphViolation::UnpinnedScratchInCapture { .. })
        });
        let mut p = pre.clone();
        p.pool_reservation_active = false;
        assert_violation(audit_rocm_capture_plan(&p, &clean), |v| {
            matches!(v, GraphViolation::UnpinnedScratchInCapture { .. })
        });
        let mut p = pre.clone();
        p.const_cache_pinned = false;
        assert_violation(audit_rocm_capture_plan(&p, &clean), |v| {
            matches!(v, GraphViolation::UnpinnedConstMeta { .. })
        });
        let mut p = pre.clone();
        p.device_indirect_step_meta = false;
        assert_violation(audit_rocm_capture_plan(&p, &clean), |v| {
            matches!(v, GraphViolation::HostBakedDynamicScalar { .. })
        });
        let mut p = pre.clone();
        p.distinct_devices = 2;
        assert_violation(audit_rocm_capture_plan(&p, &clean), |v| {
            matches!(v, GraphViolation::MultiDeviceCaptureUnsupported { .. })
        });
        let hip906 = [GraphNodeSpec::clean("hip_sync_htod").with_sync_htod(true)];
        assert_violation(audit_rocm_capture_plan(&pre, &hip906), |v| {
            matches!(v, GraphViolation::BlockingSyncHtod { .. })
        });
        let overflow = [GraphNodeSpec::clean("hip_huge")
            .with_dispatch_count(ROCM_GRAPH_MAX_DISPATCHES_PER_BUFFER + 1)];
        assert_violation(audit_rocm_capture_plan(&pre, &overflow), |v| {
            matches!(v, GraphViolation::DispatchBudgetExceeded { .. })
        });
    }

    #[test]
    fn rocm_key_locality_and_generation_staleness() -> hanzo_ml::Result<()> {
        let dev = &Device::Cpu;
        let loc = dev.location();
        let input = Tensor::from_vec(vec![7u32], (1, 1), dev)?;
        let mut meta = PagedAttentionInputMetadata::dummy(dev)?;
        meta.slot_mappings = HashMap::from([(loc, Tensor::from_vec(vec![3i64], (1, 1), dev)?)]);
        meta.block_tables = Some(HashMap::from([(
            loc,
            Tensor::from_vec(vec![1u32, 0, 0, 0], (1, 4), dev)?,
        )]));
        let key = RocmDecodeGraphKey::new(&input, &meta, 16)?
            .with_recurrent_slot(Some(2))
            .with_recurrent_pool_gen(5)
            .with_personalization(11, 3);
        assert!(key.is_single_device() && key.validate_device_locality().is_ok());
        assert_eq!(key.recurrent_slot(), Some(2));
        assert!(!key.is_stale_for_generation(5, 3));
        assert!(key.is_stale_for_generation(6, 3) && key.is_stale_for_generation(5, 4));
        Ok(())
    }
}
