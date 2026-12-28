//! NVFP4 GEMM on Blackwell block-scaled tensor cores.
//!
//! The MMA takes both operands in E2M1, so activations are quantized against
//! the checkpoint's calibrated `input_scale` and the packed weights are fed in
//! untouched. Weight-side setup (scale swizzle, per-column global scale) is
//! built once per layer; only the activation quantization is per call.

use std::ffi::{c_void, CStr};
use std::sync::{Mutex, OnceLock};

use float8::F8E4M3;
use half::{bf16, f16};
use hanzo_ml::cuda::cudarc::driver::CudaSlice;
use hanzo_ml::{CudaDevice, CudaStorage, DType, Device, Result, Shape, Storage, Tensor};

use crate::dispatch::{gpu_caps, CompiledKernelSet, CutlassSm12x, Nvfp4CutlassTile};
use crate::utils::slice_ptr;

pub use super::fused::{
    rms_norm_quantize_nvfp4, rms_norm_quantize_nvfp4_with_norm, swiglu_quantize_nvfp4,
    PreQuantizedNvfp4Input,
};

/// The block-scaled collective reads K in groups this wide.
const K_GRANULE: usize = 64;
/// Column alignment the collective requires of N.
const N_GRANULE: usize = 32;

/// The family-specific SM architecture this CUTLASS library was compiled for (`sm_120a` or `sm_121a`).
pub fn compiled_arch_name() -> &'static str {
    CompiledKernelSet::current()
        .compiled_nvfp4_cutlass_label()
        .unwrap_or("none")
}

const DTYPE_BF16: i32 = 0;
const DTYPE_F16: i32 = 1;
const KERNEL_PREFILL: i32 = 0;
const KERNEL_DECODE_DP32: i32 = 1;

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
struct Context {
    device: i32,
    sm_count: i32,
    dtype: i32,
    kernel: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ShapeMnk {
    m: i32,
    n: i32,
    k: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Launch {
    shape: ShapeMnk,
    context: Context,
    a_packed: *const c_void,
    w_packed: *const c_void,
    a_scale_swizzled: *const c_void,
    w_scale_swizzled: *const c_void,
    weight_global: *const f32,
    activation_global: *const f32,
    output: *mut c_void,
    workspace: *mut c_void,
    workspace_bytes: usize,
    stream: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RmsNormQuantLaunch {
    m: i32,
    k: i32,
    dtype: i32,
    eps: f32,
    input_scale: f32,
    x: *mut c_void,
    residual: *const c_void,
    weight: *const c_void,
    norm_out: *mut c_void,
    a_packed: *mut c_void,
    a_scale_swizzled: *mut c_void,
    a_scale_bytes: usize,
    activation_global_out: *mut f32,
    stream: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SwigluQuantLaunch {
    m: i32,
    k: i32,
    gate_row_stride: i32,
    up_row_stride: i32,
    dtype: i32,
    input_scale: f32,
    gate: *const c_void,
    up: *const c_void,
    a_packed: *mut c_void,
    a_scale_swizzled: *mut c_void,
    a_scale_bytes: usize,
    activation_global_out: *mut f32,
    stream: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Resources {
    context: Context,
    major: i32,
    minor: i32,
    threads: i32,
    registers_per_thread: i32,
    shared_bytes: usize,
    local_bytes: usize,
}

#[cfg(has_nvfp4_cutlass_sm120)]
extern "C" {
    fn hanzo_nvfp4_error_string_sm120a(status: i32) -> *const std::ffi::c_char;
    fn hanzo_nvfp4_prepare_sm120a(
        device: i32,
        dtype: i32,
        kernel: i32,
        resources: *mut Resources,
    ) -> i32;
    fn hanzo_nvfp4_workspace_size_sm120a(
        context: *const Context,
        shape: *const ShapeMnk,
        bytes: *mut usize,
    ) -> i32;
    fn hanzo_nvfp4_gemm_sm120a(launch: *const Launch) -> i32;
    fn hanzo_nvfp4_gemm_prequant_sm120a(launch: *const Launch) -> i32;
    fn hanzo_nvfp4_rms_norm_quant_sm120a(launch: *const RmsNormQuantLaunch) -> i32;
    fn hanzo_nvfp4_swiglu_quant_sm120a(launch: *const SwigluQuantLaunch) -> i32;
    fn hanzo_nvfp4_swizzle_cuda_sm120a(
        source: *const c_void,
        dest: *mut c_void,
        rows: i32,
        k: i32,
        dest_bytes: usize,
        stream: *mut c_void,
    ) -> i32;
}

#[cfg(has_nvfp4_cutlass_sm121)]
extern "C" {
    fn hanzo_nvfp4_error_string_sm121a(status: i32) -> *const std::ffi::c_char;
    fn hanzo_nvfp4_prepare_sm121a(
        device: i32,
        dtype: i32,
        kernel: i32,
        resources: *mut Resources,
    ) -> i32;
    fn hanzo_nvfp4_workspace_size_sm121a(
        context: *const Context,
        shape: *const ShapeMnk,
        bytes: *mut usize,
    ) -> i32;
    fn hanzo_nvfp4_gemm_sm121a(launch: *const Launch) -> i32;
    fn hanzo_nvfp4_gemm_prequant_sm121a(launch: *const Launch) -> i32;
    fn hanzo_nvfp4_rms_norm_quant_sm121a(launch: *const RmsNormQuantLaunch) -> i32;
    fn hanzo_nvfp4_swiglu_quant_sm121a(launch: *const SwigluQuantLaunch) -> i32;
    fn hanzo_nvfp4_swizzle_cuda_sm121a(
        source: *const c_void,
        dest: *mut c_void,
        rows: i32,
        k: i32,
        dest_bytes: usize,
        stream: *mut c_void,
    ) -> i32;
}

extern "C" {
    fn nvfp4_quantize_scale_bytes(rows: i32, k: i32) -> usize;
    fn nvfp4_quantize_activations_f16(
        input: *const f16,
        packed: *mut u8,
        scale_swizzled: *mut u8,
        m: i32,
        k: i32,
        global: f32,
        stream: *mut c_void,
    );
    fn nvfp4_quantize_activations_bf16(
        input: *const bf16,
        packed: *mut u8,
        scale_swizzled: *mut u8,
        m: i32,
        k: i32,
        global: f32,
        stream: *mut c_void,
    );
}

#[inline]
unsafe fn ffi_error_string(target: CutlassSm12x, status: i32) -> *const std::ffi::c_char {
    match target {
        #[cfg(has_nvfp4_cutlass_sm120)]
        CutlassSm12x::Sm120a => hanzo_nvfp4_error_string_sm120a(status),
        #[cfg(not(has_nvfp4_cutlass_sm120))]
        CutlassSm12x::Sm120a => unreachable!("sm_120a CUTLASS NVFP4 cubin not compiled"),
        #[cfg(has_nvfp4_cutlass_sm121)]
        CutlassSm12x::Sm121a => hanzo_nvfp4_error_string_sm121a(status),
        #[cfg(not(has_nvfp4_cutlass_sm121))]
        CutlassSm12x::Sm121a => unreachable!("sm_121a CUTLASS NVFP4 cubin not compiled"),
    }
}

#[inline]
unsafe fn ffi_prepare(
    target: CutlassSm12x,
    device: i32,
    dtype: i32,
    kernel: i32,
    resources: *mut Resources,
) -> i32 {
    match target {
        #[cfg(has_nvfp4_cutlass_sm120)]
        CutlassSm12x::Sm120a => hanzo_nvfp4_prepare_sm120a(device, dtype, kernel, resources),
        #[cfg(not(has_nvfp4_cutlass_sm120))]
        CutlassSm12x::Sm120a => unreachable!("sm_120a CUTLASS NVFP4 cubin not compiled"),
        #[cfg(has_nvfp4_cutlass_sm121)]
        CutlassSm12x::Sm121a => hanzo_nvfp4_prepare_sm121a(device, dtype, kernel, resources),
        #[cfg(not(has_nvfp4_cutlass_sm121))]
        CutlassSm12x::Sm121a => unreachable!("sm_121a CUTLASS NVFP4 cubin not compiled"),
    }
}

#[inline]
unsafe fn ffi_workspace_size(
    target: CutlassSm12x,
    context: *const Context,
    shape: *const ShapeMnk,
    bytes: *mut usize,
) -> i32 {
    match target {
        #[cfg(has_nvfp4_cutlass_sm120)]
        CutlassSm12x::Sm120a => hanzo_nvfp4_workspace_size_sm120a(context, shape, bytes),
        #[cfg(not(has_nvfp4_cutlass_sm120))]
        CutlassSm12x::Sm120a => unreachable!("sm_120a CUTLASS NVFP4 cubin not compiled"),
        #[cfg(has_nvfp4_cutlass_sm121)]
        CutlassSm12x::Sm121a => hanzo_nvfp4_workspace_size_sm121a(context, shape, bytes),
        #[cfg(not(has_nvfp4_cutlass_sm121))]
        CutlassSm12x::Sm121a => unreachable!("sm_121a CUTLASS NVFP4 cubin not compiled"),
    }
}

#[inline]
unsafe fn ffi_gemm(target: CutlassSm12x, launch: *const Launch) -> i32 {
    match target {
        #[cfg(has_nvfp4_cutlass_sm120)]
        CutlassSm12x::Sm120a => hanzo_nvfp4_gemm_sm120a(launch),
        #[cfg(not(has_nvfp4_cutlass_sm120))]
        CutlassSm12x::Sm120a => unreachable!("sm_120a CUTLASS NVFP4 cubin not compiled"),
        #[cfg(has_nvfp4_cutlass_sm121)]
        CutlassSm12x::Sm121a => hanzo_nvfp4_gemm_sm121a(launch),
        #[cfg(not(has_nvfp4_cutlass_sm121))]
        CutlassSm12x::Sm121a => unreachable!("sm_121a CUTLASS NVFP4 cubin not compiled"),
    }
}

#[inline]
unsafe fn ffi_gemm_prequant(target: CutlassSm12x, launch: *const Launch) -> i32 {
    match target {
        #[cfg(has_nvfp4_cutlass_sm120)]
        CutlassSm12x::Sm120a => hanzo_nvfp4_gemm_prequant_sm120a(launch),
        #[cfg(not(has_nvfp4_cutlass_sm120))]
        CutlassSm12x::Sm120a => unreachable!("sm_120a CUTLASS NVFP4 cubin not compiled"),
        #[cfg(has_nvfp4_cutlass_sm121)]
        CutlassSm12x::Sm121a => hanzo_nvfp4_gemm_prequant_sm121a(launch),
        #[cfg(not(has_nvfp4_cutlass_sm121))]
        CutlassSm12x::Sm121a => unreachable!("sm_121a CUTLASS NVFP4 cubin not compiled"),
    }
}

#[inline]
unsafe fn ffi_rms_norm_quant(target: CutlassSm12x, launch: *const RmsNormQuantLaunch) -> i32 {
    match target {
        #[cfg(has_nvfp4_cutlass_sm120)]
        CutlassSm12x::Sm120a => hanzo_nvfp4_rms_norm_quant_sm120a(launch),
        #[cfg(not(has_nvfp4_cutlass_sm120))]
        CutlassSm12x::Sm120a => unreachable!("sm_120a CUTLASS NVFP4 cubin not compiled"),
        #[cfg(has_nvfp4_cutlass_sm121)]
        CutlassSm12x::Sm121a => hanzo_nvfp4_rms_norm_quant_sm121a(launch),
        #[cfg(not(has_nvfp4_cutlass_sm121))]
        CutlassSm12x::Sm121a => unreachable!("sm_121a CUTLASS NVFP4 cubin not compiled"),
    }
}

#[inline]
unsafe fn ffi_swiglu_quant(target: CutlassSm12x, launch: *const SwigluQuantLaunch) -> i32 {
    match target {
        #[cfg(has_nvfp4_cutlass_sm120)]
        CutlassSm12x::Sm120a => hanzo_nvfp4_swiglu_quant_sm120a(launch),
        #[cfg(not(has_nvfp4_cutlass_sm120))]
        CutlassSm12x::Sm120a => unreachable!("sm_120a CUTLASS NVFP4 cubin not compiled"),
        #[cfg(has_nvfp4_cutlass_sm121)]
        CutlassSm12x::Sm121a => hanzo_nvfp4_swiglu_quant_sm121a(launch),
        #[cfg(not(has_nvfp4_cutlass_sm121))]
        CutlassSm12x::Sm121a => unreachable!("sm_121a CUTLASS NVFP4 cubin not compiled"),
    }
}

#[inline]
pub(crate) unsafe fn ffi_swizzle_cuda(
    target: CutlassSm12x,
    source: *const c_void,
    dest: *mut c_void,
    rows: i32,
    k: i32,
    dest_bytes: usize,
    stream: *mut c_void,
) -> i32 {
    match target {
        #[cfg(has_nvfp4_cutlass_sm120)]
        CutlassSm12x::Sm120a => {
            hanzo_nvfp4_swizzle_cuda_sm120a(source, dest, rows, k, dest_bytes, stream)
        }
        #[cfg(not(has_nvfp4_cutlass_sm120))]
        CutlassSm12x::Sm120a => unreachable!("sm_120a CUTLASS NVFP4 cubin not compiled"),
        #[cfg(has_nvfp4_cutlass_sm121)]
        CutlassSm12x::Sm121a => {
            hanzo_nvfp4_swizzle_cuda_sm121a(source, dest, rows, k, dest_bytes, stream)
        }
        #[cfg(not(has_nvfp4_cutlass_sm121))]
        CutlassSm12x::Sm121a => unreachable!("sm_121a CUTLASS NVFP4 cubin not compiled"),
    }
}

fn check(target: CutlassSm12x, status: i32, what: &str) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    let message = unsafe { CStr::from_ptr(ffi_error_string(target, status)) };
    hanzo_ml::bail!(
        "NVFP4 block-scaled ({}) {what} failed: {}",
        target.as_str(),
        message.to_string_lossy()
    )
}

fn dtype_code(dtype: DType) -> Result<i32> {
    match dtype {
        DType::BF16 => Ok(DTYPE_BF16),
        DType::F16 => Ok(DTYPE_F16),
        other => hanzo_ml::bail!("NVFP4 block-scaled GEMM has no {other:?} path"),
    }
}

pub(crate) fn require_target(dev: &CudaDevice) -> Result<CutlassSm12x> {
    let caps = gpu_caps(dev);
    caps.matching_nvfp4_cutlass().ok_or_else(|| {
        hanzo_ml::Error::Msg(format!(
            "NVFP4 CUTLASS requires a compiled SM12x target ({}), got {}",
            compiled_arch_name(),
            caps.arch.as_str()
        ))
    })
}

/// Whether this device carries the compiled block-scaled MMA cubin.
pub fn device_supported(dev: &CudaDevice) -> bool {
    gpu_caps(dev).matching_nvfp4_cutlass().is_some()
}

/// Whether a GEMM of this shape meets the collective's alignment.
pub fn shape_supported(n: usize, k: usize) -> bool {
    n % N_GRANULE == 0 && k % K_GRANULE == 0
}

/// Prepared once per (device, dtype): sets the kernel's shared-memory attribute
/// and reports the SM count the scheduler needs.
fn context_for(
    dev: &CudaDevice,
    target: CutlassSm12x,
    dtype: DType,
    kernel: i32,
) -> Result<Context> {
    static PREPARED: OnceLock<Mutex<Vec<(i32, i32, i32, Context)>>> = OnceLock::new();
    let cache = PREPARED.get_or_init(|| Mutex::new(Vec::new()));
    let device = dev.cuda_stream().context().ordinal() as i32;
    let code = dtype_code(dtype)?;

    let mut guard = cache.lock().expect("NVFP4 context cache poisoned");
    if let Some((_, _, _, context)) = guard
        .iter()
        .find(|(d, t, k, _)| *d == device && *t == code && *k == kernel)
    {
        return Ok(*context);
    }
    let mut resources = Resources::default();
    check(
        target,
        unsafe { ffi_prepare(target, device, code, kernel, &mut resources) },
        "prepare",
    )?;
    guard.push((device, code, kernel, resources.context));
    Ok(resources.context)
}

/// Weight-side state the GEMM needs, built once when the layer loads.
#[derive(Debug)]
pub struct Weights {
    scale_swizzled: CudaSlice<u8>,
    /// One FP32 scale per output column, which is what the epilogue broadcasts.
    weight_global: Tensor,
    activation_global: Tensor,
    activation_scale: f32,
    n: usize,
    k: usize,
    dtype: DType,
    target: CutlassSm12x,
}

impl Weights {
    pub(crate) fn activation_global(&self) -> &Tensor {
        &self.activation_global
    }
    pub(crate) fn k(&self) -> usize {
        self.k
    }

    /// `scale` is the checkpoint's E4M3 block scale [N, K/16], `weight_global`
    /// its `weight_scale_2`, `activation_scale` its calibrated `input_scale`.
    pub fn new(
        scale: &Tensor,
        weight_global: f32,
        activation_scale: f32,
        n: usize,
        k: usize,
        dtype: DType,
    ) -> Result<Self> {
        let Device::Cuda(dev) = scale.device().clone() else {
            hanzo_ml::bail!("NVFP4 block-scaled weights need a CUDA tensor");
        };
        let target = require_target(&dev)?;
        let device = scale.device().clone();
        let stream = dev.cuda_stream();

        let bytes = unsafe { nvfp4_quantize_scale_bytes(n as i32, k as i32) };
        let swizzled = dev.alloc_zeros::<u8>(bytes)?;

        let scale = scale.contiguous()?;
        let scale_storage = scale.storage_and_layout().0;
        let scale_slice = match &*scale_storage {
            Storage::Cuda(s) => s.as_cuda_slice::<F8E4M3>()?,
            _ => hanzo_ml::bail!("Expected CUDA storage for NVFP4 block scales"),
        };
        {
            let (src, _src_guard) = slice_ptr(scale_slice, scale.layout().start_offset());
            let (dst, _dst_guard) = slice_ptr(&swizzled, 0);
            check(
                target,
                unsafe {
                    ffi_swizzle_cuda(
                        target,
                        src as *const c_void,
                        dst as *mut c_void,
                        n as i32,
                        k as i32,
                        bytes,
                        stream.cu_stream() as *mut c_void,
                    )
                },
                "weight scale swizzle",
            )?;
        }

        Ok(Self {
            scale_swizzled: swizzled,
            weight_global: Tensor::from_vec(vec![weight_global; n], n, &device)?,
            activation_global: Tensor::from_vec(vec![activation_scale], 1, &device)?,
            activation_scale,
            n,
            k,
            dtype,
            target,
        })
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }
}

/// `output = quantize(input) @ weight.T`, both operands E2M1 on tensor cores.
pub fn matmul(input: &Tensor, weight: &Tensor, weights: &Weights) -> Result<Tensor> {
    let Device::Cuda(dev) = input.device().clone() else {
        hanzo_ml::bail!("NVFP4 block-scaled GEMM needs a CUDA tensor");
    };
    if input.dtype() != weights.dtype {
        hanzo_ml::bail!(
            "NVFP4 block-scaled GEMM got {:?} activations for {:?} weights",
            input.dtype(),
            weights.dtype
        );
    }
    let m = input.dim(0)?;
    let k = input.dim(1)?;
    if k != weights.k {
        hanzo_ml::bail!("NVFP4 block-scaled GEMM K mismatch: {k} vs {}", weights.k);
    }
    let n = weights.n;
    let target = weights.target;

    let kernel = match Nvfp4CutlassTile::for_rows(m) {
        Nvfp4CutlassTile::DecodeDp32 => KERNEL_DECODE_DP32,
        Nvfp4CutlassTile::Prefill => KERNEL_PREFILL,
    };
    let context = context_for(&dev, target, weights.dtype, kernel)?;
    let cu_stream = dev.cuda_stream().cu_stream() as *mut c_void;

    // `nvfp4_quantize_activations_*` overwrites every byte of `a_packed`, so avoid a redundant
    // cuMemset; `a_scale` must arrive zeroed because padded scale rows are left untouched.
    let a_packed = unsafe { dev.alloc::<u8>(m * k / 2) }?;
    let a_scale_bytes = unsafe { nvfp4_quantize_scale_bytes(m as i32, k as i32) };
    let a_scale = dev.alloc_zeros::<u8>(a_scale_bytes)?;

    let input = input.contiguous()?;
    let input_storage = input.storage_and_layout().0;
    let (a_ptr, _a_guard) = slice_ptr(&a_packed, 0);
    let (as_ptr, _as_guard) = slice_ptr(&a_scale, 0);

    match weights.dtype {
        DType::BF16 => {
            let s = match &*input_storage {
                Storage::Cuda(s) => s.as_cuda_slice::<bf16>()?,
                _ => hanzo_ml::bail!("Expected CUDA storage for NVFP4 activations"),
            };
            let (x_ptr, _x_guard) = slice_ptr(s, input.layout().start_offset());
            unsafe {
                nvfp4_quantize_activations_bf16(
                    x_ptr as *const bf16,
                    a_ptr as *mut u8,
                    as_ptr as *mut u8,
                    m as i32,
                    k as i32,
                    weights.activation_scale,
                    cu_stream,
                )
            };
        }
        _ => {
            let s = match &*input_storage {
                Storage::Cuda(s) => s.as_cuda_slice::<f16>()?,
                _ => hanzo_ml::bail!("Expected CUDA storage for NVFP4 activations"),
            };
            let (x_ptr, _x_guard) = slice_ptr(s, input.layout().start_offset());
            unsafe {
                nvfp4_quantize_activations_f16(
                    x_ptr as *const f16,
                    a_ptr as *mut u8,
                    as_ptr as *mut u8,
                    m as i32,
                    k as i32,
                    weights.activation_scale,
                    cu_stream,
                )
            };
        }
    }

    let weight = weight.contiguous()?;
    let weight_storage = weight.storage_and_layout().0;
    let weight_slice = match &*weight_storage {
        Storage::Cuda(s) => s.as_cuda_slice::<u8>()?,
        _ => hanzo_ml::bail!("Expected CUDA storage for NVFP4 weights"),
    };
    let wg_storage = weights.weight_global.storage_and_layout().0;
    let wg_slice = match &*wg_storage {
        Storage::Cuda(s) => s.as_cuda_slice::<f32>()?,
        _ => hanzo_ml::bail!("Expected CUDA storage for NVFP4 global weight scale"),
    };
    let ag_storage = weights.activation_global.storage_and_layout().0;
    let ag_slice = match &*ag_storage {
        Storage::Cuda(s) => s.as_cuda_slice::<f32>()?,
        _ => hanzo_ml::bail!("Expected CUDA storage for NVFP4 global activation scale"),
    };

    let (w_ptr, _w_guard) = slice_ptr(weight_slice, weight.layout().start_offset());
    let (ws_ptr, _ws_guard) = slice_ptr(&weights.scale_swizzled, 0);
    let (wg_ptr, _wg_guard) = slice_ptr(wg_slice, weights.weight_global.layout().start_offset());
    let (ag_ptr, _ag_guard) =
        slice_ptr(ag_slice, weights.activation_global.layout().start_offset());

    let shape = ShapeMnk {
        m: m as i32,
        n: n as i32,
        k: k as i32,
    };
    let mut workspace_bytes = 0usize;
    check(
        target,
        unsafe { ffi_workspace_size(target, &context, &shape, &mut workspace_bytes) },
        "workspace size",
    )?;
    let workspace = if workspace_bytes > 0 {
        Some(unsafe { dev.alloc::<u8>(workspace_bytes) }?)
    } else {
        None
    };
    let work_binding = workspace.as_ref().map(|w| slice_ptr(w, 0));
    let work_ptr = work_binding
        .as_ref()
        .map_or(std::ptr::null_mut(), |(ptr, _)| *ptr as *mut c_void);

    macro_rules! run {
        ($ty:ty) => {{
            // CUTLASS epilogue (beta = 0) writes every output element; skip cuMemset.
            let output = unsafe { dev.alloc::<$ty>(m * n) }?;
            {
                let (o_ptr, _o_guard) = slice_ptr(&output, 0);
                let launch = Launch {
                    shape,
                    context,
                    a_packed: a_ptr as *const c_void,
                    w_packed: w_ptr as *const c_void,
                    a_scale_swizzled: as_ptr as *const c_void,
                    w_scale_swizzled: ws_ptr as *const c_void,
                    weight_global: wg_ptr as *const f32,
                    activation_global: ag_ptr as *const f32,
                    output: o_ptr as *mut c_void,
                    workspace: work_ptr,
                    workspace_bytes,
                    stream: cu_stream,
                };
                check(target, unsafe { ffi_gemm(target, &launch) }, "gemm")?;
            }
            Ok(Tensor::from((
                Storage::Cuda(CudaStorage::wrap_cuda_slice(output, dev.clone())),
                Shape::from((m, n)),
            )))
        }};
    }

    match weights.dtype {
        DType::BF16 => run!(bf16),
        _ => run!(f16),
    }
}

/// Fused Blackwell `RMSNorm (+ optional in-place residual add x += residual) -> NVFP4`
/// quantization producing a [`PreQuantizedNvfp4Input`] with zero host syncs.
pub(crate) fn rms_norm_quantize_cuda(
    x: &Tensor,
    residual: Option<&Tensor>,
    weight: &Tensor,
    eps: f32,
    input_scale: f32,
) -> Result<PreQuantizedNvfp4Input> {
    let (_, pre) = rms_norm_quantize_cuda_inner(x, residual, weight, eps, input_scale, false)?;
    Ok(pre)
}

/// Variant of [`rms_norm_quantize_cuda`] that also writes the exact `RN_dtype` normalized
/// activation tensor in the same register pass (for MoE router + routed expert reuse).
pub(crate) fn rms_norm_quantize_with_norm_cuda(
    x: &Tensor,
    residual: Option<&Tensor>,
    weight: &Tensor,
    eps: f32,
    input_scale: f32,
) -> Result<(Option<Tensor>, Tensor, PreQuantizedNvfp4Input)> {
    let (normed, pre) = rms_norm_quantize_cuda_inner(x, residual, weight, eps, input_scale, true)?;
    let res_out = pre.residual_out().cloned();
    Ok((
        res_out,
        normed.expect("rms_norm_quantize_with_norm_cuda must produce norm_out"),
        pre,
    ))
}

fn rms_norm_quantize_cuda_inner(
    x: &Tensor,
    residual: Option<&Tensor>,
    weight: &Tensor,
    eps: f32,
    input_scale: f32,
    write_norm: bool,
) -> Result<(Option<Tensor>, PreQuantizedNvfp4Input)> {
    let Device::Cuda(dev) = x.device().clone() else {
        hanzo_ml::bail!("NVFP4 fused RMSNorm quantize needs a CUDA tensor");
    };
    let target = require_target(&dev)?;
    let (m, k) = x.dims2()?;
    let dtype = x.dtype();
    let code = dtype_code(dtype)?;
    let cu_stream = dev.cuda_stream().cu_stream() as *mut c_void;

    let x_contig = if residual.is_some() {
        // Already validated contiguous in fused::rms_norm_quantize_nvfp4 so `x` updates in-place.
        x.clone()
    } else {
        x.contiguous()?
    };
    let residual_contig = match residual {
        Some(r) => Some(r.contiguous()?),
        None => None,
    };
    let weight_contig = weight.contiguous()?;

    let a_scale_bytes = unsafe { nvfp4_quantize_scale_bytes(m as i32, k as i32) };
    // Kernel overwrites every byte of a_packed (and optional norm_out), zeroes all padded scale
    // slots, and writes activation_global on-device: zero cuMemset, zero HtoD, CUDA-graph safe.
    let a_packed = unsafe { dev.alloc::<u8>(m * k / 2) }?;
    let a_scale = unsafe { dev.alloc::<u8>(a_scale_bytes) }?;
    let activation_global = unsafe { dev.alloc::<f32>(1) }?;

    let norm_tensor = {
        let x_storage = x_contig.storage_and_layout().0;
        let w_storage = weight_contig.storage_and_layout().0;
        let r_storage = residual_contig.as_ref().map(|r| r.storage_and_layout().0);

        let (a_ptr, _a_guard) = slice_ptr(&a_packed, 0);
        let (as_ptr, _as_guard) = slice_ptr(&a_scale, 0);
        let (ag_ptr, _ag_guard) = slice_ptr(&activation_global, 0);

        macro_rules! launch_fused {
            ($ty:ty) => {{
                let x_slice = match &*x_storage {
                    Storage::Cuda(s) => s.as_cuda_slice::<$ty>()?,
                    _ => hanzo_ml::bail!("Expected CUDA storage for NVFP4 fused RMSNorm x"),
                };
                let w_slice = match &*w_storage {
                    Storage::Cuda(s) => s.as_cuda_slice::<$ty>()?,
                    _ => hanzo_ml::bail!("Expected CUDA storage for NVFP4 fused RMSNorm weight"),
                };
                let (x_ptr, _x_guard) = slice_ptr(x_slice, x_contig.layout().start_offset());
                let (w_ptr, _w_guard) = slice_ptr(w_slice, weight_contig.layout().start_offset());
                let r_binding = match (&r_storage, &residual_contig) {
                    (Some(rs), Some(rc)) => {
                        let r_slice = match &**rs {
                            Storage::Cuda(s) => s.as_cuda_slice::<$ty>()?,
                            _ => hanzo_ml::bail!(
                                "Expected CUDA storage for NVFP4 fused RMSNorm residual"
                            ),
                        };
                        Some(slice_ptr(r_slice, rc.layout().start_offset()))
                    }
                    _ => None,
                };
                let r_ptr = r_binding
                    .as_ref()
                    .map_or(std::ptr::null(), |(ptr, _)| *ptr as *const c_void);
                let norm_buf = if write_norm {
                    Some(unsafe { dev.alloc::<$ty>(m * k) }?)
                } else {
                    None
                };
                {
                    let norm_binding = norm_buf.as_ref().map(|b| slice_ptr(b, 0));
                    let norm_ptr = norm_binding
                        .as_ref()
                        .map_or(std::ptr::null_mut(), |(ptr, _)| *ptr as *mut c_void);
                    let launch = RmsNormQuantLaunch {
                        m: m as i32,
                        k: k as i32,
                        dtype: code,
                        eps,
                        input_scale,
                        x: x_ptr as *mut c_void,
                        residual: r_ptr,
                        weight: w_ptr as *const c_void,
                        norm_out: norm_ptr,
                        a_packed: a_ptr as *mut c_void,
                        a_scale_swizzled: as_ptr as *mut c_void,
                        a_scale_bytes,
                        activation_global_out: ag_ptr as *mut f32,
                        stream: cu_stream,
                    };
                    check(
                        target,
                        unsafe { ffi_rms_norm_quant(target, &launch) },
                        "rms_norm_quant",
                    )?;
                }
                norm_buf.map(|buf| {
                    Tensor::from((
                        Storage::Cuda(CudaStorage::wrap_cuda_slice(buf, dev.clone())),
                        Shape::from((m, k)),
                    ))
                })
            }};
        }

        match dtype {
            DType::BF16 => launch_fused!(bf16),
            _ => launch_fused!(f16),
        }
    };

    Ok((
        norm_tensor,
        PreQuantizedNvfp4Input::from_parts(
            Tensor::from((
                Storage::Cuda(CudaStorage::wrap_cuda_slice(a_packed, dev.clone())),
                Shape::from((m, k / 2)),
            )),
            Tensor::from((
                Storage::Cuda(CudaStorage::wrap_cuda_slice(a_scale, dev.clone())),
                Shape::from(a_scale_bytes),
            )),
            Tensor::from((
                Storage::Cuda(CudaStorage::wrap_cuda_slice(activation_global, dev.clone())),
                Shape::from(1),
            )),
            residual.map(|_| x_contig),
            m,
            k,
            input_scale,
            dtype,
        ),
    ))
}

fn resolve_2d_strided(t: &Tensor) -> Result<(Tensor, usize)> {
    let (m, k) = t.dims2()?;
    let stride = t.layout().stride();
    if stride.len() == 2 && stride[1] == 1 {
        let row_stride = if m == 1 { k } else { stride[0] };
        if row_stride >= k && row_stride <= i32::MAX as usize {
            return Ok((t.clone(), row_stride));
        }
    }
    Ok((t.contiguous()?, k))
}

/// Fused Blackwell `SwiGLU (RN_dtype(silu_f32(gate) * up_f32)) -> NVFP4` activation
/// quantization producing a [`PreQuantizedNvfp4Input`] with zero host syncs and zero
/// intermediate BF16/FP16 HBM round-trips. Supports both contiguous `[M, K]` inputs and
/// zero-copy views into merged `[M, 2*K]` gate_up outputs via explicit row strides.
pub(crate) fn swiglu_quantize_cuda(
    gate: &Tensor,
    up: &Tensor,
    input_scale: f32,
    activation_global_hint: Option<&Tensor>,
) -> Result<PreQuantizedNvfp4Input> {
    let Device::Cuda(dev) = gate.device().clone() else {
        hanzo_ml::bail!("NVFP4 fused SwiGLU quantize needs a CUDA tensor");
    };
    let target = require_target(&dev)?;
    let (m, k) = gate.dims2()?;
    let dtype = gate.dtype();
    let code = dtype_code(dtype)?;
    let cu_stream = dev.cuda_stream().cu_stream() as *mut c_void;

    let (gate_view, gate_row_stride) = resolve_2d_strided(gate)?;
    let (up_view, up_row_stride) = resolve_2d_strided(up)?;

    let a_scale_bytes = unsafe { nvfp4_quantize_scale_bytes(m as i32, k as i32) };
    // Kernel overwrites every byte of a_packed, zeroes all padded scale slots, and writes
    // activation_global on-device when no hint is provided: zero cuMemset, zero HtoD memcpy.
    let a_packed = unsafe { dev.alloc::<u8>(m * k / 2) }?;
    let a_scale = unsafe { dev.alloc::<u8>(a_scale_bytes) }?;

    let reuse_global = activation_global_hint.filter(|t| {
        t.device().same_device(gate.device()) && t.dtype() == DType::F32 && t.elem_count() == 1
    });
    let activation_global_alloc = if reuse_global.is_some() {
        None
    } else {
        Some(unsafe { dev.alloc::<f32>(1) }?)
    };

    {
        let g_storage = gate_view.storage_and_layout().0;
        let u_storage = up_view.storage_and_layout().0;

        let (a_ptr, _a_guard) = slice_ptr(&a_packed, 0);
        let (as_ptr, _as_guard) = slice_ptr(&a_scale, 0);
        let ag_binding = activation_global_alloc.as_ref().map(|ag| slice_ptr(ag, 0));
        let ag_ptr = ag_binding
            .as_ref()
            .map_or(std::ptr::null_mut(), |(ptr, _)| *ptr as *mut f32);

        macro_rules! launch_swiglu {
            ($ty:ty) => {{
                let g_slice = match &*g_storage {
                    Storage::Cuda(s) => s.as_cuda_slice::<$ty>()?,
                    _ => hanzo_ml::bail!("Expected CUDA storage for NVFP4 fused SwiGLU gate"),
                };
                let u_slice = match &*u_storage {
                    Storage::Cuda(s) => s.as_cuda_slice::<$ty>()?,
                    _ => hanzo_ml::bail!("Expected CUDA storage for NVFP4 fused SwiGLU up"),
                };
                let (g_ptr, _g_guard) = slice_ptr(g_slice, gate_view.layout().start_offset());
                let (u_ptr, _u_guard) = slice_ptr(u_slice, up_view.layout().start_offset());

                let launch = SwigluQuantLaunch {
                    m: m as i32,
                    k: k as i32,
                    gate_row_stride: gate_row_stride as i32,
                    up_row_stride: up_row_stride as i32,
                    dtype: code,
                    input_scale,
                    gate: g_ptr as *const c_void,
                    up: u_ptr as *const c_void,
                    a_packed: a_ptr as *mut c_void,
                    a_scale_swizzled: as_ptr as *mut c_void,
                    a_scale_bytes,
                    activation_global_out: ag_ptr,
                    stream: cu_stream,
                };
                check(
                    target,
                    unsafe { ffi_swiglu_quant(target, &launch) },
                    "swiglu_quant",
                )?;
            }};
        }

        match dtype {
            DType::BF16 => launch_swiglu!(bf16),
            _ => launch_swiglu!(f16),
        }
    }

    let activation_global = match (reuse_global, activation_global_alloc) {
        (Some(t), _) => t.clone(),
        (None, Some(ag)) => Tensor::from((
            Storage::Cuda(CudaStorage::wrap_cuda_slice(ag, dev.clone())),
            Shape::from(1),
        )),
        (None, None) => unreachable!(),
    };

    Ok(PreQuantizedNvfp4Input::from_parts(
        Tensor::from((
            Storage::Cuda(CudaStorage::wrap_cuda_slice(a_packed, dev.clone())),
            Shape::from((m, k / 2)),
        )),
        Tensor::from((
            Storage::Cuda(CudaStorage::wrap_cuda_slice(a_scale, dev.clone())),
            Shape::from(a_scale_bytes),
        )),
        activation_global,
        None,
        m,
        k,
        input_scale,
        dtype,
    ))
}

/// Standalone Blackwell NVFP4 activation quantization into a [`PreQuantizedNvfp4Input`] so
/// sibling projections sharing already-normalized inputs (e.g. Zen 7 Hyper-Connections `u` ->
/// `Q/K/V`, GDN `in_proj_qkv`/`in_proj_z`, shared expert `gate`/`up`) quantize once.
pub(crate) fn quantize_activations_cuda(
    x: &Tensor,
    input_scale: f32,
    activation_global_hint: Option<&Tensor>,
) -> Result<PreQuantizedNvfp4Input> {
    let Device::Cuda(dev) = x.device().clone() else {
        hanzo_ml::bail!("NVFP4 activation quantization needs a CUDA tensor");
    };
    let _ = require_target(&dev)?;
    let (m, k) = x.dims2()?;
    let dtype = x.dtype();
    let cu_stream = dev.cuda_stream().cu_stream() as *mut c_void;

    let a_packed = unsafe { dev.alloc::<u8>(m * k / 2) }?;
    let a_scale_bytes = unsafe { nvfp4_quantize_scale_bytes(m as i32, k as i32) };
    let a_scale = dev.alloc_zeros::<u8>(a_scale_bytes)?;

    {
        let x_contig = x.contiguous()?;
        let x_storage = x_contig.storage_and_layout().0;
        let (a_ptr, _a_guard) = slice_ptr(&a_packed, 0);
        let (as_ptr, _as_guard) = slice_ptr(&a_scale, 0);

        match dtype {
            DType::BF16 => {
                let s = match &*x_storage {
                    Storage::Cuda(s) => s.as_cuda_slice::<bf16>()?,
                    _ => hanzo_ml::bail!("Expected CUDA storage for NVFP4 activations"),
                };
                let (x_ptr, _x_guard) = slice_ptr(s, x_contig.layout().start_offset());
                unsafe {
                    nvfp4_quantize_activations_bf16(
                        x_ptr as *const bf16,
                        a_ptr as *mut u8,
                        as_ptr as *mut u8,
                        m as i32,
                        k as i32,
                        input_scale,
                        cu_stream,
                    )
                };
            }
            DType::F16 => {
                let s = match &*x_storage {
                    Storage::Cuda(s) => s.as_cuda_slice::<f16>()?,
                    _ => hanzo_ml::bail!("Expected CUDA storage for NVFP4 activations"),
                };
                let (x_ptr, _x_guard) = slice_ptr(s, x_contig.layout().start_offset());
                unsafe {
                    nvfp4_quantize_activations_f16(
                        x_ptr as *const f16,
                        a_ptr as *mut u8,
                        as_ptr as *mut u8,
                        m as i32,
                        k as i32,
                        input_scale,
                        cu_stream,
                    )
                };
            }
            other => hanzo_ml::bail!("quantize_activations_cuda supports BF16/F16, got {other:?}"),
        }
    }

    let activation_global = match activation_global_hint {
        Some(t) if t.device().same_device(x.device()) && t.dtype() == DType::F32 => t.clone(),
        _ => Tensor::from_vec(vec![input_scale], 1, x.device())?,
    };

    Ok(PreQuantizedNvfp4Input::from_parts(
        Tensor::from((
            Storage::Cuda(CudaStorage::wrap_cuda_slice(a_packed, dev.clone())),
            Shape::from((m, k / 2)),
        )),
        Tensor::from((
            Storage::Cuda(CudaStorage::wrap_cuda_slice(a_scale, dev.clone())),
            Shape::from(a_scale_bytes),
        )),
        activation_global,
        None,
        m,
        k,
        input_scale,
        dtype,
    ))
}

/// `output = input @ weight.T` consuming a pre-quantized [`PreQuantizedNvfp4Input`] directly on
/// Blackwell block-scaled tensor cores (`hanzo_nvfp4_gemm_prequant_sm12{0,1}a`), skipping
/// activation quantization so sibling projections (`Q/K/V`, `gate/up`) share one quantized input.
pub fn matmul_prequantized(
    input: &PreQuantizedNvfp4Input,
    weight: &Tensor,
    weights: &Weights,
) -> Result<Tensor> {
    let Device::Cuda(dev) = input.device().clone() else {
        hanzo_ml::bail!("NVFP4 pre-quantized GEMM needs a CUDA PreQuantizedNvfp4Input");
    };
    if input.dtype() != weights.dtype {
        hanzo_ml::bail!(
            "NVFP4 pre-quantized GEMM got {:?} activations for {:?} weights",
            input.dtype(),
            weights.dtype
        );
    }
    let m = input.m();
    let k = input.k();
    if k != weights.k {
        hanzo_ml::bail!("NVFP4 pre-quantized GEMM K mismatch: {k} vs {}", weights.k);
    }
    let n = weights.n;
    if !shape_supported(n, k) {
        hanzo_ml::bail!(
            "NVFP4 pre-quantized GEMM requires N % {N_GRANULE} == 0 and K % {K_GRANULE} == 0, got N={n}, K={k}"
        );
    }
    let target = weights.target;

    let kernel = match Nvfp4CutlassTile::for_rows(m) {
        Nvfp4CutlassTile::DecodeDp32 => KERNEL_DECODE_DP32,
        Nvfp4CutlassTile::Prefill => KERNEL_PREFILL,
    };
    let context = context_for(&dev, target, weights.dtype, kernel)?;
    let cu_stream = dev.cuda_stream().cu_stream() as *mut c_void;

    let a_packed = input.packed().contiguous()?;
    let a_scale = input.scale_swizzled().contiguous()?;
    let a_global = input.activation_global().contiguous()?;
    let weight = weight.contiguous()?;

    let a_storage = a_packed.storage_and_layout().0;
    let as_storage = a_scale.storage_and_layout().0;
    let ag_storage = a_global.storage_and_layout().0;
    let weight_storage = weight.storage_and_layout().0;
    let wg_storage = weights.weight_global.storage_and_layout().0;

    let a_slice = match &*a_storage {
        Storage::Cuda(s) => s.as_cuda_slice::<u8>()?,
        _ => hanzo_ml::bail!("Expected CUDA storage for pre-quantized NVFP4 activations"),
    };
    let as_slice = match &*as_storage {
        Storage::Cuda(s) => s.as_cuda_slice::<u8>()?,
        _ => hanzo_ml::bail!("Expected CUDA storage for pre-quantized NVFP4 activation scales"),
    };
    let ag_slice = match &*ag_storage {
        Storage::Cuda(s) => s.as_cuda_slice::<f32>()?,
        _ => hanzo_ml::bail!("Expected CUDA storage for pre-quantized NVFP4 global scale"),
    };
    let weight_slice = match &*weight_storage {
        Storage::Cuda(s) => s.as_cuda_slice::<u8>()?,
        _ => hanzo_ml::bail!("Expected CUDA storage for NVFP4 weights"),
    };
    let wg_slice = match &*wg_storage {
        Storage::Cuda(s) => s.as_cuda_slice::<f32>()?,
        _ => hanzo_ml::bail!("Expected CUDA storage for NVFP4 global weight scale"),
    };

    let (a_ptr, _a_guard) = slice_ptr(a_slice, a_packed.layout().start_offset());
    let (as_ptr, _as_guard) = slice_ptr(as_slice, a_scale.layout().start_offset());
    let (ag_ptr, _ag_guard) = slice_ptr(ag_slice, a_global.layout().start_offset());
    let (w_ptr, _w_guard) = slice_ptr(weight_slice, weight.layout().start_offset());
    let (ws_ptr, _ws_guard) = slice_ptr(&weights.scale_swizzled, 0);
    let (wg_ptr, _wg_guard) = slice_ptr(wg_slice, weights.weight_global.layout().start_offset());

    let shape = ShapeMnk {
        m: m as i32,
        n: n as i32,
        k: k as i32,
    };
    let mut workspace_bytes = 0usize;
    check(
        target,
        unsafe { ffi_workspace_size(target, &context, &shape, &mut workspace_bytes) },
        "workspace size",
    )?;
    let workspace = if workspace_bytes > 0 {
        Some(unsafe { dev.alloc::<u8>(workspace_bytes) }?)
    } else {
        None
    };
    let work_binding = workspace.as_ref().map(|w| slice_ptr(w, 0));
    let work_ptr = work_binding
        .as_ref()
        .map_or(std::ptr::null_mut(), |(ptr, _)| *ptr as *mut c_void);

    macro_rules! run_prequant {
        ($ty:ty) => {{
            let output = unsafe { dev.alloc::<$ty>(m * n) }?;
            {
                let (o_ptr, _o_guard) = slice_ptr(&output, 0);
                let launch = Launch {
                    shape,
                    context,
                    a_packed: a_ptr as *const c_void,
                    w_packed: w_ptr as *const c_void,
                    a_scale_swizzled: as_ptr as *const c_void,
                    w_scale_swizzled: ws_ptr as *const c_void,
                    weight_global: wg_ptr as *const f32,
                    activation_global: ag_ptr as *const f32,
                    output: o_ptr as *mut c_void,
                    workspace: work_ptr,
                    workspace_bytes,
                    stream: cu_stream,
                };
                check(
                    target,
                    unsafe { ffi_gemm_prequant(target, &launch) },
                    "gemm_prequant",
                )?;
            }
            Ok(Tensor::from((
                Storage::Cuda(CudaStorage::wrap_cuda_slice(output, dev.clone())),
                Shape::from((m, n)),
            )))
        }};
    }

    match weights.dtype {
        DType::BF16 => run_prequant!(bf16),
        _ => run_prequant!(f16),
    }
}

/// The activation quantizer alone: codes `[M, K/2]` and the block scales read back out of the
/// swizzled layout into `[M, K/16]` order, for comparing against the linear-layout quantizer.
#[cfg(test)]
pub(crate) fn quantize_linear(input: &Tensor, input_scale: f32) -> Result<(Tensor, Vec<u8>)> {
    let Device::Cuda(dev) = input.device().clone() else {
        hanzo_ml::bail!("NVFP4 activation quantization needs a CUDA tensor");
    };
    let (m, k) = input.dims2()?;
    let packed = dev.alloc_zeros::<u8>(m * k / 2)?;
    let scale_bytes = unsafe { nvfp4_quantize_scale_bytes(m as i32, k as i32) };
    let scale = dev.alloc_zeros::<u8>(scale_bytes)?;
    {
        let input = input.contiguous()?;
        let storage = input.storage_and_layout().0;
        let (a_ptr, _a) = slice_ptr(&packed, 0);
        let (s_ptr, _s) = slice_ptr(&scale, 0);
        let stream = dev.cuda_stream().cu_stream() as *mut c_void;
        match input.dtype() {
            DType::BF16 => {
                let Storage::Cuda(s) = &*storage else {
                    hanzo_ml::bail!("expected CUDA storage")
                };
                let (x_ptr, _x) =
                    slice_ptr(s.as_cuda_slice::<bf16>()?, input.layout().start_offset());
                unsafe {
                    nvfp4_quantize_activations_bf16(
                        x_ptr as *const bf16,
                        a_ptr as *mut u8,
                        s_ptr as *mut u8,
                        m as i32,
                        k as i32,
                        input_scale,
                        stream,
                    )
                };
            }
            d => hanzo_ml::bail!("quantize_linear takes bf16, got {d:?}"),
        }
    }
    let swizzled = Tensor::from((
        Storage::Cuda(CudaStorage::wrap_cuda_slice(scale, dev.clone())),
        Shape::from(scale_bytes),
    ))
    .to_vec1::<u8>()?;
    let cols = k / 16;
    let padded_cols = cols.div_ceil(4) * 4;
    let mut linear = Vec::with_capacity(m * cols);
    for row in 0..m {
        for col in 0..cols {
            let off = (((row / 128) * (padded_cols / 4) + col / 4) * 32 + row % 32) * 16
                + (row % 128) / 32 * 4
                + col % 4;
            linear.push(swizzled[off]);
        }
    }
    let codes = Tensor::from((
        Storage::Cuda(CudaStorage::wrap_cuda_slice(packed, dev.clone())),
        Shape::from((m, k / 2)),
    ));
    Ok((codes, linear))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nvfp4::ops::{nvfp4_dequantize, FP4_E2M1_LUT};

    const GLOBAL: f32 = 0.75;
    /// The E2M1 codebook's largest magnitude; a block holding it pins the block scale.
    const E2M1_MAX: f32 = 6.0;

    fn packed_weights(n: usize, k: usize, dev: &Device) -> Result<(Tensor, Tensor, Tensor)> {
        let packed: Vec<u8> = (0..n * k / 2)
            .map(|i| ((i * 37 + 11) % 256) as u8)
            .collect();
        let scales: Vec<f32> = (0..n * (k / 16))
            .map(|i| [0.5f32, 1.0, 2.0, 0.25][i % 4])
            .collect();
        let q_cpu = Tensor::from_vec(packed, (n, k / 2), &Device::Cpu)?;
        let s_cpu = Tensor::from_vec(scales, (n, k / 16), &Device::Cpu)?.to_dtype(DType::F8E4M3)?;
        let s2 = Tensor::new(GLOBAL, &Device::Cpu)?;
        let dense = nvfp4_dequantize(&q_cpu, &s_cpu, Some(&s2), DType::F32)?
            .t()?
            .contiguous()?;
        Ok((q_cpu.to_device(dev)?, s_cpu.to_device(dev)?, dense))
    }

    /// Activations drawn from the E2M1 codebook with a 6.0 leading each block:
    /// the block scale lands on 1.0 exactly, so quantization loses nothing and
    /// any disagreement is the kernel, the scale swizzle or the epilogue.
    fn lossless_activations(m: usize, k: usize) -> Vec<f32> {
        (0..m * k)
            .map(|i| {
                if i % 16 == 0 {
                    E2M1_MAX
                } else {
                    let code = (i * 7 + 3) % 16;
                    FP4_E2M1_LUT[code]
                }
            })
            .collect()
    }

    #[test]
    fn blockscaled_matches_dequantized_on_exact_activations() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let Device::Cuda(cuda) = &dev else {
            unreachable!()
        };
        if !device_supported(cuda) {
            return Ok(());
        }
        for (n, k) in [(64usize, 128usize), (512, 5120), (256, 17408)] {
            let (q, s, dense) = packed_weights(n, k, &dev)?;
            let weights = Weights::new(&s, GLOBAL, 1.0, n, k, DType::BF16)?;
            for m in [1usize, 2, 4, 17, 32, 64, 512] {
                let x_cpu = Tensor::from_vec(lossless_activations(m, k), (m, k), &Device::Cpu)?;
                let want: Vec<f32> = x_cpu.matmul(&dense)?.flatten_all()?.to_vec1()?;
                let x = x_cpu.to_device(&dev)?.to_dtype(DType::BF16)?;
                let got: Vec<f32> = matmul(&x, &q, &weights)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1()?;
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        (g - w).abs() <= 0.01 * w.abs().max(1.0),
                        "n={n} k={k} m={m} i={i}: got {g}, want {w}"
                    );
                }
            }
        }
        Ok(())
    }

    /// With activations it cannot represent exactly, the path trades accuracy for
    /// rate. This pins how much: the checkpoint's own calibration is what makes
    /// the trade sound, and a regression here means the plumbing drifted.
    #[test]
    fn blockscaled_holds_direction_on_general_activations() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let Device::Cuda(cuda) = &dev else {
            unreachable!()
        };
        if !device_supported(cuda) {
            return Ok(());
        }
        let (n, k, m) = (512usize, 5120usize, 128usize);
        let (q, s, dense) = packed_weights(n, k, &dev)?;
        let weights = Weights::new(&s, GLOBAL, 1.0, n, k, DType::BF16)?;

        let mut state = 12345u32;
        let x: Vec<f32> = (0..m * k)
            .map(|_| {
                let mut acc = 0.0f32;
                for _ in 0..4 {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    acc += (state >> 8) as f32 / 8388608.0 - 1.0;
                }
                acc * 0.5
            })
            .collect();
        let x_cpu = Tensor::from_vec(x, (m, k), &Device::Cpu)?;
        let want: Vec<f32> = x_cpu.matmul(&dense)?.flatten_all()?.to_vec1()?;
        let got: Vec<f32> = matmul(&x_cpu.to_device(&dev)?.to_dtype(DType::BF16)?, &q, &weights)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1()?;

        let (mut dot, mut ng, mut nw) = (0.0f64, 0.0f64, 0.0f64);
        for (g, w) in got.iter().zip(&want) {
            dot += (*g as f64) * (*w as f64);
            ng += (*g as f64) * (*g as f64);
            nw += (*w as f64) * (*w as f64);
        }
        let cosine = dot / (ng.sqrt() * nw.sqrt());
        assert!(
            cosine > 0.99,
            "cosine against bf16 activations was {cosine}"
        );
        Ok(())
    }

    #[test]
    fn fused_rmsnorm_quant_and_prequant_matmul_match_unfused_on_blackwell() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let Device::Cuda(cuda) = &dev else {
            unreachable!()
        };
        if !device_supported(cuda) {
            return Ok(());
        }
        let eps = 1e-6f32;
        let input_scale = 0.5f32;
        for (m, n, k) in [(1usize, 64usize, 128usize), (17, 128, 256), (4, 64, 5120)] {
            let x_data: Vec<f32> = (0..m * k)
                .map(|i| ((i * 19 + 5) % 31) as f32 * 0.1 - 1.5)
                .collect();
            let res_data: Vec<f32> = (0..m * k)
                .map(|i| ((i * 11 + 3) % 23) as f32 * 0.05 - 0.5)
                .collect();
            let w_data: Vec<f32> = (0..k).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect();

            let x_cpu = Tensor::from_vec(x_data, (m, k), &Device::Cpu)?.to_dtype(DType::BF16)?;
            let res_cpu =
                Tensor::from_vec(res_data, (m, k), &Device::Cpu)?.to_dtype(DType::BF16)?;
            let nw_cpu = Tensor::from_vec(w_data, k, &Device::Cpu)?.to_dtype(DType::BF16)?;

            let x_gpu = x_cpu.to_device(&dev)?;
            let res_gpu = res_cpu.to_device(&dev)?;
            let nw_gpu = nw_cpu.to_device(&dev)?;

            let pre = rms_norm_quantize_nvfp4(&x_gpu, Some(&res_gpu), &nw_gpu, eps, input_scale)?;
            let (q, s, _dense) = packed_weights(n, k, &dev)?;
            let weights = Weights::new(&s, GLOBAL, input_scale, n, k, DType::BF16)?;

            // Sibling projection reuse via matmul_prequantized must match matmul(normed).
            let got = matmul_prequantized(&pre, &q, &weights)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let x_sum_f32 = (&x_cpu + &res_cpu)?.to_dtype(DType::F32)?;
            let sq_mean = (x_sum_f32.sqr()?.sum_keepdim(1)? / (k as f64))?;
            let normed_cpu = x_sum_f32
                .broadcast_div(&(sq_mean + eps as f64)?.sqrt()?)?
                .broadcast_mul(&nw_cpu.to_dtype(DType::F32)?)?
                .to_dtype(DType::BF16)?;
            let want = matmul(&normed_cpu.to_device(&dev)?, &q, &weights)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g - w).abs() <= 0.02 * w.abs().max(1.0),
                    "m={m} n={n} k={k} i={i}: prequant={g}, separate={w}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn fused_swiglu_quant_and_prequant_matmul_match_unfused_on_blackwell() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let Device::Cuda(cuda) = &dev else {
            unreachable!()
        };
        if !device_supported(cuda) {
            return Ok(());
        }
        let input_scale = 0.5f32;
        for (m, n, k) in [(1usize, 64usize, 128usize), (17, 128, 256), (4, 64, 2048)] {
            let g_data: Vec<f32> = (0..m * k)
                .map(|i| ((i * 19 + 5) % 31) as f32 * 0.1 - 1.5)
                .collect();
            let u_data: Vec<f32> = (0..m * k)
                .map(|i| ((i * 11 + 3) % 23) as f32 * 0.05 - 0.5)
                .collect();
            let g_cpu = Tensor::from_vec(g_data, (m, k), &Device::Cpu)?.to_dtype(DType::BF16)?;
            let u_cpu = Tensor::from_vec(u_data, (m, k), &Device::Cpu)?.to_dtype(DType::BF16)?;

            let g_gpu = g_cpu.to_device(&dev)?;
            let u_gpu = u_cpu.to_device(&dev)?;
            let (q, s, _dense) = packed_weights(n, k, &dev)?;
            let weights = Weights::new(&s, GLOBAL, input_scale, n, k, DType::BF16)?;

            // Contiguous separate gate/up.
            let pre = swiglu_quantize_nvfp4(
                &g_gpu,
                &u_gpu,
                input_scale,
                Some(weights.activation_global()),
            )?;
            let got = matmul_prequantized(&pre, &q, &weights)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            // Merged [M, 2*K] zero-copy strided views.
            let gu_gpu = Tensor::cat(&[&g_gpu, &u_gpu], 1)?;
            let g_view = gu_gpu.narrow(1, 0, k)?;
            let u_view = gu_gpu.narrow(1, k, k)?;
            let pre_strided = swiglu_quantize_nvfp4(&g_view, &u_view, input_scale, None)?;
            let got_strided = matmul_prequantized(&pre_strided, &q, &weights)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(
                got, got_strided,
                "strided merged gate_up mismatch m={m} k={k}"
            );

            let g_f32 = g_cpu.to_dtype(DType::F32)?;
            let u_f32 = u_cpu.to_dtype(DType::F32)?;
            let act_cpu =
                ((g_f32.clone() / (g_f32.neg()?.exp()? + 1.0)?)? * u_f32)?.to_dtype(DType::BF16)?;
            let want = matmul(&act_cpu.to_device(&dev)?, &q, &weights)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g - w).abs() <= 0.02 * w.abs().max(1.0),
                    "m={m} n={n} k={k} i={i}: prequant={g}, separate={w}"
                );
            }
        }
        Ok(())
    }
}
