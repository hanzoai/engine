//! Native Apple Metal Fused Sparse MoE Kernels & CPU Reference Implementations.
//!
//! Closes the native Apple Silicon GPU kernel gap for 256-expert `top_k = 8` sparse MoE
//! architectures (Zen 7, Zen 8, Satori) across both dense (`F32`/`F16`/`BF16`) and MLX
//! affine 4-bit (`group_size = 64`) expert weights.
//!
//! All indexing, SwiGLU activation + clamping, top-k weighted combine, and MLX affine Q4
//! group-64 dequantization contracts are shared identically between the Metal shaders in
//! `kernels/indexed_moe.metal` and the CPU reference implementations in this module so every
//! numerical invariant is verified on CPU without dispatching to the GPU.

use hanzo_ml::{DType, Result};

#[cfg(feature = "metal")]
use hanzo_metal_kernels::metal::{
    Buffer, ComputeCommandEncoder, ComputePipeline, Device as MetalRawDevice, Library,
};
#[cfg(feature = "metal")]
use hanzo_ml::backend::BackendStorage;
#[cfg(feature = "metal")]
use hanzo_ml::{Device, Shape, Storage, Tensor};
#[cfg(feature = "metal")]
use hanzo_quant::{AfqBits, AfqGroupSize, AfqInner};
#[cfg(feature = "metal")]
use objc2_metal::{MTLCompileOptions, MTLLanguageVersion, MTLMathMode, MTLSize};
#[cfg(feature = "metal")]
use std::collections::HashMap;
#[cfg(feature = "metal")]
use std::sync::{OnceLock, RwLock};

/// Number of output rows computed per threadgroup (4 simdgroups x 32 lanes = 128 threads).
pub const METAL_INDEXED_MOE_ROWS_PER_TG: usize = 4;

/// Apple Silicon hardware SIMD-group width.
pub const METAL_INDEXED_MOE_SIMD_WIDTH: usize = 32;

/// Threads per threadgroup for 1D/2D elementwise SwiGLU & weighted combine kernels.
pub const METAL_INDEXED_MOE_COMBINE_TG: usize = 256;

/// Native group size for MLX affine 4-bit quantized expert weights (`Zen7-35B-A3B-mlx-4bit`).
pub const METAL_INDEXED_MOE_Q4_GROUP_SIZE: usize = 64;

/// Number of 4-bit quantized weights packed LSB-first into each `u32` word.
pub const METAL_INDEXED_MOE_Q4_PER_U32: usize = 8;

/// Environment variable that disables the native Metal indexed-MoE dispatch path at runtime.
pub const ENV_DISABLE_METAL_INDEXED_MOE: &str = "HANZO_DISABLE_METAL_INDEXED_MOE";

/// Embedded Metal Shading Language source for native Apple Silicon indexed sparse MoE kernels.
pub const METAL_INDEXED_MOE_SOURCE: &str = include_str!("kernels/indexed_moe.metal");

#[cfg(feature = "metal")]
static INDEXED_MOE_LIBRARY: OnceLock<Library> = OnceLock::new();

#[cfg(feature = "metal")]
static INDEXED_MOE_PIPELINES: OnceLock<RwLock<HashMap<String, ComputePipeline>>> = OnceLock::new();

/// Returns whether native Apple Metal indexed sparse MoE kernels are compiled in and enabled.
///
/// This is a pure compile-time + environment-flag check and performs zero GPU probing.
pub fn metal_indexed_moe_available() -> bool {
    if !cfg!(feature = "metal") {
        return false;
    }
    !matches!(
        std::env::var(ENV_DISABLE_METAL_INDEXED_MOE)
            .ok()
            .as_deref()
            .map(str::trim),
        Some("1" | "true" | "TRUE" | "yes" | "YES")
    )
}

/// Geometry and fusion configuration for native Apple Metal indexed sparse MoE execution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MetalIndexedMoeConfig {
    pub num_experts: usize,
    pub top_k: usize,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    /// Optional SwiGLU clamp limit (`gate <= limit`, `up in [-limit, limit]`).
    pub swiglu_limit: Option<f32>,
    /// Group size for MLX affine 4-bit quantized expert weights (must be 64 for Q4_G64).
    pub q4_group_size: usize,
}

impl MetalIndexedMoeConfig {
    /// Construct a new indexed MoE configuration with default MLX `group_size = 64` and no clamp.
    pub fn new(
        num_experts: usize,
        top_k: usize,
        hidden_dim: usize,
        intermediate_dim: usize,
    ) -> Self {
        Self {
            num_experts,
            top_k,
            hidden_dim,
            intermediate_dim,
            swiglu_limit: None,
            q4_group_size: METAL_INDEXED_MOE_Q4_GROUP_SIZE,
        }
    }

    /// Canonical Zen 7 / Zen 8 / Satori 256-expert `top_k = 8` sparse MoE geometry.
    pub fn zen7_default() -> Self {
        Self::new(256, 8, 2048, 512)
    }

    /// Configure an optional SwiGLU clamp limit (DeepSeek-V4 / Zen 7).
    #[must_use]
    pub fn with_swiglu_limit(mut self, swiglu_limit: Option<f32>) -> Self {
        self.swiglu_limit = swiglu_limit;
        self
    }

    /// Configure the affine 4-bit quantization group size.
    #[must_use]
    pub fn with_q4_group_size(mut self, q4_group_size: usize) -> Self {
        self.q4_group_size = q4_group_size;
        self
    }

    /// Validate dense/general indexed MoE geometry and parameter bounds.
    pub fn validate(&self) -> Result<()> {
        if self.num_experts == 0 {
            hanzo_ml::bail!("MetalIndexedMoeConfig: num_experts must be > 0");
        }
        if self.top_k == 0 {
            hanzo_ml::bail!("MetalIndexedMoeConfig: top_k must be > 0");
        }
        if self.top_k > self.num_experts {
            hanzo_ml::bail!(
                "MetalIndexedMoeConfig: top_k ({}) exceeds num_experts ({})",
                self.top_k,
                self.num_experts
            );
        }
        if self.hidden_dim == 0 || self.intermediate_dim == 0 {
            hanzo_ml::bail!(
                "MetalIndexedMoeConfig: hidden_dim ({}) and intermediate_dim ({}) must be > 0",
                self.hidden_dim,
                self.intermediate_dim
            );
        }
        for (name, val) in [
            ("num_experts", self.num_experts),
            ("top_k", self.top_k),
            ("hidden_dim", self.hidden_dim),
            ("intermediate_dim", self.intermediate_dim),
        ] {
            if u32::try_from(val).is_err() {
                hanzo_ml::bail!("MetalIndexedMoeConfig: {name} ({val}) overflows u32");
            }
        }
        if let Some(limit) = self.swiglu_limit {
            if !limit.is_finite() || limit <= 0.0 {
                hanzo_ml::bail!(
                    "MetalIndexedMoeConfig: swiglu_limit ({limit}) must be finite and > 0"
                );
            }
        }
        Ok(())
    }

    /// Validate MLX affine 4-bit (`group_size = 64`) indexed MoE geometry constraints.
    pub fn validate_q4(&self) -> Result<()> {
        self.validate()?;
        if self.q4_group_size != METAL_INDEXED_MOE_Q4_GROUP_SIZE {
            hanzo_ml::bail!(
                "MetalIndexedMoeConfig: Q4 kernel requires q4_group_size == {}, got {}",
                METAL_INDEXED_MOE_Q4_GROUP_SIZE,
                self.q4_group_size
            );
        }
        if !self.hidden_dim.is_multiple_of(self.q4_group_size) {
            hanzo_ml::bail!(
                "MetalIndexedMoeConfig: hidden_dim ({}) must be a multiple of q4_group_size ({})",
                self.hidden_dim,
                self.q4_group_size
            );
        }
        if !self.intermediate_dim.is_multiple_of(self.q4_group_size) {
            hanzo_ml::bail!(
                "MetalIndexedMoeConfig: intermediate_dim ({}) must be a multiple of q4_group_size ({})",
                self.intermediate_dim,
                self.q4_group_size
            );
        }
        Ok(())
    }
}

/// Threadgroup grid geometry returned by [`MetalIndexedMoeDispatch`] planners.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetalDispatchGrid {
    pub grid: (usize, usize, usize),
    pub threadgroup: (usize, usize, usize),
}

#[cfg(feature = "metal")]
#[repr(C)]
struct IndexedMoeGemvParams {
    num_tokens: u32,
    num_experts: u32,
    top_k: u32,
    out_dim: u32,
    in_dim: u32,
    input_per_route: u32,
}

#[cfg(feature = "metal")]
#[repr(C)]
struct IndexedMoeSwigluParams {
    num_tokens: u32,
    top_k: u32,
    dim: u32,
    apply_swiglu: u32,
    has_limit: u32,
    swiglu_limit: f32,
}

#[cfg(feature = "metal")]
#[repr(C)]
struct IndexedMoeQ4Group64Params {
    num_tokens: u32,
    num_experts: u32,
    top_k: u32,
    out_dim: u32,
    in_dim: u32,
    num_groups: u32,
    packed_words: u32,
    input_per_route: u32,
}

#[cfg(feature = "metal")]
fn to_u32(val: usize, label: &str) -> Result<u32> {
    u32::try_from(val)
        .map_err(|_| hanzo_ml::Error::Msg(format!("Metal indexed MoE: {label} ({val}) > u32::MAX")))
}

#[cfg(feature = "metal")]
fn load_indexed_moe_library(device: &MetalRawDevice) -> Result<Library> {
    if let Some(lib) = INDEXED_MOE_LIBRARY.get() {
        return Ok(lib.clone());
    }
    if let Some(lib) = super::library::try_load_precompiled_library(device)? {
        return Ok(INDEXED_MOE_LIBRARY.get_or_init(|| lib).clone());
    }
    let compile_options = {
        let opts = MTLCompileOptions::new();
        opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
        opts.setMathMode(MTLMathMode::Fast);
        opts
    };
    let lib = device
        .new_library_with_source(METAL_INDEXED_MOE_SOURCE, Some(&compile_options))
        .map_err(|e| {
            hanzo_ml::Error::Msg(format!("Failed to compile indexed MoE Metal kernels: {e}"))
        })?;
    Ok(INDEXED_MOE_LIBRARY.get_or_init(|| lib).clone())
}

#[cfg(feature = "metal")]
fn load_pipeline(device: &MetalRawDevice, name: &str) -> Result<ComputePipeline> {
    let lock = INDEXED_MOE_PIPELINES.get_or_init(|| RwLock::new(HashMap::new()));
    {
        let map = lock.read().map_err(|e| {
            hanzo_ml::Error::Msg(format!("Indexed MoE Metal pipeline read lock: {e}"))
        })?;
        if let Some(p) = map.get(name) {
            return Ok(p.clone());
        }
    }
    let lib = load_indexed_moe_library(device)?;
    let func = lib.get_function(name, None).map_err(|e| {
        hanzo_ml::Error::Msg(format!(
            "Failed to load indexed MoE Metal function '{name}': {e}"
        ))
    })?;
    let pipeline = device
        .new_compute_pipeline_state_with_function(&func)
        .map_err(|e| {
            hanzo_ml::Error::Msg(format!(
                "Failed to create indexed MoE Metal pipeline '{name}': {e}"
            ))
        })?;
    let mut map = lock
        .write()
        .map_err(|e| hanzo_ml::Error::Msg(format!("Indexed MoE Metal pipeline write lock: {e}")))?;
    map.insert(name.to_string(), pipeline.clone());
    Ok(pipeline)
}

#[cfg(feature = "metal")]
fn metal_buffer_and_offset(tensor: &Tensor) -> Result<(Buffer, usize)> {
    let (storage, layout) = tensor.storage_and_layout();
    match &*storage {
        Storage::Metal(m) => {
            let offset = layout.start_offset() * m.dtype().size_in_bytes();
            Ok((m.buffer().clone(), offset))
        }
        _ => hanzo_ml::bail!("Expected Metal tensor"),
    }
}

#[cfg(feature = "metal")]
fn alloc_metal_uninit<S: Into<Shape>>(
    dev: &hanzo_ml::MetalDevice,
    shape: S,
    dtype: DType,
    label: &'static str,
) -> Result<Tensor> {
    let shape: Shape = shape.into();
    let elems = shape.elem_count();
    let buf = dev.new_buffer(elems, dtype, label)?;
    let storage = hanzo_ml::MetalStorage::new(buf, dev.clone(), elems, dtype);
    Ok(Tensor::from_storage(
        Storage::Metal(storage),
        shape,
        hanzo_ml::op::BackpropOp::none(),
        false,
    ))
}

/// Dispatcher & planner for native Apple Metal indexed sparse MoE kernels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MetalIndexedMoeDispatch {
    config: MetalIndexedMoeConfig,
}

impl MetalIndexedMoeDispatch {
    /// Validate configuration and build a dispatcher.
    pub fn new(config: MetalIndexedMoeConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Access the validated MoE geometry configuration.
    pub fn config(&self) -> &MetalIndexedMoeConfig {
        &self.config
    }

    /// Resolve the dense indexed MoE GEMV kernel symbol for `dtype`.
    pub fn gemv_kernel_name(dtype: DType) -> Option<&'static str> {
        match dtype {
            DType::F32 => Some("indexed_moe_gemv_f32"),
            DType::F16 => Some("indexed_moe_gemv_f16"),
            DType::BF16 => Some("indexed_moe_gemv_bf16"),
            _ => None,
        }
    }

    /// Resolve the fused SwiGLU activation kernel symbol for `dtype`.
    pub fn swiglu_act_kernel_name(dtype: DType) -> Option<&'static str> {
        match dtype {
            DType::F32 => Some("indexed_moe_swiglu_act_f32"),
            DType::F16 => Some("indexed_moe_swiglu_act_f16"),
            DType::BF16 => Some("indexed_moe_swiglu_act_bf16"),
            _ => None,
        }
    }

    /// Resolve the fused SwiGLU + top-k weighted scatter-add combine kernel symbol for `dtype`.
    pub fn swiglu_combine_kernel_name(dtype: DType) -> Option<&'static str> {
        match dtype {
            DType::F32 => Some("indexed_moe_swiglu_combine"),
            DType::F16 => Some("indexed_moe_swiglu_combine_f16"),
            DType::BF16 => Some("indexed_moe_swiglu_combine_bf16"),
            _ => None,
        }
    }

    /// Resolve the MLX affine Q4 `group_size = 64` indexed MoE kernel symbol for `dtype`.
    pub fn q4_group64_kernel_name(dtype: DType) -> Option<&'static str> {
        match dtype {
            DType::F32 => Some("indexed_moe_q4_group64"),
            DType::F16 => Some("indexed_moe_q4_group64_f16"),
            DType::BF16 => Some("indexed_moe_q4_group64_bf16"),
            _ => None,
        }
    }

    /// Compute threadgroup grid dimensions for indexed MoE GEMV (`f32`/`f16`/`bf16` or `q4_g64`).
    pub fn gemv_dispatch_grid(
        num_tokens: usize,
        top_k: usize,
        out_dim: usize,
    ) -> Result<MetalDispatchGrid> {
        if num_tokens == 0 || top_k == 0 || out_dim == 0 {
            hanzo_ml::bail!(
                "MetalIndexedMoeDispatch: non-zero dims required (tokens={num_tokens}, top_k={top_k}, out_dim={out_dim})"
            );
        }
        Ok(MetalDispatchGrid {
            grid: (
                out_dim.div_ceil(METAL_INDEXED_MOE_ROWS_PER_TG),
                top_k,
                num_tokens,
            ),
            threadgroup: (
                METAL_INDEXED_MOE_SIMD_WIDTH,
                METAL_INDEXED_MOE_ROWS_PER_TG,
                1,
            ),
        })
    }

    /// Compute threadgroup grid dimensions for Q4 group-64 indexed MoE GEMV.
    pub fn q4_group64_dispatch_grid(
        num_tokens: usize,
        top_k: usize,
        out_dim: usize,
    ) -> Result<MetalDispatchGrid> {
        Self::gemv_dispatch_grid(num_tokens, top_k, out_dim)
    }

    /// Compute threadgroup grid dimensions for fused SwiGLU elementwise activation.
    pub fn swiglu_act_dispatch_grid(
        num_tokens: usize,
        top_k: usize,
        dim: usize,
    ) -> Result<MetalDispatchGrid> {
        let total = num_tokens
            .checked_mul(top_k)
            .and_then(|v| v.checked_mul(dim))
            .ok_or_else(|| hanzo_ml::Error::Msg("SwiGLU element count overflow".to_string()))?;
        if total == 0 {
            hanzo_ml::bail!(
                "MetalIndexedMoeDispatch: non-zero SwiGLU dims required (tokens={num_tokens}, top_k={top_k}, dim={dim})"
            );
        }
        Ok(MetalDispatchGrid {
            grid: (total.div_ceil(METAL_INDEXED_MOE_COMBINE_TG), 1, 1),
            threadgroup: (METAL_INDEXED_MOE_COMBINE_TG, 1, 1),
        })
    }

    /// Compute threadgroup grid dimensions for fused SwiGLU + top-k weighted combine.
    pub fn swiglu_combine_dispatch_grid(
        num_tokens: usize,
        dim: usize,
    ) -> Result<MetalDispatchGrid> {
        if num_tokens == 0 || dim == 0 {
            hanzo_ml::bail!(
                "MetalIndexedMoeDispatch: non-zero combine dims required (tokens={num_tokens}, dim={dim})"
            );
        }
        Ok(MetalDispatchGrid {
            grid: (dim.div_ceil(METAL_INDEXED_MOE_COMBINE_TG), num_tokens, 1),
            threadgroup: (METAL_INDEXED_MOE_COMBINE_TG, 1, 1),
        })
    }

    #[cfg(feature = "metal")]
    fn dispatch_gemv(
        &self,
        dev: &hanzo_ml::MetalDevice,
        x: &Tensor,
        weights: &Tensor,
        topk_ids: &Tensor,
        num_tokens: usize,
        out_dim: usize,
        in_dim: usize,
        input_per_route: bool,
    ) -> Result<Tensor> {
        let dtype = x.dtype();
        let Some(kernel_name) = Self::gemv_kernel_name(dtype) else {
            hanzo_ml::bail!("Unsupported Metal indexed MoE GEMV dtype: {dtype:?}");
        };
        let pipeline = load_pipeline(dev.device(), kernel_name)?;
        let out = alloc_metal_uninit(
            dev,
            (num_tokens, self.config.top_k, out_dim),
            dtype,
            "indexed_moe_gemv_out",
        )?;

        let (x_buf, x_off) = metal_buffer_and_offset(x)?;
        let (w_buf, w_off) = metal_buffer_and_offset(weights)?;
        let (ids_buf, ids_off) = metal_buffer_and_offset(topk_ids)?;
        let (out_buf, out_off) = metal_buffer_and_offset(&out)?;

        let params = IndexedMoeGemvParams {
            num_tokens: to_u32(num_tokens, "num_tokens")?,
            num_experts: to_u32(self.config.num_experts, "num_experts")?,
            top_k: to_u32(self.config.top_k, "top_k")?,
            out_dim: to_u32(out_dim, "out_dim")?,
            in_dim: to_u32(in_dim, "in_dim")?,
            input_per_route: u32::from(input_per_route),
        };
        let plan = Self::gemv_dispatch_grid(num_tokens, self.config.top_k, out_dim)?;

        let encoder = dev.command_encoder()?;
        let encoder: &ComputeCommandEncoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(&x_buf), x_off);
        encoder.set_input_buffer(1, Some(&w_buf), w_off);
        encoder.set_input_buffer(2, Some(&ids_buf), ids_off);
        encoder.set_output_buffer(3, Some(&out_buf), out_off);
        encoder.set_bytes(4, &params);
        encoder.dispatch_thread_groups(
            MTLSize {
                width: plan.grid.0,
                height: plan.grid.1,
                depth: plan.grid.2,
            },
            MTLSize {
                width: plan.threadgroup.0,
                height: plan.threadgroup.1,
                depth: plan.threadgroup.2,
            },
        );
        Ok(out)
    }

    #[cfg(feature = "metal")]
    fn dispatch_q4_group64(
        &self,
        dev: &hanzo_ml::MetalDevice,
        x: &Tensor,
        inner: &AfqInner<'_>,
        topk_ids: &Tensor,
        num_tokens: usize,
        out_dim: usize,
        in_dim: usize,
        input_per_route: bool,
    ) -> Result<Tensor> {
        let dtype = x.dtype();
        let Some(kernel_name) = Self::q4_group64_kernel_name(dtype) else {
            hanzo_ml::bail!("Unsupported Metal indexed MoE Q4_G64 dtype: {dtype:?}");
        };
        let pipeline = load_pipeline(dev.device(), kernel_name)?;
        let out = alloc_metal_uninit(
            dev,
            (num_tokens, self.config.top_k, out_dim),
            dtype,
            "indexed_moe_q4_g64_out",
        )?;

        let w_q = inner.w_q.contiguous()?;
        let scales = inner.scales.contiguous()?;
        let biases = inner.biases.contiguous()?;

        let (x_buf, x_off) = metal_buffer_and_offset(x)?;
        let (wq_buf, wq_off) = metal_buffer_and_offset(&w_q)?;
        let (sc_buf, sc_off) = metal_buffer_and_offset(&scales)?;
        let (bi_buf, bi_off) = metal_buffer_and_offset(&biases)?;
        let (ids_buf, ids_off) = metal_buffer_and_offset(topk_ids)?;
        let (out_buf, out_off) = metal_buffer_and_offset(&out)?;

        let num_groups = in_dim / METAL_INDEXED_MOE_Q4_GROUP_SIZE;
        let packed_words = in_dim / METAL_INDEXED_MOE_Q4_PER_U32;
        let params = IndexedMoeQ4Group64Params {
            num_tokens: to_u32(num_tokens, "num_tokens")?,
            num_experts: to_u32(self.config.num_experts, "num_experts")?,
            top_k: to_u32(self.config.top_k, "top_k")?,
            out_dim: to_u32(out_dim, "out_dim")?,
            in_dim: to_u32(in_dim, "in_dim")?,
            num_groups: to_u32(num_groups, "num_groups")?,
            packed_words: to_u32(packed_words, "packed_words")?,
            input_per_route: u32::from(input_per_route),
        };
        let plan = Self::q4_group64_dispatch_grid(num_tokens, self.config.top_k, out_dim)?;

        let encoder = dev.command_encoder()?;
        let encoder: &ComputeCommandEncoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(&x_buf), x_off);
        encoder.set_input_buffer(1, Some(&wq_buf), wq_off);
        encoder.set_input_buffer(2, Some(&sc_buf), sc_off);
        encoder.set_input_buffer(3, Some(&bi_buf), bi_off);
        encoder.set_input_buffer(4, Some(&ids_buf), ids_off);
        encoder.set_output_buffer(5, Some(&out_buf), out_off);
        encoder.set_bytes(6, &params);
        encoder.dispatch_thread_groups(
            MTLSize {
                width: plan.grid.0,
                height: plan.grid.1,
                depth: plan.grid.2,
            },
            MTLSize {
                width: plan.threadgroup.0,
                height: plan.threadgroup.1,
                depth: plan.threadgroup.2,
            },
        );
        Ok(out)
    }

    #[cfg(feature = "metal")]
    fn dispatch_swiglu_act(
        &self,
        dev: &hanzo_ml::MetalDevice,
        gate: &Tensor,
        up: &Tensor,
        num_tokens: usize,
        dim: usize,
    ) -> Result<Tensor> {
        let dtype = gate.dtype();
        let Some(kernel_name) = Self::swiglu_act_kernel_name(dtype) else {
            hanzo_ml::bail!("Unsupported Metal indexed MoE SwiGLU dtype: {dtype:?}");
        };
        let pipeline = load_pipeline(dev.device(), kernel_name)?;
        let out = alloc_metal_uninit(
            dev,
            (num_tokens, self.config.top_k, dim),
            dtype,
            "indexed_moe_swiglu_act_out",
        )?;

        let (g_buf, g_off) = metal_buffer_and_offset(gate)?;
        let (u_buf, u_off) = metal_buffer_and_offset(up)?;
        let (out_buf, out_off) = metal_buffer_and_offset(&out)?;

        let (has_limit, swiglu_limit) = match self.config.swiglu_limit {
            Some(l) => (1u32, l),
            None => (0u32, 0.0f32),
        };
        let params = IndexedMoeSwigluParams {
            num_tokens: to_u32(num_tokens, "num_tokens")?,
            top_k: to_u32(self.config.top_k, "top_k")?,
            dim: to_u32(dim, "dim")?,
            apply_swiglu: 1,
            has_limit,
            swiglu_limit,
        };
        let plan = Self::swiglu_act_dispatch_grid(num_tokens, self.config.top_k, dim)?;

        let encoder = dev.command_encoder()?;
        let encoder: &ComputeCommandEncoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(&g_buf), g_off);
        encoder.set_input_buffer(1, Some(&u_buf), u_off);
        encoder.set_output_buffer(2, Some(&out_buf), out_off);
        encoder.set_bytes(3, &params);
        encoder.dispatch_thread_groups(
            MTLSize {
                width: plan.grid.0,
                height: plan.grid.1,
                depth: plan.grid.2,
            },
            MTLSize {
                width: plan.threadgroup.0,
                height: plan.threadgroup.1,
                depth: plan.threadgroup.2,
            },
        );
        Ok(out)
    }

    /// Dispatch fused SwiGLU (when `apply_swiglu = true`) + top-k weighted scatter-add combine.
    ///
    /// - `gate`: `[num_tokens, top_k, dim]`
    /// - `up`: `[num_tokens, top_k, dim]` (may alias `gate` when `apply_swiglu = false`)
    /// - `topk_weights`: `[num_tokens, top_k]` (cast to `F32` on Metal if needed)
    /// - Returns `[num_tokens, dim]` in `gate.dtype()`.
    #[cfg(feature = "metal")]
    pub fn dispatch_swiglu_combine(
        &self,
        gate: &Tensor,
        up: &Tensor,
        topk_weights: &Tensor,
        apply_swiglu: bool,
    ) -> Result<Option<Tensor>> {
        let Device::Metal(dev) = gate.device() else {
            return Ok(None);
        };
        let dtype = gate.dtype();
        let Some(kernel_name) = Self::swiglu_combine_kernel_name(dtype) else {
            return Ok(None);
        };
        if up.dtype() != dtype {
            return Ok(None);
        }
        let (num_tokens, top_k, dim) = gate.dims3()?;
        if top_k != self.config.top_k || up.dims() != [num_tokens, top_k, dim] {
            return Ok(None);
        }
        if num_tokens == 0 {
            return Ok(Some(Tensor::zeros((0, dim), dtype, gate.device())?));
        }

        let gate = gate.contiguous()?;
        let up = up.contiguous()?;
        let tw_f32 = topk_weights
            .reshape((num_tokens, top_k))?
            .to_dtype(DType::F32)?
            .contiguous()?;

        let pipeline = load_pipeline(dev.device(), kernel_name)?;
        let out = alloc_metal_uninit(dev, (num_tokens, dim), dtype, "indexed_moe_combine_out")?;

        let (g_buf, g_off) = metal_buffer_and_offset(&gate)?;
        let (u_buf, u_off) = metal_buffer_and_offset(&up)?;
        let (tw_buf, tw_off) = metal_buffer_and_offset(&tw_f32)?;
        let (out_buf, out_off) = metal_buffer_and_offset(&out)?;

        let (has_limit, swiglu_limit) = match self.config.swiglu_limit {
            Some(l) => (1u32, l),
            None => (0u32, 0.0f32),
        };
        let params = IndexedMoeSwigluParams {
            num_tokens: to_u32(num_tokens, "num_tokens")?,
            top_k: to_u32(top_k, "top_k")?,
            dim: to_u32(dim, "dim")?,
            apply_swiglu: u32::from(apply_swiglu),
            has_limit,
            swiglu_limit,
        };
        let plan = Self::swiglu_combine_dispatch_grid(num_tokens, dim)?;

        let encoder = dev.command_encoder()?;
        let encoder: &ComputeCommandEncoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(&g_buf), g_off);
        encoder.set_input_buffer(1, Some(&u_buf), u_off);
        encoder.set_input_buffer(2, Some(&tw_buf), tw_off);
        encoder.set_output_buffer(3, Some(&out_buf), out_off);
        encoder.set_bytes(4, &params);
        encoder.dispatch_thread_groups(
            MTLSize {
                width: plan.grid.0,
                height: plan.grid.1,
                depth: plan.grid.2,
            },
            MTLSize {
                width: plan.threadgroup.0,
                height: plan.threadgroup.1,
                depth: plan.threadgroup.2,
            },
        );
        Ok(Some(out))
    }

    /// Execute dense (`F32`/`F16`/`BF16`) native Apple Metal indexed sparse MoE forward:
    /// `gate -> up -> SwiGLU -> down -> top-k weighted combine`.
    ///
    /// Returns `Ok(None)` if device, dtype, or tensor shapes are ineligible so the caller
    /// can fall back cleanly.
    #[cfg(feature = "metal")]
    pub fn try_forward_unquantized(
        &self,
        xs_flat: &Tensor,
        gate_w: &Tensor,
        up_w: &Tensor,
        down_w: &Tensor,
        topk_ids: &Tensor,
        topk_weights: &Tensor,
    ) -> Result<Option<Tensor>> {
        let Device::Metal(dev) = xs_flat.device() else {
            return Ok(None);
        };
        let dtype = xs_flat.dtype();
        if Self::gemv_kernel_name(dtype).is_none()
            || gate_w.dtype() != dtype
            || up_w.dtype() != dtype
            || down_w.dtype() != dtype
            || topk_ids.dtype() != DType::U32
        {
            return Ok(None);
        }

        let (num_tokens, hidden_dim) = xs_flat.dims2()?;
        let (ge, gi, gh) = gate_w.dims3()?;
        let (ue, ui, uh) = up_w.dims3()?;
        let (de, dh, di) = down_w.dims3()?;
        if hidden_dim != self.config.hidden_dim
            || ge != self.config.num_experts
            || ue != self.config.num_experts
            || de != self.config.num_experts
            || gi != self.config.intermediate_dim
            || ui != self.config.intermediate_dim
            || di != self.config.intermediate_dim
            || gh != hidden_dim
            || uh != hidden_dim
            || dh != hidden_dim
        {
            return Ok(None);
        }
        if num_tokens == 0 {
            return Ok(Some(xs_flat.zeros_like()?));
        }

        let xs_flat = xs_flat.contiguous()?;
        let gate_w = gate_w.contiguous()?;
        let up_w = up_w.contiguous()?;
        let down_w = down_w.contiguous()?;
        let topk_ids = topk_ids
            .reshape((num_tokens, self.config.top_k))?
            .contiguous()?;

        let gate = self.dispatch_gemv(
            dev,
            &xs_flat,
            &gate_w,
            &topk_ids,
            num_tokens,
            self.config.intermediate_dim,
            hidden_dim,
            false,
        )?;
        let up = self.dispatch_gemv(
            dev,
            &xs_flat,
            &up_w,
            &topk_ids,
            num_tokens,
            self.config.intermediate_dim,
            hidden_dim,
            false,
        )?;
        let hidden =
            self.dispatch_swiglu_act(dev, &gate, &up, num_tokens, self.config.intermediate_dim)?;
        let down = self.dispatch_gemv(
            dev,
            &hidden,
            &down_w,
            &topk_ids,
            num_tokens,
            hidden_dim,
            self.config.intermediate_dim,
            true,
        )?;
        self.dispatch_swiglu_combine(&down, &down, topk_weights, false)
    }

    /// Execute MLX affine 4-bit (`group_size = 64`) native Apple Metal indexed sparse MoE forward:
    /// `q4_g64 gate -> q4_g64 up -> SwiGLU -> q4_g64 down -> top-k weighted combine`.
    ///
    /// Returns `Ok(None)` if any projection is not bias-free AFQ 4-bit `group_size = 64` on Metal
    /// or if shapes/dtypes are ineligible.
    #[cfg(feature = "metal")]
    pub fn try_forward_q4_group64(
        &self,
        xs_flat: &Tensor,
        gate: &AfqInner<'_>,
        up: &AfqInner<'_>,
        down: &AfqInner<'_>,
        topk_ids: &Tensor,
        topk_weights: &Tensor,
    ) -> Result<Option<Tensor>> {
        let Device::Metal(dev) = xs_flat.device() else {
            return Ok(None);
        };
        if self.config.validate_q4().is_err() {
            return Ok(None);
        }
        if gate.bits != AfqBits::Four
            || up.bits != AfqBits::Four
            || down.bits != AfqBits::Four
            || gate.group_size != AfqGroupSize::Med
            || up.group_size != AfqGroupSize::Med
            || down.group_size != AfqGroupSize::Med
            || gate.bias.is_some()
            || up.bias.is_some()
            || down.bias.is_some()
            || topk_ids.dtype() != DType::U32
        {
            return Ok(None);
        }

        let mm_dtype = gate.scales.dtype();
        if Self::q4_group64_kernel_name(mm_dtype).is_none()
            || gate.biases.dtype() != mm_dtype
            || up.scales.dtype() != mm_dtype
            || up.biases.dtype() != mm_dtype
            || down.scales.dtype() != mm_dtype
            || down.biases.dtype() != mm_dtype
            || gate.w_q.dtype() != DType::U32
            || up.w_q.dtype() != DType::U32
            || down.w_q.dtype() != DType::U32
        {
            return Ok(None);
        }

        let (num_tokens, hidden_dim) = xs_flat.dims2()?;
        let e = self.config.num_experts;
        let inter = self.config.intermediate_dim;
        let h_packed = hidden_dim / METAL_INDEXED_MOE_Q4_PER_U32;
        let h_groups = hidden_dim / METAL_INDEXED_MOE_Q4_GROUP_SIZE;
        let i_packed = inter / METAL_INDEXED_MOE_Q4_PER_U32;
        let i_groups = inter / METAL_INDEXED_MOE_Q4_GROUP_SIZE;

        if hidden_dim != self.config.hidden_dim
            || gate.w_q.dims() != [e, inter, h_packed]
            || gate.scales.dims() != [e, inter, h_groups]
            || gate.biases.dims() != [e, inter, h_groups]
            || up.w_q.dims() != [e, inter, h_packed]
            || up.scales.dims() != [e, inter, h_groups]
            || up.biases.dims() != [e, inter, h_groups]
            || down.w_q.dims() != [e, hidden_dim, i_packed]
            || down.scales.dims() != [e, hidden_dim, i_groups]
            || down.biases.dims() != [e, hidden_dim, i_groups]
        {
            return Ok(None);
        }
        if num_tokens == 0 {
            return Ok(Some(xs_flat.zeros_like()?));
        }

        let orig_dtype = xs_flat.dtype();
        let x_mm = if orig_dtype == mm_dtype {
            xs_flat.contiguous()?
        } else {
            xs_flat.to_dtype(mm_dtype)?.contiguous()?
        };
        let topk_ids = topk_ids
            .reshape((num_tokens, self.config.top_k))?
            .contiguous()?;

        let gate_out = self.dispatch_q4_group64(
            dev, &x_mm, gate, &topk_ids, num_tokens, inter, hidden_dim, false,
        )?;
        let up_out = self.dispatch_q4_group64(
            dev, &x_mm, up, &topk_ids, num_tokens, inter, hidden_dim, false,
        )?;
        let hidden = self.dispatch_swiglu_act(dev, &gate_out, &up_out, num_tokens, inter)?;
        let down_out = self.dispatch_q4_group64(
            dev, &hidden, down, &topk_ids, num_tokens, hidden_dim, inter, true,
        )?;
        let combined =
            match self.dispatch_swiglu_combine(&down_out, &down_out, topk_weights, false)? {
                Some(t) => t,
                None => return Ok(None),
            };
        if combined.dtype() == orig_dtype {
            Ok(Some(combined))
        } else {
            Ok(Some(combined.to_dtype(orig_dtype)?))
        }
    }
}

#[path = "moe_ref.rs"]
mod moe_ref;
pub use moe_ref::*;

#[cfg(test)]
#[path = "moe_tests.rs"]
mod tests;
