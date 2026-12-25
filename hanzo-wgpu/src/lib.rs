//! Portable WGSL compute shaders, native `wgpu` runtime, CPU reference kernels,
//! and typed `community-zen8` worker protocol for Hanzo Engine.
//!
//! All 5 WGSL shaders (`matmul_f32`, `q4_gemv`, `rmsnorm`, `sdpa`, `lora_backward`)
//! use baseline WebGPU WGSL with zero non-core extensions so the exact same kernel
//! sources execute across:
//! - Native Rust `wgpu` (Metal, Vulkan, DX12)
//! - Browser WebGPU (`navigator.gpu` via `web/hanzo-webgpu-worker.ts`) on Safari/iOS WebKit,
//!   Chrome, Edge, and Firefox.

pub mod error;
pub mod reference;
pub mod runtime;
pub mod shaders;
pub mod worker;

pub use error::WgpuError;
pub use reference::{
    lora_backward, lora_forward, matmul_f32, q4_dequantize, q4_gemv, q4_pack, rmsnorm, sdpa_causal,
    LoraGradients, Q4Matrix, Q4_DEFAULT_GROUP_SIZE,
};
#[cfg(feature = "native-wgpu")]
pub use runtime::WgpuContext;
pub use runtime::{ComputeRuntime, WgpuBackendInfo, WgpuBackendKind};
pub use shaders::{
    all_shader_digests, shader_by_name, shader_digest_sha256, validate_all_shaders,
    validate_wgsl_shader, LoraBackwardParams, MatmulParams, Q4GemvParams, RmsNormParams,
    SdpaParams, ShaderSpec, ShaderValidationReport, ALL_SHADERS, LORA_BACKWARD_WGSL,
    MATMUL_F32_WGSL, Q4_GEMV_WGSL, RMSNORM_WGSL, SDPA_WGSL,
};
pub use worker::{
    validate_task_policy, CommunityTaskExecutor, CommunityTaskRequest, ComputeTier, TaskKind,
    TaskOutput, TaskPayload, TaskReceipt, PROTOCOL_VERSION,
};
