use bytemuck::{Pod, Zeroable};
use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::ShaderStage;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::mem::size_of;

use crate::error::WgpuError;

/// Tiled 16x16 shared-memory matrix multiplication `C[M,N] = A[M,K] @ B[K,N]`.
pub const MATMUL_F32_WGSL: &str = include_str!("../shaders/matmul_f32.wgsl");

/// 4-bit block-quantized (`group_size=32`, packed `u32` 8x4-bit nibbles) GEMV for edge LLM decode.
pub const Q4_GEMV_WGSL: &str = include_str!("../shaders/q4_gemv.wgsl");

/// Parallel workgroup-reduction fused RMSNorm.
pub const RMSNORM_WGSL: &str = include_str!("../shaders/rmsnorm.wgsl");

/// Causal scaled dot-product attention with numerically stable online max subtraction.
pub const SDPA_WGSL: &str = include_str!("../shaders/sdpa.wgsl");

/// Edge LoRA backward gradient kernels (`lora_compute_h`, `lora_grad_b`, `lora_grad_a`).
pub const LORA_BACKWARD_WGSL: &str = include_str!("../shaders/lora_backward.wgsl");

/// WebGPU baseline limit for storage buffers per shader stage (Safari/WebKit, Chrome, Firefox, Edge).
pub const WEBGPU_BASELINE_MAX_STORAGE_BUFFERS: u32 = 8;

/// Uniform parameters for `matmul_f32.wgsl` (16-byte aligned for WGSL `var<uniform>`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct MatmulParams {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub _pad: u32,
}

impl MatmulParams {
    pub const fn new(m: u32, n: u32, k: u32) -> Self {
        Self { m, n, k, _pad: 0 }
    }
}

/// Uniform parameters for `q4_gemv.wgsl` (16-byte aligned for WGSL `var<uniform>`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct Q4GemvParams {
    pub m: u32,
    pub k: u32,
    pub group_size: u32,
    pub num_groups: u32,
}

impl Q4GemvParams {
    pub const fn new(m: u32, k: u32, group_size: u32, num_groups: u32) -> Self {
        Self {
            m,
            k,
            group_size,
            num_groups,
        }
    }
}

/// Uniform parameters for `rmsnorm.wgsl` (16-byte aligned for WGSL `var<uniform>`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct RmsNormParams {
    pub rows: u32,
    pub cols: u32,
    pub eps: f32,
    pub _pad: u32,
}

impl RmsNormParams {
    pub const fn new(rows: u32, cols: u32, eps: f32) -> Self {
        Self {
            rows,
            cols,
            eps,
            _pad: 0,
        }
    }
}

/// Uniform parameters for `sdpa.wgsl` (32 bytes, 16-byte aligned for WGSL `var<uniform>`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SdpaParams {
    pub num_heads: u32,
    pub seq_q: u32,
    pub seq_kv: u32,
    pub head_dim: u32,
    pub scale: f32,
    pub causal: u32,
    pub kv_offset: u32,
    pub _pad: u32,
}

impl SdpaParams {
    pub fn new(
        num_heads: u32,
        seq_q: u32,
        seq_kv: u32,
        head_dim: u32,
        causal: bool,
        kv_offset: u32,
    ) -> Self {
        let scale = if head_dim > 0 {
            1.0 / (head_dim as f32).sqrt()
        } else {
            1.0
        };
        Self {
            num_heads,
            seq_q,
            seq_kv,
            head_dim,
            scale,
            causal: u32::from(causal),
            kv_offset,
            _pad: 0,
        }
    }
}

/// Uniform parameters for `lora_backward.wgsl` (32 bytes, 16-byte aligned for WGSL `var<uniform>`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct LoraBackwardParams {
    pub batch: u32,
    pub in_dim: u32,
    pub out_dim: u32,
    pub rank: u32,
    pub alpha: f32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

impl LoraBackwardParams {
    pub const fn new(batch: u32, in_dim: u32, out_dim: u32, rank: u32, alpha: f32) -> Self {
        Self {
            batch,
            in_dim,
            out_dim,
            rank,
            alpha,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        }
    }
}

/// Static specification of a registered WGSL compute shader.
#[derive(Clone, Copy, Debug)]
pub struct ShaderSpec {
    pub name: &'static str,
    pub file: &'static str,
    pub source: &'static str,
    pub entry_points: &'static [&'static str],
    pub workgroup_size: [u32; 3],
    pub uniform_size_bytes: usize,
    pub storage_bindings: u32,
    pub description: &'static str,
}

/// Complete registry of the 5 core Hanzo WGPU compute shaders.
pub const ALL_SHADERS: &[ShaderSpec] = &[
    ShaderSpec {
        name: "matmul_f32",
        file: "shaders/matmul_f32.wgsl",
        source: MATMUL_F32_WGSL,
        entry_points: &["matmul_f32"],
        workgroup_size: [16, 16, 1],
        uniform_size_bytes: size_of::<MatmulParams>(),
        storage_bindings: 3,
        description: "Tiled 16x16 shared-memory f32 matrix multiplication C = A @ B",
    },
    ShaderSpec {
        name: "q4_gemv",
        file: "shaders/q4_gemv.wgsl",
        source: Q4_GEMV_WGSL,
        entry_points: &["q4_gemv"],
        workgroup_size: [64, 1, 1],
        uniform_size_bytes: size_of::<Q4GemvParams>(),
        storage_bindings: 5,
        description: "4-bit block-quantized (group_size=32, 8 nibbles/u32) GEMV for edge decode",
    },
    ShaderSpec {
        name: "rmsnorm",
        file: "shaders/rmsnorm.wgsl",
        source: RMSNORM_WGSL,
        entry_points: &["rmsnorm"],
        workgroup_size: [256, 1, 1],
        uniform_size_bytes: size_of::<RmsNormParams>(),
        storage_bindings: 3,
        description: "Parallel workgroup-reduction fused RMSNorm",
    },
    ShaderSpec {
        name: "sdpa",
        file: "shaders/sdpa.wgsl",
        source: SDPA_WGSL,
        entry_points: &["sdpa_causal"],
        workgroup_size: [64, 1, 1],
        uniform_size_bytes: size_of::<SdpaParams>(),
        storage_bindings: 4,
        description: "Causal scaled dot-product attention with online max subtraction",
    },
    ShaderSpec {
        name: "lora_backward",
        file: "shaders/lora_backward.wgsl",
        source: LORA_BACKWARD_WGSL,
        entry_points: &["lora_compute_h", "lora_grad_b", "lora_grad_a"],
        workgroup_size: [16, 16, 1],
        uniform_size_bytes: size_of::<LoraBackwardParams>(),
        storage_bindings: 7,
        description: "On-device Tier-0/1/2 LoRA backward gradient kernels (H, dB, dA)",
    },
];

/// Look up a registered shader specification by name.
pub fn shader_by_name(name: &str) -> Option<&'static ShaderSpec> {
    ALL_SHADERS.iter().find(|spec| spec.name == name)
}

/// Deterministic SHA-256 hex digest of a shader source string.
pub fn shader_digest_sha256(source: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(source.as_bytes());
    hex::encode(hasher.finalize())
}

/// Returns `(shader_name, sha256_hex)` pairs for all 5 registered shaders.
pub fn all_shader_digests() -> Vec<(String, String)> {
    ALL_SHADERS
        .iter()
        .map(|spec| (spec.name.to_string(), shader_digest_sha256(spec.source)))
        .collect()
}

/// Result of parsing and validating a WGSL shader with Naga and static WebGPU baseline rules.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ShaderValidationReport {
    pub name: String,
    pub file: String,
    pub sha256: String,
    pub entry_points: Vec<String>,
    pub workgroup_size: [u32; 3],
    pub uniform_size_bytes: usize,
    pub uniform_bindings: u32,
    pub storage_bindings: u32,
}

/// Parse and strictly validate a WGSL shader using Naga (`ValidationFlags::all()`,
/// `Capabilities::empty()` — zero non-core extensions) plus WebGPU baseline static checks.
pub fn validate_wgsl_shader(spec: &ShaderSpec) -> Result<ShaderValidationReport, WgpuError> {
    // 1. Reject any WGSL `enable ...;` extension directives so every shader runs on
    //    baseline WebGPU (Safari/iOS WebKit, Chrome, Edge, Firefox, Metal, Vulkan, DX12).
    for (idx, line) in spec.source.lines().enumerate() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("enable ") || trimmed.starts_with("requires ") {
            return Err(WgpuError::ShaderValidation {
                shader: spec.name,
                detail: format!(
                    "line {} uses non-baseline WGSL directive '{}'",
                    idx + 1,
                    trimmed
                ),
            });
        }
    }

    // 2. Enforce 16-byte uniform struct alignment on the Rust side.
    if spec.uniform_size_bytes == 0 || spec.uniform_size_bytes % 16 != 0 {
        return Err(WgpuError::ShaderValidation {
            shader: spec.name,
            detail: format!(
                "uniform_size_bytes ({}) must be a positive multiple of 16",
                spec.uniform_size_bytes
            ),
        });
    }

    // 3. Parse WGSL source into Naga IR.
    let module =
        naga::front::wgsl::parse_str(spec.source).map_err(|err| WgpuError::ShaderParse {
            shader: spec.name,
            detail: err.emit_to_string(spec.source),
        })?;

    // 4. Validate IR with all Naga checks and empty (pure WebGPU core) capabilities.
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    validator
        .validate(&module)
        .map_err(|err| WgpuError::ShaderValidation {
            shader: spec.name,
            detail: err.emit_to_string(spec.source),
        })?;

    // 5. Verify every expected compute entry point and exact workgroup_size.
    let mut found_entries = Vec::with_capacity(module.entry_points.len());
    for ep in &module.entry_points {
        if ep.stage != ShaderStage::Compute {
            return Err(WgpuError::ShaderValidation {
                shader: spec.name,
                detail: format!("entry point '{}' is not @compute", ep.name),
            });
        }
        if ep.workgroup_size != spec.workgroup_size {
            return Err(WgpuError::ShaderValidation {
                shader: spec.name,
                detail: format!(
                    "entry point '{}' has workgroup_size {:?}, expected {:?}",
                    ep.name, ep.workgroup_size, spec.workgroup_size
                ),
            });
        }
        let invocations: u64 = ep.workgroup_size.iter().map(|&v| v as u64).product();
        if invocations == 0 || invocations > 256 {
            return Err(WgpuError::ShaderValidation {
                shader: spec.name,
                detail: format!(
                    "entry point '{}' workgroup invocations {} exceed baseline WebGPU 256 limit",
                    ep.name, invocations
                ),
            });
        }
        found_entries.push(ep.name.clone());
    }

    for &expected in spec.entry_points {
        if !found_entries.iter().any(|name| name == expected) {
            return Err(WgpuError::ShaderValidation {
                shader: spec.name,
                detail: format!("missing expected @compute entry point '{expected}'"),
            });
        }
    }

    // 6. Inspect global bindings: verify uniform count, uniform span, and storage buffer count.
    let mut uniform_bindings: u32 = 0;
    let mut storage_bindings: u32 = 0;
    for (_, global) in module.global_variables.iter() {
        match global.space {
            naga::AddressSpace::Uniform => {
                uniform_bindings += 1;
                let wgsl_span = module.types[global.ty].inner.size(module.to_ctx()) as usize;
                if wgsl_span != spec.uniform_size_bytes {
                    return Err(WgpuError::ShaderValidation {
                        shader: spec.name,
                        detail: format!(
                            "WGSL uniform buffer size {wgsl_span} bytes != Rust params size {} bytes",
                            spec.uniform_size_bytes
                        ),
                    });
                }
            }
            naga::AddressSpace::Storage { .. } => {
                storage_bindings += 1;
            }
            _ => {}
        }
    }

    if uniform_bindings != 1 {
        return Err(WgpuError::ShaderValidation {
            shader: spec.name,
            detail: format!("expected exactly 1 uniform binding, found {uniform_bindings}"),
        });
    }

    if storage_bindings != spec.storage_bindings {
        return Err(WgpuError::ShaderValidation {
            shader: spec.name,
            detail: format!(
                "expected {} storage bindings, found {storage_bindings}",
                spec.storage_bindings
            ),
        });
    }

    if storage_bindings > WEBGPU_BASELINE_MAX_STORAGE_BUFFERS {
        return Err(WgpuError::ShaderValidation {
            shader: spec.name,
            detail: format!(
                "storage bindings ({storage_bindings}) exceed WebGPU baseline limit ({WEBGPU_BASELINE_MAX_STORAGE_BUFFERS})"
            ),
        });
    }

    Ok(ShaderValidationReport {
        name: spec.name.to_string(),
        file: spec.file.to_string(),
        sha256: shader_digest_sha256(spec.source),
        entry_points: found_entries,
        workgroup_size: spec.workgroup_size,
        uniform_size_bytes: spec.uniform_size_bytes,
        uniform_bindings,
        storage_bindings,
    })
}

/// Validate all 5 registered Hanzo WGPU compute shaders.
pub fn validate_all_shaders() -> Result<Vec<ShaderValidationReport>, WgpuError> {
    ALL_SHADERS.iter().map(validate_wgsl_shader).collect()
}
