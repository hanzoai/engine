use thiserror::Error;

/// Error type for `hanzo-wgpu` shader validation, kernel execution, and worker policy checks.
#[derive(Debug, Error)]
pub enum WgpuError {
    #[error("invalid dimensions for kernel '{kernel}': {detail}")]
    InvalidDimension {
        kernel: &'static str,
        detail: String,
    },

    #[error("failed to parse WGSL shader '{shader}': {detail}")]
    ShaderParse {
        shader: &'static str,
        detail: String,
    },

    #[error("WGSL shader '{shader}' failed validation: {detail}")]
    ShaderValidation {
        shader: &'static str,
        detail: String,
    },

    #[error("no compatible WebGPU/wgpu adapter available: {0}")]
    AdapterUnavailable(String),

    #[error("wgpu device or buffer operation failed: {0}")]
    DeviceError(String),

    #[error("community-zen8 policy violation for task '{task_id}': {reason}")]
    PolicyViolation { task_id: String, reason: String },

    #[error("unsupported community-zen8 task kind '{0}'")]
    UnsupportedTaskKind(String),
}
