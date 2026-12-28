use serde::{Deserialize, Serialize};

use crate::error::WgpuError;
use crate::reference::{self, LoraGradients, Q4Matrix};
use crate::shaders::{all_shader_digests, validate_all_shaders};

#[cfg(feature = "native-wgpu")]
use crate::shaders::{
    LoraBackwardParams, MatmulParams, Q4GemvParams, RmsNormParams, SdpaParams, LORA_BACKWARD_WGSL,
    MATMUL_F32_WGSL, Q4_GEMV_WGSL, RMSNORM_WGSL, SDPA_WGSL,
};

/// Active compute backend kind reported in `WgpuBackendInfo` and task receipts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WgpuBackendKind {
    Metal,
    Vulkan,
    Dx12,
    Gl,
    BrowserWebGpu,
    CpuReference,
}

/// Capabilities and attested shader digests for an initialized backend.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WgpuBackendInfo {
    pub adapter_name: String,
    pub backend: WgpuBackendKind,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: String,
    pub max_storage_buffer_binding_size: u32,
    pub max_compute_workgroup_size_x: u32,
    pub max_compute_invocations_per_workgroup: u32,
    pub shader_digests: Vec<(String, String)>,
}

impl WgpuBackendInfo {
    /// Deterministic CPU reference backend descriptor (touches no GPU device).
    pub fn cpu_reference() -> Self {
        Self {
            adapter_name: "hanzo-wgpu-cpu-reference".to_string(),
            backend: WgpuBackendKind::CpuReference,
            vendor_id: 0,
            device_id: 0,
            device_type: "Cpu".to_string(),
            max_storage_buffer_binding_size: 128 * 1024 * 1024,
            max_compute_workgroup_size_x: 256,
            max_compute_invocations_per_workgroup: 256,
            shader_digests: all_shader_digests(),
        }
    }
}

/// Unified compute runtime supporting both CPU reference execution (zero GPU touch)
/// and native `wgpu` GPU execution when explicitly initialized.
pub enum ComputeRuntime {
    CpuReference(WgpuBackendInfo),
    #[cfg(feature = "native-wgpu")]
    Wgpu(Box<WgpuContext>),
}

impl ComputeRuntime {
    /// Construct a deterministic CPU reference runtime after verifying all 5 WGSL shaders
    /// parse and pass strict Naga baseline WebGPU validation.
    pub fn cpu_reference() -> Result<Self, WgpuError> {
        validate_all_shaders()?;
        Ok(Self::CpuReference(WgpuBackendInfo::cpu_reference()))
    }

    pub fn info(&self) -> &WgpuBackendInfo {
        match self {
            Self::CpuReference(info) => info,
            #[cfg(feature = "native-wgpu")]
            Self::Wgpu(ctx) => ctx.info(),
        }
    }

    pub fn matmul_f32(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>, WgpuError> {
        match self {
            Self::CpuReference(_) => reference::matmul_f32(a, b, m, n, k),
            #[cfg(feature = "native-wgpu")]
            Self::Wgpu(ctx) => ctx.matmul_f32(a, b, m, n, k),
        }
    }

    pub fn q4_gemv(&self, mat: &Q4Matrix, x: &[f32]) -> Result<Vec<f32>, WgpuError> {
        match self {
            Self::CpuReference(_) => reference::q4_gemv(mat, x),
            #[cfg(feature = "native-wgpu")]
            Self::Wgpu(ctx) => ctx.q4_gemv(mat, x),
        }
    }

    pub fn rmsnorm(
        &self,
        x: &[f32],
        weight: &[f32],
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<Vec<f32>, WgpuError> {
        match self {
            Self::CpuReference(_) => reference::rmsnorm(x, weight, rows, cols, eps),
            #[cfg(feature = "native-wgpu")]
            Self::Wgpu(ctx) => ctx.rmsnorm(x, weight, rows, cols, eps),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_causal(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        num_heads: usize,
        seq_q: usize,
        seq_kv: usize,
        head_dim: usize,
        causal: bool,
        kv_offset: usize,
    ) -> Result<Vec<f32>, WgpuError> {
        match self {
            Self::CpuReference(_) => reference::sdpa_causal(
                q, k, v, num_heads, seq_q, seq_kv, head_dim, causal, kv_offset,
            ),
            #[cfg(feature = "native-wgpu")]
            Self::Wgpu(ctx) => ctx.sdpa_causal(
                q, k, v, num_heads, seq_q, seq_kv, head_dim, causal, kv_offset,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lora_backward(
        &self,
        x: &[f32],
        a: &[f32],
        b: &[f32],
        dy: &[f32],
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        alpha: f32,
    ) -> Result<LoraGradients, WgpuError> {
        match self {
            Self::CpuReference(_) => {
                reference::lora_backward(x, a, b, dy, batch, in_dim, out_dim, rank, alpha)
            }
            #[cfg(feature = "native-wgpu")]
            Self::Wgpu(ctx) => ctx.lora_backward(x, a, b, dy, batch, in_dim, out_dim, rank, alpha),
        }
    }
}

/// Native `wgpu` compute context with precompiled pipelines for all 5 WGSL shaders.
#[cfg(feature = "native-wgpu")]
pub struct WgpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: WgpuBackendInfo,
    matmul_pipeline: wgpu::ComputePipeline,
    q4_gemv_pipeline: wgpu::ComputePipeline,
    rmsnorm_pipeline: wgpu::ComputePipeline,
    sdpa_pipeline: wgpu::ComputePipeline,
    lora_compute_h_pipeline: wgpu::ComputePipeline,
    lora_grad_b_pipeline: wgpu::ComputePipeline,
    lora_grad_a_pipeline: wgpu::ComputePipeline,
}

#[cfg(feature = "native-wgpu")]
impl WgpuContext {
    /// Initialize a native `wgpu` compute device synchronously via `pollster`.
    pub fn new_blocking(power_preference: wgpu::PowerPreference) -> Result<Self, WgpuError> {
        pollster::block_on(Self::new_async(power_preference))
    }

    /// Initialize a native `wgpu` compute device asynchronously and compile all 5 WGSL shaders.
    pub async fn new_async(power_preference: wgpu::PowerPreference) -> Result<Self, WgpuError> {
        validate_all_shaders()?;

        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| {
                WgpuError::AdapterUnavailable("request_adapter returned None".to_string())
            })?;

        let adapter_info = adapter.get_info();
        let limits = adapter.limits();

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("hanzo-wgpu-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::downlevel_defaults().using_resolution(limits),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|err| WgpuError::DeviceError(err.to_string()))?;

        let backend = match adapter_info.backend {
            wgpu::Backend::Metal => WgpuBackendKind::Metal,
            wgpu::Backend::Vulkan => WgpuBackendKind::Vulkan,
            wgpu::Backend::Dx12 => WgpuBackendKind::Dx12,
            wgpu::Backend::Gl => WgpuBackendKind::Gl,
            wgpu::Backend::BrowserWebGpu => WgpuBackendKind::BrowserWebGpu,
            wgpu::Backend::Empty => WgpuBackendKind::CpuReference,
        };

        let dev_limits = device.limits();
        let info = WgpuBackendInfo {
            adapter_name: adapter_info.name,
            backend,
            vendor_id: adapter_info.vendor,
            device_id: adapter_info.device,
            device_type: format!("{:?}", adapter_info.device_type),
            max_storage_buffer_binding_size: dev_limits.max_storage_buffer_binding_size,
            max_compute_workgroup_size_x: dev_limits.max_compute_workgroup_size_x,
            max_compute_invocations_per_workgroup: dev_limits.max_compute_invocations_per_workgroup,
            shader_digests: all_shader_digests(),
        };

        let matmul_pipeline =
            compile_pipeline(&device, "matmul_f32", MATMUL_F32_WGSL, "matmul_f32");
        let q4_gemv_pipeline = compile_pipeline(&device, "q4_gemv", Q4_GEMV_WGSL, "q4_gemv");
        let rmsnorm_pipeline = compile_pipeline(&device, "rmsnorm", RMSNORM_WGSL, "rmsnorm");
        let sdpa_pipeline = compile_pipeline(&device, "sdpa", SDPA_WGSL, "sdpa_causal");

        let lora_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lora_backward"),
            source: wgpu::ShaderSource::Wgsl(LORA_BACKWARD_WGSL.into()),
        });
        let lora_compute_h_pipeline =
            compile_pipeline_from_module(&device, "lora_compute_h", &lora_module, "lora_compute_h");
        let lora_grad_b_pipeline =
            compile_pipeline_from_module(&device, "lora_grad_b", &lora_module, "lora_grad_b");
        let lora_grad_a_pipeline =
            compile_pipeline_from_module(&device, "lora_grad_a", &lora_module, "lora_grad_a");

        Ok(Self {
            device,
            queue,
            info,
            matmul_pipeline,
            q4_gemv_pipeline,
            rmsnorm_pipeline,
            sdpa_pipeline,
            lora_compute_h_pipeline,
            lora_grad_b_pipeline,
            lora_grad_a_pipeline,
        })
    }

    pub fn info(&self) -> &WgpuBackendInfo {
        &self.info
    }

    /// GPU tiled 16x16 matrix multiply `C[M,N] = A[M,K] @ B[K,N]`.
    pub fn matmul_f32(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>, WgpuError> {
        if m == 0 || n == 0 || k == 0 || a.len() != m * k || b.len() != k * n {
            return Err(WgpuError::InvalidDimension {
                kernel: "matmul_f32",
                detail: format!("invalid shapes m={m}, n={n}, k={k}"),
            });
        }

        let params = MatmulParams::new(m as u32, n as u32, k as u32);
        let uniform_buf = create_uniform_buffer(&self.device, "matmul_params", &params);
        let a_buf = create_storage_ro_buffer(&self.device, "matmul_a", a);
        let b_buf = create_storage_ro_buffer(&self.device, "matmul_b", b);
        let out_bytes = (m * n * std::mem::size_of::<f32>()) as u64;
        let c_buf = create_storage_rw_buffer(&self.device, "matmul_c", out_bytes);

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("matmul_bg"),
            layout: &self.matmul_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: c_buf.as_entire_binding(),
                },
            ],
        });

        let wg_x = (n as u32).div_ceil(16);
        let wg_y = (m as u32).div_ceil(16);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("matmul_enc"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("matmul_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.matmul_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        readback_f32(&self.device, &self.queue, encoder, &c_buf, m * n)
    }

    /// GPU 4-bit block-quantized GEMV `y[M] = dequant(W_q4[M,K]) @ x[K]`.
    pub fn q4_gemv(&self, mat: &Q4Matrix, x: &[f32]) -> Result<Vec<f32>, WgpuError> {
        if mat.m == 0 || mat.k == 0 || x.len() != mat.k {
            return Err(WgpuError::InvalidDimension {
                kernel: "q4_gemv",
                detail: format!("m={}, k={}, x.len()={}", mat.m, mat.k, x.len()),
            });
        }

        let params = Q4GemvParams::new(
            mat.m as u32,
            mat.k as u32,
            mat.group_size as u32,
            mat.num_groups as u32,
        );
        let uniform_buf = create_uniform_buffer(&self.device, "q4_params", &params);
        let packed_buf = create_storage_ro_buffer(&self.device, "q4_packed", &mat.packed);
        let scales_buf = create_storage_ro_buffer(&self.device, "q4_scales", &mat.scales);
        let zeros_buf = create_storage_ro_buffer(&self.device, "q4_zeros", &mat.zeros);
        let x_buf = create_storage_ro_buffer(&self.device, "q4_x", x);
        let out_bytes = (mat.m * std::mem::size_of::<f32>()) as u64;
        let y_buf = create_storage_rw_buffer(&self.device, "q4_y", out_bytes);

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("q4_bg"),
            layout: &self.q4_gemv_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: packed_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: scales_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: zeros_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: y_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("q4_enc"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("q4_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.q4_gemv_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(mat.m as u32, 1, 1);
        }

        readback_f32(&self.device, &self.queue, encoder, &y_buf, mat.m)
    }

    /// GPU fused parallel-reduction RMSNorm.
    pub fn rmsnorm(
        &self,
        x: &[f32],
        weight: &[f32],
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<Vec<f32>, WgpuError> {
        if rows == 0 || cols == 0 || x.len() != rows * cols || weight.len() != cols {
            return Err(WgpuError::InvalidDimension {
                kernel: "rmsnorm",
                detail: format!("rows={rows}, cols={cols}"),
            });
        }

        let params = RmsNormParams::new(rows as u32, cols as u32, eps);
        let uniform_buf = create_uniform_buffer(&self.device, "rmsnorm_params", &params);
        let x_buf = create_storage_ro_buffer(&self.device, "rmsnorm_x", x);
        let w_buf = create_storage_ro_buffer(&self.device, "rmsnorm_w", weight);
        let out_bytes = (rows * cols * std::mem::size_of::<f32>()) as u64;
        let y_buf = create_storage_rw_buffer(&self.device, "rmsnorm_y", out_bytes);

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rmsnorm_bg"),
            layout: &self.rmsnorm_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: w_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: y_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rmsnorm_enc"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rmsnorm_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.rmsnorm_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(rows as u32, 1, 1);
        }

        readback_f32(&self.device, &self.queue, encoder, &y_buf, rows * cols)
    }

    /// GPU causal scaled dot-product attention with online max subtraction.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_causal(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        num_heads: usize,
        seq_q: usize,
        seq_kv: usize,
        head_dim: usize,
        causal: bool,
        kv_offset: usize,
    ) -> Result<Vec<f32>, WgpuError> {
        let expected_q = num_heads * seq_q * head_dim;
        let expected_kv = num_heads * seq_kv * head_dim;
        if expected_q == 0
            || expected_kv == 0
            || q.len() != expected_q
            || k.len() != expected_kv
            || v.len() != expected_kv
        {
            return Err(WgpuError::InvalidDimension {
                kernel: "sdpa_causal",
                detail: format!(
                    "num_heads={num_heads}, seq_q={seq_q}, seq_kv={seq_kv}, head_dim={head_dim}"
                ),
            });
        }

        let params = SdpaParams::new(
            num_heads as u32,
            seq_q as u32,
            seq_kv as u32,
            head_dim as u32,
            causal,
            kv_offset as u32,
        );
        let uniform_buf = create_uniform_buffer(&self.device, "sdpa_params", &params);
        let q_buf = create_storage_ro_buffer(&self.device, "sdpa_q", q);
        let k_buf = create_storage_ro_buffer(&self.device, "sdpa_k", k);
        let v_buf = create_storage_ro_buffer(&self.device, "sdpa_v", v);
        let out_bytes = (expected_q * std::mem::size_of::<f32>()) as u64;
        let o_buf = create_storage_rw_buffer(&self.device, "sdpa_o", out_bytes);

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sdpa_bg"),
            layout: &self.sdpa_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: q_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: k_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: v_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: o_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdpa_enc"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sdpa_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.sdpa_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(seq_q as u32, num_heads as u32, 1);
        }

        readback_f32(&self.device, &self.queue, encoder, &o_buf, expected_q)
    }

    /// GPU edge LoRA backward pass (`H`, `dB`, `dA`).
    #[allow(clippy::too_many_arguments)]
    pub fn lora_backward(
        &self,
        x: &[f32],
        a: &[f32],
        b: &[f32],
        dy: &[f32],
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        alpha: f32,
    ) -> Result<LoraGradients, WgpuError> {
        if batch == 0
            || in_dim == 0
            || out_dim == 0
            || rank == 0
            || x.len() != batch * in_dim
            || a.len() != rank * in_dim
            || b.len() != out_dim * rank
            || dy.len() != batch * out_dim
        {
            return Err(WgpuError::InvalidDimension {
                kernel: "lora_backward",
                detail: format!("batch={batch}, in_dim={in_dim}, out_dim={out_dim}, rank={rank}"),
            });
        }

        let params = LoraBackwardParams::new(
            batch as u32,
            in_dim as u32,
            out_dim as u32,
            rank as u32,
            alpha,
        );
        let uniform_buf = create_uniform_buffer(&self.device, "lora_params", &params);
        let x_buf = create_storage_ro_buffer(&self.device, "lora_x", x);
        let a_buf = create_storage_ro_buffer(&self.device, "lora_a", a);
        let b_buf = create_storage_ro_buffer(&self.device, "lora_b", b);
        let dy_buf = create_storage_ro_buffer(&self.device, "lora_dy", dy);

        let h_len = batch * rank;
        let db_len = out_dim * rank;
        let da_len = rank * in_dim;
        let f32_bytes = std::mem::size_of::<f32>() as u64;

        let h_buf = create_storage_rw_buffer(&self.device, "lora_h", h_len as u64 * f32_bytes);
        let db_buf = create_storage_rw_buffer(&self.device, "lora_db", db_len as u64 * f32_bytes);
        let da_buf = create_storage_rw_buffer(&self.device, "lora_da", da_len as u64 * f32_bytes);

        let bg_h = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lora_bg_h"),
            layout: &self.lora_compute_h_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: h_buf.as_entire_binding(),
                },
            ],
        });

        let bg_db = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lora_bg_db"),
            layout: &self.lora_grad_b_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: dy_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: h_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: db_buf.as_entire_binding(),
                },
            ],
        });

        let bg_da = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lora_bg_da"),
            layout: &self.lora_grad_a_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: dy_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: da_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("lora_enc"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("lora_h_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.lora_compute_h_pipeline);
            pass.set_bind_group(0, &bg_h, &[]);
            pass.dispatch_workgroups((rank as u32).div_ceil(16), (batch as u32).div_ceil(16), 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("lora_db_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.lora_grad_b_pipeline);
            pass.set_bind_group(0, &bg_db, &[]);
            pass.dispatch_workgroups((rank as u32).div_ceil(16), (out_dim as u32).div_ceil(16), 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("lora_da_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.lora_grad_a_pipeline);
            pass.set_bind_group(0, &bg_da, &[]);
            pass.dispatch_workgroups((in_dim as u32).div_ceil(16), (rank as u32).div_ceil(16), 1);
        }

        let staging_h = create_staging_buffer(&self.device, "staging_h", h_len as u64 * f32_bytes);
        let staging_db =
            create_staging_buffer(&self.device, "staging_db", db_len as u64 * f32_bytes);
        let staging_da =
            create_staging_buffer(&self.device, "staging_da", da_len as u64 * f32_bytes);

        encoder.copy_buffer_to_buffer(&h_buf, 0, &staging_h, 0, h_len as u64 * f32_bytes);
        encoder.copy_buffer_to_buffer(&db_buf, 0, &staging_db, 0, db_len as u64 * f32_bytes);
        encoder.copy_buffer_to_buffer(&da_buf, 0, &staging_da, 0, da_len as u64 * f32_bytes);

        self.queue.submit(Some(encoder.finish()));

        let h = map_and_read_f32(&self.device, &staging_h, h_len)?;
        let db = map_and_read_f32(&self.device, &staging_db, db_len)?;
        let da = map_and_read_f32(&self.device, &staging_da, da_len)?;

        Ok(LoraGradients { h, db, da })
    }
}

#[cfg(feature = "native-wgpu")]
fn compile_pipeline(
    device: &wgpu::Device,
    label: &str,
    source: &str,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    compile_pipeline_from_module(device, label, &module, entry_point)
}

#[cfg(feature = "native-wgpu")]
fn compile_pipeline_from_module(
    device: &wgpu::Device,
    label: &str,
    module: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module,
        entry_point,
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

#[cfg(feature = "native-wgpu")]
fn create_uniform_buffer<T: bytemuck::Pod>(
    device: &wgpu::Device,
    label: &str,
    value: &T,
) -> wgpu::Buffer {
    use wgpu::util::DeviceExt;
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::bytes_of(value),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    })
}

#[cfg(feature = "native-wgpu")]
fn create_storage_ro_buffer<T: bytemuck::Pod>(
    device: &wgpu::Device,
    label: &str,
    slice: &[T],
) -> wgpu::Buffer {
    use wgpu::util::DeviceExt;
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(slice),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

#[cfg(feature = "native-wgpu")]
fn create_storage_rw_buffer(device: &wgpu::Device, label: &str, size_bytes: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size_bytes.max(4),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

#[cfg(feature = "native-wgpu")]
fn create_staging_buffer(device: &wgpu::Device, label: &str, size_bytes: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size_bytes.max(4),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

#[cfg(feature = "native-wgpu")]
fn readback_f32(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mut encoder: wgpu::CommandEncoder,
    src: &wgpu::Buffer,
    len: usize,
) -> Result<Vec<f32>, WgpuError> {
    let size_bytes = (len * std::mem::size_of::<f32>()) as u64;
    let staging = create_staging_buffer(device, "readback_staging", size_bytes);
    encoder.copy_buffer_to_buffer(src, 0, &staging, 0, size_bytes);
    queue.submit(Some(encoder.finish()));
    map_and_read_f32(device, &staging, len)
}

#[cfg(feature = "native-wgpu")]
fn map_and_read_f32(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
    len: usize,
) -> Result<Vec<f32>, WgpuError> {
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|e| WgpuError::DeviceError(format!("buffer map channel error: {e}")))?
        .map_err(|e| WgpuError::DeviceError(format!("buffer map failed: {e}")))?;

    let data = slice.get_mapped_range();
    let floats: &[f32] = bytemuck::cast_slice(&data);
    let out = floats[..len].to_vec();
    drop(data);
    staging.unmap();
    Ok(out)
}
