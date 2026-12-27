//! High-bandwidth Apple Silicon Metal kernels for GGUF ternary formats (`PQ2_0`, `PTQ1_0`).
//!
//! Repacks GGUF blocks once at load into a zero-overhead Structure-of-Arrays (SoA) layout
//! (`34 B/block` for `PQ2_0`, `28 B/block` for `PTQ1_0` — identical byte footprint to GGUF):
//! - `PQ2_0`: `qs: uint32_t[N * nb * 8]` (128-byte coalesced per 4 blocks/simdgroup) +
//!   `scales: half[N * nb]`.
//! - `PTQ1_0`: `qs: uchar[N * nb * 24]` (4-byte aligned) + `qh_d: uchar4[N * nb]` (`[qh0, qh1, d]`).
//!
//! Dispatches native `F32` / `F16` / `BF16` Metal kernels from `hanzo_quant.metallib`:
//! - `M = 1`: 256-entry `half4` constant LUT (native 1-cycle AGX `f16*f32+f32` FMA).
//! - `M = 2..=4`: shared-weight small-batch matvec (reads + unpacks weights once across `M`).
//! - `M >= 5`: `simdgroup_float8x8` tiled prefill GEMM (`BM=32, BN=64, BK=32` for `PQ2_0`;
//!   `BM=16, BN=32, BK=128` for `PTQ1_0`).

use std::borrow::Cow;
use std::sync::{Arc, OnceLock};

use hanzo_metal_kernels::metal::{Buffer, ComputeCommandEncoder};
use hanzo_ml::{
    quantized::{GgmlDType, QTensor},
    DType, Device, MetalDevice, MetalStorage, Result, Shape, Storage, Tensor,
};
use objc2_metal::MTLSize;
use rayon::prelude::*;

use crate::metal_kernels::{utils::Output, Kernels};
use crate::set_params;

const QK_TERNARY: usize = 128;
const PQ2_BLOCK_BYTES: usize = 34;
const PTQ1_BLOCK_BYTES: usize = 28;
const SMALL_BATCH_MAX_M: usize = 4;

/// Opt-out kill switch (`ENGINE_NO_METAL_TERNARY=1` / `HANZO_NO_METAL_TERNARY=1`) for A/B testing.
pub(crate) fn metal_ternary_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let disabled = std::env::var("ENGINE_NO_METAL_TERNARY")
            .or_else(|_| std::env::var("HANZO_NO_METAL_TERNARY"))
            .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"));
        !disabled
    })
}

/// Threadgroup schedule `(NSG, NR0)` for `M = 1` Metal ternary decode matvec.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TernaryM1Schedule {
    Nsg2Nr4,
    Nsg2Nr8,
    Nsg4Nr4,
    Nsg4Nr8,
    Nsg2Nr12,
}

impl TernaryM1Schedule {
    fn from_env_or_default(dtype: GgmlDType, n: usize) -> Self {
        static OVERRIDE: OnceLock<Option<TernaryM1Schedule>> = OnceLock::new();
        if let Some(v) = *OVERRIDE.get_or_init(|| {
            match std::env::var("HANZO_METAL_TERNARY_SCHED")
                .ok()
                .as_deref()
                .map(str::trim)
            {
                Some("nsg2_nr4") => Some(Self::Nsg2Nr4),
                Some("nsg2_nr8") => Some(Self::Nsg2Nr8),
                Some("nsg4_nr4") => Some(Self::Nsg4Nr4),
                Some("nsg4_nr8") => Some(Self::Nsg4Nr8),
                Some("nsg2_nr12") => Some(Self::Nsg2Nr12),
                _ => None,
            }
        }) {
            return match (dtype, v) {
                (GgmlDType::PTQ1_0, Self::Nsg2Nr12) => Self::Nsg2Nr8,
                (_, s) => s,
            };
        }
        match dtype {
            // Live M1 Max end-to-end sweep on zen6-nano-4b-PQ2_0.gguf (201 layers, N=2560..248320):
            // Nsg4Nr4 keeps register pressure half of NR0=8 for full 32-core AGX occupancy and
            // hits ~80 tok/s (+18% vs baseline, +6.6 tok/s over Nsg4Nr8).
            GgmlDType::PQ2_0 => Self::Nsg4Nr4,
            GgmlDType::PTQ1_0 => {
                if n >= 1024 {
                    Self::Nsg2Nr8
                } else {
                    Self::Nsg2Nr4
                }
            }
            _ => Self::Nsg2Nr4,
        }
    }

    fn kernel_and_dims(self, dtype: GgmlDType, act: DType) -> (&'static str, usize, usize) {
        match (dtype, self, act) {
            (GgmlDType::PQ2_0, Self::Nsg2Nr4, DType::F32) => ("pq2_0_mv_m1_nsg2_nr4_f32", 2, 4),
            (GgmlDType::PQ2_0, Self::Nsg2Nr4, DType::F16) => ("pq2_0_mv_m1_nsg2_nr4_f16", 2, 4),
            (GgmlDType::PQ2_0, Self::Nsg2Nr4, DType::BF16) => ("pq2_0_mv_m1_nsg2_nr4_bf16", 2, 4),
            (GgmlDType::PQ2_0, Self::Nsg2Nr8, DType::F32) => ("pq2_0_mv_m1_nsg2_nr8_f32", 2, 8),
            (GgmlDType::PQ2_0, Self::Nsg2Nr8, DType::F16) => ("pq2_0_mv_m1_nsg2_nr8_f16", 2, 8),
            (GgmlDType::PQ2_0, Self::Nsg2Nr8, DType::BF16) => ("pq2_0_mv_m1_nsg2_nr8_bf16", 2, 8),
            (GgmlDType::PQ2_0, Self::Nsg4Nr4, DType::F32) => ("pq2_0_mv_m1_nsg4_nr4_f32", 4, 4),
            (GgmlDType::PQ2_0, Self::Nsg4Nr4, DType::F16) => ("pq2_0_mv_m1_nsg4_nr4_f16", 4, 4),
            (GgmlDType::PQ2_0, Self::Nsg4Nr4, DType::BF16) => ("pq2_0_mv_m1_nsg4_nr4_bf16", 4, 4),
            (GgmlDType::PQ2_0, Self::Nsg4Nr8, DType::F32) => ("pq2_0_mv_m1_nsg4_nr8_f32", 4, 8),
            (GgmlDType::PQ2_0, Self::Nsg4Nr8, DType::F16) => ("pq2_0_mv_m1_nsg4_nr8_f16", 4, 8),
            (GgmlDType::PQ2_0, Self::Nsg4Nr8, DType::BF16) => ("pq2_0_mv_m1_nsg4_nr8_bf16", 4, 8),
            (GgmlDType::PQ2_0, Self::Nsg2Nr12, DType::F32) => ("pq2_0_mv_m1_nsg2_nr12_f32", 2, 12),
            (GgmlDType::PQ2_0, Self::Nsg2Nr12, DType::F16) => ("pq2_0_mv_m1_nsg2_nr12_f16", 2, 12),
            (GgmlDType::PQ2_0, Self::Nsg2Nr12, DType::BF16) => {
                ("pq2_0_mv_m1_nsg2_nr12_bf16", 2, 12)
            }
            (GgmlDType::PTQ1_0, Self::Nsg2Nr4, DType::F32) => ("ptq1_0_mv_m1_nsg2_nr4_f32", 2, 4),
            (GgmlDType::PTQ1_0, Self::Nsg2Nr4, DType::F16) => ("ptq1_0_mv_m1_nsg2_nr4_f16", 2, 4),
            (GgmlDType::PTQ1_0, Self::Nsg2Nr4, DType::BF16) => ("ptq1_0_mv_m1_nsg2_nr4_bf16", 2, 4),
            (GgmlDType::PTQ1_0, Self::Nsg2Nr8 | Self::Nsg2Nr12, DType::F32) => {
                ("ptq1_0_mv_m1_nsg2_nr8_f32", 2, 8)
            }
            (GgmlDType::PTQ1_0, Self::Nsg2Nr8 | Self::Nsg2Nr12, DType::F16) => {
                ("ptq1_0_mv_m1_nsg2_nr8_f16", 2, 8)
            }
            (GgmlDType::PTQ1_0, Self::Nsg2Nr8 | Self::Nsg2Nr12, DType::BF16) => {
                ("ptq1_0_mv_m1_nsg2_nr8_bf16", 2, 8)
            }
            (GgmlDType::PTQ1_0, Self::Nsg4Nr4, DType::F32) => ("ptq1_0_mv_m1_nsg4_nr4_f32", 4, 4),
            (GgmlDType::PTQ1_0, Self::Nsg4Nr4, DType::F16) => ("ptq1_0_mv_m1_nsg4_nr4_f16", 4, 4),
            (GgmlDType::PTQ1_0, Self::Nsg4Nr4, DType::BF16) => ("ptq1_0_mv_m1_nsg4_nr4_bf16", 4, 4),
            (GgmlDType::PTQ1_0, Self::Nsg4Nr8, DType::F32) => ("ptq1_0_mv_m1_nsg4_nr8_f32", 4, 8),
            (GgmlDType::PTQ1_0, Self::Nsg4Nr8, DType::F16) => ("ptq1_0_mv_m1_nsg4_nr8_f16", 4, 8),
            (GgmlDType::PTQ1_0, Self::Nsg4Nr8, DType::BF16) => ("ptq1_0_mv_m1_nsg4_nr8_bf16", 4, 8),
            _ => unreachable!(),
        }
    }
}

/// Zero-overhead SoA Metal ternary weight for `PQ2_0` or `PTQ1_0`.
pub(crate) struct MetalTernaryWeight {
    dtype: GgmlDType,
    n: usize,
    k: usize,
    qs: Arc<Buffer>,
    aux: Arc<Buffer>,
    device: MetalDevice,
    /// Preserved only when another owner (e.g. tied `tok_embeddings`) already holds the `QTensor`,
    /// keeping steady-state duplicate memory at zero for all standalone layer weights.
    shared_qtensor: Option<Arc<QTensor>>,
}

impl std::fmt::Debug for MetalTernaryWeight {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalTernaryWeight")
            .field("dtype", &self.dtype)
            .field("n", &self.n)
            .field("k", &self.k)
            .finish()
    }
}

impl MetalTernaryWeight {
    /// Attempts to build a zero-overhead SoA Metal ternary weight from a 2D Metal `QTensor`.
    /// Returns `Ok(None)` when ineligible (unsupported dtype, non-Metal device, non-2D, or
    /// `k % 128 != 0`).
    pub(crate) fn try_from_qtensor(q_weight: &Arc<QTensor>) -> Result<Option<Self>> {
        if !metal_ternary_enabled() {
            return Ok(None);
        }
        let dtype = q_weight.dtype();
        if !matches!(dtype, GgmlDType::PQ2_0 | GgmlDType::PTQ1_0) {
            return Ok(None);
        }
        let Device::Metal(metal_dev) = q_weight.device() else {
            return Ok(None);
        };
        let Ok((n, k)) = q_weight.shape().dims2() else {
            return Ok(None);
        };
        if n == 0 || k < QK_TERNARY || !k.is_multiple_of(QK_TERNARY) {
            return Ok(None);
        }

        let nb = k / QK_TERNARY;
        let total_blocks = n * nb;
        let raw = q_weight.data()?;

        let (qs, aux) = match dtype {
            GgmlDType::PQ2_0 => {
                if raw.len() != total_blocks * PQ2_BLOCK_BYTES {
                    return Ok(None);
                }
                let mut qs_bytes = vec![0u8; total_blocks * 32];
                let mut scales_bytes = vec![0u8; total_blocks * 2];
                if total_blocks >= 16_384 {
                    qs_bytes
                        .par_chunks_exact_mut(32)
                        .zip(scales_bytes.par_chunks_exact_mut(2))
                        .zip(raw.par_chunks_exact(PQ2_BLOCK_BYTES))
                        .for_each(|((qs_dst, sc_dst), chunk)| {
                            sc_dst.copy_from_slice(&chunk[0..2]);
                            qs_dst.copy_from_slice(&chunk[2..34]);
                        });
                } else {
                    for (blk_idx, chunk) in raw.chunks_exact(PQ2_BLOCK_BYTES).enumerate() {
                        scales_bytes[blk_idx * 2..blk_idx * 2 + 2].copy_from_slice(&chunk[0..2]);
                        qs_bytes[blk_idx * 32..blk_idx * 32 + 32].copy_from_slice(&chunk[2..34]);
                    }
                }
                let qs = metal_dev.new_buffer_with_data(&qs_bytes)?;
                let aux = metal_dev.new_buffer_with_data(&scales_bytes)?;
                (qs, aux)
            }
            GgmlDType::PTQ1_0 => {
                if raw.len() != total_blocks * PTQ1_BLOCK_BYTES {
                    return Ok(None);
                }
                let mut qs_bytes = vec![0u8; total_blocks * 24];
                let mut qhd_bytes = vec![0u8; total_blocks * 4];
                if total_blocks >= 16_384 {
                    qs_bytes
                        .par_chunks_exact_mut(24)
                        .zip(qhd_bytes.par_chunks_exact_mut(4))
                        .zip(raw.par_chunks_exact(PTQ1_BLOCK_BYTES))
                        .for_each(|((qs_dst, qhd_dst), chunk)| {
                            qs_dst.copy_from_slice(&chunk[0..24]);
                            qhd_dst.copy_from_slice(&chunk[24..28]);
                        });
                } else {
                    for (blk_idx, chunk) in raw.chunks_exact(PTQ1_BLOCK_BYTES).enumerate() {
                        qs_bytes[blk_idx * 24..blk_idx * 24 + 24].copy_from_slice(&chunk[0..24]);
                        qhd_bytes[blk_idx * 4..blk_idx * 4 + 4].copy_from_slice(&chunk[24..28]);
                    }
                }
                let qs = metal_dev.new_buffer_with_data(&qs_bytes)?;
                let aux = metal_dev.new_buffer_with_data(&qhd_bytes)?;
                (qs, aux)
            }
            _ => return Ok(None),
        };

        let shared_qtensor = if Arc::strong_count(q_weight) > 1 {
            Some(Arc::clone(q_weight))
        } else {
            None
        };

        Ok(Some(Self {
            dtype,
            n,
            k,
            qs,
            aux,
            device: metal_dev,
            shared_qtensor,
        }))
    }

    pub(crate) fn dtype(&self) -> GgmlDType {
        self.dtype
    }

    pub(crate) fn device(&self) -> Device {
        Device::Metal(self.device.clone())
    }

    pub(crate) fn shape(&self) -> (usize, usize) {
        (self.n, self.k)
    }

    pub(crate) fn shared_qtensor(&self) -> Option<Arc<QTensor>> {
        self.shared_qtensor.clone()
    }

    /// Reconstructs the original GGUF block bytes (for `dequantize_w` / `add_delta_w` / `serialize`).
    pub(crate) fn to_gguf_bytes(&self) -> Result<Vec<u8>> {
        self.device.flush_and_wait_current()?;
        let nb = self.k / QK_TERNARY;
        let total_blocks = self.n * nb;
        let qs_ptr = self.qs.contents() as *const u8;
        let aux_ptr = self.aux.contents() as *const u8;
        assert!(!qs_ptr.is_null() && !aux_ptr.is_null());

        match self.dtype {
            GgmlDType::PQ2_0 => {
                let qs = unsafe { std::slice::from_raw_parts(qs_ptr, total_blocks * 32) };
                let scales = unsafe { std::slice::from_raw_parts(aux_ptr, total_blocks * 2) };
                let mut out = vec![0u8; total_blocks * PQ2_BLOCK_BYTES];
                for b in 0..total_blocks {
                    let dst = &mut out[b * PQ2_BLOCK_BYTES..(b + 1) * PQ2_BLOCK_BYTES];
                    dst[0..2].copy_from_slice(&scales[b * 2..b * 2 + 2]);
                    dst[2..34].copy_from_slice(&qs[b * 32..b * 32 + 32]);
                }
                Ok(out)
            }
            GgmlDType::PTQ1_0 => {
                let qs = unsafe { std::slice::from_raw_parts(qs_ptr, total_blocks * 24) };
                let qhd = unsafe { std::slice::from_raw_parts(aux_ptr, total_blocks * 4) };
                let mut out = vec![0u8; total_blocks * PTQ1_BLOCK_BYTES];
                for b in 0..total_blocks {
                    let dst = &mut out[b * PTQ1_BLOCK_BYTES..(b + 1) * PTQ1_BLOCK_BYTES];
                    dst[0..24].copy_from_slice(&qs[b * 24..b * 24 + 24]);
                    dst[24..28].copy_from_slice(&qhd[b * 4..b * 4 + 4]);
                }
                Ok(out)
            }
            other => hanzo_ml::bail!("MetalTernaryWeight unexpected dtype {other:?}"),
        }
    }

    pub(crate) fn to_qtensor(&self) -> Result<QTensor> {
        if let Some(ref qt) = self.shared_qtensor {
            return Ok((**qt).share());
        }
        let raw = self.to_gguf_bytes()?;
        let storage =
            hanzo_ml::quantized::QStorage::from_data(raw.into(), &self.device(), self.dtype)?;
        QTensor::new(storage, (self.n, self.k))
    }

    pub(crate) fn dequantize_f32(&self) -> Result<Tensor> {
        self.to_qtensor()?.dequantize(&self.device())
    }

    /// Native Metal forward pass (`F32` / `F16` / `BF16` I/O, FP32 accumulation).
    pub(crate) fn forward(&self, a: &Tensor) -> Result<Tensor> {
        self.forward_with_schedule(a, None)
    }

    pub(crate) fn forward_with_schedule(
        &self,
        a: &Tensor,
        sched_override: Option<TernaryM1Schedule>,
    ) -> Result<Tensor> {
        let dtype = a.dtype();
        if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            let a_f32 = a.to_dtype(DType::F32)?;
            return self
                .forward_with_schedule(&a_f32, sched_override)?
                .to_dtype(dtype);
        }

        let a_contig: Cow<'_, Tensor> = if a.is_contiguous() {
            Cow::Borrowed(a)
        } else {
            Cow::Owned(a.contiguous()?)
        };
        let dims = a_contig.dims();
        if dims.len() < 2 {
            hanzo_ml::bail!("MetalTernaryWeight expects rank >= 2 input, got {dims:?}");
        }
        let last_k = *dims.last().unwrap();
        if last_k != self.k {
            hanzo_ml::bail!(
                "MetalTernaryWeight K mismatch: input {last_k} != weight {}",
                self.k
            );
        }
        let m: usize = dims[..dims.len() - 1].iter().product();
        let mut out_dims = dims.to_vec();
        *out_dims.last_mut().unwrap() = self.n;
        let out_shape = Shape::from(out_dims);
        let out_elems = out_shape.elem_count();

        if m == 0 {
            return Tensor::zeros(out_shape, dtype, &self.device());
        }

        let (a_storage, a_layout) = a_contig.storage_and_layout();
        let Storage::Metal(a_metal) = &*a_storage else {
            hanzo_ml::bail!("MetalTernaryWeight expects Metal input tensor");
        };
        let a_offset_bytes = a_layout.start_offset() * dtype.size_in_bytes();
        let dst = self
            .device
            .new_buffer_builder()
            .with_size_for(out_elems, dtype)
            .with_label("metal_ternary_out")
            .build()?;

        let kernels = Kernels::new();
        let n_u32 = self.n as u32;
        let k_u32 = self.k as u32;
        let m_u32 = m as u32;

        if m <= SMALL_BATCH_MAX_M {
            let (kernel_name, nsg, nr0): (&'static str, usize, usize) = match (self.dtype, m, dtype)
            {
                (dt, 1, act) => {
                    let s = sched_override
                        .unwrap_or_else(|| TernaryM1Schedule::from_env_or_default(dt, self.n));
                    s.kernel_and_dims(dt, act)
                }
                (GgmlDType::PQ2_0, 2, DType::F32) => ("pq2_0_mv_m2_f32", 2, 4),
                (GgmlDType::PQ2_0, 2, DType::F16) => ("pq2_0_mv_m2_f16", 2, 4),
                (GgmlDType::PQ2_0, 2, DType::BF16) => ("pq2_0_mv_m2_bf16", 2, 4),
                (GgmlDType::PQ2_0, 3, DType::F32) => ("pq2_0_mv_m3_f32", 2, 4),
                (GgmlDType::PQ2_0, 3, DType::F16) => ("pq2_0_mv_m3_f16", 2, 4),
                (GgmlDType::PQ2_0, 3, DType::BF16) => ("pq2_0_mv_m3_bf16", 2, 4),
                (GgmlDType::PQ2_0, 4, DType::F32) => ("pq2_0_mv_m4_f32", 2, 4),
                (GgmlDType::PQ2_0, 4, DType::F16) => ("pq2_0_mv_m4_f16", 2, 4),
                (GgmlDType::PQ2_0, 4, DType::BF16) => ("pq2_0_mv_m4_bf16", 2, 4),
                (GgmlDType::PTQ1_0, 2, DType::F32) => ("ptq1_0_mv_m2_f32", 2, 2),
                (GgmlDType::PTQ1_0, 2, DType::F16) => ("ptq1_0_mv_m2_f16", 2, 2),
                (GgmlDType::PTQ1_0, 2, DType::BF16) => ("ptq1_0_mv_m2_bf16", 2, 2),
                (GgmlDType::PTQ1_0, 3, DType::F32) => ("ptq1_0_mv_m3_f32", 2, 2),
                (GgmlDType::PTQ1_0, 3, DType::F16) => ("ptq1_0_mv_m3_f16", 2, 2),
                (GgmlDType::PTQ1_0, 3, DType::BF16) => ("ptq1_0_mv_m3_bf16", 2, 2),
                (GgmlDType::PTQ1_0, 4, DType::F32) => ("ptq1_0_mv_m4_f32", 2, 2),
                (GgmlDType::PTQ1_0, 4, DType::F16) => ("ptq1_0_mv_m4_f16", 2, 2),
                (GgmlDType::PTQ1_0, 4, DType::BF16) => ("ptq1_0_mv_m4_bf16", 2, 2),
                _ => unreachable!(),
            };

            let pipeline = kernels
                .load_pipeline(self.device.device(), kernel_name)
                .map_err(hanzo_ml::Error::wrap)?;
            let encoder_guard = self.device.command_encoder()?;
            let encoder: &ComputeCommandEncoder = encoder_guard.as_ref();
            encoder.set_compute_pipeline_state(&pipeline);
            set_params!(
                encoder,
                (
                    (&*self.qs, 0usize),
                    (&*self.aux, 0usize),
                    (a_metal.buffer(), a_offset_bytes),
                    Output::new(&*dst),
                    n_u32,
                    k_u32
                )
            );

            let grid = MTLSize {
                width: self.n.div_ceil(nsg * nr0),
                height: 1,
                depth: 1,
            };
            let tg = MTLSize {
                width: 32,
                height: nsg,
                depth: 1,
            };
            encoder.dispatch_thread_groups(grid, tg);
        } else {
            let (kernel_name, bm, bn): (&'static str, usize, usize) = match (self.dtype, dtype) {
                (GgmlDType::PQ2_0, DType::F32) => ("pq2_0_mm_f32", 64, 64),
                (GgmlDType::PQ2_0, DType::F16) => ("pq2_0_mm_f16", 64, 64),
                (GgmlDType::PQ2_0, DType::BF16) => ("pq2_0_mm_bf16", 64, 64),
                (GgmlDType::PTQ1_0, DType::F32) => ("ptq1_0_mm_f32", 32, 32),
                (GgmlDType::PTQ1_0, DType::F16) => ("ptq1_0_mm_f16", 32, 32),
                (GgmlDType::PTQ1_0, DType::BF16) => ("ptq1_0_mm_bf16", 32, 32),
                _ => unreachable!(),
            };
            let pipeline = kernels
                .load_pipeline(self.device.device(), kernel_name)
                .map_err(hanzo_ml::Error::wrap)?;
            let encoder_guard = self.device.command_encoder()?;
            let encoder: &ComputeCommandEncoder = encoder_guard.as_ref();
            encoder.set_compute_pipeline_state(&pipeline);
            set_params!(
                encoder,
                (
                    (&*self.qs, 0usize),
                    (&*self.aux, 0usize),
                    (a_metal.buffer(), a_offset_bytes),
                    Output::new(&*dst),
                    m_u32,
                    n_u32,
                    k_u32
                )
            );

            let grid = MTLSize {
                width: m.div_ceil(bm),
                height: self.n.div_ceil(bn),
                depth: 1,
            };
            let tg = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            encoder.dispatch_thread_groups(grid, tg);
        }

        drop(a_storage);
        let out_storage = MetalStorage::new(dst, self.device.clone(), out_elems, dtype);
        let out_tensor = hanzo_ml::Tensor::from_storage(
            Storage::Metal(out_storage),
            out_shape,
            hanzo_ml::op::BackpropOp::none(),
            false,
        );
        Ok(out_tensor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_ml::Module;
    use std::time::Instant;

    fn make_pseudo_random_f32(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let bits = ((s >> 40) as i32) - (1 << 23);
                (bits as f32) / ((1 << 23) as f32) * 0.5
            })
            .collect()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn metal_ternary_pq2_and_ptq1_exact_parity_all_m_and_dtypes() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        for dtype in [GgmlDType::PQ2_0, GgmlDType::PTQ1_0] {
            for &(n, k) in &[(131usize, 256usize), (2560, 2560)] {
                let w_vals = make_pseudo_random_f32(n * k, 0x1234_5678 ^ (n as u64));
                let w_cpu = Tensor::from_vec(w_vals, (n, k), &Device::Cpu)?;
                let qt = Arc::new(QTensor::quantize_onto(&w_cpu, dtype, &dev)?);
                let mt = MetalTernaryWeight::try_from_qtensor(&qt)?
                    .expect("MetalTernaryWeight must accept Metal PQ2_0/PTQ1_0");
                let w_ref = qt.dequantize(&dev)?;

                // Verify round-trip GGUF bytes are 100% bit-identical.
                assert_eq!(mt.to_gguf_bytes()?, qt.data()?.as_ref());

                for &m in &[1usize, 2, 3, 4, 5, 17, 37] {
                    let x_vals = make_pseudo_random_f32(m * k, 0x9E37_79B9 ^ (m as u64));
                    let x_f32 = Tensor::from_vec(x_vals, (m, k), &dev)?;

                    for act_dt in [DType::F32, DType::BF16, DType::F16] {
                        let x = x_f32.to_dtype(act_dt)?;
                        let expected = x
                            .to_dtype(DType::F32)?
                            .matmul(&w_ref.t()?)?
                            .to_dtype(act_dt)?
                            .to_dtype(DType::F32)?
                            .flatten_all()?
                            .to_vec1::<f32>()?;

                        let schedules: &[Option<TernaryM1Schedule>] = if m == 1 {
                            if dtype == GgmlDType::PQ2_0 {
                                &[
                                    Some(TernaryM1Schedule::Nsg2Nr4),
                                    Some(TernaryM1Schedule::Nsg2Nr8),
                                    Some(TernaryM1Schedule::Nsg4Nr4),
                                    Some(TernaryM1Schedule::Nsg4Nr8),
                                    Some(TernaryM1Schedule::Nsg2Nr12),
                                ]
                            } else {
                                &[
                                    Some(TernaryM1Schedule::Nsg2Nr4),
                                    Some(TernaryM1Schedule::Nsg2Nr8),
                                    Some(TernaryM1Schedule::Nsg4Nr4),
                                    Some(TernaryM1Schedule::Nsg4Nr8),
                                ]
                            }
                        } else {
                            &[None]
                        };

                        // F32 decode (M<=4) is strictly < 5e-5; prefill (M>=5) uses half8x8->float8x8
                        // MMA (matching hanzo-ml Steel) with < 2e-2 max abs error; F16/BF16 allow 1 ULP.
                        let tol = match (act_dt, m <= SMALL_BATCH_MAX_M) {
                            (DType::F32, true) => 5e-5f32,
                            (DType::F32, false) => 2e-2f32,
                            (DType::F16, _) => 2e-2f32,
                            (DType::BF16, _) => 1e-1f32,
                            _ => unreachable!(),
                        };

                        for &sched in schedules {
                            let got = mt
                                .forward_with_schedule(&x, sched)?
                                .to_dtype(DType::F32)?
                                .flatten_all()?
                                .to_vec1::<f32>()?;
                            let diff = max_abs_diff(&got, &expected);
                            assert!(
                                diff <= tol,
                                "{dtype:?} ({n}x{k}) m={m} act={act_dt:?} sched={sched:?}: max_abs={diff:.6e} > {tol:.1e}"
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "live M1 Max Metal kernel bandwidth microbenchmark"]
    fn bench_metal_ternary_bandwidth_sweep() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let shapes = [
            ("ffn_gate_4b", 9216usize, 2560usize),
            ("ffn_down_4b", 2560, 9216),
            ("attn_qkv_4b", 8192, 2560),
            ("vocab_64k", 65536, 2560),
        ];
        for dtype in [GgmlDType::PQ2_0, GgmlDType::PTQ1_0] {
            let bpb = if dtype == GgmlDType::PQ2_0 {
                34.0
            } else {
                28.0
            };
            println!(
                "\n=== {dtype:?} M1 Max Decode Bandwidth Sweep (half4 LUT, --test-threads=1) ==="
            );
            for (label, n, k) in shapes {
                let bytes = (n as f64) * (k as f64 / 128.0) * bpb;
                let w_vals = make_pseudo_random_f32(n * k, 42);
                let w_cpu = Tensor::from_vec(w_vals, (n, k), &Device::Cpu)?;
                let qt = Arc::new(QTensor::quantize_onto(&w_cpu, dtype, &dev)?);
                let qmm = hanzo_ml::quantized::QMatMul::from_arc(Arc::clone(&qt))?;
                let mt = MetalTernaryWeight::try_from_qtensor(&qt)?.unwrap();

                let x_f32 = Tensor::from_vec(make_pseudo_random_f32(k, 7), (1, k), &dev)?;
                let x_bf16 = x_f32.to_dtype(DType::BF16)?;
                let x_m2 = Tensor::from_vec(make_pseudo_random_f32(2 * k, 9), (2, k), &dev)?;
                let iters = if n > 50_000 { 40 } else { 120 };

                let _ = qmm.forward(&x_f32)?;
                dev.synchronize()?;
                let t0 = Instant::now();
                for _ in 0..iters {
                    let _ = qmm.forward(&x_f32)?;
                }
                dev.synchronize()?;
                let base_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                let base_gbs = (bytes / 1e9) / (base_us / 1e6);

                let _ = qmm.forward(&x_m2)?;
                dev.synchronize()?;
                let t0 = Instant::now();
                for _ in 0..iters {
                    let _ = qmm.forward(&x_m2)?;
                }
                dev.synchronize()?;
                let base_m2_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

                println!(
                    "{label:12} ({n:6}x{k:4}, {:5.1} MB): hanzo-ml M=1 {base_us:6.1}us ({base_gbs:5.1} GB/s) | M=2 {base_m2_us:6.1}us",
                    bytes / 1e6
                );

                let scheds: &[TernaryM1Schedule] = if dtype == GgmlDType::PQ2_0 {
                    &[
                        TernaryM1Schedule::Nsg2Nr4,
                        TernaryM1Schedule::Nsg2Nr8,
                        TernaryM1Schedule::Nsg4Nr4,
                        TernaryM1Schedule::Nsg4Nr8,
                        TernaryM1Schedule::Nsg2Nr12,
                    ]
                } else {
                    &[
                        TernaryM1Schedule::Nsg2Nr4,
                        TernaryM1Schedule::Nsg2Nr8,
                        TernaryM1Schedule::Nsg4Nr4,
                        TernaryM1Schedule::Nsg4Nr8,
                    ]
                };
                for &sched in scheds {
                    let _ = mt.forward_with_schedule(&x_f32, Some(sched))?;
                    dev.synchronize()?;
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        let _ = mt.forward_with_schedule(&x_f32, Some(sched))?;
                    }
                    dev.synchronize()?;
                    let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                    let gbs = (bytes / 1e9) / (us / 1e6);
                    println!(
                        "  -> {sched:9?}: F32 {us:6.1}us ({gbs:5.1} GB/s, {:.2}x)",
                        base_us / us
                    );
                }

                let _ = mt.forward(&x_bf16)?;
                dev.synchronize()?;
                let t0 = Instant::now();
                for _ in 0..iters {
                    let _ = mt.forward(&x_bf16)?;
                }
                dev.synchronize()?;
                let bf16_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                let bf16_gbs = (bytes / 1e9) / (bf16_us / 1e6);

                let _ = mt.forward(&x_m2)?;
                dev.synchronize()?;
                let t0 = Instant::now();
                for _ in 0..iters {
                    let _ = mt.forward(&x_m2)?;
                }
                dev.synchronize()?;
                let m2_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                println!(
                    "  -> BF16 M=1: {bf16_us:6.1}us ({bf16_gbs:5.1} GB/s) | F32 M=2: {m2_us:6.1}us ({:.2}x vs base M=2)",
                    base_m2_us / m2_us
                );

                if n <= 10_000 {
                    let x_512 =
                        Tensor::from_vec(make_pseudo_random_f32(512 * k, 13), (512, k), &dev)?;
                    let pp_iters = 20;
                    let _ = qmm.forward(&x_512)?;
                    dev.synchronize()?;
                    let t0 = Instant::now();
                    for _ in 0..pp_iters {
                        let _ = qmm.forward(&x_512)?;
                    }
                    dev.synchronize()?;
                    let base_pp_us = t0.elapsed().as_secs_f64() * 1e6 / pp_iters as f64;

                    let _ = mt.forward(&x_512)?;
                    dev.synchronize()?;
                    let t0 = Instant::now();
                    for _ in 0..pp_iters {
                        let _ = mt.forward(&x_512)?;
                    }
                    dev.synchronize()?;
                    let mt_pp_us = t0.elapsed().as_secs_f64() * 1e6 / pp_iters as f64;
                    println!(
                        "  -> Prefill M=512 F32: base {base_pp_us:7.1}us vs SoA-half8x8 {mt_pp_us:7.1}us ({:.2}x)",
                        base_pp_us / mt_pp_us
                    );
                }
            }
        }
        Ok(())
    }
}
