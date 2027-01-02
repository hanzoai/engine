mod cpu;
#[cfg(feature = "cuda")]
pub(crate) mod cuda;
#[cfg(feature = "cuda")]
pub mod fast_mmq;
#[cfg(feature = "cuda")]
pub mod fast_mmvq;
#[cfg(feature = "cuda")]
mod ffi;
#[cfg(feature = "metal")]
pub(crate) mod metal_ternary;

use std::{
    borrow::Cow,
    io::{Cursor, Read},
    sync::{atomic::AtomicUsize, Arc, OnceLock},
};

use byteorder::{LittleEndian, ReadBytesExt};
use hanzo_ml::{
    quantized::{ggml_file::qtensor_from_ggml, GgmlDType, QMatMul, QTensor},
    DType, Device, Result, Tensor,
};
use hanzo_nn::Module;

use crate::{
    generate_isq, generate_isq_imatrix,
    utils::{deserialize_tensor, serialize_tensor, version_is_compatible, UQFF_VERSION},
    IsqType, QuantMethod, QuantMethodConfig, QuantizeOntoGuard, QuantizedSerde, QuantizedSerdeType,
};

/// Content-addressed key for a resident GGUF routed-expert bank (`ffn_{gate,up,down}_exps.weight`).
///
/// Keyed by `(digest, dims, dtype, device_key)` so identical quantized expert banks across
/// distinct specialist GGUF checkpoints (e.g. Zen 7 Base + Coder + Cyber on AMD ROCm, Intel
/// Arc/Core Ultra Vulkan, PS5/BC-250 RDNA2 Vulkan, CUDA, Metal, or CPU) share a single resident
/// `Arc<SharedGgufExpertBank>` with 0 duplicate expert VRAM/RAM, while any 1-byte weight
/// difference, shape change, dtype change, or distinct device produces a registry miss.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub struct GgufExpertBankKey {
    pub device_key: String,
    pub dtype: GgmlDType,
    pub dims: Vec<usize>,
    pub digest: [u8; 32],
}

impl GgufExpertBankKey {
    /// Build a content-addressed key from raw quantized GGUF tensor bytes using parallel SIMD
    /// BLAKE3 (`blake3::Hasher::update_rayon`).
    pub fn from_raw_bytes(
        device: &Device,
        dtype: GgmlDType,
        dims: impl Into<Vec<usize>>,
        raw_bytes: &[u8],
    ) -> Self {
        Self {
            device_key: format!("{:?}", device.location()),
            dtype,
            dims: dims.into(),
            digest: blake3_gguf_expert_bank_digest(raw_bytes),
        }
    }
}

/// Hash raw quantized GGUF expert tensor bytes using parallel SIMD BLAKE3 (`update_rayon`)
/// with explicit domain separation and byte-length framing.
pub fn blake3_gguf_expert_bank_digest(raw_bytes: &[u8]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update_rayon(raw_bytes);
    let data_hash = *h.finalize().as_bytes();

    let mut root = blake3::Hasher::new();
    root.update(b"hanzo-gguf-expert-bank-v1");
    root.update(&(raw_bytes.len() as u64).to_le_bytes());
    root.update(&data_hash);
    *root.finalize().as_bytes()
}

/// Shared resident GGUF routed-expert weight bank owned via `Arc` by co-loaded models and tracked
/// weakly (`Weak<SharedGgufExpertBank>`) in the canonical [`crate::ResidentRegistry`].
///
/// Holding both `qtensor` and its pre-built `qmatmul` guarantees:
/// - ROCm/Vulkan/CUDA/Metal native quantized 3D MoE banks keep their resident `QTensor` +
///   `QMatMul` shared with zero duplicate VRAM allocation,
/// - Any dequantized float/fallback `QMatMul` (`Tensor` / `TensorF16`) is also built once and
///   shared across models,
/// - Dropping the last model holding the `Arc<SharedGgufExpertBank>` releases VRAM/RAM
///   immediately and allows automatic dead-`Weak` pruning.
#[derive(Debug)]
pub struct SharedGgufExpertBank {
    qtensor: Arc<QTensor>,
    qmatmul: QMatMul,
}

impl SharedGgufExpertBank {
    /// Wrap a loaded `QTensor` and construct its `QMatMul` once.
    pub fn from_qtensor(qtensor: QTensor) -> Result<Self> {
        let qtensor = Arc::new(qtensor);
        let qmatmul = QMatMul::from_arc(Arc::clone(&qtensor))?;
        Ok(Self { qtensor, qmatmul })
    }

    #[inline]
    pub fn qtensor(&self) -> &Arc<QTensor> {
        &self.qtensor
    }

    #[inline]
    pub fn qmatmul(&self) -> &QMatMul {
        &self.qmatmul
    }

    #[inline]
    pub fn dtype(&self) -> GgmlDType {
        self.qtensor.dtype()
    }

    #[inline]
    pub fn shape(&self) -> &hanzo_ml::Shape {
        self.qtensor.shape()
    }
}

fn gguf_expert_bank_registry(
) -> &'static crate::resident_registry::ResidentRegistry<GgufExpertBankKey, SharedGgufExpertBank> {
    static REGISTRY: OnceLock<
        crate::resident_registry::ResidentRegistry<GgufExpertBankKey, SharedGgufExpertBank>,
    > = OnceLock::new();
    REGISTRY.get_or_init(crate::resident_registry::ResidentRegistry::new)
}

/// Snapshot runtime statistics for the canonical GGUF routed-expert bank resident registry.
pub fn gguf_expert_bank_registry_stats() -> crate::resident_registry::RegistryStats {
    gguf_expert_bank_registry().stats()
}

/// Single-flight lookup-or-load of a content-addressed [`SharedGgufExpertBank`] in the canonical
/// [`crate::ResidentRegistry`].
///
/// On a hit (or concurrent single-flight wait), `loader` is never invoked so zero duplicate device
/// buffers are allocated or uploaded. Returns `(bank, was_shared_hit)`.
pub fn get_or_load_gguf_expert_bank<F>(
    key: GgufExpertBankKey,
    loader: F,
) -> Result<(Arc<SharedGgufExpertBank>, bool)>
where
    F: FnOnce() -> Result<QTensor>,
{
    gguf_expert_bank_registry().get_or_try_init(key, || {
        let qt = loader()?;
        SharedGgufExpertBank::from_qtensor(qt)
    })
}

#[derive(Debug)]
pub struct GgufMatMul {
    pub(crate) w: QMatMul,
    pub(crate) b: Option<Tensor>,
    #[cfg(feature = "metal")]
    pub(crate) metal_ternary: Option<metal_ternary::MetalTernaryWeight>,
    _shared_bank: Option<Arc<SharedGgufExpertBank>>,
}

/// Validate that a UQFF GGUF `weight` payload's byte length matches `dims` and `dtype`
/// before allocating or reinterpreting raw bytes in `qtensor_from_ggml`.
pub(crate) fn validate_uqff_gguf_weight_bytes(
    dtype: GgmlDType,
    dims: &[usize],
    actual_bytes: usize,
) -> Result<()> {
    let overflow = || hanzo_ml::Error::Msg(format!("UQFF GGUF weight shape {dims:?} overflows"));
    let elems = dims
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(overflow)?;
    let block = dtype.block_size();
    if dims.last().is_none_or(|d| !d.is_multiple_of(block)) {
        hanzo_ml::bail!(
            "UQFF GGUF weight shape {dims:?} is not a whole number of {dtype:?} blocks of {block}"
        );
    }
    let expected = (elems / block)
        .checked_mul(dtype.type_size())
        .ok_or_else(overflow)?;
    if actual_bytes != expected {
        hanzo_ml::bail!(
            "UQFF GGUF weight byte length mismatch for {dtype:?} {dims:?}: expected {expected} bytes, got {actual_bytes}"
        );
    }
    Ok(())
}

impl GgufMatMul {
    /// Wrap a resident [`SharedGgufExpertBank`] as a `GgufMatMul` while retaining the strong `Arc`
    /// so the canonical `ResidentRegistry` entry stays live for the lifetime of this layer.
    pub fn from_shared_bank(bank: Arc<SharedGgufExpertBank>) -> Self {
        let w = bank.qmatmul().clone();
        Self {
            w,
            b: None,
            #[cfg(feature = "metal")]
            metal_ternary: None,
            _shared_bank: Some(bank),
        }
    }

    fn from_qtensor_arc(q_weight: Arc<QTensor>, b: Option<Tensor>) -> Result<Self> {
        #[cfg(feature = "metal")]
        if let Some(mt) = metal_ternary::MetalTernaryWeight::try_from_qtensor(&q_weight)? {
            // Release the duplicate GGUF Metal buffer immediately once repacked into our
            // zero-overhead SoA Metal buffers (unless another owner such as `tok_embeddings`
            // shares it, in which case `mt` keeps a handle for `gguf_qtensor()`).
            drop(q_weight);
            let placeholder = QMatMul::Tensor(Tensor::zeros((0,), DType::F32, &Device::Cpu)?);
            return Ok(Self {
                w: placeholder,
                b,
                metal_ternary: Some(mt),
                _shared_bank: None,
            });
        }
        Ok(Self {
            w: QMatMul::from_arc(q_weight)?,
            b,
            #[cfg(feature = "metal")]
            metal_ternary: None,
            _shared_bank: None,
        })
    }

    fn from_qmatmul(w: QMatMul, b: Option<Tensor>) -> Self {
        Self {
            w,
            b,
            #[cfg(feature = "metal")]
            metal_ternary: None,
            _shared_bank: None,
        }
    }
    fn add_bias(&self, x: Tensor) -> Result<Tensor> {
        if let Some(ref b) = self.b {
            // GGUF biases dequantize to F32; the single-dtype (bf16/f16) residual feeds a matching
            // activation, so cast the bias to it rather than fail the strict broadcast_add.
            if b.dtype() == x.dtype() {
                x.broadcast_add(b)
            } else {
                x.broadcast_add(&b.to_dtype(x.dtype())?)
            }
        } else {
            Ok(x)
        }
    }

    #[cfg(feature = "cuda")]
    fn uses_fast_mmvq(&self) -> bool {
        matches!(
            &self.w,
            QMatMul::QTensor(q) if q.device().is_cuda() && fast_mmvq::supports(q.dtype())
        )
    }

    #[cfg(feature = "cuda")]
    fn uses_native_cuda_iquant(&self) -> bool {
        matches!(
            &self.w,
            QMatMul::QTensor(q)
                if q.device().is_cuda()
                    && matches!(
                        q.dtype(),
                        GgmlDType::PQ2_0
                            | GgmlDType::PTQ1_0
                            | GgmlDType::Q1_0
                            | GgmlDType::Q2_0
                            | GgmlDType::TQ1_0
                            | GgmlDType::TQ2_0
                            | GgmlDType::IQ2_XXS
                            | GgmlDType::IQ2_XS
                            | GgmlDType::IQ2_S
                            | GgmlDType::IQ3_XXS
                            | GgmlDType::IQ3_S
                            | GgmlDType::IQ1_S
                            | GgmlDType::IQ1_M
                            | GgmlDType::IQ4_XS
                    )
        )
    }

    /// True when weights are held in the ROCm native-quant path (`QMatMul::RocmQuant`), whose
    /// matmul/matvec kernels consume the activation in its native float dtype. Used to skip the
    /// F32 activation round-trip in `forward` / `forward_raw`.
    #[cfg(feature = "rocm")]
    fn uses_rocm_quant(&self) -> bool {
        matches!(&self.w, QMatMul::RocmQuant { .. })
    }

    #[cfg(feature = "cuda")]
    fn try_fast_forward(&self, a: &Tensor) -> Result<Option<Tensor>> {
        if !self.uses_fast_mmvq() || !matches!(a.dtype(), DType::BF16 | DType::F16 | DType::F32) {
            return Ok(None);
        }

        let flat_batch = a.dims()[..a.dims().len().saturating_sub(1)]
            .iter()
            .product::<usize>();

        let QMatMul::QTensor(q) = &self.w else {
            unreachable!("uses_fast_mmvq() requires QTensor weights")
        };

        let mmvq_cap = fast_mmvq::mmvq_max_batch();

        // Batch 1..=mmvq_cap: use MMVQ (decode kernel)
        if mmvq_cap > 0 && (1..=mmvq_cap).contains(&flat_batch) {
            return Ok(Some(fast_mmvq::plain(q, a)?));
        }

        // Batch > mmvq_cap: use MMQ (prompt kernel)
        if flat_batch > mmvq_cap {
            return Ok(Some(fast_mmq::plain(q, a)?));
        }

        Ok(None)
    }

    /// Metal bf16-native fast path: a bf16 activation against a K-quant weight that has a bf16-native
    /// kernel (Q4_K/Q6_K) is fed straight through, so the projection skips the bf16->f32->bf16
    /// round-trip the f32 fallback wraps around it. Decode (single row) rides the bf16 matvec, prefill
    /// (multi row) the bf16 mm -- both accumulate in f32 and round the result to bf16, matching the
    /// fallback bit-for-bit (the fallback rounds via `to_dtype(original_dtype)`, the kernel via its
    /// bf16 store). Every other dtype returns None and takes the f32 path.
    #[cfg(feature = "metal")]
    fn try_metal_bf16(&self, a: &Tensor) -> Result<Option<Tensor>> {
        // Opt-out kill switch for the bf16-native path (read once). The path is proven bit-identical
        // to the f32 fallback, so this exists only as an ops safety valve / A-B measurement toggle.
        use std::sync::OnceLock;
        static DISABLED: OnceLock<bool> = OnceLock::new();
        if *DISABLED.get_or_init(|| match std::env::var("ENGINE_NO_BF16_QMM") {
            Ok(v) => v != "0" && v != "false" && !v.is_empty(),
            Err(std::env::VarError::NotPresent) => std::env::var("HANZO_NO_BF16_QMM")
                .is_ok_and(|v| v != "0" && v != "false" && !v.is_empty()),
            Err(_) => false,
        }) {
            return Ok(None);
        }
        let QMatMul::QTensor(q) = &self.w else {
            return Ok(None);
        };
        // A bias would be added in bf16 here vs f32 in the fallback; keep the path bit-identical by
        // reserving it for the bias-free projections (Qwen3 uses QK-norm, no qkv bias).
        if self.b.is_some() || !q.device().is_metal() || a.dtype() != DType::BF16 {
            return Ok(None);
        }
        if !matches!(
            q.dtype(),
            GgmlDType::Q4K
                | GgmlDType::Q6K
                | GgmlDType::PQ2_0
                | GgmlDType::PTQ1_0
                | GgmlDType::Q1_0
                | GgmlDType::Q2_0
        ) {
            return Ok(None);
        }
        Ok(Some(self.w.forward(a)?))
    }
}

impl QuantMethod for GgufMatMul {
    fn new(method: QuantMethodConfig) -> Result<Self>
    where
        Self: Sized,
    {
        match method {
            QuantMethodConfig::Gguf { q_weight, b } => Self::from_qtensor_arc(q_weight, b),
            QuantMethodConfig::GptqAwq { .. }
            | QuantMethodConfig::Unquantized(_)
            | QuantMethodConfig::Hqq { .. }
            | QuantMethodConfig::Dummy
            | QuantMethodConfig::FP8 { .. }
            | QuantMethodConfig::Bnb { .. }
            | QuantMethodConfig::BlockwiseFP8 { .. }
            | QuantMethodConfig::PerTensorFP8 { .. }
            | QuantMethodConfig::Afq { .. }
            | QuantMethodConfig::MXFP4 { .. }
            | QuantMethodConfig::NVFP4 { .. } => unreachable!(),
        }
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        #[cfg(feature = "metal")]
        if let Some(ref mt) = self.metal_ternary {
            return mt.dequantize_f32();
        }
        self.w.dequantize_f16()?.to_dtype(DType::F32)
    }

    fn gguf_qtensor(&self) -> Option<Arc<QTensor>> {
        if self.b.is_some() {
            return None;
        }
        #[cfg(feature = "metal")]
        if let Some(ref mt) = self.metal_ternary {
            return mt.shared_qtensor();
        }
        match &self.w {
            QMatMul::QTensor(qt) => Some(qt.clone()),
            _ => None,
        }
    }

    /// The default `QuantMethod::forward` casts the activation to `quantized_act_type()` (F32 here)
    /// and back around `forward_raw` -- the bf16<->f32 round-trip that dominates the measured decode
    /// glue. Override it so a bf16 activation against a bf16-native K-quant weight skips that
    /// round-trip (decode and prefill alike); every other case defers to the default cast path.
    fn forward(&self, a: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "metal")]
        {
            if let Some(ref mt) = self.metal_ternary {
                return self.add_bias(mt.forward(a)?);
            }
            if let Some(out) = self.try_metal_bf16(a)? {
                return self.add_bias(out);
            }
        }
        if let Some(t) = self.quantized_act_type() {
            let original_ty = a.dtype();
            self.forward_raw(&a.to_dtype(t)?)?.to_dtype(original_ty)
        } else {
            self.forward_raw(a)
        }
    }

    fn forward_raw(&self, a: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "metal")]
        if let Some(ref mt) = self.metal_ternary {
            return self.add_bias(mt.forward(a)?);
        }
        #[cfg(feature = "cuda")]
        {
            if let Some(out) = self.try_fast_forward(a)? {
                return self.add_bias(out);
            }
            if self.uses_native_cuda_iquant()
                && matches!(a.dtype(), DType::BF16 | DType::F16 | DType::F32)
            {
                let original_dtype = a.dtype();
                let x = self.w.forward(a)?;
                let x = if x.dtype() == original_dtype {
                    x
                } else {
                    x.to_dtype(original_dtype)?
                };
                return self.add_bias(x);
            }
        }

        // The ROCm RocmQuant matmul handles bf16/f16/f32 activations natively (it casts to the
        // dtype its kernels need in-kernel), so feed the activation straight through -- the
        // BF16->F32->...->BF16 round-trip here was pure overhead on the launch-bound decode.
        // The Q8_0 decode/prefill arms already return the input dtype; defensively restore it for
        // the non-Q8_0 fallback (which returns f16) so downstream residual math stays consistent.
        #[cfg(feature = "rocm")]
        if self.uses_rocm_quant() {
            let original_dtype = a.dtype();
            let x = self.w.forward(a)?;
            let x = if x.dtype() == original_dtype {
                x
            } else {
                x.to_dtype(original_dtype)?
            };
            return self.add_bias(x);
        }

        // Fallback: Hanzo QMatMul requires a contiguous F32 input
        let original_dtype = a.dtype();
        let a_f32 = if original_dtype == DType::F32 {
            a.contiguous()?
        } else {
            a.to_dtype(DType::F32)?
        };
        let x = self.w.forward(&a_f32)?;
        let x = if original_dtype == DType::F32 {
            x
        } else {
            x.to_dtype(original_dtype)?
        };
        self.add_bias(x)
    }

    /// Compute matmul of `self` and `a`. `self` should contain the weights.
    ///
    /// If `a` is (n_tokens, 1, cols), `self` weights are (n_experts, rows, cols),
    /// then the indices are (n_tokens, n_experts_per_tok).
    fn gather_forward_raw(&self, x: &Tensor, indices: &Tensor) -> Result<Tensor> {
        // Use indexed_moe_forward for efficient indexed matmul
        // Expected shapes:
        // - x: (n_tokens, 1, hidden_dim) or (n_tokens, n_experts_per_tok, hidden_dim)
        // - indices: (n_tokens, n_experts_per_tok)
        // - weights (self): (n_experts, out_features, in_features)
        #[cfg(feature = "cuda")]
        let res = if x.device().is_cuda() {
            cuda::qmatmul_indexed_moe_forward(&self.w, x, indices)?
        } else {
            cpu::cpu_indexed_moe_forward(&self.w, x, indices)?
        };

        // For CPU and Metal: use dequantize-then-matmul approach
        #[cfg(not(feature = "cuda"))]
        let res = cpu::cpu_indexed_moe_forward(&self.w, x, indices)?;

        self.add_bias(res)
    }

    #[cfg(feature = "cuda")]
    fn get_qtensor(&self) -> Option<&hanzo_ml::quantized::QTensor> {
        match &self.w {
            hanzo_ml::quantized::QMatMul::QTensor(qt) => Some(qt),
            _ => None,
        }
    }

    fn supports_shared_iq_q8(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            return self.uses_native_cuda_iquant();
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    fn forward_iq_q8_dtype(
        &self,
        q8: &hanzo_ml::quantized::IqQ8Activation,
        out_dtype: DType,
    ) -> Result<Tensor> {
        let out = self.w.forward_iq_q8_dtype(q8, out_dtype)?;
        self.add_bias(out)
    }

    fn quantized_act_type(&self) -> Option<DType> {
        #[cfg(feature = "metal")]
        if self.metal_ternary.is_some() {
            return None;
        }
        #[cfg(feature = "cuda")]
        {
            if self.uses_fast_mmvq() || self.uses_native_cuda_iquant() {
                return None;
            }
        }
        // The ROCm RocmQuant path consumes the activation in its native float dtype (the on-GPU
        // quant matvec/gemm cast to f16/bf16 in-kernel as needed). Returning None here skips the
        // outer BF16->F32 + F32->BF16 cast launches around `forward`, which dominate decode.
        #[cfg(feature = "rocm")]
        {
            if self.uses_rocm_quant() {
                return None;
            }
        }
        Some(DType::F32)
    }

    fn has_bias(&self) -> bool {
        self.b.is_some()
    }

    fn add_delta_w(&self, delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        #[cfg(feature = "metal")]
        if let Some(ref mt) = self.metal_ternary {
            let wd = mt.dequantize_f32()?;
            let qt = Arc::new(QTensor::quantize(&(wd + delta)?, mt.dtype())?);
            return Ok(Arc::new(Self::from_qtensor_arc(qt, self.b.clone())?));
        }
        match &self.w {
            QMatMul::Tensor(w) => Ok(Arc::new(Self::from_qmatmul(
                QMatMul::Tensor((w + delta)?),
                self.b.clone(),
            ))),
            QMatMul::TensorF16(w) => Ok(Arc::new(Self::from_qmatmul(
                QMatMul::TensorF16((w + delta)?),
                self.b.clone(),
            ))),
            QMatMul::QTensor(w) => {
                let (w, dtype) = (w.dequantize(&w.device())?, w.dtype());
                let w = QMatMul::QTensor(std::sync::Arc::new(
                    hanzo_ml::quantized::QTensor::quantize(&(w + delta)?, dtype)?,
                ));
                Ok(Arc::new(Self::from_qmatmul(w, self.b.clone())))
            }
            #[cfg(feature = "rocm")]
            QMatMul::RocmQuant { qtensor, .. } => {
                let (wd, dtype) = (qtensor.dequantize(&qtensor.device())?, qtensor.dtype());
                let w = QMatMul::from_qtensor(hanzo_ml::quantized::QTensor::quantize(
                    &(wd + delta)?,
                    dtype,
                )?)?;
                Ok(Arc::new(Self::from_qmatmul(w, self.b.clone())))
            }
            #[cfg(feature = "vulkan")]
            QMatMul::VulkanQuant { qtensor, .. } => {
                let (wd, dtype) = (qtensor.dequantize(&qtensor.device())?, qtensor.dtype());
                let w = QMatMul::from_qtensor(hanzo_ml::quantized::QTensor::quantize(
                    &(wd + delta)?,
                    dtype,
                )?)?;
                Ok(Arc::new(Self::from_qmatmul(w, self.b.clone())))
            }
            #[cfg(feature = "wgpu")]
            QMatMul::WgpuQuant { qtensor, .. } => {
                let (wd, dtype) = (qtensor.dequantize(&qtensor.device())?, qtensor.dtype());
                let w = QMatMul::from_qtensor(hanzo_ml::quantized::QTensor::quantize(
                    &(wd + delta)?,
                    dtype,
                )?)?;
                Ok(Arc::new(Self::from_qmatmul(w, self.b.clone())))
            }
        }
    }

    fn dtype_and_device(&self) -> (DType, hanzo_ml::Device) {
        #[cfg(feature = "metal")]
        if let Some(ref mt) = self.metal_ternary {
            return (DType::F32, mt.device());
        }
        match &self.w {
            QMatMul::QTensor(q) => (DType::F32, q.device()),
            #[cfg(feature = "rocm")]
            QMatMul::RocmQuant { qtensor, .. } => (DType::F32, qtensor.device()),
            #[cfg(feature = "vulkan")]
            QMatMul::VulkanQuant { qtensor, .. } => (DType::F32, qtensor.device()),
            #[cfg(feature = "wgpu")]
            QMatMul::WgpuQuant { qtensor, .. } => (DType::F32, qtensor.device()),
            QMatMul::Tensor(t) | QMatMul::TensorF16(t) => (t.dtype(), t.device().clone()),
        }
    }

    fn apply_isq(
        self: Arc<Self>,
        dtype: Option<IsqType>,
        device: Device,
        n_quantized: &AtomicUsize,
        imatrix_weight: Option<Vec<f32>>,
        guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        if let Some(dtype) = dtype {
            let deq_w = || -> Result<Tensor> {
                #[cfg(feature = "metal")]
                if let Some(ref mt) = self.metal_ternary {
                    return mt.dequantize_f32();
                }
                match &self.w {
                    QMatMul::QTensor(q) => q.dequantize(&q.device()),
                    #[cfg(feature = "rocm")]
                    QMatMul::RocmQuant { qtensor, .. } => qtensor.dequantize(&qtensor.device()),
                    #[cfg(feature = "vulkan")]
                    QMatMul::VulkanQuant { qtensor, .. } => qtensor.dequantize(&qtensor.device()),
                    #[cfg(feature = "wgpu")]
                    QMatMul::WgpuQuant { qtensor, .. } => qtensor.dequantize(&qtensor.device()),
                    QMatMul::TensorF16(t) | QMatMul::Tensor(t) => Ok(t.clone()),
                }
            };
            // F8Q8 is not a GgmlDType, so intercept before try_into()
            if dtype == IsqType::F8Q8 {
                let t = deq_w()?.to_device(&device)?;
                n_quantized.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Ok(Arc::new(crate::F8Q8Linear::from_weight(
                    &t,
                    self.b.clone(),
                )?));
            }
            let t = deq_w()?;
            let dtype = dtype.try_into()?;
            let res = if let Some(imatrix_weight) = imatrix_weight {
                generate_isq_imatrix!(t, imatrix_weight, device, dtype, n_quantized, guard)
            } else {
                generate_isq!(t, device, dtype, n_quantized, guard)
            };
            Ok(Arc::new(GgufMatMul::new(QuantMethodConfig::Gguf {
                q_weight: res,
                b: self.b.clone(),
            })?))
        } else {
            #[cfg(feature = "metal")]
            if let Some(ref mt) = self.metal_ternary {
                let qt = Arc::new(QTensor::quantize(
                    &mt.dequantize_f32()?.to_device(&device)?,
                    mt.dtype(),
                )?);
                let b = match &self.b {
                    Some(b) => Some(b.to_device(&device)?),
                    None => None,
                };
                return Ok(Arc::new(Self::from_qtensor_arc(qt, b)?));
            }
            let w =
                match &self.w {
                    QMatMul::QTensor(q) => QMatMul::QTensor(Arc::new(QTensor::quantize(
                        &q.dequantize(&device)?,
                        q.dtype(),
                    )?)),
                    #[cfg(feature = "rocm")]
                    QMatMul::RocmQuant { qtensor, .. } => QMatMul::from_qtensor(
                        QTensor::quantize(&qtensor.dequantize(&device)?, qtensor.dtype())?,
                    )?,
                    #[cfg(feature = "vulkan")]
                    QMatMul::VulkanQuant { qtensor, .. } => QMatMul::from_qtensor(
                        QTensor::quantize(&qtensor.dequantize(&device)?, qtensor.dtype())?,
                    )?,
                    #[cfg(feature = "wgpu")]
                    QMatMul::WgpuQuant { qtensor, .. } => QMatMul::from_qtensor(
                        QTensor::quantize(&qtensor.dequantize(&device)?, qtensor.dtype())?,
                    )?,
                    QMatMul::Tensor(t) => QMatMul::Tensor(t.to_device(&device)?),
                    QMatMul::TensorF16(t) => QMatMul::TensorF16(t.to_device(&device)?),
                };
            let b = if let Some(b) = &self.b {
                Some(b.to_device(&device)?)
            } else {
                None
            };
            Ok(Arc::new(Self::from_qmatmul(w, b)))
        }
    }
}

// Serialization structure:
//
// -----------------------
// UQFF version, u32, little endian
// -----------------------
// ISQ type (0 for GGUF), u8, little endian
// -----------------------
// Tensor data length in bytes, u32, little endian
// -----------------------
// Whether bias data is included, u8 boolean
// -----------------------
// Quantized dtype, u32, little endian
// -----------------------
// Num shape dims, u32, little endian
// -----------------------
// ...
// Array (in original order): quantized weight shape dims, u32, little endian
// ...
// -----------------------
// ...
// Array: quantized weight data, u8s
// ...
// -----------------------
// [OPTIONAL] Bias tensor data generated by `serialize_tensor`. Refer to its docs for layout.
// -----------------------

impl QuantizedSerde for GgufMatMul {
    fn isq_serde_supported(&self) -> bool {
        true
    }
    fn name(&self) -> &'static str {
        "gguf"
    }
    fn serialize(&self) -> Result<Cow<'_, [u8]>> {
        self.serialize_with_bias(self.b.clone())
    }
    fn serialize_with_bias(&self, bias: Option<Tensor>) -> Result<Cow<'_, [u8]>> {
        // VulkanQuant / WgpuQuant / MetalTernary carry the same quantized tensor bytes.
        let serialized_parts: Option<(Vec<u8>, Vec<usize>, u32)> = {
            #[cfg(feature = "metal")]
            let mt_parts = self.metal_ternary.as_ref().map(|mt| -> Result<_> {
                let (n, k) = mt.shape();
                Ok((mt.to_gguf_bytes()?, vec![n, k], mt.dtype().to_u32()))
            });
            #[cfg(not(feature = "metal"))]
            let mt_parts: Option<Result<(Vec<u8>, Vec<usize>, u32)>> = None;

            if let Some(parts) = mt_parts {
                Some(parts?)
            } else {
                let qw_opt = match &self.w {
                    QMatMul::QTensor(qw) => Some(qw),
                    #[cfg(feature = "vulkan")]
                    QMatMul::VulkanQuant { qtensor, .. } => Some(qtensor),
                    #[cfg(feature = "wgpu")]
                    QMatMul::WgpuQuant { qtensor, .. } => Some(qtensor),
                    #[cfg(feature = "rocm")]
                    QMatMul::RocmQuant { qtensor, .. } => Some(qtensor),
                    _ => None,
                };
                match qw_opt {
                    Some(qw) => Some((
                        qw.data()?.to_vec(),
                        qw.shape().dims().to_vec(),
                        qw.dtype().to_u32(),
                    )),
                    None => None,
                }
            }
        };
        let mut buffer = if let Some((w, w_shape, dtype)) = serialized_parts {
            {
                let mut buffer = Vec::new();

                // Version is always first!
                buffer.extend(&UQFF_VERSION.to_le_bytes());

                // ISQ type for GGUF is 0
                buffer.push(QuantizedSerdeType::Gguf as u8);

                // Length
                buffer.extend(&(w.len() as u32).to_le_bytes());

                // Has bias
                buffer.push(bias.is_some() as u8);

                // Dtype (u32)
                buffer.extend(&dtype.to_le_bytes());

                // Shape
                buffer.extend((w_shape.len() as u32).to_le_bytes());
                for dim in w_shape {
                    buffer.extend((dim as u32).to_le_bytes());
                }

                // Quantized W Vec<u8> (just append it)
                buffer.extend(&w);

                buffer
            }
        } else {
            hanzo_ml::bail!("Cannot serialize non-quantized")
        };

        if let Some(b) = bias.as_ref() {
            serialize_tensor(&mut buffer, b)?;
        }

        Ok(Cow::from(buffer))
    }

    fn deserialize(
        data: Cow<[u8]>,
        device: &Device,
        _comm: &Arc<crate::Comm>,
        guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        let mut buffer = Cursor::new(data);

        let version = buffer.read_u32::<LittleEndian>()?;
        if let Err(e) = version_is_compatible(version) {
            return Err(hanzo_ml::Error::wrap(e));
        }

        let isq_type = buffer.read_u8()? as usize;
        if isq_type != QuantizedSerdeType::Gguf as usize {
            hanzo_ml::bail!(
                "ISQ type ({isq_type}) doesn't match expected type {}",
                QuantizedSerdeType::Gguf as usize
            );
        }

        let data_len = buffer.read_u32::<LittleEndian>()? as usize;

        let has_bias = buffer.read_u8()? != 0;

        let dtype = buffer.read_u32::<LittleEndian>()?;
        // `from_u32` is the inverse of the id `serialize` writes; both read
        // hanzo-ml's one `for_each_quant!` table.
        let dtype = GgmlDType::from_u32(dtype)?;

        let n_dims = buffer.read_u32::<LittleEndian>()? as usize;

        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(buffer.read_u32::<LittleEndian>()? as usize)
        }
        validate_uqff_gguf_weight_bytes(dtype, &dims, data_len)?;

        let mut tensor_data = vec![0; data_len];
        buffer.read_exact(&mut tensor_data)?;

        let _acquired_load_guard = guard.acquire(device);
        // If we have bias
        let b = if has_bias {
            Some(deserialize_tensor(&mut buffer, device)?)
        } else {
            None
        };

        let w = qtensor_from_ggml(dtype, &tensor_data, dims, device)?;
        // `from_qtensor_arc` keeps Q8_0 weights quantized in VRAM on Vulkan and repacks
        // Metal PQ2_0/PTQ1_0 into zero-overhead SoA buffers.
        Ok(Arc::new(Self::from_qtensor_arc(w.into(), b)?))
    }
    fn deserialize_ext_bias(
        data: Cow<[u8]>,
        device: &Device,
        guard: QuantizeOntoGuard,
    ) -> Result<(Arc<dyn QuantMethod>, Option<Tensor>)> {
        let mut buffer = Cursor::new(data);

        let version = buffer.read_u32::<LittleEndian>()?;
        if let Err(e) = version_is_compatible(version) {
            return Err(hanzo_ml::Error::wrap(e));
        }

        let isq_type = buffer.read_u8()? as usize;
        if isq_type != QuantizedSerdeType::Gguf as usize {
            hanzo_ml::bail!(
                "ISQ type ({isq_type}) doesn't match expected type {}",
                QuantizedSerdeType::Gguf as usize
            );
        }

        let data_len = buffer.read_u32::<LittleEndian>()? as usize;

        let has_bias = buffer.read_u8()? != 0;

        let dtype = buffer.read_u32::<LittleEndian>()?;
        let dtype = GgmlDType::from_u32(dtype)?;

        let n_dims = buffer.read_u32::<LittleEndian>()? as usize;

        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(buffer.read_u32::<LittleEndian>()? as usize)
        }
        validate_uqff_gguf_weight_bytes(dtype, &dims, data_len)?;

        let mut tensor_data = vec![0; data_len];
        buffer.read_exact(&mut tensor_data)?;

        let _acquired_load_guard = guard.acquire(device);
        // If we have bias
        let b = if has_bias {
            Some(deserialize_tensor(&mut buffer, device)?)
        } else {
            None
        };

        let w = qtensor_from_ggml(dtype, &tensor_data, dims, device)?;
        Ok((Arc::new(Self::from_qtensor_arc(w.into(), None)?), b))
    }
}

impl GgufMatMul {
    pub fn get_isq_type_from_uqff(data: Cow<[u8]>) -> Result<IsqType> {
        let mut buffer = Cursor::new(data);

        let version = buffer.read_u32::<LittleEndian>()?;
        if let Err(e) = version_is_compatible(version) {
            return Err(hanzo_ml::Error::wrap(e));
        }

        let isq_type = buffer.read_u8()? as usize;
        if isq_type != QuantizedSerdeType::Gguf as usize {
            hanzo_ml::bail!(
                "ISQ type ({isq_type}) doesn't match expected type {}",
                QuantizedSerdeType::Gguf as usize
            );
        }

        let _ = buffer.read_u32::<LittleEndian>()? as usize;

        let _ = buffer.read_u8()? != 0;

        let dtype = buffer.read_u32::<LittleEndian>()?;
        let dtype = GgmlDType::from_u32(dtype)?;

        IsqType::try_from(dtype)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn gguf_expert_bank_deduplicates_identical_weights_and_misses_on_1_byte_mutation() -> Result<()>
    {
        let dev = Device::Cpu;
        let dims = vec![4usize, 16, 64];
        let elems: usize = dims.iter().product();
        let vals: Vec<f32> = (0..elems)
            .map(|i| (((i * 73 + 19) % 251) as f32 - 125.0) * 0.017)
            .collect();
        let dense = Tensor::from_vec(vals, dims.as_slice(), &dev)?;
        let q = QTensor::quantize(&dense, GgmlDType::Q8_0)?;
        let raw_a = q.data()?.to_vec();
        let raw_b = raw_a.clone();
        let mut raw_mut = raw_a.clone();
        let flip_idx = raw_mut.len() / 2;
        raw_mut[flip_idx] ^= 0x01;

        let key_a = GgufExpertBankKey::from_raw_bytes(&dev, GgmlDType::Q8_0, dims.clone(), &raw_a);
        let key_b = GgufExpertBankKey::from_raw_bytes(&dev, GgmlDType::Q8_0, dims.clone(), &raw_b);
        let key_mut =
            GgufExpertBankKey::from_raw_bytes(&dev, GgmlDType::Q8_0, dims.clone(), &raw_mut);
        let key_diff_dims =
            GgufExpertBankKey::from_raw_bytes(&dev, GgmlDType::Q8_0, vec![4, 32, 32], &raw_a);
        assert_eq!(key_a, key_b);
        assert_ne!(
            key_a.digest, key_mut.digest,
            "1-byte mutation must change parallel SIMD BLAKE3 digest"
        );
        assert_ne!(key_a, key_diff_dims);

        let loader_calls = Arc::new(AtomicUsize::new(0));
        let before = gguf_expert_bank_registry_stats();

        let calls_a = Arc::clone(&loader_calls);
        let (bank_a, hit_a) = get_or_load_gguf_expert_bank(key_a.clone(), || {
            calls_a.fetch_add(1, Ordering::SeqCst);
            qtensor_from_ggml(GgmlDType::Q8_0, &raw_a, dims.clone(), &dev)
        })?;
        assert!(!hit_a, "first checkpoint load must populate registry");
        assert_eq!(loader_calls.load(Ordering::SeqCst), 1);
        let mid = gguf_expert_bank_registry_stats();
        assert!(mid.misses >= before.misses + 1);

        let calls_b = Arc::clone(&loader_calls);
        let (bank_b, hit_b) = get_or_load_gguf_expert_bank(key_b, || {
            calls_b.fetch_add(1, Ordering::SeqCst);
            qtensor_from_ggml(GgmlDType::Q8_0, &raw_b, dims.clone(), &dev)
        })?;
        assert!(hit_b, "identical specialist checkpoint must hit registry");
        assert_eq!(
            loader_calls.load(Ordering::SeqCst),
            1,
            "registry hit must execute zero duplicate allocations"
        );
        assert!(
            Arc::ptr_eq(&bank_a, &bank_b),
            "both checkpoints must share the exact same Arc<SharedGgufExpertBank>"
        );
        assert!(
            Arc::ptr_eq(bank_a.qtensor(), bank_b.qtensor()),
            "both checkpoints must share the exact same Arc<QTensor>"
        );
        let after_hit = gguf_expert_bank_registry_stats();
        assert!(after_hit.hits >= mid.hits + 1);

        let calls_mut = Arc::clone(&loader_calls);
        let (bank_mut, hit_mut) = get_or_load_gguf_expert_bank(key_mut, || {
            calls_mut.fetch_add(1, Ordering::SeqCst);
            qtensor_from_ggml(GgmlDType::Q8_0, &raw_mut, dims.clone(), &dev)
        })?;
        assert!(!hit_mut, "1-byte mutated expert weight must miss registry");
        assert_eq!(loader_calls.load(Ordering::SeqCst), 2);
        assert!(
            !Arc::ptr_eq(&bank_a, &bank_mut),
            "mutated expert weight must not alias original Arc"
        );
        let after_mut = gguf_expert_bank_registry_stats();
        assert!(after_mut.misses >= after_hit.misses + 1);

        // Shape mismatch with identical raw bytes must also miss (zero false aliasing).
        let (bank_dims, hit_dims) = get_or_load_gguf_expert_bank(key_diff_dims, || {
            qtensor_from_ggml(GgmlDType::Q8_0, &raw_a, vec![4, 32, 32], &dev)
        })?;
        assert!(!hit_dims);
        assert!(!Arc::ptr_eq(&bank_a, &bank_dims));

        // Dropping every Arc holding key_a must release the Weak entry cleanly.
        drop(bank_a);
        drop(bank_b);
        drop(bank_mut);
        drop(bank_dims);
        let (_reloaded, hit_after_drop) = get_or_load_gguf_expert_bank(key_a, || {
            qtensor_from_ggml(GgmlDType::Q8_0, &raw_a, dims.clone(), &dev)
        })?;
        assert!(
            !hit_after_drop,
            "dropping all model Arcs must release Weak<SharedGgufExpertBank> immediately"
        );
        Ok(())
    }

    #[test]
    fn uqff_gguf_weight_bytes_rejects_mismatch_and_overflow() {
        let q8_bytes = (64 * 32 / GgmlDType::Q8_0.block_size()) * GgmlDType::Q8_0.type_size();
        assert!(validate_uqff_gguf_weight_bytes(GgmlDType::Q8_0, &[64, 32], q8_bytes).is_ok());
        assert!(validate_uqff_gguf_weight_bytes(GgmlDType::Q8_0, &[64, 32], q8_bytes - 1).is_err());
        assert!(validate_uqff_gguf_weight_bytes(GgmlDType::Q8_0, &[64, 17], q8_bytes).is_err());
        assert!(validate_uqff_gguf_weight_bytes(GgmlDType::Q8_0, &[usize::MAX, 32], 0).is_err());
    }
}
