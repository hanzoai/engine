//! Trainable LoRA linear layer.
//!
//! Base weights are frozen plain [`Tensor`]s (no autograd tracking); the LoRA
//! `A` / `B` factors are tracked tensors sourced from a [`hanzo_nn::VarMap`], so
//! only they receive gradients. Shapes match the engine's inference-side merge
//! (`hanzo_quant::lora::merge_lora_weights`): `A` is `(rank, in)`, `B` is `(out, rank)`,
//! and the delta is `scale * (x·Aᵀ)·Bᵀ` with `scale = alpha / rank`.

use hanzo_ml::{DType, Module, Result, Tensor};
use hanzo_nn::Linear;

use crate::qat::{ste_fake_quantize, QatConfig};

/// The trainable low-rank factors attached to a projection.
#[derive(Clone)]
pub struct LoraDelta {
    /// Fully-qualified base name of the adapted module, e.g.
    /// `model.layers.0.self_attn.q_proj`. Used to name the saved adapter tensors.
    pub name: String,
    /// `A`: `(rank, in_dim)`, tracked.
    pub a: Tensor,
    /// `B`: `(out_dim, rank)`, tracked.
    pub b: Tensor,
    pub scale: f64,
    /// Frobenius norm `||W_base||_F` cached when Frobenius trust-region PGD is active (`0.0` if unused).
    pub base_frob: f64,
}

impl LoraDelta {
    fn forward_with_factors(&self, x: &Tensor, a: Tensor, b: Tensor) -> Result<Tensor> {
        // Compute the low-rank delta in the adapter's dtype (F32 for optimizer stability
        // and fused GPU AdamW) and cast back to the activation dtype only when mixed-precision.
        let x_dtype = x.dtype();
        let a_dtype = a.dtype();
        let x_in = if x_dtype != a_dtype {
            x.to_dtype(a_dtype)?
        } else {
            x.clone()
        };
        // Reuse Linear's batched matmul (handles 2D/3D/4D inputs) for both factors.
        let down = Linear::new(a, None).forward(&x_in)?; // (.., rank)
        let up = Linear::new(b, None).forward(&down)?; // (.., out)
        let scaled = (up * self.scale)?;
        if x_dtype != scaled.dtype() {
            scaled.to_dtype(x_dtype)
        } else {
            Ok(scaled)
        }
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_with_factors(x, self.a.clone(), self.b.clone())
    }

    /// Inference-only forward with detached LoRA factors (builds zero autograd nodes).
    fn forward_detached(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_with_factors(x, self.a.detach(), self.b.detach())
    }

    /// Dense weight delta `scale * (B @ A)` in `F32`, differentiating through both `A` and `B`.
    fn dense_delta_f32(&self) -> Result<Tensor> {
        let a = if self.a.dtype() != DType::F32 {
            self.a.to_dtype(DType::F32)?
        } else {
            self.a.clone()
        };
        let b = if self.b.dtype() != DType::F32 {
            self.b.to_dtype(DType::F32)?
        } else {
            self.b.clone()
        };
        b.matmul(&a)? * self.scale
    }
}

/// A linear projection with a frozen base weight, optional trainable LoRA delta, and optional STE QAT.
#[derive(Clone)]
pub struct LoraLinear {
    base: Linear,
    delta: Option<LoraDelta>,
    qat: QatConfig,
}

impl LoraLinear {
    pub fn frozen(base: Linear) -> Self {
        Self {
            base,
            delta: None,
            qat: QatConfig::default(),
        }
    }

    pub fn frozen_qat(base: Linear, qat: QatConfig) -> Self {
        Self {
            base,
            delta: None,
            qat,
        }
    }

    pub fn with_delta(base: Linear, delta: LoraDelta) -> Self {
        Self {
            base,
            delta: Some(delta),
            qat: QatConfig::default(),
        }
    }

    pub fn with_delta_qat(base: Linear, delta: LoraDelta, qat: QatConfig) -> Self {
        Self {
            base,
            delta: Some(delta),
            qat,
        }
    }

    /// The frozen projection under the adapter.
    pub fn base(&self) -> &Linear {
        &self.base
    }

    /// The same adapter on another frozen projection.
    pub(crate) fn with_base(&self, base: Linear) -> Self {
        Self {
            base,
            ..self.clone()
        }
    }

    /// The projection with the adapter added to its weight, detached.
    pub(crate) fn fused(&self) -> Result<Linear> {
        let weight = self.base.weight();
        let weight = match &self.delta {
            None => weight.clone(),
            Some(delta) => (weight.to_dtype(DType::F32)? + delta.dense_delta_f32()?.detach())?
                .to_dtype(weight.dtype())?,
        };
        Ok(Linear::new(weight, self.base.bias().cloned()))
    }

    /// The adapter factors, if this layer is trainable — used when saving.
    pub fn delta(&self) -> Option<&LoraDelta> {
        self.delta.as_ref()
    }

    /// Forward through ONLY the untouched frozen base weight (LoRA OFF, QAT OFF).
    /// Used as a zero-extra-VRAM self-teacher for BF16-teacher QAT recovery and KL anchoring.
    pub fn forward_base(&self, x: &Tensor) -> Result<Tensor> {
        self.base.forward(x)
    }

    /// Inference-only forward with detached LoRA factors (zero autograd overhead).
    /// Applies detached STE fake quantization when QAT is enabled for exact parity with [`Self::forward`].
    pub fn forward_detached(&self, x: &Tensor) -> Result<Tensor> {
        if !self.qat.mode.is_enabled() {
            let out = self.base.forward(x)?;
            return match &self.delta {
                None => Ok(out),
                Some(delta) => out + delta.forward_detached(x)?,
            };
        }

        let x_dtype = x.dtype();
        let base_w = self.base.weight().detach().to_dtype(DType::F32)?;
        let eff_w = match &self.delta {
            None => base_w,
            Some(delta) => (base_w + delta.dense_delta_f32()?.detach())?,
        };
        let q_w =
            ste_fake_quantize(&eff_w, self.qat.mode, self.qat.effective_group_size())?.detach();
        let q_w = if q_w.dtype() != x_dtype {
            q_w.to_dtype(x_dtype)?
        } else {
            q_w
        };
        Linear::new(q_w, self.base.bias().cloned()).forward(x)
    }
}

impl Module for LoraLinear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if !self.qat.mode.is_enabled() {
            let out = self.base.forward(x)?;
            return match &self.delta {
                None => Ok(out),
                Some(delta) => out + delta.forward(x)?,
            };
        }

        // STE QAT path: materialize effective weight `W_base + s * (B @ A)` in F32,
        // apply straight-through fake quantization (`PTQ1_0`, `AFQ2`, or `Int4`),
        // and run Linear so exact STE gradients flow to `A` and `B`.
        let x_dtype = x.dtype();
        let base_w = self.base.weight().detach().to_dtype(DType::F32)?;
        let eff_w = match &self.delta {
            None => base_w,
            Some(delta) => (base_w + delta.dense_delta_f32()?)?,
        };
        let q_w = ste_fake_quantize(&eff_w, self.qat.mode, self.qat.effective_group_size())?;
        let q_w = if q_w.dtype() != x_dtype {
            q_w.to_dtype(x_dtype)?
        } else {
            q_w
        };
        Linear::new(q_w, self.base.bias().cloned()).forward(x)
    }
}

/// LoRA factor shapes for a projection of `in_dim -> out_dim` at the given rank.
/// Returns `(A_shape, B_shape)` = `((rank, in_dim), (out_dim, rank))`.
pub fn lora_shapes(rank: usize, in_dim: usize, out_dim: usize) -> ((usize, usize), (usize, usize)) {
    ((rank, in_dim), (out_dim, rank))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_match_engine_merge_convention() {
        // in=8, out=4, rank=2  ->  A=(2,8), B=(4,2); B·A = (4,8) = weight delta.
        let (a, b) = lora_shapes(2, 8, 4);
        assert_eq!(a, (2, 8));
        assert_eq!(b, (4, 2));
        // B(out,rank) · A(rank,in) is conformable and yields (out,in).
        assert_eq!(b.1, a.0);
        assert_eq!((b.0, a.1), (4, 8));
    }

    #[test]
    fn zero_b_gives_zero_delta() {
        use hanzo_ml::{Device, Var};
        let dev = Device::Cpu;
        // A random, B = 0  =>  initial delta must be exactly zero (base preserved).
        let a = Var::randn(0f32, 1f32, (2, 8), &dev)
            .unwrap()
            .as_tensor()
            .clone();
        let b = Var::zeros((4, 2), hanzo_ml::DType::F32, &dev)
            .unwrap()
            .as_tensor()
            .clone();
        let delta = LoraDelta {
            name: "t".into(),
            a,
            b,
            scale: 4.0,
            base_frob: 0.0,
        };
        let x = Tensor::randn(0f32, 1f32, (3, 8), &dev).unwrap();
        let out = delta.forward(&x).unwrap();
        let hi = out.max_all().unwrap().to_scalar::<f32>().unwrap();
        let lo = out.min_all().unwrap().to_scalar::<f32>().unwrap();
        assert_eq!((hi, lo), (0.0, 0.0));
    }

    #[test]
    fn forward_detached_matches_forward_under_ste_qat() {
        use crate::qat::QatMode;
        use hanzo_ml::{Device, Var};
        let dev = Device::Cpu;
        let base_w = Tensor::randn(0f32, 0.5f32, (8, 32), &dev).unwrap();
        let a = Var::randn(0f32, 0.2f32, (4, 32), &dev)
            .unwrap()
            .as_tensor()
            .clone();
        let b = Var::randn(0f32, 0.2f32, (8, 4), &dev)
            .unwrap()
            .as_tensor()
            .clone();
        let delta = LoraDelta {
            name: "q".into(),
            a,
            b,
            scale: 2.0,
            base_frob: 0.0,
        };
        let qat = QatConfig {
            mode: QatMode::TernaryPtq1,
            group_size: 32,
            max_rel_frob: None,
            adapted_only: false,
        };
        let layer = LoraLinear::with_delta_qat(Linear::new(base_w, None), delta, qat);
        let x = Tensor::randn(0f32, 1f32, (2, 3, 32), &dev).unwrap();
        let y_grad = layer.forward(&x).unwrap();
        let y_det = layer.forward_detached(&x).unwrap();
        let max_diff = (y_grad - y_det)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            max_diff < 1e-6,
            "forward_detached must match forward under STE QAT, got max_diff={max_diff}"
        );
    }
}
