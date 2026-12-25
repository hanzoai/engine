//! Trainable LoRA linear layer.
//!
//! Base weights are frozen plain [`Tensor`]s (no autograd tracking); the LoRA
//! `A` / `B` factors are tracked tensors sourced from a [`hanzo_nn::VarMap`], so
//! only they receive gradients. Shapes match the engine's inference-side merge
//! (`hanzo_quant::lora::merge_lora_weights`): `A` is `(rank, in)`, `B` is `(out, rank)`,
//! and the delta is `scale * (x·Aᵀ)·Bᵀ` with `scale = alpha / rank`.

use std::sync::Arc;

use hanzo_ml::{CpuStorage, CustomOp1, DType, Layout, Module, Result, Shape, Tensor};
use hanzo_nn::Linear;

use crate::qat::{ste_fake_quantize, QatConfig};

/// Backward-only [`CustomOp1`] for a frozen linear projection `y = x @ Wᵀ (+ b)`.
///
/// Computes ONLY `dx = dy @ W` during `backward()`, skipping `dW = xᵀ @ dy` entirely
/// and never inserting the frozen weight into `GradStore`. This eliminates 16+ GiB of
/// dead weight-gradient allocations and ~2× backward matmul compute per example.
struct FrozenLinearBwd {
    weight: Tensor,
}

impl CustomOp1 for FrozenLinearBwd {
    fn name(&self) -> &'static str {
        "hanzo-train-frozen-linear"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        hanzo_ml::bail!("FrozenLinear forward runs outside autograd via Tensor::with_bwd")
    }

    fn bwd(&self, _arg: &Tensor, _res: &Tensor, grad_res: &Tensor) -> Result<Option<Tensor>> {
        let w = if self.weight.dtype() != grad_res.dtype() {
            self.weight.to_dtype(grad_res.dtype())?
        } else {
            self.weight.clone()
        };
        let dx = match *grad_res.dims() {
            [b1, b2, m, n] if grad_res.is_contiguous() => grad_res
                .reshape((b1 * b2 * m, n))?
                .matmul(&w)?
                .reshape((b1, b2, m, ()))?,
            [b, m, n] if grad_res.is_contiguous() => grad_res
                .reshape((b * m, n))?
                .matmul(&w)?
                .reshape((b, m, ()))?,
            _ => grad_res.broadcast_matmul(&w)?,
        };
        Ok(Some(dx))
    }
}

/// Frozen linear projection `y = x @ Wᵀ (+ b)` whose backward pass computes ONLY `dx`
/// and never computes or stores `dW`.
#[derive(Clone)]
pub struct FrozenLinear {
    linear: Linear,
    bwd: Arc<Box<dyn CustomOp1 + Send + Sync>>,
}

impl FrozenLinear {
    pub fn new(weight: Tensor, bias: Option<Tensor>) -> Self {
        let weight = weight.detach();
        let bias = bias.map(|b| b.detach());
        let bwd: Arc<Box<dyn CustomOp1 + Send + Sync>> = Arc::new(Box::new(FrozenLinearBwd {
            weight: weight.clone(),
        }));
        Self {
            linear: Linear::new(weight, bias),
            bwd,
        }
    }

    pub fn from_linear(linear: Linear) -> Self {
        Self::new(linear.weight().clone(), linear.bias().cloned())
    }

    pub fn weight(&self) -> &Tensor {
        self.linear.weight()
    }

    pub fn bias(&self) -> Option<&Tensor> {
        self.linear.bias()
    }

    /// Forward completely outside autograd (detached).
    pub fn forward_detached(&self, x: &Tensor) -> Result<Tensor> {
        self.linear.forward(&x.detach())
    }
}

impl Module for FrozenLinear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.linear.forward(&x.detach())?;
        if x.track_op() {
            x.with_bwd(&y, self.bwd.clone())
        } else {
            Ok(y)
        }
    }
}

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
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // Compute the low-rank delta in the adapter's dtype (F32 for optimizer stability
        // and fused GPU AdamW) and cast back to the activation dtype only when mixed-precision.
        let x_dtype = x.dtype();
        let a_dtype = self.a.dtype();
        let x_in = if x_dtype != a_dtype {
            x.to_dtype(a_dtype)?
        } else {
            x.clone()
        };
        // Reuse Linear's batched matmul (handles 2D/3D/4D inputs) for both factors.
        let down = Linear::new(self.a.clone(), None).forward(&x_in)?; // (.., rank)
        let up = Linear::new(self.b.clone(), None).forward(&down)?; // (.., out)
        let scaled = (up * self.scale)?;
        if x_dtype != scaled.dtype() {
            scaled.to_dtype(x_dtype)
        } else {
            Ok(scaled)
        }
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
    base: FrozenLinear,
    delta: Option<LoraDelta>,
    qat: QatConfig,
}

impl LoraLinear {
    pub fn frozen(base: Linear) -> Self {
        Self {
            base: FrozenLinear::from_linear(base),
            delta: None,
            qat: QatConfig::default(),
        }
    }

    pub fn frozen_qat(base: Linear, qat: QatConfig) -> Self {
        Self {
            base: FrozenLinear::from_linear(base),
            delta: None,
            qat,
        }
    }

    pub fn with_delta(base: Linear, delta: LoraDelta) -> Self {
        Self {
            base: FrozenLinear::from_linear(base),
            delta: Some(delta),
            qat: QatConfig::default(),
        }
    }

    pub fn with_delta_qat(base: Linear, delta: LoraDelta, qat: QatConfig) -> Self {
        Self {
            base: FrozenLinear::from_linear(base),
            delta: Some(delta),
            qat,
        }
    }

    /// The adapter factors, if this layer is trainable — used when saving.
    pub fn delta(&self) -> Option<&LoraDelta> {
        self.delta.as_ref()
    }

    /// Forward through ONLY the untouched frozen base weight (LoRA OFF, QAT OFF).
    /// Used as a zero-extra-VRAM self-teacher for BF16-teacher QAT recovery and KL anchoring.
    pub fn forward_base(&self, x: &Tensor) -> Result<Tensor> {
        self.base.forward_detached(x)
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
        // When `self.delta` is `None`, the quantized weight is frozen so use `FrozenLinear`
        // to avoid computing dead `dW` gradients.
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
        if self.delta.is_none() {
            FrozenLinear::new(q_w, self.base.bias().cloned()).forward(x)
        } else {
            Linear::new(q_w, self.base.bias().cloned()).forward(x)
        }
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
    fn frozen_linear_matches_standard_linear_fwd_and_bwd_with_no_weight_grad() {
        use hanzo_ml::{Device, Var};

        let dev = Device::Cpu;
        let max_abs_diff = |a: &Tensor, b: &Tensor| -> f32 {
            (a - b)
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
        };

        // Test both 2D (m, in) and 3D (b, m, in) batched inputs with and without bias.
        for (shape, with_bias) in [
            (vec![3usize, 8], false),
            (vec![3usize, 8], true),
            (vec![2usize, 3, 8], true),
        ] {
            let x_init = Tensor::randn(0f32, 1f32, shape.as_slice(), &dev).unwrap();
            let w_frozen = Tensor::randn(0f32, 0.5f32, (6, 8), &dev).unwrap().detach();
            let bias = with_bias.then(|| Tensor::randn(0f32, 0.2f32, (6,), &dev).unwrap().detach());

            let a_init = Tensor::randn(0f32, 0.3f32, (2, 8), &dev).unwrap();
            let b_init = Tensor::randn(0f32, 0.3f32, (6, 2), &dev).unwrap();
            let grad_weights = Tensor::randn(0f32, 1f32, {
                let mut out_shape = shape.clone();
                *out_shape.last_mut().unwrap() = 6;
                out_shape
            }, &dev)
            .unwrap();

            // Reference path: standard hanzo_nn::Linear + LoraDelta.
            let x_ref = Var::from_tensor(&x_init).unwrap();
            let a_ref = Var::from_tensor(&a_init).unwrap();
            let b_ref = Var::from_tensor(&b_init).unwrap();
            let delta_ref = LoraDelta {
                name: "ref".into(),
                a: a_ref.as_tensor().clone(),
                b: b_ref.as_tensor().clone(),
                scale: 2.0,
                base_frob: 0.0,
            };
            let lin_ref = Linear::new(w_frozen.clone(), bias.clone());
            let y_ref = (lin_ref.forward(x_ref.as_tensor()).unwrap()
                + delta_ref.forward(x_ref.as_tensor()).unwrap())
            .unwrap();
            let loss_ref = (&y_ref * &grad_weights).unwrap().sum_all().unwrap();
            let grads_ref = loss_ref.backward().unwrap();

            // Optimized path: LoraLinear backed by FrozenLinear.
            let x_opt = Var::from_tensor(&x_init).unwrap();
            let a_opt = Var::from_tensor(&a_init).unwrap();
            let b_opt = Var::from_tensor(&b_init).unwrap();
            let delta_opt = LoraDelta {
                name: "opt".into(),
                a: a_opt.as_tensor().clone(),
                b: b_opt.as_tensor().clone(),
                scale: 2.0,
                base_frob: 0.0,
            };
            let lora_opt = LoraLinear::with_delta(
                Linear::new(w_frozen.clone(), bias.clone()),
                delta_opt,
            );
            let y_opt = lora_opt.forward(x_opt.as_tensor()).unwrap();
            let loss_opt = (&y_opt * &grad_weights).unwrap().sum_all().unwrap();
            let grads_opt = loss_opt.backward().unwrap();

            // Forward outputs and gradients on (x, A, B) must match to < 1e-5.
            assert!(
                max_abs_diff(&y_ref, &y_opt) < 1e-5,
                "forward mismatch for shape {shape:?}"
            );
            assert!(
                max_abs_diff(
                    grads_ref.get(x_ref.as_tensor()).unwrap(),
                    grads_opt.get(x_opt.as_tensor()).unwrap(),
                ) < 1e-5,
                "dx mismatch for shape {shape:?}"
            );
            assert!(
                max_abs_diff(
                    grads_ref.get(a_ref.as_tensor()).unwrap(),
                    grads_opt.get(a_opt.as_tensor()).unwrap(),
                ) < 1e-5,
                "dA mismatch for shape {shape:?}"
            );
            assert!(
                max_abs_diff(
                    grads_ref.get(b_ref.as_tensor()).unwrap(),
                    grads_opt.get(b_opt.as_tensor()).unwrap(),
                ) < 1e-5,
                "dB mismatch for shape {shape:?}"
            );

            // Critical memory invariant: FrozenLinear NEVER computes or stores dW!
            assert!(
                grads_opt.get(&w_frozen).is_none(),
                "FrozenLinear must NOT populate GradStore for frozen weight!"
            );
            assert!(
                grads_opt.get(lora_opt.base.weight()).is_none(),
                "FrozenLinear must NOT populate GradStore for internal base weight!"
            );
        }
    }
}
