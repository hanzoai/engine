//! Supervised next-token loss with a per-position mask.

use hanzo_ml::{DType, Result, Tensor, D};

/// Sum of mask-weighted next-token negative log-likelihood.
///
/// - `logits`: `(n, vocab)` raw logits
/// - `targets`: `(n,)` `u32` target token ids
/// - `weights`: `(n,)` loss mask (0 = ignore, 1 = train)
///
/// Returns the scalar `Σ_i weights[i] · -log p(targets[i])` in `F32`. Divide by the total
/// weight to get the mean. Gradients flow to whatever produced `logits`.
pub fn masked_nll_sum(logits: &Tensor, targets: &Tensor, weights: &Tensor) -> Result<Tensor> {
    let logits = if logits.dtype() != DType::F32 {
        logits.to_dtype(DType::F32)?
    } else {
        logits.clone()
    };
    let weights = if weights.dtype() != DType::F32 {
        weights.to_dtype(DType::F32)?
    } else {
        weights.clone()
    };
    let logp = hanzo_nn::ops::log_softmax(&logits, D::Minus1)?;
    let picked = logp.gather(&targets.unsqueeze(1)?, 1)?.squeeze(1)?; // (n,)
    let nll = picked.neg()?;
    (nll * weights)?.sum_all()
}

/// Sum of mask-weighted temperature-scaled forward KL divergence
/// `T² · Σ_i weights[i] · KL(p_teacher(T) || p_student(T))` in `F32`.
///
/// - `student_logits`: `(n, vocab)` raw student logits (differentiable)
/// - `teacher_logits`: `(n, vocab)` raw teacher logits (detached inside this function)
/// - `weights`: `(n,)` loss mask (`0` = ignore, `1` = train)
/// - `temperature`: positive softmax temperature `T` (defaults to `1.0` if `<= 0`)
///
/// Gradients flow ONLY into `student_logits`. Returns `0.0` when `student_logits == teacher_logits`.
pub fn masked_kl_div_sum(
    student_logits: &Tensor,
    teacher_logits: &Tensor,
    weights: &Tensor,
    temperature: f64,
) -> Result<Tensor> {
    let t = if temperature > 0.0 && temperature.is_finite() {
        temperature
    } else {
        1.0
    };
    let s_f32 = if student_logits.dtype() != DType::F32 {
        student_logits.to_dtype(DType::F32)?
    } else {
        student_logits.clone()
    };
    let t_f32 = teacher_logits.detach().to_dtype(DType::F32)?;
    let w_f32 = if weights.dtype() != DType::F32 {
        weights.to_dtype(DType::F32)?
    } else {
        weights.clone()
    };

    let (s_scaled, t_scaled) = if (t - 1.0).abs() > 1e-9 {
        ((s_f32 / t)?, (t_f32 / t)?)
    } else {
        (s_f32, t_f32)
    };

    let teacher_logp = hanzo_nn::ops::log_softmax(&t_scaled, D::Minus1)?.detach();
    let teacher_probs = teacher_logp.exp()?.detach();
    let student_logp = hanzo_nn::ops::log_softmax(&s_scaled, D::Minus1)?;

    // KL(p_t || p_s) = sum_v p_t * (log p_t - log p_s)
    let diff = teacher_logp.broadcast_sub(&student_logp)?;
    let kl_per_pos = (teacher_probs * diff)?.sum(D::Minus1)?; // (n,)
    let weighted = (kl_per_pos * w_f32)?.sum_all()?;
    if (t - 1.0).abs() > 1e-9 {
        weighted * (t * t)
    } else {
        Ok(weighted)
    }
}

/// Combined mask-weighted CE + KL distillation loss sum:
/// `ce_weight · masked_nll_sum + kl_weight · masked_kl_div_sum`.
#[allow(clippy::too_many_arguments)]
pub fn masked_kl_ce_sum(
    student_logits: &Tensor,
    teacher_logits: &Tensor,
    targets: &Tensor,
    weights: &Tensor,
    ce_weight: f64,
    kl_weight: f64,
    temperature: f64,
) -> Result<(Tensor, f32, f32)> {
    let mut total: Option<Tensor> = None;
    let mut ce_val = 0.0f32;
    let mut kl_val = 0.0f32;

    if ce_weight > 0.0 {
        let ce = masked_nll_sum(student_logits, targets, weights)?;
        ce_val = ce.to_dtype(DType::F32)?.to_scalar::<f32>()?;
        let term = if (ce_weight - 1.0).abs() > 1e-9 {
            (ce * ce_weight)?
        } else {
            ce
        };
        total = Some(term);
    }
    if kl_weight > 0.0 {
        let kl = masked_kl_div_sum(student_logits, teacher_logits, weights, temperature)?;
        kl_val = kl.to_dtype(DType::F32)?.to_scalar::<f32>()?;
        let term = if (kl_weight - 1.0).abs() > 1e-9 {
            (kl * kl_weight)?
        } else {
            kl
        };
        total = Some(match total {
            Some(prev) => (prev + term)?,
            None => term,
        });
    }
    let loss = match total {
        Some(t) => t,
        None => Tensor::zeros((), DType::F32, student_logits.device())?,
    };
    Ok((loss, ce_val, kl_val))
}

#[cfg(test)]
mod tests {
    use hanzo_ml::{Device, Tensor, Var};

    #[test]
    fn masked_nll_ignores_zero_weight_positions() {
        let dev = Device::Cpu;
        // 2 positions, vocab 3. Position 0 masked out (weight 0), position 1 trained.
        let logits = Tensor::from_vec(
            vec![0f32, 0f32, 0f32, /* pos1 */ 10f32, 0f32, 0f32],
            (2, 3),
            &dev,
        )
        .unwrap();
        let targets = Tensor::from_vec(vec![2u32, 0u32], (2,), &dev).unwrap();
        let weights = Tensor::from_vec(vec![0f32, 1f32], (2,), &dev).unwrap();
        let loss = super::masked_nll_sum(&logits, &targets, &weights)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        // Only position 1 counts; it strongly predicts token 0 (its target) => small loss.
        assert!(loss < 0.01, "loss={loss}");
    }

    #[test]
    fn masked_kl_is_zero_when_identical_and_differentiable_when_different() {
        let dev = Device::Cpu;
        let t_logits = Tensor::from_vec(
            vec![2.0f32, -1.0, 0.5, -0.5, 3.0, 0.0],
            (2, 3),
            &dev,
        )
        .unwrap();
        let weights = Tensor::from_vec(vec![0.0f32, 1.0f32], (2,), &dev).unwrap();

        let zero = super::masked_kl_div_sum(&t_logits, &t_logits, &weights, 2.0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(zero.abs() < 1e-5, "identical KL should be 0, got {zero}");

        let s_var = Var::from_tensor(
            &Tensor::from_vec(vec![0.0f32, 0.0, 0.0, 1.0, 0.0, -1.0], (2, 3), &dev).unwrap(),
        )
        .unwrap();
        let kl = super::masked_kl_div_sum(s_var.as_tensor(), &t_logits, &weights, 2.0).unwrap();
        let kl_val = kl.to_scalar::<f32>().unwrap();
        assert!(kl_val > 0.1, "divergent KL should be > 0, got {kl_val}");
        let grads = kl.backward().unwrap();
        let gs = grads
            .get(s_var.as_tensor())
            .expect("student logits must receive KL gradient")
            .to_vec2::<f32>()
            .unwrap();
        // Position 0 has weight 0 -> exact zero gradient; position 1 has non-zero gradient.
        assert!(gs[0].iter().all(|&g| g.abs() < 1e-6), "pos0 grad={:?}", gs[0]);
        assert!(gs[1].iter().any(|&g| g.abs() > 1e-3), "pos1 grad={:?}", gs[1]);
    }
}
