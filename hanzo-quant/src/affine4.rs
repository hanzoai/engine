//! What a 4-bit affine checkpoint does to a weight, as plain tensors: the rounding itself, and noise of
//! its size for training an adapter that has to survive it.

use hanzo_ml::{DType, Result, Tensor, D};

/// `w` rounded to 16 evenly spaced levels between the smallest and the largest value of each group
/// along the last dimension: what a 4-bit checkpoint holds. Any rank; keeps the dtype.
pub fn round(w: &Tensor, group_size: usize) -> Result<Tensor> {
    let rounded = {
        let (wide, low, step) = levels(w, group_size)?;
        let level = wide.broadcast_sub(&low)?.broadcast_div(&step)?.round()?;
        level.broadcast_mul(&step)?.broadcast_add(&low)?
    };
    settle(rounded, w)
}

/// `w` with uniform noise of up to half a level of [`round`]: errors of the same size as a
/// 4-bit checkpoint's, drawn anew at every call.
pub fn noise(w: &Tensor, group_size: usize) -> Result<Tensor> {
    let moved = {
        let (wide, _, step) = levels(w, group_size)?;
        let draw = Tensor::rand(-0.5f32, 0.5f32, wide.shape(), w.device())?;
        (wide + draw.broadcast_mul(&step)?)?
    };
    settle(moved, w)
}

/// `made` in the shape and dtype of `w`. The pool hands out any free buffer that is large enough, so
/// it is emptied first: a weight that stays would otherwise keep one of the F32 buffers above.
fn settle(made: Tensor, w: &Tensor) -> Result<Tensor> {
    w.device().synchronize()?;
    Ok(made.reshape(w.shape())?.to_dtype(w.dtype())?.detach())
}

/// `w` in F32 as `(groups, width)`, with the smallest value and the level distance of each group.
fn levels(w: &Tensor, group_size: usize) -> Result<(Tensor, Tensor, Tensor)> {
    let last = w.dim(D::Minus1)?;
    let whole = group_size > 0 && last.is_multiple_of(group_size);
    let width = if whole { group_size } else { last };
    let wide = w.detach().to_dtype(DType::F32)?.contiguous()?;
    let wide = wide.reshape((w.elem_count() / width, width))?;
    let low = wide.min_keepdim(1)?;
    let step = ((wide.max_keepdim(1)? - &low)? / 15.0)?.clamp(1e-12f64, f64::MAX)?;
    Ok((wide, low, step))
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_ml::Device;

    #[test]
    fn affine_rounding_keeps_sixteen_levels_and_the_ends_of_each_group() {
        let v: Vec<f32> = (0..128)
            .map(|i| ((i * 37) % 101) as f32 * 0.01 - 0.3)
            .collect();
        let w = Tensor::from_vec(v, (2, 1, 64), &Device::Cpu).unwrap();
        let q = round(&w, 32).unwrap();
        assert_eq!(q.dims(), w.dims());
        let flat = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        for (w, q) in flat(&w).chunks(32).zip(flat(&q).chunks(32)) {
            let ends = |s: &[f32]| {
                s.iter()
                    .fold((f32::MAX, f32::MIN), |(l, h), &x| (l.min(x), h.max(x)))
            };
            let ((lo, hi), (qlo, qhi)) = (ends(w), ends(q));
            assert!((lo - qlo).abs() < 1e-6 && (hi - qhi).abs() < 1e-6);
            let half = (hi - lo) / 30.0 + 1e-6;
            assert!(w.iter().zip(q).all(|(a, b)| (a - b).abs() <= half));
            let mut levels: Vec<i64> = q.iter().map(|x| (x * 1e5).round() as i64).collect();
            levels.sort_unstable();
            levels.dedup();
            assert!(levels.len() <= 16);
        }
        let n = noise(&w, 32).unwrap();
        for ((w, n), again) in flat(&w)
            .chunks(32)
            .zip(flat(&n).chunks(32))
            .zip([1, 2, 3, 4])
        {
            let ends = w
                .iter()
                .fold((f32::MAX, f32::MIN), |(l, h), &x| (l.min(x), h.max(x)));
            let half = (ends.1 - ends.0) / 30.0 + 1e-6;
            assert!(
                w.iter().zip(n).all(|(a, b)| (a - b).abs() <= half),
                "group {again}"
            );
            assert!(w != n);
        }
    }
}
