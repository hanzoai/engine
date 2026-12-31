//! What a 4-bit affine checkpoint does to a weight, as plain tensors: the rounding itself, and noise of
//! its size for training an adapter that has to survive it.

use hanzo_ml::{DType, Device, Result, Tensor, D};

/// Maximum elements processed in one F32 chunk (~64 MiB F32). Keeps huge matrices such as
/// `lm_head` (`[248320, 2560]` = 635M elems -> 2.54 GiB F32 -> 4 GiB pow2 Metal buffers × 4)
/// from spiking 16-32 GiB during `round`/`noise`.
const CHUNK_ELEMS: usize = 16 * 1024 * 1024;

/// `w` rounded to 16 evenly spaced levels between the smallest and the largest value of each group
/// along the last dimension: what a 4-bit checkpoint holds. Any rank; keeps the dtype.
pub fn round(w: &Tensor, group_size: usize) -> Result<Tensor> {
    chunked_dim0(w, group_size, CHUNK_ELEMS, round_direct)
}

/// `w` with uniform noise of up to half a level of [`round`]: errors of the same size as a
/// 4-bit checkpoint's, drawn anew at every call.
pub fn noise(w: &Tensor, group_size: usize) -> Result<Tensor> {
    chunked_dim0(w, group_size, CHUNK_ELEMS, noise_direct)
}

fn round_direct(w: &Tensor, group_size: usize) -> Result<Tensor> {
    let rounded = {
        let (wide, low, step) = levels(w, group_size)?;
        let level = wide.broadcast_sub(&low)?.broadcast_div(&step)?.round()?;
        level.broadcast_mul(&step)?.broadcast_add(&low)?
    };
    settle(rounded, w)
}

fn noise_direct(w: &Tensor, group_size: usize) -> Result<Tensor> {
    let moved = {
        let (wide, _, step) = levels(w, group_size)?;
        let draw = Tensor::rand(-0.5f32, 0.5f32, wide.shape(), w.device())?;
        (wide + draw.broadcast_mul(&step)?)?
    };
    settle(moved, w)
}

/// Apply `op` along dim 0 in bounded chunks when `w` exceeds `max_chunk_elems`, staging finished
/// chunks on CPU so Metal's power-of-2 buffer pool is swept between chunks and never holds
/// multi-GiB F32 intermediates.
fn chunked_dim0(
    w: &Tensor,
    group_size: usize,
    max_chunk_elems: usize,
    op: fn(&Tensor, usize) -> Result<Tensor>,
) -> Result<Tensor> {
    if w.rank() < 2 || w.elem_count() <= max_chunk_elems {
        return op(w, group_size);
    }
    let d0 = w.dim(0)?;
    if d0 <= 1 {
        return op(w, group_size);
    }
    let row_elems = (w.elem_count() / d0).max(1);
    let rows_per_chunk = (max_chunk_elems / row_elems).max(1);
    if rows_per_chunk >= d0 {
        return op(w, group_size);
    }
    let dev = w.device();
    let mut chunks = Vec::with_capacity(d0.div_ceil(rows_per_chunk));
    let mut start = 0usize;
    while start < d0 {
        let len = (d0 - start).min(rows_per_chunk);
        let chunk_cpu = {
            let slice = w.narrow(0, start, len)?;
            let out = op(&slice, group_size)?;
            out.force_contiguous()?.to_device(&Device::Cpu)?
        };
        dev.synchronize()?;
        chunks.push(chunk_cpu);
        start += len;
    }
    let joined_cpu = Tensor::cat(&chunks, 0)?.force_contiguous()?;
    drop(chunks);
    dev.synchronize()?;
    joined_cpu.to_device(dev)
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

    #[test]
    fn chunked_dim0_round_matches_direct_bit_for_bit() {
        // Non-divisible d0 (11 rows, 3 rows/chunk) with group_size = 32 and 64.
        for group_size in [32usize, 64] {
            let v: Vec<f32> = (0..11 * 64)
                .map(|i| ((i * 53 + 17) % 199) as f32 * 0.013 - 1.1)
                .collect();
            let w = Tensor::from_vec(v, (11, 64), &Device::Cpu).unwrap();
            let direct = round_direct(&w, group_size).unwrap();
            let chunked = chunked_dim0(&w, group_size, 3 * 64, round_direct).unwrap();
            assert_eq!(direct.dims(), chunked.dims());
            assert_eq!(
                direct.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                chunked.flatten_all().unwrap().to_vec1::<f32>().unwrap()
            );
        }

        // Exact divisor: d0 % rows_per_chunk == 0 (12 rows, 3 rows/chunk).
        let v_div: Vec<f32> = (0..12 * 64)
            .map(|i| ((i * 41 + 9) % 173) as f32 * 0.011 - 0.9)
            .collect();
        let w_div = Tensor::from_vec(v_div, (12, 64), &Device::Cpu).unwrap();
        let direct_div = round_direct(&w_div, 64).unwrap();
        let chunked_div = chunked_dim0(&w_div, 64, 3 * 64, round_direct).unwrap();
        assert_eq!(
            direct_div.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            chunked_div.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );

        // Pass-through when d0 <= rows_per_chunk.
        let direct_small = round_direct(&w_div, 64).unwrap();
        let chunked_small = chunked_dim0(&w_div, 64, 16 * 64, round_direct).unwrap();
        assert_eq!(
            direct_small.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            chunked_small
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        );
    }

    #[test]
    fn chunked_dim0_handles_3d_stacked_experts_and_noise() {
        // 3D stacked-expert weight shape [E=5, out=4, in=64], chunked at 2 experts per chunk.
        let v: Vec<f32> = (0..5 * 4 * 64)
            .map(|i| ((i * 29 + 7) % 157) as f32 * 0.015 - 1.2)
            .collect();
        let w = Tensor::from_vec(v, (5, 4, 64), &Device::Cpu).unwrap();
        let direct = round_direct(&w, 64).unwrap();
        let chunked = chunked_dim0(&w, 64, 2 * 4 * 64, round_direct).unwrap();
        assert_eq!(chunked.dims(), &[5, 4, 64]);
        assert_eq!(
            direct.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            chunked.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );

        // Chunked noise keeps every element within half a quantization step of its 64-group.
        let noisy = chunked_dim0(&w, 64, 2 * 4 * 64, noise_direct).unwrap();
        assert_eq!(noisy.dims(), w.dims());
        assert_eq!(noisy.dtype(), w.dtype());
        let w_flat = w.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let n_flat = noisy.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        for (wg, ng) in w_flat.chunks(64).zip(n_flat.chunks(64)) {
            let (lo, hi) = wg
                .iter()
                .fold((f32::MAX, f32::MIN), |(l, h), &x| (l.min(x), h.max(x)));
            let half = (hi - lo) / 30.0 + 1e-6;
            assert!(wg.iter().zip(ng).all(|(a, b)| (a - b).abs() <= half));
            assert!(wg != ng, "chunked noise must perturb weights");
        }
    }
}
