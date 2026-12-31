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

/// Derive an independent deterministic sub-seed from `(seed, tag)` via SplitMix64.
#[inline]
pub fn derive_seed(seed: u64, tag: u64) -> u64 {
    let mut s = seed ^ tag.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    splitmix64(&mut s)
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn u64_to_unit_f32(bits: u64) -> f32 {
    ((bits >> 40) as f32) * (1.0f32 / 16_777_216.0f32)
}

/// Stateless, bit-for-bit deterministic uniform `[-0.5, 0.5]` tensor of shape `(groups, width)` on
/// `device`. Avoids backend-global RNG state and Metal's atomic seed buffer updates so repeated
/// calls with the same `(seed, groups, width)` produce identical noise across forward and
/// checkpointed backward passes.
fn uniform_half_seeded(
    groups: usize,
    width: usize,
    seed: u64,
    device: &Device,
) -> Result<Tensor> {
    let mut s_row = derive_seed(seed, 0x524F_575F_5345_4544);
    let mut s_col = derive_seed(seed, 0x434F_4C5F_5345_4544);

    let mut r_freq = Vec::with_capacity(groups);
    let mut r_phase = Vec::with_capacity(groups);
    for _ in 0..groups {
        r_freq.push(1.0f32 + u64_to_unit_f32(splitmix64(&mut s_row)) * 63.0f32);
        r_phase.push(u64_to_unit_f32(splitmix64(&mut s_row)));
    }

    let mut c_freq = Vec::with_capacity(width);
    let mut c_phase = Vec::with_capacity(width);
    for _ in 0..width {
        c_freq.push(1.0f32 + u64_to_unit_f32(splitmix64(&mut s_col)) * 63.0f32);
        c_phase.push(u64_to_unit_f32(splitmix64(&mut s_col)));
    }

    let r_freq = Tensor::from_vec(r_freq, (groups, 1), device)?;
    let r_phase = Tensor::from_vec(r_phase, (groups, 1), device)?;
    let c_freq = Tensor::from_vec(c_freq, (1, width), device)?;
    let c_phase = Tensor::from_vec(c_phase, (1, width), device)?;

    let z = (r_freq.broadcast_mul(&c_freq)?.sin()? * 43_758.545_312_5)?
        .broadcast_add(&r_phase)?
        .broadcast_add(&c_phase)?;
    let frac = (&z - z.floor()?)?.clamp(0.0f32, 1.0f32)?;
    frac - 0.5
}

/// Deterministic counterpart of [`noise`]: applies uniform half-step noise keyed solely by `seed`,
/// chunking along dim 0 when `w` exceeds `CHUNK_ELEMS`.
pub fn noise_seeded(w: &Tensor, group_size: usize, seed: u64) -> Result<Tensor> {
    chunked_dim0_seeded(w, group_size, CHUNK_ELEMS, seed)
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

fn noise_seeded_direct(w: &Tensor, group_size: usize, seed: u64) -> Result<Tensor> {
    let moved = {
        let (wide, _, step) = levels(w, group_size)?;
        let (groups, width) = wide.dims2()?;
        let draw = uniform_half_seeded(groups, width, seed, w.device())?;
        (wide + draw.broadcast_mul(&step)?)?
    };
    settle(moved, w)
}

fn chunked_dim0_seeded(
    w: &Tensor,
    group_size: usize,
    max_chunk_elems: usize,
    seed: u64,
) -> Result<Tensor> {
    if w.rank() < 2 || w.elem_count() <= max_chunk_elems {
        return noise_seeded_direct(w, group_size, seed);
    }
    let d0 = w.dim(0)?;
    if d0 <= 1 {
        return noise_seeded_direct(w, group_size, seed);
    }
    let row_elems = (w.elem_count() / d0).max(1);
    let rows_per_chunk = (max_chunk_elems / row_elems).max(1);
    if rows_per_chunk >= d0 {
        return noise_seeded_direct(w, group_size, seed);
    }
    let dev = w.device();
    let mut chunks = Vec::with_capacity(d0.div_ceil(rows_per_chunk));
    let mut start = 0usize;
    let mut chunk_idx = 0u64;
    while start < d0 {
        let len = (d0 - start).min(rows_per_chunk);
        let sub_seed = derive_seed(seed, chunk_idx);
        let chunk_cpu = {
            let slice = w.narrow(0, start, len)?;
            let out = noise_seeded_direct(&slice, group_size, sub_seed)?;
            out.force_contiguous()?.to_device(&Device::Cpu)?
        };
        dev.synchronize()?;
        chunks.push(chunk_cpu);
        start += len;
        chunk_idx += 1;
    }
    let joined_cpu = Tensor::cat(&chunks, 0)?.force_contiguous()?;
    drop(chunks);
    dev.synchronize()?;
    joined_cpu.to_device(dev)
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

    #[test]
    fn noise_seeded_is_deterministic_bounded_and_seed_sensitive() {
        let v: Vec<f32> = (0..11 * 64)
            .map(|i| ((i * 59 + 13) % 211) as f32 * 0.011 - 1.0)
            .collect();
        let w = Tensor::from_vec(v, (11, 64), &Device::Cpu).unwrap();

        let a1 = noise_seeded(&w, 32, 0x1234_5678).unwrap();
        let a2 = noise_seeded(&w, 32, 0x1234_5678).unwrap();
        let b1 = noise_seeded(&w, 32, 0x8765_4321).unwrap();

        let flat = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(flat(&a1), flat(&a2), "same seed must be bit-for-bit identical");
        assert_ne!(flat(&a1), flat(&b1), "different seed must yield fresh noise");

        // Chunked seeded path must also be deterministic and strictly within half a step.
        let c1 = chunked_dim0_seeded(&w, 32, 3 * 64, 0xCAFE_BABE).unwrap();
        let c2 = chunked_dim0_seeded(&w, 32, 3 * 64, 0xCAFE_BABE).unwrap();
        let c3 = chunked_dim0_seeded(&w, 32, 3 * 64, 0xDEAD_BEEF).unwrap();
        assert_eq!(flat(&c1), flat(&c2));
        assert_ne!(flat(&c1), flat(&c3));

        let wf = flat(&w);
        let cf = flat(&c1);
        for (wg, ng) in wf.chunks(32).zip(cf.chunks(32)) {
            let (lo, hi) = wg
                .iter()
                .fold((f32::MAX, f32::MIN), |(l, h), &x| (l.min(x), h.max(x)));
            let half = (hi - lo) / 30.0 + 1e-6;
            assert!(wg.iter().zip(ng).all(|(a, b)| (a - b).abs() <= half));
        }

        // Uniformity sanity check over a larger matrix: mean near 0, std near 1/sqrt(12) ~= 0.289.
        let draw = uniform_half_seeded(256, 64, 42, &Device::Cpu).unwrap();
        let vals = flat(&draw);
        assert!(vals.iter().all(|&x| (-0.5..=0.5).contains(&x)));
        let mean: f64 = vals.iter().map(|&x| f64::from(x)).sum::<f64>() / vals.len() as f64;
        let var: f64 = vals
            .iter()
            .map(|&x| {
                let d = f64::from(x) - mean;
                d * d
            })
            .sum::<f64>()
            / vals.len() as f64;
        assert!(mean.abs() < 0.02, "expected zero-centered noise, mean={mean}");
        assert!(
            (var - 1.0 / 12.0).abs() < 0.015,
            "expected uniform[-0.5,0.5] variance ~0.0833, got {var}"
        );
    }
}
