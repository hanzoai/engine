//! Device-resident batched Apple Silicon Metal top-1 and top-k sampling.
//!
//! Eliminates full-vocabulary (`248,320 * 4 ~= 1 MB` per token) GPU->CPU logit readbacks
//! during decoding on Apple Silicon by running one 256-thread (8-simdgroup) Metal threadgroup
//! per batch row and reading back only:
//! - `12 * B` bytes for greedy top-1 (`(token_id, max_val, non_finite_flag)` per row), or
//! - `B * (8 * k + 16)` bytes for top-k (`k <= 64` `(token_id, scaled_logit)` pairs plus
//!   `(denom, global_max, non_finite_flag)` per row).
//!
//! Uses the build-time precompiled `hanzo_engine.metallib` (compiled with `-fno-fast-math`
//! to preserve IEEE NaN/Inf fail-closed detection and smallest-token-id deterministic
//! tie-breaking), falling back cleanly to lazy `Device::new_library_with_source` with
//! `MTLMathMode::Safe` when built with `METAL_PRECOMPILE=0`.

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use hanzo_metal_kernels::metal::{
    Buffer, ComputeCommandEncoder, ComputePipeline, Device as MetalRawDevice, Library,
};
use hanzo_ml::backend::BackendStorage;
use hanzo_ml::{DType, Device, Result, Storage, Tensor};
use objc2_metal::{MTLCompileOptions, MTLLanguageVersion, MTLMathMode, MTLSize};
use rand_isaac::Isaac64Rng;

use crate::sampler::{Logprobs, Sampler};

/// Maximum `k` supported by the single-threadgroup Metal batched top-k kernel.
pub const METAL_BATCHED_TOPK_MAX_K: usize = 64;

const THREADS_PER_TG: usize = 256;
const SAMPLER_METAL_SOURCE: &str = include_str!("sampler_metal.metal");

static SAMPLER_LIBRARY: OnceLock<Library> = OnceLock::new();
static SAMPLER_PIPELINES: OnceLock<RwLock<HashMap<String, ComputePipeline>>> = OnceLock::new();

/// Per-row output of `metal_top1_batched`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetalTop1Result {
    pub token_id: u32,
    pub max_val: f32,
    pub non_finite: bool,
}

/// Per-row output of `metal_topk_batched`.
#[derive(Debug, Clone, PartialEq)]
pub struct MetalTopKRow {
    /// Top-`k` `(token_id, scaled_logit)` pairs in descending order (ties broken to smallest ID).
    pub pairs: Vec<(u32, f32)>,
    /// Full-vocabulary softmax denominator `sum_j exp(logit_j * inv_temp - global_max)`.
    pub denom: f32,
    /// Full-vocabulary maximum scaled logit `max_j (logit_j * inv_temp)`.
    pub global_max: f32,
    /// `true` if any raw or scaled logit in the row was NaN or +/-Inf.
    pub non_finite: bool,
}

fn load_sampler_library(device: &MetalRawDevice) -> Result<Library> {
    if let Some(lib) = SAMPLER_LIBRARY.get() {
        return Ok(lib.clone());
    }
    if let Some(lib) = crate::metal::library::try_load_precompiled_library(device)? {
        return Ok(SAMPLER_LIBRARY.get_or_init(|| lib).clone());
    }
    let compile_options = {
        let opts = MTLCompileOptions::new();
        opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
        opts.setMathMode(MTLMathMode::Safe);
        opts
    };
    let lib = device
        .new_library_with_source(SAMPLER_METAL_SOURCE, Some(&compile_options))
        .map_err(|e| {
            hanzo_ml::Error::Msg(format!("Failed to compile Metal sampler kernels: {e}"))
        })?;
    Ok(SAMPLER_LIBRARY.get_or_init(|| lib).clone())
}

fn load_pipeline(device: &MetalRawDevice, name: &str) -> Result<ComputePipeline> {
    let lock = SAMPLER_PIPELINES.get_or_init(|| RwLock::new(HashMap::new()));
    if let Some(p) = lock
        .read()
        .map_err(|e| hanzo_ml::Error::Msg(format!("Metal sampler pipeline read lock: {e}")))?
        .get(name)
        .cloned()
    {
        return Ok(p);
    }
    let lib = load_sampler_library(device)?;
    let func = lib.get_function(name, None).map_err(|e| {
        hanzo_ml::Error::Msg(format!(
            "Failed to load Metal sampler function '{name}': {e}"
        ))
    })?;
    let pipeline = device
        .new_compute_pipeline_state_with_function(&func)
        .map_err(|e| {
            hanzo_ml::Error::Msg(format!(
                "Failed to create Metal sampler pipeline '{name}': {e}"
            ))
        })?;
    lock.write()
        .map_err(|e| hanzo_ml::Error::Msg(format!("Metal sampler pipeline write lock: {e}")))?
        .insert(name.to_string(), pipeline.clone());
    Ok(pipeline)
}

fn metal_buffer_and_offset(tensor: &Tensor) -> Result<(Buffer, usize)> {
    let (storage, layout) = tensor.storage_and_layout();
    match &*storage {
        Storage::Metal(m) => Ok((
            m.buffer().clone(),
            layout.start_offset() * m.dtype().size_in_bytes(),
        )),
        _ => hanzo_ml::bail!("Expected Metal tensor"),
    }
}

fn prepare_logits_2d(
    logits_2d: &Tensor,
    op: &str,
) -> Result<(Tensor, hanzo_ml::MetalDevice, usize, u32, &'static str)> {
    let logits_2d = logits_2d.contiguous()?;
    let (batch, vocab) = logits_2d.dims2()?;
    if batch == 0 || vocab == 0 {
        hanzo_ml::bail!("{op} got empty shape [{batch}, {vocab}]");
    }
    let vocab_u32 = u32::try_from(vocab)
        .map_err(|_| hanzo_ml::Error::Msg(format!("{op} vocab {vocab} > u32::MAX")))?;
    let Device::Metal(dev) = logits_2d.device() else {
        hanzo_ml::bail!("{op} requires Metal tensor");
    };
    let suffix = match logits_2d.dtype() {
        DType::F32 => "f32",
        DType::F16 => "f16",
        DType::BF16 => "bf16",
        other => hanzo_ml::bail!("{op} only supports F32, F16, BF16; got {other:?}"),
    };
    let dev = dev.clone();
    Ok((logits_2d, dev, batch, vocab_u32, suffix))
}

fn mtl_1d(width: usize) -> MTLSize {
    MTLSize {
        width,
        height: 1,
        depth: 1,
    }
}

fn readback_shared_u32(dev: &hanzo_ml::MetalDevice, buf: &Buffer, len: usize) -> Result<Vec<u32>> {
    dev.wait_until_completed()?;
    let ptr = buf.contents() as *const u32;
    if ptr.is_null() {
        hanzo_ml::bail!("Metal sampler shared output buffer has null contents");
    }
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec())
}

/// Handle to a batched Metal top-1 argmax dispatch writing directly into unified
/// `StorageModeShared` memory.
///
/// Encode inside a `MetalGraphBatchGuard` scope via [`metal_top1_batched_device`], then call
/// [`Self::read`] after exiting the guard to wait on the already-committed command buffer and
/// read back only `12 * B` bytes with zero extra blit encoder or command-buffer commit.
pub struct PendingMetalTop1 {
    dev: hanzo_ml::MetalDevice,
    buf: Arc<Buffer>,
    batch: usize,
}

impl PendingMetalTop1 {
    /// Wait for the enqueued top-1 kernel to finish and decode the `12 * B` byte result.
    pub fn read(self) -> Result<Vec<MetalTop1Result>> {
        let raw = readback_shared_u32(&self.dev, &self.buf, self.batch * 3)?;
        Ok((0..self.batch)
            .map(|row| {
                let b = row * 3;
                MetalTop1Result {
                    token_id: raw[b],
                    max_val: f32::from_bits(raw[b + 1]),
                    non_finite: raw[b + 2] != 0,
                }
            })
            .collect())
    }
}

/// Encode batched Metal top-1 argmax over a `[B, vocab]` Metal tensor (`F32`, `F16`, or `BF16`)
/// without issuing a wait/readback yet.
pub fn metal_top1_batched_device(logits_2d: &Tensor) -> Result<PendingMetalTop1> {
    let (logits_2d, dev, batch, vocab_u32, suffix) =
        prepare_logits_2d(logits_2d, "metal_top1_batched")?;
    let pipeline = load_pipeline(dev.device(), &format!("metal_top1_batched_{suffix}"))?;
    let (logits_buf, logits_off) = metal_buffer_and_offset(&logits_2d)?;

    let out_words = batch * 3;
    let out_buf = dev.allocate_buffer(out_words * std::mem::size_of::<u32>())?;
    {
        let encoder = dev.command_encoder()?;
        let encoder: &ComputeCommandEncoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(&logits_buf), logits_off);
        encoder.set_output_buffer(1, Some(&out_buf), 0);
        encoder.set_bytes(2, &vocab_u32);
        encoder.dispatch_thread_groups(mtl_1d(batch), mtl_1d(THREADS_PER_TG));
    }

    Ok(PendingMetalTop1 {
        dev,
        buf: out_buf,
        batch,
    })
}

/// Batched Metal top-1 argmax over a `[B, vocab]` Metal tensor (`F32`, `F16`, or `BF16`).
pub fn metal_top1_batched(logits_2d: &Tensor) -> Result<Vec<MetalTop1Result>> {
    metal_top1_batched_device(logits_2d)?.read()
}

/// Batched Metal top-k + online softmax normalizer over a `[B, vocab]` Metal tensor
/// (`F32`, `F16`, or `BF16`) with per-row `inv_temperatures`.
pub fn metal_topk_batched(
    logits_2d: &Tensor,
    k: usize,
    inv_temperatures: &[f32],
) -> Result<Vec<MetalTopKRow>> {
    let (logits_2d, dev, batch, vocab_u32, suffix) =
        prepare_logits_2d(logits_2d, "metal_topk_batched")?;
    if inv_temperatures.len() != batch {
        hanzo_ml::bail!(
            "metal_topk_batched inv_temperatures len {} != batch {batch}",
            inv_temperatures.len()
        );
    }
    if inv_temperatures.iter().any(|&t| !t.is_finite() || t <= 0.0) {
        hanzo_ml::bail!("metal_topk_batched requires positive finite inv_temperatures");
    }
    let k_eff = k.min(vocab_u32 as usize);
    if k_eff == 0 || k_eff > METAL_BATCHED_TOPK_MAX_K {
        hanzo_ml::bail!("metal_topk_batched k={k_eff} must be in [1, {METAL_BATCHED_TOPK_MAX_K}]");
    }
    let k_u32 = k_eff as u32;

    let pipeline = load_pipeline(dev.device(), &format!("metal_topk_batched_{suffix}"))?;
    let inv_temps_tensor = Tensor::from_slice(inv_temperatures, batch, logits_2d.device())?;
    let (logits_buf, logits_off) = metal_buffer_and_offset(&logits_2d)?;
    let (inv_buf, inv_off) = metal_buffer_and_offset(&inv_temps_tensor)?;

    let row_stride = 2 * k_eff + 4;
    let out_words = batch * row_stride;
    let out_buf = dev.allocate_buffer(out_words * std::mem::size_of::<u32>())?;
    {
        let encoder = dev.command_encoder()?;
        let encoder: &ComputeCommandEncoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(&logits_buf), logits_off);
        encoder.set_input_buffer(1, Some(&inv_buf), inv_off);
        encoder.set_output_buffer(2, Some(&out_buf), 0);
        encoder.set_bytes(3, &vocab_u32);
        encoder.set_bytes(4, &k_u32);
        encoder.dispatch_thread_groups(mtl_1d(batch), mtl_1d(THREADS_PER_TG));
    }

    let raw = readback_shared_u32(&dev, &out_buf, out_words)?;

    Ok((0..batch)
        .map(|row| {
            let b = row * row_stride;
            let pairs = (0..k_eff)
                .map(|i| (raw[b + 2 * i], f32::from_bits(raw[b + 2 * i + 1])))
                .collect();
            MetalTopKRow {
                pairs,
                denom: f32::from_bits(raw[b + 2 * k_eff]),
                global_max: f32::from_bits(raw[b + 2 * k_eff + 1]),
                non_finite: raw[b + 2 * k_eff + 2] != 0,
            }
        })
        .collect())
}

impl Sampler {
    /// Batched GPU sampling across `B >= 1` eligible sequences on Apple Silicon Metal.
    ///
    /// `logits_2d` is a `[B, vocab]` Metal tensor (`F32`, `F16`, or `BF16`).
    /// Returns `Ok(None)` on unsupported constraints (`top_k > 64`) or non-finite logits,
    /// leaving all RNG states untouched for clean CPU fallback.
    pub fn sample_batched_on_metal(
        samplers: &[&Sampler],
        logits_2d: &Tensor,
        rngs: &[Arc<Mutex<Isaac64Rng>>],
    ) -> Result<Option<Vec<Logprobs>>> {
        let batch = samplers.len();
        if batch == 0 || rngs.len() != batch || !logits_2d.device().is_metal() {
            return Ok(None);
        }
        if !matches!(logits_2d.dtype(), DType::F32 | DType::F16 | DType::BF16) {
            return Ok(None);
        }
        let (nrows, vocab) = logits_2d.dims2()?;
        if nrows != batch
            || vocab == 0
            || samplers
                .iter()
                .any(|s| !s.can_batch_sample_on_device(false))
        {
            return Ok(None);
        }

        // Fast path: all sequences are greedy (`temperature == None || top_k == 1`).
        if samplers.iter().all(|s| s.is_argmax()) {
            let rows = metal_top1_batched(logits_2d)?;
            if rows.iter().any(|r| r.non_finite || !r.max_val.is_finite()) {
                return Ok(None);
            }
            return Ok(Some(
                rows.into_iter()
                    .map(|r| Logprobs {
                        token: r.token_id,
                        logprob: 0.0,
                        top_logprobs: None,
                        bytes: None,
                    })
                    .collect(),
            ));
        }

        let k_max = samplers
            .iter()
            .map(|s| if s.is_argmax() { 1 } else { s.top_k() as usize })
            .max()
            .unwrap_or(1)
            .min(vocab);
        if k_max == 0 || k_max > METAL_BATCHED_TOPK_MAX_K {
            return Ok(None);
        }
        let inv_temps: Vec<f32> = samplers
            .iter()
            .map(|s| {
                if s.is_argmax() {
                    1.0f32
                } else {
                    (1.0 / s.temperature().expect("topk requires temperature")) as f32
                }
            })
            .collect();
        if inv_temps.iter().any(|&t| !t.is_finite() || t <= 0.0) {
            return Ok(None);
        }

        let rows = metal_topk_batched(logits_2d, k_max, &inv_temps)?;
        if rows.len() != batch {
            return Ok(None);
        }

        // Fail-closed validation across every row BEFORE touching any RNG state.
        for (i, row) in rows.iter().enumerate() {
            if row.non_finite || row.pairs.is_empty() || !row.pairs[0].1.is_finite() {
                return Ok(None);
            }
            if !samplers[i].is_argmax()
                && (row.denom <= 0.0 || !row.denom.is_finite() || !row.global_max.is_finite())
            {
                return Ok(None);
            }
        }

        let mut results = Vec::with_capacity(batch);
        let (mut row_vals, mut row_idxs) = (Vec::with_capacity(k_max), Vec::with_capacity(k_max));
        for (i, row) in rows.iter().enumerate() {
            if samplers[i].is_argmax() {
                results.push(Logprobs {
                    token: row.pairs[0].0,
                    logprob: 0.0,
                    top_logprobs: None,
                    bytes: None,
                });
            } else {
                let k_seq = (samplers[i].top_k() as usize).min(row.pairs.len());
                row_vals.clear();
                row_idxs.clear();
                for &(tok, scaled_logit) in &row.pairs[..k_seq] {
                    row_idxs.push(tok);
                    row_vals.push(scaled_logit);
                }
                // `scaled_logit` is already `raw * inv_temp`, so finalize with `temperature = 1.0`.
                results.push(samplers[i].sample_from_topk_candidates(
                    &row_vals,
                    &row_idxs,
                    row.denom,
                    row.global_max,
                    1.0,
                    rngs[i].clone(),
                )?);
            }
        }
        Ok(Some(results))
    }
}

#[cfg(test)]
mod tests {
    use super::{metal_top1_batched, metal_topk_batched, METAL_BATCHED_TOPK_MAX_K};
    use crate::sampler::Sampler;
    use hanzo_ml::{DType, Device, Tensor};
    use rand::{RngCore, SeedableRng};
    use rand_isaac::Isaac64Rng;
    use std::sync::{Arc, Mutex};

    fn mk_sampler(temp: Option<f64>, top_k: i64, top_p: f64, min_p: f64) -> Sampler {
        Sampler::new(
            temp,
            0,
            None,
            None,
            None,
            None,
            None,
            top_k,
            top_p,
            min_p,
            vec![],
        )
        .unwrap()
    }

    fn roundtrip_cpu(v: Vec<f32>, dtype: DType) -> Tensor {
        let n = v.len();
        Tensor::from_vec(v, n, &Device::Cpu)
            .unwrap()
            .to_dtype(dtype)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
    }

    fn mk_rngs(seeds: impl Iterator<Item = u64>) -> Vec<Arc<Mutex<Isaac64Rng>>> {
        seeds
            .map(|s| Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(s))))
            .collect()
    }

    #[test]
    fn metal_batched_greedy_matches_cpu_exact_across_batch_sizes_and_vocab_248320() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let greedy = mk_sampler(None, -1, 1.0, 0.0);

        for vocab in [32_000usize, 248_320usize] {
            for dtype in [DType::F32, DType::F16, DType::BF16] {
                for batch in [1usize, 2, 4, 8] {
                    let mut host_rows = Vec::with_capacity(batch * vocab);
                    let mut expected_tokens = Vec::with_capacity(batch);

                    for row in 0..batch {
                        let mut v: Vec<f32> = (0..vocab)
                            .map(|j| {
                                let b =
                                    ((row * 97_531 + j * 1_664_525 + 1_013_904_223) & 0x3FF) as f32;
                                b * 0.01 - 8.0
                            })
                            .collect();
                        let peak_lo = (row * 9_973 + 17) % (vocab / 2);
                        let peak_hi = peak_lo + 4096 + (row % 3) * 2048;
                        match row % 3 {
                            0 => {
                                v.iter_mut().for_each(|x| *x -= 20.0);
                                v[peak_lo] = -1.5;
                                v[peak_hi] = -1.5;
                            }
                            1 => {
                                v[peak_lo] = 12.5;
                                v[peak_hi] = 12.5;
                                v[peak_hi + 256] = 12.5;
                            }
                            _ => v[peak_lo] = 15.0,
                        }

                        let row_t = roundtrip_cpu(v, dtype);
                        let rng = Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(0)));
                        let cpu_tok = greedy
                            .sample(row_t.clone(), &[0], false, rng, false, true)
                            .unwrap()
                            .token;
                        if row % 3 != 2 {
                            assert_eq!(cpu_tok, peak_lo as u32, "tie must pick smallest token id");
                        }
                        expected_tokens.push(cpu_tok);
                        host_rows.extend(row_t.to_vec1::<f32>().unwrap());
                    }

                    let gpu_logits = Tensor::from_vec(host_rows, (batch, vocab), &dev)
                        .unwrap()
                        .to_dtype(dtype)
                        .unwrap();
                    let samplers = vec![&greedy; batch];
                    let got: Vec<u32> = Sampler::sample_batched_on_metal(
                        &samplers,
                        &gpu_logits,
                        &mk_rngs(0..batch as u64),
                    )
                    .unwrap()
                    .expect("finite batched Metal greedy must succeed")
                    .into_iter()
                    .map(|lp| lp.token)
                    .collect();
                    assert_eq!(
                        got, expected_tokens,
                        "Metal batched greedy mismatch dtype={dtype:?} batch={batch} vocab={vocab}"
                    );
                }
            }
        }

        // Fail-closed NaN / +Inf / -Inf rejection across F32, F16, BF16.
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut data = vec![1.0f32; 2 * 1024];
                data[1024 + 517] = bad_val;
                let gpu_bad = Tensor::from_vec(data, (2, 1024), &dev)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap();
                let raw = metal_top1_batched(&gpu_bad).unwrap();
                assert!(!raw[0].non_finite && raw[1].non_finite);
                assert!(Sampler::sample_batched_on_metal(
                    &[&greedy, &greedy],
                    &gpu_bad,
                    &mk_rngs(0..2)
                )
                .unwrap()
                .is_none());
            }
        }

        let all_nan = Tensor::from_vec(vec![f32::NAN; 2 * 1024], (2, 1024), &dev).unwrap();
        assert!(
            Sampler::sample_batched_on_metal(&[&greedy, &greedy], &all_nan, &mk_rngs(0..2))
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn metal_batched_topk_matches_cpu_exact_across_batch_sizes_and_vocab_248320() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };

        for vocab in [32_000usize, 248_320usize] {
            for dtype in [DType::F32, DType::F16, DType::BF16] {
                for batch in [1usize, 2, 4, 8] {
                    let mut samplers_owned = Vec::with_capacity(batch);
                    let mut host_rows = Vec::with_capacity(batch * vocab);
                    let mut expected_tokens = Vec::with_capacity(batch);

                    for row in 0..batch {
                        let sampler = match row % 5 {
                            0 => mk_sampler(Some(0.8), 50, 0.9, 0.05),
                            1 => mk_sampler(Some(1.0), 32, 0.95, 0.0),
                            2 => mk_sampler(None, -1, 1.0, 0.0),
                            3 => mk_sampler(Some(0.7), 8, 1.0, 0.0),
                            _ => mk_sampler(Some(0.9), 1, 1.0, 0.0),
                        };

                        let mut v: Vec<f32> = (0..vocab)
                            .map(|j| {
                                let b =
                                    ((row * 31_337 + j * 1_103_515_245 + 12_345) & 0x7FF) as f32;
                                b * 0.002 - 6.0
                            })
                            .collect();
                        for t in 0..16usize {
                            let idx = (row * 17_389 + t * 11_113 + 53) % vocab;
                            v[idx] = 10.0 - (t as f32) * 0.4;
                        }

                        let cpu_row = roundtrip_cpu(v, dtype);
                        let seed = 42_000 + (batch as u64) * 100 + row as u64;
                        let cpu_rng = Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(seed)));
                        expected_tokens.push(
                            sampler
                                .sample(cpu_row.clone(), &[0], false, cpu_rng, false, true)
                                .unwrap()
                                .token,
                        );
                        host_rows.extend(cpu_row.to_vec1::<f32>().unwrap());
                        samplers_owned.push(sampler);
                    }

                    let gpu_logits = Tensor::from_vec(host_rows, (batch, vocab), &dev)
                        .unwrap()
                        .to_dtype(dtype)
                        .unwrap();
                    let sampler_refs: Vec<&Sampler> = samplers_owned.iter().collect();
                    let gpu_rngs =
                        mk_rngs((0..batch).map(|r| 42_000 + (batch as u64) * 100 + r as u64));
                    let got: Vec<u32> =
                        Sampler::sample_batched_on_metal(&sampler_refs, &gpu_logits, &gpu_rngs)
                            .unwrap()
                            .expect("finite batched Metal top-k must succeed")
                            .into_iter()
                            .map(|lp| lp.token)
                            .collect();
                    assert_eq!(
                        got, expected_tokens,
                        "Metal batched top-k mismatch dtype={dtype:?} batch={batch} vocab={vocab}"
                    );
                }
            }
        }

        // Verify k = 1, 8, 32, 50, 64 at vocab = 248_320 with adversarial stride-256 peaks.
        for &k in &[1usize, 8, 32, 50, METAL_BATCHED_TOPK_MAX_K] {
            let mut v = vec![-5.0f32; 248_320];
            for rank in 0..k {
                v[7 + rank * 256] = 20.0 - (rank as f32) * 0.1;
            }
            let gpu_logits = Tensor::from_vec(v, (1, 248_320), &dev).unwrap();
            let rows = metal_topk_batched(&gpu_logits, k, &[1.25f32]).unwrap();
            assert!(!rows[0].non_finite && rows[0].pairs.len() == k);
            for (rank, &(tok, scaled)) in rows[0].pairs.iter().enumerate() {
                assert_eq!(tok, (7 + rank * 256) as u32);
                assert!((scaled - (20.0 - (rank as f32) * 0.1) * 1.25).abs() < 1e-4);
            }
        }

        // NaN fail-closed on top-k must leave RNG state untouched.
        let topk = mk_sampler(Some(0.8), 32, 0.9, 0.0);
        let mut bad = vec![0.5f32; 2 * 1024];
        bad[1024 + 999] = f32::NAN;
        let gpu_bad = Tensor::from_vec(bad, (2, 1024), &dev).unwrap();
        let rngs = mk_rngs([777, 888].into_iter());
        let (mut ref0, mut ref1) = (
            Isaac64Rng::seed_from_u64(777),
            Isaac64Rng::seed_from_u64(888),
        );
        assert!(
            Sampler::sample_batched_on_metal(&[&topk, &topk], &gpu_bad, &rngs)
                .unwrap()
                .is_none()
        );
        assert_eq!(rngs[0].lock().unwrap().next_u64(), ref0.next_u64());
        assert_eq!(rngs[1].lock().unwrap().next_u64(), ref1.next_u64());

        // Unsupported top_k > METAL_BATCHED_TOPK_MAX_K falls back cleanly.
        let wide = mk_sampler(Some(0.8), (METAL_BATCHED_TOPK_MAX_K + 1) as i64, 0.9, 0.0);
        let ok_logits = Tensor::from_vec(vec![0.1f32; 1024], (1, 1024), &dev).unwrap();
        assert!(
            Sampler::sample_batched_on_metal(&[&wide], &ok_logits, &mk_rngs([9].into_iter()))
                .unwrap()
                .is_none()
        );
    }
}
