//! Exact `f32` accumulation LoRA merge kernels, dtype conversions, and post-merge verification.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::Path;

use anyhow::{bail, ensure, Result};
use half::{bf16, f16};
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::tensor::{Dtype as StDtype, TensorView};
use safetensors::SafeTensors;

use super::peft::{
    sha256_file, validate_base_and_adapter_shapes, AdapterPair, BaseCheckpoint, LoadedAdapter,
    TensorLocator,
};
use super::{
    LoraMergeConfig, LoraMergeReceipt, MergeDType, SafetensorsIndex, ShardTensorView,
    TensorMergeStat, MODEL_INDEX_FILENAME,
};

const VERIFY_FULL_ELEM_LIMIT: usize = 65_536;
const VERIFY_SAMPLE_COUNT: usize = 256;

pub(crate) fn merge_single_tensor<'a>(
    base_name: &str,
    shard_name: &str,
    tv: &TensorView<'a>,
    pair: &AdapterPair,
    adapter: &LoadedAdapter,
    cfg: &LoraMergeConfig,
) -> Result<(ShardTensorView<'a>, TensorMergeStat, f64)> {
    let base_dtype = tv.dtype();
    let base_shape = tv.shape();
    validate_base_and_adapter_shapes(base_name, base_dtype, base_shape, pair)?;
    let out_dtype = cfg.dtype.resolve(base_dtype);

    if cfg.scale == 0.0 && out_dtype == base_dtype {
        let view = ShardTensorView {
            dtype: base_dtype,
            shape: base_shape.to_vec(),
            data: Cow::Borrowed(tv.data()),
        };
        let stat = TensorMergeStat {
            tensor: base_name.to_string(),
            adapter_module: pair.module.clone(),
            shard: shard_name.to_string(),
            shape: base_shape.to_vec(),
            base_dtype: format!("{base_dtype:?}"),
            output_dtype: format!("{out_dtype:?}"),
            rank: pair.rank,
            alpha: pair.alpha,
            effective_scale: pair.effective_scale,
            delta_linf: 0.0,
            delta_l2: 0.0,
        };
        return Ok((view, stat, 0.0));
    }

    let a_f32 = load_adapter_f32(adapter, &pair.a)?;
    let b_f32 = load_adapter_f32(adapter, &pair.b)?;

    let (out_bytes, delta_linf, delta_l2_sq) = match base_shape {
        [out_dim, in_dim] => merge_2d_bytes(
            base_name,
            tv.data(),
            base_dtype,
            out_dtype,
            *out_dim,
            *in_dim,
            pair.rank,
            &a_f32,
            &b_f32,
            pair.effective_scale,
        )?,
        [num_experts, out_dim, in_dim] => merge_3d_bytes(
            base_name,
            tv.data(),
            base_dtype,
            out_dtype,
            *num_experts,
            *out_dim,
            *in_dim,
            pair.rank,
            &a_f32,
            &b_f32,
            pair.effective_scale,
        )?,
        _ => bail!("unsupported tensor rank for `{base_name}`: {base_shape:?}"),
    };

    let view = ShardTensorView {
        dtype: out_dtype,
        shape: base_shape.to_vec(),
        data: Cow::Owned(out_bytes),
    };
    let stat = TensorMergeStat {
        tensor: base_name.to_string(),
        adapter_module: pair.module.clone(),
        shard: shard_name.to_string(),
        shape: base_shape.to_vec(),
        base_dtype: format!("{base_dtype:?}"),
        output_dtype: format!("{out_dtype:?}"),
        rank: pair.rank,
        alpha: pair.alpha,
        effective_scale: pair.effective_scale,
        delta_linf,
        delta_l2: delta_l2_sq.sqrt(),
    };
    Ok((view, stat, delta_l2_sq))
}

#[allow(clippy::too_many_arguments)]
fn merge_2d_bytes(
    tensor_name: &str,
    base_bytes: &[u8],
    base_dtype: StDtype,
    out_dtype: StDtype,
    out_dim: usize,
    in_dim: usize,
    rank: usize,
    a: &[f32],
    b: &[f32],
    eff_scale: f64,
) -> Result<(Vec<u8>, f64, f64)> {
    let base_elem_bytes = dtype_size_bytes(base_dtype)?;
    let out_elem_bytes = dtype_size_bytes(out_dtype)?;
    let base_row_bytes = in_dim * base_elem_bytes;
    let out_row_bytes = in_dim * out_elem_bytes;
    ensure!(
        base_bytes.len() == out_dim * base_row_bytes,
        "{tensor_name}: byte length {} != expected {}",
        base_bytes.len(),
        out_dim * base_row_bytes
    );

    let mut out_bytes = vec![0u8; out_dim * out_row_bytes];
    let row_results: Vec<Result<(f64, f64)>> = out_bytes
        .par_chunks_exact_mut(out_row_bytes)
        .enumerate()
        .map(|(row_idx, out_row)| {
            let base_row = &base_bytes[row_idx * base_row_bytes..(row_idx + 1) * base_row_bytes];
            let b_row = &b[row_idx * rank..(row_idx + 1) * rank];
            let mut delta_row = vec![0.0f32; in_dim];
            for (r, &b_ir) in b_row.iter().enumerate() {
                if b_ir == 0.0 {
                    continue;
                }
                let a_row = &a[r * in_dim..(r + 1) * in_dim];
                for (acc, &a_rj) in delta_row.iter_mut().zip(a_row.iter()) {
                    *acc += b_ir * a_rj;
                }
            }

            let mut row_linf = 0.0f64;
            let mut row_l2_sq = 0.0f64;
            for (j, &raw_d) in delta_row.iter().enumerate() {
                let delta_f64 = f64::from(raw_d) * eff_scale;
                let abs_d = delta_f64.abs();
                if abs_d > row_linf {
                    row_linf = abs_d;
                }
                row_l2_sq += delta_f64 * delta_f64;

                let w_base = decode_elem_f32(base_dtype, &base_row[j * base_elem_bytes..]);
                let w_out = w_base + f64_to_f32(delta_f64);
                ensure!(
                    w_out.is_finite(),
                    "{tensor_name}[{row_idx},{j}]: non-finite merged weight ({w_out})"
                );
                encode_elem_f32(
                    tensor_name,
                    out_dtype,
                    w_out,
                    &mut out_row[j * out_elem_bytes..(j + 1) * out_elem_bytes],
                )?;
            }
            Ok((row_linf, row_l2_sq))
        })
        .collect();

    let mut max_linf = 0.0f64;
    let mut sum_l2_sq = 0.0f64;
    for res in row_results {
        let (linf, l2_sq) = res?;
        if linf > max_linf {
            max_linf = linf;
        }
        sum_l2_sq += l2_sq;
    }
    Ok((out_bytes, max_linf, sum_l2_sq))
}

#[allow(clippy::too_many_arguments)]
fn merge_3d_bytes(
    tensor_name: &str,
    base_bytes: &[u8],
    base_dtype: StDtype,
    out_dtype: StDtype,
    num_experts: usize,
    out_dim: usize,
    in_dim: usize,
    rank: usize,
    a: &[f32],
    b: &[f32],
    eff_scale: f64,
) -> Result<(Vec<u8>, f64, f64)> {
    let base_expert_bytes = out_dim * in_dim * dtype_size_bytes(base_dtype)?;
    let out_expert_bytes = out_dim * in_dim * dtype_size_bytes(out_dtype)?;
    let a_stride = rank * in_dim;
    let b_stride = out_dim * rank;
    ensure!(
        base_bytes.len() == num_experts * base_expert_bytes,
        "{tensor_name}: 3D byte length {} != expected {}",
        base_bytes.len(),
        num_experts * base_expert_bytes
    );

    let mut out_all = Vec::with_capacity(num_experts * out_expert_bytes);
    let mut max_linf = 0.0f64;
    let mut sum_l2_sq = 0.0f64;
    for e in 0..num_experts {
        let (expert_out, linf, l2_sq) = merge_2d_bytes(
            &format!("{tensor_name}[expert={e}]"),
            &base_bytes[e * base_expert_bytes..(e + 1) * base_expert_bytes],
            base_dtype,
            out_dtype,
            out_dim,
            in_dim,
            rank,
            &a[e * a_stride..(e + 1) * a_stride],
            &b[e * b_stride..(e + 1) * b_stride],
            eff_scale,
        )?;
        out_all.extend_from_slice(&expert_out);
        max_linf = max_linf.max(linf);
        sum_l2_sq += l2_sq;
    }
    Ok((out_all, max_linf, sum_l2_sq))
}

pub(crate) fn passthrough_or_cast_tensor<'a>(
    name: &str,
    tv: &TensorView<'a>,
    target: MergeDType,
) -> Result<ShardTensorView<'a>> {
    let src_dtype = tv.dtype();
    if target == MergeDType::Preserve || !is_supported_float_dtype(src_dtype) {
        return Ok(ShardTensorView {
            dtype: src_dtype,
            shape: tv.shape().to_vec(),
            data: Cow::Borrowed(tv.data()),
        });
    }
    let dst_dtype = target.resolve(src_dtype);
    if dst_dtype == src_dtype {
        return Ok(ShardTensorView {
            dtype: src_dtype,
            shape: tv.shape().to_vec(),
            data: Cow::Borrowed(tv.data()),
        });
    }
    let src_elem = dtype_size_bytes(src_dtype)?;
    let dst_elem = dtype_size_bytes(dst_dtype)?;
    let n = tv.data().len() / src_elem;
    let mut out = vec![0u8; n * dst_elem];
    for i in 0..n {
        let v = decode_elem_f32(src_dtype, &tv.data()[i * src_elem..]);
        encode_elem_f32(
            name,
            dst_dtype,
            v,
            &mut out[i * dst_elem..(i + 1) * dst_elem],
        )?;
    }
    Ok(ShardTensorView {
        dtype: dst_dtype,
        shape: tv.shape().to_vec(),
        data: Cow::Owned(out),
    })
}

pub(crate) fn shard_all_floats_match_dtype(path: &Path, target: MergeDType) -> Result<bool> {
    if target == MergeDType::Preserve {
        return Ok(true);
    }
    let file = File::open(path)?;
    let mmap = unsafe { Mmap::map(&file) }?;
    let (_, meta) = SafeTensors::read_metadata(&mmap)?;
    Ok(meta.tensors().values().all(|info| {
        !is_supported_float_dtype(info.dtype) || target.resolve(info.dtype) == info.dtype
    }))
}

pub(crate) fn verify_merged_output(
    cfg: &LoraMergeConfig,
    out_dir: &Path,
    base: &BaseCheckpoint,
    adapter: &LoadedAdapter,
    matched: &BTreeMap<String, AdapterPair>,
    receipt: &LoraMergeReceipt,
) -> Result<()> {
    for (shard_name, expected_sha) in &receipt.output_shards_sha256 {
        let out_path = out_dir.join(shard_name);
        let actual_sha = sha256_file(&out_path)?;
        ensure!(
            &actual_sha == expected_sha,
            "verify failed: shard `{shard_name}` SHA-256 mismatch ({actual_sha} != {expected_sha})"
        );
    }

    if base.sharded {
        let idx_raw = fs::read_to_string(out_dir.join(MODEL_INDEX_FILENAME))?;
        let idx: SafetensorsIndex = serde_json::from_str(&idx_raw)?;
        ensure!(
            idx.weight_map.len() == receipt.total_tensors,
            "verify failed: index weight_map count {} != total_tensors {}",
            idx.weight_map.len(),
            receipt.total_tensors
        );
    }

    let mut by_shard: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for base_tensor in matched.keys() {
        by_shard
            .entry(base.weight_map[base_tensor].clone())
            .or_default()
            .push(base_tensor.clone());
    }

    for (shard_name, names) in by_shard {
        let base_file = File::open(cfg.base_dir.join(&shard_name))?;
        let base_mmap = unsafe { Mmap::map(&base_file) }?;
        let base_st = SafeTensors::deserialize(&base_mmap)?;

        let out_file = File::open(out_dir.join(&shard_name))?;
        let out_mmap = unsafe { Mmap::map(&out_file) }?;
        let out_st = SafeTensors::deserialize(&out_mmap)?;

        for name in names {
            let pair = &matched[&name];
            let base_tv = base_st.tensor(&name)?;
            let out_tv = out_st.tensor(&name)?;
            let expected_dtype = cfg.dtype.resolve(base_tv.dtype());
            ensure!(
                out_tv.dtype() == expected_dtype,
                "verify failed: `{name}` dtype {:?} != expected {expected_dtype:?}",
                out_tv.dtype()
            );
            ensure!(
                out_tv.shape() == base_tv.shape(),
                "verify failed: `{name}` shape {:?} != base {:?}",
                out_tv.shape(),
                base_tv.shape()
            );
            validate_tensor_bytes_finite(out_tv.dtype(), out_tv.data(), &name)?;

            if cfg.scale == 0.0 && out_tv.dtype() == base_tv.dtype() {
                ensure!(
                    out_tv.data() == base_tv.data(),
                    "verify failed: `{name}` is not bit-identical at --scale 0.0"
                );
                continue;
            }

            let a = load_adapter_f32(adapter, &pair.a)?;
            let b = load_adapter_f32(adapter, &pair.b)?;
            verify_sampled_elements(
                &name,
                &base_tv,
                &out_tv,
                &a,
                &b,
                pair.rank,
                pair.effective_scale,
            )?;
        }
    }
    Ok(())
}

fn verify_sampled_elements(
    name: &str,
    base_tv: &TensorView<'_>,
    out_tv: &TensorView<'_>,
    a: &[f32],
    b: &[f32],
    rank: usize,
    eff_scale: f64,
) -> Result<()> {
    let base_elem = dtype_size_bytes(base_tv.dtype())?;
    let out_elem = dtype_size_bytes(out_tv.dtype())?;
    let (experts, out_dim, in_dim) = match base_tv.shape() {
        [o, i] => (1usize, *o, *i),
        [e, o, i] => (*e, *o, *i),
        other => bail!("verify failed: unsupported shape {other:?} for `{name}`"),
    };
    let total = experts * out_dim * in_dim;
    let step = if total <= VERIFY_FULL_ELEM_LIMIT {
        1
    } else {
        (total / VERIFY_SAMPLE_COUNT).max(1)
    };

    let mut idx = 0usize;
    while idx < total {
        let e = idx / (out_dim * in_dim);
        let rem = idx % (out_dim * in_dim);
        let row = rem / in_dim;
        let col = rem % in_dim;

        let a_off = e * rank * in_dim;
        let b_off = e * out_dim * rank + row * rank;
        let mut raw_d = 0.0f32;
        for r in 0..rank {
            raw_d += b[b_off + r] * a[a_off + r * in_dim + col];
        }
        let w_base = decode_elem_f32(base_tv.dtype(), &base_tv.data()[idx * base_elem..]);
        let expected_f32 = w_base + f64_to_f32(f64::from(raw_d) * eff_scale);
        let mut expected_bytes = [0u8; 4];
        encode_elem_f32(
            name,
            out_tv.dtype(),
            expected_f32,
            &mut expected_bytes[..out_elem],
        )?;
        let actual_bytes = &out_tv.data()[idx * out_elem..(idx + 1) * out_elem];
        ensure!(
            actual_bytes == &expected_bytes[..out_elem],
            "verify failed: `{name}` element [{e},{row},{col}] bytes {actual_bytes:?} != expected {:?}",
            &expected_bytes[..out_elem]
        );
        idx += step;
    }
    Ok(())
}

fn load_adapter_f32(adapter: &LoadedAdapter, loc: &TensorLocator) -> Result<Vec<f32>> {
    let st = SafeTensors::deserialize(&adapter.mmaps[loc.shard_idx])?;
    let tv = st.tensor(&loc.key)?;
    let elem = dtype_size_bytes(loc.dtype)?;
    let n = tv.data().len() / elem;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(decode_elem_f32(loc.dtype, &tv.data()[i * elem..]));
    }
    Ok(out)
}

pub(crate) fn is_supported_float_dtype(dtype: StDtype) -> bool {
    matches!(dtype, StDtype::BF16 | StDtype::F16 | StDtype::F32)
}

pub(crate) fn ensure_supported_float_dtype(dtype: StDtype, label: &str) -> Result<()> {
    ensure!(
        is_supported_float_dtype(dtype),
        "`{label}` has unsupported dtype {dtype:?}; pure-Rust LoRA merge requires unquantized BF16, F16, or F32 weights"
    );
    Ok(())
}

fn dtype_size_bytes(dtype: StDtype) -> Result<usize> {
    match dtype {
        StDtype::BF16 | StDtype::F16 => Ok(2),
        StDtype::F32 => Ok(4),
        other => bail!("unsupported float dtype {other:?}"),
    }
}

#[inline]
fn decode_elem_f32(dtype: StDtype, bytes: &[u8]) -> f32 {
    match dtype {
        StDtype::BF16 => bf16::from_le_bytes([bytes[0], bytes[1]]).to_f32(),
        StDtype::F16 => f16::from_le_bytes([bytes[0], bytes[1]]).to_f32(),
        StDtype::F32 => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        _ => unreachable!("dtype validated before decode"),
    }
}

#[inline]
fn encode_elem_f32(name: &str, dtype: StDtype, val: f32, dst: &mut [u8]) -> Result<()> {
    match dtype {
        StDtype::BF16 => {
            let v = bf16::from_f32(val);
            ensure!(
                v.is_finite(),
                "`{name}`: BF16 overflow/non-finite from {val}"
            );
            dst.copy_from_slice(&v.to_le_bytes());
        }
        StDtype::F16 => {
            let v = f16::from_f32(val);
            ensure!(
                v.is_finite(),
                "`{name}`: F16 overflow/non-finite from {val}"
            );
            dst.copy_from_slice(&v.to_le_bytes());
        }
        StDtype::F32 => {
            ensure!(val.is_finite(), "`{name}`: non-finite F32 value {val}");
            dst.copy_from_slice(&val.to_le_bytes());
        }
        other => bail!("unsupported output dtype {other:?}"),
    }
    Ok(())
}

pub(crate) fn validate_tensor_bytes_finite(dtype: StDtype, data: &[u8], label: &str) -> Result<()> {
    let elem = dtype_size_bytes(dtype)?;
    ensure!(
        data.len().is_multiple_of(elem),
        "`{label}` byte length {} is not a multiple of {elem}",
        data.len()
    );
    for (i, chunk) in data.chunks_exact(elem).enumerate() {
        let v = decode_elem_f32(dtype, chunk);
        ensure!(
            v.is_finite(),
            "`{label}` contains non-finite value at index {i}"
        );
    }
    Ok(())
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn f64_to_f32(value: f64) -> f32 {
    value as f32
}
