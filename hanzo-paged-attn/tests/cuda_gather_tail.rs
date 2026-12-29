#![cfg(all(feature = "cuda", target_family = "unix"))]

use half::{bf16, f16};
use hanzo_ml::backend::BackendStorage;
use hanzo_ml::cuda::cudarc::driver::{sys, DevicePtr};
use hanzo_ml::{DType, Device, IndexOp, Storage, Tensor};
use hanzo_paged_attn::{gather_kv_cache, gather_kv_cache_tail_into};

fn write_cache_f16(
    num_blocks: usize,
    h_kv: usize,
    block_size: usize,
    head_size: usize,
    x: usize,
    k_val: impl Fn(usize, usize, usize, usize) -> f32,
    v_val: impl Fn(usize, usize, usize, usize) -> f32,
) -> (Vec<f16>, Vec<f16>) {
    let k_len = num_blocks * h_kv * (head_size / x) * block_size * x;
    let v_len = num_blocks * h_kv * head_size * block_size;
    let mut k = vec![f16::from_f32(0.0); k_len];
    let mut v = vec![f16::from_f32(0.0); v_len];

    for b in 0..num_blocks {
        for h in 0..h_kv {
            for s in 0..block_size {
                for d in 0..head_size {
                    let x_idx = d / x;
                    let x_off = d % x;
                    let k_idx =
                        ((((b * h_kv + h) * (head_size / x) + x_idx) * block_size) + s) * x + x_off;
                    let v_idx = ((b * h_kv + h) * head_size + d) * block_size + s;
                    k[k_idx] = f16::from_f32(k_val(b, h, s, d));
                    v[v_idx] = f16::from_f32(v_val(b, h, s, d));
                }
            }
        }
    }
    (k, v)
}

fn write_cache_bf16(
    num_blocks: usize,
    h_kv: usize,
    block_size: usize,
    head_size: usize,
    x: usize,
    k_val: impl Fn(usize, usize, usize, usize) -> f32,
    v_val: impl Fn(usize, usize, usize, usize) -> f32,
) -> (Vec<bf16>, Vec<bf16>) {
    let k_len = num_blocks * h_kv * (head_size / x) * block_size * x;
    let v_len = num_blocks * h_kv * head_size * block_size;
    let mut k = vec![bf16::from_f32(0.0); k_len];
    let mut v = vec![bf16::from_f32(0.0); v_len];

    for b in 0..num_blocks {
        for h in 0..h_kv {
            for s in 0..block_size {
                for d in 0..head_size {
                    let x_idx = d / x;
                    let x_off = d % x;
                    let k_idx =
                        ((((b * h_kv + h) * (head_size / x) + x_idx) * block_size) + s) * x + x_off;
                    let v_idx = ((b * h_kv + h) * head_size + d) * block_size + s;
                    k[k_idx] = bf16::from_f32(k_val(b, h, s, d));
                    v[v_idx] = bf16::from_f32(v_val(b, h, s, d));
                }
            }
        }
    }
    (k, v)
}

fn token_value(prefix: f32, phys_block: usize, h: usize, slot: usize, d: usize) -> f32 {
    prefix
        + phys_block as f32 * 1.0
        + h as f32 * 0.25
        + slot as f32 * 0.03125
        + d as f32 * 0.001953125
}

fn run_parity_and_padding_f16(dev: &Device) -> hanzo_ml::Result<()> {
    let num_blocks = 4usize;
    let h_kv = 4usize;
    let block_size = 16usize;
    let head_size = 64usize;
    let x = 16 / DType::F16.size_in_bytes();
    let tail_cap = 32usize;
    let tail_start = 16u32;
    let tail_valid_len = 19u32; // tokens 16..35 -> blocks 1 and 2

    let (k_host, v_host) = write_cache_f16(
        num_blocks,
        h_kv,
        block_size,
        head_size,
        x,
        |b, h, s, d| token_value(10.0, b, h, s, d),
        |b, h, s, d| token_value(-10.0, b, h, s, d),
    );
    let key_cache = Tensor::from_vec(
        k_host,
        (num_blocks, h_kv, head_size / x, block_size, x),
        dev,
    )?;
    let value_cache = Tensor::from_vec(v_host, (num_blocks, h_kv, head_size, block_size), dev)?;

    // Only 3 entries covering logical blocks 0, 1, 2 (tail_start + tail_valid_len = 35 <= 48).
    // Accessing logical block 3 (for pos >= 32) would read out of bounds.
    let block_table_data = vec![3u32, 1u32, 2u32];
    let block_table = Tensor::from_vec(block_table_data, (1, 3), dev)?;
    let tail_step = Tensor::from_vec(vec![tail_start, tail_valid_len], 2, dev)?;

    // Fill outputs with non-zero sentinels so padding zeros are verified as written.
    let k_out = Tensor::ones((1, h_kv, tail_cap, head_size), DType::F16, dev)?;
    let v_out = Tensor::ones((1, h_kv, tail_cap, head_size), DType::F16, dev)?;

    gather_kv_cache_tail_into(
        &key_cache,
        &value_cache,
        &k_out,
        &v_out,
        None,
        None,
        &block_table,
        &tail_step,
        tail_cap,
    )?;

    // Reference: gather tokens 0..35 via gather_kv_cache, slice 16..35, transpose to [1, h_kv, 19, d].
    let total_tokens = (tail_start + tail_valid_len) as i32;
    let cu_seq_lens = Tensor::from_vec(vec![0i32, total_tokens], 2, dev)?;
    let (k_ref_all, v_ref_all) = gather_kv_cache(
        &key_cache,
        &value_cache,
        None,
        None,
        &block_table,
        &cu_seq_lens,
        DType::F16,
    )?;
    let k_ref = k_ref_all
        .narrow(0, tail_start as usize, tail_valid_len as usize)?
        .transpose(0, 1)?
        .contiguous()?;
    let v_ref = v_ref_all
        .narrow(0, tail_start as usize, tail_valid_len as usize)?
        .transpose(0, 1)?
        .contiguous()?;

    let k_got_valid = k_out
        .i(0)?
        .narrow(1, 0, tail_valid_len as usize)?
        .contiguous()?
        .to_vec3::<f16>()?;
    let v_got_valid = v_out
        .i(0)?
        .narrow(1, 0, tail_valid_len as usize)?
        .contiguous()?
        .to_vec3::<f16>()?;
    let k_ref_vec = k_ref.to_vec3::<f16>()?;
    let v_ref_vec = v_ref.to_vec3::<f16>()?;

    for h in 0..h_kv {
        for p in 0..tail_valid_len as usize {
            for d in 0..head_size {
                assert_eq!(
                    k_got_valid[h][p][d].to_bits(),
                    k_ref_vec[h][p][d].to_bits(),
                    "K f16 mismatch at (h={h}, p={p}, d={d})"
                );
                assert_eq!(
                    v_got_valid[h][p][d].to_bits(),
                    v_ref_vec[h][p][d].to_bits(),
                    "V f16 mismatch at (h={h}, p={p}, d={d})"
                );
            }
        }
    }

    let pad_len = tail_cap - tail_valid_len as usize;
    let k_pad = k_out
        .i(0)?
        .narrow(1, tail_valid_len as usize, pad_len)?
        .contiguous()?
        .to_vec3::<f16>()?;
    let v_pad = v_out
        .i(0)?
        .narrow(1, tail_valid_len as usize, pad_len)?
        .contiguous()?
        .to_vec3::<f16>()?;
    for h in 0..h_kv {
        for p in 0..pad_len {
            for d in 0..head_size {
                assert_eq!(
                    k_pad[h][p][d].to_bits(),
                    0,
                    "K f16 pad non-zero at ({h},{p},{d})"
                );
                assert_eq!(
                    v_pad[h][p][d].to_bits(),
                    0,
                    "V f16 pad non-zero at ({h},{p},{d})"
                );
            }
        }
    }

    Ok(())
}

fn run_parity_and_padding_bf16(dev: &Device) -> hanzo_ml::Result<()> {
    let num_blocks = 4usize;
    let h_kv = 4usize;
    let block_size = 16usize;
    let head_size = 64usize;
    let x = 16 / DType::BF16.size_in_bytes();
    let tail_cap = 32usize;
    let tail_start = 16u32;
    let tail_valid_len = 19u32; // tokens 16..35 -> blocks 1 and 2

    let (k_host, v_host) = write_cache_bf16(
        num_blocks,
        h_kv,
        block_size,
        head_size,
        x,
        |b, h, s, d| token_value(20.0, b, h, s, d),
        |b, h, s, d| token_value(-20.0, b, h, s, d),
    );
    let key_cache = Tensor::from_vec(
        k_host,
        (num_blocks, h_kv, head_size / x, block_size, x),
        dev,
    )?;
    let value_cache = Tensor::from_vec(v_host, (num_blocks, h_kv, head_size, block_size), dev)?;

    let block_table = Tensor::from_vec(vec![3u32, 1u32, 2u32], (1, 3), dev)?;
    let tail_step = Tensor::from_vec(vec![tail_start, tail_valid_len], 2, dev)?;

    let k_out = Tensor::ones((1, h_kv, tail_cap, head_size), DType::BF16, dev)?;
    let v_out = Tensor::ones((1, h_kv, tail_cap, head_size), DType::BF16, dev)?;

    gather_kv_cache_tail_into(
        &key_cache,
        &value_cache,
        &k_out,
        &v_out,
        None,
        None,
        &block_table,
        &tail_step,
        tail_cap,
    )?;

    let total_tokens = (tail_start + tail_valid_len) as i32;
    let cu_seq_lens = Tensor::from_vec(vec![0i32, total_tokens], 2, dev)?;
    let (k_ref_all, v_ref_all) = gather_kv_cache(
        &key_cache,
        &value_cache,
        None,
        None,
        &block_table,
        &cu_seq_lens,
        DType::BF16,
    )?;
    let k_ref = k_ref_all
        .narrow(0, tail_start as usize, tail_valid_len as usize)?
        .transpose(0, 1)?
        .contiguous()?;
    let v_ref = v_ref_all
        .narrow(0, tail_start as usize, tail_valid_len as usize)?
        .transpose(0, 1)?
        .contiguous()?;

    let k_got_valid = k_out
        .i(0)?
        .narrow(1, 0, tail_valid_len as usize)?
        .contiguous()?
        .to_vec3::<bf16>()?;
    let v_got_valid = v_out
        .i(0)?
        .narrow(1, 0, tail_valid_len as usize)?
        .contiguous()?
        .to_vec3::<bf16>()?;
    let k_ref_vec = k_ref.to_vec3::<bf16>()?;
    let v_ref_vec = v_ref.to_vec3::<bf16>()?;

    for h in 0..h_kv {
        for p in 0..tail_valid_len as usize {
            for d in 0..head_size {
                assert_eq!(
                    k_got_valid[h][p][d].to_bits(),
                    k_ref_vec[h][p][d].to_bits(),
                    "K bf16 mismatch at (h={h}, p={p}, d={d})"
                );
                assert_eq!(
                    v_got_valid[h][p][d].to_bits(),
                    v_ref_vec[h][p][d].to_bits(),
                    "V bf16 mismatch at (h={h}, p={p}, d={d})"
                );
            }
        }
    }

    let pad_len = tail_cap - tail_valid_len as usize;
    let k_pad = k_out
        .i(0)?
        .narrow(1, tail_valid_len as usize, pad_len)?
        .contiguous()?
        .to_vec3::<bf16>()?;
    let v_pad = v_out
        .i(0)?
        .narrow(1, tail_valid_len as usize, pad_len)?
        .contiguous()?
        .to_vec3::<bf16>()?;
    for h in 0..h_kv {
        for p in 0..pad_len {
            for d in 0..head_size {
                assert_eq!(
                    k_pad[h][p][d].to_bits(),
                    0,
                    "K bf16 pad non-zero at ({h},{p},{d})"
                );
                assert_eq!(
                    v_pad[h][p][d].to_bits(),
                    0,
                    "V bf16 pad non-zero at ({h},{p},{d})"
                );
            }
        }
    }

    Ok(())
}

fn overwrite_tensor_u32(t: &Tensor, values: &[u32]) -> hanzo_ml::Result<()> {
    let (storage, layout) = t.storage_and_layout();
    let cuda_storage = match &*storage {
        Storage::Cuda(s) => s,
        _ => hanzo_ml::bail!("expected cuda tensor"),
    };
    let stream = cuda_storage.device().cuda_stream();
    let slice = cuda_storage.as_cuda_slice::<u32>()?;
    let (ptr, _guard) = slice.device_ptr(&stream);
    let dst = ptr + (layout.start_offset() * std::mem::size_of::<u32>()) as u64;
    let res = unsafe {
        sys::cuMemcpyHtoDAsync_v2(
            dst,
            values.as_ptr() as *const core::ffi::c_void,
            std::mem::size_of_val(values),
            stream.cu_stream(),
        )
    };
    if res != sys::CUresult::CUDA_SUCCESS {
        hanzo_ml::bail!("cuMemcpyHtoDAsync_v2 failed: {res:?}");
    }
    Ok(())
}

fn overwrite_tensor_f16(t: &Tensor, values: &[f16]) -> hanzo_ml::Result<()> {
    let (storage, layout) = t.storage_and_layout();
    let cuda_storage = match &*storage {
        Storage::Cuda(s) => s,
        _ => hanzo_ml::bail!("expected cuda tensor"),
    };
    let stream = cuda_storage.device().cuda_stream();
    let slice = cuda_storage.as_cuda_slice::<f16>()?;
    let (ptr, _guard) = slice.device_ptr(&stream);
    let dst = ptr + (layout.start_offset() * std::mem::size_of::<f16>()) as u64;
    let res = unsafe {
        sys::cuMemcpyHtoDAsync_v2(
            dst,
            values.as_ptr() as *const core::ffi::c_void,
            std::mem::size_of_val(values),
            stream.cu_stream(),
        )
    };
    if res != sys::CUresult::CUDA_SUCCESS {
        hanzo_ml::bail!("cuMemcpyHtoDAsync_v2 failed: {res:?}");
    }
    Ok(())
}

fn run_cuda_graph_replay(dev: &Device) -> hanzo_ml::Result<()> {
    let num_blocks = 4usize;
    let h_kv = 4usize;
    let block_size = 16usize;
    let head_size = 64usize;
    let x = 16 / DType::F16.size_in_bytes();
    let tail_cap = 32usize;
    let tail_start = 16u32;

    let (k_host, v_host) = write_cache_f16(
        num_blocks,
        h_kv,
        block_size,
        head_size,
        x,
        |b, h, s, d| token_value(5.0, b, h, s, d),
        |b, h, s, d| token_value(-5.0, b, h, s, d),
    );
    let key_cache = Tensor::from_vec(
        k_host.clone(),
        (num_blocks, h_kv, head_size / x, block_size, x),
        dev,
    )?;
    let value_cache = Tensor::from_vec(
        v_host.clone(),
        (num_blocks, h_kv, head_size, block_size),
        dev,
    )?;

    let block_table = Tensor::from_vec(vec![3u32, 1u32, 2u32], (1, 3), dev)?;
    let tail_step = Tensor::from_vec(vec![tail_start, 19u32], 2, dev)?;
    let k_out = Tensor::zeros((1, h_kv, tail_cap, head_size), DType::F16, dev)?;
    let v_out = Tensor::zeros((1, h_kv, tail_cap, head_size), DType::F16, dev)?;

    let cuda_dev = match dev {
        Device::Cuda(d) => d,
        _ => hanzo_ml::bail!("expected cuda device"),
    };
    let stream = cuda_dev.cuda_stream();
    stream
        .synchronize()
        .map_err(|e| hanzo_ml::Error::Msg(e.to_string()))?;

    // Capture a CUDA graph calling gather_kv_cache_tail_into.
    let res = unsafe {
        sys::cuStreamBeginCapture_v2(
            stream.cu_stream(),
            sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )
    };
    assert_eq!(
        res,
        sys::CUresult::CUDA_SUCCESS,
        "cuStreamBeginCapture_v2 failed"
    );

    let launch_res = gather_kv_cache_tail_into(
        &key_cache,
        &value_cache,
        &k_out,
        &v_out,
        None,
        None,
        &block_table,
        &tail_step,
        tail_cap,
    );

    let mut graph = std::ptr::null_mut();
    let end_res = unsafe { sys::cuStreamEndCapture(stream.cu_stream(), &mut graph) };
    assert_eq!(
        end_res,
        sys::CUresult::CUDA_SUCCESS,
        "cuStreamEndCapture failed"
    );
    launch_res?;
    assert!(!graph.is_null(), "captured graph was null");

    let mut exec = std::ptr::null_mut();
    let inst_res = unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
    assert_eq!(
        inst_res,
        sys::CUresult::CUDA_SUCCESS,
        "cuGraphInstantiateWithFlags failed"
    );

    // Update cache slots 3..7 of physical block 2 (tokens 35..39) with distinct values
    // and update tail_step in-place to [16, 23].
    let (mut k_updated, mut v_updated) = (k_host, v_host);
    for h in 0..h_kv {
        for s in 3..7 {
            for d in 0..head_size {
                let b = 2usize;
                let x_idx = d / x;
                let x_off = d % x;
                let k_idx =
                    ((((b * h_kv + h) * (head_size / x) + x_idx) * block_size) + s) * x + x_off;
                let v_idx = ((b * h_kv + h) * head_size + d) * block_size + s;
                k_updated[k_idx] = f16::from_f32(token_value(100.0, b, h, s, d));
                v_updated[v_idx] = f16::from_f32(token_value(-100.0, b, h, s, d));
            }
        }
    }
    overwrite_tensor_f16(&key_cache, &k_updated)?;
    overwrite_tensor_f16(&value_cache, &v_updated)?;
    overwrite_tensor_u32(&tail_step, &[tail_start, 23u32])?;

    let replay_res = unsafe { sys::cuGraphLaunch(exec, stream.cu_stream()) };
    assert_eq!(
        replay_res,
        sys::CUresult::CUDA_SUCCESS,
        "cuGraphLaunch failed"
    );
    stream
        .synchronize()
        .map_err(|e| hanzo_ml::Error::Msg(e.to_string()))?;

    let k_got = k_out.i(0)?.contiguous()?.to_vec3::<f16>()?;
    let v_got = v_out.i(0)?.contiguous()?.to_vec3::<f16>()?;

    for h in 0..h_kv {
        for p in 19..23 {
            let slot = p - 16; // tokens 35..39 -> block 2, slots 3..7
            for d in 0..head_size {
                let expected_k = f16::from_f32(token_value(100.0, 2, h, slot, d));
                let expected_v = f16::from_f32(token_value(-100.0, 2, h, slot, d));
                assert_eq!(
                    k_got[h][p][d].to_bits(),
                    expected_k.to_bits(),
                    "K graph replay mismatch at (h={h}, p={p}, d={d})"
                );
                assert_eq!(
                    v_got[h][p][d].to_bits(),
                    expected_v.to_bits(),
                    "V graph replay mismatch at (h={h}, p={p}, d={d})"
                );
            }
        }
        for p in 23..tail_cap {
            for d in 0..head_size {
                assert_eq!(
                    k_got[h][p][d].to_bits(),
                    0,
                    "K graph replay pad non-zero at ({h},{p},{d})"
                );
                assert_eq!(
                    v_got[h][p][d].to_bits(),
                    0,
                    "V graph replay pad non-zero at ({h},{p},{d})"
                );
            }
        }
    }

    unsafe {
        let _ = sys::cuGraphExecDestroy(exec);
        let _ = sys::cuGraphDestroy(graph);
    }
    Ok(())
}

#[test]
fn gather_kv_cache_tail_into_f16_bf16_and_cuda_graph() {
    let dev = Device::new_cuda(0).expect("CUDA device 0 required");
    run_parity_and_padding_f16(&dev).expect("f16 parity and padding failed");
    run_parity_and_padding_bf16(&dev).expect("bf16 parity and padding failed");
    run_cuda_graph_replay(&dev).expect("CUDA graph replay failed");
}

#[test]
fn gather_kv_cache_tail_into_rejects_invalid_inputs() {
    let dev = Device::new_cuda(0).expect("CUDA device 0 required");
    let block_table = Tensor::from_vec(vec![0u32], (1, 1), &dev).unwrap();
    let tail_step = Tensor::from_vec(vec![0u32, 1u32], 2, &dev).unwrap();

    // 1. Non-FP8 cache_dtype != out_dtype (F32 cache with F16 output)
    let kc_f32 = Tensor::zeros((1, 2, 2, 4, 4), DType::F32, &dev).unwrap();
    let vc_f32 = Tensor::zeros((1, 2, 8, 4), DType::F32, &dev).unwrap();
    let ko_f16 = Tensor::zeros((1, 2, 4, 8), DType::F16, &dev).unwrap();
    let vo_f16 = Tensor::zeros((1, 2, 4, 8), DType::F16, &dev).unwrap();
    let err = gather_kv_cache_tail_into(
        &kc_f32,
        &vc_f32,
        &ko_f16,
        &vo_f16,
        None,
        None,
        &block_table,
        &tail_step,
        4,
    )
    .expect_err("expected error for mismatched non-FP8 cache and output dtypes");
    assert!(
        err.to_string().contains("matching cache and output dtypes"),
        "unexpected error: {err}"
    );

    // 2. Non-contiguous key_cache / value_cache
    let kc_nc = Tensor::zeros((1, 2, 4, 2, 4), DType::F16, &dev)
        .unwrap()
        .transpose(2, 3)
        .unwrap();
    let vc_c = Tensor::zeros((1, 2, 8, 4), DType::F16, &dev).unwrap();
    let err = gather_kv_cache_tail_into(
        &kc_nc,
        &vc_c,
        &ko_f16,
        &vo_f16,
        None,
        None,
        &block_table,
        &tail_step,
        4,
    )
    .expect_err("expected error for non-contiguous key_cache");
    assert!(
        err.to_string()
            .contains("contiguous key_cache and value_cache"),
        "unexpected error: {err}"
    );

    let kc_c = Tensor::zeros((1, 2, 2, 4, 4), DType::F16, &dev).unwrap();
    let vc_nc = Tensor::zeros((1, 2, 4, 8), DType::F16, &dev)
        .unwrap()
        .transpose(2, 3)
        .unwrap();
    let err = gather_kv_cache_tail_into(
        &kc_c,
        &vc_nc,
        &ko_f16,
        &vo_f16,
        None,
        None,
        &block_table,
        &tail_step,
        4,
    )
    .expect_err("expected error for non-contiguous value_cache");
    assert!(
        err.to_string()
            .contains("contiguous key_cache and value_cache"),
        "unexpected error: {err}"
    );

    // 3. Zero dimensions (block_size == 0, x == 0, num_kv_heads == 0, head_size == 0)
    for (num_kv_heads, head_size_over_x, block_size, x) in [
        (2usize, 2usize, 0usize, 4usize),
        (2, 2, 4, 0),
        (0, 2, 4, 4),
        (2, 0, 4, 4),
    ] {
        let head_size = head_size_over_x * x;
        let kc_z = Tensor::zeros(
            (1, num_kv_heads, head_size_over_x, block_size, x),
            DType::F16,
            &dev,
        )
        .unwrap();
        let vc_z =
            Tensor::zeros((1, num_kv_heads, head_size, block_size), DType::F16, &dev).unwrap();
        let ko_z = Tensor::zeros((1, num_kv_heads, 4, head_size), DType::F16, &dev).unwrap();
        let vo_z = Tensor::zeros((1, num_kv_heads, 4, head_size), DType::F16, &dev).unwrap();
        let err = gather_kv_cache_tail_into(
            &kc_z,
            &vc_z,
            &ko_z,
            &vo_z,
            None,
            None,
            &block_table,
            &tail_step,
            4,
        )
        .expect_err("expected error for zero dimension");
        assert!(
            err.to_string().contains("non-zero dimensions"),
            "unexpected error for ({num_kv_heads}, {head_size_over_x}, {block_size}, {x}): {err}"
        );
    }
}
