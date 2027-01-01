#![cfg(feature = "cuda")]

use std::sync::Arc;

use hanzo_engine::attention::{paged_lsa_sdpa, LsaConfig, PagedKvGather, SdpaParams};
use hanzo_ml::cuda_backend::cudarc::driver::sys;
use hanzo_ml::{DType, Device, Result, Tensor, Var};
use hanzo_paged_attn::{gather_kv_cache_tail_into, reshape_and_cache};

struct RawCudaGraph {
    graph: sys::CUgraph,
    exec: sys::CUgraphExec,
    stream: Arc<hanzo_ml::cuda_backend::cudarc::driver::CudaStream>,
}

impl Drop for RawCudaGraph {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        let _ = self.stream.context().bind_to_thread();
        if !self.exec.is_null() {
            let _ = unsafe { sys::cuGraphExecDestroy(self.exec) };
            self.exec = std::ptr::null_mut();
        }
        if !self.graph.is_null() {
            let _ = unsafe { sys::cuGraphDestroy(self.graph) };
            self.graph = std::ptr::null_mut();
        }
    }
}

impl RawCudaGraph {
    fn capture(dev: &Device, f: impl FnOnce() -> Result<()>) -> Result<Self> {
        let Device::Cuda(cuda_dev) = dev else {
            hanzo_ml::bail!("expected CUDA device");
        };
        let stream = cuda_dev.cuda_stream();
        let restore = stream.context().is_event_tracking();
        if restore {
            unsafe { stream.context().disable_event_tracking() };
        }
        stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
            .map_err(|e| hanzo_ml::Error::msg(e.to_string()))?;
        let body_res = f();
        let mut graph = std::ptr::null_mut();
        let end_res = unsafe { sys::cuStreamEndCapture(stream.cu_stream(), &mut graph) };
        if restore {
            unsafe { stream.context().enable_event_tracking() };
        }
        body_res?;
        if end_res != sys::CUresult::CUDA_SUCCESS || graph.is_null() {
            hanzo_ml::bail!("cuStreamEndCapture failed: {end_res:?}");
        }
        let mut exec = std::ptr::null_mut();
        let inst_res = unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
        if inst_res != sys::CUresult::CUDA_SUCCESS {
            let _ = unsafe { sys::cuGraphDestroy(graph) };
            hanzo_ml::bail!("cuGraphInstantiateWithFlags failed: {inst_res:?}");
        }
        let up_res = unsafe { sys::cuGraphUpload(exec, stream.cu_stream()) };
        if up_res != sys::CUresult::CUDA_SUCCESS {
            let _ = unsafe { sys::cuGraphExecDestroy(exec) };
            let _ = unsafe { sys::cuGraphDestroy(graph) };
            hanzo_ml::bail!("cuGraphUpload failed: {up_res:?}");
        }
        Ok(Self {
            graph,
            exec,
            stream,
        })
    }

    fn launch(&self) -> Result<()> {
        let res = unsafe { sys::cuGraphLaunch(self.exec, self.stream.cu_stream()) };
        if res != sys::CUresult::CUDA_SUCCESS {
            hanzo_ml::bail!("cuGraphLaunch failed: {res:?}");
        }
        Ok(())
    }
}

fn lsa_tail_mask_tensor(tail_valid_len: usize, tail_cap: usize, dev: &Device) -> Result<Tensor> {
    let mut vals = vec![0.0f32; tail_cap];
    for v in &mut vals[tail_valid_len..tail_cap] {
        *v = f32::NEG_INFINITY;
    }
    Tensor::from_vec(vals, (1, 1, 1, tail_cap), dev)
}

#[test]
fn lsa_tail_gather_cuda_graph_replays_across_windows() -> Result<()> {
    let Ok(dev) = Device::new_cuda_with_stream(0) else {
        return Ok(());
    };
    if let Device::Cuda(cuda) = &dev {
        unsafe { cuda.disable_event_tracking() };
    }

    let w = 16usize;
    let tail_cap = 2 * w;
    let block_size = 16usize;
    let (h_q, h_kv, d_h) = (4usize, 2usize, 16usize);
    let x = 8usize;
    let cfg = LsaConfig {
        window_size: w,
        sink_size: 4,
        top_k: 8,
        top_p: 2,
        pool_size: 1,
        bucket_size: 2,
        bucket_cap: 2,
        min_seq_len: 0,
        ..LsaConfig::default()
    };
    let sdpa_params = SdpaParams {
        n_kv_groups: h_q / h_kv,
        softcap: Some(30.0),
        softmax_scale: 1.0 / (d_h as f32).sqrt(),
        sliding_window: None,
        sinks: None,
    };

    let prefill_len = 2 * w + 1;
    let decode_steps = 3 * w + 5;
    let total_len = prefill_len + decode_steps;
    let max_blocks = total_len.div_ceil(block_size);

    let mut key_cache =
        Tensor::zeros((max_blocks, h_kv, d_h / x, block_size, x), DType::F16, &dev)?;
    let mut value_cache = Tensor::zeros((max_blocks, h_kv, d_h, block_size), DType::F16, &dev)?;
    let bt_all: Vec<usize> = (0..max_blocks).collect();
    let bt_tensor = Tensor::from_vec(
        bt_all.iter().map(|&b| b as i32).collect::<Vec<_>>(),
        (1, bt_all.len()),
        &dev,
    )?;

    let k_all = Tensor::randn(0.0f32, 0.25, (total_len, h_kv, d_h), &dev)?.to_dtype(DType::F16)?;
    let v_all = Tensor::randn(0.0f32, 0.25, (total_len, h_kv, d_h), &dev)?.to_dtype(DType::F16)?;
    let q_all = Tensor::randn(0.0f32, 0.25, (total_len, h_q, d_h), &dev)?.to_dtype(DType::F16)?;
    let prefill_slots = Tensor::from_vec(
        (0..prefill_len as i64).collect::<Vec<_>>(),
        (prefill_len,),
        &dev,
    )?;
    reshape_and_cache(
        &k_all.narrow(0, 0, prefill_len)?,
        &v_all.narrow(0, 0, prefill_len)?,
        None,
        None,
        &mut key_cache,
        &mut value_cache,
        &prefill_slots,
    )?;

    let k_tail_var = Var::from_tensor(&Tensor::zeros((1, h_kv, tail_cap, d_h), DType::F16, &dev)?)?;
    let v_tail_var = Var::from_tensor(&Tensor::zeros((1, h_kv, tail_cap, d_h), DType::F16, &dev)?)?;
    let tail_step_var = Var::from_tensor(&Tensor::from_vec(vec![0u32, 1u32], (2,), &dev)?)?;
    let tail_mask_var = Var::from_tensor(&lsa_tail_mask_tensor(1, tail_cap, &dev)?)?;
    let k_tail = k_tail_var.as_detached_tensor();
    let v_tail = v_tail_var.as_detached_tensor();
    let tail_step = tail_step_var.as_detached_tensor();
    let tail_mask = tail_mask_var.as_detached_tensor();
    let out_k_var = Var::from_tensor(&Tensor::zeros((1, h_kv, tail_cap, d_h), DType::F16, &dev)?)?;
    let out_v_var = Var::from_tensor(&Tensor::zeros((1, h_kv, tail_cap, d_h), DType::F16, &dev)?)?;
    let out_mask_var = Var::from_tensor(&Tensor::zeros((1, 1, 1, tail_cap), DType::F32, &dev)?)?;

    // Warmup + capture tail gather graph once, then replay across 3 windows while updating
    // `tail_step` and `tail_mask` in-place.
    gather_kv_cache_tail_into(
        &key_cache,
        &value_cache,
        &k_tail,
        &v_tail,
        None,
        None,
        &bt_tensor,
        &tail_step,
        tail_cap,
    )?;
    dev.synchronize()?;

    let graph = RawCudaGraph::capture(&dev, || {
        gather_kv_cache_tail_into(
            &key_cache,
            &value_cache,
            &k_tail,
            &v_tail,
            None,
            None,
            &bt_tensor,
            &tail_step,
            tail_cap,
        )?;
        out_k_var.set(&k_tail)?;
        out_v_var.set(&v_tail)?;
        out_mask_var.set(&tail_mask)?;
        Ok(())
    })?;

    for kv_len in prefill_len..=total_len {
        let q_offset = kv_len - 1;
        let slot_t = Tensor::from_vec(vec![q_offset as i64], (1,), &dev)?;
        reshape_and_cache(
            &k_all.narrow(0, q_offset, 1)?,
            &v_all.narrow(0, q_offset, 1)?,
            None,
            None,
            &mut key_cache,
            &mut value_cache,
            &slot_t,
        )?;

        let tail_start = (q_offset.saturating_sub(w) / w) * w;
        let tail_valid_len = kv_len - tail_start;
        assert!(tail_valid_len >= 1 && tail_valid_len <= tail_cap);

        tail_step_var.set(&Tensor::from_vec(
            vec![tail_start as u32, tail_valid_len as u32],
            (2,),
            &dev,
        )?)?;
        tail_mask_var.set(&lsa_tail_mask_tensor(tail_valid_len, tail_cap, &dev)?)?;
        graph.launch()?;
        dev.synchronize()?;

        let got_k = out_k_var
            .as_detached_tensor()
            .narrow(2, 0, tail_valid_len)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let exp_k = k_all
            .narrow(0, tail_start, tail_valid_len)?
            .unsqueeze(0)?
            .transpose(1, 2)?
            .contiguous()?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(got_k.len(), exp_k.len());
        for (i, (g, e)) in got_k.iter().zip(exp_k.iter()).enumerate() {
            assert!(
                (g - e).abs() <= 1e-3,
                "kv_len={kv_len} k[{i}] mismatch: graph={g} expected={e}"
            );
        }

        let got_v = out_v_var
            .as_detached_tensor()
            .narrow(2, 0, tail_valid_len)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let exp_v = v_all
            .narrow(0, tail_start, tail_valid_len)?
            .unsqueeze(0)?
            .transpose(1, 2)?
            .contiguous()?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(got_v.len(), exp_v.len());
        for (i, (g, e)) in got_v.iter().zip(exp_v.iter()).enumerate() {
            assert!(
                (g - e).abs() <= 1e-3,
                "kv_len={kv_len} v[{i}] mismatch: graph={g} expected={e}"
            );
        }

        let mask_host = out_mask_var
            .as_detached_tensor()
            .flatten_all()?
            .to_vec1::<f32>()?;
        for (pos, &m) in mask_host.iter().enumerate() {
            if pos < tail_valid_len {
                assert_eq!(m, 0.0, "kv_len={kv_len} valid slot {pos} masked");
            } else {
                assert_eq!(
                    m,
                    f32::NEG_INFINITY,
                    "kv_len={kv_len} padding slot {pos} unmasked"
                );
            }
        }

        let q_tok = q_all
            .narrow(0, q_offset, 1)?
            .unsqueeze(0)?
            .transpose(1, 2)?
            .contiguous()?;
        let bt_cur = &bt_all[..kv_len.div_ceil(block_size)];
        let _ = paged_lsa_sdpa(
            &q_tok,
            &PagedKvGather {
                key_cache: &key_cache,
                block_size,
                block_table: bt_cur,
                kv_len,
                q_offset,
                allow_tail_close: true,
            },
            |s, e| {
                Ok((
                    k_all.narrow(0, s, e - s)?.unsqueeze(0)?.transpose(1, 2)?,
                    v_all.narrow(0, s, e - s)?.unsqueeze(0)?.transpose(1, 2)?,
                ))
            },
            &sdpa_params,
            &cfg,
        )?;
    }

    drop(graph);
    dev.synchronize()?;
    Ok(())
}
